use std::{
	borrow::Cow,
	fs,
	path::Path,
	sync::{
		Arc,
		atomic::{AtomicU64, Ordering},
	},
	time::Instant,
};

use ktx2::{Format as KtxFormat, Reader, SupercompressionScheme};
use vulkano::{buffer::BufferUsage, command_buffer::{BufferImageCopy, CopyBufferToImageInfo}, format::Format, image::{Image, ImageCreateInfo, ImageSubresourceLayers, ImageType, ImageUsage, view::ImageView}};
use ui::vulkan::{Commands, Context, Result, default, from_iter};

/// Cumulative KTX2 load timings (nanoseconds) for `--profile` load breakdowns.
pub struct LoadStats {
	pub files: AtomicU64,
	pub bytes: AtomicU64,
	pub read_ns: AtomicU64,
	pub zstd_ns: AtomicU64,
	pub upload_ns: AtomicU64,
}

pub static LOAD_STATS: LoadStats = LoadStats { files: AtomicU64::new(0), bytes: AtomicU64::new(0), read_ns: AtomicU64::new(0), zstd_ns: AtomicU64::new(0), upload_ns: AtomicU64::new(0) };

fn add_ns(counter: &AtomicU64, since: Instant) { counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed); }

/// Loads a BC4/BC5/BC7 .ktx2 file (with optional Zstd supercompression) into a Vulkano ImageView.
pub fn load_ktx2(context: &Context, commands: &mut Commands, path: impl AsRef<Path>) -> Result<Arc<ImageView>> {
	let t_read = Instant::now();
	let bytes = fs::read(path)?;
	add_ns(&LOAD_STATS.read_ns, t_read);
	LOAD_STATS.files.fetch_add(1, Ordering::Relaxed);
	LOAD_STATS.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
	let reader = Reader::new(&bytes)?;
	let header = reader.header();

	let format = match header.format {
		Some(KtxFormat::BC7_SRGB_BLOCK) => Format::BC7_SRGB_BLOCK,
		Some(KtxFormat::BC7_UNORM_BLOCK) => Format::BC7_UNORM_BLOCK,
		Some(KtxFormat::BC5_UNORM_BLOCK) => Format::BC5_UNORM_BLOCK,
		Some(KtxFormat::BC4_UNORM_BLOCK) => Format::BC4_UNORM_BLOCK,
		Some(KtxFormat::R16_UNORM) => Format::R16_UNORM,
		other => return Err(format!("Unsupported KTX2 format: {other:?}").into()),
	};

	let levels: Vec<_> = reader.levels().collect();
	if levels.is_empty() {
		return Err("KTX2 contains no mip levels".into());
	}
	let mip_levels = levels.len() as u32;

	let t_zstd = Instant::now();
	let mut staging_bytes = Vec::new();
	let mut regions = Vec::with_capacity(levels.len());
	for (mip_level, level) in levels.iter().enumerate() {
		let mip_level = mip_level as u32;
		let payload: Cow<[u8]> = match header.supercompression_scheme {
			None => Cow::Borrowed(level.data),
			Some(SupercompressionScheme::Zstandard) => Cow::Owned(zstd::bulk::decompress(level.data, level.uncompressed_byte_length as usize)?),
			Some(other) => return Err(format!("Unsupported KTX2 supercompression: {other:?}").into()),
		};

		let buffer_offset = staging_bytes.len() as u64;
		staging_bytes.extend_from_slice(&payload);

		regions.push(BufferImageCopy {
			buffer_offset,
			image_subresource: ImageSubresourceLayers { aspects: format.aspects(), mip_level, base_array_layer: 0, layer_count: Some(1) },
			image_extent: [(header.pixel_width >> mip_level).max(1), (header.pixel_height >> mip_level).max(1), 1],
			..default()
		});
	}

	add_ns(&LOAD_STATS.zstd_ns, t_zstd);
	let t_upload = Instant::now();
	let image = Image::new(
		&context.memory_allocator,
		&ImageCreateInfo { image_type: ImageType::Dim2d, format, extent: [header.pixel_width, header.pixel_height, 1], mip_levels, usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED, ..default() },
		&default(),
	)?;

	let staging = from_iter(context, BufferUsage::TRANSFER_SRC, staging_bytes)?;
	commands.copy_buffer_to_image(CopyBufferToImageInfo { regions: regions.into(), ..CopyBufferToImageInfo::new(staging, image.clone()) })?;

	let view = ImageView::new_default(&image)?;
	add_ns(&LOAD_STATS.upload_ns, t_upload);
	Ok(view)
}
