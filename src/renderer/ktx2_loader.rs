use std::{borrow::Cow, fs, path::Path, sync::Arc};
use ktx2::{Format as KtxFormat, Reader, SupercompressionScheme};
use vulkano::{
    buffer::BufferUsage,
    command_buffer::CopyBufferToImageInfo,
    format::Format,
    image::{view::ImageView, Image, ImageCreateInfo, ImageType, ImageUsage},
};
use ui::vulkan::{default, from_iter, Commands, Context, Result};

/// Loads a BC4/BC5/BC7 .ktx2 file (with optional Zstd supercompression) into a Vulkano ImageView.
pub fn load_ktx2(context: &Context, commands: &mut Commands, path: impl AsRef<Path>) -> Result<Arc<ImageView>> {
    let bytes = fs::read(path)?;
    let reader = Reader::new(&bytes)?;
    let header = reader.header();

    let format = match header.format {
        Some(KtxFormat::BC7_SRGB_BLOCK)  => Format::BC7_SRGB_BLOCK,
        Some(KtxFormat::BC7_UNORM_BLOCK) => Format::BC7_UNORM_BLOCK,
        Some(KtxFormat::BC5_UNORM_BLOCK) => Format::BC5_UNORM_BLOCK,
        Some(KtxFormat::BC4_UNORM_BLOCK) => Format::BC4_UNORM_BLOCK,
        other => return Err(format!("Unsupported KTX2 format: {other:?}").into()),
    };

    let level0 = reader.levels().next().ok_or("KTX2 contains no mip levels")?;

    let payload: Cow<[u8]> = match header.supercompression_scheme {
        None => Cow::Borrowed(level0.data),
        Some(SupercompressionScheme::Zstandard) => {
            Cow::Owned(zstd::bulk::decompress(level0.data, level0.uncompressed_byte_length as usize)?)
        }
        Some(other) => return Err(format!("Unsupported KTX2 supercompression: {other:?}").into()),
    };

    let image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [header.pixel_width, header.pixel_height, 1],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..default()
        },
        &default(),
    )?;

    let staging = from_iter(context, BufferUsage::TRANSFER_SRC, payload.iter().copied())?;
    commands.copy_buffer_to_image(CopyBufferToImageInfo::new(staging, image.clone()))?;

    Ok(ImageView::new_default(&image)?)
}
