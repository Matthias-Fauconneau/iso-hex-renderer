use std::{env, fs, path::Path, process::Command};

/// Size of the bindless sampled-image array shared by all shaders and the Rust descriptor layouts. WGSL fixes array sizes at compile time, so this is the single source of truth: it is substituted for the `BINDLESS_TEXTURES` token in `shaders/*.wgsl` and exported to Rust as `MAX_BINDLESS_TEXTURES`.
const BINDLESS_TEXTURES: u32 = 8192;

/// Write `bytes` to `path` only when the content changed, preserving the
/// file's mtime otherwise — so `include!`/`include_bytes!` dep edges on
/// the generated files don't force recompilation when a build-script
/// rerun produces identical output (e.g. a shader-body-only edit).
fn write_if_changed(path: &str, bytes: &[u8]) {
	if fs::read(path).map(|old| old == bytes).unwrap_or(false) {
		return;
	}
	fs::write(path, bytes).unwrap();
}

/// Interface fingerprint of a SPIR-V module: FNV-1a over the words of
/// interface-relevant instructions only (extensions/imports, names,
/// entry-point interface list, type declarations, constants, and
/// decorations). Shader-body edits leave it unchanged; interface
/// edits (struct members, types, decorations, entry points) change it.
/// Written to `$OUT_DIR/<stem>.iface` (write-if-changed) and tracked via
/// an `include_bytes!` const emitted by `vulkano_spirv::shader!`, so the
/// crate recompiles exactly when a reflected interface changes — body-only
/// shader edits keep the ld-linked module relink-only.
fn iface_fingerprint(words: &[u32]) -> u64 {
	let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
	let mut mix = |w: u32| {
		hash ^= w as u64;
		hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
	};
	// Array-length constants are interface-relevant; other constants
	// (body literals) are not. Collect length ids from OpTypeArray (28)
	// first: [type_result, elem_type, length_id].
	let mut array_lengths: Vec<u32> = Vec::new();
	let mut i = 5; // skip the 5-word header
	while i < words.len() {
		let word_count = (words[i] >> 16) as usize;
		if (words[i] & 0xffff) == 28 && word_count >= 4 {
			array_lengths.push(words[i + 3]);
		}
		i += word_count.max(1);
	}
	let mut i = 5;
	while i < words.len() {
		let word_count = (words[i] >> 16) as usize;
		let opcode = words[i] & 0xffff;
		let is_array_len_const = opcode == 43 && word_count >= 3 && array_lengths.contains(&words[i + 2]);
		if matches!(opcode, 1 | 2 | 5 | 6 | 10 | 15 | 71 | 72 | 73 | 74 | 75) || (19..=41).contains(&opcode) || is_array_len_const {
			for &w in &words[i..(i + word_count).min(words.len())] {
				mix(w);
			}
		}
		i += word_count.max(1);
	}
	hash
}

fn main() {
	let out_dir = env::var("OUT_DIR").unwrap();
	let shader_dir = Path::new("shaders");
	println!("cargo:rerun-if-changed=shaders");
	println!("cargo:rerun-if-changed=build.rs");
	write_if_changed(&format!("{out_dir}/bindless.rs"), format!("pub const MAX_BINDLESS_TEXTURES: u32 = {BINDLESS_TEXTURES};\n").as_bytes());

	for entry in fs::read_dir(shader_dir).unwrap() {
		let wgsl_path = entry.unwrap().path();
		if wgsl_path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
			continue;
		}
		let stem = wgsl_path.file_stem().unwrap().to_str().unwrap();

		// Mtime gate: when the compiled SPIR-V (and its fingerprint/object)
		// is newer than every input that could change its bytes — WGSL
		// source, this build script, Cargo.lock (naga version) — skip the
		// naga compile entirely instead of rereading and comparing bytes.
		let spv_out_path = format!("{out_dir}/{stem}.spv");
		let newest_input = [wgsl_path.as_path(), Path::new("build.rs"), Path::new("Cargo.lock")]
			.iter()
			.filter_map(|p| fs::metadata(p).ok().and_then(|m| m.modified().ok()))
			.max();
		let spv_fresh = match (newest_input, fs::metadata(&spv_out_path)) {
			(Some(newest), Ok(meta)) => meta.modified().map(|mt| mt >= newest).unwrap_or(false),
			_ => false,
		};
		if spv_fresh && Path::new(&format!("{out_dir}/{stem}.iface")).exists() && Path::new(&format!("{out_dir}/{stem}_spv.o")).exists() {
			println!("cargo:rustc-link-arg={out_dir}/{stem}_spv.o");
			continue;
		}

		let wgsl_src = fs::read_to_string(&wgsl_path).unwrap().replace("BINDLESS_TEXTURES", &BINDLESS_TEXTURES.to_string());

		// 1. Parse & validate WGSL with naga
		let module = naga::front::wgsl::parse_str(&wgsl_src).unwrap_or_else(|e| panic!("WGSL parse error in {stem}.wgsl:\n{}", e.emit_to_string(&wgsl_src)));
		let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();

		// 2. Emit SPIR-V binary (keep DEBUG names so vulkano vertex reflection & vulkano-spirv work in release)
		let mut spv_options = naga::back::spv::Options::default();
		spv_options.flags.remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
		spv_options.flags |= naga::back::spv::WriterFlags::DEBUG;
		let spv_words = naga::back::spv::write_vec(&module, &info, &spv_options, None).unwrap();
		let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

		// Write .spv to target dir (so vulkano_spirv::shader! can reflect on it).
		// Write-if-changed + skip-if-unchanged below: a WGSL edit reruns this
		// script, but unchanged shaders keep their .spv/.o mtimes so only the
		// edited shader actually recompiles/re-embeds.
		let spv_unchanged = fs::read(&spv_out_path).map(|old| old == spv_bytes).unwrap_or(false);
		if !spv_unchanged {
			fs::write(&spv_out_path, &spv_bytes).unwrap();
		}

		// Interface fingerprint for macro recompilation tracking (see
		// `iface_fingerprint`); write-if-changed keeps mtimes stable
		// across body-only shader edits.
		let fingerprint = format!("{:016x}\n", iface_fingerprint(&spv_words));
		write_if_changed(&format!("{out_dir}/{stem}.iface"), fingerprint.as_bytes());

		// 3. Wrap .spv in an object file exposing _binary_<stem>_spv_start / _end
		// (skipped when the .spv is unchanged and the .o already exists).
		let spv_basename = format!("{stem}.spv");
		let obj_basename = format!("{stem}_spv.o");
		if !spv_unchanged || !Path::new(&format!("{out_dir}/{obj_basename}")).exists() {
			let status = Command::new("ld").current_dir(&out_dir).args(["-r", "-b", "binary", "-o", &obj_basename, &spv_basename]).status().expect("Failed to run ld to embed SPIR-V");
			assert!(status.success());
		}

		println!("cargo:rustc-link-arg={out_dir}/{obj_basename}");
	}
}
