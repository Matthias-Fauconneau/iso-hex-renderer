use std::{env, fs, path::Path, process::Command};

/// Size of the bindless sampled-image array shared by all shaders and the Rust descriptor layouts. WGSL fixes array sizes at compile time, so this is the single source of truth: it is substituted for the `BINDLESS_TEXTURES` token in `shaders/*.wgsl` and exported to Rust as `MAX_BINDLESS_TEXTURES`.
const BINDLESS_TEXTURES: u32 = 8192;

fn main() {
	let out_dir = env::var("OUT_DIR").unwrap();
	let shader_dir = Path::new("shaders");
	println!("cargo:rerun-if-changed=shaders");
	println!("cargo:rerun-if-changed=build.rs");
	fs::write(format!("{out_dir}/bindless.rs"), format!("pub const MAX_BINDLESS_TEXTURES: u32 = {BINDLESS_TEXTURES};\n")).unwrap();

	for entry in fs::read_dir(shader_dir).unwrap() {
		let path = entry.unwrap().path();
		if path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
			continue;
		}
		let stem = path.file_stem().unwrap().to_str().unwrap();
		let wgsl_src = fs::read_to_string(&path).unwrap().replace("BINDLESS_TEXTURES", &BINDLESS_TEXTURES.to_string());

		// 1. Parse & validate WGSL with naga
		let module = naga::front::wgsl::parse_str(&wgsl_src).unwrap_or_else(|e| panic!("WGSL parse error in {stem}.wgsl:\n{}", e.emit_to_string(&wgsl_src)));
		let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();

		// 2. Emit SPIR-V binary (keep DEBUG names so vulkano vertex reflection & vulkano-spirv work in release)
		let mut spv_options = naga::back::spv::Options::default();
		spv_options.flags.remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
		spv_options.flags |= naga::back::spv::WriterFlags::DEBUG;
		let spv_words = naga::back::spv::write_vec(&module, &info, &spv_options, None).unwrap();
		let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

		// Write .spv to target dir (so vulkano_spirv::shader! can reflect on it)
		let spv_path = format!("{out_dir}/{stem}.spv");
		fs::write(&spv_path, &spv_bytes).unwrap();

		// 3. Wrap .spv in an object file exposing _binary_<stem>_spv_start / _end
		let spv_file = format!("{stem}.spv");
		let obj_file = format!("{stem}_spv.o");
		let status = Command::new("ld").current_dir(&out_dir).args(["-r", "-b", "binary", "-o", &obj_file, &spv_file]).status().expect("Failed to run ld to embed SPIR-V");
		assert!(status.success());

		println!("cargo:rustc-link-arg={out_dir}/{obj_file}");
	}
}
