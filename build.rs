use std::{fs, path::Path};

fn main() {
	println!("cargo:rerun-if-changed=build.rs");

	// Shader compilation lives in the iso-hex-shaders crate (own build
	// script, watches ../../shaders). Its outputs are located exactly via
	// the build-dependency's OUT_DIR const; point shader! invocations at
	// them via SHADER_OUT_DIR and watch the .iface fingerprints here, so
	// interface edits recompile this crate through the macro's
	// include_bytes! tracking consts. (Body-only edits still recompile
	// this crate today: cargo dirties dependents when a build-dependency
	// rebuilds, regardless of fingerprint stability — see the cargo
	// build-output fingerprinting proposal.)
	let shader_out_dir = Path::new(iso_hex_shaders::OUT_DIR);
	println!("cargo:rustc-env=SHADER_OUT_DIR={}", shader_out_dir.display());

	// Derive stems from the compiled objects present (the shaders build
	// script is the authority on which shaders exist).
	let mut stems: Vec<String> = Vec::new();
	for entry in fs::read_dir(shader_out_dir).expect("iso-hex-shaders OUT_DIR exists (build-dependency built first)").flatten() {
		if let Some(stem) = entry.file_name().to_str().and_then(|n| n.strip_suffix("_spv.o")) {
			stems.push(stem.to_string());
		}
	}
	stems.sort();
	for stem in stems {
		println!("cargo:rerun-if-changed={}", shader_out_dir.join(format!("{stem}.iface")).display());
		// Link the ld-embedded SPIR-V objects (_binary_<stem>_spv symbols).
		println!("cargo:rustc-link-arg={}", shader_out_dir.join(format!("{stem}_spv.o")).display());
	}
}
