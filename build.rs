use std::{env, fs, path::Path, process::Command};

fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let shader_dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");

    for entry in fs::read_dir(shader_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let wgsl_src = fs::read_to_string(&path).unwrap();

        // 1. Parse & validate WGSL with naga
        let module = naga::front::wgsl::parse_str(&wgsl_src)
            .unwrap_or_else(|e| panic!("WGSL parse error in {stem}.wgsl:\n{}", e.emit_to_string(&wgsl_src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();

        // 2. Emit SPIR-V binary
        let spv_words = naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options::default(),
            None,
        )
        .unwrap();
        let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        // Write .spv to target dir (so vulkano_spirv::shader! can reflect on it)
        let spv_path = format!("{out_dir}/{stem}.spv");
        fs::write(&spv_path, &spv_bytes).unwrap();

        // 3. Wrap .spv in an object file exposing _binary_<stem>_spv_start / _end
        let obj_path = format!("{out_dir}/{stem}_spv.o");
        let status = Command::new("ld")
            .args(["-r", "-b", "binary", "-o", &obj_path, &spv_path])
            .status()
            .expect("Failed to run ld to embed SPIR-V");
        assert!(status.success());

        // Note: ld -r -b binary names symbols after the full input path; using objcopy or
        // running ld inside OUT_DIR keeps symbol names clean (_binary_<stem>_spv_start)
        println!("cargo:rustc-link-arg={obj_path}");
    }
}
