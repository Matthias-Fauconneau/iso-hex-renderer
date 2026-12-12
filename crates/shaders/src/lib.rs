//! Shader compilation outputs for the renderer: this crate's `build.rs`
//! compiles `../../shaders/*.wgsl` with naga into `$OUT_DIR` (`.spv`,
//! `.iface` interface fingerprints, and ld-embedded `.o` objects exposing
//! `_binary_<stem>_spv_start/_end`).
//!
//! The renderer crate depends on this one as a build-dependency: its own
//! build script reads [`OUT_DIR`] from this lib (exact path, no
//! discovery), exports it as `SHADER_OUT_DIR` for
//! `vulkano_spirv::shader!` reflection, watches only the `.iface`
//! fingerprints, and links the `.o` objects.
//!
//! Keeping shader compilation in its own package means WGSL edits rerun
//! only this build script (plus a relink): the renderer's own build script
//! never watches `shaders/`, so body-only shader edits don't recompile the
//! renderer crate. Interface edits still do, via the `.iface`
//! `include_bytes!` tracking consts the macro emits (stable mtimes across
//! body-only edits thanks to write-if-changed).

/// This crate's build-output directory (where `build.rs` writes the
/// compiled `.spv`/`.iface`/`.o` files), for the renderer build script
/// to consume via its build-dependency on this crate.
pub const OUT_DIR: &str = env!("OUT_DIR");
