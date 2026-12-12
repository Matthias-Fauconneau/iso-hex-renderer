#![feature(slice_from_ptr_range)] // shader!(..) macro expands to slice::from_ptr_range

pub mod app;
pub mod batch;
pub mod cli;
pub mod headless;
pub mod modes;
pub mod renderer;

/// Renderer-agnostic procedural world generation (own workspace crate so tools
/// can build worlds without pulling in Vulkan or shaders).
pub use iso_hex_world as world;

// Shader compilation lives in the build-dependency `iso-hex-shaders`
// crate (see `crates/shaders`): its build script compiles
// `shaders/*.wgsl` and exports `SHADER_OUT_DIR`, so WGSL edits rerun
// only that build script — this crate's fingerprint inputs (the
// `.iface` tracking consts) stay stable across body-only edits.
