/// Size of the bindless sampled-image array shared by all shaders and the
/// Rust descriptor layouts. WGSL fixes array sizes at compile time, so
/// this is the single source of truth: `crates/shaders/build.rs`
/// substitutes it for the `BINDLESS_TEXTURES` token in `shaders/*.wgsl`,
/// and the renderer (`src/renderer/mod.rs`) `include!`s this file
/// directly for its descriptor layouts.
pub const BINDLESS_TEXTURES: u32 = 8192;
