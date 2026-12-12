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
