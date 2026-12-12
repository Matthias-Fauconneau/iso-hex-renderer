# vulkano-spirv

Build-time reflection of SPIR-V shader interfaces into Rust types.

## The footgun this prevents

Hand-writing a Rust mirror of a WGSL uniform block is a silent-corruption
trap: WGSL lays out `vec4` members at 16-byte alignment, while a
`#[repr(C)]` Rust struct of `[f32; 4]` arrays packs them at 4-byte
alignment. Any field after a run of scalars lands at the wrong offset,
the shader reads shifted garbage (e.g. a `vec4` UV transform missing its
padding reads the *next* field's bytes), and nothing fails — no compile
error, no validation error, just wrong values at runtime. This happened
in practice: a hand-mirrored `WaterPlaneUniforms` without the 4-byte pad
before its `vec4` fed garbage biome UVs to the water pass.

This crate removes the mirror entirely: `shader!(name)` reflects the
SPIR-V your `build.rs` already produced and generates the Rust structs,
with **explicit padding fields computed from the SPIR-V `Offset`
decorations** so the generated `#[repr(C)]` layout matches the shader
layout byte for byte, plus a compile-time `size_of` assert per struct.
If the layouts ever disagree, the build fails — loudly, at compile time.

## Usage

1. Compile WGSL to SPIR-V in `build.rs` with naga (no shaderc needed)
   and write `<name>.spv` into `OUT_DIR` (e.g.
   `shaders/water_plane.wgsl` → `$OUT_DIR/water_plane.spv`). Keep the
   `DEBUG` writer flag so struct/member names survive for reflection.
2. In Rust, invoke the macro in a module:

   ```rust
   #[allow(dead_code)]
   pub mod generated {
       pub mod water_plane {
           vulkano_spirv::shader!(water_plane);
       }
   }
   pub use generated::water_plane::WaterPlaneUniforms;
   ```

   Every struct in the shader (`Uniforms`, `GroundDecal`, …) is generated
   as `#[repr(C)] #[derive(Clone, Copy, Default, BufferContents)]`
   (plus `Vertex` when the struct is literally named `Vertex`), with
   `_spv_pad<N>` fields filling alignment gaps and a tail pad rounding
   the size up to the struct alignment. Structs without `Offset`
   decorations (vertex inputs) are emitted unpadded, as before.

3. Use the generated types wherever the hand-written mirrors used to be.
   Construction sites add `..Default::default()` for the generated pads.

## Notes

- This crate only does reflection; module loading/linking helpers live
  in the `ui` crate's `vulkan.rs` (`shader!` there wraps this crate and
  the linked `_binary_<name>_spv` symbols from `build.rs`).
- Types are mapped structurally: `f32`/`u32`/`f16`/`bool→u32`, vectors
  and matrices to fixed-size arrays, named structs by reference.
  Unsupported types fail the macro expansion with a panic naming the
  offending instruction — extend `type_size_align`/`type` in
  `src/lib.rs` when new shader types appear.
- The layout computation (`struct_layout`) honours `Offset`,
  `ArrayStride`, and `MatrixStride` decorations and asserts the result
  (`size_of::<T>() == <spv size>`) in the consuming crate, so a generator
  or layout-rule change that breaks parity fails the build instead of
  corrupting uniforms at runtime.
