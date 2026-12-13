use crate::catalogue::GLB_TO_WORLD_SCALE;

pub const DEFAULT_WORLD_RADIUS: i32 = 7;
/// Vertical step height in GLB units (`STEP_H = 1.25` in `assets/slope/common.ulam`).
pub const SLOPE_STEP_H_GLB: f32 = 1.25;
/// Vertical step height in world space (`SLOPE_STEP_H_GLB * sqrt(3) / 12`).
pub const SLOPE_STEP_H_WORLD: f32 = SLOPE_STEP_H_GLB * GLB_TO_WORLD_SCALE;

/// Axial neighbor offsets in clockwise screen order:
/// 0: E  (+1,  0)
/// 1: SE (+1, -1)
/// 2: SW ( 0, -1)
/// 3: W  (-1,  0)
/// 4: NW (-1, +1)
/// 5: NE ( 0, +1)
pub const HEX_DIRS: [(i32, i32); 6] = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)];

#[derive(Clone)]
pub struct HexCell {
	pub q: i32,
	pub r: i32,
	pub world_pos: [f32; 3],
	pub variant_index: usize,
	pub yaw_index: usize,
	pub caster_height: f32,
	pub decal_slice: u32,
}

/// Rotate a 6-bit mask left (clockwise in screen-space yaw) by `steps` (mod 6).
#[inline]
pub fn rot6_left(mask: u8, steps: usize) -> u8 {
	let s = (steps % 6) as u32;
	let m = mask & 0b11_1111;
	((m << s) | (m >> ((6 - s) % 6))) & 0b11_1111
}

/// Rotate axial coordinates `(q, r)` clockwise on screen by `steps * 60°`.
#[cfg(test)]
#[inline]
pub fn rotate_axial_cw(q: i32, r: i32, steps: usize) -> (i32, i32) {
	let mut vq = q;
	let mut vr = r;
	for _ in 0..(steps % 6) {
		(vq, vr) = (vq + vr, -vq);
	}
	(vq, vr)
}

/// Compute the `W-W` vertex mask (a vertex `v` is `W` if both adjacent edges `v` and `(v+1)%6` are `W`).
#[inline]
pub fn ww_vertex_mask(edge_mask: u8) -> u8 {
	let mut vm = 0u8;
	for v in 0..6 {
		let e0 = (edge_mask >> v) & 1 != 0;
		let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
		if e0 && e1 {
			vm |= 1 << v;
		}
	}
	vm
}

/// Compute the vertex mask where any vertex touching at least one `W` edge (`W-W` or `L-W`) is `W`.
#[inline]
pub fn adjacent_water_vertex_mask(edge_mask: u8) -> u8 {
	let mut vm = 0u8;
	for v in 0..6 {
		let e0 = (edge_mask >> v) & 1 != 0;
		let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
		if e0 || e1 {
			vm |= 1 << v;
		}
	}
	vm
}
