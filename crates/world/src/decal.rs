//! Procedural ground-decal textures (halophyte swales, mangrove mud, intertidal
//! turf algae, dwarf seagrass) generated on the CPU at load time.

use super::procedural::fbm2;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
	t * t * (3. - 2. * t)
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
	let c = c.clamp(0., 1.);
	let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1. / 2.4) - 0.055 };
	(s * 255. + 0.5).clamp(0., 255.) as u8
}

/// Generate a procedural `width x height` RGBA8 sRGB damp halophyte swale silt decal.
pub fn generate_swale_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f32 + 0.5) / height as f32 * 2. - 1.;
		for px in 0..width {
			let u = (px as f32 + 0.5) / width as f32 * 2. - 1.;

			let warp_x = fbm2(u * 2.2 - 1.5, v * 2.2 + 4.3, seed ^ 0xA1, 3) * 0.28;
			let warp_y = fbm2(u * 2.2 + 5.1, v * 2.2 - 2.9, seed ^ 0xB2, 3) * 0.28;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 5.8 + 2.1, v * 5.8 - 1.4, seed ^ 0xC3, 3) * 0.12;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.58, 0.95, edge);
			let core_t = 1. - smoothstep(0.35, 0.68, edge);
			let mottle = fbm2(u * 12., v * 12., seed ^ 0xD4, 2) * 0.03;

			// Damp olive-grey rim -> pale cream evaporite sabkha salt-pan crust core
			let rim_rgb = [0.24 + mottle, 0.23 + mottle, 0.18 + mottle];
			let core_rgb = [0.62 + mottle, 0.59 + mottle, 0.52 + mottle];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB dark organic mangrove mud decal for submerged nearshore beds.
pub fn generate_mangrove_mud_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f32 + 0.5) / height as f32 * 2. - 1.;
		for px in 0..width {
			let u = (px as f32 + 0.5) / width as f32 * 2. - 1.;

			let warp_x = fbm2(u * 2.1 + 1.9, v * 2.1 - 3.7, seed ^ 0xE1, 3) * 0.30;
			let warp_y = fbm2(u * 2.1 - 4.3, v * 2.1 + 2.5, seed ^ 0xE2, 3) * 0.30;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 6.2 - 1.3, v * 6.2 + 2.8, seed ^ 0xE3, 3) * 0.14;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.55, 0.96, edge);
			let core_t = 1. - smoothstep(0.30, 0.70, edge);
			let mottle = fbm2(u * 10.5, v * 10.5, seed ^ 0xE4, 2) * 0.025;

			// Dark anoxic mangrove silt core with olive-brown organic rim
			let rim_rgb = [0.095 + mottle, 0.082 + mottle, 0.058 + mottle];
			let core_rgb = [0.036 + mottle, 0.032 + mottle, 0.024 + mottle];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB intertidal green & brown turf algae scum decal
/// (filamentous *Enteromorpha*/*Ulva* and turf *Dictyota*/*Padina* waterline staining).
pub fn generate_turf_algae_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f32 + 0.5) / height as f32 * 2. - 1.;
		for px in 0..width {
			let u = (px as f32 + 0.5) / width as f32 * 2. - 1.;

			let warp_x = fbm2(u * 2.6 + 2.3, v * 2.6 - 1.7, seed ^ 0xA401, 3) * 0.28;
			let warp_y = fbm2(u * 2.6 - 3.9, v * 2.6 + 2.1, seed ^ 0xA402, 3) * 0.28;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 8.5 + 1.4, v * 8.5 - 2.9, seed ^ 0xA403, 3) * 0.16;
			let edge = r + detail;

			let alpha = (1. - smoothstep(0.48, 0.94, edge)) * (0.65 + 0.35 * smoothstep(-0.2, 0.4, fbm2(u * 5.2, v * 5.2, seed ^ 0xA404, 2)));
			let green_t = smoothstep(-0.18, 0.28, fbm2(u * 6.4 - 1.1, v * 6.4 + 3.2, seed ^ 0xA405, 3));
			let filament = fbm2(u * 18.0 + warp_x * 4.0, v * 18.0 + warp_y * 4.0, seed ^ 0xA406, 2) * 0.025;

			// Dark brown turf (Dictyota/Padina) -> olive-green filamentous scum (Enteromorpha/Ulva)
			let brown_rgb = [0.072 + filament, 0.062 + filament, 0.024 + filament * 0.5];
			let olive_rgb = [0.095 + filament, 0.135 + filament, 0.028 + filament * 0.5];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(brown_rgb[0] + (olive_rgb[0] - brown_rgb[0]) * green_t);
			out[idx + 1] = linear_to_srgb_u8(brown_rgb[1] + (olive_rgb[1] - brown_rgb[1]) * green_t);
			out[idx + 2] = linear_to_srgb_u8(brown_rgb[2] + (olive_rgb[2] - brown_rgb[2]) * green_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB dwarf seagrass meadow carpet decal
/// (*Halodule uninervis* / *Halophila ovalis*) for shallow muddy-sand pockets.
pub fn generate_seagrass_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f32 + 0.5) / height as f32 * 2. - 1.;
		for px in 0..width {
			let u = (px as f32 + 0.5) / width as f32 * 2. - 1.;

			let warp_x = fbm2(u * 1.8 + 4.1, v * 1.8 - 2.2, seed ^ 0x5E01, 3) * 0.30;
			let warp_y = fbm2(u * 1.8 - 2.8, v * 1.8 + 3.6, seed ^ 0x5E02, 3) * 0.30;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 4.8 + 1.1, v * 4.8 - 1.9, seed ^ 0x5E03, 3) * 0.14;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.54, 0.96, edge);
			let core_t = 1. - smoothstep(0.25, 0.72, edge);
			let blades = fbm2(u * 15.0 + warp_x * 3.0, v * 15.0 + warp_y * 3.0, seed ^ 0x5E04, 2) * 0.022;

			// Soft emerald dwarf seagrass carpet with slightly warmer sandy-olive edges
			let rim_rgb = [0.062 + blades, 0.155 + blades, 0.068 + blades * 0.6];
			let core_rgb = [0.028 + blades, 0.142 + blades, 0.058 + blades * 0.6];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}
