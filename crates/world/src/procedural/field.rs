use super::*;

impl super::ProceduralWorld {
	/// Shared terrain elevation and channel factor `(elev, chan_factor)` for both `Strait` and `Archipelago`.
	pub fn sample_water_field(&self, x: f32, z: f32) -> (f32, f32) { self.sample_water_field_inner(x, z, true, true) }

	/// Water field with sand bars optionally excluded (bar-contribution probes).
	pub(super) fn sample_water_field_inner(&self, x: f32, z: f32, include_bars: bool, include_islet: bool) -> (f32, f32) {
		let p = &self.params;
		let wx = x + fbm2(x * p.water_warp_scale + 11.3, z * p.water_warp_scale - 7.1, p.seed ^ 0xA1, 2) * p.water_warp_amp;
		let wz = z + fbm2(x * p.water_warp_scale - 5.7, z * p.water_warp_scale + 19.4, p.seed ^ 0xB2, 2) * p.water_warp_amp;
		let base_elev = fbm2(wx * p.water_elev_scale + 3.1, wz * p.water_elev_scale - 2.4, p.seed ^ 0xC3, 3);

		match p.layout {
			WorldLayout::Reference => {
				// Hand-authored geography from the runtime definition:
				// analytic coasts + delta bulges + islet bump, small fbm
				// detail inland. Rivers contribute chan_factor only;
				// actual channel tiles come from the designed graph.
				// with_params_and_align guarantees a definition; this
				// fallback keeps the sampler panic-free regardless.
				let fallback_def;
				let def = match &p.reference {
					Some(def) => def,
					None => {
						fallback_def = ReferenceWorldDef::default();
						&fallback_def
					}
				};
				// Axis coordinates: s along the strait, t across it toward the far shore. Centreline and bulges are defined in this frame; islets/bars/rivers below are authored in world coordinates.
				let (sin_a, cos_a) = def.strait_angle_deg.to_radians().sin_cos();
				let s = x * cos_a + z * sin_a;
				let t = -x * sin_a + z * cos_a;
				let tc = def.strait_center_offset + def.strait_slope * s + def.strait_curve * (s * 0.02).sin();
				let delta_bulge: f32 = def.coast_bulges.iter().map(|bulge| bulge.protrusion * (-(((s - bulge.along) / bulge.width).powi(2))).exp()).sum();
				let coast_n = tc - def.half_width + delta_bulge;
				let coast_s = tc + def.half_width;
				let d = if t < coast_n {
					coast_n - t
				} else if t > coast_s {
					t - coast_s
				} else {
					-(t - coast_n).min(coast_s - t)
				};
				let detail = fbm2(wx * 0.05 + 3.1, wz * 0.05 - 2.4, p.seed ^ 0xC3, 3) * 0.10 * smoothstep(-1.0, 2.5, d)
					+ fbm2(wx * 0.11 + 9.1, wz * 0.11 - 4.2, p.seed ^ 0xBEEF, 2) * 0.15 * smoothstep(-0.5, 2.5, d);
				let mut elev = lerp(-0.55, 0.34, smoothstep(-2.5, 9.5, d)) + detail;
				// Shallow shelf plateau: keep the nearshore seabed just
				// below the water threshold across `shelf_width`, then
				// drop to deep water. The water pass reads this as a wide
				// turquoise reef band instead of a sharp deep drop-off.
				if def.shelf_width > 0.0 {
					let shelf = lerp(-0.55, def.shelf_depth, smoothstep(-(2.5 + def.shelf_width), -1.0, d));
					elev = elev.max(shelf);
				}
				if include_islet {
				for islet in &def.islets {
					// Irregular silhouette: warp the sample point (seeded fbm)
					// so the bump and its reef shelf follow an amoeba contour
					// instead of radial discs (plus-sign hexes, perfect
					// elliptical halo).
					let iwx = x + fbm2(x * 0.275 + 7.7, z * 0.275 - 3.1, p.seed ^ 0x1517, 3) * 1.2;
					let iwz = z + fbm2(x * 0.275 - 9.4, z * 0.275 + 5.9, p.seed ^ 0x1517, 3) * 1.2;
					let dist = ((iwx - islet.x).powi(2) + (iwz - islet.z).powi(2)).sqrt();
					elev += islet.height * (1. - smoothstep(islet.radius * 0.55, islet.radius * 1.05, dist));
					if def.islet_shelf_width > 0.0 {
						let reef = lerp(def.shelf_depth, -0.55, smoothstep(islet.radius, islet.radius + def.islet_shelf_width, dist));
						elev = elev.max(reef);
					}
				}
				}
				if include_bars {
					for bar in &def.bars {
						// Elliptical spit bar: major axis along `angle_deg`.
						let (sin_a, cos_a) = bar.angle_deg.to_radians().sin_cos();
						let dx = x - bar.x;
						let dz = z - bar.z;
						let u = dx * cos_a + dz * sin_a;
						let v = -dx * sin_a + dz * cos_a;
						let aspect = bar.aspect.max(1.0);
						let q = ((u / (bar.radius * aspect)).powi(2) + (v / bar.radius).powi(2)).sqrt();
						elev += bar.height * (1. - smoothstep(0.55, 1.05, q));
					}
				}
				let mut d2min = f32::INFINITY;
				for river in &def.rivers {
					for w in river.points.windows(2) {
						let (ax, az) = (w[0][0], w[0][1]);
						let (bx, bz) = (w[1][0], w[1][1]);
						let abx = bx - ax;
						let abz = bz - az;
						let len2 = abx * abx + abz * abz;
						let tt = if len2 > 1e-9 { (((x - ax) * abx + (z - az) * abz) / len2).clamp(0., 1.) } else { 0. };
						let dx = x - (ax + abx * tt);
						let dz = z - (az + abz * tt);
						d2min = d2min.min(dx * dx + dz * dz);
					}
				}
				// Fade chan influence into deep water so shelf tint
				// along drowned channel extensions dissolves offshore
				// instead of ending in rectangles at polyline ends.
				// The factor is floored above 0: reference channels are
				// carved by bab tile geometry, never field-classified
				// water (`chan_factor <= 0` in `is_water_at` would punch
				// water holes where authored courses converge).
				let deep_fade = 1. - smoothstep(p.water_elev_threshold - 0.14, p.water_elev_threshold - 0.02, elev);
				let chan_factor = ((d2min.sqrt() / 1.15).clamp(0., 1.)).max(deep_fade).max(1e-6);
				(elev, chan_factor)
			},
			WorldLayout::Archipelago => {
				let c1 = fbm2(wx * p.channel1_scale + 0.4, wz * p.channel1_scale - 0.8, p.seed ^ 0xD4, 2).abs();
				let c2 = fbm2(wx * p.channel2_scale - 17.2, wz * p.channel2_scale + 9.6, p.seed ^ 0xE5, 2).abs();
				let c_min = (c1 - p.channel1_width).min(c2 - p.channel2_width);
				let chan_factor = (c_min / 0.08).clamp(0., 1.);
				(base_elev, chan_factor)
			},
			WorldLayout::Strait => {
				// Gently tilted meandering strait with a few islands and solid mainlands on both sides.
				let (sin_a, cos_a) = 0.35f32.sin_cos();
				let wu = wx * cos_a + wz * sin_a;
				let wv = -wx * sin_a + wz * cos_a;
				let center_0 = fbm2(4.7, 1.3, p.seed ^ 0x57A1, 2);
				let center = (fbm2(wu * 0.022 + 4.7, 1.3, p.seed ^ 0x57A1, 2) - center_0) * 14.0;
				let half_width = 9.0 + fbm2(wu * 0.032 - 3.1, 8.9, p.seed ^ 0x57B2, 2) * 3.5;
				let dist = (wv - center).abs();
				let shore_t = smoothstep(half_width - 2.5, half_width + 4.5, dist);
				let mid_strait = 1. - smoothstep(half_width * 0.35, half_width * 0.85, dist);

				let island_n = fbm2(wx * 0.095 - 4.2, wz * 0.095 + 8.9, p.seed ^ 0x151A, 3);
				let island_boost = ((island_n - 0.11) / 0.18).clamp(0., 1.) * 0.70 * mid_strait;
				let elev = lerp(-0.48, 0.28, shore_t) + base_elev * 0.36 + island_boost;
				(elev, 1.)
			},
		}
	}

	pub(super) fn coast_elev_from_field(&self, (elev, chan_factor): (f32, f32)) -> (f32, f32) {
		let coast_elev = ((elev - self.params.water_elev_threshold) / 0.28).clamp(0., 1.);
		(coast_elev, coast_elev * chan_factor)
	}

	/// Low-frequency sinuous coastal/supratidal swale moisture mask in `[0, 1]`.
	pub fn sample_swale_factor(&self, x: f32, z: f32) -> f32 { self.swale_factor_from_field(x, z, self.sample_water_field(x, z)) }

	pub(super) fn swale_factor_from_field(&self, x: f32, z: f32, field: (f32, f32)) -> f32 {
		let p = &self.params;
		let (_, coast_factor) = self.coast_elev_from_field(field);
		// Active in coastal / supratidal zone (fades out deep inland)
		let zone = (1. - ((coast_factor - 0.15) / 0.70).clamp(0., 1.)).clamp(0., 1.);
		let wx = x + fbm2(x * 0.09 + 2.3, z * 0.09 - 4.1, p.seed ^ 0x51A0, 2) * 2.5;
		let wz = z + fbm2(x * 0.09 - 3.9, z * 0.09 + 1.7, p.seed ^ 0x51B1, 2) * 2.5;
		let ridge = 1. - (fbm2(wx * 0.085 + 7.1, wz * 0.085 - 6.3, p.seed ^ 0x51C2, 3).abs() / 0.35).clamp(0., 1.);
		(zone * ridge).clamp(0., 1.) as f32
	}

	pub fn sample_biome_savanna_factor(&self, x: f32, z: f32) -> f32 { self.biome_savanna_factor_from_field(x, z, self.sample_water_field(x, z)) }

	fn min_dist_to_mud_segments(&self, x: f32, z: f32) -> Option<f32> {
		if self.mud_segments.is_empty() {
			return None;
		}
		let mut d2min = f32::INFINITY;
		for &(ax, az, bx, bz) in &self.mud_segments {
			let abx = bx - ax;
			let abz = bz - az;
			let len2 = abx * abx + abz * abz;
			let tt = if len2 > 1e-9 { (((x - ax) * abx + (z - az) * abz) / len2).clamp(0., 1.) } else { 0. };
			let dx = x - (ax + abx * tt);
			let dz = z - (az + abz * tt);
			d2min = d2min.min(dx * dx + dz * dz);
		}
		Some(d2min.sqrt())
	}

	pub(super) fn biome_savanna_factor_from_field(&self, x: f32, z: f32, field: (f32, f32)) -> f32 {
		let p = &self.params;
		let (_, coast_factor) = self.coast_elev_from_field(field);
		let n = (fbm2(x * 0.055 + 3.7, z * 0.055 - 5.1, p.seed ^ 0xF7, 3) * 0.5 + 0.5).clamp(0., 1.);
		let wadi_moisture = match self.min_dist_to_mud_segments(x, z) {
			Some(d_wadi) => (coast_factor * (1. - smoothstep(2.5, 11.5, d_wadi))).max(coast_factor * 0.20),
			None => coast_factor,
		};
		let base = (wadi_moisture * 0.68 + n * 0.32).clamp(0., 1.);
		let swale = self.swale_factor_from_field(x, z, field) as f32;
		(base * (1. - swale * 0.45)).clamp(0., 1.) as f32
	}

	pub fn build_biome_map(cells: &[HexCell], world: Option<&Self>, size: u32, short_wavelength: bool) -> (Vec<u8>, [f32; 4]) {
		let mut min_x = f32::INFINITY;
		let mut max_x = f32::NEG_INFINITY;
		let mut min_z = f32::INFINITY;
		let mut max_z = f32::NEG_INFINITY;
		for c in cells {
			min_x = min_x.min(c.world_pos[0]);
			max_x = max_x.max(c.world_pos[0]);
			min_z = min_z.min(c.world_pos[2]);
			max_z = max_z.max(c.world_pos[2]);
		}
		if !min_x.is_finite() {
			min_x = -2.;
			max_x = 2.;
			min_z = -2.;
			max_z = 2.;
		}
		let pad = 2f32;
		min_x -= pad;
		max_x += pad;
		min_z -= pad;
		max_z += pad;
		if let (Some(w), false) = (world, short_wavelength) {
			return w.build_biome_map_cached(min_x as f32, max_x as f32, min_z as f32, max_z as f32, size);
		}
		let span_x = (max_x - min_x).max(1.);
		let span_z = (max_z - min_z).max(1.);
		let world_to_biome_uv = [1. / span_x, 1. / span_z, -min_x / span_x, -min_z / span_z];
		let mut data = vec![0u8; (size * size * 4) as usize];
		let freq = if short_wavelength { 0.45 } else { 0.055 };
		// One water-field evaluation per pixel feeds savanna/shelf/mud.
		// Rows are independent pure sampling — parallelize across them.
		data.par_chunks_mut((size * 4) as usize)
			.enumerate()
			.for_each(|(py, row)| {
				let v = (py as f32 + 0.5) / size as f32;
				let z = min_z as f32 + v * span_z as f32;
				for (px, texel) in row.chunks_exact_mut(4).enumerate() {
					let u = (px as f32 + 0.5) / size as f32;
					let x = min_x as f32 + u * span_x as f32;
					let field = world.map(|w| w.sample_water_field(x, z));
					let t = match (world.zip(field), short_wavelength) {
						(Some((w, field)), false) => w.biome_savanna_factor_from_field(x, z, field),
						(_, true) => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 2.2 + 0.5).clamp(0., 1.) as f32,
						_ => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 0.5 + 0.5).clamp(0., 1.) as f32,
					};
					let shelf = world.zip(field).map_or(0., |(w, field)| w.coastal_shelf_factor_from_field(x, z, field));
					let mud = world.zip(field).map_or(0., |(w, field)| w.mud_factor_from_field(x, z, field));
					let sand = world.zip(field).map_or(0., |(w, field)| w.sand_factor_from_field(x, z, field));
					texel[0] = (t * 255. + 0.5).clamp(0., 255.) as u8;
					texel[1] = (shelf * 255. + 0.5).clamp(0., 255.) as u8;
					texel[2] = (mud * 255. + 0.5).clamp(0., 255.) as u8;
					texel[3] = (sand * 255. + 0.5).clamp(0., 255.) as u8;
				}
			});
		(data, world_to_biome_uv)
	}

	/// World-space biome map whose texels sit on a power-of-two lattice (per axis), so that extending
	/// the world between rebuilds reuses every previously computed texel and only evaluates new ones.
	/// The window covers `[min, max]` at the coarsest lattice step that fits in `size` texels.
	pub(super) fn build_biome_map_cached(&self, min_x: f32, max_x: f32, min_z: f32, max_z: f32, size: u32) -> (Vec<u8>, [f32; 4]) {
		/// Finest texel step in world units (2^-5).
		const BASE_STEP: f32 = 1. / 32.;
		// Smallest level whose window of `size` texels covers the span plus one texel of alignment slack.
		let level_for = |span: f32| -> u32 {
			let mut level = 0;
			while (size as f32 - 1.) * BASE_STEP * ((1u32 << level) as f32) < span {
				level += 1;
			}
			level
		};
		let (level_x, level_z) = (level_for(max_x - min_x), level_for(max_z - min_z));
		let (step_x, step_z) = (BASE_STEP * (1u32 << level_x) as f32, BASE_STEP * (1u32 << level_z) as f32);
		let (ix0, iz0) = ((min_x / step_x).floor() as i32, (min_z / step_z).floor() as i32);

		let mut caches = lock_unpoisoned(&self.biome_cache);
		// Bound memory when panning far: drop all levels once the cache is very large.
		if caches.values().map(HashMap::len).sum::<usize>() > 4_000_000 {
			caches.clear();
		}
		let cache = caches.entry((level_x, level_z, self.mud_epoch)).or_default();
		// Collect misses first (cheap lookups), evaluate them in parallel
		// (pure field sampling), then insert and assemble serially.
		let mut missing: Vec<(i32, i32)> = Vec::new();
		for py in 0..size {
			for px in 0..size {
				let key = (ix0 + px as i32, iz0 + py as i32);
				if !cache.contains_key(&key) {
					missing.push(key);
				}
			}
		}
		let computed: Vec<((i32, i32), [u8; 4])> = missing
			.par_iter()
			.map(|&(ix, iz)| {
				let x = ((ix) as f32 + 0.5) * step_x;
				let z = ((iz) as f32 + 0.5) * step_z;
				let field = self.sample_water_field(x, z);
				let t = self.biome_savanna_factor_from_field(x, z, field);
				let shelf = self.coastal_shelf_factor_from_field(x, z, field);
				let mud = self.mud_factor_from_field(x, z, field);
				let sand = self.sand_factor_from_field(x, z, field);
				((ix, iz), [(t * 255. + 0.5).clamp(0., 255.) as u8, (shelf * 255. + 0.5).clamp(0., 255.) as u8, (mud * 255. + 0.5).clamp(0., 255.) as u8, (sand * 255. + 0.5).clamp(0., 255.) as u8])
			})
			.collect();
		for (key, value) in computed {
			cache.insert(key, value);
		}
		let mut data = vec![0u8; (size * size * 4) as usize];
		for py in 0..size {
			for px in 0..size {
				let [t, shelf, mud, a] = cache[&(ix0 + px as i32, iz0 + py as i32)];
				let idx = ((py * size + px) * 4) as usize;
				data[idx] = t;
				data[idx + 1] = shelf;
				data[idx + 2] = mud;
				data[idx + 3] = a;
			}
		}
		let (span_x, span_z) = ((size) as f32 * step_x, (size) as f32 * step_z);
		let (x0, z0) = ((ix0) as f32 * step_x, (iz0) as f32 * step_z);
		(data, [(1. / span_x) as f32, (1. / span_z) as f32, (-x0 / span_x) as f32, (-z0 / span_z) as f32])
	}

	/// Organic shallow coastal shelf mask in `[0, 1]` (`1` = shallow nearshore shelf/channel, `0` = deep offshore water).
	pub fn sample_coastal_shelf_factor(&self, x: f32, z: f32) -> f32 { self.coastal_shelf_factor_from_field(x, z, self.sample_water_field(x, z)) }

	pub(super) fn coastal_shelf_factor_from_field(&self, x: f32, z: f32, (elev, chan_factor): (f32, f32)) -> f32 {
		let depth_below = (self.params.water_elev_threshold - elev).max(0.);
		let warp = fbm2(x * 0.16 + 2.3, z * 0.16 - 4.7, self.params.seed ^ 0x54EF_0001, 3) * 0.18
			+ fbm2(x * 0.42 - 5.1, z * 0.42 + 3.9, self.params.seed ^ 0x54EF_0002, 2) * 0.07;
		let elev_shelf = 1. - smoothstep(0.05, 0.34, depth_below + warp);
		let chan_shelf = 1. - smoothstep(0.0, 0.85, chan_factor);
		elev_shelf.max(chan_shelf).clamp(0., 1.) as f32
	}

	/// World-space mud mask in `[0, 1]` derived from the same sources
	/// as tile placement: the river graph (centerline segments — beds
	/// and banks along every reach) and the water field (intertidal
	/// elevation band around the threshold, for delta mudflats).
	/// No per-hex centres: both terms are continuous fields, so mud
	/// contours follow terrain/network geometry, not tile boundaries.
	/// Salt/mud *geometry* still comes from the tiles; this channel
	/// only tints.
	/// Shoreline sand mask in `[0, 1]`: elevation band just above the water
	/// threshold (beaches, sand bars), patchily broken by noise so the
	/// apron does not read as a flat contour line. Stored in the biome
	/// map alpha channel (previously constant 255); terrain shaders mix
	/// toward pale sand where it is high, gated by biome_weight like mud.
	pub(super) fn sand_factor_from_field(&self, x: f32, z: f32, field: (f32, f32)) -> f32 {
		let thr = self.params.water_elev_threshold;
		let elev = field.0;
		let band = smoothstep(thr - 0.04, thr + 0.08, elev) * (1. - smoothstep(thr + 0.24, thr + 0.44, elev));
		let n = (fbm2(x * 0.14 + 3.3, z * 0.14 - 8.8, self.params.seed ^ 0x5A1D, 2) * 0.5 + 0.5).clamp(0., 1.);
		(band * (0.76 + 0.24 * n)).clamp(0., 1.) as f32
	}

	pub(super) fn mud_factor_from_field(&self, x: f32, z: f32, field: (f32, f32)) -> f32 {
		let Some(d_seg) = self.min_dist_to_mud_segments(x, z) else {
			return 0.;
		};
		let thr = self.params.water_elev_threshold;
		let elev = field.0;
		let tidal = smoothstep(thr - 0.15, thr + 0.12, elev) * (1. - smoothstep(thr + 0.45, thr + 1.05, elev));
		let n = (fbm2(x * 0.33 + 7.7, z * 0.33 - 3.9, self.params.seed ^ 0xB10E, 2) * 0.5 + 0.5).clamp(0., 1.);
		let bank = 1. - smoothstep(0.5, 1.5, d_seg);
		let zone = tidal * (1. - smoothstep(1.2, 2.4, d_seg));
		let mud = bank.max(zone).mul_add(0.55 + 0.45 * n, 0.);
		mud.clamp(0., 1.) as f32
	}

	pub(super) fn rebuild_mud_segments(&mut self) {
		self.mud_segments.clear();
		// Via rim midpoints: tint bands follow the actual Bezier endpoints
		// (tilted crossings) instead of centre-to-centre chords.
		let push_seg = |segs: &mut Vec<(f32, f32, f32, f32)>, a: (i32, i32), b: (i32, i32)| {
			let (ax, az) = hex_to_world(a.0, a.1);
			let (bx, bz) = hex_to_world(b.0, b.1);
			let (mx, mz) = ((ax + bx) * 0.5, (az + bz) * 0.5);
			segs.push((ax, az, mx, mz));
			segs.push((mx, mz, bx, bz));
		};
		// All river tiles (estuary subset included): bank mud tint and the
		// below-waterline bed factor follow the whole river network.
		for (&coord, &mask) in &self.river_masks {
			for dir in 0..6 {
				if (mask >> dir) & 1 != 0 {
					push_seg(&mut self.mud_segments, coord, (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1));
				}
			}
		}
		for &coord in &self.mouth_tiles {
			if let Some(&mask) = self.river_masks.get(&coord) {
				for dir in 0..6 {
					if (mask >> dir) & 1 != 0 {
						push_seg(&mut self.mud_segments, coord, (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1));
					}
				}
			}
			let wm = self.water_mask(coord.0, coord.1);
			for dir in 0..6 {
				if (wm >> dir) & 1 != 0 {
					let nb = (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1);
					let (ax, az) = hex_to_world(coord.0, coord.1);
					let (bx, bz) = hex_to_world(nb.0, nb.1);
					self.mud_segments.push((ax, az, (ax + bx) * 0.5, (az + bz) * 0.5));
				}
			}
		}
		self.mud_epoch = self.mud_epoch.wrapping_add(1);
	}

	pub(super) fn is_water_at(&self, x: f32, z: f32) -> bool {
		let (elev, chan_factor) = self.sample_water_field(x, z);
		elev < self.params.water_elev_threshold || chan_factor <= 0.
	}

	pub(super) fn memo_water(&self, level: usize, q: i32, r: i32, compute: impl FnOnce() -> bool) -> bool {
		if let Some(&v) = lock_unpoisoned(&self.water_cache)[level].get(&(q, r)) {
			return v;
		}
		let v = compute();
		lock_unpoisoned(&self.water_cache)[level].insert((q, r), v);
		v
	}

	pub(super) fn is_raw_water(&self, q: i32, r: i32) -> bool {
		self.memo_water(0, q, r, || {
			let (x, z) = hex_to_world(q, r);
			self.is_water_at(x, z)
		})
	}

	pub(super) fn smooth_water_step(center_water: bool, neighbor_water_mask: u8) -> bool {
		let water_count = neighbor_water_mask.count_ones();
		if center_water {
			// Fill 1-hex water pockets (<=1 water neighbor) and 1-hex-wide water channels (2 non-adjacent water neighbors)
			if water_count <= 1 {
				return false;
			}
			if water_count == 2 && (neighbor_water_mask & crate::rot6_left(neighbor_water_mask, 1)) == 0 {
				return false;
			}
			true
		} else {
			// Prune 1-hex islands/peninsula tips (>=5 water neighbors) and 1-hex-wide land bridges (4 water neighbors with non-adjacent land)
			let land_mask = (!neighbor_water_mask) & 0b11_1111;
			let land_count = land_mask.count_ones();
			if land_count <= 1 {
				return true;
			}
			if land_count == 2 && (land_mask & crate::rot6_left(land_mask, 1)) == 0 {
				return true;
			}
			false
		}
	}

	pub(super) fn is_water_pass1(&self, q: i32, r: i32) -> bool {
		self.memo_water(1, q, r, || {
			let center = self.is_raw_water(q, r);
			let mut mask = 0u8;
			for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
				if self.is_raw_water(q + dq, r + dr) {
					mask |= 1 << bit;
				}
			}
			Self::smooth_water_step(center, mask)
		})
	}

	pub(super) fn is_water(&self, q: i32, r: i32) -> bool {
		self.memo_water(2, q, r, || {
			let center = self.is_water_pass1(q, r);
			let mut mask = 0u8;
			for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
				if self.is_water_pass1(q + dq, r + dr) {
					mask |= 1 << bit;
				}
			}
			Self::smooth_water_step(center, mask)
		})
	}

	pub(super) fn water_mask(&self, q: i32, r: i32) -> u8 {
		let mut mask = 0u8;
		for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			if self.is_water(q + dq, r + dr) {
				mask |= 1 << bit;
			}
		}
		mask
	}

	pub(super) fn raw_vert_mask(&self, q: i32, r: i32, edge_mask: u8) -> u8 {
		let (cx, cz) = hex_to_world(q, r);
		let rv = 1.;
		let mut vm = crate::adjacent_water_vertex_mask(edge_mask);
		for v in 0..6 {
			let e0 = (edge_mask >> v) & 1 != 0;
			let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
			if !e0 && !e1 {
				let ang = (v as f32 + 0.5) * std::f32::consts::FRAC_PI_3;
				let vx = cx + ang.cos() * rv;
				let vz = cz + ang.sin() * rv;
				if self.is_water_at(vx, vz) {
					vm |= 1 << v;
				}
			}
		}
		vm
	}

	pub(super) fn corner_nick_mask(&self, q: i32, r: i32, edge_mask: u8) -> u8 {
		let raw_vm = self.raw_vert_mask(q, r, edge_mask);
		if !has_exact_dual_blob_variant(edge_mask, raw_vm) {
			return 0;
		}
		let mut vm = 0u8;
		let base = crate::adjacent_water_vertex_mask(edge_mask);
		for v in 0..6 {
			let bit = 1u8 << v;
			if (raw_vm & bit) == 0 || (base & bit) != 0 {
				continue;
			}
			// Only keep this L-L water corner nick if both neighbors sharing corner `v` also
			// resolve their full raw vertex mask without falling back to ww_vertex_mask.
			let (dq0, dr0) = HEX_DIRS[v];
			let (dq1, dr1) = HEX_DIRS[(v + 1) % 6];
			let em0 = self.water_mask(q + dq0, r + dr0);
			let em1 = self.water_mask(q + dq1, r + dr1);
			if has_exact_dual_blob_variant(em0, self.raw_vert_mask(q + dq0, r + dr0, em0)) && has_exact_dual_blob_variant(em1, self.raw_vert_mask(q + dq1, r + dr1, em1)) {
				vm |= bit;
			}
		}
		vm
	}

	/// 1 = adjacent to a water hex, 2 = 2 hexes from water, 3 = deep inland.
	pub(super) fn coastal_ring(&self, q: i32, r: i32) -> u8 {
		for &(dq, dr) in &HEX_DIRS {
			if self.is_water(q + dq, r + dr) {
				return 1;
			}
		}
		for q2 in -2..=2 {
			let r_lo = (-2_i32).max(-q2 - 2);
			let r_hi = 2_i32.min(-q2 + 2);
			for r2 in r_lo..=r_hi {
				if q2.abs().max(r2.abs()).max((q2 + r2).abs()) == 2 && self.is_water(q + q2, r + r2) {
					return 2;
				}
			}
		}
		3
	}

	/// For a water hex: 1 = adjacent to a land hex, 2 = 2 hexes from land, 3 = deep offshore.
	pub fn water_shelf_ring(&self, q: i32, r: i32) -> u8 {
		for &(dq, dr) in &HEX_DIRS {
			if !self.is_water(q + dq, r + dr) {
				return 1;
			}
		}
		for q2 in -2..=2 {
			let r_lo = (-2_i32).max(-q2 - 2);
			let r_hi = 2_i32.min(-q2 + 2);
			for r2 in r_lo..=r_hi {
				if q2.abs().max(r2.abs()).max((q2 + r2).abs()) == 2 && !self.is_water(q + q2, r + r2) {
					return 2;
				}
			}
		}
		3
	}

}
