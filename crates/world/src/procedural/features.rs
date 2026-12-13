use super::*;

impl super::ProceduralWorld {
	pub(super) fn tree_candidate(&self, gx: i32, gz: i32) -> Option<(f32, f32, u64)> {
		let p = &self.params;
		let h = hash_2d(gx, gz, p.seed ^ 0x5452_4545);
		let jx = ((h & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f32 + jx, gz as f32 + jz, p.acacia_cell_size(), TREE_GRID_ANGLE);

		// Smooth multi-scale forest density: broad groves/clearings + local clumps.
		let broad = fbm2(wx * p.acacia_broad_scale + 31.7, wz * p.acacia_broad_scale - 19.3, p.seed ^ 0xF1, 2);
		let clump = fbm2(wx * p.acacia_clump_scale - 13.1, wz * p.acacia_clump_scale + 27.4, p.seed ^ 0xF2, 2);
		let combined = broad * 0.72 + clump * 0.28;
		let t = ((combined + 0.16) / 0.55).clamp(0., 1.);
		let survival_prob = t * t * p.acacia_density.clamp(0., 1.);

		let h2 = splitmix64(h ^ 0xD6E8_FEB8_6659_FD93);
		let u_thin = ((h2 & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		if u_thin >= survival_prob {
			return None;
		}
		let prio = splitmix64(h2);
		Some((wx, wz, prio))
	}

	/// Raw mangrove grid candidate (position, priority, thinning roll,
	/// clump survival probability) before density thinning. Shared by the
	/// standard coastal pass and the boosted river/mouth mud-bank pass so
	/// both use one global candidate grid (spacing stays consistent).
	pub(super) fn mangrove_candidate_raw(&self, gx: i32, gz: i32) -> (f32, f32, u64, f32, f32, f32) {
		let p = &self.params;
		let h = hash_2d(gx, gz, p.seed ^ 0x4D4E_4752);
		let jx = ((h & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f32 + jx, gz as f32 + jz, p.mangrove_cell_size(), MANGROVE_GRID_ANGLE);

		let macro_clump = fbm2(wx * p.mangrove_macro_scale + 1.4, wz * p.mangrove_macro_scale - 0.9, p.seed ^ 0xA9, 2);
		let micro_clump = fbm2(wx * p.mangrove_micro_scale - 2.1, wz * p.mangrove_micro_scale + 1.7, p.seed ^ 0xB7, 2);
		let combined = macro_clump * 0.65 + micro_clump * 0.35;
		let t = ((combined + 0.25) / 0.70).clamp(0., 1.);
		let d_min = p.mangrove_density_min.clamp(0., 1.);
		let d_max = p.mangrove_density_max.clamp(d_min, 1.);
		let survival_prob = lerp(d_min, d_max, t);

		let h2 = splitmix64(h ^ 0x9E37_79B9_7F4A_7C15);
		let u_thin = ((h2 & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let prio = splitmix64(h2);
		(wx, wz, prio, u_thin, survival_prob, t)
	}

	pub(super) fn is_on_reference_islet(&self, wx: f32, wz: f32) -> bool {
		if self.params.layout != WorldLayout::Reference {
			return false;
		}
		let Some(def) = &self.params.reference else { return false };
		def.islets.iter().any(|islet| {
			let dx = wx - islet.x;
			let dz = wz - islet.z;
			dx * dx + dz * dz <= (islet.radius * 1.1).powi(2)
		})
	}

	pub(super) fn valid_ground_cover_candidate(&mut self, gx: i32, gz: i32) -> Option<(f32, f32, u64, ())> {
		let h = hash_2d(gx, gz, self.params.seed ^ 0x4743_4F56);
		let jx = ((h & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f32 + jx, gz as f32 + jz, 1.65, GROUND_COVER_GRID_ANGLE);
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, _) = self.resolve_tile(nq, nr);
		if !registry().is_full_land(variant_index) {
			return None;
		}
		Some((wx, wz, splitmix64(h ^ 0xD6E8_FEB8_6659_FD93), ()))
	}

	pub(super) fn valid_acacia_candidate(&mut self, gx: i32, gz: i32) -> Option<(f32, f32, u64, ())> {
		let (wx, wz, prio) = self.tree_candidate(gx, gz)?;
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, _) = self.resolve_tile(nq, nr);
		if !registry().is_full_land(variant_index) {
			return None;
		}
		Some((wx, wz, prio, ()))
	}

	pub(super) fn coastal_surface_glb_y(&self, q: i32, r: i32, variant_index: usize, yaw_index: usize, wx: f32, wz: f32) -> f32 {
		let (edge_mask, vert_mask) = registry().dualblob_spec(registry().dualblob_pos(variant_index).unwrap());
		let tile_seed = 1 + edge_mask as u64 * 137 + vert_mask as u64 * 251;
		let (lx, lz) = tile_local_glb(q, r, yaw_index, wx, wz);
		dual_blob_height(tile_seed, lx, lz, edge_mask, vert_mask, GLB_APOTHEM)
	}

	pub(super) fn bab_surface_glb_y(&self, q: i32, r: i32, variant_index: usize, yaw_index: usize, wx: f32, wz: f32) -> f32 {
		let (_, canon, bow) = registry().bab_spec_by_id(variant_index);
		// 47 is ulam's default `seed`; bab tile_seed = seed + s0*31 + s1*37 + s2*41 + s3*43 + s4*47 + s5*53 + 1103.
		let tile_seed = 47
			+ canon[0] as u64 * 31
			+ canon[1] as u64 * 37
			+ canon[2] as u64 * 41
			+ canon[3] as u64 * 43
			+ canon[4] as u64 * 47
			+ canon[5] as u64 * 53
			+ 1103;
		let (lx, lz) = tile_local_glb(q, r, yaw_index, wx, wz);
		bob_height(tile_seed, lx, lz, canon, bow as f32, GLB_APOTHEM)
	}

	pub(super) fn valid_mangrove_candidate(&mut self, gx: i32, gz: i32) -> Option<(f32, f32, u64, f32)> {
		let (wx, wz, prio, u_thin, survival, clump_t) = self.mangrove_candidate_raw(gx, gz);
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, yaw_index) = self.resolve_tile(nq, nr);
		// Mangroves grow only in inlets/deltas — never along exposed
		// shorelines: candidates must be on estuary/mouth waterfront
		// (dualblob or bab), an inland river hex, or a mudzone hex
		// (mudzone hexes are waterfront by definition). River inlets
		// get boosted survival on their mud-bank height windows.
		let waterfront = self.estuary_tiles.contains(&(nq, nr))
			|| self.mouth_tiles.contains(&(nq, nr))
			|| HEX_DIRS.iter().any(|&(dq, dr)| self.estuary_tiles.contains(&(nq + dq, nr + dr)) || self.mouth_tiles.contains(&(nq + dq, nr + dr)));
		let (py_glb, min_h, max_h, boost) = if (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index) {
			if !waterfront {
				return None;
			}
			(
				self.coastal_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz),
				self.params.mangrove_min_height,
				self.params.mangrove_max_height,
				1.0,
			)
		} else if registry().is_bab(variant_index) {
			let py_glb = self.bab_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz);
			if waterfront {
				(py_glb, 0.04, 0.20, 2.6)
			} else if self.river_masks.get(&(nq, nr)).copied().unwrap_or(0) != 0 {
				(py_glb, 0.08, 0.22, 1.7)
			} else {
				return None;
			}
		} else {
			return None;
		};
		if py_glb < min_h || py_glb > max_h {
			return None;
		}
		// Mangroves stand where the ground is muddy: gate by the same
		// world-space mud field that tints the terrain (channel beds/
		// banks + mudzone mudflats), so trees track the muddy corridor
		// instead of appearing on dry sand at bank heights. Coastal
		// dual-blob shores away from muddy inlets get no mangroves.
		let field = self.sample_water_field(wx, wz);
		let mud = self.mud_factor_from_field(wx, wz, field);
		let mud_gate = smoothstep(0.08, 0.45, mud as f32);
		if mud_gate <= 0.01 {
			return None;
		}
		// Sand spits stay bare: where a reference sand bar supplies most of
		// the elevation above the base field, skip mangroves so the spit
		// reads as open sand with the grove set back behind it.
		if field.0 - self.sample_water_field_inner(wx, wz, false, true).0 > 0.18 {
			return None;
		}
		// Dry sand stays open: strong sand factor (beach face/bar tops)
		// gets no mangrove trees — groves sit on mud behind the apron.
		if self.sand_factor_from_field(wx, wz, field) > 0.55 {
			return None;
		}
		// Concentrated stands (reference): river-inlet mangroves cluster
		// in macro-clump patches instead of lining every bank; coastal
		// stands get a milder gate. Avoids boost saturation washing out
		// the clump field.
		let clustered = if (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index) {
			0.45 + 0.55 * smoothstep(0.40, 0.70, clump_t)
		} else {
			0.45 + 0.55 * smoothstep(0.45, 0.75, clump_t)
		};
		if u_thin >= (survival * boost * clustered).min(1.0) {
			return None;
		}
		Some((wx, wz, prio, py_glb))
	}

	pub(super) fn valid_underwater_candidate(&mut self, gx: i32, gz: i32) -> Option<(f32, f32, u64, f32)> {
		let h = hash_2d(gx, gz, self.params.seed ^ 0x5EA0_BEEF);
		let jx = ((h & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f32) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f32 + jx, gz as f32 + jz, 1.05, UNDERWATER_GRID_ANGLE);
		let shelf_t = self.sample_coastal_shelf_factor(wx, wz);
		if shelf_t <= 0.22 {
			return None;
		}
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, yaw_index) = self.resolve_tile(nq, nr);
		let base_py = if variant_index == registry().water_id() {
			GLB_BED_Y
		} else if (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index) {
			let y = self.coastal_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz);
			if y > -0.26 {
				return None;
			}
			y
		} else {
			return None;
		};
		let submerged_t = ((-0.05 - base_py) / (-0.05 - GLB_BED_Y)).clamp(0., 1.);
		let py_glb = base_py + lerp(-0.42, 0.14, shelf_t as f32) * submerged_t;
		Some((wx, wz, splitmix64(h ^ 0xA5A5_1234_5678_9ABC), py_glb))
	}

	/// Multi-round deterministic local Poisson-disc selection over `[gx_min..=gx_max, gz_min..=gz_max]`.
	/// Each round adds candidates not blocked by any already-accepted or higher-priority undecided neighbor
	/// within `min_dist`, avoiding single-pass dead-neighbor blocking while staying order-independent.
	pub(super) fn select_poisson_patch<T, F>(&mut self, gx_min: i32, gx_max: i32, gz_min: i32, gz_max: i32, min_dist: f32, mut eval_candidate: F) -> Vec<(f32, f32, u64, T)>
	where
		F: FnMut(&mut Self, i32, i32) -> Option<(f32, f32, u64, T)>,
	{
		const ROUNDS: i32 = 3;
		const UNDECIDED: u8 = 0;
		const ACCEPTED: u8 = 1;
		const REJECTED: u8 = 2;

		let pad = 2 * ROUNDS;
		let x0 = gx_min - pad;
		let z0 = gz_min - pad;
		let w = (gx_max - gx_min + 1 + 2 * pad) as usize;
		let h = (gz_max - gz_min + 1 + 2 * pad) as usize;
		let min_d2 = min_dist * min_dist;

		let mut candidates: Vec<Option<(f32, f32, u64, T)>> = Vec::with_capacity(w * h);
		let mut state: Vec<u8> = Vec::with_capacity(w * h);
		for iz in 0..h {
			for ix in 0..w {
				let c = eval_candidate(self, x0 + ix as i32, z0 + iz as i32);
				state.push(if c.is_some() { UNDECIDED } else { REJECTED });
				candidates.push(c);
			}
		}

		let mut newly_accepted = Vec::new();
		for round in 0..ROUNDS {
			let margin = 2 * (ROUNDS - 1 - round);
			let ix_start = (pad - margin) as usize;
			let ix_end = w - (pad - margin) as usize;
			let iz_start = (pad - margin) as usize;
			let iz_end = h - (pad - margin) as usize;

			newly_accepted.clear();
			for iz in iz_start..iz_end {
				for ix in ix_start..ix_end {
					let idx = iz * w + ix;
					if state[idx] != UNDECIDED {
						continue;
					}
					let (wx, wz, prio, _) = candidates[idx].as_ref().unwrap();
					let gx = x0 + ix as i32;
					let gz = z0 + iz as i32;
					let mut blocked = false;
					'nbr: for dz in -2..=2isize {
						for dx in -2..=2isize {
							if dx == 0 && dz == 0 {
								continue;
							}
							let nidx = ((iz as isize + dz) as usize) * w + (ix as isize + dx) as usize;
							if state[nidx] != UNDECIDED {
								continue;
							}
							let (nx, nz, n_prio, _) = candidates[nidx].as_ref().unwrap();
							let ddx = wx - nx;
							let ddz = wz - nz;
							if ddx * ddx + ddz * ddz < min_d2 && (*n_prio > *prio || (*n_prio == *prio && (gx + dx as i32, gz + dz as i32) > (gx, gz))) {
								blocked = true;
								break 'nbr;
							}
						}
					}
					if !blocked {
						newly_accepted.push(idx);
					}
				}
			}

			for &idx in &newly_accepted {
				state[idx] = ACCEPTED;
				let ix = idx % w;
				let iz = idx / w;
				let (wx, wz, _, _) = candidates[idx].as_ref().unwrap();
				let (wx, wz) = (*wx, *wz);
				for dz in -2..=2isize {
					for dx in -2..=2isize {
						if dx == 0 && dz == 0 {
							continue;
						}
						let nix = ix as isize + dx;
						let niz = iz as isize + dz;
						if nix < 0 || niz < 0 || nix >= w as isize || niz >= h as isize {
							continue;
						}
						let nidx = (niz as usize) * w + (nix as usize);
						if state[nidx] != UNDECIDED {
							continue;
						}
						let (nx, nz, _, _) = candidates[nidx].as_ref().unwrap();
						let ddx = wx - nx;
						let ddz = wz - nz;
						if ddx * ddx + ddz * ddz < min_d2 {
							state[nidx] = REJECTED;
						}
					}
				}
			}
		}

		let mut out = Vec::new();
		for gz in gz_min..=gz_max {
			let iz = (gz - z0) as usize;
			for gx in gx_min..=gx_max {
				let ix = (gx - x0) as usize;
				let idx = iz * w + ix;
				if state[idx] == ACCEPTED {
					if let Some(c) = candidates[idx].take() {
						out.push(c);
					}
				}
			}
		}
		out
	}

	pub(super) fn full_land_surface_world_y(&self, q: i32, r: i32, tile_yaw: usize, wx: f32, wz: f32) -> f32 {
		let (cx, cz) = hex_to_world(q, r);
		let inv_scale = 1. / GLB_TO_WORLD_SCALE as f32;
		let theta = (tile_yaw as f32) * std::f32::consts::FRAC_PI_3;
		let (sin_t, cos_t) = theta.sin_cos();
		let dx = (wx - cx) * inv_scale;
		let dz = (wz - cz) * inv_scale;
		let lx = dx * cos_t + dz * sin_t;
		let lz = -dx * sin_t + dz * cos_t;
		let py_glb = dual_blob_height(0, lx, lz, 0, 0, GLB_APOTHEM);
		(py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE
	}

	pub(super) fn push_cell_and_overlays(&mut self, q: i32, r: i32) {
		let cell = self.resolve_cell(q, r);
		let variant_index = cell.variant_index;
		let tile_yaw = cell.yaw_index;
		let cell_base_y = cell.world_pos[1];
		self.cells.push(cell);

		let (cx, cz) = hex_to_world(q, r);
		if registry().is_full_land(variant_index) {
			let cell_size = self.params.acacia_cell_size();
			let min_dist = self.params.acacia_min_dist.max(0.05);
			let (uc, vc) = world_to_grid(cx, cz, cell_size, TREE_GRID_ANGLE);
			let span = (2. / 3f32.sqrt()) / cell_size;
			let gx_min = (uc - span).floor() as i32;
			let gx_max = (uc + span).floor() as i32;
			let gz_min = (vc - span).floor() as i32;
			let gz_max = (vc + span).floor() as i32;

			let accepted = self.select_poisson_patch(gx_min, gx_max, gz_min, gz_max, min_dist, Self::valid_acacia_candidate);
			for (wx, wz, prio, ()) in accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				if self.is_on_reference_islet(wx, wz) {
					continue;
				}
				let field = self.sample_water_field(wx, wz);
				let sand = self.sand_factor_from_field(wx, wz, field);
				let hv = splitmix64(prio ^ 0xA24B_AED4_963E_E407);
				let kind_roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				if sand > 0.35 && kind_roll >= 28 {
					continue;
				}
				// Coastal transition variants favor scrub trees + coastal palms; inland favors acacias, fever trees, and baobabs
				let is_coastal_transition = variant_index == registry().full_land_ids()[1];
				let variant = if sand > 0.35 {
					registry().feature_variant("palm", idx)
				} else if is_coastal_transition {
					if kind_roll < 32 {
						registry().feature_variant("scrub_tree", idx)
					} else if kind_roll < 62 {
						registry().feature_variant("palm", idx)
					} else if kind_roll < 82 {
						registry().feature_variant("acacia", idx)
					} else if kind_roll < 90 {
						registry().feature_variant("fever_tree", idx)
					} else {
						registry().feature_variant("deadwood", idx)
					}
				} else if kind_roll < 38 {
					registry().feature_variant("acacia", idx)
				} else if kind_roll < 58 {
					registry().feature_variant("fever_tree", idx)
				} else if kind_roll < 74 {
					registry().feature_variant("baobab", idx)
				} else if kind_roll < 84 {
					registry().feature_variant("palm", idx)
				} else if kind_roll < 92 {
					registry().feature_variant("scrub_tree", idx)
				} else {
					registry().feature_variant("deadwood", idx)
				};
				let yaw = ((hv >> 40) as usize) % 6;
				let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz) + cell_base_y;
				self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
			}

			// World-space ground-cover overlays (salicornia mats in swales,
			// dry tussocks inland)
			if self.params.acacia_density > 0. {
				let gc_cell_size = 1.65;
				let gc_min_dist = 1.15;
				let (guc, gvc) = world_to_grid(cx, cz, gc_cell_size, GROUND_COVER_GRID_ANGLE);
				let gc_span = (2. / 3f32.sqrt()) / gc_cell_size;
				let gc_accepted =
					self.select_poisson_patch((guc - gc_span).floor() as i32, (guc + gc_span).floor() as i32, (gvc - gc_span).floor() as i32, (gvc + gc_span).floor() as i32, gc_min_dist, Self::valid_ground_cover_candidate);
				for (wx, wz, prio, ()) in gc_accepted {
					if world_to_nearest_hex(wx, wz) != (q, r) {
						continue;
					}
					if self.is_on_reference_islet(wx, wz) {
						continue;
					}
					let field = self.sample_water_field(wx, wz);
					if self.sand_factor_from_field(wx, wz, field) > 0.35 {
						continue;
					}
					let swale = self.sample_swale_factor(wx, wz);
					let savanna = self.sample_biome_savanna_factor(wx, wz);
					let hv = splitmix64(prio ^ 0x9E37_79B9_7F4A_7C15);
					let roll = ((hv >> 16) % 100) as u8;
					let idx = (hv >> 32) as usize;
					let variant = if swale > 0.48 && roll < 38 {
						Some(registry().feature_variant("reed_bed", idx))
					} else if swale > 0.50 && roll < 68 {
						Some(registry().feature_variant("salicornia_mat", idx))
					} else if swale < 0.35 && savanna > 0.52 && roll < 50 {
						Some(registry().feature_variant("tussock", idx))
					} else {
						None
					};
					if let Some(variant_index) = variant {
						let yaw = ((hv >> 40) as usize) % 6;
						let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz) + cell_base_y;
						self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
					}
				}
			}
		} else if (registry().dualblob_range().start + 2..registry().bab_range().end).contains(&variant_index) {
			let cell_size = self.params.mangrove_cell_size();
			let min_dist = self.params.mangrove_min_dist.max(0.05);
			let (uc, vc) = world_to_grid(cx, cz, cell_size, MANGROVE_GRID_ANGLE);
			let span = (2. / 3f32.sqrt()) / cell_size;
			let gx_min = (uc - span).floor() as i32;
			let gx_max = (uc + span).floor() as i32;
			let gz_min = (vc - span).floor() as i32;
			let gz_max = (vc + span).floor() as i32;

			let is_coastal_dualblob = (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index);
			let is_sabkha = self.is_sabkha_hex(q, r);
			let is_mouth_or_estuary = self.mouth_tiles.contains(&(q, r)) || self.estuary_tiles.contains(&(q, r));
			let accepted = self.select_poisson_patch(gx_min, gx_max, gz_min, gz_max, min_dist, Self::valid_mangrove_candidate);
			for (wx, wz, prio, py_glb) in accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				let wy = (py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE;
				let hv = splitmix64(prio ^ 0x5B2E_1C3A_8F0D_9417);
				let kind_roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				let field = self.sample_water_field(wx, wz);
				let mud = self.mud_factor_from_field(wx, wz, field);
				let variant = if py_glb < -0.04 && kind_roll < 42 {
					registry().feature_variant("mangrove_islet", idx)
				} else if is_sabkha || py_glb > 0.16 {
					// Tier 1: Upper intertidal / sabkha fringe stunted scrub
					registry().feature_variant("mangrove_bush", idx)
				} else if is_coastal_dualblob && !self.estuary_tiles.contains(&(q, r)) {
					// Tier 2: Exposed paleoshorelines & coral-rock terraces (wind-sheared, flat-topped)
					if kind_roll < 25 {
						registry().feature_variant("mangrove_bush", idx)
					} else {
						registry().feature_variant("mangrove_shore", idx)
					}
				} else if is_mouth_or_estuary && mud > 0.55 && py_glb >= 0.04 && kind_roll < 30 {
					// Tier 4: Perennial / seasonal wadi estuaries (tallest alluvial-mud stands)
					registry().feature_variant("mangrove_estuary", idx)
				} else if kind_roll < 72 {
					// Tier 3: Brackish tidal creeks & lagoon margins (dense gallery belts)
					registry().feature_variant("mangrove", idx)
				} else {
					registry().feature_variant("mangrove_bush", idx)
				};
				let yaw = ((hv >> 40) as usize) % 6;
				self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
				// Intertidal pneumatophore root carpets & sparse wading shorebirds on mudflats
				if is_mouth_or_estuary && (-0.04..=0.09).contains(&py_glb) && mud > 0.35 {
					let extra_roll = ((hv >> 48) % 100) as u8;
					if extra_roll < 32 {
						let p_var = registry().feature_variant("pneumatophores", idx);
						self.cells.push(HexCell { q, r, world_pos: [wx as f32 + 0.12, wy, wz as f32 - 0.08], variant_index: p_var, yaw_index: (yaw + 2) % 6, caster_height: 1., decal_slice: 0 });
					} else if extra_roll < 38 && py_glb >= -0.02 {
						let b_var = registry().feature_variant("shorebird", idx);
						self.cells.push(HexCell { q, r, world_pos: [wx as f32 - 0.10, wy, wz as f32 + 0.10], variant_index: b_var, yaw_index: (yaw + 4) % 6, caster_height: 1., decal_slice: 0 });
					}
				}
			}
		}

		// Dugout canoe & early human waders in the Reference central mouth shallows
		// (at most one human group per world — humans travel together, never in separate concurrent groups)
		if self.params.layout == WorldLayout::Reference
			&& self.mouth_tiles.contains(&(q, r))
			&& !self.cells.iter().any(|c| registry().in_feature_group(c.variant_index, "dugout_canoe"))
		{
			let c_var = registry().feature_variant("dugout_canoe", 0);
			let wy = (0.04 + self.align_y_offset) * GLB_TO_WORLD_SCALE;
			self.cells.push(HexCell { q, r, world_pos: [cx, wy, cz], variant_index: c_var, yaw_index: 1, caster_height: 1., decal_slice: 0 });
		}

		// Craggy rocky outcrops on Reference-layout islets
		if self.is_on_reference_islet(cx, cz)
			&& (registry().is_full_land(variant_index) || (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index))
		{
			let hv = hash_2d(q, r, self.params.seed ^ 0x524F_434B);
			let count = if registry().is_full_land(variant_index) { 2 } else { 1 };
			for k in 0..count {
				let hk = splitmix64(hv ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
				let ang = (((hk & 0xFFFF) as f32) / 65536.) * std::f32::consts::TAU;
				let rad = if k == 0 && registry().is_full_land(variant_index) { 0.15 } else { 0.35 + (((hk >> 16) & 0xFFFF) as f32 / 65536.) * 0.35 };
				let wx = cx + ang.cos() * rad;
				let wz = cz + ang.sin() * rad;
				if !self.is_on_reference_islet(wx, wz) {
					continue;
				}
				let py_glb = if registry().is_full_land(variant_index) {
					self.full_land_surface_world_y(q, r, tile_yaw, wx, wz)
				} else {
					(self.coastal_surface_glb_y(q, r, variant_index, tile_yaw, wx, wz) + self.align_y_offset) * GLB_TO_WORLD_SCALE - cell_base_y
				};
				if !registry().is_full_land(variant_index) && py_glb < 0.02 {
					continue;
				}
				let variant = registry().feature_variant("rock_outcrop", (hk >> 32) as usize);
				let yaw = ((hk >> 40) as usize) % 6;
				self.cells.push(HexCell { q, r, world_pos: [wx, py_glb + cell_base_y, wz], variant_index: variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
			}
		}

		// Coastal shelf & underwater features (rocks, algae, fish schools, turtles)
		if (self.params.acacia_density > 0. || self.params.mangrove_density_max > 0.)
			&& (variant_index == registry().water_id() || (registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&variant_index))
		{
			let uw_cell_size = 1.05;
			let uw_min_dist = 0.72;
			let (uuc, uvc) = world_to_grid(cx, cz, uw_cell_size, UNDERWATER_GRID_ANGLE);
			let uw_span = (2. / 3f32.sqrt()) / uw_cell_size;
			let uw_accepted = self.select_poisson_patch(
				(uuc - uw_span).floor() as i32,
				(uuc + uw_span).floor() as i32,
				(uvc - uw_span).floor() as i32,
				(uvc + uw_span).floor() as i32,
				uw_min_dist,
				Self::valid_underwater_candidate,
			);
			for (wx, wz, prio, py_glb) in uw_accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				let shelf = self.sample_coastal_shelf_factor(wx, wz);
				let is_near_coast = variant_index != registry().water_id() || self.water_shelf_ring(q, r) == 1;
				let hv = splitmix64(prio ^ 0x3C6E_F372_FE94_F82A);
				let roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				let variant = if is_near_coast && shelf > 0.52 && roll >= 16 && roll < 22 {
					Some(registry().feature_variant("underwater_rock", idx))
				} else if is_near_coast && shelf > 0.44 && roll >= 32 && roll < 46 {
					// Sargassum & Turbinaria olive-brown macroalgae clumps in sheltered shallow shelves
					Some(registry().feature_group("algae").0 + (idx % 4))
				} else if is_near_coast && shelf > 0.30 && shelf < 0.88 && roll >= 46 && roll < 58 {
					// Dwarf seagrass (Halodule / Halophila) tufts in 1-4m muddy-sand pockets
					let seagrass_count = (registry().feature_group("algae").1 - 4).max(1);
					Some(registry().feature_group("algae").0 + 4 + (idx % seagrass_count))
				} else if roll >= 58 && roll < 68 {
					Some(registry().feature_variant("fish_school", idx))
				} else if shelf > 0.30 && shelf < 0.88 && roll >= 68 && roll < 78 {
					// Green sea turtles preferentially grazing over seagrass meadow shelves
					Some(registry().feature_variant("sea_turtle", idx))
				} else {
					None
				};
				if let Some( uw_variant ) = variant {
					let wy = (py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE;
					let yaw = ((hv >> 40) as usize) % 6;
					self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: uw_variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
				}
			}
		}
	}

}
