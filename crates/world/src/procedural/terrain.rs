use super::*;

impl super::ProceduralWorld {
	pub(super) fn upland_elev(&self, q: i32, r: i32) -> f32 {
		if self.is_water(q, r) {
			return -100.;
		}
		let (x, z) = hex_to_world(q, r);
		fbm2(x * 0.045 + 13.7, z * 0.045 - 8.3, self.params.seed ^ 0x91, 3)
	}

	pub(super) fn is_inland_flat(&self, q: i32, r: i32) -> bool {
		!self.is_water(q, r) && self.water_mask(q, r) == 0 && self.corner_nick_mask(q, r, 0) == 0
	}

	pub(super) fn raw_relief_level(&mut self, q: i32, r: i32) -> u8 {
		if let Some(&lvl) = self.raw_relief_levels.get(&(q, r)) {
			return lvl;
		}
		if self.params.layout == WorldLayout::Reference && self.params.relief_amplitude <= 0.0 {
			self.raw_relief_levels.insert((q, r), 0);
			return 0;
		}
		let is_flat_valley = |w: &Self, cq: i32, cr: i32| !w.is_inland_flat(cq, cr) || w.river_masks.get(&(cq, cr)).copied().unwrap_or(0) != 0;
		let lvl = if is_flat_valley(self, q, r) || HEX_DIRS.iter().any(|&(dq, dr)| is_flat_valley(self, q + dq, r + dr)) {
			0
		} else {
			let (wx, wz) = hex_to_world(q, r);
			let elev = if self.params.layout == WorldLayout::Reference {
				let Some(def) = &self.params.reference else { return 0 };
				let (sin_a, cos_a) = def.strait_angle_deg.to_radians().sin_cos();
				let t = -wx * sin_a + wz * cos_a;
				if t > -46.0 {
					0.0
				} else {
					let ramp = ((-46.0 - t) / 22.0).clamp(0., 1.);
					let h = fbm2(wx * 0.055 + 17.3, wz * 0.055 - 11.7, self.params.seed ^ 0x4849_4748, 3);
					(ramp * 1.15 + (h * 0.5 + 0.35) * 0.85 * ramp) * self.params.relief_amplitude.max(0.)
				}
			} else {
				let h = fbm2(wx * 0.042 + 17.3, wz * 0.042 - 11.7, self.params.seed ^ 0x4849_4748, 3);
				(h - 0.01) * 4.5 * self.params.relief_amplitude.max(0.)
			};
			if elev <= 0. {
				0
			} else if elev <= 0.35 {
				1
			} else if elev <= 0.70 {
				2
			} else if elev <= 1.05 {
				3
			} else if elev <= 1.40 {
				4
			} else {
				5
			}
		};
		self.raw_relief_levels.insert((q, r), lvl);
		lvl
	}

	pub(super) fn lipschitz_relief_level(&mut self, q: i32, r: i32) -> u8 {
		const MAX_RELIEF_LEVEL: i32 = 5;
		let mut best = MAX_RELIEF_LEVEL as u8;
		for dq in -MAX_RELIEF_LEVEL..=MAX_RELIEF_LEVEL {
			let r_lo = (-MAX_RELIEF_LEVEL).max(-dq - MAX_RELIEF_LEVEL);
			let r_hi = MAX_RELIEF_LEVEL.min(-dq + MAX_RELIEF_LEVEL);
			for dr in r_lo..=r_hi {
				let dist = dq.abs().max(dr.abs()).max((dq + dr).abs()) as u8;
				let raw = self.raw_relief_level(q + dq, r + dr);
				best = best.min(raw.saturating_add(dist));
			}
		}
		best
	}

	pub(super) fn relief_level(&mut self, q: i32, r: i32) -> u8 {
		if let Some(&lvl) = self.relief_levels.get(&(q, r)) {
			return lvl;
		}
		let lip = self.lipschitz_relief_level(q, r);
		let lvl = if lip == 0 {
			0
		} else if HEX_DIRS.iter().any(|&(dq, dr)| self.lipschitz_relief_level(q + dq, r + dr) >= lip) {
			lip
		} else {
			lip - 1
		};
		self.relief_levels.insert((q, r), lvl);
		lvl
	}

	pub(super) fn is_mudzone_hex(&mut self, q: i32, r: i32) -> bool {
		if self.is_water(q, r) || self.resolved_river_mask(q, r) != 0 {
			return false;
		}
		HEX_DIRS.iter().any(|&(dq, dr)| self.estuary_tiles.contains(&(q + dq, r + dr)) || self.mouth_tiles.contains(&(q + dq, r + dr)))
	}

	pub(super) fn is_sabkha_hex(&mut self, q: i32, r: i32) -> bool {
		if self.is_water(q, r) || self.resolved_river_mask(q, r) != 0 || self.is_mudzone_hex(q, r) {
			return false;
		}
		HEX_DIRS.iter().any(|&(dq, dr)| self.is_mudzone_hex(q + dq, r + dr))
	}

	pub(super) fn bab_zone_flags(&mut self, q: i32, r: i32, river_mask: u8) -> (bool, bool, bool, bool, bool) {
		let is_est = self.estuary_tiles.contains(&(q, r));
		let is_mouth = self.mouth_tiles.contains(&(q, r));
		let is_river = river_mask != 0;
		let mudzone = !is_est && !is_mouth && !is_river && self.is_mudzone_hex(q, r);
		let sabkha = !is_est && !is_mouth && !is_river && !mudzone && self.is_sabkha_hex(q, r);
		(is_est, is_mouth, is_river, mudzone, sabkha)
	}

}
