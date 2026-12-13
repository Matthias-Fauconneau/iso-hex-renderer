use super::*;

impl super::ProceduralWorld {
	/// Whether hex `n` will actually resolve as a bab tile: hard zones
	/// (estuary/mouth/river/mudzone) always do via fallback; sabkha-only
	/// hexes only when a tier-0 archetype exists for their derived
	/// signature. Used to predict neighbour rim heights during derivation.
	pub(super) fn neighbour_will_be_bab(&mut self, n: (i32, i32), depth: u32) -> bool {
		if self.relief_level(n.0, n.1) > 0 {
			return false;
		}
		let n_river_mask = self.resolved_river_mask(n.0, n.1);
		let (is_est, is_mouth, is_river, mudzone, sabkha) = self.bab_zone_flags(n.0, n.1, n_river_mask);
		if is_est || is_mouth || is_river || mudzone {
			return true;
		}
		if !sabkha {
			return false;
		}
		let n_edge_mask = self.water_mask(n.0, n.1);
		let (derived, must_match, must_be_land) = self.derive_bab_states(n.0, n.1, n_edge_mask, n_river_mask, is_est, is_mouth, mudzone, sabkha, depth);
		resolve_bab_variant(derived, 0).is_some() || resolve_bab_tier0(derived, must_match, must_be_land).is_some()
	}

	/// Derive edge states for one hex. At depth > 0, edges toward
	/// neighbours that will not resolve as bab derive L (their datum
	/// rims) and are marked must-match for fallback; depth 0 is the
	/// plain zone rule (used for neighbour prediction).
	#[allow(clippy::too_many_arguments)]
	pub(super) fn derive_bab_states(
		&mut self,
		q: i32,
		r: i32,
		edge_mask: u8,
		river_mask: u8,
		is_est: bool,
		is_mouth: bool,
		mudzone: bool,
		sabkha: bool,
		depth: u32,
	) -> ([u8; 6], u8, u8) {
		let mut states = [0u8; 6];
		let mut must_match: u8 = 0;
		let mut must_be_land: u8 = 0;
		for (e, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			let n = (q + dq, r + dr);
			states[e] = if (edge_mask >> e) & 1 != 0 {
				must_match |= 1 << e;
				5
			} else if (river_mask >> e) & 1 != 0 {
				must_match |= 1 << e;
				if is_est || is_mouth || self.estuary_tiles.contains(&n) || self.mouth_tiles.contains(&n) { 4 } else { 3 }
			} else {
				let n_mud = self.is_mudzone_hex(n.0, n.1);
				let n_sab = !n_mud && self.is_sabkha_hex(n.0, n.1);
				let n_bab = depth == 0 || self.neighbour_will_be_bab(n, depth - 1);
				if depth > 0 && !n_bab {
					must_match |= 1 << e;
					must_be_land |= 1 << e;
				}
				let est_ctx = is_est || is_mouth || self.estuary_tiles.contains(&n) || self.mouth_tiles.contains(&n);
				if est_ctx && n_bab { 2 } else if mudzone && n_mud && n_bab { 2 } else if n_bab && (mudzone || n_mud || sabkha || n_sab) { 1 } else { 0 }
			};
		}
		(states, must_match, must_be_land)
	}

	/// Derive Bab-el-Mandeb edge states symmetrically from classifications
	/// (shared edges always agree from both sides) and resolve an archetype.
	pub(super) fn resolve_bab_hex(&mut self, q: i32, r: i32, edge_mask: u8, river_mask: u8, lvl: u8) -> Option<(usize, usize)> {
		let (is_est, is_mouth, is_river, mudzone, sabkha) = self.bab_zone_flags(q, r, river_mask);
		if !(is_est || is_mouth || is_river || mudzone || sabkha) {
			return None;
		}
		// Bab tiles are flat-datum (y=0): relief tiers belong to slope
		// variants, so bab resolution requires level 0 for every zone.
		if lvl > 0 {
			return None;
		}
		let (states, must_match, must_be_land) = self.derive_bab_states(q, r, edge_mask, river_mask, is_est, is_mouth, mudzone, sabkha, 2);
		self.bab_derived.insert((q, r), states);
		let roll = (hash_2d(q, r, self.params.seed ^ 0xBAB5) % 100) as u8;
		if let Some(res) = resolve_bab_variant(states, roll) {
			return Some(res);
		}
		// Hard zones (channel/estuary/mouth/mudzone) always resolve (tiered
		// fallback preserves sea+channel masks); sabkha-only hexes fall
		// through to dualblob/slope instead of breaking coastal connectivity.
		// Fallback placement is never silent: warn with the flipped
		// edges and record the hex for world-map export/tools.
		let resolved = if is_est || is_mouth || is_river || mudzone {
			Some(resolve_bab_fallback(states, must_match, must_be_land))
		} else {
			resolve_bab_tier0(states, must_match, must_be_land)
		};
		if let Some((variant_index, yaw_index)) = resolved {
			let canon = registry().bab_spec_by_id(variant_index).1;
			let placed = bab_rotate_states(canon, yaw_index);
			let flips: Vec<usize> = (0..6).filter(|&e| placed[e] != states[e]).collect();
			eprintln!("BAB-FALLBACK ({q},{r}) derived={states:?} -> var {variant_index} yaw {yaw_index} flips={flips:?}");
			self.fallback_hexes.insert((q, r));
		}
		resolved
	}

}
