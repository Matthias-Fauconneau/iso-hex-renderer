use super::*;

/// Replace river polyline interiors with seeded meandering walks between
/// the authored endpoints (sources, apex junctions and mouths preserved
/// exactly). Deterministic in `seed`; step ~3 world units (~1.7 hexes).
pub(super) fn generate_meandering_rivers(rivers: &mut Vec<ReferenceRiver>, seed: u64, amp: f32) {
	for (ri, river) in rivers.iter_mut().enumerate() {
		let pts = &river.points;
		if pts.len() < 2 {
			continue;
		}
		let start = pts[0];
		let end = pts[pts.len() - 1];
		let phase = (hash_2d(ri as i32, 777, seed ^ 0x57A3) % 6283) as f32 / 1000.0;
		let mut out = vec![start];
		let mut pos = start;
		let mut s = 0.0f32;
		for _ in 0..512 {
			let dx = end[0] - pos[0];
			let dz = end[1] - pos[1];
			if (dx * dx + dz * dz).sqrt() <= 3.0 {
				break;
			}
			s += 3.0;
			let to_end = dz.atan2(dx);
			let meander = (s * 0.35 + phase).sin() * 0.55 + fbm2(pos[0] * 0.11 + ri as f32 * 7.3, pos[1] * 0.11 - 3.1, seed ^ 0x51E7, 2) * 0.9;
			let heading = to_end + meander * amp * 0.35;
			pos = [pos[0] + heading.cos() * 3.0, pos[1] + heading.sin() * 3.0];
			out.push(pos);
		}
		out.push(end);
		river.points = out;
	}
}

impl super::ProceduralWorld {
	#[allow(clippy::too_many_arguments)]
	pub(super) fn can_river_step(
		&mut self,
		cand: (i32, i32),
		parent: (i32, i32),
		coast_run: usize,
		landmass: &HashSet<(i32, i32)>,
		tree: &HashMap<(i32, i32), u8>,
		committed: &HashMap<(i32, i32), u8>,
	) -> bool {
		if !landmass.contains(&cand)
			|| self.water_mask(cand.0, cand.1) != 0
			|| self.corner_nick_mask(cand.0, cand.1, 0) != 0
			|| self.relief_level(cand.0, cand.1) > 0
			|| committed.contains_key(&cand)
			|| tree.contains_key(&cand)
		{
			return false;
		}
		if self.coastal_ring(cand.0, cand.1) <= 2 && coast_run >= 2 {
			return false;
		}
		for &(dq, dr) in &HEX_DIRS {
			let nb = (cand.0 + dq, cand.1 + dr);
			if nb != parent && (committed.contains_key(&nb) || tree.contains_key(&nb)) {
				return false;
			}
		}
		true
	}

	/// Install the hand-authored reference river graph (see
	/// `ensure_landmass_rivers`): polylines are authored inland ->
	/// offshore; shared points form junctions and distributary fans;
	/// mouths/estuary tiles derive from the paths. Land is tested per
	/// hex with `!is_water`, independent of any BFS disc.
	pub(super) fn install_reference_rivers(&mut self) {
		let Some(def) = self.params.reference.clone() else { return };
		let mut committed: HashMap<(i32, i32), u8> = HashMap::new();
		let mut mouths: Vec<((i32, i32), usize)> = Vec::new();
		for river in &def.rivers {
			let mut path: Vec<(i32, i32)> = Vec::new();
			for w in river.points.windows(2) {
				let (ax, az) = (w[0][0], w[0][1]);
				let (bx, bz) = (w[1][0], w[1][1]);
				let len = ((bx - ax).powi(2) + (bz - az).powi(2)).sqrt();
				let steps = ((len / 0.3).ceil() as i32).max(1);
				for i in 0..=steps {
					let h = world_to_nearest_hex(ax + (bx - ax) * i as f32 / steps as f32, az + (bz - az) * i as f32 / steps as f32);
					if path.last() != Some(&h) {
						path.push(h);
					}
				}
			}
			for w in path.windows(2) {
				let (a, b) = (w[0], w[1]);
				if self.is_water(a.0, a.1) || self.is_water(b.0, b.1) {
					continue;
				}
				if let Some(d) = HEX_DIRS.iter().position(|&(dq, dr)| (a.0 + dq, a.1 + dr) == b) {
					*committed.entry(a).or_insert(0) |= 1u8 << d;
					*committed.entry(b).or_insert(0) |= 1u8 << ((d + 3) % 6);
				}
			}
			if let Some(mi) = path.iter().position(|h| self.is_water(h.0, h.1)) {
				if mi >= 2 {
					let mouth = path[mi - 1];
					let prev = path[mi - 2];
					if let Some(d) = HEX_DIRS.iter().position(|&(dq, dr)| (mouth.0 + dq, mouth.1 + dr) == prev)
						&& !mouths.iter().any(|&(m, _)| m == mouth)
					{
						mouths.push((mouth, d));
					}
				}
			}
		}
		for &(m, idir) in &mouths {
			self.mouth_tiles.insert(m);
			self.mouth_dirs.insert(m, idir);
			let mut cur = (m.0 + HEX_DIRS[idir].0, m.1 + HEX_DIRS[idir].1);
			let mut from = (idir + 3) % 6;
			for _ in 0..4 {
				let Some(&mask) = committed.get(&cur) else { break };
				if river_bit_count(mask) != 2 {
					break;
				}
				self.estuary_tiles.insert(cur);
				let Some(nd) = (0..6).find(|&d| d != from && (mask >> d) & 1 != 0) else { break };
				cur = (cur.0 + HEX_DIRS[nd].0, cur.1 + HEX_DIRS[nd].1);
				from = (nd + 3) % 6;
			}
		}
		for (&coord, &mask) in &committed {
			self.river_masks.insert(coord, mask);
		}
		self.rebuild_mud_segments();
	}

	pub(super) fn ensure_landmass_rivers(&mut self, start_q: i32, start_r: i32) {
		if self.river_masks.contains_key(&(start_q, start_r)) || self.is_water(start_q, start_r) {
			return;
		}

		// Reference layout: install the hand-authored river graph once,
		// testing land by `!is_water` per hex. (Routing through the BFS
		// landmass below would cap coverage at a 4096-hex disc, making
		// long authored stem/tributary lines register false mouths where
		// they exit the disc.)
		if self.params.layout == WorldLayout::Reference {
			if self.reference_rivers_installed {
				return;
			}
			self.reference_rivers_installed = true;
			self.install_reference_rivers();
			return;
		}

		const MAX_LANDMASS_CELLS: usize = 4096;
		const MIN_INLAND_FOR_RIVER: usize = 12;
		const MIN_MOUTH_SPACING: i32 = 14;
		const MIN_RIVER_TILES: usize = 4;
		const MAX_RIVER_DEPTH: usize = 14;
		const MIN_HEADWATER_DEPTH: usize = 3;

		let mut landmass = HashSet::new();
		let mut queue = VecDeque::new();
		landmass.insert((start_q, start_r));
		queue.push_back((start_q, start_r));

		while let Some((q, r)) = queue.pop_front() {
			for &(dq, dr) in &HEX_DIRS {
				let n = (q + dq, r + dr);
				if !landmass.contains(&n) && !self.river_masks.contains_key(&n) && !self.is_water(n.0, n.1) {
					if landmass.len() >= MAX_LANDMASS_CELLS {
						break;
					}
					landmass.insert(n);
					queue.push_back(n);
				}
			}
		}

		let mut inland_count = 0usize;
		let mut mouth_candidates: Vec<((i32, i32), usize, u64)> = Vec::new();
		for &(q, r) in &landmass {
			let wm = self.water_mask(q, r);
			if wm == 0 {
				inland_count += 1;
			} else if self.corner_nick_mask(q, r, wm) == 0 {
				for dir in 0..6 {
					if bab_mouth_candidate(wm, dir) {
						let (dq, dr) = HEX_DIRS[dir];
						let n = (q + dq, r + dr);
						if landmass.contains(&n) && self.water_mask(n.0, n.1) == 0 {
							let prio = hash_2d(q, r, self.params.seed ^ 0x5249_5645);
							mouth_candidates.push(((q, r), dir, prio));
						}
						break;
					}
				}
			}
		}

		let mut committed_rivers: HashMap<(i32, i32), u8> = HashMap::new();
		if inland_count >= MIN_INLAND_FOR_RIVER && !mouth_candidates.is_empty() {
			mouth_candidates.sort_by_key(|&(coord, _, prio)| (prio, coord));
			let mut active_mouths: Vec<(i32, i32)> = Vec::new();

			let hex_dist = |q1: i32, r1: i32, q2: i32, r2: i32| -> i32 { (q1 - q2).abs().max((r1 - r2).abs()).max(((q1 + r1) - (q2 + r2)).abs()) };

			for &(mouth, inland_dir, prio) in &mouth_candidates {
				if ((prio >> 16) % 100) >= 60 {
					continue;
				}
				if active_mouths.iter().any(|&(aq, ar)| hex_dist(mouth.0, mouth.1, aq, ar) < MIN_MOUTH_SPACING) {
					continue;
				}

				let (dq, dr) = HEX_DIRS[inland_dir];
				let first = (mouth.0 + dq, mouth.1 + dr);
				let empty_tree = HashMap::new();
				if !self.can_river_step(first, mouth, 0, &landmass, &empty_tree, &committed_rivers) {
					continue;
				}

				let mut tree: HashMap<(i32, i32), u8> = HashMap::new();
				tree.insert(mouth, 1u8 << inland_dir);
				let first_down = (inland_dir + 3) % 6;
				tree.insert(first, 1u8 << first_down);
				let first_coast_run = if self.coastal_ring(first.0, first.1) <= 2 { 1 } else { 0 };

				let mut tips = VecDeque::new();
				tips.push_back((first, first_down, 1usize, first_coast_run));

				while let Some(((tq, tr), t_down, depth, coast_run)) = tips.pop_front() {
					if depth >= MAX_RIVER_DEPTH {
						continue;
					}
					let h = hash_2d(tq, tr, self.params.seed ^ (depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
					if depth >= MIN_HEADWATER_DEPTH && (h % 100) < 28 {
						continue;
					}

					if depth >= 2 && ((h >> 8) % 100) < 12 {
						let up1 = (t_down + 2) % 6;
						let up2 = (t_down + 4) % 6;
						let n1 = (tq + HEX_DIRS[up1].0, tr + HEX_DIRS[up1].1);
						let n2 = (tq + HEX_DIRS[up2].0, tr + HEX_DIRS[up2].1);
						if self.can_river_step(n1, (tq, tr), coast_run, &landmass, &tree, &committed_rivers)
							&& self.can_river_step(n2, (tq, tr), coast_run, &landmass, &tree, &committed_rivers)
						{
							*tree.get_mut(&(tq, tr)).unwrap() |= (1u8 << up1) | (1u8 << up2);
							let d1 = (up1 + 3) % 6;
							let d2 = (up2 + 3) % 6;
							tree.insert(n1, 1u8 << d1);
							tree.insert(n2, 1u8 << d2);
							let cr1 = if self.coastal_ring(n1.0, n1.1) <= 2 { coast_run + 1 } else { 0 };
							let cr2 = if self.coastal_ring(n2.0, n2.1) <= 2 { coast_run + 1 } else { 0 };
							tips.push_back((n1, d1, depth + 1, cr1));
							tips.push_back((n2, d2, depth + 1, cr2));
							continue;
						}
					}

					let straight_dir = (t_down + 3) % 6;
					let mut best: Option<(usize, (i32, i32), f32)> = None;
					for up_dir in 0..6 {
						if up_dir == t_down {
							continue;
						}
						let n = (tq + HEX_DIRS[up_dir].0, tr + HEX_DIRS[up_dir].1);
						if !self.can_river_step(n, (tq, tr), coast_run, &landmass, &tree, &committed_rivers) {
							continue;
						}
						let elev = self.upland_elev(n.0, n.1);
						let d_raw = (up_dir as i32 - straight_dir as i32).rem_euclid(6);
						let turn = d_raw.min(6 - d_raw);
						let turn_bonus = match turn {
							0 => 0.18,
							1 => 0.10,
							_ => 0.,
						};
						let inland_bonus = if self.coastal_ring(n.0, n.1) >= 3 { 0.50 } else { -0.50 };
						let jitter = ((hash_2d(n.0, n.1, self.params.seed ^ 0x4C) & 0xFFFF) as f32 / 65535.) * 0.12;
						let score = elev + turn_bonus + inland_bonus + jitter;
						if best.is_none_or(|(_, _, bs)| score > bs) {
							best = Some((up_dir, n, score));
						}
					}

					if let Some((best_dir, best_n, _)) = best {
						*tree.get_mut(&(tq, tr)).unwrap() |= 1u8 << best_dir;
						let d = (best_dir + 3) % 6;
						tree.insert(best_n, 1u8 << d);
						let next_cr = if self.coastal_ring(best_n.0, best_n.1) <= 2 { coast_run + 1 } else { 0 };
						tips.push_back((best_n, d, depth + 1, next_cr));
					}
				}

				// Wide delta fan: from the estuary reach just upstream of
				// the mouth, branch up to two short distributaries to
				// additional sea outlets, so the river mouths as a fan
				// across a mudflat delta instead of one long inlet
				// ending at a single outlet. The bab catalogue covers
				// the split tiles (degree-3 estuary triples) and the
				// per-outlet bay mouths; branches keep one-hex
				// separation from the existing network (can_river_step
				// adjacency rule) so mudflat bars stay between channels.
				let mut network_mouths: Vec<((i32, i32), usize)> = vec![(mouth, inland_dir)];
				{
					let mut reach: Vec<(i32, i32)> = Vec::new();
					{
						let mut cur = (mouth.0 + HEX_DIRS[inland_dir].0, mouth.1 + HEX_DIRS[inland_dir].1);
						let mut from_dir = (inland_dir + 3) % 6;
						for _ in 0..4 {
							let Some(&mask) = tree.get(&cur) else { break };
							if river_bit_count(mask) != 2 {
								break;
							}
							reach.push(cur);
							let Some(next_dir) = (0..6).find(|&d| d != from_dir && (mask >> d) & 1 != 0) else { break };
							cur = (cur.0 + HEX_DIRS[next_dir].0, cur.1 + HEX_DIRS[next_dir].1);
							from_dir = (next_dir + 3) % 6;
						}
					}
					let separated = |cand: (i32, i32), parent: (i32, i32), path: &[(i32, i32)], tree: &HashMap<(i32, i32), u8>, committed: &HashMap<(i32, i32), u8>| {
						HEX_DIRS.iter().all(|&(dq, dr)| {
							let nb = (cand.0 + dq, cand.1 + dr);
							nb == parent || (!tree.contains_key(&nb) && !committed.contains_key(&nb) && !path.contains(&nb))
						})
					};
					let mut made = 0usize;
					for &split in reach.iter().skip(1) {
						if made >= 2 {
							break;
						}
						if tree.get(&split).map_or(true, |&m| river_bit_count(m) != 2) {
							continue;
						}
						let mut path: Vec<(i32, i32)> = vec![split];
						let mut cur = split;
						let mut found: Option<((i32, i32), usize)> = None;
						for _step in 0..3 {
							let mut finishers: Vec<((i32, i32), usize, i32)> = Vec::new();
							let mut best_mid: Option<((i32, i32), u8, f32)> = None;
							for dir in 0..6 {
								let n = (cur.0 + HEX_DIRS[dir].0, cur.1 + HEX_DIRS[dir].1);
								if path.contains(&n) || !landmass.contains(&n) {
									continue;
								}
								let wm = self.water_mask(n.0, n.1);
								if wm != 0
									&& self.water_mask(cur.0, cur.1) == 0
									&& self.corner_nick_mask(n.0, n.1, wm) == 0
									&& self.relief_level(n.0, n.1) == 0
									&& !tree.contains_key(&n)
									&& !committed_rivers.contains_key(&n)
									&& bab_delta_mouth_candidate(wm, (dir + 3) % 6)
									&& separated(n, cur, &path, &tree, &committed_rivers)
								{
									let spread = network_mouths.iter().map(|&(mc, _)| hex_dist(n.0, n.1, mc.0, mc.1)).min().unwrap_or(99);
									if spread >= 2 {
										finishers.push((n, (dir + 3) % 6, spread));
									}
									continue;
								}
								if self.can_river_step(n, cur, 0, &landmass, &tree, &committed_rivers) && separated(n, cur, &path, &tree, &committed_rivers) {
									let cand = (n, self.coastal_ring(n.0, n.1), self.upland_elev(n.0, n.1));
									if best_mid.map_or(true, |(_, br, be)| (cand.1, cand.2) < (br, be)) {
										best_mid = Some(cand);
									}
								}
							}
							if let Some((mtile, inland_back)) = finishers.iter().max_by_key(|f| f.2).map(|f| (f.0, f.1)) {
								path.push(mtile);
								found = Some((mtile, inland_back));
								break;
							}
							match best_mid {
								Some((n, _, _)) => {
									path.push(n);
									cur = n;
								}
								None => break,
							}
						}
						if let Some((mtile, inland_back)) = found {
							for w in path.windows(2) {
								let (a, b) = (w[0], w[1]);
								let d_ab = (0..6).find(|&d| (a.0 + HEX_DIRS[d].0, a.1 + HEX_DIRS[d].1) == b).unwrap();
								*tree.entry(a).or_insert(0) |= 1u8 << d_ab;
								*tree.entry(b).or_insert(0) |= 1u8 << ((d_ab + 3) % 6);
							}
							network_mouths.push((mtile, inland_back));
							made += 1;
						}
					}
				}

				if tree.len() >= MIN_RIVER_TILES {
					// Mark up to four degree-2 tiles upstream of each
					// mouth as estuary approach tiles (wide mudflat
					// channel); the walk stops at delta split tiles.
					for &(mcoord, mdir) in &network_mouths {
						let mut cur = (mcoord.0 + HEX_DIRS[mdir].0, mcoord.1 + HEX_DIRS[mdir].1);
						let mut from_dir = (mdir + 3) % 6;
						for _ in 0..4 {
							let Some(&mask) = tree.get(&cur) else { break };
							if river_bit_count(mask) != 2 {
								break;
							}
							self.estuary_tiles.insert(cur);
							let Some(next_dir) = (0..6).find(|&d| d != from_dir && (mask >> d) & 1 != 0) else { break };
							cur = (cur.0 + HEX_DIRS[next_dir].0, cur.1 + HEX_DIRS[next_dir].1);
							from_dir = (next_dir + 3) % 6;
						}
					}
					active_mouths.push(mouth);
					for &(mcoord, mdir) in &network_mouths {
						self.mouth_tiles.insert(mcoord);
						self.mouth_dirs.insert(mcoord, mdir);
					}
					committed_rivers.extend(tree);
				}
			}
		}

		for coord in landmass {
			let mask = committed_rivers.get(&coord).copied().unwrap_or(0);
			self.river_masks.insert(coord, mask);
		}
		self.rebuild_mud_segments();
	}

	pub(super) fn resolved_river_mask(&mut self, q: i32, r: i32) -> u8 {
		if self.is_water(q, r) {
			return 0;
		}
		self.ensure_landmass_rivers(q, r);
		self.river_masks.get(&(q, r)).copied().unwrap_or(0)
	}

}
