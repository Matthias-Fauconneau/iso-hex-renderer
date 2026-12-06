#!/usr/bin/env python3
"""Assert that hexagonal mangrove tile GLBs in a directory are geometrically seamless.

Checks boundary coverage, height consistency across matching edges (land, river,
coast_water, open_water), water-surface alignment, and hex-boundary containment
for `receiver_ground` and `receiver_water` primitives.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from optimize_impostors import COMPONENT_SIZES, read_glb

APOTHEM = 6.0
HALF_LEN = APOTHEM / math.sqrt(3.0)
EDGE_MARGIN = 0.20
H_INNER = HALF_LEN - EDGE_MARGIN
H_WATER_INNER = HALF_LEN - 0.55
SAMPLE_COUNT = 65

CANONICAL_MASKS: tuple[int, ...] = (
    0b000000,  # 00_none
    0b000001,  # 01_single
    0b000011,  # 02_bend60
    0b000101,  # 03_bend120
    0b001001,  # 04_straight
    0b000111,  # 05_tri_adj
    0b001011,  # 06_tri_asym_a
    0b001101,  # 07_tri_asym_b
    0b010101,  # 08_tri_sym
    0b001111,  # 09_quad_adj
    0b010111,  # 10_quad_skew
    0b011011,  # 11_quad_opp
    0b011111,  # 12_five
    0b111111,  # 13_six
)

VARIANT_NAMES: tuple[str, ...] = (
    "00_none",
    "01_single",
    "02_bend60",
    "03_bend120",
    "04_straight",
    "05_tri_adj",
    "06_tri_asym_a",
    "07_tri_asym_b",
    "08_tri_sym",
    "09_quad_adj",
    "10_quad_skew",
    "11_quad_opp",
    "12_five",
    "13_six",
)

EDGE_VECTORS: tuple[tuple[float, float, float, float], ...] = tuple(
    (
        math.cos(e * math.pi / 3.0),
        math.sin(e * math.pi / 3.0),
        -math.sin(e * math.pi / 3.0),
        math.cos(e * math.pi / 3.0),
    )
    for e in range(6)
)


@dataclass(frozen=True)
class TileSpec:
    """Expected tile family and edge mask for a mangrove GLB."""

    path: Path
    family: str  # "tile", "dense", "coast", "water"
    mask: int


@dataclass(frozen=True)
class SeamReport:
    """Summary of seamlessness checks for one directory."""

    directory: Path
    tiles_checked: int
    land_edges: int
    river_edges: int
    coast_edges: int
    water_edges: int
    max_land_diff: float
    max_river_diff: float
    water_y_spread: float


def _discover_tiles(directory: Path) -> list[TileSpec]:
    """Discover known mangrove tile GLBs in a directory."""
    specs: list[TileSpec] = []
    for i, vname in enumerate(VARIANT_NAMES):
        mask = CANONICAL_MASKS[i]
        tile_path = directory / f"tile_{vname}.glb"
        if tile_path.is_file():
            specs.append(TileSpec(tile_path, "tile", mask))

        if i == 0:
            dense_path = directory / "dense_00_none.glb"
        else:
            dense_path = directory / f"dense_trans_{vname}.glb"
        if dense_path.is_file():
            specs.append(TileSpec(dense_path, "dense", 0))

        if i > 0:
            coast_path = directory / f"coast_{vname}.glb"
            if coast_path.is_file():
                specs.append(TileSpec(coast_path, "coast", mask))

    water_path = directory / "water_00_open.glb"
    if water_path.is_file():
        specs.append(TileSpec(water_path, "water", 0b111111))

    return specs


def _load_receiver_tris(
    path: Path,
) -> dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]]:
    """Load triangles for receiver_ground and receiver_water from a GLB."""
    gltf, bin_data = read_glb(path)
    mats = gltf.get("materials", [])
    accessors = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    out: dict[str, list] = {"receiver_ground": [], "receiver_water": []}

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mat_idx = prim.get("material")
            mat_name = mats[mat_idx].get("name") if mat_idx is not None else None
            if mat_name not in out:
                continue
            pos_acc = accessors[prim["attributes"]["POSITION"]]
            bv = bvs[pos_acc["bufferView"]]
            stride = bv.get("byteStride", 12)
            off = bv.get("byteOffset", 0) + pos_acc.get("byteOffset", 0)
            verts = [
                struct.unpack_from("<fff", bin_data, off + i * stride)
                for i in range(pos_acc["count"])
            ]
            if "indices" in prim:
                idx_acc = accessors[prim["indices"]]
                ibv = bvs[idx_acc["bufferView"]]
                ioff = ibv.get("byteOffset", 0) + idx_acc.get("byteOffset", 0)
                ct = idx_acc["componentType"]
                fmt = {5121: "<B", 5123: "<H", 5125: "<I"}[ct]
                sz = COMPONENT_SIZES[ct]
                idxs = [
                    struct.unpack_from(fmt, bin_data, ioff + i * sz)[0]
                    for i in range(idx_acc["count"])
                ]
            else:
                idxs = list(range(len(verts)))
            tris = out[mat_name]
            for i in range(0, len(idxs) - 2, 3):
                tris.append((verts[idxs[i]], verts[idxs[i + 1]], verts[idxs[i + 2]]))
    return out


def _extract_edge_segments(
    tris: list, edge_idx: int, boundary_eps: float
) -> list[tuple[float, float, float, float]]:
    """Extract (t_min, y_at_tmin, t_max, y_at_tmax) segments lying on hex edge."""
    nx, nz, tx, tz = EDGE_VECTORS[edge_idx]
    segs: list[tuple[float, float, float, float]] = []
    for tri in tris:
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            ua = a[0] * nx + a[2] * nz
            ub = b[0] * nx + b[2] * nz
            if abs(ua - APOTHEM) <= boundary_eps and abs(ub - APOTHEM) <= boundary_eps:
                ta = a[0] * tx + a[2] * tz
                tb = b[0] * tx + b[2] * tz
                if abs(ta - tb) <= 1e-6:
                    continue
                if ta > tb:
                    ta, tb = tb, ta
                    ya, yb = b[1], a[1]
                else:
                    ya, yb = a[1], b[1]
                if tb >= -HALF_LEN - boundary_eps and ta <= HALF_LEN + boundary_eps:
                    segs.append((ta, ya, tb, yb))
    return segs


def _sample_profile(
    segs: list[tuple[float, float, float, float]], h_inner: float = H_INNER
) -> list[float | None]:
    """Sample y(t) evenly across [-h_inner, +h_inner] from edge segments."""
    ys: list[float | None] = []
    for k in range(SAMPLE_COUNT):
        t = -h_inner + (2.0 * h_inner) * k / (SAMPLE_COUNT - 1)
        best: float | None = None
        for ta, ya, tb, yb in segs:
            if ta - 1e-4 <= t <= tb + 1e-4:
                u = max(0.0, min(1.0, (t - ta) / (tb - ta)))
                y = ya + (yb - ya) * u
                if best is None or y > best:
                    best = y
        ys.append(best)
    return ys


def _check_overhang(
    tris: list, mat_name: str, tile_name: str, boundary_eps: float, errors: list[str]
) -> None:
    """Verify no receiver vertex protrudes outside the canonical hex apothem."""
    max_u = APOTHEM + boundary_eps
    for tri in tris:
        for vx, _, vz in tri:
            for e, (nx, nz, _, _) in enumerate(EDGE_VECTORS):
                u = vx * nx + vz * nz
                if u > max_u:
                    errors.append(
                        f"{tile_name} ({mat_name}): vertex protrudes past edge {e} "
                        f"(u={u:.5f} > {max_u:.5f})"
                    )
                    return


def assert_directory_seamless(
    directory: Path,
    *,
    boundary_eps: float = 0.01,
    land_tol: float = 0.005,
    river_tol: float = 0.03,
    water_tol: float = 0.005,
    span_tol: float = 0.20,
) -> SeamReport:
    """Assert all mangrove tile GLBs in `directory` are seamless across shared edges.

    Raises RuntimeError with all detected seam violations if any check fails.
    """
    specs = _discover_tiles(directory)
    if not specs:
        return SeamReport(directory, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0)

    errors: list[str] = []
    land_profiles: list[tuple[str, int, list[float]]] = []
    river_profiles: list[tuple[str, int, list[float]]] = []
    coast_checks: list[tuple[str, int, int, list[float]]] = []
    river_water_spans: list[tuple[str, int, float, float]] = []
    water_ys: list[float] = []
    water_edges = 0

    for spec in specs:
        name = spec.path.name
        tris = _load_receiver_tris(spec.path)
        g_tris = tris["receiver_ground"]
        w_tris = tris["receiver_water"]

        _check_overhang(g_tris, "receiver_ground", name, boundary_eps, errors)
        _check_overhang(w_tris, "receiver_water", name, boundary_eps, errors)

        if spec.family == "water":
            if not w_tris:
                errors.append(f"{name}: missing receiver_water geometry")
                continue
            for e in range(6):
                w_segs = _extract_edge_segments(w_tris, e, boundary_eps)
                w_prof = _sample_profile(w_segs, H_WATER_INNER)
                if any(y is None for y in w_prof):
                    errors.append(f"{name} edge {e}: gap in receiver_water boundary coverage")
                    continue
                water_edges += 1
                water_ys.extend(y for y in w_prof if y is not None)
            continue

        if not g_tris:
            errors.append(f"{name}: missing receiver_ground geometry")
            continue

        for e in range(6):
            g_segs = _extract_edge_segments(g_tris, e, boundary_eps)
            g_prof = _sample_profile(g_segs)
            if any(y is None for y in g_prof):
                errors.append(f"{name} edge {e}: gap in receiver_ground boundary coverage")
                continue
            g_vals = [y for y in g_prof if y is not None]
            w_segs = _extract_edge_segments(w_tris, e, boundary_eps)

            is_active = bool((spec.mask >> e) & 1)
            if spec.family in ("dense", "tile") and not is_active or (
                spec.family == "coast" and not is_active
            ):
                land_profiles.append((name, e, g_vals))
                if w_segs:
                    errors.append(f"{name} edge {e}: unexpected receiver_water on land edge")
            elif spec.family == "tile" and is_active:
                river_profiles.append((name, e, g_vals))
                if not w_segs:
                    errors.append(f"{name} edge {e}: missing receiver_water on river edge")
                else:
                    river_water_spans.append(
                        (name, e, min(s[0] for s in w_segs), max(s[2] for s in w_segs))
                    )
                    for ta, ya, tb, yb in w_segs:
                        water_ys.extend((ya, yb))
            elif spec.family == "coast" and is_active:
                coast_checks.append((name, e, spec.mask, g_vals))
                if not w_segs:
                    errors.append(f"{name} edge {e}: missing receiver_water on coast_water edge")
                else:
                    for ta, ya, tb, yb in w_segs:
                        water_ys.extend((ya, yb))

    max_land_diff = 0.0
    if land_profiles:
        ref_name, ref_e, ref_land = land_profiles[0]
        for name, e, vals in land_profiles:
            flat_span = max(vals) - min(vals)
            if flat_span > land_tol:
                errors.append(
                    f"{name} edge {e}: land edge not flat (span={flat_span:.5f} > {land_tol})"
                )
            diff = max(abs(a - b) for a, b in zip(vals, reversed(ref_land)))
            max_land_diff = max(max_land_diff, diff)
            if diff > land_tol:
                errors.append(
                    f"{name} edge {e}: land height mismatch vs {ref_name} edge {ref_e} "
                    f"(max_diff={diff:.5f} > {land_tol})"
                )

    water_y_spread = 0.0
    mean_water_y: float | None = None
    if water_ys:
        water_y_spread = max(water_ys) - min(water_ys)
        mean_water_y = 0.5 * (max(water_ys) + min(water_ys))
        if water_y_spread > water_tol:
            errors.append(
                f"receiver_water height inconsistent across tiles "
                f"(spread={water_y_spread:.5f} > {water_tol})"
            )

    land_y = land_profiles[0][2][0] if land_profiles else None

    max_river_diff = 0.0
    if river_profiles:
        ref_name, ref_e, ref_river = river_profiles[0]
        for name, e, vals in river_profiles:
            diff = max(abs(a - b) for a, b in zip(vals, reversed(ref_river)))
            max_river_diff = max(max_river_diff, diff)
            if diff > river_tol:
                errors.append(
                    f"{name} edge {e}: river profile mismatch vs {ref_name} edge {ref_e} "
                    f"(max_diff={diff:.5f} > {river_tol})"
                )
            mid_y = vals[len(vals) // 2]
            if mean_water_y is not None and mid_y >= mean_water_y - 0.05:
                errors.append(
                    f"{name} edge {e}: river midpoint not submerged "
                    f"(y={mid_y:.4f}, water_y={mean_water_y:.4f})"
                )
            if land_y is not None:
                for end_label, end_y in (("start", vals[0]), ("end", vals[-1])):
                    if abs(end_y - land_y) > river_tol:
                        errors.append(
                            f"{name} edge {e}: river {end_label} does not meet land_y "
                            f"({end_y:.4f} vs {land_y:.4f})"
                        )

    if river_water_spans:
        ref_name, ref_e, ref_tmin, ref_tmax = river_water_spans[0]
        for name, e, tmin, tmax in river_water_spans:
            d_min = abs(tmin - (-ref_tmax))
            d_max = abs(tmax - (-ref_tmin))
            if d_min > span_tol or d_max > span_tol:
                errors.append(
                    f"{name} edge {e}: river water span [{tmin:.3f}, {tmax:.3f}] "
                    f"mismatches {ref_name} edge {ref_e} [{-ref_tmax:.3f}, {-ref_tmin:.3f}]"
                )

    for name, e, mask, vals in coast_checks:
        mid_y = vals[len(vals) // 2]
        if mean_water_y is not None and mid_y >= mean_water_y - 0.05:
            errors.append(
                f"{name} edge {e}: coast_water midpoint not submerged "
                f"(y={mid_y:.4f}, water_y={mean_water_y:.4f})"
            )
        prev_water = bool((mask >> ((e + 5) % 6)) & 1)
        next_water = bool((mask >> ((e + 1) % 6)) & 1)
        if mean_water_y is not None:
            if prev_water and vals[0] >= mean_water_y - 0.05:
                errors.append(f"{name} edge {e}: shared water corner not submerged (y={vals[0]:.4f})")
            if not prev_water and vals[0] <= mean_water_y + 0.10:
                errors.append(f"{name} edge {e}: land-adjacent corner too low (y={vals[0]:.4f})")
            if next_water and vals[-1] >= mean_water_y - 0.05:
                errors.append(f"{name} edge {e}: shared water corner not submerged (y={vals[-1]:.4f})")
            if not next_water and vals[-1] <= mean_water_y + 0.10:
                errors.append(f"{name} edge {e}: land-adjacent corner too low (y={vals[-1]:.4f})")

    if errors:
        formatted = "\n  - ".join(errors[:25])
        extra = f"\n  ... and {len(errors) - 25} more" if len(errors) > 25 else ""
        raise RuntimeError(f"Seam check failed for {directory}:\n  - {formatted}{extra}")

    return SeamReport(
        directory=directory,
        tiles_checked=len(specs),
        land_edges=len(land_profiles),
        river_edges=len(river_profiles),
        coast_edges=len(coast_checks),
        water_edges=water_edges,
        max_land_diff=max_land_diff,
        max_river_diff=max_river_diff,
        water_y_spread=water_y_spread,
    )


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Assert hexagonal mangrove tile GLBs are seamless across shared edges."
    )
    parser.add_argument(
        "dirs",
        nargs="*",
        type=Path,
        help="Asset directories to check (default: assets/source assets/3d assets/impostors)",
    )
    parser.add_argument(
        "--land-tol",
        type=float,
        default=0.005,
        help="Max allowed height difference on land edges (default: 0.005)",
    )
    parser.add_argument(
        "--river-tol",
        type=float,
        default=0.03,
        help="Max allowed height difference on river edges (default: 0.03)",
    )
    parser.add_argument(
        "--water-tol",
        type=float,
        default=0.005,
        help="Max allowed height difference on water surfaces (default: 0.005)",
    )
    return parser.parse_args()


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)
    dirs = (
        args.dirs
        if args.dirs
        else [
            repo_root / "assets" / "source",
            repo_root / "assets" / "3d",
            repo_root / "assets" / "impostors",
        ]
    )

    failed = False
    for d in dirs:
        if not d.is_dir():
            print(f"Skipping missing directory: {d}", file=sys.stderr)
            continue
        try:
            rep = assert_directory_seamless(
                d,
                land_tol=args.land_tol,
                river_tol=args.river_tol,
                water_tol=args.water_tol,
            )
            print(
                f"OK {rep.directory}: {rep.tiles_checked} tiles "
                f"({rep.land_edges} land, {rep.river_edges} river, "
                f"{rep.coast_edges} coast, {rep.water_edges} open_water edges; "
                f"max_land_diff={rep.max_land_diff:.5f}, "
                f"max_river_diff={rep.max_river_diff:.5f}, "
                f"water_spread={rep.water_y_spread:.5f})"
            )
        except RuntimeError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
