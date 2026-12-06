#!/usr/bin/env python3
"""Optimize 3D GLB assets into low-poly impostors by trimming small triangles.

Triangles below --min-area are removed so large terrain/base/trunk triangles
stay intact, then glb-opt compacts vertex buffers and optimizes cache order.
"""

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942   # "BIN\0"
COS60 = 0.5
SIN60 = math.sqrt(3.0) * 0.5
DEFAULT_HEX_APOTHEM = 6.0
UNSIGNED_BYTE = 5121
UNSIGNED_SHORT = 5123
UNSIGNED_INT = 5125
FLOAT = 5126

COMPONENT_SIZES = {
    5120: 1,  # BYTE
    5121: 1,  # UNSIGNED_BYTE
    5122: 2,  # SHORT
    5123: 2,  # UNSIGNED_SHORT
    5125: 4,  # UNSIGNED_INT
    5126: 4,  # FLOAT
}
TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _accessor_elem_size(acc: dict) -> int:
    """Return the byte size of one element in a glTF accessor."""
    return COMPONENT_SIZES[acc["componentType"]] * TYPE_COUNTS[acc["type"]]


@dataclass(frozen=True)
class OptimizeResult:
    """Summary of a single GLB impostor optimization."""

    name: str
    src_tris: int
    dst_tris: int
    src_bytes: int
    dst_bytes: int
    skipped: bool = False


def read_glb(path: Path) -> tuple[dict, bytearray]:
    """Read a GLB v2 file and return (json_dict, bin_bytearray)."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"{path}: truncated GLB header")
        magic, version, _ = struct.unpack("<III", header)
        if magic != GLB_MAGIC or version != 2:
            raise ValueError(f"{path}: not a valid GLB v2 file")
        json_len, json_type = struct.unpack("<II", f.read(8))
        if json_type != CHUNK_JSON:
            raise ValueError(f"{path}: expected JSON chunk first")
        gltf = json.loads(f.read(json_len))
        bin_len, bin_type = struct.unpack("<II", f.read(8))
        if bin_type != CHUNK_BIN:
            raise ValueError(f"{path}: expected BIN chunk second")
        bin_data = bytearray(f.read(bin_len))
    return gltf, bin_data


def write_glb(path: Path, gltf: dict, bin_data: bytes | bytearray) -> None:
    """Write (json_dict, bin_data) to a 4-byte-aligned GLB v2 file."""
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_pad = (4 - len(bin_data) % 4) % 4
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data) + bin_pad
    with path.open("wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_data) + bin_pad, CHUNK_BIN))
        f.write(bin_data)
        if bin_pad:
            f.write(b"\x00" * bin_pad)


def count_glb_triangles(path: Path) -> int:
    """Return the total triangle count across all mesh primitives in a GLB."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"{path}: truncated GLB header")
        magic, version, _ = struct.unpack("<III", header)
        if magic != GLB_MAGIC or version != 2:
            raise ValueError(f"{path}: not a valid GLB v2 file")
        json_len, json_type = struct.unpack("<II", f.read(8))
        if json_type != CHUNK_JSON:
            raise ValueError(f"{path}: expected JSON chunk first")
        gltf = json.loads(f.read(json_len))

    accessors = gltf.get("accessors", [])
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            if "indices" in prim:
                tris += accessors[prim["indices"]]["count"] // 3
            else:
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None:
                    tris += accessors[pos_idx]["count"] // 3
    return tris


def _remap_accessors_and_repack_bin(gltf: dict, bin_data: bytearray) -> bytearray:
    """Drop unreferenced or 0-count accessors, drop unused bufferViews, and repack BIN."""
    referenced_accs: set[int] = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                referenced_accs.add(prim["indices"])
            referenced_accs.update(prim.get("attributes", {}).values())
            for tgt in prim.get("targets") or []:
                referenced_accs.update(tgt.values())
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            referenced_accs.add(skin["inverseBindMatrices"])
    for anim in gltf.get("animations", []):
        for sampler in anim.get("samplers", []):
            if "input" in sampler:
                referenced_accs.add(sampler["input"])
            if "output" in sampler:
                referenced_accs.add(sampler["output"])

    accessors = gltf.get("accessors", [])
    acc_remap: dict[int, int] = {}
    new_accessors = []
    for old_idx, acc in enumerate(accessors):
        if old_idx in referenced_accs and acc.get("count", 0) > 0:
            acc_remap[old_idx] = len(new_accessors)
            new_accessors.append(acc)
    gltf["accessors"] = new_accessors

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = acc_remap[prim["indices"]]
            attrs = prim.get("attributes", {})
            for k, v in list(attrs.items()):
                attrs[k] = acc_remap[v]
            for tgt in prim.get("targets") or []:
                for k, v in list(tgt.items()):
                    tgt[k] = acc_remap[v]
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = acc_remap[skin["inverseBindMatrices"]]
    for anim in gltf.get("animations", []):
        for sampler in anim.get("samplers", []):
            if "input" in sampler:
                sampler["input"] = acc_remap[sampler["input"]]
            if "output" in sampler:
                sampler["output"] = acc_remap[sampler["output"]]

    referenced_bvs: set[int] = set()
    for acc in new_accessors:
        if "bufferView" in acc:
            referenced_bvs.add(acc["bufferView"])
    for img in gltf.get("images", []):
        if "bufferView" in img:
            referenced_bvs.add(img["bufferView"])

    old_bvs = gltf.get("bufferViews", [])
    bv_remap: dict[int, int] = {}
    new_bvs = []
    new_bin = bytearray()
    for old_idx, bv in enumerate(old_bvs):
        if old_idx not in referenced_bvs:
            continue
        pad = (4 - len(new_bin) % 4) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)
        old_off = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        new_off = len(new_bin)
        new_bin.extend(bin_data[old_off : old_off + length])
        bv_copy = dict(bv)
        bv_copy["byteOffset"] = new_off
        bv_remap[old_idx] = len(new_bvs)
        new_bvs.append(bv_copy)

    gltf["bufferViews"] = new_bvs
    for acc in new_accessors:
        if "bufferView" in acc:
            acc["bufferView"] = bv_remap[acc["bufferView"]]
    for img in gltf.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = bv_remap[img["bufferView"]]
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(new_bin)
    return new_bin


def _is_on_hex_border(
    v: tuple[float, float, float], apothem: float, eps: float
) -> bool:
    """Return True if vertex XZ lies within eps of the pointy-top hex border."""
    x, _, z = v
    d = max(abs(x), abs(x * COS60 + z * SIN60), abs(x * COS60 - z * SIN60))
    return abs(d - apothem) <= eps


def _hex_dist(v: tuple[float, float, float]) -> float:
    """Return pointy-top hex apothem distance in XZ."""
    x, _, z = v
    return max(abs(x), abs(x * COS60 + z * SIN60), abs(x * COS60 - z * SIN60))


def _connected_border_mask(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    large_tri: list[bool],
    border_tri: list[bool],
    hex_apothem: float,
    border_eps: float,
) -> list[bool]:
    """Return mask of triangles belonging to components with interior large triangles."""
    n_tris = len(tris)
    parent = list(range(n_tris))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pos_map: dict[tuple[int, int, int], int] = {}
    for t, (i0, i1, i2) in enumerate(tris):
        rt = find(t)
        for idx in (i0, i1, i2):
            v = verts[idx]
            key = (round(v[0] * 10000), round(v[1] * 10000), round(v[2] * 10000))
            other = pos_map.get(key)
            if other is None:
                pos_map[key] = rt
            else:
                ro = find(other)
                if ro != rt:
                    parent[ro] = rt

    core_limit = hex_apothem - border_eps
    interior_large_comps: set[int] = set()
    for t, (i0, i1, i2) in enumerate(tris):
        if large_tri[t]:
            if (
                _hex_dist(verts[i0]) < core_limit
                or _hex_dist(verts[i1]) < core_limit
                or _hex_dist(verts[i2]) < core_limit
            ):
                interior_large_comps.add(find(t))

    return [
        border_tri[t] and find(t) in interior_large_comps
        for t in range(n_tris)
    ]


def trim_small_triangles(
    src: Path,
    dst: Path,
    min_area: float,
    hex_apothem: float,
    border_eps: float,
    omit_materials: set[str] | frozenset[str] = frozenset(),
) -> int:
    """Trim triangles with area < min_area (preserving hex border triangles) and compact BIN.

    Also omits any primitives whose material name is in `omit_materials`.
    Returns the source triangle count.
    """
    gltf, bin_data = read_glb(src)
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    materials = gltf.get("materials", [])
    src_tris = 0

    for mesh in gltf.get("meshes", []):
        kept_prims = []
        for prim in mesh.get("primitives", []):
            mat_idx = prim.get("material")
            mat_name = (
                materials[mat_idx].get("name", "")
                if mat_idx is not None and 0 <= mat_idx < len(materials)
                else ""
            )
            if any(pat in mat_name for pat in omit_materials):
                idx_acc_idx = prim.get("indices")
                if idx_acc_idx is not None and prim.get("mode", 4) == 4:
                    src_tris += accessors[idx_acc_idx]["count"] // 3
                continue
            if prim.get("mode", 4) != 4:
                kept_prims.append(prim)
                continue
            pos_idx = prim.get("attributes", {}).get("POSITION")
            idx_acc_idx = prim.get("indices")
            if pos_idx is None or idx_acc_idx is None:
                kept_prims.append(prim)
                continue

            pos_acc = accessors[pos_idx]
            pos_bv = buffer_views[pos_acc["bufferView"]]
            pos_off = pos_bv.get("byteOffset", 0) + pos_acc.get("byteOffset", 0)
            pos_stride = pos_bv.get("byteStride", 12)
            verts = [
                struct.unpack_from("<fff", bin_data, pos_off + i * pos_stride)
                for i in range(pos_acc["count"])
            ]

            idx_acc = accessors[idx_acc_idx]
            idx_bv = buffer_views[idx_acc["bufferView"]]
            idx_off = idx_bv.get("byteOffset", 0) + idx_acc.get("byteOffset", 0)
            ct = idx_acc["componentType"]
            if ct == UNSIGNED_SHORT:
                ch, step = "H", 2
            elif ct == UNSIGNED_INT:
                ch, step = "I", 4
            else:
                kept_prims.append(prim)
                continue

            fmt = "<" + ch
            fmt3 = "<" + ch * 3
            idx_count = idx_acc["count"]
            src_tris += idx_count // 3

            if min_area <= 0.0:
                kept_prims.append(prim)
                continue

            n_tris = idx_count // 3
            tris: list[tuple[int, int, int]] = []
            large_tri = [False] * n_tris
            border_tri = [False] * n_tris
            on_border = (
                [_is_on_hex_border(v, hex_apothem, border_eps) for v in verts]
                if border_eps > 0.0
                else None
            )

            any_large = False
            any_small_border = False
            for t in range(n_tris):
                i0, i1, i2 = struct.unpack_from(fmt3, bin_data, idx_off + t * 3 * step)
                tris.append((i0, i1, i2))
                v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
                bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
                cx = ay * bz - az * by
                cy = az * bx - ax * bz
                cz = ax * by - ay * bx
                if 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz) >= min_area:
                    large_tri[t] = True
                    any_large = True
                elif on_border is not None and (on_border[i0] or on_border[i1] or on_border[i2]):
                    border_tri[t] = True
                    any_small_border = True

            keep_border = (
                _connected_border_mask(
                    verts, tris, large_tri, border_tri, hex_apothem, border_eps
                )
                if any_large and any_small_border
                else None
            )

            kept_inds: list[int] = []
            for t, (i0, i1, i2) in enumerate(tris):
                if large_tri[t] or (keep_border is not None and keep_border[t]):
                    kept_inds.extend((i0, i1, i2))

            if not kept_inds:
                idx_acc["count"] = 0
                continue

            if len(kept_inds) < idx_count:
                # Compact referenced vertices across all attributes of this primitive.
                used_verts: list[int] = []
                v_remap: dict[int, int] = {}
                for old_v in kept_inds:
                    if old_v not in v_remap:
                        v_remap[old_v] = len(used_verts)
                        used_verts.append(old_v)
                kept_inds = [v_remap[v] for v in kept_inds]

                for attr_name, attr_acc_idx in prim.get("attributes", {}).items():
                    attr_acc = accessors[attr_acc_idx]
                    attr_bv = buffer_views[attr_acc["bufferView"]]
                    elem_size = _accessor_elem_size(attr_acc)
                    attr_stride = attr_bv.get("byteStride", elem_size)
                    attr_off = attr_bv.get("byteOffset", 0) + attr_acc.get("byteOffset", 0)
                    packed = bytearray(len(used_verts) * elem_size)
                    for new_i, old_i in enumerate(used_verts):
                        src_start = attr_off + old_i * attr_stride
                        packed[new_i * elem_size : (new_i + 1) * elem_size] = bin_data[
                            src_start : src_start + elem_size
                        ]
                    bin_data[attr_off : attr_off + len(packed)] = packed
                    attr_acc["count"] = len(used_verts)
                    attr_bv["byteLength"] = len(packed)
                    attr_bv.pop("byteStride", None)
                    if attr_name == "POSITION":
                        kept_pos = [verts[old_i] for old_i in used_verts]
                        attr_acc["min"] = [min(p[c] for p in kept_pos) for c in range(3)]
                        attr_acc["max"] = [max(p[c] for p in kept_pos) for c in range(3)]

            for k, val in enumerate(kept_inds):
                struct.pack_into(fmt, bin_data, idx_off + k * step, val)
            idx_acc["count"] = len(kept_inds)
            idx_bv["byteLength"] = len(kept_inds) * step
            kept_prims.append(prim)

        mesh["primitives"] = kept_prims

    new_bin = _remap_accessors_and_repack_bin(gltf, bin_data)
    write_glb(dst, gltf, new_bin)
    return src_tris


def prune_empty_primitives(path: Path) -> None:
    """Remove any 0-triangle primitives and 0-count accessors if glb-opt simplified a submesh to 0."""
    gltf, bin_data = read_glb(path)
    accessors = gltf.get("accessors", [])
    if not any(acc.get("count", 0) == 0 for acc in accessors):
        return

    for mesh in gltf.get("meshes", []):
        kept = []
        for prim in mesh.get("primitives", []):
            idx_acc = prim.get("indices")
            pos_acc = prim.get("attributes", {}).get("POSITION")
            if idx_acc is not None and accessors[idx_acc].get("count", 0) == 0:
                continue
            if pos_acc is not None and accessors[pos_acc].get("count", 0) == 0:
                continue
            kept.append(prim)
        mesh["primitives"] = kept

    new_bin = _remap_accessors_and_repack_bin(gltf, bin_data)
    write_glb(path, gltf, new_bin)


def resolve_glb_opt(explicit: str | None, repo_root: Path) -> str:
    """Locate the glb-opt executable."""
    if explicit:
        return explicit
    found = shutil.which("glb-opt")
    if found:
        return found
    local_bin = repo_root / "glb-opt" / "target" / "release" / "glb-opt"
    if local_bin.is_file():
        return str(local_bin)
    raise FileNotFoundError(
        "glb-opt not found in PATH or glb-opt/target/release/glb-opt; "
        "pass --glb-opt or install glb-opt"
    )


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a compact human-readable string."""
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def optimize_one(
    src: Path,
    dst: Path,
    glb_opt: str,
    min_area: float,
    hex_apothem: float,
    border_eps: float,
    ratio: float,
    error: float,
    preserve_colors: bool,
    force: bool,
    dry_run: bool,
    omit_materials: set[str] | frozenset[str] = frozenset(),
) -> OptimizeResult:
    """Optimize a single GLB file into a low-poly impostor."""
    src_bytes = src.stat().st_size

    if not force and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return OptimizeResult(
            name=src.name,
            src_tris=count_glb_triangles(src),
            dst_tris=count_glb_triangles(dst),
            src_bytes=src_bytes,
            dst_bytes=dst.stat().st_size,
            skipped=True,
        )

    if dry_run:
        src_tris = count_glb_triangles(src)
        print(
            f"DRY-RUN: trim(min_area={min_area}) + "
            f"{glb_opt} --ratio {ratio:.4f} --error {error} {src} {dst}"
        )
        return OptimizeResult(
            name=src.name,
            src_tris=src_tris,
            dst_tris=src_tris,
            src_bytes=src_bytes,
            dst_bytes=0,
            skipped=False,
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_trimmed = dst.with_suffix(".trimmed.glb.tmp")
    tmp_opt = dst.with_suffix(".opt.glb.tmp")

    try:
        src_tris = trim_small_triangles(
            src, tmp_trimmed, min_area, hex_apothem, border_eps, omit_materials
        )
        cmd = [
            glb_opt,
            "--ratio",
            f"{ratio:.6f}",
            "--error",
            str(error),
        ]
        if preserve_colors:
            cmd.append("--preserve-colors")
        cmd.extend([str(tmp_trimmed), str(tmp_opt)])
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        prune_empty_primitives(tmp_opt)
        tmp_opt.replace(dst)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"glb-opt failed on {src.name}: {exc.stderr.strip()}") from exc
    finally:
        tmp_trimmed.unlink(missing_ok=True)
        tmp_opt.unlink(missing_ok=True)

    return OptimizeResult(
        name=src.name,
        src_tris=src_tris,
        dst_tris=count_glb_triangles(dst),
        src_bytes=src_bytes,
        dst_bytes=dst.stat().st_size,
        skipped=False,
    )


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Optimize 3D .glb assets into impostors by trimming small triangles and compacting with glb-opt."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input .glb files (default: all *.glb in assets/3d/)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=repo_root / "assets" / "impostors",
        help="Output directory for impostor .glb files (default: assets/impostors)",
    )
    parser.add_argument(
        "-a",
        "--min-area",
        type=float,
        default=0.01,
        help="Drop triangles with area below this threshold in GLB units^2 (default: 0.01)",
    )
    parser.add_argument(
        "--hex-apothem",
        type=float,
        default=DEFAULT_HEX_APOTHEM,
        help="Hex tile center-to-side distance for border preservation (default: 6.0)",
    )
    parser.add_argument(
        "--border-eps",
        type=float,
        default=0.1,
        help="Distance band around hex borders where all triangles are preserved; 0 disables (default: 0.1)",
    )
    parser.add_argument(
        "-r",
        "--ratio",
        type=float,
        default=1.0,
        help="Optional glb-opt triangle ratio in (0, 1] after trimming (default: 1.0, compact only)",
    )
    parser.add_argument(
        "-e",
        "--error",
        type=float,
        default=0.01,
        help="Maximum normalized geometric error for glb-opt when --ratio < 1.0 (default: 0.01)",
    )
    parser.add_argument(
        "--preserve-colors",
        action="store_true",
        help="Forward --preserve-colors to glb-opt",
    )
    parser.add_argument(
        "--omit-material",
        action="append",
        default=[],
        metavar="NAME",
        help="Omit primitives whose material name matches NAME (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--glb-opt",
        default=None,
        help="Path to glb-opt binary (default: auto-detect)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker threads (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Rebuild impostors even if output is newer than input",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print planned operations without writing files",
    )
    return parser.parse_args()


def main() -> int:
    """Run impostor optimization across the requested GLB files."""
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)

    if args.min_area < 0.0:
        print("Error: --min-area must be >= 0", file=sys.stderr)
        return 2
    if not (0.0 < args.ratio <= 1.0):
        print("Error: --ratio must be in (0, 1]", file=sys.stderr)
        return 2
    if args.error < 0.0:
        print("Error: --error must be >= 0", file=sys.stderr)
        return 2

    glb_opt = resolve_glb_opt(args.glb_opt, repo_root)

    if args.inputs:
        inputs = [p for p in args.inputs if p.is_file()]
        missing = [p for p in args.inputs if not p.is_file()]
        if missing:
            for p in missing:
                print(f"Error: input file not found: {p}", file=sys.stderr)
            return 1
    else:
        inputs = sorted((repo_root / "assets" / "3d").glob("*.glb"))

    if not inputs:
        print("No .glb files found to optimize.", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    results: list[OptimizeResult] = []
    omit_materials = {
        name.strip()
        for entry in args.omit_material
        for name in entry.split(",")
        if name.strip()
    }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(
                optimize_one,
                src,
                args.output_dir / src.name,
                glb_opt,
                args.min_area,
                args.hex_apothem,
                args.border_eps,
                args.ratio,
                args.error,
                args.preserve_colors,
                args.force,
                args.dry_run,
                omit_materials,
            ): src
            for src in inputs
        }
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: r.name)
    for res in results:
        tag = " (cached)" if res.skipped else ""
        print(
            f"  {res.name:<28} "
            f"{res.src_tris:>9,} -> {res.dst_tris:>6,} tris  "
            f"({format_bytes(res.src_bytes)} -> {format_bytes(res.dst_bytes)}){tag}"
        )

    elapsed = time.monotonic() - t0
    total_src_tris = sum(r.src_tris for r in results)
    total_dst_tris = sum(r.dst_tris for r in results)
    total_src_bytes = sum(r.src_bytes for r in results)
    total_dst_bytes = sum(r.dst_bytes for r in results)
    built = sum(1 for r in results if not r.skipped)
    print(
        f"\nOptimized {built}/{len(results)} GLBs in {elapsed:.2f}s -> {args.output_dir}\n"
        f"Total: {total_src_tris:,} -> {total_dst_tris:,} tris "
        f"({format_bytes(total_src_bytes)} -> {format_bytes(total_dst_bytes)})"
    )
    if not args.dry_run:
        from assert_seamless import assert_directory_seamless

        rep = assert_directory_seamless(args.output_dir)
        if rep.tiles_checked:
            print(
                f"Seamless check OK ({rep.directory}): {rep.tiles_checked} tiles "
                f"(max_land_diff={rep.max_land_diff:.5f}, "
                f"max_river_diff={rep.max_river_diff:.5f})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
