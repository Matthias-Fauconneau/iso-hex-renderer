#!/usr/bin/env python3
"""Align a set of GLB meshes uniformly along Y so the global minimum world Y is 0."""

import argparse
import glob
import json
import os
import struct
import sys
from pathlib import Path

from assert_seamless import assert_directory_seamless

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942   # "BIN\0"
FLOAT32_COMPONENT_TYPE = 5126


def read_glb(path: Path) -> tuple[dict, bytearray]:
    """Read a GLB v2 file and return (json_dict, bin_bytearray)."""
    with path.open("rb") as f:
        magic, version, total_len = struct.unpack("<III", f.read(12))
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
        if total_len != 12 + 8 + json_len + 8 + bin_len:
            raise ValueError(f"{path}: unexpected GLB length")
    return gltf, bin_data


def write_glb(path: Path, gltf: dict, bin_data: bytearray) -> None:
    """Write (json_dict, bin_bytearray) to a 4-byte-aligned GLB v2 file."""
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_data) % 4)) % 4
    if bin_pad:
        bin_data.extend(b"\x00" * bin_pad)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    with path.open("wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_data), CHUNK_BIN))
        f.write(bin_data)


def iter_position_accessors(path: Path, gltf: dict):
    """Yield (accessor_dict, byte_offset, count) for each unique POSITION accessor."""
    for node in gltf.get("nodes", []):
        if any(k in node for k in ("translation", "rotation", "scale", "matrix")):
            raise ValueError(f"{path}: non-identity node transforms are not supported")

    seen = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_idx = prim.get("attributes", {}).get("POSITION")
            if acc_idx is None or acc_idx in seen:
                continue
            seen.add(acc_idx)
            acc = gltf["accessors"][acc_idx]
            if acc.get("componentType") != FLOAT32_COMPONENT_TYPE or acc.get("type") != "VEC3":
                raise ValueError(f"{path}: unsupported POSITION accessor format: {acc}")
            bv = gltf["bufferViews"][acc["bufferView"]]
            stride = bv.get("byteStride", 12)
            if stride != 12:
                raise ValueError(f"{path}: unsupported POSITION byteStride={stride}")
            offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            yield acc, offset, acc["count"]


def get_prev_offset(gltf: dict) -> float:
    """Return the previously applied Y offset stored in asset.extras, or 0.0."""
    extras = gltf.get("asset", {}).get("extras")
    if isinstance(extras, dict) and "align_y_offset" in extras:
        return float(extras["align_y_offset"])
    return 0.0


def set_offset_metadata(gltf: dict, offset: float) -> None:
    """Store the applied uniform Y offset in glTF asset.extras."""
    asset = gltf.setdefault("asset", {"version": "2.0"})
    extras = asset.setdefault("extras", {})
    extras["align_y_offset"] = offset


def inspect_y_state(path: Path) -> tuple[float, float]:
    """Return (current_min_y, prev_offset) for a GLB file."""
    gltf, bin_data = read_glb(path)
    min_y = float("inf")
    for _, offset, count in iter_position_accessors(path, gltf):
        for i in range(count):
            y = struct.unpack_from("<f", bin_data, offset + i * 12 + 4)[0]
            if y < min_y:
                min_y = y
    return min_y, get_prev_offset(gltf)


def apply_target_offset(path: Path, target_offset: float) -> tuple[float, float, float]:
    """Adjust a GLB from its stored offset to target_offset along Y.

    Returns (delta_applied, new_min_y, new_max_y).
    """
    gltf, bin_data = read_glb(path)
    prev_offset = get_prev_offset(gltf)
    delta = target_offset - prev_offset
    file_min_y = float("inf")
    file_max_y = float("-inf")

    for acc, offset, count in iter_position_accessors(path, gltf):
        lo_y = float("inf")
        hi_y = float("-inf")
        for i in range(count):
            pos = offset + i * 12 + 4
            y = struct.unpack_from("<f", bin_data, pos)[0] + delta
            struct.pack_into("<f", bin_data, pos, y)
            y32 = struct.unpack_from("<f", bin_data, pos)[0]
            if y32 < lo_y:
                lo_y = y32
            if y32 > hi_y:
                hi_y = y32
        if count > 0:
            if "min" in acc:
                acc["min"][1] = lo_y
            if "max" in acc:
                acc["max"][1] = hi_y
            file_min_y = min(file_min_y, lo_y)
            file_max_y = max(file_max_y, hi_y)

    set_offset_metadata(gltf, target_offset)
    write_glb(path, gltf, bin_data)
    return delta, file_min_y, file_max_y


def resolve_targets(inputs: list[str]) -> list[Path]:
    """Expand file/directory arguments into a sorted list of unique GLB paths."""
    if not inputs:
        patterns = ["assets/source/dense_*.glb", "assets/source/tile_*.glb", "ulam/mangrove/*.glb"]
        paths = [Path(p) for pat in patterns for p in glob.glob(pat)]
        return sorted(set(paths))

    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.glb")))
        elif p.is_file():
            paths.append(p)
        else:
            matches = [Path(m) for m in glob.glob(raw)]
            if not matches:
                raise FileNotFoundError(f"No matching GLB files for: {raw}")
            paths.extend(matches)
    return sorted(set(paths))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check global minimum world Y across GLB tiles and translate them uniformly so min Y == 0."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="GLB files, directories, or globs (defaults to assets/source/{dense,tile}_*.glb and ulam/mangrove/*.glb)",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Only inspect and report global minimum Y without modifying files.",
    )
    args = parser.parse_args()

    targets = resolve_targets(args.paths)
    if not targets:
        print("No GLB files found.", file=sys.stderr)
        return 1

    global_orig_min_y = float("inf")
    states: list[tuple[Path, float, float]] = []
    for path in targets:
        cur_min_y, prev_offset = inspect_y_state(path)
        orig_min_y = cur_min_y - prev_offset
        global_orig_min_y = min(global_orig_min_y, orig_min_y)
        states.append((path, cur_min_y, prev_offset))

    target_offset = -global_orig_min_y
    to_update = [(p, cur, prev) for p, cur, prev in states if abs(target_offset - prev) >= 1e-7]

    print(
        f"Checked {len(targets)} GLB file(s). "
        f"Original global min Y = {global_orig_min_y:.9f}, target offset = {target_offset:+.9f}"
    )
    if not to_update:
        print("All files are already at the target offset; no changes needed.")
        if not args.dry_run:
            for d in sorted({p.parent for p in targets}):
                rep = assert_directory_seamless(d)
                if rep.tiles_checked:
                    print(
                        f"Seamless check OK ({rep.directory}): {rep.tiles_checked} tiles "
                        f"(max_land_diff={rep.max_land_diff:.5f}, "
                        f"max_river_diff={rep.max_river_diff:.5f})"
                    )
        return 0

    if args.dry_run:
        print(f"Dry run: would update {len(to_update)} file(s) to offset {target_offset:+.9f}.")
        return 0

    new_global_min_y = float("inf")
    for path, _, _ in to_update:
        _, lo, _ = apply_target_offset(path, target_offset)
        new_global_min_y = min(new_global_min_y, lo)

    for path, cur, prev in states:
        if abs(target_offset - prev) < 1e-7:
            new_global_min_y = min(new_global_min_y, cur)

    print(
        f"Updated {len(to_update)} GLB file(s) to offset {target_offset:+.9f} "
        f"(stored in asset.extras.align_y_offset). Global min Y = {new_global_min_y:.9f}"
    )
    for d in sorted({p.parent for p in targets}):
        rep = assert_directory_seamless(d)
        if rep.tiles_checked:
            print(
                f"Seamless check OK ({rep.directory}): {rep.tiles_checked} tiles "
                f"(max_land_diff={rep.max_land_diff:.5f}, "
                f"max_river_diff={rep.max_river_diff:.5f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
