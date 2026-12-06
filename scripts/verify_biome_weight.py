#!/usr/bin/env python3
"""Verify that ground tiles (`receiver_ground`) have `biome_weight == 1` everywhere."""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def read_glb(path: Path) -> tuple[dict, bytes]:
    """Parse a binary glTF (.glb) file into its JSON chunk and BIN buffer."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"{path}: truncated GLB header")
        magic, version, _ = struct.unpack("<III", header)
        if magic != 0x46546C67 or version != 2:
            raise ValueError(f"{path}: not a glTF 2.0 binary")

        json_data: dict | None = None
        bin_data = b""
        while True:
            chunk_hdr = f.read(8)
            if not chunk_hdr:
                break
            chunk_len, chunk_type = struct.unpack("<II", chunk_hdr)
            payload = f.read(chunk_len)
            if chunk_type == 0x4E4F534A:  # JSON
                json_data = json.loads(payload.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_data = payload

    if json_data is None:
        raise ValueError(f"{path}: missing JSON chunk")
    return json_data, bin_data


def read_image_bytes(gltf: dict, bin_data: bytes, tex_index: int) -> bytes:
    """Extract raw image bytes for a glTF texture index."""
    tex = gltf["textures"][tex_index]
    img = gltf["images"][tex["source"]]
    bv = gltf["bufferViews"][img["bufferView"]]
    offset = bv.get("byteOffset", 0)
    return bin_data[offset : offset + bv["byteLength"]]


def read_texcoord1_x(gltf: dict, bin_data: bytes, acc_index: int) -> np.ndarray:
    """Read TEXCOORD_1.x (f32) from a glTF VEC2 accessor."""
    acc = gltf["accessors"][acc_index]
    if acc.get("componentType") != 5126 or acc.get("type") != "VEC2":
        raise ValueError(
            f"Unexpected TEXCOORD_1 accessor format: {acc.get('componentType')} {acc.get('type')}"
        )
    bv = gltf["bufferViews"][acc["bufferView"]]
    stride = bv.get("byteStride", 8)
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    if stride == 8:
        arr = np.frombuffer(bin_data, dtype="<f4", count=count * 2, offset=offset)
        return arr.reshape(count, 2)[:, 0]
    vals = np.empty(count, dtype=np.float32)
    for i in range(count):
        vals[i] = struct.unpack_from("<f", bin_data, offset + i * stride)[0]
    return vals


PURE_GROUND_TILES = {
    "db_02_full_land",
    "db_02b_full_land_grove",
    "db_02d_full_land_meadow",
}


def check_glb(
    path: Path, material_name: str, tol: float, require_all_one: bool
) -> tuple[bool, str]:
    """Check all primitives with `material_name` in `path` for `biome_weight`."""
    gltf, bin_data = read_glb(path)
    materials = gltf.get("materials", [])
    target_mat_indices = {
        idx for idx, m in enumerate(materials) if m.get("name") == material_name
    }

    prims: list[tuple[int, dict]] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mat_idx = prim.get("material")
            if mat_idx in target_mat_indices:
                prims.append((mat_idx, prim))

    if not prims:
        return True, f"SKIP (no {material_name!r} primitive)"

    strict_one = require_all_one or path.stem in PURE_GROUND_TILES
    all_ok = True
    details: list[str] = []
    for mat_idx, prim in prims:
        mat = materials[mat_idx]
        occ = mat.get("occlusionTexture")
        if occ is not None:
            raw = read_image_bytes(gltf, bin_data, occ["index"])
            img = Image.open(io.BytesIO(raw))
            arr = np.asarray(img, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            bw = arr / 255.0
            src_kind = f"occlusionTexture({img.mode} {img.width}x{img.height})"
        elif "TEXCOORD_1" in prim.get("attributes", {}):
            bw = read_texcoord1_x(gltf, bin_data, prim["attributes"]["TEXCOORD_1"])
            src_kind = f"TEXCOORD_1({len(bw)} verts)"
        else:
            all_ok = False
            details.append(
                "MISSING occlusionTexture and TEXCOORD_1 (runtime defaults biome_weight to 0.0)"
            )
            continue

        min_bw = float(bw.min())
        max_bw = float(bw.max())
        mean_bw = float(bw.mean())
        non_one_pct = float((bw < 1.0 - tol).mean() * 100.0)
        if strict_one and min_bw < 1.0 - tol:
            all_ok = False
            details.append(
                f"{src_kind}: min={min_bw:.4f}, max={max_bw:.4f}, mean={mean_bw:.4f}, "
                f"<1={non_one_pct:.1f}%"
            )
        elif not strict_one and max_bw < 1.0 - tol:
            all_ok = False
            details.append(
                f"{src_kind}: max={max_bw:.4f} (expected some unconstrained ground = 1.0)"
            )
        elif min_bw >= 1.0 - tol:
            details.append(f"{src_kind}: all 1.0 (min={min_bw:.4f})")
        else:
            details.append(
                f"{src_kind}: feature mask present (min={min_bw:.4f}, max={max_bw:.4f}, "
                f"mean={mean_bw:.4f}, <1={non_one_pct:.1f}%)"
            )

    status = "PASS" if all_ok else "FAIL"
    return all_ok, f"{status} | " + "; ".join(details)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify ground tile biome_weight masks."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="GLB files or directories to check (default: assets/3d/db_*.glb)",
    )
    parser.add_argument(
        "--material",
        default="receiver_ground",
        help="Material name to inspect (default: receiver_ground)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1.0 / 255.0 + 1e-6,
        help="Tolerance below 1.0 (default: ~1/255)",
    )
    parser.add_argument(
        "--all-one",
        action="store_true",
        help="Require biome_weight == 1.0 everywhere on all checked files",
    )
    args = parser.parse_args()

    targets: list[Path] = []
    if args.paths:
        for raw in args.paths:
            inp = Path(raw)
            if inp.is_dir():
                targets.extend(sorted(inp.glob("db_*.glb")))
            elif inp.is_file():
                targets.append(inp)
            else:
                print(f"error: path not found: {inp}", file=sys.stderr)
                return 2
    else:
        targets = sorted(Path("assets/3d").glob("db_*.glb"))

    if not targets:
        print("error: no .glb files found", file=sys.stderr)
        return 2

    failures = 0
    for path in targets:
        ok, msg = check_glb(path, args.material, args.tol, args.all_one)
        if not ok:
            failures += 1
        print(f"{path}: {msg}")

    print(f"\nChecked {len(targets)} file(s): {len(targets) - failures} passed, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
