#!/usr/bin/env python3
"""Overlay true tile rim polylines on a render.

For each cell in a `--export-world-map` cells.csv (use
--world-map-match-render so generation matches the render), project the
source GLB's rim vertices through the exact sprite placement math
(src/app/paint.rs: sx = (tile_px/sqrt3)*wx, sy = (row_dy/1.5)*wz -
wy*y_scale, y_scale = px_per_world*cos(pitch)) with per-vertex heights
and the mesh3d yaw convention (yaw_radians = -yaw*60deg).

Ground-plane affine constants were fitted from --pick grids at zoom
0.5/1/2/4 (exact linear scaling, centres fixed at pan=0, yaw=0).

Examples:
  iso-hex-renderer --export-world-map /tmp/worldmap --world-map-match-render
  scripts/hex_overlay.py render.png --cells /tmp/worldmap/cells.csv
  scripts/hex_overlay.py render.png --cells /tmp/worldmap/cells.csv --zoom 4 \
      --crop 700,300,900,600 --out /tmp/zoom4-grid.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

AX, BX = 133.02, 0.02  # sx = AX*wx + BX*wz + W/2 (at 1080p, zoom 1)
AY, BY = 0.019, 94.08  # sy = AY*wx + BY*(wz - wy) + H/2
GLB_APOTHEM = 6.0
GLB_TO_WORLD = math.sqrt(3.0) / 12.0


def read_glb_positions(path: Path) -> np.ndarray:
    data = path.read_bytes()
    (jlen,) = struct.unpack_from("<I", data, 12)
    js = json.loads(data[20 : 20 + jlen])
    off = 20 + jlen
    (blen,) = struct.unpack_from("<I", data, off)
    bb = data[off + 8 : off + 8 + blen]
    mats = js.get("materials", [])
    want = {i for i, m in enumerate(mats) if m.get("name") == "receiver_ground"}
    out = []
    for mesh in js.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if want and prim.get("material") not in want:
                continue
            acc = js["accessors"][prim["attributes"]["POSITION"]]
            bv = js["bufferViews"][acc["bufferView"]]
            start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", 12)
            if stride == 12:
                out.append(np.frombuffer(bb, dtype="<f4", count=acc["count"] * 3, offset=start).reshape(-1, 3))
            else:
                out.append(np.array([struct.unpack_from("<fff", bb, start + i * stride) for i in range(acc["count"])]))
    if not out:
        raise ValueError(f"{path}: no ground positions")
    return np.vstack(out)


def rim_polylines(pos: np.ndarray) -> list[np.ndarray]:
    """Per-edge rim vertex chains (sorted along edge), GLB local coords."""
    polys = []
    for e in range(6):
        a = math.radians(e * 60)
        nx, nz = math.cos(a), math.sin(a)
        d = pos[:, 0] * nx + pos[:, 2] * nz
        sel = np.abs(d - GLB_APOTHEM) <= 0.08
        pts = pos[sel]
        if len(pts) == 0:
            polys.append(np.empty((0, 3)))
            continue
        t = -pts[:, 0] * nz + pts[:, 2] * nx
        polys.append(pts[np.argsort(t)])
    return polys


def variant_dirs(repo: Path) -> list[str]:
    text = (repo / "src/renderer/mod.rs").read_text()
    m = re.search(r"TILE_VARIANT_DIRS[^=]*=\s*\[(.*?)\];", text, re.S)
    if not m:
        raise ValueError("TILE_VARIANT_DIRS not found in src/renderer/mod.rs")
    return re.findall(r'"([^"]+)"', m.group(1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="render PNG to overlay")
    ap.add_argument("--cells", required=True, help="cells.csv from --export-world-map")
    ap.add_argument("--out", default=None, help="output PNG (default: <image>-grid.png beside the input)")
    ap.add_argument("--crop", default=None, help="X,Y,W,H crop applied after overlay (output is upscaled 2x)")
    ap.add_argument("--zoom", type=float, default=1.0, help="camera zoom the render was taken at (pan/yaw assumed 0)")
    ap.add_argument("--flat", action="store_true", help="project at wy=0 (ground-plane reference, ignores heights)")
    ap.add_argument("--rim-scale", type=float, default=1.0, help="scale rim offsets from cell centre (bake fit calibration)")
    ap.add_argument("--repo", default=None, help="repo root (default: parent of scripts/)")
    ap.add_argument("--width", type=int, default=2, help="line width px")
    args = ap.parse_args()

    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent.parent
    dirs = variant_dirs(repo)

    cells: dict[tuple[int, int], tuple[float, float, float, int, int]] = {}
    with open(args.cells) as f:
        for row in csv.DictReader(f):
            key = (int(row["q"]), int(row["r"]))
            # last occurrence wins (renderer draw order over streaming duplicates)
            cells[key] = (float(row["world_x"]), float(row["world_y"]), float(row["world_z"]), int(row["variant"]), int(row["yaw"]))

    img = Image.open(args.image).convert("RGB")
    rw, rh = img.size
    scale = args.zoom * (rh / 1080.0)
    cx0, cy0 = rw / 2.0, rh / 2.0

    def to_px(wx: float, wy: float, wz: float) -> tuple[float, float]:
        return (AX * scale * wx + BX * scale * wz + cx0, AY * scale * wx + BY * scale * (wz - wy) + cy0)

    draw = ImageDraw.Draw(img)
    cache: dict[int, list[np.ndarray]] = {}
    drawn = 0
    for wx, wy, wz, variant, yaw in cells.values():
        if variant >= len(dirs):
            continue
        name = dirs[variant]
        if name.startswith("features/"):
            continue
        if variant not in cache:
            glb = repo / "assets/source" / f"{name}.glb"
            if not glb.is_file():
                print(f"warning: missing {glb}, skipping variant {name}", file=sys.stderr)
                cache[variant] = []
                continue
            cache[variant] = rim_polylines(read_glb_positions(glb))
        theta = math.radians(yaw * 60)
        ct, st = math.cos(theta), math.sin(theta)
        for poly in cache[variant]:
            if len(poly) < 2:
                continue
            line = []
            for lx, ly, lz in poly:
                ox = (lx * ct - lz * st) * GLB_TO_WORLD * args.rim_scale
                oz = (lx * st + lz * ct) * GLB_TO_WORLD * args.rim_scale
                oy = (ly * GLB_TO_WORLD * args.rim_scale) if not args.flat else 0.0
                base_y = 0.0 if args.flat else wy
                line.append(to_px(wx + ox, base_y + oy, wz + oz))
            draw.line(line, fill=(255, 40, 40), width=args.width)
            drawn += 1

    if args.crop:
        parts = [int(v) for v in args.crop.split(",")]
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            print("error: --crop must be X,Y,W,H with W,H > 0", file=sys.stderr)
            return 2
        x, y, w, h = parts
        img = img.crop((x, y, x + w, y + h)).resize((w * 2, h * 2), Image.NEAREST)

    out = Path(args.out) if args.out else Path(args.image).with_name(Path(args.image).stem + "-grid.png")
    img.save(out)
    print(f"{out} ({drawn} edge polylines, {len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
