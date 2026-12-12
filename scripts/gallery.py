#!/usr/bin/env python3
"""Render a labeled contact-sheet gallery of all hex tile variants using `baker`."""

from __future__ import annotations

import argparse
import fnmatch
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FAMILY_ORDER = ("tile_", "dense_", "water_", "coast_", "mouth_", "debug_")


def family_sort_key(path: Path) -> tuple[int, str]:
    name = path.stem
    for idx, prefix in enumerate(FAMILY_ORDER):
        if name.startswith(prefix):
            return (idx, name)
    return (len(FAMILY_ORDER), name)


def ensure_binary(repo_root: Path, arg: str | None, name: str) -> Path:
    if arg:
        bin_path = Path(arg)
        if not bin_path.is_absolute():
            bin_path = repo_root / bin_path
        if not bin_path.is_file():
            sys.exit(f"error: {name} binary not found: {bin_path}")
        return bin_path

    bin_path = repo_root / "target" / "release" / name
    if not bin_path.is_file():
        print(f"Building release {name}...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--bin", name],
            cwd=repo_root,
            check=True,
        )
    return bin_path


def ensure_baker(repo_root: Path, baker_arg: str | None) -> Path:
    return ensure_binary(repo_root, baker_arg, "baker")


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except (ImportError, OSError):
                break  # Pillow built without freetype (_imagingft missing)
    return ImageFont.load_default()


def render_tile(
    baker: Path,
    glb_path: Path,
    out_png: Path,
    size: int,
    view: str,
    scale: str,
    mode: str = "albedo",
    tight_fit: bool = False,
) -> None:
    cmd = [
        str(baker),
        "--ortho",
        "--resolution",
        str(size),
        "--scale",
        scale,
        "--view",
        view,
        "--mode",
        mode,
        "--output",
        str(out_png),
    ]
    if tight_fit:
        cmd.append("--tight-fit")
    cmd.append(str(glb_path))
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def discover_glbs(input_dir: Path, filter_pat: str | None) -> list[Path]:
    glbs = sorted(input_dir.glob("*.glb"), key=family_sort_key)
    if filter_pat:
        pat = filter_pat if any(c in filter_pat for c in "*?[") else f"*{filter_pat}*"
        glbs = [p for p in glbs if fnmatch.fnmatch(p.stem, pat)]
    return glbs


def compose_gallery(
    tiles: list[tuple[Path, Image.Image]],
    source_label: str,
    out_path: Path,
    size: int,
    cols_arg: int,
    view: str,
    kind_label: str = "Tile Variant Gallery",
    unit_label: str = "tiles",
) -> tuple[int, int]:
    cols = max(1, min(cols_arg, len(tiles)))
    rows = math.ceil(len(tiles) / cols)

    pad = 12
    label_h = 26
    header_h = 40
    cell_w = size + pad * 2
    cell_h = size + label_h + pad * 2
    canvas_w = cols * cell_w + pad
    canvas_h = header_h + rows * cell_h + pad

    bg_color = (22, 27, 32, 255)
    card_bg = (30, 37, 44, 255)
    card_border = (48, 58, 68, 255)
    text_color = (218, 226, 234, 255)
    muted_color = (142, 156, 170, 255)

    canvas = Image.new("RGBA", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(16)
    label_font = load_font(13)

    title = f"{kind_label}  |  {source_label}  |  view={view}  |  {len(tiles)} {unit_label}"
    draw.text((pad, 11), title, fill=text_color, font=title_font)

    for idx, (glb, thumb) in enumerate(tiles):
        col = idx % cols
        row = idx // cols
        x0 = pad + col * cell_w
        y0 = header_h + row * cell_h
        x1 = x0 + cell_w - pad
        y1 = y0 + cell_h - pad

        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=6,
            fill=card_bg,
            outline=card_border,
            width=1,
        )

        tx = x0 + (cell_w - pad - thumb.width) // 2
        ty = y0 + pad // 2 + (size - thumb.height) // 2
        canvas.alpha_composite(thumb, (tx, ty))

        label = glb.stem
        bbox = draw.textbbox((0, 0), label, font=label_font)
        tw = bbox[2] - bbox[0]
        lx = x0 + max(4, (cell_w - pad - tw) // 2)
        ly = y1 - label_h + 4
        draw.text((lx, ly), label, fill=muted_color, font=label_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.png")
    canvas.convert("RGB").save(tmp_out)
    os.replace(tmp_out, out_path)
    return canvas_w, canvas_h


def build_decal_gallery(args: argparse.Namespace, repo_root: Path) -> None:
    renderer = ensure_binary(repo_root, None, "iso-hex-renderer")
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = repo_root / out_path

    with tempfile.TemporaryDirectory(prefix="decal_gallery_") as tmpdir:
        tmp_root = Path(tmpdir)
        subprocess.run([str(renderer), "--export-decals", str(tmp_root)], check=True)
        pngs = sorted(tmp_root.glob("*.png"))
        if args.filter:
            pat = args.filter if any(c in args.filter for c in "*?[") else f"*{args.filter}*"
            pngs = [p for p in pngs if fnmatch.fnmatch(p.stem, pat)]
        if not pngs:
            sys.exit("error: no matching decal PNGs")

        items: list[tuple[Path, Image.Image]] = []
        for p in pngs:
            with Image.open(p).convert("RGBA") as raw:
                thumb = raw.copy()
            if thumb.size != (args.size, args.size):
                thumb = thumb.resize((args.size, args.size), Image.Resampling.LANCZOS)
            items.append((p, thumb))

        cw, ch = compose_gallery(
            items,
            "crates/world/src/decal.rs",
            out_path,
            args.size,
            args.cols,
            "top-down",
            kind_label="Decal Gallery",
            unit_label="decals",
        )
        print(f"Saved decal gallery ({cw}x{ch}, {len(items)} decals) -> {out_path}", flush=True)


def build_gallery(args: argparse.Namespace, repo_root: Path) -> None:
    if args.decals:
        build_decal_gallery(args, repo_root)
        return

    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = repo_root / input_dir
    if not input_dir.is_dir():
        if not args.watch:
            sys.exit(f"error: input directory not found: {input_dir}")
        input_dir.mkdir(parents=True, exist_ok=True)

    baker = ensure_baker(repo_root, args.baker)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = repo_root / out_path

    tight_fit = args.tight_fit or args.features
    kind_label = "Feature Variant Gallery" if args.features else "Tile Variant Gallery"
    unit_label = "features" if args.features else "tiles"
    rel_dir = input_dir.relative_to(repo_root) if input_dir.is_relative_to(repo_root) else input_dir

    cache: dict[Path, tuple[tuple[int, int], Image.Image]] = {}

    with tempfile.TemporaryDirectory(prefix="tile_gallery_") as tmpdir:
        tmp_root = Path(tmpdir)
        while True:
            glbs = discover_glbs(input_dir, args.filter)
            if not glbs and not args.watch:
                sys.exit(f"error: no matching .glb files in {input_dir}")

            changed = False
            current_set = set(glbs)
            for stale in [p for p in cache if p not in current_set]:
                del cache[stale]
                changed = True

            for glb in glbs:
                try:
                    st = glb.stat()
                except FileNotFoundError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                if sig[1] == 0:
                    continue
                if glb in cache and cache[glb][0] == sig:
                    continue

                print(f"Rendering {glb.stem}...", flush=True)
                tile_png = tmp_root / f"{glb.stem}.png"
                try:
                    render_tile(
                        baker,
                        glb,
                        tile_png,
                        args.size,
                        args.view,
                        args.scale,
                        mode=args.mode,
                        tight_fit=tight_fit,
                    )
                    with Image.open(tile_png).convert("RGBA") as raw:
                        thumb = raw.copy()
                    if thumb.size != (args.size, args.size):
                        thumb.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
                    cache[glb] = (sig, thumb)
                    changed = True
                except subprocess.CalledProcessError:
                    if not args.watch:
                        raise
                    # File may still be mid-write; retry next tick
                    continue

            if changed and cache:
                ordered = [(g, cache[g][1]) for g in glbs if g in cache]
                if ordered:
                    cw, ch = compose_gallery(
                        ordered,
                        str(rel_dir),
                        out_path,
                        args.size,
                        args.cols,
                        args.view,
                        kind_label=kind_label,
                        unit_label=unit_label,
                    )
                    print(f"Saved gallery ({cw}x{ch}, {len(ordered)} {unit_label}) -> {out_path}", flush=True)

            if not args.watch:
                break
            time.sleep(args.interval)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Render a labeled contact-sheet gallery of hex tile variants."
    )
    parser.add_argument(
        "--features",
        action="store_true",
        help="Render feature overlays (defaults -i to assets/3d/features, -o to features_gallery.png, enables --tight-fit)",
    )
    parser.add_argument(
        "--decals",
        action="store_true",
        help="Render procedural ground/seabed decals from crates/world/src/decal.rs (defaults -o to decals_gallery.png)",
    )
    parser.add_argument(
        "--tight-fit",
        action="store_true",
        help="Pass --tight-fit to baker so non-tile features fill their thumbnail",
    )
    parser.add_argument(
        "--mode",
        default="albedo",
        help="Baker --mode argument (default: albedo)",
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        default=None,
        help="Directory containing tile .glb files (default: assets/3d, or assets/3d/features with --features)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output gallery image path (default: gallery.png, features_gallery.png, or decals_gallery.png)",
    )
    parser.add_argument(
        "-f",
        "--filter",
        default=None,
        help="Optional substring or glob filter on tile name (e.g. 'coast', 'mouth_*')",
    )
    parser.add_argument(
        "-s",
        "--size",
        type=int,
        default=256,
        help="Tile thumbnail resolution in pixels (default: 256)",
    )
    parser.add_argument(
        "-c",
        "--cols",
        type=int,
        default=8,
        help="Number of columns in the grid (default: 8)",
    )
    parser.add_argument(
        "--view",
        default="0,45",
        help="Baker camera view as YAW,PITCH (default: 0,45)",
    )
    parser.add_argument(
        "--scale",
        default="1/2/6",
        help="Baker --scale argument (default: 1/2/6)",
    )
    parser.add_argument(
        "--baker",
        default=None,
        help="Path to baker binary (default: target/release/baker)",
    )
    parser.add_argument(
        "-w",
        "--watch",
        action="store_true",
        help="Watch input directory for new/updated .glb files and update the gallery incrementally",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Poll interval in seconds when --watch is enabled (default: 1.0)",
    )
    args = parser.parse_args()
    if args.input_dir is None:
        args.input_dir = "assets/3d/features" if args.features else "assets/3d"
    if args.output is None:
        if args.decals:
            args.output = "decals_gallery.png"
        elif args.features:
            args.output = "features_gallery.png"
        else:
            args.output = "gallery.png"
    try:
        build_gallery(args, repo_root)
    except KeyboardInterrupt:
        print("\nStopped watching.")


if __name__ == "__main__":
    main()
