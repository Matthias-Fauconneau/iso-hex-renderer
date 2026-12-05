#!/usr/bin/env python3
"""Render two headless iso-hex-renderer modes, print pixel/brightness stats, and save a reduced preview."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two headless renderer configurations cheaply."
    )
    parser.add_argument(
        "--a",
        default="--renderer scatter",
        help="CLI flags for render A (default: '--renderer scatter')",
    )
    parser.add_argument(
        "--b",
        default="--renderer 3d --3d-shadow map",
        help="CLI flags for render B (default: '--renderer 3d --3d-shadow map')",
    )
    parser.add_argument(
        "--common",
        default="",
        help="Extra CLI flags passed to both renders (e.g. '--debug-world --yaw 15')",
    )
    parser.add_argument(
        "--resolution",
        default="1280x720",
        help="Headless render resolution WxH (default: 1280x720)",
    )
    parser.add_argument(
        "--preview-width",
        type=int,
        default=480,
        help="Width of each panel in preview.png (default: 480)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/iso-hex-compare"),
        help="Directory for a.png, b.png, and preview.png (default: /tmp/iso-hex-compare)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip 'cargo build --release' and use existing target/release/iso-hex-renderer",
    )
    return parser.parse_args()


def run_render(
    bin_path: Path,
    extra_args: list[str],
    common_args: list[str],
    resolution: str,
    out_path: Path,
) -> None:
    cmd = [
        str(bin_path),
        "--resolution",
        resolution,
        *common_args,
        *extra_args,
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    bin_path = repo_root / "target" / "release" / "iso-hex-renderer"

    if not args.no_build:
        subprocess.run(["cargo", "build", "--release"], cwd=repo_root, check=True)
    elif not bin_path.exists():
        print(f"Missing binary: {bin_path}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    a_path = args.out_dir / "a.png"
    b_path = args.out_dir / "b.png"
    preview_path = args.out_dir / "preview.png"

    common_args = shlex.split(args.common)
    run_render(bin_path, shlex.split(args.a), common_args, args.resolution, a_path)
    run_render(bin_path, shlex.split(args.b), common_args, args.resolution, b_path)

    img_a = Image.open(a_path).convert("RGB")
    img_b = Image.open(b_path).convert("RGB")
    arr_a = np.asarray(img_a, dtype=np.float32)
    arr_b = np.asarray(img_b, dtype=np.float32)

    abs_diff = np.abs(arr_a - arr_b)
    mean_diff = abs_diff.mean(axis=2)
    pct_differ = float((mean_diff > 5.0).mean() * 100.0)
    mae = float(mean_diff.mean())
    bright_a = float(arr_a.mean())
    bright_b = float(arr_b.mean())

    print(f"A ({args.a}): mean brightness = {bright_a:.2f}")
    print(f"B ({args.b}): mean brightness = {bright_b:.2f}")
    print(f"Diff: {pct_differ:.2f}% pixels > 5/255, mean abs diff = {mae:.2f}")

    w, h = img_a.size
    pw = max(1, args.preview_width)
    ph = max(1, round(h * (pw / w)))
    diff_vis = Image.fromarray(np.clip(abs_diff * 4.0, 0, 255).astype(np.uint8), mode="RGB")

    panel_a = img_a.resize((pw, ph), Image.Resampling.LANCZOS)
    panel_b = img_b.resize((pw, ph), Image.Resampling.LANCZOS)
    panel_d = diff_vis.resize((pw, ph), Image.Resampling.LANCZOS)

    strip = Image.new("RGB", (pw * 3, ph))
    strip.paste(panel_a, (0, 0))
    strip.paste(panel_b, (pw, 0))
    strip.paste(panel_d, (pw * 2, 0))
    strip.save(preview_path)
    print(f"Saved preview (A | B | 4x diff): {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
