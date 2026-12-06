#!/usr/bin/env python3
"""Light low-error glb-opt pass: assets/source/*.glb -> assets/3d/*.glb.

Runs meshoptimizer simplification driven by a tight geometric error bound
(--error 0.001 with --ratio 0.1 and --preserve-colors) so redundant coplanar
and micro-detail triangles are collapsed without visible close-up degradation,
then prunes any empty primitives/accessors before writing to assets/3d/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from assert_seamless import assert_directory_seamless
from optimize_impostors import (
    count_glb_triangles,
    format_bytes,
    prune_empty_primitives,
    resolve_glb_opt,
)


def optimize_one(
    src: Path,
    dst: Path,
    glb_opt: str,
    ratio: float,
    error: float,
    preserve_colors: bool,
    force: bool,
    dry_run: bool,
) -> tuple[int, int, int, int, bool]:
    """Run glb-opt on a single source GLB and prune empty primitives."""
    src_bytes = src.stat().st_size

    if not force and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return (
            count_glb_triangles(src),
            count_glb_triangles(dst),
            src_bytes,
            dst.stat().st_size,
            True,
        )

    if dry_run:
        src_tris = count_glb_triangles(src)
        print(
            f"DRY-RUN: {glb_opt} --ratio {ratio:.4f} --error {error}"
            f"{' --preserve-colors' if preserve_colors else ''} {src} {dst}"
        )
        return (src_tris, src_tris, src_bytes, 0, False)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_opt = dst.with_suffix(".opt.glb.tmp")
    src_tris = count_glb_triangles(src)

    try:
        cmd = [glb_opt, "--ratio", f"{ratio:.6f}", "--error", str(error)]
        if preserve_colors:
            cmd.append("--preserve-colors")
        cmd.extend([str(src), str(tmp_opt)])
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        prune_empty_primitives(tmp_opt)
        tmp_opt.replace(dst)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"glb-opt failed on {src.name}: {exc.stderr.strip()}") from exc
    finally:
        tmp_opt.unlink(missing_ok=True)

    return (src_tris, count_glb_triangles(dst), src_bytes, dst.stat().st_size, False)


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Optimize assets/source/*.glb into assets/3d/*.glb with a light low-error glb-opt pass."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input .glb files (default: all *.glb in assets/source/)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=repo_root / "assets" / "3d",
        help="Output directory (default: assets/3d)",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.1,
        help="Lower triangle ratio floor for glb-opt so --error governs simplification (default: 0.1)",
    )
    parser.add_argument(
        "--error",
        type=float,
        default=0.001,
        help="Maximum normalized geometric error for glb-opt (default: 0.001)",
    )
    parser.add_argument(
        "--no-preserve-colors",
        action="store_true",
        help="Do not pass --preserve-colors to glb-opt",
    )
    parser.add_argument(
        "--glb-opt",
        type=str,
        default=None,
        help="Path to glb-opt binary (default: auto-detect)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Rebuild even when output is newer than input",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print planned actions without writing files",
    )
    return parser.parse_args()


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)

    if not (0.0 < args.ratio <= 1.0):
        print(f"Error: --ratio must be in (0, 1], got {args.ratio}", file=sys.stderr)
        return 2

    inputs = (
        args.inputs
        if args.inputs
        else sorted((repo_root / "assets" / "source").glob("*.glb"))
    )
    if not inputs:
        print("No input .glb files found.", file=sys.stderr)
        return 1

    glb_opt = "glb-opt" if args.dry_run and not args.glb_opt else resolve_glb_opt(args.glb_opt, repo_root)
    preserve_colors = not args.no_preserve_colors

    total_src_tris = 0
    total_dst_tris = 0
    total_src_bytes = 0
    total_dst_bytes = 0

    for src in inputs:
        if not src.is_file():
            print(f"Skipping missing file: {src}", file=sys.stderr)
            continue
        dst = args.output_dir / src.name
        src_tris, dst_tris, src_bytes, dst_bytes, skipped = optimize_one(
            src=src,
            dst=dst,
            glb_opt=glb_opt,
            ratio=args.ratio,
            error=args.error,
            preserve_colors=preserve_colors,
            force=args.force,
            dry_run=args.dry_run,
        )
        total_src_tris += src_tris
        total_dst_tris += dst_tris
        total_src_bytes += src_bytes
        total_dst_bytes += dst_bytes

        tag = "skipped (up-to-date)" if skipped else ("dry-run" if args.dry_run else "optimized")
        pct = (100.0 * dst_tris / src_tris) if src_tris else 0.0
        print(
            f"{src.name:28s} {src_tris:7d} -> {dst_tris:7d} tris ({pct:5.1f}%)  "
            f"{format_bytes(src_bytes):>8s} -> {format_bytes(dst_bytes):>8s}  [{tag}]"
        )

    if total_src_tris:
        pct = 100.0 * total_dst_tris / total_src_tris
        print(
            f"{'TOTAL':28s} {total_src_tris:7d} -> {total_dst_tris:7d} tris ({pct:5.1f}%)  "
            f"{format_bytes(total_src_bytes):>8s} -> {format_bytes(total_dst_bytes):>8s}"
        )
    if not args.dry_run:
        rep = assert_directory_seamless(args.output_dir)
        if rep.tiles_checked:
            print(
                f"Seamless check OK ({rep.directory}): {rep.tiles_checked} tiles "
                f"(max_land_diff={rep.max_land_diff:.5f}, "
                f"max_river_diff={rep.max_river_diff:.5f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
