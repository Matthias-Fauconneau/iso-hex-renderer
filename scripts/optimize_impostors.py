#!/usr/bin/env python3
"""Optimize 3D GLB assets with glb-opt into very low-poly impostor meshes.

During yaw rotation transitions, the baked sprites (both view sets framing the
current yaw) project onto these coarse 3D impostors.
"""

import argparse
import concurrent.futures
import json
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


@dataclass(frozen=True)
class OptimizeResult:
    """Summary of a single GLB impostor optimization."""

    name: str
    src_tris: int
    dst_tris: int
    src_bytes: int
    dst_bytes: int
    skipped: bool = False


def count_glb_triangles(path: Path) -> int:
    """Return the total triangle count across all mesh primitives in a GLB."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"{path}: truncated GLB header")
        magic, version, _ = struct.unpack("<III", header)
        if magic != GLB_MAGIC or version != 2:
            raise ValueError(f"{path}: not a valid GLB v2 file")
        chunk_hdr = f.read(8)
        if len(chunk_hdr) < 8:
            raise ValueError(f"{path}: missing JSON chunk")
        json_len, json_type = struct.unpack("<II", chunk_hdr)
        if json_type != CHUNK_JSON:
            raise ValueError(f"{path}: expected JSON chunk first")
        gltf = json.loads(f.read(json_len))

    accessors = gltf.get("accessors", [])
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mode = prim.get("mode", 4)  # 4 = TRIANGLES
            if mode != 4:
                continue
            if "indices" in prim:
                tris += accessors[prim["indices"]]["count"] // 3
            else:
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None:
                    tris += accessors[pos_idx]["count"] // 3
    return tris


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


def compute_ratio(src_tris: int, target_tris: int, fixed_ratio: float | None) -> float:
    """Compute the simplification ratio in (0, 1] for a source triangle count."""
    if fixed_ratio is not None:
        return fixed_ratio
    if src_tris <= 0 or src_tris <= target_tris:
        return 1.0
    # Clamp away from 0.0 because glb-opt requires ratio in (0, 1].
    return max(1e-5, min(1.0, target_tris / src_tris))


def prune_empty_primitives(path: Path) -> None:
    """Remove 0-triangle primitives and 0-count accessors emitted by aggressive simplification."""
    with path.open("rb") as f:
        magic, version, _ = struct.unpack("<III", f.read(12))
        if magic != GLB_MAGIC or version != 2:
            return
        json_len, json_type = struct.unpack("<II", f.read(8))
        if json_type != CHUNK_JSON:
            return
        gltf = json.loads(f.read(json_len))
        bin_len, bin_type = struct.unpack("<II", f.read(8))
        if bin_type != CHUNK_BIN:
            return
        bin_data = f.read(bin_len)

    accessors = gltf.get("accessors", [])
    has_empty = any(acc.get("count", 0) == 0 for acc in accessors)
    if not has_empty:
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

    remap: dict[int, int] = {}
    new_accessors = []
    for old_idx, acc in enumerate(accessors):
        if acc.get("count", 0) > 0:
            remap[old_idx] = len(new_accessors)
            new_accessors.append(acc)
    gltf["accessors"] = new_accessors

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = remap[prim["indices"]]
            attrs = prim.get("attributes", {})
            for k, v in list(attrs.items()):
                attrs[k] = remap[v]
            for tgt in prim.get("targets") or []:
                for k, v in list(tgt.items()):
                    tgt[k] = remap[v]
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = remap[skin["inverseBindMatrices"]]
    for anim in gltf.get("animations", []):
        for sampler in anim.get("samplers", []):
            if "input" in sampler:
                sampler["input"] = remap[sampler["input"]]
            if "output" in sampler:
                sampler["output"] = remap[sampler["output"]]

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


def optimize_one(
    src: Path,
    dst: Path,
    glb_opt: str,
    target_tris: int,
    fixed_ratio: float | None,
    error: float,
    preserve_colors: bool,
    force: bool,
    dry_run: bool,
) -> OptimizeResult:
    """Optimize a single GLB file into a low-poly impostor."""
    src_bytes = src.stat().st_size
    src_tris = count_glb_triangles(src)

    if not force and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return OptimizeResult(
            name=src.name,
            src_tris=src_tris,
            dst_tris=count_glb_triangles(dst),
            src_bytes=src_bytes,
            dst_bytes=dst.stat().st_size,
            skipped=True,
        )

    ratio = compute_ratio(src_tris, target_tris, fixed_ratio)
    cmd = [
        glb_opt,
        "--ratio",
        f"{ratio:.6f}",
        "--error",
        str(error),
    ]
    if preserve_colors:
        cmd.append("--preserve-colors")
    cmd.extend([str(src), str(dst)])

    if dry_run:
        print("DRY-RUN:", " ".join(cmd))
        est_tris = max(1, int(src_tris * ratio))
        return OptimizeResult(
            name=src.name,
            src_tris=src_tris,
            dst_tris=est_tris,
            src_bytes=src_bytes,
            dst_bytes=0,
            skipped=False,
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".glb.tmp")
    cmd[-1] = str(tmp_dst)
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        prune_empty_primitives(tmp_dst)
        tmp_dst.replace(dst)
    except subprocess.CalledProcessError as exc:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"glb-opt failed on {src.name}: {exc.stderr.strip()}") from exc
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise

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
        description="Optimize 3D .glb assets with glb-opt into very low-poly impostors."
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
        "-t",
        "--target-tris",
        type=int,
        default=1000,
        help="Target triangle count per impostor (default: 1000)",
    )
    parser.add_argument(
        "-r",
        "--ratio",
        type=float,
        default=None,
        help="Fixed triangle ratio in (0, 1] instead of --target-tris",
    )
    parser.add_argument(
        "-e",
        "--error",
        type=float,
        default=0.25,
        help="Maximum normalized geometric error for glb-opt (default: 0.25)",
    )
    parser.add_argument(
        "--preserve-colors",
        action="store_true",
        help="Forward --preserve-colors to glb-opt",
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
        help="Print glb-opt commands without writing files",
    )
    return parser.parse_args()


def main() -> int:
    """Run impostor optimization across the requested GLB files."""
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)

    if args.target_tris < 1:
        print("Error: --target-tris must be >= 1", file=sys.stderr)
        return 2
    if args.ratio is not None and not (0.0 < args.ratio <= 1.0):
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(
                optimize_one,
                src,
                args.output_dir / src.name,
                glb_opt,
                args.target_tris,
                args.ratio,
                args.error,
                args.preserve_colors,
                args.force,
                args.dry_run,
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
