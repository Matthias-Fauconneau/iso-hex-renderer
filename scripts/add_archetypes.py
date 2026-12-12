#!/usr/bin/env python3
"""Author new bab archetypes for derived signatures that have no catalogue entry.

Feed it the JSON report from `asset-tools bab-coverage --json` (the
"missing" list) or explicit `--signature` flags. For each signature it:

  * allocates the next bab number(s) and variant indices,
  * appends entries to `crates/world/src/lib.rs` CANONICAL_BAB_SPECS,
  * inserts names into `crates/world/src/catalogue.rs` TILE_VARIANT_DIRS
    at the end of the bab range and shifts every downstream variant
    index (FULL_LAND_VARIANTS tails, DEBUG, SLOPE, FEATURE starts),
  * writes stub entries under `assets/river/bab_NNN.ulam`.

Refuses signatures that already match the catalogue under rotation.
--dry-run prints the plan without writing. --compile additionally runs
./scripts/hero.fish --quick --skip-assert for the new tiles (compile ->
align -> optimize (incl. water plane-fit gate) -> bake); bow values are
per-signature via the JSON "bow" field or --bow for all.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "crates/world/src/catalogue.rs"
LIB = ROOT / "crates/world/src/lib.rs"
RIVER_DIR = ROOT / "assets/river"


def rotations(sig):
    return [tuple(sig[(e - yaw) % 6] for e in range(6)) for yaw in range(6)]


def normalize(sig):
    return min(rotations(sig))


def parse_catalogue(text):
    def const_usize(name):
        m = re.search(rf"pub const {name}: usize = (\d+);", text)
        assert m, f"const {name} not found"
        return int(m.group(1))

    bab_start = const_usize("BAB_VARIANT_START")
    bab_count = const_usize("BAB_VARIANT_COUNT")
    m = re.search(r"pub const TILE_VARIANT_DIRS: \[&str; (\d+)\] = \[(.*?)\];", text, re.S)
    assert m, "TILE_VARIANT_DIRS not found"
    dirs = re.findall(r'"([^"]+)"', m.group(2))
    assert len(dirs) == int(m.group(1)), "TILE_VARIANT_DIRS length mismatch"
    assert dirs[bab_start + bab_count - 1].startswith("bab_"), "bab range does not end at expected entry"
    return bab_start, bab_count, dirs


def parse_bab_specs(text):
    specs = []
    for m in re.finditer(r"\((\d+), \[([0-9, ]+)\], ([-0-9.]+)\), // (bab_\d+m?)\b", text):
        specs.append((int(m.group(1)), [int(x) for x in m.group(2).split(",")], float(m.group(3)), m.group(4)))
    assert specs, "no CANONICAL_BAB_SPECS entries parsed"
    return specs


def format_bow(bow):
    out = f"{bow:g}"
    return out if "." in out or "e" in out else out + ".0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coverage_json", nargs="?", help="bab-coverage --json report file")
    ap.add_argument("--signature", action="append", default=[], metavar="S0,S1,S2,S3,S4,S5",
                    help="derived signature to author (repeatable)")
    ap.add_argument("--bow", type=float, default=0.0, help="bow for signatures without one (default 0.0)")
    ap.add_argument("--comment", default="derived-signature coverage", help="trailing comment for new spec entries")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    ap.add_argument("--compile", action="store_true", help="also compile/optimize/bake via scripts/hero.fish")
    args = ap.parse_args()

    requested = []  # (signature list, bow)
    if args.coverage_json:
        report = json.loads(Path(args.coverage_json).read_text())
        for item in report.get("missing", []):
            requested.append(([int(x) for x in item["signature"]], float(item.get("bow", args.bow))))
    for raw in args.signature:
        parts = [int(x) for x in raw.split(",")]
        assert len(parts) == 6 and all(0 <= x <= 5 for x in parts), f"bad signature {raw!r}"
        requested.append((parts, args.bow))
    assert requested, "nothing to author: pass a bab-coverage JSON with missing signatures or --signature"

    cat_text = CATALOGUE.read_text()
    lib_text = LIB.read_text()
    bab_start, bab_count, dirs = parse_catalogue(cat_text)
    specs = parse_bab_specs(lib_text)
    assert len(specs) == bab_count, f"CANONICAL_BAB_SPECS has {len(specs)} entries, catalogue says {bab_count}"

    existing_norms = {normalize(sig): name for _, sig, _, name in specs}
    seen_norms = {}
    for sig, _ in requested:
        norm = normalize(sig)
        if norm in existing_norms:
            sys.exit(f"error: signature {sig} already matches {existing_norms[norm]} under rotation")
        if norm in seen_norms:
            sys.exit(f"error: duplicate requested signature {sig}")
        seen_norms[norm] = sig

    bab_numbers = [int(m.group(1)) for d in dirs for m in [re.match(r"bab_(\d+)m?$", d)] if m]
    next_number = max(bab_numbers) + 1
    first_index = bab_start + bab_count
    n = len(requested)
    plan = []
    for i, (sig, bow) in enumerate(requested):
        number = next_number + i
        name = f"bab_{number:02d}" if number < 100 else f"bab_{number}"
        plan.append({"name": name, "index": first_index + i, "signature": sig, "bow": bow})
        assert not (RIVER_DIR / f"{name}.ulam").exists(), f"{name}.ulam already exists"

    print(f"Authoring {n} archetype(s): indices {first_index}..{first_index + n - 1}, names {plan[0]['name']}..{plan[-1]['name']}")
    for p in plan:
        print(f"  {p['name']} idx={p['index']} sig={p['signature']} bow={format_bow(p['bow'])}")
    if args.dry_run:
        print("dry-run: no files written")
        return

    # --- catalogue.rs: counts, downstream shifts, name insertion ---
    def bump_const(text, name, delta):
        pat = re.compile(rf"(pub const {name}: usize = )(\d+)")
        text2, cnt = pat.subn(lambda m: m.group(1) + str(int(m.group(2)) + delta), text, count=1)
        assert cnt == 1, f"const {name} not bumped"
        return text2

    cat = cat_text
    cat = bump_const(cat, "BAB_VARIANT_COUNT", n)
    cat = re.sub(r"(pub const TILE_VARIANT_DIRS: \[&str; )(\d+)",
                 lambda m: m.group(1) + str(int(m.group(2)) + n), cat, count=1)
    # Shift every downstream index constant: FULL_LAND tails (>= first new
    # index) and each *_VARIANT_START / DEBUG index after the bab range.
    land_end = bab_start + bab_count  # first index after bab range (old)

    def bump_land(m):
        vals = [int(x) for x in m.group(2).split(",")]
        vals = [v + n if v >= land_end else v for v in vals]
        return m.group(1) + ", ".join(str(v) for v in vals) + m.group(3)

    cat, cnt = re.subn(r"(pub const FULL_LAND_VARIANTS: \[usize; 4\] = \[)([0-9, ]+)(\];)", bump_land, cat, count=1)
    assert cnt == 1, "FULL_LAND_VARIANTS not shifted"
    for name in re.findall(r"pub const (\w+(?:_VARIANT_START|_VARIANT_INDEX)): usize = (\d+);", cat_text):
        cname, value = name
        if cname in ("BAB_VARIANT_START", "WATER_VARIANT_INDEX"):
            continue
        if int(value) >= land_end:
            cat = bump_const(cat, cname, n)
    # Insert names after the last bab entry.
    last_bab = dirs[bab_start + bab_count - 1]
    anchor = f'"{last_bab}",'
    assert cat.count(anchor) == 1, "bab insertion anchor not unique"
    insertion = anchor + "\n" + "\n".join(f'\t"{p["name"]}",' for p in plan)
    cat = cat.replace(anchor, insertion)
    CATALOGUE.write_text(cat)

    # --- lib.rs: append CANONICAL_BAB_SPECS entries after the last bab_NNN line ---
    spec_lines = []
    for p in plan:
        sig = ", ".join(str(x) for x in p["signature"])
        spec_lines.append(f'\t({p["index"]}, [{sig}], {format_bow(p["bow"])}), // {p["name"]} {args.comment}')
    last_spec = re.findall(r"^\t\(\d+, \[[0-9, ]+\], [-0-9.]+\), // bab_\d+m?\b.*$", lib_text, re.M)
    assert last_spec, "no bab spec lines found"
    anchor_line = last_spec[-1]
    assert lib_text.count(anchor_line) == 1
    lib_text = lib_text.replace(anchor_line, anchor_line + "\n" + "\n".join(spec_lines))
    LIB.write_text(lib_text)

    # --- ulam stubs ---
    for p in plan:
        sig = p["signature"]
        sargs = ", ".join(f"s{i}: {v}" for i, v in enumerate(sig))
        stub = (
            f"#!/usr/bin/env -S ulam ../dualblob/common.ulam common.ulam {p['name']}.ulam\n"
            f"// Bab archetype {p['name']}: derived signature {sig} ({args.comment}).\n"
            f"fn main(seed: int) -> Surface = build_bab_tile(seed: seed, {sargs}, bow: {format_bow(p['bow'])});\n"
        )
        (RIVER_DIR / f"{p['name']}.ulam").write_text(stub)
    print(f"Authored {n} archetype(s) in catalogue.rs, lib.rs, assets/river/. Downstream indices shifted by +{n}.")

    if args.compile:
        names = [p["name"] for p in plan]
        cmd = ["./scripts/hero.fish", "--quick", "--skip-assert", *names]
        print("+", " ".join(cmd))
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(f"hero.fish failed ({result.returncode}); sources remain authored — fix bow/geometry and re-run:\n  ./scripts/hero.fish --quick --skip-assert {' '.join(names)}", file=sys.stderr)
            sys.exit(result.returncode)
        print("Compiled, optimized and baked new archetypes.")


if __name__ == "__main__":
    main()
