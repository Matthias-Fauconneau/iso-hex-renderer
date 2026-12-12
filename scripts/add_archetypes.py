#!/usr/bin/env python3
"""Author new bab archetypes for derived signatures that have no catalogue entry.

Feed it the JSON report from `asset-tools bab-coverage --json` (the
"missing" list) or explicit `--signature` flags. For each signature it:

  * allocates the next bab number(s),
  * appends `("bab_NNN", [sig], bow)` entries to BAB_VARIANTS in
    `crates/world/src/catalogue.rs` (variant ids are assigned by the
    runtime registry — no index arithmetic anywhere),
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
RIVER_DIR = ROOT / "assets/river"


def rotations(sig):
    return [tuple(sig[(e - yaw) % 6] for e in range(6)) for yaw in range(6)]


def normalize(sig):
    return min(rotations(sig))


def parse_bab_table(text):
    m = re.search(r"pub const BAB_VARIANTS: &\[\(.*?\n(.*?)\n\];", text, re.S)
    assert m, "BAB_VARIANTS table not found"
    entries = []
    for mm in re.finditer(r'\("([^"]+)", \[([0-9, ]+)\], ([-0-9.]+)\)', m.group(1)):
        entries.append((mm.group(1), [int(x) for x in mm.group(2).split(",")], mm.group(3)))
    assert entries, "no BAB_VARIANTS entries parsed"
    return m, entries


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
    block_match, existing = parse_bab_table(cat_text)

    existing_norms = {normalize(sig): name for name, sig, _ in existing}
    seen_norms = {}
    for sig, _ in requested:
        norm = normalize(sig)
        if norm in existing_norms:
            sys.exit(f"error: signature {sig} already matches {existing_norms[norm]} under rotation")
        if norm in seen_norms:
            sys.exit(f"error: duplicate requested signature {sig}")
        seen_norms[norm] = sig

    bab_numbers = [int(m.group(1)) for name, _, _ in existing for m in [re.match(r"bab_(\d+)m?$", name)] if m]
    next_number = max(bab_numbers) + 1
    plan = []
    for i, (sig, bow) in enumerate(requested):
        number = next_number + i
        name = f"bab_{number:02d}" if number < 100 else f"bab_{number}"
        plan.append({"name": name, "signature": sig, "bow": bow})
        assert not (RIVER_DIR / f"{name}.ulam").exists(), f"{name}.ulam already exists"

    print(f"Authoring {len(plan)} archetype(s): names {plan[0]['name']}..{plan[-1]['name']}")
    for p in plan:
        print(f"  {p['name']} sig={p['signature']} bow={format_bow(p['bow'])}")
    if args.dry_run:
        print("dry-run: no files written")
        return

    # Append entries at the end of the BAB_VARIANTS table.
    lines = []
    for p in plan:
        sig = ", ".join(str(x) for x in p["signature"])
        lines.append(f'\t("{p["name"]}", [{sig}], {format_bow(p["bow"])}), // {args.comment}')
    insert_at = block_match.end(1)
    cat_text = cat_text[:insert_at] + "\n" + "\n".join(lines) + cat_text[insert_at:]
    CATALOGUE.write_text(cat_text)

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
    print(f"Authored {len(plan)} archetype(s) in catalogue.rs BAB_VARIANTS + assets/river/ stubs.")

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
