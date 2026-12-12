#!/usr/bin/env fish
# Single-tile rebuild: compile named tiles, then align -> assert -> optimize -> bake.
# Unchanged tiles are skipped by optimize-3d (mtime) and bake --changed.
# Usage: ./scripts/hero.fish [--skip-bake] [--render] [--force] [--quick] <tile>...
#   <tile> is a variant name (bab_08, db_03_half_plane, ...) or a .ulam path.
#   --render additionally renders the worlds/mangrove.json preset wide to
#   ~/.local/share/opencode/media/hero-<timestamp>.png (world.json restored).
argparse 's/skip-bake' 'r/render' 'f/force' 'q/quick' 'skip-assert' -- $argv; or exit $status
set -l quick_args
if set -q _flag_quick[1]
    set quick_args --quick
end

set -l root (realpath (dirname (status filename))/..)
cd $root; or exit 1

# asset-tools is a separate cargo package; workspace-default builds do
# not produce it, and a missing binary fails cryptically at align.
if not test -x target/release/asset-tools
    cargo build --release -p asset-tools; or exit $status
end

if not count $argv[1]
    echo "Usage: hero.fish [--skip-bake] [--render] <tile>..." >&2
    exit 1
end

set -l names
set -l jobs_cmds
for input in $argv
    set -l name (string replace -r '\.(ulam|glb)$' '' (basename $input))
    set -a names $name
    set -l entry
    set -l commons
    set -l outdir assets/source
    if test -f assets/river/$name.ulam
        set entry assets/river/$name.ulam
        set commons assets/dualblob/common.ulam assets/river/common.ulam
    else if test -f assets/slope/$name.ulam
        set entry assets/slope/$name.ulam
        set commons assets/slope/common.ulam
    else if test -f assets/dualblob/$name.ulam
        set entry assets/dualblob/$name.ulam
        set commons assets/dualblob/common.ulam
    else if test -f assets/features/$name.ulam
        set entry assets/features/$name.ulam
        set commons assets/dualblob/common.ulam
        set outdir assets/source/features
    else
        echo "Error: no assets/{river,dualblob,slope,features}/$name.ulam" >&2
        exit 1
    end
    # Skip compile when the GLB is at least as new as the entry and all
    # commons (e.g. tiles already rebuilt by an earlier hero subset run).
    set -l up_to_date 0
    if not set -q _flag_force[1]; and test -f $outdir/$name.glb
        set -l glb_mtime (path mtime -- $outdir/$name.glb)
        set up_to_date 1
        for f in $entry $commons
            if test $glb_mtime -lt (path mtime -- $f)
                set up_to_date 0
            end
        end
    end
    if test $up_to_date -eq 1
        echo "compile skipped (up to date) $name"
        continue
    end
    set -a jobs_cmds "$name|$entry|"(string join "," $commons)"|$outdir"
end

# Parallel compile (ulam compiles are independent single-threaded jobs;
# batches of 8 measured ~6x faster than sequential on this machine).
if test (count $jobs_cmds[1]) -gt 0
    set -l t0 (date +%s)
    set -l batch 0
    for job in $jobs_cmds
        set -l parts (string split "|" $job)
        set -l jname $parts[1]
        set -l jentry $parts[2]
        set -l jcommons (string split , $parts[3])
        set -l joutdir $parts[4]
        mkdir -p $joutdir
        rm -f $joutdir/$jname.glb
        ./ulam/target/release/ulam $jcommons $jentry -o $joutdir/$jname.glb > /tmp/opencode/hero_ulam_$jname.log 2>&1 &
        set batch (math $batch + 1)
        if test $batch -ge 8
            wait
            set batch 0
        end
    end
    wait
    set -l failed 0
    for job in $jobs_cmds
        set -l parts (string split "|" $job)
        if not test -f $parts[4]/$parts[1].glb
            echo "Error: compile failed for $parts[1] (see /tmp/opencode/hero_ulam_$parts[1].log)" >&2
            set failed 1
        end
    end
    test $failed -eq 0; or exit 1
    echo "compiled "(count $jobs_cmds)" tiles in "(math (date +%s) - $t0)"s (parallel x8)"
end

set -l t0 (date +%s)
./target/release/asset-tools align; or exit $status
echo "align "(math (date +%s) - $t0)"s"

if set -q _flag_skip_assert[1]
    echo "assert-seamless source SKIPPED (--skip-assert)"
else
    set -l _assert_t0 (date +%s)
    ./target/release/asset-tools assert-seamless assets/source; or exit $status
    echo "assert-seamless source "(math (date +%s) - $_assert_t0)"s"
end

set -l t0 (date +%s)
./target/release/asset-tools optimize-3d; or exit $status
./target/release/asset-tools optimize-impostors; or exit $status
echo "optimize "(math (date +%s) - $t0)"s"

if not set -q _flag_skip_bake[1]
    set -l glbs
    for name in $names
        if test -f assets/3d/features/$name.glb
            set -a glbs assets/3d/features/$name.glb
        else
            set -a glbs assets/3d/$name.glb
        end
    end
    set -l t0 (date +%s)
    set -l skip_assert_args
    if set -q _flag_skip_assert[1]
        set skip_assert_args --skip-assert
    end
    ./scripts/bake.fish --changed $quick_args $skip_assert_args $glbs; or exit $status
    echo "bake "(math (date +%s) - $t0)"s"
end

if set -q _flag_render[1]
    set -l stamp (date +%Y%m%d-%H%M%S)
    set -l out ~/.local/share/opencode/media/hero-$stamp.png
    cp world.json /tmp/opencode/hero_world_backup.json; or exit $status
    cp worlds/mangrove.json world.json; or exit $status
    ./target/release/iso-hex-renderer -r 1920x1080 -o $out; set -l st $status
    cp /tmp/opencode/hero_world_backup.json world.json
    test $st -eq 0; or exit $st
    echo "rendered $out"
end

echo "hero done: "(string join ", " $names)
