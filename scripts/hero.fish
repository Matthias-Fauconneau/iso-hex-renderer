#!/usr/bin/env fish
# Single-tile rebuild: compile named tiles, then align -> assert -> optimize -> bake.
# Unchanged tiles are skipped by optimize-3d (mtime) and bake --changed.
# Usage: ./scripts/hero.fish [--skip-bake] [--render] <tile>...
#   <tile> is a variant name (bab_08, db_03_half_plane, ...) or a .ulam path.
#   --render additionally renders the worlds/mangrove.json preset wide to
#   ~/.local/share/opencode/media/hero-<timestamp>.png (world.json restored).
argparse 's/skip-bake' 'r/render' -- $argv; or exit $status

set -l root (realpath (dirname (status filename))/..)
cd $root; or exit 1

if not count $argv[1]
    echo "Usage: hero.fish [--skip-bake] [--render] <tile>..." >&2
    exit 1
end

set -l names
for input in $argv
    set -l name (string replace -r '\.(ulam|glb)$' '' (basename $input))
    set -a names $name
    set -l t0 (date +%s)
    if test -f assets/river/$name.ulam
        ./ulam/target/release/ulam assets/dualblob/common.ulam assets/river/common.ulam assets/river/$name.ulam -o assets/source/$name.glb; or exit $status
    else if test -f assets/dualblob/$name.ulam
        ./ulam/target/release/ulam assets/dualblob/common.ulam assets/dualblob/$name.ulam -o assets/source/$name.glb; or exit $status
    else
        echo "Error: no assets/river/$name.ulam or assets/dualblob/$name.ulam" >&2
        exit 1
    end
    echo "compiled $name in "(math (date +%s) - $t0)"s"
end

set -l t0 (date +%s)
./target/release/asset-tools align; or exit $status
echo "align "(math (date +%s) - $t0)"s"

./target/release/asset-tools assert-seamless assets/source; or exit $status

set -l t0 (date +%s)
./target/release/asset-tools optimize-3d; or exit $status
./target/release/asset-tools optimize-impostors; or exit $status
echo "optimize "(math (date +%s) - $t0)"s"

if not set -q _flag_skip_bake[1]
    set -l glbs
    for name in $names
        set -a glbs assets/3d/$name.glb
    end
    set -l t0 (date +%s)
    ./scripts/bake.fish --changed $glbs; or exit $status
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
