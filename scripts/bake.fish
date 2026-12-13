#!/usr/bin/env fish
argparse 'a/all' 'f/features' 'c/changed' 'q/quick' 'skip-assert' 'baker=' -- $argv; or exit $status
# --quick: UltraFast KTX2 encode (iteration bakes). NOTE: .baked stamps do
# not distinguish quick vs normal encodes — delete stamps (or touch the
# baker) to force a normal-quality rebake afterwards.
set -l quick_args
if set -q _flag_quick[1]
    set quick_args --quick-encode
end

set -l self_script (realpath (status -f))
set -l root (realpath (dirname $self_script)/..)
set -l assets $root/assets
set -l baker_bin $root/target/release/baker
if set -q _flag_baker[1]
    set baker_bin $_flag_baker[1]
end

set -l inputs
if set -q _flag_all[1]
    set inputs $assets/3d/*.glb
    if test -d $assets/3d/features
        set -a inputs $assets/3d/features/*.glb
    end
    if not set -q inputs[1]
        echo "Error: no .glb files found in $assets/3d" >&2
        exit 1
    end
else if set -q _flag_features[1]
    if not test -d $assets/3d/features
        echo "Error: directory not found: $assets/3d/features" >&2
        exit 1
    end
    set inputs $assets/3d/features/*.glb
    if not set -q inputs[1]
        echo "Error: no .glb files found in $assets/3d/features" >&2
        exit 1
    end
else if set -q argv[1]
    set inputs $argv
else
    echo "Usage: "(status basename)" [--baker <path>] [--changed] (--all | --features | <tile_or_glb>...)" >&2
    exit 1
end

set -l runtime_dir /tmp
if set -q XDG_RUNTIME_DIR[1]
    set runtime_dir $XDG_RUNTIME_DIR
end
set -g _oven_tmp (mktemp -d "$runtime_dir/oven.XXXXXX"); or exit $status
function _cleanup_oven --on-process-exit %self
    if set -q _oven_tmp[1]
        rm -rf -- $_oven_tmp
    end
end

function run
    $argv; or begin
        set -l st $status
        echo "Error (exit $st): "(string escape -- $argv) >&2
        exit $st
    end
end

# Shared constants
set -l res 512
set -l scale 6 # center to side of 3d glb hexagons (allows ulam scripts to keep their own spatial scale, in this case 6 meters)
set -l pitch 45
# set -l pitch (math "asin(1 / sqrt(3)) * 180 / pi") #~35
# set -l pitch 60 #pi/3
set -l yaws (seq 0 60 300)

# Returns 0 (true) if the tile's baked output is complete and newer than all inputs
function _is_up_to_date -a glb impostor_glb target baker_bin --no-scope-shadowing
    set -l stamp $target/.baked
    if not test -f $stamp
        return 1
    end

    set -l stamp_mtime (path mtime -- $stamp)

    # Rebuild if any input, the baker binary, or this script itself is newer than the stamp
    if test (path mtime -- $glb) -gt $stamp_mtime
        return 1
    end
    if test -f $impostor_glb; and test (path mtime -- $impostor_glb) -gt $stamp_mtime
        return 1
    end
    if test -f $baker_bin; and test (path mtime -- $baker_bin) -gt $stamp_mtime
        return 1
    end
    if test (path mtime -- $self_script) -gt $stamp_mtime
        return 1
    end

    # Verify all expected outputs are present (and no stale foliage remains)
    for yaw in $yaws
        for f in {$yaw}_meta.json {$yaw}_albedo.ktx2 {$yaw}_normal.ktx2 {$yaw}_height.ktx2 {$yaw}_biome_mask.ktx2
            test -f $target/$f; or return 1
        end
        for sun_rel in (seq 0 5)
            test -f $target/{$yaw}_shadow_{$sun_rel}.ktx2; or return 1
        end
        if test -f $impostor_glb
            test -f $target/{$yaw}_foliage.bin; or return 1
        else
            test -f $target/{$yaw}_foliage.bin; and return 1
        end
    end

    return 0
end

if not set -q _flag_features[1]; and not set -q _flag_skip_assert[1]
    set -l _assert_t0 (date +%s)
    set -l asset_tools_bin $root/target/release/asset-tools
    if test -x $asset_tools_bin
        run $asset_tools_bin assert-seamless $assets/3d
    else
        run cargo run --quiet --manifest-path $root/tools/Cargo.toml -- assert-seamless $assets/3d
    end
    echo "assert-seamless 3d "(math (date +%s) - $_assert_t0)"s"
end

set -l view_args
for yaw in $yaws
    set -a view_args --view $yaw,$pitch
end

set -l total (count $inputs)
set -l idx 0
set -l baked_count 0
set -l skipped_count 0
set -l bake_seconds 0

for input in $inputs
    set idx (math $idx + 1)
    set -l name (string replace -r '\.glb$' '' (basename $input))
    set -l is_feature 0
    if string match -q '*/features/*' -- (realpath -m -- $input); or string match -q 'features/*' -- $input
        set is_feature 1
    else if not test -f $assets/3d/$name.glb; and test -f $assets/3d/features/$name.glb
        set is_feature 1
    end

    set -l glb $assets/3d/$name.glb
    set -l impostor_glb $assets/impostors/$name.glb
    set -l target $assets/baked/$name
    set -l fit_args
    if test $is_feature -eq 1
        set glb $assets/3d/features/$name.glb
        set impostor_glb $assets/impostors/features/$name.glb
        set target $assets/baked/features/$name
        set fit_args --tight-fit --dilate-world-y
    end

    if not test -f $glb
        echo "Error: missing source file $glb" >&2
        exit 1
    end

    if set -q _flag_changed[1]; and _is_up_to_date $glb $impostor_glb $target $baker_bin
        set skipped_count (math $skipped_count + 1)
        echo "[$idx/$total] Skipping $name (up to date)"
        continue
    end

    # Remove stale stamp so an interrupted rebake isn't treated as valid
    rm -f -- $target/.baked

    set baked_count (math $baked_count + 1)
    set -l _tile_t0 (date +%s)
    echo "[$idx/$total] Baking $name..."

    # Right-handed world (+X East, +Y Up, +Z South): yaw=0 places camera/light at +Z (South), yaw=180 at -Z (North).
    set -l light_pitch (math 90 - 13)
    if test "$name" = debug_tile
        set light_pitch 45
    end
    set -l sun 0,$light_pitch # south (+Z)

    set -l light_args
    for yaw in $yaws
        set -a light_args --light $yaw,$light_pitch
    end

    set -l extra_modes
    set -l extra_args
    set -l has_impostor 0
    if test -f $impostor_glb
        set has_impostor 1
        set extra_modes --mode foliage
        set extra_args --impostor $impostor_glb
    else
        # Remove stale foliage outputs if an impostor was previously baked and later removed
        rm -f -- $target/*_foliage.bin
    end

    # Fresh per-tile staging directory so leftovers never bleed across tiles
    set -l tile_tmp $_oven_tmp/$idx-$name
    mkdir -p $tile_tmp $target
    set -l base $tile_tmp/tile

    run $baker_bin $glb --ortho $view_args $light_args \
        --mode albedo --mode normals --mode world-y --mode shadow --mode biome-mask $extra_modes \
        $extra_args $fit_args $quick_args \
        --output $base.ktx2 --scale "1/2/$scale" --fit-world-y --height-scale-out $target/height_scale --resolution $res \
        --zstd --mipmap --mipmap-count 7 --mipmap-filter lanczos3 \
        --sun-view $sun --sun-resolution 1024 --sun-out $target

    echo $pitch > $target/pitch
    echo $light_pitch > $target/sun_elev

    for yaw in $yaws
        set -l view_prefix {$base}-{$yaw},{$pitch}

        run mv {$view_prefix}-albedo.json $target/{$yaw}_meta.json
        run mv {$view_prefix}-albedo.ktx2 $target/{$yaw}_albedo.ktx2
        run mv {$view_prefix}-normals.ktx2 $target/{$yaw}_normal.ktx2
        run mv {$view_prefix}-world-y.ktx2 $target/{$yaw}_height.ktx2
        run mv {$view_prefix}-biome-mask.ktx2 $target/{$yaw}_biome_mask.ktx2
        if test $has_impostor -eq 1
            run mv {$view_prefix}-foliage.bin $target/{$yaw}_foliage.bin
        end

        # Per-yaw intra-tile shadow passes for all 6 world-relative sun directions
        for sun_rel in (seq 0 5)
            set -l light_yaw (math "$sun_rel * 60")
            run mv {$view_prefix}-{$light_yaw},{$light_pitch}-shadow.ktx2 $target/{$yaw}_shadow_{$sun_rel}.ktx2
        end
    end

    touch $target/.baked
    rm -rf -- $tile_tmp
    set -l _tile_secs (math (date +%s) - $_tile_t0)
    set bake_seconds (math $bake_seconds + $_tile_secs)
    echo "  baked $name in $_tile_secs"s
end

if test $total -gt 1
    echo "Done: $baked_count baked, $skipped_count skipped, $bake_seconds seconds baking."
end

