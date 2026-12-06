#!/usr/bin/env fish
argparse 'n/dry-run' 'baker=' -- $argv; or exit $status
set -l root (realpath (dirname (status -f))/..)
set -l baker_bin $root/target/release/baker
if set -q _flag_baker[1]
    set baker_bin $_flag_baker[1]
end
set -l name (string replace -r '.glb$' '' (basename $argv[1]))
set -l res 512
set -l light_pitch (math 90-13)
if test "$name" = debug_tile
    set light_pitch 45
end
# Right-handed world (+X East, +Y Up, +Z South): yaw=0 places camera/light at +Z (South), yaw=180 at -Z (North).
set -l sun 0,$light_pitch # south (+Z)
set -l scale 6 # center to side of 3d glb hexagons (allows ulam scripts to keep their own spatial scale, in this case 6 meters)
set -l height_scale 2 # max world-Y headroom encoded into R8_UNORM height/caster textures
set -l assets $root/assets
set -l glb $assets/3d/$name.glb
set -l impostor_glb $assets/impostors/$name.glb
set -l target $assets/baked/$name
set -l runtime_dir /tmp
if set -q XDG_RUNTIME_DIR[1]
    set runtime_dir $XDG_RUNTIME_DIR
end
set -l tmp (mktemp -d "$runtime_dir/oven.$name.XXXXXX"); or exit $status
set -g _oven_tmp $tmp
function _cleanup_oven --on-process-exit %self
    if set -q _oven_tmp[1]
        rm -rf -- $_oven_tmp
    end
end
#set -l pitch (math "asin(1 / sqrt(3)) * 180 / pi") #~35
set -l pitch 45
#set -l pitch 60 #pi/3

mkdir -p $target
echo $pitch > $target/pitch

set -g _dry_run (set -q _flag_dry_run[1]; and echo 1)
set -g _queued_cmds

function run
    if set -q _dry_run[1]
        set -ga _queued_cmds (string escape -- $argv | string join ' ')
    else
        $argv; or begin
            set -l st $status
            echo "Error (exit $st): "(string escape -- $argv) >&2
            exit $st
        end
    end
end

set -l yaws (seq 0 60 300)
echo $light_pitch > $target/sun_elev
echo $height_scale > $target/height_scale
set -l view_args
set -l light_args
for yaw in $yaws
    set -a view_args --view $yaw,$pitch
    set -a light_args --light $yaw,$light_pitch
end

set -l extra_modes
set -l extra_args
set -l has_impostor 0
if test -f $impostor_glb
    set has_impostor 1
    set extra_modes --mode foliage
    set extra_args --impostor $impostor_glb
end

set -l base $tmp/tile
run $baker_bin $glb --ortho $view_args $light_args \
    --mode albedo --mode normals --mode world-y --mode shadow $extra_modes \
    $extra_args \
    --output $base.ktx2 --scale "1/2/$scale" --world-y-scale (math "sqrt(3)/($height_scale*2*$scale)") --resolution $res \
    --zstd --mipmap --mipmap-count 7 --mipmap-filter lanczos3 \
    --sun-view $sun --sun-resolution 1024 --sun-out $target

for yaw in $yaws
    set -l view_prefix {$base}-{$yaw},{$pitch}

    run mv {$view_prefix}-albedo.json $target/{$yaw}_meta.json
    run mv {$view_prefix}-albedo.ktx2 $target/{$yaw}_albedo.ktx2
    run mv {$view_prefix}-normals.ktx2 $target/{$yaw}_normal.ktx2
    run mv {$view_prefix}-world-y.ktx2 $target/{$yaw}_height.ktx2
    if test $has_impostor -eq 1
        run mv {$view_prefix}-foliage.bin $target/{$yaw}_foliage.bin
    end

    # Per-yaw intra-tile shadow passes for all 6 world-relative sun directions
    for sun_rel in (seq 0 5)
        set -l light_yaw (math "$sun_rel * 60")
        run mv {$view_prefix}-{$light_yaw},{$light_pitch}-shadow.ktx2 $target/{$yaw}_shadow_{$sun_rel}.ktx2
    end
end

if set -q _dry_run[1]
    printf '%s\n' $_queued_cmds | bat -l fish -p --paging=never
    read -l -P "[y/N] " confirm
    if string match -qi 'y*' -- $confirm
        for cmd in $_queued_cmds
            eval $cmd; or begin
                set -l st $status
                echo "Error (exit $st): $cmd" >&2
                exit $st
            end
        end
    else
        exit 1
    end
end