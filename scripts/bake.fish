#!/usr/bin/env fish
argparse 'n/dry-run' 'glbviewer=' -- $argv; or exit $status
set -l glbviewer_bin glbviewer
if set -q _flag_glbviewer[1]
    set glbviewer_bin $_flag_glbviewer[1]
end
set -l name (string replace -r '.glb$' '' (basename $argv[1]))
set -l res 512
set -l sun 180,(math 90-13) # south, 13° latitude
set -l scale 6 # center to side of 3d glb hexagons (allows ulam scripts to keep their own spatial scale, in this case 6 meters)
set -l assets ~/iso-hex-renderer/assets
set -l glb $assets/3d/$name.glb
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

set -g t_start (date +%s%N)
set -g render 0
set -g magick 0
set -g ctt 0

function bench -a bucket
    set -l t0 (date +%s%N)
    $argv[2..]
    set -l dt (math "($(date +%s%N) - $t0) / 1000000") # ms
    set -g $bucket (math "$$bucket + $dt")
end

set -l yaws (seq 0 60 300)
set -l light_pitch (math 90-13)
set -l view_args
set -l light_args
for yaw in $yaws
    set -a view_args --view $yaw,$pitch
    set -a light_args --light (math "180 + $yaw"),$light_pitch
end

set -l base $tmp/tile
bench render run $glbviewer_bin $glb --ortho $view_args $light_args \
    --mode albedo --mode normals --mode world-y --mode shadow \
    --output $base.ktx2 --scale "1/2/$scale" --resolution $res \
    --zstd --mipmap-mode albedo --mipmap-count 5 --mipmap-filter lanczos3

for yaw in $yaws
    set -l view_prefix {$base}-{$yaw},{$pitch}

    run mv {$view_prefix}-albedo.json $target/{$yaw}_meta.json
    run mv {$view_prefix}-albedo.ktx2 $target/{$yaw}_albedo.ktx2
    run mv {$view_prefix}-normals.ktx2 $target/{$yaw}_normal.ktx2
    run mv {$view_prefix}-world-y.ktx2 $target/{$yaw}_height.ktx2

    # Per-yaw intra-tile shadow passes for all 6 world-relative sun directions
    for sun_rel in (seq 0 5)
        set -l light_yaw (math "180 + $sun_rel * 60")
        run mv {$view_prefix}-{$light_yaw},{$light_pitch}-shadow.ktx2 $target/{$yaw}_shadow_{$sun_rel}.ktx2
    end
end

set -l base $tmp/sun
bench render run $glbviewer_bin $glb --ortho --view $sun --mode world-y --output {$base}"_{mode}.png" --scale "1/2/$scale" --resolution $res
run cp {$base}_world-y.json $target/sun_meta.json
bench magick run magick {$base}_world-y.png -alpha extract -bordercolor black -border 20 -threshold 50% -depth 16 \
  \( +clone -morphology Distance Euclidean:4,16! \) \
  \( +clone -negate -morphology Distance Euclidean:4,16! \) \
  -delete 0 -compose Mathematics -define compose:args="0,0.5,-0.5,0.5" -composite \
  -colorspace Gray -depth 16 {$base}_sdf_16bit.png
type -q image; and run image {$base}_sdf_16bit.png
bench ctt run ctt --zstd {$base}_sdf_16bit.png -o $target/sun_sdf_16bit.ktx2 -f bc4 --input-color-space linear

# Sun-view world-Y heightmap (dilated) packed with sun SDF in BC5 (R=sdf, G=sun_world_y)
bench magick run magick {$base}_sdf_16bit.png \
  \( {$base}_world-y.png -morphology Dilate Octagon:8 -bordercolor black -border 20 \) \
  \( -clone 0 -evaluate set 0 \) \
  -depth 16 -combine {$base}_sun_bc5.png
bench ctt run ctt --zstd {$base}_sun_bc5.png -o $target/sun_caster.ktx2 -f bc5 --input-color-space linear

type -q image; and run image $tmp/*.png

set -l total (math "($(date +%s%N) - $t_start) / 1000000")
set -l other (math "$total - ($render + $magick + $ctt)")

echo "=== Bake Profile ==="
printf "glbviewer : %6.0f ms (%4.1f%%)\n" $render (math "$render * 100 / $total")
printf "magick    : %6.0f ms (%4.1f%%)\n" $magick (math "$magick * 100 / $total")
printf "ctt       : %6.0f ms (%4.1f%%)\n" $ctt    (math "$ctt * 100 / $total")
printf "other     : %6.0f ms (%4.1f%%)\n" $other    (math "$other * 100 / $total")
printf "TOTAL     : %6.0f ms\n" $total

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