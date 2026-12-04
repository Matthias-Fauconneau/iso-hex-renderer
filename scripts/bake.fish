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
set -l tmp $runtime_dir/oven
#set -l pitch (math "asin(1 / sqrt(3)) * 180 / pi") #~35
set -l pitch 45
#set -l pitch 60 #pi/3

mkdir -p $tmp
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
find $tmp -maxdepth 1 \( -name '*.png' -o -name '*.json' \) -delete
bench render run $glbviewer_bin $glb --ortho $view_args --mode albedo --mode normals --mode world-y --output {$base}"_{view}_{mode}.png" --scale "1/2/$scale" --resolution $res
bench render run $glbviewer_bin $glb --ortho $view_args $light_args --mode shadow --output {$base}"_{view}_{light}_{mode}.png" --scale "1/2/$scale" --resolution $res

for yaw in $yaws
    set -l view_prefix {$base}_{$yaw},{$pitch}

    run cp {$view_prefix}_albedo.json $target/{$yaw}_meta.json

    type -q image; and run image {$view_prefix}_albedo.png
    bench ctt run ctt --zstd {$view_prefix}_albedo.png -o $target/{$yaw}_albedo.ktx2 -f intel_bc7 --input-color-space srgb --mipmap --mipmap-count 5 --mipmap-filter lanczos3

    type -q image; and run image {$view_prefix}_normals.png
    bench ctt run ctt --zstd {$view_prefix}_normals.png -o $target/{$yaw}_normal.ktx2 -f bc5 --input-color-space linear

    type -q image; and run image {$view_prefix}_world-y.png
    bench ctt run ctt --zstd {$view_prefix}_world-y.png -o $target/{$yaw}_height.ktx2 -f bc4 --input-color-space linear

    # Per-yaw intra-tile shadow pass (sun rotated relative to tile yaw)
    set -l light_yaw (math "180 + $yaw")
    set -l shadow_png {$view_prefix}_{$light_yaw},{$light_pitch}_shadow.png
    type -q image; and run image $shadow_png
    bench ctt run ctt --zstd $shadow_png -o $target/{$yaw}_shadow.ktx2 -f bc4 --input-color-space linear
end

# with an arbitrary sun direction, the hexagonal sides are not tight along the vertical
# need to extend the width i.e
# scale out to avoid clipping and increase resolution as much to keep same resolution as tight side to side renders
# FIXME: lot of maths for fish
set -l base $tmp/sun
set -l size (math "2/sqrt(3)*$res")
set -l ceil_size (math -s 0 -m ceiling "2/sqrt(3)*$res")
set -l tight (math 'sqrt(3)/2')
echo "$ceil_size/$size*$tight"
set -l correct (math "$ceil_size/$size*$tight")
bench render run $glbviewer_bin $glb --ortho --view $sun --light $sun --mode lit --mode world-y --output {$base}"_{mode}.png" --scale "$correct/2/$scale" --size $ceil_size
type -q image; and run image {$base}_lit.png
bench magick run magick {$base}_lit.png -alpha extract -bordercolor black -border 20 -threshold 50% -depth 16 \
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