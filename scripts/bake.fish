#!/usr/bin/env fish
set -l name (string replace -r '.glb$' '' (basename $argv[1]))
set -l res 1024
set -l sun 180,(math 90-13) # south, 13° latitude
set -l scale 6 # center to side of 3d glb hexagons (allows ulam scripts to keep their own spatial scale, in this case 6 meters)
set -l assets ~/iso-hex-renderer/assets
set -l glb $assets/3d/$name.glb
set -l target $assets/baked/$name
set -l tmp $XDG_RUNTIME_DIR/oven
#set -l iso_pitch (math "asin(1 / sqrt(3)) * 180 / pi") #~35
set -l iso_pitch 45
#set -l iso_pitch 60 #pi/3

mkdir -p $tmp
mkdir -p $target
echo $iso_pitch > $target/iso_pitch

set -g _dry_run (contains -- --dry-run $argv; or contains -- -n $argv; and echo 1)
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

for yaw in (seq 0 60 300)
	set -l base $tmp/$yaw

	rm -f {$base}_albedo.png
    run glbviewer $glb --ortho --view $yaw,$iso_pitch --output {$base}_albedo.png --mode albedo --scale "1/2/$scale" --size $res
    run image {$base}_albedo.png
	run magick {$base}_albedo.png -background black -alpha background \
		\( +clone -alpha off -morphology Dilate Octagon:8 \) \
		\( -clone 0 -alpha extract \) \
		\( -clone 1 -clone 0 -compose Over -composite -alpha off \) \
		-delete 0,1 +swap -compose CopyOpacity -composite \
		{$base}_albedo_padded.png
	run ctt --zstd {$base}_albedo_padded.png -o $target/{$yaw}_albedo.ktx2 -f intel_bc7 --input-color-space srgb --mipmap --mipmap-count 5 --mipmap-filter lanczos3

	rm -f {$base}_normal_16.png {$base}_normal_xz.png
	run glbviewer $glb --ortho --view $yaw,$iso_pitch --output {$base}_normal_16.png --mode normals --scale "1/2/$scale" --size $res
    run image {$base}_normal_16.png
	# Swizzle (R=nx, G=ny, B=nz) -> (R=nx, G=nz, B=ny) so BC5 stores (nx, nz)
	run magick {$base}_normal_16.png -color-matrix "1 0 0 0  0 0 1 0  0 1 0 0  0 0 0 1" {$base}_normal_xz.png
	# FIXME: bleed
	run ctt --zstd {$base}_normal_xz.png -o $target/{$yaw}_normal.ktx2 -f bc5 --input-color-space linear
	
	rm -f {$base}_height.png
	run glbviewer $glb --ortho --view $yaw,$iso_pitch --output {$base}_height.png --mode world-y --scale "1/2/$scale" --size $res
    run image {$base}_height.png
	# FIXME: bleed
	run ctt --zstd {$base}_height.png -o $target/{$yaw}_height.ktx2 -f bc4 --input-color-space linear

	# Per-yaw intra-tile shadow pass (sun rotated relative to tile yaw)
	set -l light_yaw (math "180 + $yaw")
	rm -f {$base}_shadow.png {$base}_shadow_padded.png
	run glbviewer $glb --ortho --view $yaw,$iso_pitch --output {$base}_shadow.png --mode shadow --light $light_yaw,(math 90-13) --scale "1/2/$scale" --size $res
	run image {$base}_shadow.png
	run magick {$base}_shadow.png -background black -alpha background \
		\( +clone -alpha off -morphology Dilate Octagon:8 \) \
		\( -clone 0 -alpha extract \) \
		\( -clone 1 -clone 0 -compose Over -composite -alpha off \) \
		-delete 0,1 +swap -compose CopyOpacity -composite \
		{$base}_shadow_padded.png
	run ctt --zstd {$base}_shadow_padded.png -o $target/{$yaw}_shadow.ktx2 -f bc4 --input-color-space linear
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
rm -f $base.png
run glbviewer $glb --ortho --view $sun --output $base.png --light $sun --scale "$correct/2/$scale" --size $ceil_size
run image $base.png
run magick $base.png -alpha extract -bordercolor black -border 20 -threshold 50% -depth 16 \
  \( +clone -morphology Distance Euclidean:4,16! \) \
  \( +clone -negate -morphology Distance Euclidean:4,16! \) \
  -delete 0 -compose Mathematics -define compose:args="0,0.5,-0.5,0.5" -composite \
  -colorspace Gray -depth 16 {$base}_sdf_16bit.png
run image {$base}_sdf_16bit.png
run ctt --zstd {$base}_sdf_16bit.png -o $target/sun_sdf_16bit.ktx2 -f bc4 --input-color-space linear

# Sun-view world-Y heightmap (dilated) packed with sun SDF in BC5 (R=sdf, G=sun_world_y)
rm -f {$base}_height.png {$base}_height_dilated.png {$base}_sun_bc5.png
run glbviewer $glb --ortho --view $sun --output {$base}_height.png --mode world-y --scale "$correct/2/$scale" --size $ceil_size
run magick {$base}_height.png -morphology Dilate Octagon:8 {$base}_height_dilated.png
run magick {$base}_height_dilated.png -bordercolor black -border 20 {$base}_height_bordered.png
run magick {$base}_sdf_16bit.png {$base}_height_bordered.png -channel RG -combine {$base}_sun_bc5.png
run ctt --zstd {$base}_sun_bc5.png -o $target/sun_caster.ktx2 -f bc5 --input-color-space linear

run image $tmp/*.png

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