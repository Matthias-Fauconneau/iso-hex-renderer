#!/usr/bin/fish
set -l assets ~/iso-hex-renderer/assets
set -l name mangrove
set -l glb $assets/3d/$name.glb
set -l target $assets/baked/$name
mkdir -p $target
set -l tmp $XDG_RUNTIME_DIR/oven
mkdir -p $tmp

npx @morphosource/gltf-scale $glb $tmp/tile.glb (math 1/6)

set -l glb $tmp/tile.glb

set -g ISO_ANGLE (math "asin(1 / sqrt(3)) * 180 / pi")
set -l sun 180,(math 90-13) # south, 13° latitude

set -l base $tmp/sun
rm $base.png
glbviewer $glb --ortho --view $sun --output $base.png --light $sun
viu $base.png
magick $base.png -alpha extract -bordercolor black -border 20 -threshold 50% -depth 16 \
  \( +clone -morphology Distance Euclidean:4,16! \) \
  \( +clone -negate -morphology Distance Euclidean:4,16! \) \
  -delete 0 -compose Mathematics -define compose:args="0,0.5,-0.5,0.5" -composite \
  -colorspace Gray -depth 16 {$base}_sdf_16bit.png
viu {$base}_sdf_16bit.png
ctt --zstd {$base}_sdf_16bit.png -o $target/sun_sdf_16bit.ktx2 -f bc4 --input-color-space linear

for yaw in (seq 0 60 300)
	set -l base $tmp/$yaw

    glbviewer $glb --ortho --view $yaw,$ISO_ANGLE --output {$base}_albedo.png --albedo
    viu {$base}_albedo.png
	ctt --zstd {$base}_albedo.png -o $target/{$yaw}_albedo.ktx2 -f intel_bc7 --input-color-space srgb

	glbviewer $glb --ortho --view $yaw,$ISO_ANGLE --output {$base}_normal_16.png --normals
    viu {$base}_normal_16.png
	ctt --zstd {$base}_normal_16.png -o $target/{$yaw}_normal.ktx2 -f bc5 --input-color-space linear
	
	glbviewer $glb --ortho --view $yaw,$ISO_ANGLE --output {$base}_height.png --world-y
    viu {$base}_height.png
	ctt --zstd {$base}_height.png -o $target/{$yaw}_height.ktx2 -f bc4 --input-color-space linear
end
