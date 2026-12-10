#!/usr/bin/env fish
# Full asset refresh: align source GLBs, optimize runtime 3D & impostor variants, and bake.
# Usage: ./scripts/refresh.fish [bake.fish args...]

set -l root (dirname (dirname (status filename)))
cd $root; or exit 1

cargo build --release --bin baker; or exit 1
cargo build --release -p asset-tools; or exit 1

./target/release/asset-tools align; or exit 1
./target/release/asset-tools optimize-3d; or exit 1
./target/release/asset-tools optimize-impostors; or exit 1
./scripts/bake.fish --all --changed $argv; or exit 1
