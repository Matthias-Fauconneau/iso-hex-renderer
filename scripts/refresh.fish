#!/usr/bin/env fish
# Full asset refresh: align source GLBs, optimize runtime 3D & impostor variants, and bake.
# Usage: ./scripts/refresh.fish [bake.fish args...]

set -l root (dirname (dirname (status filename)))
cd $root; or exit 1

set -l _t0 (date +%s)
cargo build --release --bin baker; or exit $status
cargo build --release -p asset-tools; or exit $status
echo "builds "(math (date +%s) - $_t0)"s"; set _t0 (date +%s)

./target/release/asset-tools align; or exit $status
echo "align "(math (date +%s) - $_t0)"s"; set _t0 (date +%s)

./target/release/asset-tools optimize-3d; or exit $status
./target/release/asset-tools optimize-impostors; or exit $status
echo "optimize "(math (date +%s) - $_t0)"s"; set _t0 (date +%s)

./scripts/bake.fish --all --changed $argv; or exit $status
echo "bake "(math (date +%s) - $_t0)"s"
