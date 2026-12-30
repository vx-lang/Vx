#!/bin/bash
# Builds benchmarks/hmac/hmac.vx twice, into BIN (default: ./bin next to this script):
#   hmac-main: with packages/vx_crypto and packages/vx_pqc of commit MAIN
#   hmac-pr:   with packages/vx_crypto and packages/vx_pqc of the working tree
# Run it from the repository root. VXC names the vxc to use.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-$d/bin}
vxc=${VXC:-target/release/vxc}
main=${MAIN:?set MAIN to the commit of main to compare against}
mkdir -p "$bin"
base=$(mktemp -d)
trap 'rm -rf "$base"' EXIT
git archive "$main" packages/vx_crypto packages/vx_pqc | tar -x -C "$base"
build() {
    env VX_NO_AST_FALLBACK=1 "$vxc" -O2 --package vx_crypto="$1/packages/vx_crypto" \
        --package vx_pqc="$1/packages/vx_pqc" benchmarks/hmac/hmac.vx --action emit-exe -o "$2"
}
build "$base" "$bin/hmac-main"
build . "$bin/hmac-pr"
echo "built $bin/hmac-main ($main) and $bin/hmac-pr (working tree)"
