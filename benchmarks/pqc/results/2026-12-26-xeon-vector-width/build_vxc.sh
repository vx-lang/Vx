#!/bin/bash
# Builds a release vxc, libvx_std_core and libvx_solver at each commit, each into its own target
# folder, from the worktree /mnt/scratch/vx-docs.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
cd /mnt/scratch/vx-docs
for pair in old:fe67f5456 new:4aa4cff88; do
    name=${pair%%:*}; sha=${pair#*:}
    git switch -q --detach "$sha"
    source config.local
    export CARGO_TARGET_DIR=/mnt/scratch/vx-ab-$name-target
    echo "$name: $(git rev-parse --short HEAD), target $CARGO_TARGET_DIR, start $(date +%T)"
    cargo build --release -j 14 --bin vxc > "$S/build-logs/vxc-$name.log" 2>&1
    cargo build --release -j 14 -p vx_std_core > "$S/build-logs/std-$name.log" 2>&1
    scripts/build_solver_library.sh "$CARGO_TARGET_DIR/release/vxc" > "$S/build-logs/solver-$name.log" 2>&1
    echo "$name: done $(date +%T), vxc sha256 $(sha256sum "$CARGO_TARGET_DIR/release/vxc" | cut -c1-16)"
done
