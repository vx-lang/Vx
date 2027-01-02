#!/bin/bash
# Checks ML-KEM for branches and memory addresses that depend on a secret: ml_kem.vx runs under
# Valgrind, which reports each one. First, branch_on_a_secret.vx must give such a report. That
# shows that the marks reach Valgrind.
#
# Usage: packages/vx_pqc/tests/valgrind/run.sh [<vxc>]
#
# Run it from the root of the repository, after `source config.local`. The default vxc is
# target/release/vxc. Valgrind 3.26 does not know the AVX-512 instructions, so the script builds
# the programs for x86-64-v3 (AVX2).
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

vxc=${1:-target/release/vxc}
here=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

printf 'Topology Host {\n  arch: x86_64,\n  isa: x86-64-v3,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n' \
    > "$work/host.vx"
for program in branch_on_a_secret ml_kem; do
    env VX_NO_AST_FALLBACK=1 "$vxc" -O2 --host "$work/host.vx" --no-trusted-code vx_pqc \
        --package vx_pqc=packages/vx_pqc "$here/$program.vx" --action emit-exe -o "$work/$program"
done

if valgrind -q --error-exitcode=99 "$work/branch_on_a_secret" > "$work/control.txt" 2>&1; then
    cat "$work/control.txt"
    echo "error: Valgrind did not report the branch on a secret in branch_on_a_secret.vx" >&2
    exit 1
fi
if ! grep -q 'Conditional jump or move depends on uninitialised value' "$work/control.txt"; then
    cat "$work/control.txt"
    echo "error: branch_on_a_secret.vx failed, but not with the report of a branch on a secret" >&2
    exit 1
fi

valgrind -q --error-exitcode=1 "$work/ml_kem" | tee "$work/ml_kem.txt"
for set in 512 768 1024; do
    line="ML-KEM-$set: same secret: true, changed ciphertext gives another secret: true"
    if ! grep -qxF "$line" "$work/ml_kem.txt"; then
        echo "error: ml_kem.vx did not print: $line" >&2
        exit 1
    fi
done
echo "Valgrind found no branch and no memory address that depends on a secret in ML-KEM"
