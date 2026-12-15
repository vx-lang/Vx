#!/bin/bash
# Runs every NIST ACVP vector of SHA3-224, SHA3-256, SHA3-384, SHA3-512, SHAKE128 and SHAKE256
# through vx_pqc::sha3, also the large data tests, which hash 1 to 8 GiB each. The test suite runs only the selection in
# sha3.txt. This script downloads NIST's files, so it needs the network.
#
# Usage: packages/vx_pqc/tests/acvp/run_all.sh [<vxc>]
#
# Run it from the root of the repository, after `source config.local`. The default vxc is
# target/debug/vxc.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

vxc=${1:-target/debug/vxc}
# The commit of github.com/usnistgov/ACVP-Server that the vectors come from.
commit=c719d09ba78c58c8a2083f0967c23fafb2e088bc
here=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

for folder in SHA3-224-2.0 SHA3-256-2.0 SHA3-384-2.0 SHA3-512-2.0 SHAKE-128-1.0 SHAKE-256-1.0; do
    mkdir -p "$work/$folder"
    curl -sSfL -o "$work/$folder/internalProjection.json" \
        "https://raw.githubusercontent.com/usnistgov/ACVP-Server/$commit/gen-val/json-files/$folder/internalProjection.json"
done
python3 -I "$here/sha3_vectors.py" --all "$work" > "$work/all.txt"
"$vxc" -O2 --package vx_pqc=packages/vx_pqc tests/frontend/pass/packages/vx_pqc_sha3.vx --run \
    < "$work/all.txt"
