#!/bin/bash
# Runs all 200 test vectors of round 3 of Falcon, for FN-DSA-512 and FN-DSA-1024, through
# vx_pqc::fn_dsa_check. The test suite runs only the selection in fn_dsa.txt. This script
# downloads the package of round 3, about 4 MB, so it needs the network.
#
# Usage: packages/vx_pqc/tests/acvp/run_all_fn_dsa.sh [<vxc>]
#
# Run it from the root of the repository, after `source config.local`. The default vxc is
# target/debug/vxc.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

vxc=${1:-target/debug/vxc}
here=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -sSfL -o "$work/falcon-round3.zip" https://falcon-sign.info/falcon-round3.zip
# fn_dsa_vectors.py checks the SHA-256 hash of the file.
python3 -I "$here/fn_dsa_vectors.py" --all "$work/falcon-round3.zip" > "$work/all.txt"
"$vxc" -O2 --package vx_pqc=packages/vx_pqc tests/frontend/pass/packages/vx_pqc_fn_dsa_check.vx --run \
    < "$work/all.txt"
