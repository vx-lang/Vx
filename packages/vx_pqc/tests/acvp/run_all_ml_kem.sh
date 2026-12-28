#!/bin/bash
# Runs every NIST ACVP vector of ML-KEM, for key generation, encapsulation, decapsulation and the
# key checks, through vx_pqc::ml_kem. The test suite runs only the selection in ml_kem.txt. This
# script downloads NIST's files, about 2 MB, so it needs the network.
#
# Usage: packages/vx_pqc/tests/acvp/run_all_ml_kem.sh [<vxc>]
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

for folder in ML-KEM-keyGen-FIPS203 ML-KEM-encapDecap-FIPS203; do
    mkdir -p "$work/$folder"
    curl -sSfL -o "$work/$folder/internalProjection.json" \
        "https://raw.githubusercontent.com/usnistgov/ACVP-Server/$commit/gen-val/json-files/$folder/internalProjection.json"
done
python3 -I "$here/ml_kem_vectors.py" --all "$work" > "$work/all.txt"
"$vxc" -O2 --package vx_pqc=packages/vx_pqc tests/frontend/pass/packages/vx_pqc_ml_kem.vx --run \
    < "$work/all.txt"
