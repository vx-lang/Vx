#!/bin/bash
# Downloads the C2SP CCTV vectors of ML-KEM and writes ml_kem.txt beside this script. It needs the
# network. tests/frontend/pass/packages/vx_pqc_ml_kem_cctv.vx reads ml_kem.txt.
#
# Usage: packages/vx_pqc/tests/cctv/update_ml_kem.sh
#
# CCTV's main branch has vectors for the draft of FIPS 203, which hashed d without k. The strcmp
# and modulus vectors give no seeds, so they hold for the final standard too. The unlucky vectors
# for the final standard come from pull request 13 of github.com/C2SP/CCTV, not merged yet.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

# The commit of github.com/C2SP/CCTV, and the commit of pull request 13.
main=https://raw.githubusercontent.com/C2SP/CCTV/b88c4b206254ac543df240097e0f1fcc6a664821/ML-KEM
final=https://raw.githubusercontent.com/Aurum-Vale/CCTV/fa0aba29aa957a6fb40b02a3ff6da0352c0b278d/ML-KEM
here=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/strcmp" "$work/modulus" "$work/unluckysample"
for set in ML-KEM-512 ML-KEM-768 ML-KEM-1024; do
    curl -sSfL -o "$work/strcmp/$set.txt" "$main/strcmp/$set.txt"
    curl -sSfL -o "$work/modulus/$set.txt.gz" "$main/modulus/$set.txt.gz"
    curl -sSfL -o "$work/unluckysample/$set.txt" "$final/unluckysample/$set.txt"
done
python3 -I "$here/ml_kem_vectors.py" "$work" > "$here/ml_kem.txt"
