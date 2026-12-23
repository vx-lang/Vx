#!/usr/bin/env bash
#===- setup_linux.sh - Vx Compiler ----------------------------*- bash -*-===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===#
#
# Provision an x86_64 Ubuntu box to build and test Vx. Written for the build
# machine the GPU campaign uses (#321), where artifacts are built and then
# copied to a rented GPU host; sources do not travel.
#
# Verified on Ubuntu 24.04 (noble). After this, run ./setup.sh to generate
# config.local, then `source config.local`.
#
#===----------------------------------------------------------------------===#
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

# LLVM/MLIR version, pinned by mlir-sys in Cargo.toml (240.x means LLVM 24).
LLVM_VERSION="${LLVM_VERSION:-24}"

echo "=== [1/3] build dependencies ==="
# z3 is the *binary*, not just libz3-dev. The proof tests shell out to it
# (Command::new("z3") in src/hir/seam.rs and src/hir/prover.rs). Without it they
# fail with E6024. Do not leave the version unrecorded: a solver bump surfaces
# as a compiler regression, not as "z3 disagreed". The version floor lives in
# setup.sh (Z3_MIN_VERSION). Ubuntu 24.04's apt package matches that floor.
#
# libffi is needed by the dispatch runtime, which calls outlined kernels through
# their MLIR C-interface (runtime/host_dispatch.cpp).
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends \
    build-essential ninja-build cmake pkg-config git curl ca-certificates gnupg python3 \
    libffi-dev libz3-dev z3 zlib1g-dev libzstd-dev libedit-dev libxml2-dev

echo "=== [2/3] LLVM/MLIR ${LLVM_VERSION} ==="
# LLVM 24 (the version Triton and Vx pin) is not released yet, so there is no apt package to
# install. Build the pinned LLVM, MLIR, clang and Enzyme from source; ./setup.sh finds it in
# toolchain/install before any system LLVM.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ ! -x "$ROOT/toolchain/install/bin/llvm-config" ]; then
    echo "Building the pinned LLVM ${LLVM_VERSION} from source (this takes about an hour)..."
    (cd "$ROOT" && ./scripts/provision/build_llvm.sh)
fi

echo "=== [3/3] Rust ==="
if ! command -v rustc >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/rustc" ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain stable --profile minimal --no-modify-path
fi

echo
echo "Provisioned:"
echo "  llvm-config : $("$ROOT/toolchain/install/bin/llvm-config" --version)"
echo "  z3          : $(z3 --version)  (floor: see Z3_MIN_VERSION in setup.sh)"
echo "  rustc       : $("$HOME/.cargo/bin/rustc" --version 2>/dev/null || rustc --version)"
echo
echo "The LLVM tools are under $ROOT/toolchain/install/bin. ./setup.sh finds that"
echo "before any other LLVM and writes it into config.local; source it before building:"
echo
echo "  ./setup.sh && source config.local && cargo build --release"
