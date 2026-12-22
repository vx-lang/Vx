#!/usr/bin/env bash
# Builds the LLVM that Vx uses, from source, into toolchain/ in this checkout: LLVM, MLIR, clang
# (vxc runs it to link programs), the ThreadSanitizer runtime of compiler-rt (`vxc
# --sanitize=thread` links it), FileCheck for the tests, and Enzyme built against that LLVM.
# Run it from the repository root, then run ./setup.sh, which points config.local at the result.
#
#   toolchain/src/llvm-project   a shallow clone of the pinned commit, with only the parts we build
#   toolchain/build/...          the build directories, safe to delete after the install
#   toolchain/install            what vxc, the build and the tests use
#
# Running it again reuses the clone and the build directories, so only what changed is rebuilt.
# JOBS sets the number of parallel jobs; it defaults to all cores but two.

set -euo pipefail

# LLVM 24.0.0git at the commit Triton's main branch builds against
# (triton-lang/triton cmake/llvm-build-info.json, triton-main-20261202).
LLVM_TAG="LLVM 24.0.0git (triton-main-20261202)"
LLVM_COMMIT="7c265affacccff92374ff6f3288e7086ca2cdcfe"
LLVM_MAJOR=24
# Enzyme from just before the first LLVM 24 API change that postdates the
# Triton LLVM snapshot, so it builds against that LLVM.
ENZYME_TAG="main@2026-11-06"
ENZYME_COMMIT="a8341c4232ecc718dd5ef666e563532c36bcead0"

PROJECT_DIR=$(pwd)
if [ ! -f "$PROJECT_DIR/setup.sh" ]; then
    echo "Run this script from the root of the Vx repository." >&2
    exit 1
fi

TOOLCHAIN="$PROJECT_DIR/toolchain"
SRC="$TOOLCHAIN/src"
BUILD="$TOOLCHAIN/build"
INSTALL="$TOOLCHAIN/install"

if [ -z "${JOBS:-}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        CORES=$(nproc)
    else
        CORES=$(sysctl -n hw.ncpu)
    fi
    JOBS=$((CORES > 3 ? CORES - 2 : 1))
fi

for tool in git cmake ninja; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "$tool is needed to build LLVM and was not found." >&2
        exit 1
    fi
done

# Clone one commit of a repository into $1, fetching only the directories listed after the URL
# and commit. With no directories, the whole tree is checked out.
fetch() {
    local dir=$1 url=$2 commit=$3
    shift 3
    if [ ! -d "$dir/.git" ]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "$url"
    fi
    if [ "$#" -gt 0 ]; then
        git -C "$dir" sparse-checkout set "$@"
    fi
    if [ "$(git -C "$dir" rev-parse -q --verify HEAD || true)" != "$commit" ]; then
        git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$commit"
        git -C "$dir" checkout -q --detach "$commit"
    fi
}

echo "Fetching LLVM $LLVM_TAG..."
fetch "$SRC/llvm-project" https://github.com/llvm/llvm-project.git "$LLVM_COMMIT" \
    llvm mlir clang compiler-rt runtimes cmake third-party libc

echo "Fetching Enzyme $ENZYME_TAG..."
fetch "$SRC/enzyme" https://github.com/EnzymeAD/Enzyme.git "$ENZYME_COMMIT"

case "$(uname -m)" in
    x86_64 | arm64 | aarch64 | riscv64) ;;
    *) echo "Unsupported CPU: $(uname -m)" >&2; exit 1 ;;
esac

# Only what Vx runs is built: no tests, examples or benchmarks, code generation for the host, for
# NVIDIA GPUs (--emit-ptx) and for SPIR-V device images, and no optional system libraries that a
# user's machine would then need too. SPIRV is its own target name in LLVM, and leaving it out
# takes the SPIR-V device image with it: the compiler then builds, but every SPIR-V test reports
# that the LLVM it links has no SPIR-V target.
# X86, AArch64, RISCV and WebAssembly are on every machine: a program declares its host
# (#4305), so the backend must exist where vxc runs, not only where the program runs. An x86
# runner builds the aarch64 leg of an object test, and a machine of any of these builds for
# a card that carries another.
# Of compiler-rt, only the ThreadSanitizer runtime is built.
echo "Building LLVM, MLIR and clang with $JOBS jobs (log: $BUILD/llvm.log)..."
mkdir -p "$BUILD/llvm"
# MLIR's XeVM target links Intel's ocloc library when it finds it on the
# build machine. Vx does not use ocloc, and the static MLIR libraries we build
# must link on machines that do not have that library.
cmake -S "$SRC/llvm-project/llvm" -B "$BUILD/llvm" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$INSTALL" \
    -DLLVM_ENABLE_PROJECTS="mlir;clang" \
    -DLLVM_ENABLE_RUNTIMES="compiler-rt" \
    -DCOMPILER_RT_BUILD_SANITIZERS=ON \
    -DCOMPILER_RT_SANITIZERS_TO_BUILD="tsan" \
    -DCOMPILER_RT_BUILD_BUILTINS=OFF \
    -DCOMPILER_RT_BUILD_CRT=OFF \
    -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
    -DCOMPILER_RT_BUILD_MEMPROF=OFF \
    -DCOMPILER_RT_BUILD_PROFILE=OFF \
    -DCOMPILER_RT_BUILD_CTX_PROFILE=OFF \
    -DCOMPILER_RT_BUILD_XRAY=OFF \
    -DCOMPILER_RT_BUILD_ORC=OFF \
    -DCOMPILER_RT_BUILD_GWP_ASAN=OFF \
    -DCOMPILER_RT_INCLUDE_TESTS=OFF \
    -DLLVM_TARGETS_TO_BUILD="X86;AArch64;RISCV;NVPTX;SPIRV;WebAssembly" \
    -DLLVM_INCLUDE_TESTS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DOCLOC_EXECUTABLE=FALSE \
    -DOCLOC_LIBRARY=FALSE \
    -DOCLOC_FOUND=FALSE \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INSTALL_UTILS=ON \
    -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_ENABLE_LIBEDIT=OFF \
    -DMLIR_ENABLE_EXECUTION_ENGINE=ON \
    -DMLIR_INCLUDE_TESTS=OFF \
    -DCLANG_INCLUDE_TESTS=OFF \
    > "$BUILD/llvm.log" 2>&1
ninja -C "$BUILD/llvm" -j "$JOBS" install >> "$BUILD/llvm.log" 2>&1

# An LLVM plugin loads only into the LLVM it was built for, so Enzyme is built here too.
echo "Building Enzyme (log: $BUILD/enzyme.log)..."
mkdir -p "$BUILD/enzyme"
cmake -S "$SRC/enzyme/enzyme" -B "$BUILD/enzyme" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_DIR="$INSTALL/lib/cmake/llvm" \
    -DENZYME_BUILD_TESTS=OFF \
    -DENZYME_CLANG=OFF \
    > "$BUILD/enzyme.log" 2>&1
ninja -C "$BUILD/enzyme" -j "$JOBS" "LLVMEnzyme-${LLVM_MAJOR}" >> "$BUILD/enzyme.log" 2>&1
mkdir -p "$INSTALL/lib/enzyme"
cp "$BUILD"/enzyme/Enzyme/LLVMEnzyme-"${LLVM_MAJOR}".* "$INSTALL/lib/enzyme/"

echo "Installed in $INSTALL. Run ./setup.sh to point config.local at it."
