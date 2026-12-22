#!/usr/bin/env bash
#===- setup_gpu_pod.sh - Prepare a rented GPU box to run Vx programs ------===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===#
#
# Brings a rented GPU pod to the point where it can compile and run a Vx
# program, without a checkout of this repository on it.
#
# What gets copied there is an archive of build outputs and a handful of runtime
# sources -- no git history, no compiler source -- and the directory is removed
# when the run is done. See "Build & deployment discipline" in
#
# The bundle is:
#
#   vxc                      the compiler, built on the x86 build box. It links
#                            LLVM statically, so it needs only libc, libstdc++,
#                            libz and libzstd, all of which a pod image has.
#   runtime/, include/       the sources the dispatch backend and the fleet
#                            worker are built from here.
#   vx-worker                built below: the process a *remote* machine runs to
#                            serve dispatches (#348). It holds no vendor code,
#                            so linking it against cuda_dispatch.cpp is what
#                            makes it a GPU worker.
#   *.vx                     the programs to run.
#
# The pod still needs LLVM's command-line tools, because JIT execution shells
# out to mlir-translate and clang++ rather than translating in process. That is
# the one thing installed here. Emitting an object on the build box and copying
# only that would avoid it entirely, which is the better arrangement and is
# blocked on #332.
#
# Usage, from the bundle directory on the pod:
#   ./setup_gpu_pod.sh          # install tools, build the dispatch library
#   ./setup_gpu_pod.sh --check  # report what is present and exit
#
#===----------------------------------------------------------------------===#

set -euo pipefail

LLVM_VERSION=24
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

report() {
  echo "=== GPU pod status ==="
  echo -n "nvidia-smi:     "
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1
    # Every device, not just the first. A disaggregated run needs two and aborts
    # in the plugin if it named one this box does not have (#347), which is
    # worth knowing before the run rather than during it.
    echo "GPUs:           $(nvidia-smi --query-gpu=index,name --format=csv,noheader | wc -l | tr -d ' ')"
    nvidia-smi --query-gpu=index,name --format=csv,noheader | sed 's/^/                /'
    # What the link between them actually is. fleet/node-2gpu-a100.vx declares
    # the PCIe figure because a rented pod does not say, and this is what
    # settles it -- recorded next to the run so the declared number and the
    # observed one are archived together rather than one being edited to match
    # the other.
    echo "interconnect:"
    nvidia-smi topo -m 2>/dev/null | sed 's/^/                /' || echo "                unavailable"
  else
    echo "absent"
  fi
  echo -n "CUDA toolkit:   "
  if [ -f "$CUDA_HOME/include/cuda_runtime.h" ]; then
    echo "$CUDA_HOME ($(basename "$(readlink -f "$CUDA_HOME")"))"
  else
    echo "absent at $CUDA_HOME"
  fi
  echo -n "cuBLAS:         "
  ls "$CUDA_HOME"/lib64/libcublas.so* >/dev/null 2>&1 && echo "present" || echo "absent"
  echo -n "mlir-translate: "
  command -v mlir-translate >/dev/null 2>&1 && mlir-translate --version | head -1 || echo "absent"
  echo -n "clang++:        "
  command -v clang++ >/dev/null 2>&1 && clang++ --version | head -1 || echo "absent"
  echo -n "libffi:         "
  ls /usr/lib/x86_64-linux-gnu/libffi.so >/dev/null 2>&1 && echo "present" || echo "absent"
  echo -n "MLIR runner:    "
  ls /usr/lib/llvm-$LLVM_VERSION/lib/libmlir_c_runner_utils.so >/dev/null 2>&1 &&
    echo "present" || echo "absent"
  echo -n "vxc:            "
  [ -x "$BUNDLE_DIR/vxc" ] && echo "present" || echo "absent"
  echo -n "vx_std_core:    "
  [ -f "$BUNDLE_DIR/target/release/libvx_std_core.so" ] && echo "present" || echo "absent"
  echo -n "vx-worker:      "
  [ -x "$BUNDLE_DIR/vx-worker" ] && echo "present" || echo "absent"
}

if [ "${1:-}" = "--check" ]; then
  report
  exit 0
fi

# A pod image has the CUDA runtime but rarely the toolkit headers. Without them
# the dispatch library cannot be built here, and there is no point continuing.
if [ ! -f "$CUDA_HOME/include/cuda_runtime.h" ]; then
  echo "error: no CUDA toolkit at $CUDA_HOME (set CUDA_HOME, or pick an image with the toolkit)" >&2
  exit 1
fi

echo "==> Installing LLVM $LLVM_VERSION tools and libffi"
export DEBIAN_FRONTEND=noninteractive
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

$SUDO apt-get update -qq
$SUDO apt-get install -y -qq wget curl ca-certificates gnupg lsb-release software-properties-common libffi-dev

if [ ! -x "/usr/lib/llvm-${LLVM_VERSION}/bin/mlir-translate" ]; then
  codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
  # apt.llvm.org names the LLVM 24 development snapshot repo after the codename, without the
  # major version suffix it uses for released versions.
  if [ "$LLVM_VERSION" -ge 24 ]; then
    repo="llvm-toolchain-${codename}"
  else
    repo="llvm-toolchain-${codename}-${LLVM_VERSION}"
  fi
  $SUDO curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
    | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/llvm-snapshot.gpg
  echo "deb [signed-by=/usr/share/keyrings/llvm-snapshot.gpg] http://apt.llvm.org/${codename}/ ${repo} main" \
    | $SUDO tee "/etc/apt/sources.list.d/llvm-${LLVM_VERSION}.list" >/dev/null
  $SUDO apt-get update -qq
fi

# mlir-*-tools provides mlir-translate; libmlir-*-dev provides the runner-utils
# libraries that a JIT-linked program needs for printing memrefs. Missing the
# second one fails at link time, not at setup time, which is a worse place to
# find out.
$SUDO apt-get install -y -qq "llvm-${LLVM_VERSION}" "clang-${LLVM_VERSION}" \
  "mlir-${LLVM_VERSION}-tools" "libmlir-${LLVM_VERSION}-dev"

# vxc finds its tools through PATH, so the versioned directory has to lead.
echo "export PATH=/usr/lib/llvm-$LLVM_VERSION/bin:\$PATH" > "$BUNDLE_DIR/env.sh"
export PATH="/usr/lib/llvm-$LLVM_VERSION/bin:$PATH"

echo "==> Building the CUDA dispatch backend"
clang++ -shared -fPIC -O2 -Wall \
  "$BUNDLE_DIR/runtime/cuda_dispatch.cpp" \
  -I"$CUDA_HOME/include" \
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" \
  -lcudart -lcublas -lffi \
  -o "$BUNDLE_DIR/libvx_cuda_dispatch.so"

# The worker process, for a fleet run (#348). Same sources as the dispatch
# library above plus a main: what makes it a *GPU* worker is that it is linked
# against cuda_dispatch.cpp, and nothing in the worker itself knows that.
echo "==> Building the fleet worker"
clang++ -O2 -Wall \
  "$BUNDLE_DIR/runtime/vx_worker_main.cpp" \
  "$BUNDLE_DIR/runtime/cuda_dispatch.cpp" \
  -I"$CUDA_HOME/include" \
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" \
  -lcudart -lcublas -lffi \
  -o "$BUNDLE_DIR/vx-worker"

# vxc links whatever dispatch library was built alongside it, which is a path in
# the build box's OUT_DIR and does not exist here. Point it at the one just
# built, against this box's CUDA.
echo "export VX_DISPATCH_LIB=$BUNDLE_DIR/libvx_cuda_dispatch.so" >> "$BUNDLE_DIR/env.sh"

echo
report
echo
echo "Ready. Run:  source $BUNDLE_DIR/env.sh && $BUNDLE_DIR/vxc <program>.vx --run"
echo "When done:   rm -rf $BUNDLE_DIR"
