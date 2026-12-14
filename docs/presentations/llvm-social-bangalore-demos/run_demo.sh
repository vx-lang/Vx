#!/usr/bin/env bash
# Stage runner for the LLVM Social Bangalore live demos.
#
# Usage:
#   ./docs/presentations/llvm-social-bangalore-demos/run_demo.sh 1    # Demo 1 (interactive)
#   ./docs/presentations/llvm-social-bangalore-demos/run_demo.sh 2    # Demo 2 (interactive)
#   NO_PAUSE=1 ./docs/presentations/llvm-social-bangalore-demos/run_demo.sh all

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT" || exit 1

# shellcheck disable=SC1091
source "$ROOT/config.local"

VXC="${VXC:-$ROOT/target/debug/vxc}"
DEMOS="docs/presentations/llvm-social-bangalore-demos"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

BOLD=$'\033[1m'
TEAL=$'\033[36m'
GREEN=$'\033[32m'
RED=$'\033[31m'
DIM=$'\033[2m'
RESET=$'\033[0m'

pause_step() {
  if [[ "${NO_PAUSE:-0}" == "1" ]]; then
    echo ""
    return
  fi
  printf "\n%s[Press Enter for next step]%s " "$DIM" "$RESET"
  read -r _
  echo ""
}

banner() {
  printf "\n%s%s=== %s ===%s\n" "$BOLD" "$TEAL" "$1" "$RESET"
}

show_cmd() {
  printf "%s$ %s%s\n" "$GREEN" "$1" "$RESET"
}

run_demo_1() {
  banner "Demo 1.1: Run subgroup tile matmul live on Apple M4 GPU (Metal)"
  show_cmd "VX_DISPATCH_VERBOSE=1 vxc $DEMOS/demo1_tile_matmul.vx --host default --machine fleet/m4-uma.vx"
  VX_DISPATCH_VERBOSE=1 "$VXC" "$DEMOS/demo1_tile_matmul.vx" --host default --machine fleet/m4-uma.vx
  pause_step

  banner "Demo 1.2: Emit Apple Metal Shading Language (simdgroup_float8x8 MMA)"
  show_cmd "vxc $DEMOS/demo1_tile_matmul.vx --host default --machine fleet/m4-uma.vx --emit-msl -o $TMP_DIR/m4.metal"
  "$VXC" "$DEMOS/demo1_tile_matmul.vx" --host default --machine fleet/m4-uma.vx --emit-msl -o "$TMP_DIR/m4.metal"
  grep -n -E "threadgroup half|simdgroup_float8x8|simdgroup_half8x8|simdgroup_load|simdgroup_multiply_accumulate|simdgroup_store" "$TMP_DIR/m4.metal"
  pause_step

  banner "Demo 1.3: Swap --machine to NVIDIA A100 -> Ampere Tensor Core PTX"
  show_cmd "vxc $DEMOS/demo1_tile_matmul.vx --host default --machine fleet/a100-80.vx --emit-ptx -o $TMP_DIR/a100.ptx"
  "$VXC" "$DEMOS/demo1_tile_matmul.vx" --host default --machine fleet/a100-80.vx --emit-ptx -o "$TMP_DIR/a100.ptx"
  grep -n -C 2 -E "ldmatrix\.sync|mma\.sync\.aligned" "$TMP_DIR/a100.ptx"
  pause_step

  banner "Demo 1.4: Swap --machine to NVIDIA H100 -> Hopper warpgroup wgmma.mma_async"
  show_cmd "VX_WGMMA=1 vxc $DEMOS/demo1_hopper_wgmma.vx --host default --machine fleet/h100-sxm.vx --action emit-llvm"
  VX_WGMMA=1 "$VXC" "$DEMOS/demo1_hopper_wgmma.vx" --host default --machine fleet/h100-sxm.vx --action emit-llvm > "$TMP_DIR/h100.ll" 2>&1
  grep -o "wgmma\.mma_async[^;]*;" "$TMP_DIR/h100.ll"
  pause_step

  banner "Demo 1.5: Mistake 1 — Forget transfer back from HBM to CPU_DRAM (E6003)"
  show_cmd "vxc $DEMOS/demo1_forgot_transfer.vx --host default --machine fleet/h100-sxm.vx"
  if "$VXC" "$DEMOS/demo1_forgot_transfer.vx" --host default --machine fleet/h100-sxm.vx; then
    printf "%sUnexpected pass%s\n" "$RED" "$RESET"
    exit 1
  fi
  pause_step

  banner "Demo 1.6: Mistake 2 — Same 64 KiB SMEM tile fits H100 (228 KiB), fails M4 (32 KiB)"
  show_cmd "vxc $DEMOS/demo1_smem_tile_fit.vx --host default --machine fleet/h100-sxm.vx --emit-ptx -o $TMP_DIR/fit_h100.ptx"
  "$VXC" "$DEMOS/demo1_smem_tile_fit.vx" --host default --machine fleet/h100-sxm.vx --emit-ptx -o "$TMP_DIR/fit_h100.ptx"
  echo "H100 (228 KiB SMEM): compiled cleanly to PTX."
  show_cmd "vxc $DEMOS/demo1_smem_tile_fit.vx --host default --machine fleet/m4-uma.vx --emit-msl -o $TMP_DIR/fit_m4.metal"
  if "$VXC" "$DEMOS/demo1_smem_tile_fit.vx" --host default --machine fleet/m4-uma.vx --emit-msl -o "$TMP_DIR/fit_m4.metal"; then
    printf "%sUnexpected pass%s\n" "$RED" "$RESET"
    exit 1
  fi
}

run_demo_2() {
  banner "Demo 2.1: SMT precondition rejects a bad caller (pitch 6 violates n % 4 == 0)"
  show_cmd "vxc $DEMOS/demo2_pitch_bad_caller.vx --host default --machine fleet/h100-sxm.vx --emit-ptx -o $TMP_DIR/bad.ptx"
  if "$VXC" "$DEMOS/demo2_pitch_bad_caller.vx" --host default --machine fleet/h100-sxm.vx --emit-ptx -o "$TMP_DIR/bad.ptx"; then
    printf "%sUnexpected pass%s\n" "$RED" "$RESET"
    exit 1
  fi
  pause_step

  banner "Demo 2.2: Proved requires n % 4 == 0 coalesces 4x st.global.b16 into 1x st.global.v2.b32"
  show_cmd "env -u VX_GPU_CHIP vxc $DEMOS/demo2_pitch_vectorize.vx --host default --machine fleet/h100-sxm.vx --emit-ptx -o $TMP_DIR/pitch.ptx"
  env -u VX_GPU_CHIP "$VXC" "$DEMOS/demo2_pitch_vectorize.vx" --host default --machine fleet/h100-sxm.vx --emit-ptx -o "$TMP_DIR/pitch.ptx"
  echo "--- Without requires n % 4 == 0 (write_rows_unaligned) ---"
  awk '/\.entry write_rows_unaligned/,/^}/' "$TMP_DIR/pitch.ptx" | grep -E "cvt\.rn\.bf16|st\.global"
  echo ""
  echo "--- With requires n % 4 == 0 (write_rows_aligned) ---"
  awk '/\.entry write_rows_aligned/,/^}/' "$TMP_DIR/pitch.ptx" | grep -E "cvt\.rn\.bf16|st\.global"
  pause_step

  banner "Demo 2.3: A host-proved assert crosses vx.spawn as llvm.intr.assume, and the mask compare folds"
  local seam_args=(--host default --machine fleet/h100-sxm.vx --legacy-codegen)
  show_cmd "vxc $DEMOS/demo2_seam_cert.vx ${seam_args[*]} --action emit-mlir --emit-seam-certs"
  "$VXC" "$DEMOS/demo2_seam_cert.vx" "${seam_args[@]}" --action emit-mlir --emit-seam-certs > "$TMP_DIR/seam.mlir"
  grep -n -E "vx\.spawn|llvm\.intr\.assume" "$TMP_DIR/seam.mlir"
  echo ""
  echo "--- Kernel PTX without --emit-seam-certs: it compares the two arguments ---"
  "$VXC" "$DEMOS/demo2_seam_cert.vx" "${seam_args[@]}" --emit-ptx -o "$TMP_DIR/seam.ptx"
  awk '/\.entry/,/^}/' "$TMP_DIR/seam.ptx" | grep -E "setp\.gt|st\.global"
  echo ""
  echo "--- Kernel PTX with --emit-seam-certs: the compare is gone, and the store is a constant ---"
  "$VXC" "$DEMOS/demo2_seam_cert.vx" "${seam_args[@]}" --emit-ptx --emit-seam-certs -o "$TMP_DIR/seam_certs.ptx"
  awk '/\.entry/,/^}/' "$TMP_DIR/seam_certs.ptx" | grep -E "setp\.gt|st\.global"
}

MODE="${1:-all}"
case "$MODE" in
  1) run_demo_1 ;;
  2) run_demo_2 ;;
  all)
    run_demo_1
    pause_step
    run_demo_2
    ;;
  *)
    echo "Usage: $0 [1|2|all]" >&2
    exit 2
    ;;
esac
