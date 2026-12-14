#!/usr/bin/env bash
#===- vx_xpu_conformance.sh - do the Arc and the CPU give the same answer? ---===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===#
#
# Run each program in scripts/tools/xpu_conformance/ on two backends and compare
# the results: the Intel Arc through libvx_xpu_dispatch, and the CPU through
# libvx_x86_dispatch. Both are handed the SAME compiled kernel and the same
# payload, so the only thing that differs is which backend answers.
#
#   ./scripts/tools/vx_xpu_conformance.sh
#
# What is compared, and how:
#
#   elementwise  `o = a*b + c` in each element type the Arc machine model
#                declares, and `o = (a & b) | c` for bool, whose two operands
#                take the boolean operators and not arithmetic. Every value is
#                a small integer its type holds exactly, so the comparison is
#                equality. Each declared type has its own region, and every
#                region is run: fourteen of them through the dispatch ABI, one
#                at a time, and the whole program through vxc's driver on both
#                backends, which prints one sum per type. i4 and u4 ride in one
#                byte each, so their ABI tag names i8 and the values compared
#                are the four-bit ones. The CPU run is checked against an
#                independent reference first, so a region paired with the wrong
#                element type stops the run rather than looking like a backend
#                disagreement.
#   reduce       a row sum, so the device holds an accumulator.
#   transpose    a transposing write, so both operands' strides are exercised.
#   matmul       oneMKL on the Arc against the CPU backend's own GEMM, at 1024
#                element by element (relative tolerance, the two sum in
#                different orders) and at 8192 for throughput.
#   threads      eight threads dispatch at once under ThreadSanitizer, which
#                turns a missing launch lock from a coin flip into a report
#                that names the map.
#
# Five more cases check the compiler's and the library's own decisions rather
# than one kernel's arithmetic, because none of those faults shows up as a
# number that looks wrong:
#
#   same name    reduce and transpose each call their one kernel
#                `vx_npu_kernel_0`, and the two images are different kernels
#                with the same parameter count. Both are dispatched in one
#                process, A then B then A, and each answer has to be its own.
#                A cache keyed by the name alone serves the first library's
#                kernel to the second and reports 1520 of 1536 wrong.
#   host memory  every operand is left in this program's own buffer, which the
#                device cannot address. The backend has to refuse the launch
#                ("argument 0 is at an address the device cannot reach") and run
#                the kernel's host copy instead, with the CPU backend's answer.
#   machine file a program that declares nothing and uses the machine file's
#                own `Memory::HBM` and `Topology::Device`. The hash must be
#                aliased to the SPIR-V band, and the region must run from its
#                image. A second program puts a loop region, not a matmul, on
#                that topology, and both backends must print the same number.
#   declared     a tensor transferred into a declared space that is not the
#   space        topology's `memory:`. The compiler sends no alias for it and
#                the space says the host cannot read it, so host memory is not
#                an answer. The backend has to refuse and name the space id.
#                Before it did, the region quietly ran on the host and the run
#                printed numbers.
#   slot result  a matmul that allocates its result inside the kernel, which
#                only `--legacy-codegen` writes (`outkind=slot`). The library
#                allocates that result and publishes a descriptor naming it,
#                and the program frees it at cleanup with libc `free`. So the
#                library has to publish memory `free` can release: device
#                memory that is host-visible reads correctly and then aborts
#                the program with `free(): invalid size`, after the right
#                numbers. The case requires exit 0 on the Arc, the exact
#                answer, and the library's own line saying it took the slot
#                path rather than falling back to the host copy.
#   assert       a region with an `assert` that holds, which takes one more
#                kernel parameter than the dispatch carries: a pointer to a
#                4-byte integer that a failed assert sets, because Level Zero
#                has no `abort` that stops a kernel. The payload says
#                `assert_flag=1`. Both backends have to print the same numbers,
#                and the same region with one negative input has to stop with
#                the assert's message and print no numbers.
#
# A kernel the device cannot run is reported, not skipped: the compiler's
# refusal or the host fallback is the result for that case. Two programs are
# compiled only to be refused, and each refusal has to name what it refused.
#
# Five sabotage steps break something on purpose, and each one must turn the
# run red: a changed input element, a tolerance too loose to notice it, a
# region paired with the wrong element type, two regions' element types
# swapped, and a changed line of the whole-program result.
#
# One step among them is a report and fails nothing. It compares the 1024
# matmul at tolerance 0 and at 1e-4 and prints which of the two carries the
# verdict. Either answer is a fact about the size, not a fault.
#
# Three checks are assertions, with no sabotage step to show them able to fail:
# the kernel cache keyed on the library and the name (the same-name case), the
# address check before a launch (the host-memory case), and the memory a slot
# result is published in (the slot-result case). Proving any of them able to
# fail means building a deliberately broken copy of the library, which this
# script does not do.
#
# Memory: the largest program holds three 8192x8192 fp32 tensors (805 MiB),
# checked against the shared ceiling and printed. Only one GPU helper runs at a
# time, through the lock every tool in this directory takes.
#
#===----------------------------------------------------------------------===#

set -euo pipefail

ulimit -c 0 || true

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PROGRAMS="$HERE/xpu_conformance"
OUT="${TMPDIR:-/tmp}/vx-xpu-conformance"
mkdir -p "$OUT"

# config.local puts the LLVM tools this branch is pinned to on PATH.
if [ -f "$ROOT/config.local" ]; then
  # shellcheck disable=SC1091
  . "$ROOT/config.local"
fi

for tool in flock clinfo mlir-translate opt llc llvm-config objcopy \
  "${CXX:-g++}" python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "error: $tool not on PATH (source config.local)" >&2
    exit 1
  }
done

# Serialise GPU access, for the whole run.
exec 9>"${TMPDIR:-/tmp}/vx-gpu.lock"
flock 9

# The hardware gate. There is no test-suite keyword for "a GPU must be here",
# so this checks for the card itself and says what it is doing.
if ! clinfo -l 2>/dev/null | grep -q "Arc"; then
  echo "no Intel Arc is present; nothing to compare against" >&2
  exit 0
fi
echo "==> the card is present"
clinfo -l 2>/dev/null | grep "Arc"

VXC="${VXC:-$ROOT/target/release/vxc}"
if [ ! -x "$VXC" ]; then
  VXC="$(command -v vxc || true)"
fi
[ -n "$VXC" ] && [ -x "$VXC" ] || {
  echo "error: no vxc; build it with 'cargo build --release -j 6'" >&2
  exit 1
}
[ -d /usr/include/level_zero ] || {
  echo "error: no /usr/include/level_zero (install level-zero-headers)" >&2
  exit 1
}

# The dispatch library cargo built when oneAPI was present. It is the same
# artifact the compiler links a placed program against, so the run exercises
# the library vxc uses and not a copy.
DISPATCH_LIB="$(find "$ROOT/target/release/build" -name 'libvx_xpu_dispatch.so' \
  -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)"
if [ -z "$DISPATCH_LIB" ] || [ ! -f "$DISPATCH_LIB" ]; then
  echo "error: no libvx_xpu_dispatch.so in target/release; build it with" >&2
  echo "       'cargo build --release -j 6' on a machine with oneAPI installed" >&2
  exit 1
fi
if [ "$ROOT/runtime/xpu_dispatch.cpp" -nt "$DISPATCH_LIB" ]; then
  echo "error: $DISPATCH_LIB is older than runtime/xpu_dispatch.cpp; rebuild" >&2
  echo "       with 'cargo build --release -j 6' so the run tests the source" >&2
  exit 1
fi
DISPATCH_DIR="$(dirname "$DISPATCH_LIB")"

# The CPU backend, built here from the source beside the XPU one. cargo builds
# exactly one of them, so this is how the CPU half is available at all.
echo "==> building the CPU dispatch library"
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -I"$ROOT/runtime" -I"$ROOT/include" \
  -o "$OUT/libvx_x86_dispatch.so" "$ROOT/runtime/x86_dispatch.cpp" -lffi -ldl

STD_CORE="$ROOT/target/release/libvx_std_core.so"
[ -f "$STD_CORE" ] || {
  echo "error: no $STD_CORE; the outlined kernel prints through it" >&2
  exit 1
}

# Build one program and the two harnesses that run it. The program object holds
# both the host kernel the CPU backend calls and the device image the XPU one
# loads, so one compile serves both sides.
#
# The kernel object's `main` is renamed rather than dropped: the harness has its
# own, and the program's is referenced by nothing else, but it still has to link
# so the kernel's own symbols resolve.
build_program() {
  local name="$1"
  local dir="$OUT/$name"
  mkdir -p "$dir"

  "$VXC" "$PROGRAMS/$name.vx" --emit-llvm >"$dir/program.llvm"
  python3 "$PROGRAMS/extract_payloads.py" "$dir/program.llvm" "$dir" \
    >"$dir/order.txt"

  mlir-translate --mlir-to-llvmir "$dir/program.llvm" >"$dir/program.ll"
  local triple
  triple="$(llvm-config --host-target)-unknown-linux-gnu"
  opt -mtriple="$triple" -mcpu=native -passes='default<O2>' -S \
    "$dir/program.ll" -o "$dir/program.opt.ll"
  llc -O=2 -mtriple="$triple" -mcpu=native -filetype=obj \
    -relocation-model=pic "$dir/program.opt.ll" -o "$dir/program.o"
  objcopy --redefine-sym main=vx_program_main "$dir/program.o" "$dir/kernels.o"

  local std_dir
  std_dir="$(dirname "$STD_CORE")"
  # The commas are inside `-Wl,` options, not array separators.
  # shellcheck disable=SC2054
  local common=(-std=c++17 -O2 -rdynamic -I"$HERE" -I"$ROOT/include"
    "$HERE/vx_xpu_conformance.cpp" "$dir/kernels.o" -lffi -ldl
    -L"$std_dir" -Wl,-rpath,"$std_dir" -lvx_std_core)

  "${CXX:-g++}" "${common[@]}" -o "$dir/on_cpu" \
    -L"$OUT" -lvx_x86_dispatch -Wl,-rpath,"$OUT"
  "${CXX:-g++}" "${common[@]}" -o "$dir/on_arc" \
    -L"$DISPATCH_DIR" -lvx_xpu_dispatch -Wl,-rpath,"$DISPATCH_DIR" -lze_loader

  echo "    $name: $(wc -l <"$dir/order.txt") kernel(s)"
}

# The dispatch number the program gives the i-th region, when the regions are
# the order they appear in the source. Read from the program's own IR rather
# than assumed: the compiler numbers the outlined kernels in the order its
# lowering visits them, which is not the order the source writes them in.
kernel_at() {
  awk -v want="$1" '$1 == want { print $2 }' "$OUT/$2/order.txt"
}

# Wrap a payload in a shared object that exports it.
#
# A program's payload lives in the library it was compiled into, and the XPU
# backend names that library in its kernel cache key because two libraries can
# use one kernel name. A payload in a heap buffer has no library, so this is how
# the same-name check hands the backend two payloads that differ in that one
# respect.
payload_library() {
  local payload="$1" out="$2"
  python3 - "$payload" "$out.c" <<'PY'
import sys

data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as f:
    f.write("#include <stddef.h>\n")
    f.write("const unsigned char vx_test_payload[] = {")
    f.write(", ".join(str(b) for b in data) or "0")
    f.write("};\n")
    f.write("const size_t vx_test_payload_size = %d;\n" % len(data))
PY
  "${CC:-cc}" -shared -fPIC -o "$out" "$out.c"
}

# Dispatch one case on one backend: `on_cpu` or `on_arc`, then the arguments of
# `vx_xpu_conformance run`.
dispatch_case() {
  local side="$1" name="$2" op="$3" dtype="$4" M="$5" N="$6" K="$7"
  local reps="$8" kernel="$9" warmup="${10}"
  local dir="$OUT/$name"
  local label=cpu
  [ "$side" = arc ] && label=arc
  VX_CONFORMANCE_WARMUP="$warmup" VX_DISPATCH_VERBOSE=1 \
    timeout "${VX_CONFORMANCE_TIMEOUT:-1200}" \
    "$dir/on_$side" run "$op" "$dtype" "$M" "$N" "$K" "$reps" \
    "$dir/$kernel.payload" "$kernel" "$dir/$kernel.$side.bin" \
    >"$dir/$kernel.$side.txt" 2>&1 || {
    echo "error: the $label backend failed for $name / $kernel" >&2
    tail -20 "$dir/$kernel.$side.txt" >&2
    exit 1
  }
  grep -h "dispatch:\|matmul:\|against reference:\|footprint:\|ceiling:\|ran from its own image\|sum check:" \
    "$dir/$kernel.$side.txt" | sed "s/^/    $label  /"
}

# The CPU backend on the elementwise/reduce/transpose programs is exact, so a
# mismatch against the harness's own reference means the case itself is wrong --
# a kernel paired with the wrong element type, or a fill the .vx file does not
# use. That has to stop the run rather than look like a backend disagreement.
require_cpu_reference() {
  local name="$1" kernel="$2"
  if ! grep -q "against reference: 0 of" "$OUT/$name/$kernel.cpu.txt"; then
    echo "error: the CPU backend does not match the harness's own reference for" >&2
    echo "       $name / $kernel. Check the element type and the fill." >&2
    exit 1
  fi
}

# Compare the two backends' result files and fail on a difference.
compare_sides() {
  local name="$1" dtype="$2" count="$3" tolerance="$4" kernel="$5"
  local dir="$OUT/$name"
  local verdict=0
  "$dir/on_cpu" compare "$dtype" "$count" "$tolerance" \
    "$dir/$kernel.cpu.bin" "$dir/$kernel.arc.bin" | sed 's/^/    /' || verdict=$?
  if [ "$verdict" != 0 ]; then
    echo "error: the two backends disagree for $name / $kernel" >&2
    exit 1
  fi
}

# Run a whole program through the compiler's own driver on one backend:
# `run_whole_program <cpu|arc> <stdout> <stderr> <vxc arguments...>`.
#
# The status is vxc's, and the caller checks it. A compiler that failed, or a
# program that died, prints nothing, and two empty results compare equal -- so
# the failure has to be caught here rather than by the comparison.
run_whole_program() {
  local side="$1" out="$2" err="$3"
  shift 3
  local status=0
  if [ "$side" = cpu ]; then
    VX_DISPATCH_LIB="$OUT/libvx_x86_dispatch.so" \
      timeout 600 "$VXC" "$@" --run >"$out" 2>"$err" || status=$?
  else
    VX_DISPATCH_VERBOSE=1 timeout 600 "$VXC" "$@" --run \
      >"$out" 2>"$err" || status=$?
  fi
  return "$status"
}

# Keep the numbers a whole-program run printed, and require the expected
# number of them: `collect_numbers <raw> <out> <count> <what>`. A run that
# printed nothing has nothing to compare, so a short result is an error here
# and not a difference the comparison below could miss.
collect_numbers() {
  local raw="$1" out="$2" want="$3" what="$4"
  grep -E '^-?[0-9]+( +-?[0-9]+)* *$' "$raw" >"$out" || true
  local got
  got="$(wc -w <"$out")"
  if [ "$got" != "$want" ]; then
    echo "error: $what printed $got numbers, not $want" >&2
    echo "       so nothing was compared, or the whole program did not run" >&2
    sed 's/^/         /' "$out" >&2
    exit 1
  fi
}

echo "==> building the elementwise program"
build_program elementwise
# One element type per region, in the order elementwise.vx declares them. The
# position in this list is the region, so a type missing here moves every type
# after it onto its neighbour's kernel: with bool at index 10 the run drove the
# i4 region with one-byte bool descriptors, and both backends then matched an
# all-ones reference without the bool region ever running.
EW_DTYPES=(f32 f16 i8 u8 i16 u16 i32 u32 i64 u64 i4 u4 bool bf16)
ew_regions="$(wc -l <"$OUT/elementwise/order.txt")"
if [ "${#EW_DTYPES[@]}" != "$ew_regions" ]; then
  echo "error: elementwise.vx declares $ew_regions regions and this list names" >&2
  echo "       ${#EW_DTYPES[@]} element types, so some region is never run" >&2
  exit 1
fi
for i in "${!EW_DTYPES[@]}"; do
  kernel="$(kernel_at "$i" elementwise)"
  echo "==> elementwise / $kernel: ew ${EW_DTYPES[$i]} 32x32"
  dispatch_case cpu elementwise ew "${EW_DTYPES[$i]}" 32 32 1 20 "$kernel" 3
  require_cpu_reference elementwise "$kernel"
  dispatch_case arc elementwise ew "${EW_DTYPES[$i]}" 32 32 1 20 "$kernel" 3
  compare_sides elementwise "${EW_DTYPES[$i]}" 1024 0 "$kernel"
done

echo "==> the documented host fallback"
# The same payload, with the image's format entry changed so the XPU backend
# declines to load it. The library then runs the outlined kernel on the host,
# which is the fallback every backend has for what it cannot route. The result
# has to match the CPU backend's.
fallback_kernel="$(kernel_at 0 elementwise)"
VX_CONFORMANCE_HOST_FALLBACK=1 VX_CONFORMANCE_WARMUP=0 VX_DISPATCH_VERBOSE=1 \
  timeout 600 "$OUT/elementwise/on_arc" run ew f32 32 32 1 1 \
  "$OUT/elementwise/$fallback_kernel.payload" "$fallback_kernel" \
  "$OUT/elementwise/$fallback_kernel.arc.fallback.bin" \
  >"$OUT/elementwise/$fallback_kernel.arc.fallback.txt" 2>&1
grep -h "fallback:\|not launching" \
  "$OUT/elementwise/$fallback_kernel.arc.fallback.txt" | sed 's/^/    /'
if grep -q "ran from its own image" \
  "$OUT/elementwise/$fallback_kernel.arc.fallback.txt"; then
  echo "error: the device image was loaded anyway, so the fallback was not" >&2
  echo "       the path that produced this answer" >&2
  exit 1
fi
"$OUT/elementwise/on_cpu" compare f32 1024 0 \
  "$OUT/elementwise/$fallback_kernel.cpu.bin" \
  "$OUT/elementwise/$fallback_kernel.arc.fallback.bin" | sed 's/^/    /'

echo "==> building the reduction program"
build_program reduce
kernel="$(kernel_at 0 reduce)"
echo "==> reduce / $kernel: reduce f32 64x32"
dispatch_case cpu reduce reduce f32 64 32 1 20 "$kernel" 3
require_cpu_reference reduce "$kernel"
dispatch_case arc reduce reduce f32 64 32 1 20 "$kernel" 3
compare_sides reduce f32 64 0 "$kernel"

echo "==> building the transposing program"
build_program transpose
kernel="$(kernel_at 0 transpose)"
echo "==> transpose / $kernel: transpose f32 48x32"
dispatch_case cpu transpose transpose f32 48 32 1 20 "$kernel" 3
require_cpu_reference transpose "$kernel"
dispatch_case arc transpose transpose f32 48 32 1 20 "$kernel" 3
compare_sides transpose f32 1536 0 "$kernel"

echo "==> two libraries that both call their kernel vx_npu_kernel_0"
# reduce.vx and transpose.vx each hold one placed region, so each program names
# its kernel `vx_npu_kernel_0` and the two images are different kernels with the
# same parameter count. Dispatched in one process, a cache keyed by the name
# alone runs the first library's kernel for the second one's call, and the count
# check before the launch agrees because the counts are equal.
#
# The cache key names the library that holds a payload, so each payload has to
# be in a library for this to mean anything.
reduce_kernel="$(kernel_at 0 reduce)"
transpose_kernel="$(kernel_at 0 transpose)"
if [ "$reduce_kernel" != "$transpose_kernel" ]; then
  echo "error: reduce is $reduce_kernel and transpose is $transpose_kernel," >&2
  echo "       and this check needs them to share a name." >&2
  exit 1
fi
payload_library "$OUT/reduce/$reduce_kernel.payload" "$OUT/reduce/libpayload.so"
payload_library "$OUT/transpose/$transpose_kernel.payload" \
  "$OUT/transpose/libpayload.so"
if ! VX_DISPATCH_VERBOSE=1 timeout 600 "$OUT/reduce/on_arc" same_name f32 reduce 64 32 1 \
  "$OUT/reduce/libpayload.so" transpose 48 32 1 \
  "$OUT/transpose/libpayload.so" >"$OUT/same_name.txt" 2>&1; then
  grep -h "same name:\|  A\|  B\|result:" "$OUT/same_name.txt" | sed 's/^/    /' >&2
  echo "error: a kernel was served from the other library's cache" >&2
  exit 1
fi
grep -h "same name:\|  A:\|  B:\|result:\|footprint:" "$OUT/same_name.txt" |
  sed 's/^/    /'
if ! grep -q "result: equal (0 of 3 dispatches differ)" "$OUT/same_name.txt"; then
  echo "error: the second library's call did not run its own kernel" >&2
  exit 1
fi
# Both payloads ran from their own image, so a host copy did not stand in for
# one of them and make the comparison say nothing.
if [ "$(grep -c "ran from its own image" "$OUT/same_name.txt")" != 2 ]; then
  echo "error: one of the two payloads did not launch its own image" >&2
  grep -h "ran from its own image\|not launching" "$OUT/same_name.txt" >&2
  exit 1
fi
echo "    each library ran its own kernel, and the first one still does"

echo "==> a launch whose operands are the program's own memory"
# A memref argument can point anywhere, and the driver does not refuse a host
# address: the kernel reads memory the GPU does not know, the process dies of a
# page fault, and nothing says which launch did it. The backend checks every
# memref's data pointer before it launches, so this case has to be refused and
# has to run its host copy instead -- with the same answer as the CPU backend.
hp_kernel="$(kernel_at 0 elementwise)"
VX_CONFORMANCE_HOST_POINTER=1 VX_CONFORMANCE_WARMUP=0 VX_DISPATCH_VERBOSE=1 \
  timeout 600 "$OUT/elementwise/on_arc" run ew f32 32 32 1 1 \
  "$OUT/elementwise/$hp_kernel.payload" "$hp_kernel" \
  "$OUT/elementwise/$hp_kernel.arc.host_pointer.bin" \
  >"$OUT/elementwise/$hp_kernel.arc.host_pointer.txt" 2>&1
grep -h "host pointer:\|cannot reach\|against reference:" \
  "$OUT/elementwise/$hp_kernel.arc.host_pointer.txt" | sed 's/^/    /'
if ! grep -q "argument 0 is at an address the device cannot reach; not launching" \
  "$OUT/elementwise/$hp_kernel.arc.host_pointer.txt"; then
  echo "error: the launch at a host address was not refused. Either the check" >&2
  echo "       before a launch is gone, or it no longer names the argument." >&2
  exit 1
fi
if grep -q "ran from its own image" \
  "$OUT/elementwise/$hp_kernel.arc.host_pointer.txt"; then
  echo "error: the device image was launched at a host address anyway" >&2
  exit 1
fi
"$OUT/elementwise/on_cpu" compare f32 1024 0 \
  "$OUT/elementwise/$hp_kernel.cpu.bin" \
  "$OUT/elementwise/$hp_kernel.arc.host_pointer.bin" | sed 's/^/    /'

echo "==> eight threads dispatching at once, under ThreadSanitizer"
# The backend keeps one kernel handle and one command list for the whole
# process, so two threads that dispatch at once write the same arguments and
# append to the same list. Level Zero allows neither, and without the lock the
# result is a wrong answer or a crash rather than an error, so a plain
# assertion on it is a coin flip. ThreadSanitizer is what turns the missing lock
# into a report that names the map, so the library and this harness are built
# again with it.
#
# The build mirrors build.rs's XPU command line, which is the only other place
# these flags are written down.
tsan_dir="$OUT/tsan"
mkdir -p "$tsan_dir"
tsan_cxx="${XPU_CXX:-/opt/intel/oneapi/compiler/latest/bin/icpx}"
if [ ! -x "$tsan_cxx" ]; then
  echo "error: no $tsan_cxx, so the lock cannot be checked" >&2
  exit 1
fi
tsan_compiler_dir="$(dirname "$(dirname "$tsan_cxx")")"
tsan_mkl_dir="/opt/intel/oneapi/mkl/latest"
"$tsan_cxx" -shared -fPIC -O2 -g -fsanitize=thread \
  "$ROOT/runtime/xpu_dispatch.cpp" -lffi \
  -o "$tsan_dir/libvx_xpu_dispatch_tsan.so" -fsycl -lze_loader \
  -I"$tsan_compiler_dir/include" -I"$tsan_mkl_dir/include" -I"$ROOT/include" \
  -I"$ROOT/runtime" -L"$tsan_compiler_dir/lib" -L"$tsan_mkl_dir/lib" \
  -Wl,-rpath,"$tsan_compiler_dir/lib" -Wl,-rpath,"$tsan_mkl_dir/lib" \
  -lmkl_sycl_blas -lmkl_intel_ilp64 -lmkl_sequential -lmkl_core -lsycl \
  -lOpenCL -lpthread -lm -ldl
"${CXX:-g++}" -std=c++17 -O1 -g -fsanitize=thread -rdynamic \
  -I"$HERE" -I"$ROOT/include" "$HERE/vx_xpu_conformance.cpp" \
  "$OUT/elementwise/kernels.o" -lffi -ldl \
  -L"$(dirname "$STD_CORE")" -Wl,-rpath,"$(dirname "$STD_CORE")" \
  -lvx_std_core -L"$tsan_dir" -lvx_xpu_dispatch_tsan \
  -Wl,-rpath,"$tsan_dir" -lze_loader -o "$OUT/elementwise/on_arc_tsan"
# Two of ThreadSanitizer's reports are not about this library, and the run is
# not allowed to fail on them:
#
#   detect_deadlocks=0        the Level Zero driver takes its own locks, and
#                             one of them is read as this library's, so the
#                             reported lock order cannot happen: the second
#                             stack is inside the driver and names no frame of
#                             ours.
#   exitcode=0                the driver delivers signals, and a `malloc` this
#                             library makes afterwards is reported as
#                             "signal-unsafe call inside of a signal". That is
#                             a warning about the state a signal left behind,
#                             not a race.
#
# What is asserted is a data race or a lock order that involves this library,
# which is the shape the missing lock takes.
tsan_kernel="$(kernel_at 0 elementwise)"
tsan_log="$OUT/elementwise.threads.tsan.txt"
tsan_status=0
VX_CONFORMANCE_THREADS=8 VX_CONFORMANCE_WARMUP=0 VX_DISPATCH_VERBOSE=1 \
  TSAN_OPTIONS="detect_deadlocks=0:exitcode=0" timeout 900 \
  "$OUT/elementwise/on_arc_tsan" run ew f32 32 32 1 20 \
  "$OUT/elementwise/$tsan_kernel.payload" "$tsan_kernel" \
  "$OUT/elementwise/$tsan_kernel.threads.bin" >"$tsan_log" 2>&1 || tsan_status=$?
grep -h "threads:\|against reference:\|result:\|ran from its own image" \
  "$tsan_log" | sed 's/^/    /'
if grep -qE "WARNING: ThreadSanitizer: (data race|lock-order-inversion)" \
  "$tsan_log"; then
  grep -A 6 "WARNING: ThreadSanitizer" "$tsan_log" | head -20 >&2
  echo "error: ThreadSanitizer reported a data race, so the launch is not" >&2
  echo "       serialised. The report above names where." >&2
  exit 1
fi
if [ "$tsan_status" != 0 ]; then
  tail -20 "$tsan_log" >&2
  echo "error: the threaded run failed with status $tsan_status" >&2
  exit 1
fi
if ! grep -q "threads: 8 threads, 20 dispatches each, all returned" "$tsan_log"; then
  echo "error: the threaded run did not dispatch from eight threads" >&2
  exit 1
fi
if ! grep -q "result: equal (0 of 8 threads differ)" "$tsan_log"; then
  echo "error: a thread's answer was not the reference's" >&2
  exit 1
fi
if ! grep -q "ran from its own image" "$tsan_log"; then
  echo "error: no thread launched the image, so this says nothing about the" >&2
  echo "       lock around a launch" >&2
  exit 1
fi
echo "    no data race, and all eight threads' answers are the reference's"

echo "==> building the 1024x1024 matrix multiply"
build_program matmul
kernel="$(kernel_at 0 matmul)"
echo "==> matmul / $kernel: matmul f32 1024x1024x1024"
# One CPU dispatch: the reference GEMM runs at about 0.4 GFLOP/s, so a timing
# loop over it costs minutes for a number one run already gives.
dispatch_case cpu matmul matmul f32 1024 1024 1024 1 "$kernel" 0
dispatch_case arc matmul matmul f32 1024 1024 1024 20 "$kernel" 3
compare_sides matmul f32 $((1024 * 1024)) 1e-4 "$kernel"

echo "==> building the 8192x8192 matrix multiply"
build_program matmul_big
kernel="$(kernel_at 0 matmul_big)"
echo "==> matmul_big / $kernel: matmul f32 8192x8192x8192 (Arc only)"
# The CPU backend's reference GEMM would need about 47 minutes at this size, so
# only the Arc is run here; the CPU half of the comparison is the 1024 case.
dispatch_case arc matmul_big matmul f32 8192 8192 8192 5 "$kernel" 2

echo "==> a matmul that allocates its result, through --legacy-codegen"
# `c = a @ b` over run-time extents allocates the result inside the kernel, so
# the payload says `outkind=slot` and the library allocates the result and
# publishes a descriptor naming it. The program then frees that result at
# cleanup with libc `free`, because the result is the storage of a local
# tensor. So the published allocation has to be memory libc can release, not
# shared USM: `free` on shared USM reads correctly and then kills the program
# with "free(): invalid size", which is why this case checks the exit status
# and not only the numbers.
#
# Only `--legacy-codegen` emits `outkind=slot`. The default pipeline lowers
# this shape itself and has no outlined kernel to label, so a run without the
# flag would never reach the code this case is about.
SLOT_EXPECTED="30 42 81 "
slot_cpu_status=0
run_whole_program cpu "$OUT/slot_matmul.cpu.raw" \
  "$OUT/slot_matmul.cpu.run.txt" --legacy-codegen \
  "$PROGRAMS/slot_matmul.vx" || slot_cpu_status=$?
if [ "$slot_cpu_status" != 0 ]; then
  echo "error: the CPU run of the slot matmul exited $slot_cpu_status" >&2
  sed 's/^/         /' "$OUT/slot_matmul.cpu.run.txt" >&2
  exit 1
fi
slot_arc_status=0
run_whole_program arc "$OUT/slot_matmul.arc.raw" \
  "$OUT/slot_matmul.arc.run.txt" --legacy-codegen \
  "$PROGRAMS/slot_matmul.vx" || slot_arc_status=$?
if [ "$slot_arc_status" != 0 ]; then
  echo "error: the Arc run of the slot matmul exited $slot_arc_status" >&2
  echo "       a run that printed the answer and then died is a free of memory" >&2
  echo "       the program's allocator did not make" >&2
  sed 's/^/         /' "$OUT/slot_matmul.arc.run.txt" >&2
  exit 1
fi
collect_numbers "$OUT/slot_matmul.cpu.raw" "$OUT/slot_matmul.cpu.out" 3 \
  "the CPU slot matmul"
collect_numbers "$OUT/slot_matmul.arc.raw" "$OUT/slot_matmul.arc.out" 3 \
  "the Arc slot matmul"
slot_cpu_answer="$(tr -s ' \n' ' ' <"$OUT/slot_matmul.cpu.out")"
slot_arc_answer="$(tr -s ' \n' ' ' <"$OUT/slot_matmul.arc.out")"
if [ "$slot_cpu_answer" != "$SLOT_EXPECTED" ] || \
  [ "$slot_arc_answer" != "$SLOT_EXPECTED" ]; then
  echo "error: the slot matmul printed '${slot_arc_answer}' on the Arc and" >&2
  echo "       '${slot_cpu_answer}' on the CPU, not '$SLOT_EXPECTED'" >&2
  exit 1
fi
# The answer alone does not say which code produced it: a host copy of the
# outlined kernel gives the same numbers. Only the slot plan reaches the
# library's own allocation, so the run has to say it took that path.
if ! grep -q "GEMM 2x3x3 f32 -> slot" "$OUT/slot_matmul.arc.run.txt"; then
  echo "error: the Arc run did not route the matmul as a slot plan, so this" >&2
  echo "       case did not exercise the publication it is about" >&2
  grep -h "Vx XPU" "$OUT/slot_matmul.arc.run.txt" | sed 's/^/         /' >&2
  exit 1
fi
grep -h "GEMM 2x3x3 f32 -> slot" "$OUT/slot_matmul.arc.run.txt" |
  sed 's/^/    /'
echo "    arc: $slot_arc_answer(freed at exit, status 0)"
echo "    cpu: $slot_cpu_answer(the same numbers)"

# The whole program, through the compiler's own driver on both backends, which
# prints one sum per declared type. Every type rides through the ABI above too,
# so this is a second, independent way to see the same fourteen regions: a
# region added to the program without a case in the list above still has to
# produce the same number here.
echo "==> the whole program on both backends, one sum per declared type"
jit_cpu_status=0
run_whole_program cpu "$OUT/elementwise.cpu.raw" \
  "$OUT/elementwise.cpu.run.txt" "$PROGRAMS/elementwise.vx" || jit_cpu_status=$?
if [ "$jit_cpu_status" != 0 ]; then
  echo "error: vxc failed on the CPU backend for the whole elementwise program" >&2
  tail -10 "$OUT/elementwise.cpu.run.txt" >&2
  exit 1
fi
jit_arc_status=0
run_whole_program arc "$OUT/elementwise.arc.raw" \
  "$OUT/elementwise.arc.run.txt" "$PROGRAMS/elementwise.vx" || jit_arc_status=$?
if [ "$jit_arc_status" != 0 ]; then
  echo "error: vxc failed on the Arc for the whole elementwise program" >&2
  tail -10 "$OUT/elementwise.arc.run.txt" >&2
  exit 1
fi
collect_numbers "$OUT/elementwise.cpu.raw" "$OUT/elementwise.cpu.out" \
  "$ew_regions" "the CPU whole-program run"
collect_numbers "$OUT/elementwise.arc.raw" "$OUT/elementwise.arc.out" \
  "$ew_regions" "the Arc whole-program run"
images_run="$(grep -c "ran from its own image" "$OUT/elementwise.arc.run.txt" ||
  true)"
if [ "$images_run" != "$ew_regions" ]; then
  echo "error: $images_run of $ew_regions regions ran from the Arc's own image" >&2
  echo "       so the rest answered from the host copy, and their numbers say" >&2
  echo "       nothing about the device" >&2
  exit 1
fi
echo "    arc  images run: $images_run of $ew_regions"
echo "    cpu: $(cat "$OUT/elementwise.cpu.out")"
echo "    arc: $(cat "$OUT/elementwise.arc.out")"
if ! diff -q "$OUT/elementwise.cpu.out" "$OUT/elementwise.arc.out" >/dev/null; then
  echo "error: the whole-program runs disagree between the two backends" >&2
  diff -u "$OUT/elementwise.cpu.out" "$OUT/elementwise.arc.out" >&2
  exit 1
fi
echo "    the two whole-program runs agree on all $(wc -w <"$OUT/elementwise.cpu.out") element types"

echo "==> sabotage 1: one input element changed on the Arc side"
sab_kernel="$(kernel_at 0 elementwise)"
VX_CONFORMANCE_PERTURB=1 VX_CONFORMANCE_WARMUP=0 VX_DISPATCH_VERBOSE=1 \
  timeout 600 "$OUT/elementwise/on_arc" run ew f32 32 32 1 1 \
  "$OUT/elementwise/$sab_kernel.payload" "$sab_kernel" \
  "$OUT/elementwise/$sab_kernel.arc.perturbed.bin" \
  >"$OUT/elementwise/$sab_kernel.arc.perturbed.txt" 2>&1
grep -h "sabotage:" "$OUT/elementwise/$sab_kernel.arc.perturbed.txt" |
  sed 's/^/    /' || true
if "$OUT/elementwise/on_cpu" compare f32 1024 0 \
  "$OUT/elementwise/$sab_kernel.cpu.bin" \
  "$OUT/elementwise/$sab_kernel.arc.perturbed.bin"; then
  echo "error: the comparison passed with a perturbed input; it cannot fail" >&2
  exit 1
fi
echo "    the comparison failed as it should: the changed element was noticed"

echo "==> sabotage 2: a tolerance too loose to notice the change"
if ! "$OUT/elementwise/on_cpu" compare f32 1024 1e9 \
  "$OUT/elementwise/$sab_kernel.cpu.bin" \
  "$OUT/elementwise/$sab_kernel.arc.perturbed.bin"; then
  echo "error: even a huge tolerance reported a difference; the tolerance is" >&2
  echo "       not what the verdict rests on, so sabotage 2 proves nothing" >&2
  exit 1
fi
echo "    a tolerance of 1e9 hides the change, so the tolerance decides"

echo "==> report 3: the matmul tolerance is what the verdict rests on"
# This prints which tolerance carries the verdict and fails nothing: either
# answer is a fact about the size, not a fault.
mat_kernel="$(kernel_at 0 matmul)"
if "$OUT/matmul/on_cpu" compare f32 1048576 0 \
  "$OUT/matmul/$mat_kernel.cpu.bin" "$OUT/matmul/$mat_kernel.arc.bin"; then
  echo "    the two matmul results are equal bit for bit, so no tolerance was"
  echo "    needed: the stated 1e-4 is not doing any work at this size"
else
  echo "    the results differ at tolerance 0 and pass at 1e-4, so 1e-4 is"
  echo "    load-bearing rather than a rubber stamp"
fi

echo "==> sabotage 4: a region paired with the wrong element type"
# The second region of elementwise.vx is the f16 one. Running it with f32
# descriptors must not match the reference: this is the guard that stops a
# mismatched pairing from being read as a backend disagreement.
wrong_kernel="$(kernel_at 1 elementwise)"
if VX_CONFORMANCE_WARMUP=0 timeout 600 "$OUT/elementwise/on_cpu" run ew f32 \
  32 32 1 1 "$OUT/elementwise/$wrong_kernel.payload" "$wrong_kernel" \
  "$OUT/elementwise/$wrong_kernel.paired-wrong.bin" 2>&1 \
  | grep -q "against reference: 0 of"; then
  echo "error: the second region matched the f32 reference, so the guard that" >&2
  echo "       pairs a region with its element type cannot fail" >&2
  exit 1
fi
echo "    the second region with f32 descriptors does not match, as it must not"

echo "==> sabotage 5: the whole-program comparison notices a changed line"
# The last number is a type's sum, and which type is last depends on the machine
# model's own list, so the whole line is read rather than a literal matched.
awk '{$NF = $NF + 1; print}' "$OUT/elementwise.cpu.out" \
  >"$OUT/elementwise.tampered.out"
if diff -q "$OUT/elementwise.cpu.out" "$OUT/elementwise.tampered.out" \
  >/dev/null; then
  echo "error: the whole-program comparison called a changed line equal" >&2
  exit 1
fi
echo "    a changed final number makes the comparison fail, as it must"

echo "==> sabotage 6: a region paired with its neighbour's element type"
# bool is region 12 and i4 is region 10, and both hold one value per byte, so a
# list that put these two the wrong way round would drive the bool region for
# i4. The bool kernel computes 1 everywhere, and the i4 reference is 1, 3, 5
# and 7, so the two must differ.
bool_kernel="$(kernel_at 12 elementwise)"
if VX_CONFORMANCE_WARMUP=0 timeout 600 "$OUT/elementwise/on_cpu" run ew i4 \
  32 32 1 1 "$OUT/elementwise/$bool_kernel.payload" "$bool_kernel" \
  "$OUT/elementwise/$bool_kernel.paired-i4.bin" 2>&1 \
  | grep -q "against reference: 0 of"; then
  echo "error: the bool region matched the i4 reference, so a region index that" >&2
  echo "       moved by two would go unnoticed" >&2
  exit 1
fi
echo "    the bool region with i4 descriptors does not match, as it must not"

echo "==> refusals: programs the device cannot run, by the compiler's own words"
# These are the cases where the right answer is a refusal rather than a number.
# Each is compiled and the compiler's message is checked, so a build that
# quietly accepted the program would fail the run.
refuse() {
  local name="$1" expect="$2"
  local err="$OUT/refuse.$name.txt"
  if timeout 600 "$VXC" --machine "$ROOT/fleet/arc-a770.vx" --host default \
    "$PROGRAMS/refusals/$name.vx" --emit-llvm >/dev/null 2>"$err"; then
    echo "error: $name was accepted; the refusal this case exists for is gone" >&2
    exit 1
  fi
  if ! grep -q "$expect" "$err"; then
    echo "error: $name was refused, but not for the reason this case names" >&2
    head -6 "$err" >&2
    exit 1
  fi
  echo "    $name refused by name:"
  head -1 "$err" | sed 's/^/      /'
}
refuse f64_on_the_arc "E6026"

# The other half of the declared-space case below. The space the machine file
# itself names has to reach the card: the program declares nothing and reads
# `Memory::HBM` and `Topology::Device` from fleet/arc-a770.vx through
# `--machine`. The ids are hashes, so the transfer is only device memory if
# `Topology Device { memory: Memory::HBM }` sent the pair (fnv("HBM"), 1000) and
# the library maps the hash to the SPIR-V band. The staged topology id, the
# `vx.local_devices` pair and the image launch are all named, so a spelling that
# silently lands on the host cannot pass.
echo "==> the machine file's own space reaches the card"
machine_spelling="$PROGRAMS/the_machine_files_hbm_is_the_cards_memory.vx"
machine_spelling_mlir="$OUT/machine_spelling.mlir"
if ! "$VXC" --machine "$ROOT/fleet/arc-a770.vx" --host default \
  "$machine_spelling" --emit-mlir 2>/dev/null >"$machine_spelling_mlir"; then
  echo "error: the machine-file conformance program did not compile" >&2
  exit 1
fi
machine_spelling_status=0
VX_DISPATCH_VERBOSE=1 timeout 600 "$VXC" \
  --machine "$ROOT/fleet/arc-a770.vx" --host default "$machine_spelling" --run \
  >"$OUT/machine_spelling.out" 2>"$OUT/machine_spelling.err" ||
  machine_spelling_status=$?
if [ "$machine_spelling_status" != 0 ]; then
  echo "error: the machine-file run failed" >&2
  tail -8 "$OUT/machine_spelling.err" >&2
  exit 1
fi
machine_spelling_id="$(awk '
  match($0, /staged [0-9]+ bytes on topology [0-9]+/) {
    id = substr($0, RSTART, RLENGTH)
    sub(/.*topology /, "", id)
    print id
    exit
  }' "$OUT/machine_spelling.err")"
if [ -z "$machine_spelling_id" ] || [ "$machine_spelling_id" = 1000 ]; then
  echo "error: the transfer was not staged on a declared topology id;" >&2
  echo "       got '${machine_spelling_id:-none}'" >&2
  head -8 "$OUT/machine_spelling.err" >&2
  exit 1
fi
if ! grep -q "vx.local_devices = array<i32: .*$machine_spelling_id, 1000" \
  "$machine_spelling_mlir"; then
  echo "error: the staged topology $machine_spelling_id has no alias to the" >&2
  echo "       SPIR-V device in vx.local_devices, so this says nothing" >&2
  echo "       about the machine file's spelling" >&2
  grep -h "vx.local_devices" "$machine_spelling_mlir" >&2
  exit 1
fi
if ! grep -q "ran from its own image" "$OUT/machine_spelling.err"; then
  echo "error: the region on the machine file's topology did not run from its" >&2
  echo "       own image" >&2
  tail -8 "$OUT/machine_spelling.err" >&2
  exit 1
fi
machine_spelling_answer="$(tail -n 1 "$OUT/machine_spelling.out")"
if [ "$machine_spelling_answer" != 4 ]; then
  echo "error: the region printed '$machine_spelling_answer', not 4" >&2
  exit 1
fi
grep -h "staged .* on topology $machine_spelling_id\|ran from its own image" \
  "$OUT/machine_spelling.err" | sed 's/^/    /'
echo "    topology $machine_spelling_id is aliased to the SPIR-V device 1000,"
echo "    and the region ran on the card"

# A tensor transferred into a declared space that is not the topology's
# `memory:`. The compiler sends no alias for it, the runtime has only a hash,
# and the space is `managed: explicit`, so host memory cannot stand in for it.
# The backend must refuse and name the space: before it did, the run printed the
# host fallback's numbers and looked successful. 1855308478 is the id
# src/arch.rs gives `fnv("HBM")`, which is the number the message has to name.
echo "==> a transfer into a declared space this backend cannot place"
declared_space_id=1855308478
declared_stdout="$OUT/declared_space.out"
declared_stderr="$OUT/declared_space.err"
declared_status=0
VX_DISPATCH_VERBOSE=1 timeout 600 "$VXC" \
  "$PROGRAMS/a_declared_space_the_backend_cannot_place.vx" --run \
  >"$declared_stdout" 2>"$declared_stderr" || declared_status=$?
if [ "$declared_status" = 0 ]; then
  echo "error: a transfer into a declared space the backend cannot place" >&2
  echo "       answered with memory instead of refusing. The run printed:" >&2
  sed 's/^/         /' "$declared_stdout" >&2
  echo "       those are the host fallback's numbers." >&2
  exit 1
fi
grep -h "asks for memory space\|Make the space the topology's" "$declared_stderr" |
  sed 's/^/    /'
if ! grep -q "asks for memory space $declared_space_id" "$declared_stderr"; then
  echo "error: the refusal does not name the space id $declared_space_id," >&2
  echo "       so a reader cannot tell which memory was refused" >&2
  head -8 "$declared_stderr" >&2
  exit 1
fi
if ! grep -q "managed: explicit" "$declared_stderr" ||
  ! grep -q "Make the space the topology's \`memory:\`" "$declared_stderr"; then
  echo "error: the refusal does not say why host memory is wrong, or does not" >&2
  echo "       say to make the space the topology's memory" >&2
  head -8 "$declared_stderr" >&2
  exit 1
fi
echo "    refused by name, and the program printed no numbers"

# An elementwise loop on the machine file's own topology, whose memory the host
# cannot read. The compiler used to refuse it -- only a matmul got a device
# kernel -- and now emits an image for it, so the check is that it runs on the
# card and prints the same number the CPU backend prints.
echo "==> a loop region on the Arc's own topology, through the machine file"
machine_cpu_status=0
run_whole_program cpu "$OUT/elementwise_on_the_arc.cpu.raw" \
  "$OUT/elementwise_on_the_arc.cpu.run.txt" --machine "$ROOT/fleet/arc-a770.vx" \
  --host default "$PROGRAMS/elementwise_on_the_arc.vx" || machine_cpu_status=$?
if [ "$machine_cpu_status" != 0 ]; then
  echo "error: vxc failed on the CPU backend for the machine-file program" >&2
  tail -10 "$OUT/elementwise_on_the_arc.cpu.run.txt" >&2
  exit 1
fi
machine_arc_status=0
run_whole_program arc "$OUT/elementwise_on_the_arc.arc.raw" \
  "$OUT/elementwise_on_the_arc.arc.run.txt" --machine "$ROOT/fleet/arc-a770.vx" \
  --host default "$PROGRAMS/elementwise_on_the_arc.vx" || machine_arc_status=$?
if [ "$machine_arc_status" != 0 ]; then
  echo "error: vxc failed on the Arc for the machine-file program" >&2
  tail -10 "$OUT/elementwise_on_the_arc.arc.run.txt" >&2
  exit 1
fi
collect_numbers "$OUT/elementwise_on_the_arc.cpu.raw" \
  "$OUT/elementwise_on_the_arc.cpu.out" 1 "the CPU machine-file run"
collect_numbers "$OUT/elementwise_on_the_arc.arc.raw" \
  "$OUT/elementwise_on_the_arc.arc.out" 1 "the Arc machine-file run"
grep -h "ran from its own image" "$OUT/elementwise_on_the_arc.arc.run.txt" |
  sed 's/^/    arc  /'
if ! grep -q "ran from its own image" "$OUT/elementwise_on_the_arc.arc.run.txt"; then
  echo "error: the Arc run did not load a device image, so this says nothing" >&2
  echo "       about the device path" >&2
  exit 1
fi
echo "    cpu: $(cat "$OUT/elementwise_on_the_arc.cpu.out")"
echo "    arc: $(cat "$OUT/elementwise_on_the_arc.arc.out")"
if ! diff -q "$OUT/elementwise_on_the_arc.cpu.out" \
  "$OUT/elementwise_on_the_arc.arc.out" >/dev/null; then
  echo "error: the two backends disagree on the machine-file program" >&2
  exit 1
fi
echo "    both backends print the same number"

# A kernel with an `assert` takes one more parameter than the dispatch carries:
# a pointer to a 4-byte integer that a failed assert sets. The payload says
# `assert_flag=1`, and the library has to count that parameter, pass the flag
# and read it after the wait. Without the count, every kernel with an assert
# aborts on the check that the image and the arguments agree.
echo "==> a region with an assert that holds"
assert_cpu_status=0
run_whole_program cpu "$OUT/an_assert_that_passes.cpu.raw" \
  "$OUT/an_assert_that_passes.cpu.run.txt" \
  --machine "$ROOT/fleet/arc-a770.vx" --host default \
  "$PROGRAMS/an_assert_that_passes.vx" || assert_cpu_status=$?
if [ "$assert_cpu_status" != 0 ]; then
  echo "error: vxc failed on the CPU backend for the assert program" >&2
  tail -10 "$OUT/an_assert_that_passes.cpu.run.txt" >&2
  exit 1
fi
assert_arc_status=0
run_whole_program arc "$OUT/an_assert_that_passes.arc.raw" \
  "$OUT/an_assert_that_passes.arc.run.txt" \
  --machine "$ROOT/fleet/arc-a770.vx" --host default \
  "$PROGRAMS/an_assert_that_passes.vx" || assert_arc_status=$?
if [ "$assert_arc_status" != 0 ]; then
  echo "error: vxc failed on the Arc for the assert program" >&2
  tail -10 "$OUT/an_assert_that_passes.arc.run.txt" >&2
  exit 1
fi
collect_numbers "$OUT/an_assert_that_passes.cpu.raw" \
  "$OUT/an_assert_that_passes.cpu.out" 3 "the CPU assert run"
collect_numbers "$OUT/an_assert_that_passes.arc.raw" \
  "$OUT/an_assert_that_passes.arc.out" 3 "the Arc assert run"
if ! grep -q "ran from its own image" "$OUT/an_assert_that_passes.arc.run.txt"; then
  echo "error: the Arc run of the assert program did not load a device image," >&2
  echo "       so nothing here went through the flag" >&2
  exit 1
fi
echo "    cpu: $(cat "$OUT/an_assert_that_passes.cpu.out")"
echo "    arc: $(cat "$OUT/an_assert_that_passes.arc.out")"
if ! diff -q "$OUT/an_assert_that_passes.cpu.out" \
  "$OUT/an_assert_that_passes.arc.out" >/dev/null; then
  echo "error: the two backends disagree on the assert program" >&2
  exit 1
fi

# The same region with one negative input. The assert fails inside the kernel,
# so the device cannot stop it: the message comes from the device's printf and
# the library stops the program after the wait. A run that continued would
# print the number and exit 0, which is what a library without the flag does.
echo "==> a region with an assert that fails"
assert_fail_arc_status=0
run_whole_program arc "$OUT/an_assert_that_fails.arc.raw" \
  "$OUT/an_assert_that_fails.arc.run.txt" \
  --machine "$ROOT/fleet/arc-a770.vx" --host default \
  "$PROGRAMS/an_assert_that_fails.vx" || assert_fail_arc_status=$?
if [ "$assert_fail_arc_status" = 0 ]; then
  echo "error: a region whose assert failed ran to the end on the Arc" >&2
  echo "       and printed: $(cat "$OUT/an_assert_that_fails.arc.raw")" >&2
  exit 1
fi
if ! cat "$OUT/an_assert_that_fails.arc.raw" \
  "$OUT/an_assert_that_fails.arc.run.txt" | grep -q "a negative input"; then
  echo "error: the failed assert's message was not printed" >&2
  tail -10 "$OUT/an_assert_that_fails.arc.run.txt" >&2
  exit 1
fi
if ! grep -q "an assert failed in" "$OUT/an_assert_that_fails.arc.run.txt"; then
  echo "error: the run stopped without saying that an assert failed," >&2
  echo "       so the message could have come from anywhere" >&2
  tail -10 "$OUT/an_assert_that_fails.arc.run.txt" >&2
  exit 1
fi
grep -h "a negative input\|an assert failed in" \
  "$OUT/an_assert_that_fails.arc.raw" \
  "$OUT/an_assert_that_fails.arc.run.txt" | sed 's/^/    /'
if grep -qE '^-?[0-9]+( +-?[0-9]+)* *$' "$OUT/an_assert_that_fails.arc.raw"; then
  echo "error: the failed assert printed a result anyway" >&2
  sed 's/^/         /' "$OUT/an_assert_that_fails.arc.raw" >&2
  exit 1
fi
echo "    stopped with the assert's own message, and printed no numbers"

echo "==> the card after the run"
clinfo -l 2>/dev/null | grep "Arc" | sed 's/^/    /'
exec 9>&-
if flock -n "${TMPDIR:-/tmp}/vx-gpu.lock" -c true 2>/dev/null; then
  echo "    nothing is holding ${TMPDIR:-/tmp}/vx-gpu.lock"
else
  echo "    warning: something still holds ${TMPDIR:-/tmp}/vx-gpu.lock" >&2
fi

echo "==> done"
