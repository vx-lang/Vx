# GPU backends

*What a device backend is in Vx, which ones exist, and how a new one gets in.*

This is for contributors who want to support a new device, and for users
who want to know what runs where. Related:
[`adding_a_topology.md`](adding_a_topology.md) (declaring the hardware),
[`spawn_on.md`](spawn_on.md) (the execution model),
[`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md) (building and testing).

______________________________________________________________________

## What a backend is

A backend is three pieces. The NVIDIA backend is the worked example for each.

1. **A machine file.** The hardware is declared in a `.vx` file: its memory
   spaces and their capacities, the transfer edges between them, the `arch:`
   it executes, and `dtypes:` — the element types it supports. No compiler
   change is needed for this part; see [`adding_a_topology.md`](adding_a_topology.md)
   and the examples in [`fleet/`](../fleet/).
1. **A device image compiler.** `spawn on(Topology::X) { ... }` is outlined
   into a kernel, and eligible kernels are cloned into a standard MLIR
   `gpu.module`, which no vendor owns. From there, `deviceImageOf()` in
   `src/dialect/VxLowering.cpp` runs the NVVM passes and produces PTX. A new
   backend adds a sibling of that function producing its own image format
   (for example SPIR-V; see "SYCL and Level Zero" below for the route).
1. **A runtime dispatch library.** Compiled programs call a small C interface
   (`include/vx_hardware_runtime.h`): allocate and copy in, launch a kernel,
   wait, copy out, free. `runtime/cuda_dispatch.cpp` is the CUDA
   implementation; a new backend adds its own file next to it and an arm in
   `build.rs`. The argument marshalling in `runtime/vx_kernel_launch.h` is
   vendor-free, unit-tested on the host, and meant to be reused.

## What a backend does not do

The language, the type checker, and the placement rules (`transfer`, memory
spaces, capacity checks) are the same for every backend. Two settled
decisions:

- **Matmul goes to a vendor library** (cuBLAS on NVIDIA, oneMKL on Intel). A
  hand-tiled GEMM loses to the vendor one, so generated kernels are for
  everything else.
- **A device limitation is a compile error, never a silent change.** A device
  that lacks f64 declares `dtypes:` without it, and placing an f64 tensor
  there is error E6026 before anything runs (`fleet/m4-uma.vx` already does
  this for a GPU without f64). We do not demote f64 to f32 behind the
  programmer's back.

## Status

| Target | Route | Status |
|---|---|---|
| CPU (x86-64, arm64) | native, through LLVM | working; x86-64 tested in CI, arm64 built for release but not tested |
| NVIDIA | `gpu` dialect → NVVM → PTX; cuBLAS for matmul | working for placed kernels; completion tracked in #251 |
| Apple GPU | `gpu` dialect → structured `scf` → Metal Shading Language, compiled by Metal at run time | working for placed kernels on `fleet/m4-uma.vx`; see "The Apple GPU" below |
| Apple GPU / ANE, matmul | library routing (MPS, CoreML) | working for the routed patterns |
| Intel XPU | kernel SPIR-V loaded through Level Zero, and oneMKL on a SYCL queue for matmul | working for placed kernels on `fleet/arc-a770.vx`, the first community backend. The SPIR-V images also run on a CPU through PoCL. Tracked in #1374 |
| Vulkan | shader SPIR-V | later: the shader model fights a language with raw pointers, and there is no vendor BLAS — see below |
| AMD | ROCDL | machine file exists (`fleet/mi300x.vx`); no backend yet. Likely the cheapest backend after the shared work — ROCDL sits close to the NVVM path, hipBLASLt parallels cuBLAS — and a maintainer priority when hardware access appears |
| TPU | — | not planned: there is no native route, since the vendor compiler stack is closed. Emitting StableHLO for a PJRT plugin is a public route, but a different kind of backend than the three pieces above |

A "working" row is true of a build made for that target: `build.rs` builds
one dispatch library (shared-work item 6), so a compiler built with CUDA
cannot run programs on an Apple GPU, and one built on a Mac cannot run them
on an NVIDIA GPU.

**The Apple GPU.** A kernel placed on a topology with `arch: applegpu` is
written as Metal Shading Language (MSL). `src/dialect/MetalImage.cpp` inlines
the functions that the kernel calls, turns its stack slots of numbers into
values, lifts its branches to `scf.while` and `scf.if`, and prints MSL. The
payload carries the text with `format=msl`, and `runtime/metal_dispatch.mm`
compiles it with Metal's safe math, so a kernel gives the same bits as its CPU
copy. `--emit-msl` writes the MSL and the same manifest as `--emit-ptx`.

- Each tensor is one buffer over the pages that it touches, made with no copy.
  Its sizes and strides go in a buffer of 32-bit words, so `index` is 32 bits,
  and the runtime refuses a tensor of 2^31 elements or more.
- A transfer to GPU memory gets pages with one buffer for their whole life. A
  Metal residency set keeps those buffers resident, so a command buffer does
  not make them resident again.
- A transfer to GPU memory of a view of a read-only, shared mapping of a file
  makes no copy, when the view starts on a page. The runtime makes one private
  mapping of the file, and gives the tensor its pages of it. So a model can map
  its weight file, and the GPU reads the weights from the file cache. A write
  to the tensor copies only the page that it changes, and the file keeps its
  bytes. `tests/optimizations/pass/apple_gpu_reads_a_mapped_file_with_no_copy.vx`
  shows the steps.
- `VX_METAL=0`, or `vx_metal_set_enabled(0)` on one thread, runs the CPU copy
  of each kernel on the same memory instead.
- The GPU flushes a subnormal `f32` to 0, and the CPU copy does too, so the two
  give the same bits. The CPU copy sets FPCR.FZ on arm64, and FTZ and DAZ on
  x86-64, while it runs.
- The launches of each thread share one command buffer, and the GPU runs them at a wait. The
  runtime waits before the CPU reads or frees memory that a kernel can use, and before a launch
  that runs on the CPU. It waits only for the kernels that write memory the CPU reads, or that
  use memory the CPU writes. A `pub fn` of a library waits before it returns to C, for the
  kernels of its thread and for the kernels that write its tensor parameters. A call to a C
  function with a pointer into GPU memory waits for every kernel, because the pointer gives no
  size. `VX_METAL_SYNC=1`
  waits after each launch, so a GPU fault names its kernel. `VX_DISPATCH_VERBOSE=1` prints each launch, and
  at each wait the number of kernels and their time on the GPU.
- Metal cannot stop a kernel. So a failed `assert` in a kernel stores the number of the assert in
  a buffer, and the thread ends. The wait that finishes the launch prints the assert's message and
  stops the program, as a failed assert on NVIDIA stops it at the next wait.
- The element atomics of `core::sync::atomic` work on `i32` and `u32` tensors in device and
  shared memory, with the order `Relaxed`. Metal atomics take only `memory_order_relaxed`. So a
  fence follows each atomic that reads, because Vx makes each `Relaxed` read an `Acquire` read
  (`docs/lang/semantics.md`, section 2.5). MSL has only a weak compare-and-swap,
  so the printed code runs it again after a failure that changed nothing. Another order, an
  atomic on a 64-bit integer or a float, and an atomic on memory of one thread are compile errors
  that give the reason. The Apple GPU has 64-bit atomics only for min and max, and they do not
  give the old value.
- An `mlir!` block in a kernel can use vectors of 2, 3 or 4 elements: `vector.load`,
  `vector.store`, `vector.bitcast`, `extract`, `insert`, `broadcast`, `fma`, `reduction`, and
  `arith` on vectors. A load or a store with an `alignment` of the vector's size uses the type,
  such as `float4`. Without it, the packed type reads at any address. The memref's type must say
  that its last stride is 1.
- An `mlir!` block can also use the simdgroup matrices of 8 x 8 elements of `f16` or `f32`:
  `gpu.subgroup_mma_load_matrix` (with `transpose`), `_store_matrix`, `_compute` and
  `_constant_matrix`, from device or shared memory. `leadDimension = 0` is the row stride of a
  memref of 2 dimensions, so the stride can be a value at run time. `gpu.subgroup_reduce` of a
  scalar or a vector is `simd_sum` and the other functions of a SIMD-group.
- A loop of constant bounds with at most 16 passes gets `#pragma clang loop unroll(full)`, as in
  llama.cpp's kernels. The Metal compiler does not unroll such a loop by itself.
- Before printing, an access to shared memory at an index `x + c`, with a number `c`, becomes an
  access at `c` of a view that starts at `x` (`splitSharedOffsets`). It prints as `(tile + o)[c]`,
  so the Metal compiler puts `c` in the address. With `tile[x + c]` it computed each address, and
  an expert product took 6% longer. Device memory keeps `p[..]`, which was faster there.
- An access splits this way only when the compiler proves that `x` is not negative and that `x + c`
  is at most 2^30. The proof uses numbers, loops with constant bounds, the conditions of `if`, and
  the ids of threads, lanes and subgroups. An index that can wrap in 32 bits, a view with a negative
  stride, and an index with no known limit stay as they are. Otherwise `tile + o` could point
  before the tile.
- `lanes::schedule_barrier()` (and `vx.subgroup_schedule_barrier` in an `mlir!` block) prints as
  `simdgroup_barrier(mem_flags::mem_none)`: the threads of a SIMD-group meet there, and no memory
  is ordered. It helps the Metal compiler schedule the loads before a simdgroup multiply. Other
  code generators drop it.
- Not yet: dynamic shared memory, and vectors or ops beyond the ones above. Each is a compile error
  that names the op. Kernels for two GPU architectures in one program are a compile error too.

**The Neural Engine.** On a Mac, CoreML runs some kernels placed on `Topology::NPU[i]` or
`Topology::ANE`: a matmul or an affine map in a shape that has a compiled model. `build.rs`
compiles these models into `ane-primitives/`. The runtime looks for a model in
`VX_ANE_MODEL_DIR`, in the directory of the program, in `ane-primitives/` and in the working
directory. Each other kernel runs on the CPU.

- When the model of such a kernel is missing or CoreML cannot run it, the kernel runs on the CPU.
  The runtime then prints one line for the kernel, with the reason and the directories that it
  searched.
- `VX_ENABLE_CPU_FALLBACK=0` stops the program instead, when a kernel placed on a device runs on
  the CPU. Use it for a test or a benchmark that must use the device. A topology that a machine
  file declares with `arch: x86_64` or `arch: aarch64` is the CPU. Any other declared topology
  counts as a device.

**SYCL and Level Zero.** The first community backend targets Intel GPUs. Vx
compiles each kernel itself, to SPIR-V. SYCL is a runtime here and not a
compile target: Vx's checker already does the job SYCL's C++ layer does, so Vx
does not generate SYCL C++. The dispatch library (`runtime/xpu_dispatch.cpp`)
uses two runtimes. oneMKL, the vendor library that matmul goes to (see above),
takes a `sycl::queue`. But SYCL has no public way to load raw SPIR-V bytes, so
the library loads each image through Level Zero, the layer SYCL runs on. It
loads the image into the Level Zero context of its own `sycl::queue`, so the
kernels, the memory and oneMKL share one context and one device.

Kernel SPIR-V and shader SPIR-V are different dialects, and the difference
decides which runtimes a kernel can go to:

- **SYCL (and Level Zero under it)** takes kernel-flavor SPIR-V (the OpenCL
  flavor): `Physical64` addressing and kernel parameters that are plain
  scalars or plain pointers into device memory. The parameters the NVIDIA
  path passes are already only those: per tensor, two pointers, an offset,
  sizes and strides, each its own parameter. So `runtime/vx_kernel_launch.h` carries over.
- **Vulkan** takes shader-flavor SPIR-V. It has no raw pointers unless the
  device supports `VK_KHR_buffer_device_address`, so a Vulkan backend here
  should require that extension outright — the alternative is descriptor
  sets, which means a rework of the whole argument convention. Vulkan also
  has no vendor BLAS, so there is no vendor matmul library there yet. What
  Vulkan buys is reach (cards from every vendor) and Mesa's lavapipe, a software
  Vulkan device that installs on a plain CI runner, so Vulkan kernels could
  actually *execute* in CI.

A Vulkan runtime can come later under the same device-image machinery.

**The route to kernel SPIR-V.** `convert-gpu-to-llvm-spv{use-64bit-index=true}`
lowers a Vx kernel to the LLVM dialect with SPIR-V calling conventions.
`vxc` then runs LLVM's `spirv64-unknown-unknown` target in its own process
(`serializeSpirv` in `src/dialect/VxLowering.cpp`) and writes a binary module,
so it needs no external `llc`. Shared-work items 3 and 4 below stood between
this route and a module that `spirv-val` accepts, and both are done. Neither
of the other two routes gets that far. `convert-gpu-to-spirv`
expects structured control flow where Vx has a CFG, and replaces a memref
with a runtime array that drops its shape and strides. The XeVM pipeline
(`--gpu-lower-to-xevm-pipeline`) wraps the kernel body in a region that must
have one block, and a Vx kernel body has several. The commands for all three
are in the review of the pull request that added this page (#1138).

## Support tiers

CI runs on Ubuntu with no GPU, so "merged" has to mean something a machine
without the hardware can check. The tiers, modeled on Rust's target tiers:

- **Tier 1 — CPU paths.** CI runs the tests; a regression blocks the merge.
- **Tier 2 — NVIDIA.** Maintainer-owned. CI proves it builds; correctness is
  shown by runs on real hardware, checked against the CPU result, before
  any release or public claim. A scheduled, non-blocking run on rented hardware would catch regressions
  between releases; until one exists, the pre-release run is the only
  hardware signal.
- **Tier 3 — community backends.** Must build in CI with no vendor SDK
  installed: the device-image half compiles and its output is checked with
  FileCheck, and the vendor-free runtime pieces have unit tests in
  `tests/runtime/`. Correctness is shown by runs on real hardware, checked
  against the CPU result, that the hardware owner records in each PR, with
  the test marked `REQUIRES: gpu`. A named owner is a requirement for merging; a backend that loses its owner is marked
  unmaintained here, not reverted. A Tier 3 regression never blocks `main`,
  and that includes its CI build job: the job is a non-required check, and
  when a change on `main` breaks it, the owner has until the next release
  (or thirty days, whichever comes first) to fix it before the job is
  disabled and the row here marked unmaintained.
  To compile without the SDK, vendor the open headers (Khronos publishes
  both the Vulkan and the Level Zero headers) or load the driver with
  `dlopen`, so the file builds everywhere and only running needs the device.
  SYCL is the exception: its headers are C++ and belong to one
  implementation, so the SYCL dispatch library is built with oneAPI's
  compiler, which CI installs for that job. How that job is set up is
  settled in the planning issue before the runtime PR.

## Shared work before a second backend

These are the places where the compiler currently assumes NVIDIA is the only
device target. Each gets its own issue; they are vendor-neutral, so they keep
their value whichever backend lands first.

Status after the Intel backend (#1374): items 2 to 5 are done, in #1918,
#1473, #2446 and #1474. Item 1 is done for a program whose GPU kernels share
one architecture: the device pipeline follows the declared `arch:` (#1842).
Item 6 is still open. For item 7, `scripts/tools/vx_xpu_conformance.sh`
compares results on the Arc with the CPU, a oneMKL matmul included, and
`tests/integration_test/spirv_images_on_pocl.rs` compares every SPIR-V image
with its host copy. `.github/workflows/pocl.yml` runs that test on PoCL every
second day.

1. **Kernels all land in one module, for one arch.** `materializeGpuKernels`
   in `src/dialect/VxLowering.cpp` only clones kernels whose `arch:` is
   `nvptx64`, and clones them all into the single `gpu.module @vx_kernels`,
   together with the functions they call and the constant tables they read,
   each copied once.
   Kernels need to be grouped into one `gpu.module` per target arch, each
   module carrying an attribute that names its target (`#nvvm.target`, or
   the SPIR-V route's `llvm.target_triple`), and `deviceImageOf()` becomes a choice keyed on that
   attribute rather than a function that always runs the NVVM passes. A
   function or table used by kernels of two architectures then has to be
   copied into each module, and the copies deduplicated per module rather
   than once for the whole program.
1. **The dispatch payload cannot carry a binary image.** The payload is a
   sequence of NUL-terminated `key=value` entries, which works because PTX is
   text; `deviceImageOf()` rejects images containing a NUL byte. SPIR-V is
   binary, and since nothing here is frozen yet, the fix is to change the
   format — a length-prefixed image section — rather than base64-encode
   binary into a text format. Alongside the image, the payload should name
   what it carries: a version key (`abi=1`), the image format (`format=ptx`
   or `format=spirv`), and the kernel entry point, so a dispatch library
   that sees something it does not know refuses instead of guessing. The
   payload also crosses the remote-worker wire verbatim
   (`runtime/vx_wire.h` already frames it by length), so the version key
   inside the payload is what lets an older worker refuse rather than
   misread. The image is checked today by searching the `--emit-llvm` text
   (`tests/integration_test/device_image_test.rs`); once it is a binary
   section, that test has to decode the section, or it stops covering the
   image.
1. **Address spaces are mapped for NVVM only.** `AddressSpace` in
   `src/arch.rs` already has `gpu_attr()`, which gives the symbolic
   `#gpu.address_space<...>` form, but nothing calls it: code generation
   calls `nvptx_addrspace()`, and several places in `VxLowering.cpp` compare
   the shared-memory address space to the integer 3 directly. The work is to
   switch those callers to the symbolic form, and each target's type converter
   maps it to its own number (3 for NVVM, the `Workgroup` storage class for
   SPIR-V). The same goes for memory a kernel keeps for itself, such as the
   loop bounds it stores in stack slots: it has to be marked
   `#gpu.address_space<private>`. The SPIR-V route puts memory with no address
   space in device memory (`CrossWorkgroup`), and a stack slot there is
   invalid SPIR-V ("Storage class must match result type storage class").
1. **Memrefs built inside a kernel do not survive typed SPIR-V pointers.**
   On the route above, a memref value is a struct of two pointers, an
   offset, sizes and strides. The pointers are untyped in the LLVM dialect,
   and the SPIR-V backend gives the struct's pointer fields the type `i8*`,
   while the pointers stored into them are `float*` or `i32*`. `spirv-val`
   refuses the module ("The Object type (OpTypePointer) does not match the
   type that results from indexing into the Composite"). This happens
   wherever a kernel makes a memref of its own: the loop-bound stack slots
   above, and a view of a parameter, such as one row of a tensor, made with
   `memref.reinterpret_cast`. It does not change the kernel's parameters, so
   `runtime/vx_kernel_launch.h` is unaffected. Two ways to remove it: keep
   the loop bounds in SSA values instead of stack slots, and build views
   without a new descriptor. Settle which before the SPIR-V image compiler
   is written.
1. **Scalar element types escape the `dtypes:` check.** E6026 covers tensors
   that are placed or transferred. An f64 *scalar* inside a `spawn` body
   passes the checker today and would only fail on the device, and the same
   goes for vectors and the small float formats. The body of a `spawn` has
   to be checked against the target topology's `dtypes:` list, for every
   element type it uses.
1. **One dispatch library per build.** `build.rs` builds exactly one runtime
   dispatch library and programs load that one (`VX_DISPATCH_LIB` overrides
   it by hand). Running two device kinds from one program needs a routing
   registry: each `vx_plugin_*` call carries or implies a topology id, and
   the registry maps that id to the backend that owns the device. This is
   the item that keeps Vx a heterogeneous language rather than a portable
   single-target compiler, and the pattern exists already: the remote path
   routes a dispatch by topology through a manifest
   (`runtime/vx_remote_routing.h`); local routing is the same idea without
   the socket.
1. **A conformance test set.** A vendor-neutral set of placed-kernel programs
   whose results are compared against the CPU path.
   `tests/backend/pass/placed_kernel_four_operands.vx` is the reference
   shape. The set must include a matmul routed through the backend's vendor
   library (oneMKL for Intel), compared against the host product — that
   route is how the dominant operation runs, so it cannot be the one path
   without a conformance case. Once dispatch routing (the item above) lands,
   the set also gains a program that places kernels on two device kinds in
   one run.

## The bar for being listed as working

The conformance set passes on real hardware, with the runs recorded in the
PR. The bar is the CPU path's result: same program, same numbers. Once
dispatch routing exists, the two-device program in the set is part of this
bar — a backend that only works alone keeps Vx from being what it is for.

## How to start

1. **Talk first.** Open an issue (or use the one you have) and agree on the
   slicing before writing much code.
1. **Machine file.** Declare the device per
   [`adding_a_topology.md`](adding_a_topology.md). This needs no compiler
   change and immediately exercises the placement checks, including
   `dtypes:`.
1. **Device image compiler.** The sibling of `deviceImageOf()`. This half is
   testable in CI with FileCheck, so it can merge before any runtime exists.
1. **Runtime dispatch library.** Implement the `vx_plugin_*` entry points,
   reuse `runtime/vx_kernel_launch.h`, add the `build.rs` arm. For SYCL, the
   entry points are a C wrapper around the C++ runtime.

Keep PRs small and in that order; dependent PRs go in a GitHub stacked PR.
Signing the CLA (`docs/CLA.md`) is checked by CI on the first PR.

One thing about parallelism so it does not surprise you: a kernel body runs
parallel only when the compiler can prove the outer `for` loop safe to split
across threads (the proof is conservative and syntactic), and it uses one
grid dimension today. #251 shows what completing a backend looks like for
NVIDIA.
