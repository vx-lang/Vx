//===- vx_host_call.h - Run an outlined kernel on the host ------*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Calling an outlined kernel through its MLIR C-interface, given the untyped
// argument array the plugin ABI hands over.
//
// Every backend needs this. It is what the portable shim does for all kernels,
// and what the accelerator backends do for the ones they do not recognise --
// a plugin that cannot route a kernel must still run it. The ABI-tag to libffi
// mapping had been copied into each backend with a comment asking that the
// copies be kept in sync, which is the arrangement that stops being true
// quietly: a tag added in one place and missed in another misreads an argument
// rather than failing to build.
//
//===----------------------------------------------------------------------===//

#ifndef VX_HOST_CALL_H
#define VX_HOST_CALL_H

#include "../include/vx_hardware_runtime.h"
#include "vx_kernel_launch.h" /* vx_host_worker_count_for: vx_launch_shape */

#include <errno.h> /* vx_host_order_from_env: strtoull */
#include <stdio.h>
#include <stdlib.h> /* vx_host_refuse_coop: abort */
#include <string.h> /* vx_host_worker_count_for: strcmp */
#include <vector>

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h> /* vx_host_worker_count_for: sched_getaffinity */
#endif

#if defined(__x86_64__)
#include <xmmintrin.h> /* vx_host_ffi_call: _mm_getcsr */
#endif

// Homebrew's libffi is not on the default include path on macOS, where the SDK
// instead provides the header under a directory of its own.
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <ffi/ffi.h>
#else
#include <ffi.h>
#endif

/// libffi type for an ABI tag. Only the kind byte participates: a memref's
/// element type and rank ride in the high bytes and do not change how the
/// argument is passed.
static inline ffi_type *vx_abi_ffi_type(int32_t tag) {
  switch (VX_ABI_KIND(tag)) {
  case VX_ABI_KIND_I1:
    return &ffi_type_uint8;
  case VX_ABI_KIND_I8:
    return &ffi_type_sint8;
  case VX_ABI_KIND_I16:
    return &ffi_type_sint16;
  case VX_ABI_KIND_I32:
    return &ffi_type_sint32;
  case VX_ABI_KIND_I64:
    return &ffi_type_sint64;
  case VX_ABI_KIND_F32:
    return &ffi_type_float;
  case VX_ABI_KIND_F64:
    return &ffi_type_double;
  case VX_ABI_KIND_MEMREF:
    return &ffi_type_pointer; /* memref descriptor / fallback */
  default:
    return NULL; /* no libffi type, such as for an f16 */
  }
}

/// Refuse the host schedule of a cooperative kernel, loudly.
///
/// A payload carrying `coop=` names a kernel whose barriers are INSIDE its
/// thread loop (Vx#379 stage C). Such a kernel has no serial schedule: running
/// the loop nest in program order walks one thread's whole body -- every tile,
/// every barrier -- before the next thread ever stages its rows, and the
/// consume phases read rows nobody filled. That is not slow, it is wrong, and
/// it is wrong silently: the numbers come out plausible. So every backend calls
/// this before running an outlined kernel on the host, and a cooperative kernel
/// dies with its reason instead of lying.
static inline void vx_host_refuse_coop(const void *payload, size_t payload_size,
                                       const char *backend) {
  if (!vx_payload_field(payload, payload_size, "coop=")) {
    return;
  }
  char kernel_name[512];
  vx_kernel_label(payload, payload_size, kernel_name, sizeof kernel_name);
  fprintf(stderr,
          "[Vx %s] FATAL: %s is a cooperative kernel -- its barriers are\n"
          "        inside the thread loop, so no serial order of that loop\n"
          "        computes it. It needs a device; the host has no schedule\n"
          "        for it.\n",
          backend, kernel_name);
  abort();
}

/// Resolve an outlined kernel's C-interface entry point. Returns NULL when the
/// symbol is absent; what to do about that is the caller's policy, which
/// differs between backends.
///
/// `kernel_name` is the start of the payload, a constant in the library that
/// made the call. This function looks in that library first. Two libraries can
/// use the same kernel name, for example when they come from files at the same
/// path, and a process can load both.
static inline void *vx_host_kernel_symbol(const char *kernel_name) {
  char ciface_name[256];
  snprintf(ciface_name, sizeof(ciface_name), "_vx_ciface_%s", kernel_name);
  Dl_info info;
  if (dladdr(kernel_name, &info) && info.dli_fname) {
    void *lib = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (lib) {
      void *kernel = dlsym(lib, ciface_name);
      dlclose(lib);
      if (kernel) {
        return kernel;
      }
    }
  }
  return dlsym(RTLD_DEFAULT, ciface_name);
}

/// The base address of the library that holds `payload`, or NULL when it is
/// not in a library (a payload that came over the network). A cache of loaded
/// kernels keys on it, because two libraries can use the same kernel name.
static inline const void *vx_payload_library(const void *payload) {
  Dl_info info;
  return dladdr(payload, &info) ? info.dli_fbase : nullptr;
}

/// Which worker is running this kernel, and how many there are.
///
/// A kernel the frontend proved has disjoint iterations is compiled so its
/// outermost loop covers only this worker's slice of the range. The compiler
/// emits calls to these rather than adding kernel parameters, so the C
/// interface of every outlined kernel keeps the shape its other callers already
/// know.
///
/// Thread-local, because one kernel is called from several threads at once and
/// each has to read its own index. A kernel that was never split reads them too
/// and gets 0 of 1, which is the whole range.
static __thread int64_t vx_host_worker_index = 0;
static __thread int64_t vx_host_worker_total = 1;

extern "C" int64_t vx_host_worker_id(void) { return vx_host_worker_index; }

extern "C" int64_t vx_host_worker_count(void) { return vx_host_worker_total; }

/// How many slices the CPU copy of a kernel has, from what its payload claims:
/// the passes of a split loop, or the blocks of axis x. Worker w of W runs a
/// share of the slices. With W equal to the number of slices, worker w runs
/// slice w only.
///
/// Returns 1 -- run it serially, exactly as before -- unless the payload says
/// the kernel was split, and the split is the shape this path knows how to
/// drive. Getting that test wrong is the dangerous direction: running an
/// unsplit kernel on several threads makes every worker walk the WHOLE loop, so
/// the work is done N times and every captured write races with N-1 copies of
/// itself.
///
/// `host_split=1` says that the compiler split the loop of the host copy, and
/// `launch=` gives the trip of that loop. `launch=` alone is for a GPU, so it
/// does not prove that the host copy was split. The comma form is the
/// two-level one (`launch=B,T`), whose host copy is not split -- what a host
/// worker should own across a block/thread mapping is a separate question -- so
/// it is declined here rather than half-driven.
///
/// `host_blocks=1` marks an `across` kernel whose host clone reads the block id
/// and the grid size of axis x from `vx_host_worker_id` and
/// `vx_host_worker_count`. Its loop of blocks starts at the one and steps by
/// the other, so each worker runs its own blocks, and the lanes of each block
/// in order. The race checker proved that no two blocks write the same place,
/// which a launch on a GPU needs too. There are at most as many workers as
/// blocks on axis x.
static inline long vx_host_slices_for(const void *payload, size_t payload_size,
                                      void *const *device_args,
                                      const int32_t *arg_tags,
                                      int64_t num_args) {
  long trip;
  const char *host_split =
      vx_payload_field(payload, payload_size, "host_split=");
  if (host_split && strcmp(host_split, "1") == 0 &&
      vx_payload_field(payload, payload_size, "launch=")) {
    long threads;
    trip = vx_launch_trip(payload, payload_size, device_args, arg_tags,
                          num_args, &threads);
    if (threads != 0) {
      return 1;
    }
  } else if (vx_payload_field(payload, payload_size, "host_blocks=")) {
    unsigned grid[3], block;
    char why[256];
    if (vx_launch_shape(payload, payload_size, device_args, arg_tags, num_args,
                        grid, &block, why, sizeof(why)) != 1) {
      return 1;
    }
    trip = grid[0];
  } else {
    return 1;
  }
  return trip > 1 ? trip : 1;
}

/// How many workers a dispatch should use: at most one for each slice.
static inline int vx_host_worker_count_for(const void *payload,
                                           size_t payload_size,
                                           void *const *device_args,
                                           const int32_t *arg_tags,
                                           int64_t num_args) {
  long trip = vx_host_slices_for(payload, payload_size, device_args, arg_tags,
                                 num_args);
  if (trip <= 1) {
    return 1;
  }

  // An explicit count wins, because it is how the effect of this gets measured
  // at all: the same binary, one variable. Zero or nonsense means serial.
  if (const char *env = getenv("VX_HOST_THREADS")) {
    long want = strtol(env, nullptr, 10);
    if (want < 1) {
      return 1;
    }
    return (int)(want < trip ? want : trip);
  }

  // Otherwise every CPU this thread is allowed to run on. After a placed
  // dispatch that is one NUMA node's CPUs, because the caller has already
  // pinned itself to the node holding the arguments and the workers inherit
  // that mask -- so the pool cannot spill onto the other socket and pay for the
  // interconnect on every access. Unplaced, it is the whole machine.
  long cpus = 1;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    cpus = CPU_COUNT(&set);
  }
#else
  cpus = sysconf(_SC_NPROCESSORS_ONLN);
#endif
  if (cpus < 1) {
    cpus = 1;
  }
  // More workers than iterations would only hand the extras an empty range.
  return (int)(cpus < trip ? cpus : trip);
}

/// Whether the payload holds a kernel for the Apple GPU (`format=msl`). The GPU
/// flushes a subnormal f32 to 0, so the CPU copy of such a kernel must too.
static inline bool vx_host_flushes_subnormals(const void *payload,
                                              size_t payload_size) {
  const char *format = vx_payload_field(payload, payload_size, "format=");
  return format && strcmp(format, "msl") == 0;
}

/// Calls the kernel once. With `flush`, a subnormal float that the call reads
/// or makes is 0: FPCR.FZ on arm64, and FTZ and DAZ in MXCSR on x86-64. The
/// thread gets its old mode back after the call.
static inline void vx_host_ffi_call(ffi_cif *cif, void *kernel, void **args,
                                    bool flush) {
  void (*fn)(void) = reinterpret_cast<void (*)(void)>(kernel);
  if (!flush) {
    ffi_call(cif, fn, nullptr, args);
    return;
  }
#if defined(__aarch64__)
  uint64_t fpcr;
  __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
  __asm__ volatile("msr fpcr, %0" : : "r"(fpcr | (1ull << 24)) : "memory");
  ffi_call(cif, fn, nullptr, args);
  __asm__ volatile("msr fpcr, %0" : : "r"(fpcr) : "memory");
#elif defined(__x86_64__)
  unsigned csr = _mm_getcsr();
  _mm_setcsr(csr | 0x8040);
  ffi_call(cif, fn, nullptr, args);
  _mm_setcsr(csr);
#else
  fprintf(stderr, "[Vx] FATAL: the CPU copy of an Apple GPU kernel must flush "
                  "subnormal floats to 0, and Vx cannot do that on this CPU\n");
  abort();
#endif
}

/// The order in which the CPU copy of a kernel runs its slices, from
/// `VX_HOST_ORDER`. When it is not set, the workers run at the same time. Each
/// worker runs its slices in ascending order. When it is set, one thread runs
/// the slices one at a time, in this order:
///
/// - `ascending`: slice 0 first.
/// - `descending`: the last slice first.
/// - `seeded:N`: an order that the number N selects. The same N and the same
///   number of slices give the same order on each machine.
///
/// A GPU runs the blocks of a kernel in an order that the program cannot know.
/// The race checker proves that plain writes do not depend on it. Atomics can
/// depend on it: a sum of floats through atomic adds changes with the order. A
/// test can run a program in several orders and compare the outputs.
///
/// Only the blocks of the first axis change their order. The blocks of the
/// other axes, and the lanes of a block, still run in ascending order. A kernel
/// that the compiler did not split cannot follow an order, so
/// `vx_host_call_kernel` stops the program when such a kernel has more than
/// one block or pass (`vx_host_refuse_unordered`).
struct vx_host_order {
  enum Kind { UNSET, ASCENDING, DESCENDING, SEEDED } kind;
  uint64_t seed;
};

static inline vx_host_order vx_host_order_from_env(void) {
  vx_host_order order = {vx_host_order::UNSET, 0};
  const char *env = getenv("VX_HOST_ORDER");
  if (!env || !*env) {
    return order;
  }
  if (strcmp(env, "ascending") == 0) {
    order.kind = vx_host_order::ASCENDING;
    return order;
  }
  if (strcmp(env, "descending") == 0) {
    order.kind = vx_host_order::DESCENDING;
    return order;
  }
  if (strncmp(env, "seeded:", 7) == 0 && env[7] >= '0' && env[7] <= '9') {
    char *end = nullptr;
    errno = 0;
    unsigned long long seed = strtoull(env + 7, &end, 10);
    if (errno == 0 && *end == '\0') {
      order.kind = vx_host_order::SEEDED;
      order.seed = seed;
      return order;
    }
  }
  fprintf(stderr,
          "[Vx] FATAL: VX_HOST_ORDER is \"%s\". Use ascending, descending or "
          "seeded:N, with N a number from 0 to 18446744073709551615.\n",
          env);
  abort();
}

/// The SplitMix64 finalizer of Steele, Lea and Flood (2014). Each bit of the
/// result depends on each bit of `z`.
static inline uint64_t vx_host_order_mix(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/// The slice that runs at position `i` of the `n` slices, for an order that is
/// set.
///
/// For `seeded:N`, a Feistel network of 4 rounds mixes the 2h bits of `i`.
/// Each such network is a permutation of the numbers below 2^(2h), whatever
/// its round function. When the result is n or more, the network runs again on
/// it ("cycle walking"). That gives a permutation of 0 to n - 1 with no table,
/// so a loop of many passes needs no memory for its order.
static inline long vx_host_order_slice(const vx_host_order &order, long i,
                                       long n) {
  if (order.kind == vx_host_order::ASCENDING) {
    return i;
  }
  if (order.kind == vx_host_order::DESCENDING) {
    return n - 1 - i;
  }
  if (order.kind != vx_host_order::SEEDED || i < 0 || i >= n) {
    fprintf(stderr, "[Vx] FATAL: no slice %ld of %ld in this order\n", i, n);
    abort();
  }
  int h = 1;
  while (h < 32 && (1ULL << (2 * h)) < (uint64_t)n) {
    ++h;
  }
  const uint64_t mask = (1ULL << h) - 1;
  uint64_t x = (uint64_t)i;
  do {
    uint64_t left = x >> h, right = x & mask;
    for (uint64_t round = 1; round <= 4; ++round) {
      uint64_t key =
          vx_host_order_mix(order.seed + round * 0x9e3779b97f4a7c15ULL);
      uint64_t next = left ^ (vx_host_order_mix(key ^ right) & mask);
      left = right;
      right = next;
    }
    x = (left << h) | right;
  } while (x >= (uint64_t)n);
  return (long)x;
}

/// How many blocks or passes a GPU runs for the kernel of `payload`: the trip
/// of `launch=` (B for a two-level `launch=B,T`), or the product of the sizes
/// of `grid=`. Returns 1 when the payload gives neither, and -1 with the
/// reason in `why` when a size is not one that a GPU can launch.
static inline long vx_host_parts_for(const void *payload, size_t payload_size,
                                     void *const *device_args,
                                     const int32_t *arg_tags, int64_t num_args,
                                     char *why, size_t why_size) {
  if (vx_payload_field(payload, payload_size, "launch=")) {
    long threads;
    long trip = vx_launch_trip(payload, payload_size, device_args, arg_tags,
                               num_args, &threads);
    if (trip < 0 || threads < 0) {
      snprintf(why, why_size, "a size of its launch is not an i32");
      return -1;
    }
    return trip;
  }
  unsigned grid[3], block;
  switch (vx_launch_shape(payload, payload_size, device_args, arg_tags,
                          num_args, grid, &block, why, why_size)) {
  case 1:
    return (long)grid[0] * (long)grid[1] * (long)grid[2];
  case 0:
    return 1;
  default:
    return -1;
  }
}

/// Stops the program when `VX_HOST_ORDER` is set, but the kernel of `payload`
/// runs as one slice and has more than one block or pass. Its CPU copy runs
/// them all in one call, in ascending order. A test that compares the outputs
/// of two orders would then pass with no change of order.
static inline void vx_host_refuse_unordered(const void *payload,
                                            size_t payload_size,
                                            void *const *device_args,
                                            const int32_t *arg_tags,
                                            int64_t num_args) {
  char why[256];
  long parts = vx_host_parts_for(payload, payload_size, device_args, arg_tags,
                                 num_args, why, sizeof why);
  if (parts == 0 || parts == 1) {
    return;
  }
  char kernel_name[512];
  vx_kernel_label(payload, payload_size, kernel_name, sizeof kernel_name);
  if (parts < 0) {
    fprintf(stderr,
            "[Vx] FATAL: VX_HOST_ORDER is set, but a GPU cannot run the "
            "launch of %s: %s.\n",
            kernel_name, why);
    abort();
  }
  fprintf(stderr,
          "[Vx] FATAL: VX_HOST_ORDER is set, but %s cannot run its blocks in "
          "another order. Its CPU copy runs them all in one call, in ascending "
          "order. Run the program without VX_HOST_ORDER.\n",
          kernel_name);
  abort();
}

/// One worker's call.
struct vx_host_worker_job {
  ffi_cif *cif;
  void *kernel;
  void **args;
  int64_t index;
  int64_t total;
  bool flush;
};

static void *vx_host_worker_main(void *p) {
  vx_host_worker_job *job = static_cast<vx_host_worker_job *>(p);
  vx_host_worker_index = job->index;
  vx_host_worker_total = job->total;
  vx_host_ffi_call(job->cif, job->kernel, job->args, job->flush);
  return nullptr;
}

#if defined(__APPLE__)
/// Worker `w` of `jobs`, on a thread of Grand Central Dispatch. The thread goes
/// back to the pool as a single worker.
static void vx_host_worker_apply(void *jobs, size_t w) {
  vx_host_worker_main(static_cast<vx_host_worker_job *>(jobs) + w);
  vx_host_worker_index = 0;
  vx_host_worker_total = 1;
}
#endif

/// Call the kernel with the platform's calling convention reconstructed from
/// the tags. The C-interface returns void; results flow through the memref
/// captures. Returns false only if libffi rejects the signature.
///
/// The payload gives how many disjoint slices to run at once
/// (`vx_host_worker_count_for`). At 1 this is one `ffi_call` on the calling
/// thread, as before the workers. With `VX_HOST_ORDER`, the calling thread
/// runs each slice alone, in that order. The payload also
/// says whether each call flushes subnormals (`vx_host_flushes_subnormals`).
///
/// Threads are created per dispatch rather than kept in a standing pool. That
/// costs roughly 20us per worker, which is nothing against a kernel that reads
/// a GiB and would be most of the time for a kernel that reads a row. A
/// standing pool is the answer when a measurement says so; it is not the answer
/// before one, because it buys latency with a set of live threads, a shutdown
/// path, and a story about fork.
///
/// On macOS the pool of Grand Central Dispatch runs the workers. On an M4, a
/// launch of a kernel of 16 rows took 16us on one thread, 52us with 8 new
/// threads, and 17us with 8 workers from the pool.
static inline bool vx_host_call_kernel(void *kernel, const void *payload,
                                       size_t payload_size, void **device_args,
                                       const int32_t *arg_tags,
                                       int64_t num_args) {
  std::vector<ffi_type *> types(num_args > 0 ? (size_t)num_args : 1);
  for (int64_t i = 0; i < num_args; ++i) {
    types[i] = vx_abi_ffi_type(arg_tags[i]);
    if (!types[i]) {
      return false;
    }
  }

  ffi_cif cif;
  if (ffi_prep_cif(&cif, FFI_DEFAULT_ABI, (unsigned)num_args, &ffi_type_void,
                   types.data()) != FFI_OK) {
    return false;
  }

  const bool flush_subnormals =
      vx_host_flushes_subnormals(payload, payload_size);
  const vx_host_order order = vx_host_order_from_env();
  if (order.kind != vx_host_order::UNSET) {
    const long slices = vx_host_slices_for(payload, payload_size, device_args,
                                           arg_tags, num_args);
    if (slices <= 1) {
      vx_host_refuse_unordered(payload, payload_size, device_args, arg_tags,
                               num_args);
    } else {
      for (long i = 0; i < slices; ++i) {
        vx_host_worker_index = vx_host_order_slice(order, i, slices);
        vx_host_worker_total = slices;
        vx_host_ffi_call(&cif, kernel, device_args, flush_subnormals);
      }
      vx_host_worker_index = 0;
      vx_host_worker_total = 1;
      return true;
    }
  }

  const int workers = vx_host_worker_count_for(payload, payload_size,
                                               device_args, arg_tags, num_args);
  if (workers <= 1) {
    vx_host_ffi_call(&cif, kernel, device_args, flush_subnormals);
    return true;
  }

  // `ffi_call` on an already-prepared cif does not write to it, so one cif
  // serves every worker. Only `ffi_prep_cif` above is unsafe to share, and it
  // has already run.
  std::vector<vx_host_worker_job> jobs((size_t)workers);
  for (int w = 0; w < workers; ++w) {
    jobs[(size_t)w] = {&cif, kernel, device_args, w, workers, flush_subnormals};
  }
#if defined(__APPLE__)
  dispatch_apply_f((size_t)workers, DISPATCH_APPLY_AUTO, jobs.data(),
                   vx_host_worker_apply);
  return true;
#else
  std::vector<pthread_t> threads((size_t)workers);
  std::vector<bool> started((size_t)workers, false);

  // Worker 0 runs here, so the calling thread is not idle and keeps whatever
  // placement it was given.
  for (int w = 1; w < workers; ++w) {
    if (pthread_create(&threads[(size_t)w], nullptr, vx_host_worker_main,
                       &jobs[(size_t)w]) == 0) {
      started[(size_t)w] = true;
    } else {
      // Out of threads. Run this worker's slice here instead of skipping it --
      // a slice nobody runs is a hole in the output, and the iterations it
      // owned are exactly the ones no other worker will touch.
      vx_host_worker_main(&jobs[(size_t)w]);
    }
  }
  vx_host_worker_main(&jobs[0]);
  for (int w = 1; w < workers; ++w) {
    if (started[(size_t)w]) {
      pthread_join(threads[(size_t)w], nullptr);
    }
  }
  // Leave the calling thread as a single worker again, so anything that runs a
  // kernel without going through this function sees the whole range.
  vx_host_worker_index = 0;
  vx_host_worker_total = 1;
  return true;
#endif
}

#endif /* VX_HOST_CALL_H */
