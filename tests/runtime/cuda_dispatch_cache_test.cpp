//===- cuda_dispatch_cache_test.cpp - Vx Compiler ---------------*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The CUDA dispatch library keeps what it read from a payload, and the kernel
// it loaded, so that the next launch reads and loads nothing. These checks call
// the library with payloads written by hand:
//
// - routing: with no fleet manifest, the library does not read the payload to
//   find a worker.
// - rewritten-buffer: a worker reads each dispatch into one buffer. A new
//   kernel in that buffer must run, not the kernel that was there before.
// - shared-ptx: two kernels of one PTX module come in two payloads with the
//   same PTX. Each payload must run its own kernel. The Rust driver also
//   checks that the driver compiled the PTX once.
// - reload-other-name, reload-same-name: the program loads a kernel library
//   with dlopen, runs its kernel, and unloads it with dlclose. A second library
//   then loads at the same address, with a payload of the same size. The kernel
//   of the second library must run.
// - reload-on-new-thread: the same, but a new thread runs the second library.
//   Its payload has the same size, with the entries in another order.
// - shared-memory-limit: two libraries carry the same kernel, with 64 KiB and
//   with 50000 bytes of dynamic shared memory. The kernel of the second
//   library must not lower the shared memory limit of the first.
// - shared-memory-raise: a buffer gets a kernel with 1 KiB of dynamic shared
//   memory, and then the same kernel with 64 KiB. The second launch must work.
// - shared-memory-with-static: a kernel with 16 KiB of static shared memory
//   asks for 40000 bytes of dynamic shared memory. The launch must work.
//
// A reload check is skipped when the loader puts the second library at
// another address, because then it tests nothing.
//
// Built with -DKERNEL_LIBRARY=<name>, this file is one of those kernel
// libraries instead. Driven by
// tests/integration_test/cuda_dispatch_cache_test.rs.
//
//===----------------------------------------------------------------------===//

#include <stddef.h>

/// A kernel that writes VALUE to element 0 of a rank-1 f32 tensor. Its five
/// parameters are the fields of the tensor's descriptor.
#define FILL_ENTRY(NAME, VALUE)                                                \
  ".visible .entry " NAME "(\n"                                                \
  "  .param .u64 allocated,\n"                                                 \
  "  .param .u64 aligned,\n"                                                   \
  "  .param .u64 offset,\n"                                                    \
  "  .param .u64 size,\n"                                                      \
  "  .param .u64 stride\n"                                                     \
  ")\n"                                                                        \
  "{\n"                                                                        \
  "  .reg .b64 %rd<3>;\n"                                                      \
  "  .reg .f32 %f<2>;\n"                                                       \
  "  ld.param.u64 %rd1, [aligned];\n"                                          \
  "  cvta.to.global.u64 %rd2, %rd1;\n"                                         \
  "  mov.f32 %f1, " VALUE ";\n"                                                \
  "  st.global.f32 [%rd2], %f1;\n"                                             \
  "  ret;\n"                                                                   \
  "}\n"

/// A kernel that writes VALUE to the element of each thread of its block.
#define FILL_EACH_ENTRY(NAME, VALUE)                                           \
  ".visible .entry " NAME "(\n"                                                \
  "  .param .u64 allocated,\n"                                                 \
  "  .param .u64 aligned,\n"                                                   \
  "  .param .u64 offset,\n"                                                    \
  "  .param .u64 size,\n"                                                      \
  "  .param .u64 stride\n"                                                     \
  ")\n"                                                                        \
  "{\n"                                                                        \
  "  .reg .b32 %r<2>;\n"                                                       \
  "  .reg .b64 %rd<5>;\n"                                                      \
  "  .reg .f32 %f<2>;\n"                                                       \
  "  ld.param.u64 %rd1, [aligned];\n"                                          \
  "  cvta.to.global.u64 %rd2, %rd1;\n"                                         \
  "  mov.u32 %r1, %tid.x;\n"                                                   \
  "  mul.wide.u32 %rd3, %r1, 4;\n"                                             \
  "  add.s64 %rd4, %rd2, %rd3;\n"                                              \
  "  mov.f32 %f1, " VALUE ";\n"                                                \
  "  st.global.f32 [%rd4], %f1;\n"                                             \
  "  ret;\n"                                                                   \
  "}\n"

#define PTX_HEADER ".version 7.0\n.target sm_52\n.address_size 64\n"

/// A kernel that writes 1.0 to its dynamic shared memory, reads it back, and
/// writes it to element 0 of a rank-1 f32 tensor. A launch gives the kernel
/// the bytes of dynamic shared memory in the `shared=` entry of its payload.
#define SHARED_MEMORY_PTX                                                      \
  PTX_HEADER                                                                   \
  ".extern .shared .align 16 .b8 dynamic_shared[];\n"                          \
  ".visible .entry with_shared_memory(\n"                                      \
  "  .param .u64 allocated,\n"                                                 \
  "  .param .u64 aligned,\n"                                                   \
  "  .param .u64 offset,\n"                                                    \
  "  .param .u64 size,\n"                                                      \
  "  .param .u64 stride\n"                                                     \
  ")\n"                                                                        \
  "{\n"                                                                        \
  "  .reg .b64 %rd<4>;\n"                                                      \
  "  .reg .f32 %f<2>;\n"                                                       \
  "  ld.param.u64 %rd1, [aligned];\n"                                          \
  "  cvta.to.global.u64 %rd2, %rd1;\n"                                         \
  "  mov.u64 %rd3, dynamic_shared;\n"                                          \
  "  mov.f32 %f1, 0f3F800000;\n"                                               \
  "  st.shared.f32 [%rd3], %f1;\n"                                             \
  "  ld.shared.f32 %f1, [%rd3];\n"                                             \
  "  st.global.f32 [%rd2], %f1;\n"                                             \
  "  ret;\n"                                                                   \
  "}\n"

/// A payload of the kernel above with `BYTES` of dynamic shared memory.
#define SHARED_MEMORY_PAYLOAD(BYTES)                                           \
  "with_shared_memory\0topo=500\0format=ptx\0shared=" BYTES                    \
  "\0image=" SHARED_MEMORY_PTX

/// The kernel above, with 16 KiB of static shared memory as well. It moves 1.0
/// from the static to the dynamic shared memory, and then to element 0.
#define STATIC_SHARED_MEMORY_PTX                                               \
  PTX_HEADER                                                                   \
  ".shared .align 16 .b8 static_shared[16384];\n"                              \
  ".extern .shared .align 16 .b8 dynamic_shared[];\n"                          \
  ".visible .entry with_static_shared_memory(\n"                               \
  "  .param .u64 allocated,\n"                                                 \
  "  .param .u64 aligned,\n"                                                   \
  "  .param .u64 offset,\n"                                                    \
  "  .param .u64 size,\n"                                                      \
  "  .param .u64 stride\n"                                                     \
  ")\n"                                                                        \
  "{\n"                                                                        \
  "  .reg .b64 %rd<5>;\n"                                                      \
  "  .reg .f32 %f<2>;\n"                                                       \
  "  ld.param.u64 %rd1, [aligned];\n"                                          \
  "  cvta.to.global.u64 %rd2, %rd1;\n"                                         \
  "  mov.u64 %rd3, static_shared;\n"                                           \
  "  mov.u64 %rd4, dynamic_shared;\n"                                          \
  "  mov.f32 %f1, 0f3F800000;\n"                                               \
  "  st.shared.f32 [%rd3+16380], %f1;\n"                                       \
  "  ld.shared.f32 %f1, [%rd3+16380];\n"                                       \
  "  st.shared.f32 [%rd4+39996], %f1;\n"                                       \
  "  ld.shared.f32 %f1, [%rd4+39996];\n"                                       \
  "  st.global.f32 [%rd2], %f1;\n"                                             \
  "  ret;\n"                                                                   \
  "}\n"

/// 1.0 and 2.0 as PTX writes a float. Both have the same length, so two
/// payloads that differ only in the value have the same size.
#define ONE "0f3F800000"
#define TWO "0f40000000"

#ifdef KERNEL_LIBRARY

/* A kernel library has one payload, in its read-only memory. The libraries
   differ only in the bytes of the payload, so the payload is at the same place
   in each library, and has the same size. */
#define kernel_a 1
#define kernel_b 2
#define same_name_one 3
#define same_name_two 4
#define grid_first 5
#define grid_last 6
#define shared_64k 7
#define shared_50k 8

#if KERNEL_LIBRARY == kernel_a
#define PAYLOAD                                                                \
  "kernel_a\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY("kernel_a",   \
                                                                 ONE)
#elif KERNEL_LIBRARY == kernel_b
#define PAYLOAD                                                                \
  "kernel_b\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY("kernel_b",   \
                                                                 TWO)
#elif KERNEL_LIBRARY == same_name_one
#define PAYLOAD                                                                \
  "vx_npu_kernel_0\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY(       \
      "vx_npu_kernel_0", ONE)
#elif KERNEL_LIBRARY == same_name_two
#define PAYLOAD                                                                \
  "vx_npu_kernel_0\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY(       \
      "vx_npu_kernel_0", TWO)
#elif KERNEL_LIBRARY == grid_first
/* A block of 1 thread. `pad=` gives the payload the size of grid_last. */
#define PAYLOAD                                                                \
  "vx_npu_kernel_0\0grid=1\0block=1\0pad=123456789012345\0image=" PTX_HEADER   \
      FILL_EACH_ENTRY("vx_npu_kernel_0", ONE)
#elif KERNEL_LIBRARY == grid_last
/* A block of 4 threads. */
#define PAYLOAD                                                                \
  "vx_npu_kernel_0\0format=ptx\0topo=500\0grid=1\0block=4\0image=" PTX_HEADER  \
      FILL_EACH_ENTRY("vx_npu_kernel_0", TWO)
#elif KERNEL_LIBRARY == shared_64k
#define PAYLOAD SHARED_MEMORY_PAYLOAD("65536")
#elif KERNEL_LIBRARY == shared_50k
#define PAYLOAD SHARED_MEMORY_PAYLOAD("50000")
#else
#error "KERNEL_LIBRARY names no kernel library"
#endif

extern "C" const char kernel_library_payload[] = PAYLOAD;
extern "C" const size_t kernel_library_payload_size =
    sizeof kernel_library_payload;

#else // KERNEL_LIBRARY

#include "vx_hardware_runtime.h"
#include "vx_remote_routing.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace {

/// GPU 0 (VX_TOPO_GPU_BASE).
const uint32_t gpu0 = VX_TOPO_GPU_BASE;

/// The descriptor of a rank-1 tensor, as MLIR's C interface passes it.
struct Descriptor {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t size;
  int64_t stride;
};

/// The 4 elements of a tensor.
struct Four {
  float at[4];
};

/// Runs the kernel of `payload` on a tensor of 4 zeros on GPU 0, and returns
/// the tensor after the kernel.
Four run_all(const void *payload, size_t payload_size) {
  Four host = {{0, 0, 0, 0}};
  void *device = vx_plugin_alloc_and_transfer(sizeof host.at, host.at, gpu0,
                                              VX_SPACE_ACCESS_EXPLICIT);
  Descriptor desc = {device, device, 0, 4, 1};
  void *desc_ptr = &desc;
  void *args[1] = {&desc_ptr};
  const int32_t tags[1] = {VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 1)};
  vx_plugin_dispatch_async(payload, payload_size, args, tags, 1);
  vx_plugin_transfer_device_to_host(device, host.at, sizeof host.at, gpu0);
  vx_plugin_free(device, gpu0);
  return host;
}

/// Runs the kernel of `payload` like run_all, and returns element 0.
float run(const void *payload, size_t payload_size) {
  return run_all(payload, payload_size).at[0];
}

int failures = 0;

/// Why the check tested nothing, or null.
const char *skipped = nullptr;

void check(bool ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

/// With no manifest, the library finds no worker for a payload, and does not
/// read the payload to find out. The payload here is a page that the program
/// may not read, so a read stops the program.
void routing() {
  void *page =
      mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  check(page != MAP_FAILED, "mmap gives a page");
  check(vx_routing_worker_for_payload(page, 4096) == nullptr,
        "with no manifest, a payload has no worker");
  munmap(page, 4096);
}

/// Payloads of a kernel named vx_npu_kernel_0, which write 1.0 and 2.0.
const char writes_one[] =
    "vx_npu_kernel_0\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY(
        "vx_npu_kernel_0", ONE);
const char writes_two[] =
    "vx_npu_kernel_0\0topo=500\0format=ptx\0image=" PTX_HEADER FILL_ENTRY(
        "vx_npu_kernel_0", TWO);
static_assert(sizeof writes_one == sizeof writes_two,
              "the two payloads have the same size");

/// One buffer in writable memory gets the first payload, and then the second.
/// The address and the size stay the same, and only the kernel changes.
void rewritten_buffer() {
  std::vector<char> buffer(sizeof writes_one);
  memcpy(buffer.data(), writes_one, sizeof writes_one);
  check(run(buffer.data(), buffer.size()) == 1.0f,
        "the kernel in the buffer writes 1");
  memcpy(buffer.data(), writes_two, sizeof writes_two);
  check(run(buffer.data(), buffer.size()) == 2.0f,
        "after the buffer gets a new kernel, the new kernel runs and writes 2");
}

/// One module with two kernels. Both payloads carry all of it.
#define TWO_KERNELS                                                            \
  PTX_HEADER FILL_ENTRY("fill_one", ONE) FILL_ENTRY("fill_two", TWO)
const char fill_one[] = "fill_one\0topo=500\0format=ptx\0image=" TWO_KERNELS;
const char fill_two[] = "fill_two\0topo=500\0format=ptx\0image=" TWO_KERNELS;

/// The payloads are constants, so the library keeps what it read from them.
/// Each runs twice, to run once more after the library kept it.
void shared_ptx() {
  check(run(fill_one, sizeof fill_one) == 1.0f, "fill_one writes 1");
  check(run(fill_two, sizeof fill_two) == 2.0f,
        "fill_two, with the same PTX as fill_one, writes 2");
  check(run(fill_one, sizeof fill_one) == 1.0f, "fill_one again writes 1");
  check(run(fill_two, sizeof fill_two) == 2.0f, "fill_two again writes 2");
}

/// A kernel library that the program loaded with dlopen.
struct Library {
  void *handle;
  const char *payload;
  size_t payload_size;
};

Library load(const char *path) {
  Library library = {dlopen(path, RTLD_NOW | RTLD_LOCAL), nullptr, 0};
  if (!library.handle) {
    fprintf(stderr, "FAIL: dlopen %s: %s\n", path, dlerror());
    exit(1);
  }
  library.payload = static_cast<const char *>(
      dlsym(library.handle, "kernel_library_payload"));
  const void *size = dlsym(library.handle, "kernel_library_payload_size");
  if (!library.payload || !size) {
    fprintf(stderr, "FAIL: %s has no kernel library payload\n", path);
    exit(1);
  }
  library.payload_size = *static_cast<const size_t *>(size);
  return library;
}

/// Whether the second payload is where the first one was. Two sizes are a
/// mistake in this file. Another address is the choice of the loader, so then
/// this unloads the second library and skips the check.
bool check_same_place(const Library &first, const Library &second) {
  check(first.payload_size == second.payload_size,
        "the payloads of the two libraries have the same size");
  if (first.payload != second.payload) {
    dlclose(second.handle);
    skipped = "the second library loaded at another address";
    return false;
  }
  return true;
}

/// One thread runs the kernel of `first`, unloads `first`, and then runs the
/// kernel of `second`. The second kernel must run.
void reload(const char *first_path, const char *second_path) {
  Library first = load(first_path);
  check(run(first.payload, first.payload_size) == 1.0f,
        "the kernel of the first library writes 1");
  dlclose(first.handle);
  Library second = load(second_path);
  if (!check_same_place(first, second)) {
    return;
  }
  check(run(second.payload, second.payload_size) == 2.0f,
        "after the first library is unloaded, the kernel of the second "
        "library at the same address runs and writes 2");
  dlclose(second.handle);
}

/// One thread runs the kernel of `first` and unloads `first`. Then a new
/// thread runs the kernel of `second`, which has its entries in another order.
void reload_on_new_thread(const char *first_path, const char *second_path) {
  Library first = load(first_path);
  Four got_first = {};
  std::thread([&] {
    got_first = run_all(first.payload, first.payload_size);
  }).join();
  check(got_first.at[0] == 1.0f && got_first.at[1] == 0.0f &&
            got_first.at[2] == 0.0f && got_first.at[3] == 0.0f,
        "the kernel of the first library runs in a block of 1 thread and "
        "writes [1, 0, 0, 0]");
  dlclose(first.handle);
  Library second = load(second_path);
  if (!check_same_place(first, second)) {
    return;
  }
  Four got_second = {};
  std::thread([&] {
    got_second = run_all(second.payload, second.payload_size);
  }).join();
  check(got_second.at[0] == 2.0f && got_second.at[1] == 2.0f &&
            got_second.at[2] == 2.0f && got_second.at[3] == 2.0f,
        "on a new thread, the kernel of the second library runs in a block "
        "of 4 threads and writes [2, 2, 2, 2]");
  dlclose(second.handle);
}

/// Whether GPU 0 lets a block use 64 KiB of dynamic shared memory. Every GPU
/// from Volta (2017) on does. The program asks the CUDA driver directly.
bool gpu_has_64k_shared_memory() {
  void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!cuda) {
    return false;
  }
  using Init = int (*)(unsigned);
  using DeviceGet = int (*)(int *, int);
  using GetAttribute = int (*)(int *, int, int);
  auto init = reinterpret_cast<Init>(dlsym(cuda, "cuInit"));
  auto device_get = reinterpret_cast<DeviceGet>(dlsym(cuda, "cuDeviceGet"));
  auto get_attribute =
      reinterpret_cast<GetAttribute>(dlsym(cuda, "cuDeviceGetAttribute"));
  // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN in cuda.h.
  const int max_shared_memory_per_block_optin = 97;
  int device = 0;
  int most = 0;
  const bool ok =
      init && device_get && get_attribute && init(0) == 0 &&
      device_get(&device, 0) == 0 &&
      get_attribute(&most, max_shared_memory_per_block_optin, device) == 0;
  return ok && most >= 65536;
}

/// Two libraries carry the same PTX and the same kernel, so the driver gives
/// them one function. The first library asks for 64 KiB of dynamic shared
/// memory, and the second asks for 50000 bytes. The second library must not
/// lower the limit of the function. If it does, the third launch fails.
void shared_memory_limit(const char *path_64k, const char *path_50k) {
  Library with_64k = load(path_64k);
  Library with_50k = load(path_50k);
  check(run(with_64k.payload, with_64k.payload_size) == 1.0f,
        "the kernel with 64 KiB of shared memory writes 1");
  check(run(with_50k.payload, with_50k.payload_size) == 1.0f,
        "the same kernel with 50000 bytes of shared memory writes 1");
  check(run(with_64k.payload, with_64k.payload_size) == 1.0f,
        "after that, the kernel with 64 KiB of shared memory still writes 1");
  dlclose(with_50k.handle);
  dlclose(with_64k.handle);
}

/// Payloads of one kernel with 1 KiB and with 64 KiB of dynamic shared memory.
/// "01024" is 1024, and has the length of "65536".
const char shared_1k[] = SHARED_MEMORY_PAYLOAD("01024");
const char shared_64k[] = SHARED_MEMORY_PAYLOAD("65536");
static_assert(sizeof shared_1k == sizeof shared_64k,
              "the two payloads have the same size");

/// One buffer gets the kernel with 1 KiB of shared memory, and then the same
/// kernel with 64 KiB. The library must raise the limit of the kernel before
/// the second launch. If it does not, the second launch fails.
void shared_memory_raise() {
  std::vector<char> buffer(sizeof shared_1k);
  memcpy(buffer.data(), shared_1k, sizeof shared_1k);
  check(run(buffer.data(), buffer.size()) == 1.0f,
        "the kernel with 1 KiB of shared memory writes 1");
  memcpy(buffer.data(), shared_64k, sizeof shared_64k);
  check(run(buffer.data(), buffer.size()) == 1.0f,
        "after the buffer asks for 64 KiB of shared memory, the kernel "
        "writes 1");
}

/// A payload of a kernel with 16 KiB of static shared memory that asks for
/// 40000 bytes of dynamic shared memory. Static shared memory lowers the
/// dynamic shared memory that a launch may use with no permission, from 48 KiB
/// to 32 KiB. The library must ask the driver for that limit, and raise it.
const char static_and_dynamic[] =
    "with_static_shared_memory\0topo=500\0format=ptx\0shared=40000"
    "\0image=" STATIC_SHARED_MEMORY_PTX;

void shared_memory_with_static() {
  check(run(static_and_dynamic, sizeof static_and_dynamic) == 1.0f,
        "the kernel with 16 KiB of static and 40000 bytes of dynamic shared "
        "memory writes 1");
}

} // namespace

int main(int argc, char **argv) {
  const char *usage =
      "usage: %s routing|rewritten-buffer|shared-ptx|shared-memory-raise|"
      "shared-memory-with-static\n"
      "       %s reload-other-name|reload-same-name|"
      "reload-on-new-thread <first.so> <second.so>\n"
      "       %s shared-memory-limit <64k.so> <50k.so>\n";
  const bool two_libraries =
      argc == 4 && (strncmp(argv[1], "reload-", 7) == 0 ||
                    strcmp(argv[1], "shared-memory-limit") == 0);
  if (argc != 2 && !two_libraries) {
    fprintf(stderr, usage, argv[0], argv[0], argv[0]);
    return 2;
  }
  const bool shared_memory = strncmp(argv[1], "shared-memory-", 14) == 0;
  if (shared_memory && !gpu_has_64k_shared_memory()) {
    printf("%s: skipped, GPU 0 does not give a block 64 KiB of shared "
           "memory\n",
           argv[1]);
    return 0;
  }
  if (strcmp(argv[1], "routing") == 0) {
    routing();
  } else if (strcmp(argv[1], "rewritten-buffer") == 0) {
    rewritten_buffer();
  } else if (strcmp(argv[1], "shared-ptx") == 0) {
    shared_ptx();
  } else if (strcmp(argv[1], "shared-memory-raise") == 0) {
    shared_memory_raise();
  } else if (strcmp(argv[1], "shared-memory-with-static") == 0) {
    shared_memory_with_static();
  } else if (two_libraries && (strcmp(argv[1], "reload-other-name") == 0 ||
                               strcmp(argv[1], "reload-same-name") == 0)) {
    reload(argv[2], argv[3]);
  } else if (two_libraries && strcmp(argv[1], "reload-on-new-thread") == 0) {
    reload_on_new_thread(argv[2], argv[3]);
  } else if (two_libraries && strcmp(argv[1], "shared-memory-limit") == 0) {
    shared_memory_limit(argv[2], argv[3]);
  } else {
    fprintf(stderr, "unknown check %s\n", argv[1]);
    return 2;
  }
  if (failures != 0) {
    fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  if (skipped) {
    printf("%s: skipped, %s\n", argv[1], skipped);
    return 0;
  }
  printf("%s: all checks passed\n", argv[1]);
  return 0;
}

#endif // KERNEL_LIBRARY
