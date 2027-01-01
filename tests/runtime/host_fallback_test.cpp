//===- host_fallback_test.cpp - Run a region on the host --------*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The CUDA plugin runs a region on the host with runtime/vx_host_fallback.h.
// This test runs that code with memcpy, and arrays in host memory stand in for
// device memory. So it needs no GPU. The arguments have real ABI tags.
//
//   * A device tensor next to a host tensor: only the device tensor is copied.
//   * A tensor in a slot is copied, and its write comes back.
//   * A descriptor that the region publishes into a slot gets device memory
//     back.
//   * The error for a bad offset names the argument, not the view.
//   * A scalar, a null argument and a null descriptor are not copied.
//   * A column is copied in blocks, and a row in one plain copy.
//
// Driven by tests/integration_test/host_fallback_test.rs.
//
//===----------------------------------------------------------------------===//

#include "../../runtime/vx_host_fallback.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

struct Desc1 {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

// The descriptor of a slot: its aligned pointer points at a descriptor.
struct SlotDesc {
  void *allocated;
  void *aligned;
  int64_t offset;
};

Desc1 vector_view(float *data, int64_t offset, int64_t size, int64_t stride) {
  Desc1 d = {data, data, offset, {size}, {stride}};
  return d;
}

const int32_t F32_VECTOR = VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 1);
const int32_t F32_VECTOR_SLOT = VX_ABI_SLOT_TAG(VX_DTYPE_F32, 1);

// The arrays that count as device memory, and the copies of each kind.
struct Range {
  const char *start;
  size_t bytes;
};
std::vector<Range> device_memory;
int plain_copies = 0;
int block_copies = 0;

struct FakeDevice {
  static bool is_device(const void *p) {
    for (const Range &r : device_memory) {
      if ((const char *)p >= r.start && (const char *)p < r.start + r.bytes) {
        return true;
      }
    }
    return false;
  }

  static void block_to_host(void *ctx, uint64_t dense, uintptr_t view,
                            uint64_t width, uint64_t pitch, uint64_t height) {
    ++block_copies;
    vx_view_copy_gather_block(ctx, dense, view, width, pitch, height);
  }

  static void block_to_device(void *ctx, uint64_t dense, uintptr_t view,
                              uint64_t width, uint64_t pitch, uint64_t height) {
    ++block_copies;
    vx_view_copy_scatter_block(ctx, dense, view, width, pitch, height);
  }

  static void to_host(void *host, const void *device, uint64_t bytes) {
    ++plain_copies;
    memcpy(host, device, bytes);
  }

  static void to_device(void *device, const void *host, uint64_t bytes) {
    ++plain_copies;
    memcpy(device, host, bytes);
  }
};

using Copies = vx::HostFallback<FakeDevice>;

// Makes `data` device memory until the end of the test.
struct DeviceMemory {
  DeviceMemory(void *data, size_t bytes) {
    device_memory.push_back({(const char *)data, bytes});
  }
  ~DeviceMemory() {
    device_memory.clear();
    plain_copies = 0;
    block_copies = 0;
  }
};

// What a region does with a view: double each element through its
// descriptor.
void double_view(const Desc1 &d) {
  float *data = (float *)d.aligned + d.offset;
  for (int64_t i = 0; i < d.sizes[0]; ++i) {
    data[i * d.strides[0]] *= 2;
  }
}

void check_elements(const float *got, const float *want, int n,
                    const char *name) {
  for (int i = 0; i < n; ++i) {
    char what[96];
    snprintf(what, sizeof(what), "%s: element %d == %g", name, i,
             (double)want[i]);
    check(got[i] == want[i], what);
  }
}

void test_only_the_device_tensor_is_copied() {
  float host[4] = {1, 2, 3, 4};
  float device[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  DeviceMemory memory(device, sizeof(device));
  Desc1 on_host = vector_view(host, 0, 4, 1);
  Desc1 row1 = vector_view(device, 4, 4, 1);
  void *descs[2] = {&on_host, &row1};
  void *args[2] = {&descs[0], &descs[1]};
  int32_t tags[2] = {F32_VECTOR, F32_VECTOR};
  Copies copies(args, tags, 2);
  check(copies.plan() == -1, "the plan for a host and a device tensor works");
  check(copies.num_copies() == 1 && copies.copy_bytes(0) == 16,
        "only row 1 of the device tensor gets a copy, of 16 bytes");
  check(copies.copy_in() == -1, "the copy of row 1 gets host memory");
  check(on_host.aligned == host,
        "during the call, the host tensor keeps its memory");
  check(row1.aligned != device && row1.offset == 0,
        "during the call, row 1 points at its copy with the offset 0");
  double_view(on_host);
  double_view(row1);
  copies.copy_out();
  check(row1.aligned == device && row1.offset == 4,
        "after the call, row 1 points at device memory with the offset 4");
  const float host_after[4] = {2, 4, 6, 8};
  const float device_after[8] = {1, 2, 3, 4, 10, 12, 14, 16};
  check_elements(host, host_after, 4, "the host tensor");
  check_elements(device, device_after, 8, "the device tensor");
}

void test_a_tensor_in_a_slot_is_copied() {
  float device[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  DeviceMemory memory(device, sizeof(device));
  Desc1 row1 = vector_view(device, 4, 4, 1);
  SlotDesc slot = {&row1, &row1, 0};
  void *desc = &slot;
  void *args[1] = {&desc};
  int32_t tags[1] = {F32_VECTOR_SLOT};
  Copies copies(args, tags, 1);
  check(copies.plan() == -1, "the plan for a tensor in a slot works");
  check(copies.num_copies() == 1 && copies.copy_bytes(0) == 16,
        "row 1 in a slot gets a copy of 16 bytes");
  check(copies.copy_in() == -1, "the copy of the slot gets host memory");
  check(row1.aligned != device, "during the call, row 1 points at its copy");
  double_view(row1);
  copies.copy_out();
  check(row1.aligned == device && row1.offset == 4,
        "after the call, row 1 in the slot points at device memory");
  const float after[8] = {1, 2, 3, 4, 10, 12, 14, 16};
  check_elements(device, after, 8, "the tensor in a slot");
}

void test_a_published_descriptor_gets_device_memory_back() {
  float device[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  DeviceMemory memory(device, sizeof(device));
  Desc1 row1 = vector_view(device, 4, 4, 1);
  // The region writes its result into this slot. It has no memory yet.
  Desc1 result = {nullptr, nullptr, 0, {0}, {1}};
  SlotDesc slot = {&result, &result, 0};
  void *descs[2] = {&row1, &slot};
  void *args[2] = {&descs[0], &descs[1]};
  int32_t tags[2] = {F32_VECTOR, F32_VECTOR_SLOT};
  Copies copies(args, tags, 2);
  check(copies.plan() == -1, "the plan for a row and a result slot works");
  check(copies.num_copies() == 1, "only the row gets a copy");
  check(copies.copy_in() == -1, "the copy of the row gets host memory");
  // The region publishes element 1 onwards of row 1 as its result.
  result = row1;
  result.offset = 1;
  result.sizes[0] = 3;
  copies.copy_out();
  check(result.aligned == device && result.allocated == device,
        "the published result points at device memory");
  check(result.offset == 5, "the offset of the published result is 4 + 1");
}

void test_a_bad_offset_names_the_argument() {
  float host[4] = {1, 2, 3, 4};
  float device[4] = {1, 2, 3, 4};
  DeviceMemory memory(device, sizeof(device));
  Desc1 on_host = vector_view(host, 0, 4, 1);
  const int64_t offsets[2] = {-1, (int64_t)1 << 62};
  for (int64_t offset : offsets) {
    // Argument 1 is view 0, because argument 0 is in host memory.
    Desc1 bad = vector_view(device, offset, 2, 1);
    void *descs[2] = {&on_host, &bad};
    void *args[2] = {&descs[0], &descs[1]};
    int32_t tags[2] = {F32_VECTOR, F32_VECTOR};
    Copies copies(args, tags, 2);
    check(copies.plan() == 1, "the error names argument 1");
    check(copies.bad_offset() == offset, "the error gives the bad offset");
  }
}

void test_other_arguments_are_not_copied() {
  float device[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  DeviceMemory memory(device, sizeof(device));
  Desc1 row1 = vector_view(device, 4, 4, 1);
  int32_t scalar = 7;
  void *no_desc = nullptr;
  void *desc = &row1;
  // A scalar, a null argument, a null descriptor, and row 1.
  void *args[4] = {&scalar, nullptr, &no_desc, &desc};
  int32_t tags[4] = {VX_ABI_KIND_I32, F32_VECTOR, F32_VECTOR, F32_VECTOR};
  Copies copies(args, tags, 4);
  check(copies.plan() == -1, "the plan skips the other arguments");
  check(copies.num_copies() == 1 && copies.copy_bytes(0) == 16,
        "only row 1 gets a copy");
  check(copies.copy_in() == -1, "the copy of row 1 gets host memory");
  copies.copy_out();
  check(row1.aligned == device && row1.offset == 4,
        "after the call, row 1 points at device memory");
}

void test_a_column_is_copied_in_blocks_and_a_row_in_one_copy() {
  // Two 4x4 tensors in device memory. Element [r][c] is 10 * r + c.
  float a[16], b[16];
  for (int i = 0; i < 16; ++i) {
    a[i] = b[i] = (float)(10 * (i / 4) + i % 4);
  }
  DeviceMemory memory_a(a, sizeof(a));
  DeviceMemory memory_b(b, sizeof(b));
  Desc1 column1 = vector_view(a, 1, 4, 4);
  Desc1 row2 = vector_view(b, 8, 4, 1);
  void *descs[2] = {&column1, &row2};
  void *args[2] = {&descs[0], &descs[1]};
  int32_t tags[2] = {F32_VECTOR, F32_VECTOR};
  Copies copies(args, tags, 2);
  check(copies.plan() == -1, "the plan for a column and a row works");
  check(copies.copy_in() == -1, "the copies get host memory");
  check(block_copies == 1 && plain_copies == 1,
        "the column is one block copy and the row is one plain copy");
  double_view(column1);
  double_view(row2);
  copies.copy_out();
  check(block_copies == 2 && plain_copies == 2,
        "each copy goes back with a copy of the same kind");
  bool right = true;
  for (int i = 0; i < 16; ++i) {
    float start = (float)(10 * (i / 4) + i % 4);
    right &= a[i] == (i % 4 == 1 ? 2 * start : start);
    right &= b[i] == (i / 4 == 2 ? 2 * start : start);
  }
  check(right, "column 1 of a and row 2 of b doubled, and nothing else");
}

} // namespace

int main() {
  test_only_the_device_tensor_is_copied();
  test_a_tensor_in_a_slot_is_copied();
  test_a_published_descriptor_gets_device_memory_back();
  test_a_bad_offset_names_the_argument();
  test_other_arguments_are_not_copied();
  test_a_column_is_copied_in_blocks_and_a_row_in_one_copy();

  if (failures) {
    fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  printf("all checks passed\n");
  return 0;
}
