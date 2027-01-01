//===- vx_host_fallback.h - Run a region on the host ------------*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A plugin runs a region on the host when it has no kernel for it. Each
// argument in device memory then gets a host copy for the call, and the copy
// goes back after it. vx_view_copy.h plans the copies. This header finds the
// arguments to copy, makes the copies, and puts the descriptors back.
//
// The device operations are a template parameter, as in vx_device_pool.h. So
// tests/runtime/host_fallback_test.cpp runs this code with memcpy and no GPU.
//
//===----------------------------------------------------------------------===//

#ifndef VX_HOST_FALLBACK_H
#define VX_HOST_FALLBACK_H

#include "../include/vx_hardware_runtime.h"
#include "vx_view_copy.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace vx {

/// The descriptor that argument `i` refers to, or null. A slot holds a pointer
/// to one.
inline void *host_fallback_desc(void **args, const int32_t *tags, int64_t i) {
  if (VX_ABI_KIND(tags[i]) != VX_ABI_KIND_MEMREF || !args[i]) {
    return nullptr;
  }
  void *desc = *(void **)args[i];
  if (desc && VX_ABI_IS_SLOT(tags[i])) {
    desc = vx_memref_aligned(desc);
  }
  return desc;
}

/// The copies of one call. `Device` gives these static functions:
///
///   bool is_device(const void *);
///   void block_to_host(void *, uint64_t, uintptr_t, uint64_t, uint64_t,
///                      uint64_t);  // a vx_view_copy_block
///   void block_to_device(...);     // the same, back to the device
///   void to_host(void *host, const void *device, uint64_t bytes);
///   void to_device(void *device, const void *host, uint64_t bytes);
///
/// Call `plan`, then `copy_in`, then the region, then `copy_out`.
template <typename Device> class HostFallback {
public:
  HostFallback(void **args, const int32_t *tags, int64_t num_args)
      : args_(args), tags_(tags), num_args_(num_args) {}

  ~HostFallback() { free_copies(); }

  HostFallback(const HostFallback &) = delete;
  HostFallback &operator=(const HostFallback &) = delete;

  /// Plans a copy for each argument in device memory. Returns -1, or the
  /// argument whose view does not fit in the address space.
  int64_t plan() {
    for (int64_t i = 0; i < num_args_; ++i) {
      void *desc = host_fallback_desc(args_, tags_, i);
      if (!desc) {
        continue;
      }
      void *aligned = vx_memref_aligned(desc);
      if (!aligned || !Device::is_device(aligned)) {
        continue;
      }
      vx_view_copy v = {};
      v.desc = desc;
      v.rank = (int32_t)VX_ABI_RANK(tags_[i]);
      v.elem = (int32_t)VX_ABI_ELEM(tags_[i]);
      views_.push_back(v);
      view_arg_.push_back(i);
    }
    spans_.resize(views_.size());
    int64_t bad = 0;
    if (!vx_view_copy_plan(views_.data(), (int64_t)views_.size(), spans_.data(),
                           &num_spans_, &bad)) {
      bad_offset_ = vx_memref_offset(views_[bad].desc);
      return view_arg_[bad];
    }
    return -1;
  }

  /// The offset of the argument that `plan` returned.
  int64_t bad_offset() const { return bad_offset_; }

  int64_t num_copies() const { return num_spans_; }
  uint64_t copy_bytes(int64_t s) const { return spans_[s].bytes; }

  /// Copies each span to the host, and points the descriptors at the copies.
  /// Returns -1, or the copy that got no host memory.
  int64_t copy_in() {
    for (int64_t s = 0; s < num_spans_; ++s) {
      vx_copy_span &span = spans_[s];
      span.copy = malloc(span.bytes);
      if (!span.copy) {
        return s;
      }
      if (span.view >= 0) {
        vx_view_copy_blocks(&views_[span.view], Device::block_to_host,
                            span.copy);
      } else {
        Device::to_host(span.copy, (const void *)span.start, span.bytes);
      }
    }
    vx_view_copy_point_at(views_.data(), (int64_t)views_.size(), spans_.data());
    return -1;
  }

  /// Copies each span back to the device, and points each descriptor that
  /// still points at a copy at device memory again. That includes a
  /// descriptor that the region published from an argument.
  void copy_out() {
    for (int64_t s = 0; s < num_spans_; ++s) {
      const vx_copy_span &span = spans_[s];
      if (span.view >= 0) {
        vx_view_copy_blocks(&views_[span.view], Device::block_to_device,
                            span.copy);
      } else {
        Device::to_device((void *)span.start, span.copy, span.bytes);
      }
    }
    std::vector<void *> descs;
    std::vector<int32_t> ranks;
    for (int64_t i = 0; i < num_args_; ++i) {
      descs.push_back(host_fallback_desc(args_, tags_, i));
      ranks.push_back((int32_t)VX_ABI_RANK(tags_[i]));
    }
    vx_view_copy_restore(views_.data(), (int64_t)views_.size(), spans_.data(),
                         descs.data(), ranks.data(), (int64_t)descs.size());
    free_copies();
  }

private:
  void free_copies() {
    for (vx_copy_span &span : spans_) {
      free(span.copy);
      span.copy = nullptr;
    }
  }

  void **args_;
  const int32_t *tags_;
  int64_t num_args_;
  std::vector<vx_view_copy> views_;
  std::vector<int64_t> view_arg_; // the argument of each view
  std::vector<vx_copy_span> spans_;
  int64_t num_spans_ = 0;
  int64_t bad_offset_ = 0;
};

} // namespace vx

#endif // VX_HOST_FALLBACK_H
