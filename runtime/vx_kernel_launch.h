//===- vx_kernel_launch.h - Marshalling a dispatch to a kernel --*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A dispatch names a kernel and carries its arguments in the plugin ABI's
// shape: one pointer per C-interface argument, plus a tag saying what each one
// is. A device entry point wants something else -- one parameter per *field* of
// each memref -- and this turns the first into the second (#251).
//
// The two shapes are closer than they look. `convert-gpu-to-nvvm` explodes a
// `memref<32x16xf32>` parameter into seven `.u64`s: allocated pointer, aligned
// pointer, offset, one size per dimension, one stride per dimension. A
// descriptor in memory is *already* exactly that, in exactly that order, with
// every field eight bytes wide -- which is why nothing here copies. The
// parameter list is addresses into descriptors the caller already has, which is
// also the form `cuLaunchKernel` wants (it takes pointers to values, not the
// values).
//
// So the whole marshalling is an arithmetic claim about a layout, and getting
// it wrong launches a kernel that reads its arguments from the wrong offsets
// and writes somewhere adjacent. That is why this is a vendor-free header with
// a test (tests/runtime/kernel_launch_test.cpp) rather than a loop inside
// runtime/cuda_dispatch.cpp: it can then be checked on a laptop instead of
// discovered on a rented GPU.
//
//===----------------------------------------------------------------------===//

#ifndef VX_KERNEL_LAUNCH_H
#define VX_KERNEL_LAUNCH_H

#include "../include/vx_hardware_runtime.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/// Enough for eight rank-3 memrefs, or the four rank-2 ones a four-operand
/// kernel takes with room to spare. A kernel wanting more than this is not a
/// kernel this path should be quietly truncating for.
#define VX_LAUNCH_MAX_PARAMS 128

typedef struct {
  void *params[VX_LAUNCH_MAX_PARAMS];
  int count;
} vx_launch_params;

/// How many device parameters an argument of this tag expands into.
///
/// Returns 0 for a tag this path cannot marshal, which is the caller's cue to
/// refuse rather than to guess a width.
static inline int vx_launch_param_width(int32_t tag) {
  /* A slot is storage the kernel publishes a result *into*, by writing a
     descriptor it allocated. Its device-side form is a pointer to a descriptor
     that does not exist yet, so there is nothing here to take the address of.
     That is the unresolved half of #251 and it is refused, not approximated. */
  if (VX_ABI_IS_SLOT(tag)) {
    return 0;
  }
  if (VX_ABI_KIND(tag) == VX_ABI_KIND_MEMREF) {
    int32_t rank = (int32_t)VX_ABI_RANK(tag);
    if (rank < 0 || rank > VX_ABI_MAX_RANK) {
      return 0;
    }
    /* allocated, aligned, offset, then a size and a stride per dimension. */
    return 3 + 2 * rank;
  }
  /* A scalar is one parameter, passed by address like everything else. */
  return vx_dtype_bytes(VX_ABI_KIND(tag)) ? 1 : 0;
}

/// Flatten a dispatch's arguments into a device parameter list.
///
/// `device_args[i]` is what the plugin ABI hands over: for a memref it points
/// at a pointer to the descriptor, for a scalar it points at the value. So a
/// memref costs one dereference to reach the descriptor, and the parameters are
/// then addresses of its fields, in declaration order.
///
/// Returns 0 without having produced a partial list when an argument cannot be
/// marshalled or the list would not fit. A partial list is the dangerous
/// outcome: it launches, and the kernel reads whatever the remaining parameter
/// slots happened to contain.
static inline int vx_launch_build_params(void *const *device_args,
                                         const int32_t *arg_tags,
                                         int64_t num_args,
                                         vx_launch_params *out) {
  int count = 0;
  int64_t i;

  if (!device_args || !arg_tags || !out || num_args < 0) {
    return 0;
  }
  out->count = 0;

  for (i = 0; i < num_args; ++i) {
    const int32_t tag = arg_tags[i];
    const int width = vx_launch_param_width(tag);
    if (width == 0 || count + width > VX_LAUNCH_MAX_PARAMS) {
      return 0;
    }
    if (!device_args[i]) {
      return 0;
    }

    if (VX_ABI_KIND(tag) != VX_ABI_KIND_MEMREF) {
      out->params[count++] = (void *)device_args[i];
      continue;
    }

    {
      /* The descriptor itself, not the argument slot pointing at it. */
      char *desc = (char *)*(void *const *)device_args[i];
      const int32_t rank = (int32_t)VX_ABI_RANK(tag);
      int32_t d;
      if (!desc) {
        return 0;
      }
      /* {allocated, aligned} -- two pointers, in that order. */
      out->params[count++] = desc;
      out->params[count++] = desc + sizeof(void *);
      /* offset */
      out->params[count++] = desc + 2 * sizeof(void *);
      /* sizes, then strides: contiguous int64s following the offset, which is
         what vx_memref_sizes/vx_memref_strides read and what
         vx_memref_write_desc writes. */
      for (d = 0; d < rank; ++d) {
        out->params[count++] =
            (void *)((const char *)vx_memref_sizes(desc) + d * sizeof(int64_t));
      }
      for (d = 0; d < rank; ++d) {
        out->params[count++] =
            (void *)((const char *)vx_memref_strides(desc, rank) +
                     d * sizeof(int64_t));
      }
    }
  }

  out->count = count;
  return 1;
}

/// How many parameters an entry point in this PTX declares.
///
/// Returns -1 when the entry is not found, so "absent" and "takes none" stay
/// distinguishable.
///
/// This exists to be compared against vx_launch_build_params' count before
/// anything is launched. A mismatch means the compiler's idea of the kernel's
/// signature and the runtime's have diverged, and the failure mode without the
/// check is silent: `cuLaunchKernel` is handed an array it cannot size-check,
/// so the kernel reads parameters past the ones supplied and computes from
/// whatever is there. The image is right here in the payload and the count is a
/// text scan, so there is no reason to launch on faith.
///
/// Counting is confined to the parenthesised signature. Counting every
/// `.param` in the file also counts each `ld.param` and every extern's return
/// slot, which turned 28 into 36 when the emitted PTX was first
/// tried it.
/// The signature of an entry point in this PTX: `*open` at its `(` and
/// `*close` at its `)`. Returns 0 when the entry is not found.
static inline int vx_launch_entry_signature(const char *ptx, const char *entry,
                                            const char **open,
                                            const char **close) {
  const char *p = ptx;
  size_t entry_len;

  if (!ptx || !entry) {
    return 0;
  }
  entry_len = strlen(entry);

  for (;;) {
    p = strstr(p, ".entry ");
    if (!p) {
      return 0;
    }
    p += 7;
    while (*p == ' ' || *p == '\t') {
      ++p;
    }
    if (strncmp(p, entry, entry_len) != 0) {
      continue;
    }
    /* A prefix match is not a match: `vx_npu_kernel_1` must not answer for
       `vx_npu_kernel_10`, and both exist as soon as a program has eleven
       regions. */
    if (p[entry_len] != '(' && p[entry_len] != ' ' && p[entry_len] != '\t' &&
        p[entry_len] != '\n') {
      continue;
    }

    *open = strchr(p, '(');
    if (!*open) {
      return 0;
    }
    *close = strchr(*open, ')');
    return *close != NULL;
  }
}

static inline int vx_launch_entry_param_count(const char *ptx,
                                              const char *entry) {
  const char *open;
  const char *close;
  const char *p;
  int count = 0;

  if (!vx_launch_entry_signature(ptx, entry, &open, &close)) {
    return -1;
  }
  for (p = open; p < close; ++p) {
    if (strncmp(p, ".param", 6) == 0) {
      ++count;
    }
  }
  return count;
}

/// One 32-bit word of a SPIR-V module, little-endian.
///
/// Read a byte at a time rather than through a `uint32_t *`, so the module need
/// not be aligned and the decode does not depend on the host's byte order --
/// the same rule `vx_payload_section` follows for the section's length.
static inline uint32_t vx_spirv_word(const unsigned char *module,
                                     size_t index) {
  const unsigned char *p = module + index * 4;
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

/// How many parameters an entry point in this SPIR-V module declares.
///
/// The counterpart of vx_launch_entry_param_count for a binary image: a SPIR-V
/// module's header holds NUL bytes, so there is no text to scan and the count
/// has to come from the instruction stream. It exists for the same reason --
/// Level Zero cannot check a parameter array against the kernel it launches, so
/// what the ABI produces is compared with what the image declares before
/// anything runs.
///
/// Returns -1 when the module is not SPIR-V, is malformed, or has no entry
/// point with that name, so "absent" and "takes none" stay distinguishable.
static inline int vx_launch_entry_param_count_spirv(const void *image,
                                                    size_t image_size,
                                                    const char *entry) {
  /* OpEntryPoint, OpFunction, OpFunctionParameter. */
  enum { OpEntryPoint = 15, OpFunction = 54, OpFunctionParameter = 55 };
  const unsigned char *module = (const unsigned char *)image;
  size_t words;
  size_t i;
  uint32_t entry_id = 0;

  if (!image || !entry || image_size < 20 || image_size % 4 != 0) {
    return -1;
  }
  if (vx_spirv_word(module, 0) != 0x07230203u) {
    return -1;
  }
  words = image_size / 4;

  /* The entry point instruction carries both the name the driver enters by and
     the id of the function it names. OpName would also link the two, but a
     name is debug information: `spirv-opt --strip-debug` removes every OpName
     and keeps the entry points, and then a launch would be refused as "no
     entry named ...". It is also only a name, so a variable that happens to
     carry the kernel's name matches it as well. */
  for (i = 5; i < words;) {
    uint32_t wc = vx_spirv_word(module, i) >> 16;
    uint32_t opcode = vx_spirv_word(module, i) & 0xFFFF;
    if (wc == 0 || i + wc > words) {
      return -1;
    }
    /* Execution model, entry point id, then the name, then the interface. */
    if (opcode == OpEntryPoint && wc >= 4) {
      const char *name = (const char *)module + (i + 3) * 4;
      size_t literal = (wc - 3) * 4;
      size_t need = strlen(entry) + 1;
      if (need <= literal && memcmp(name, entry, need) == 0) {
        entry_id = vx_spirv_word(module, i + 2);
      }
    }
    i += wc;
  }
  if (entry_id == 0) {
    return -1;
  }

  /* Then the run of OpFunctionParameter immediately after that function. */
  for (i = 5; i < words;) {
    uint32_t wc = vx_spirv_word(module, i) >> 16;
    uint32_t opcode = vx_spirv_word(module, i) & 0xFFFF;
    if (wc == 0 || i + wc > words) {
      return -1;
    }
    if (opcode == OpFunction && wc >= 3 &&
        vx_spirv_word(module, i + 2) == entry_id) {
      int count = 0;
      size_t j = i + wc;
      while (j < words) {
        uint32_t pwc = vx_spirv_word(module, j) >> 16;
        uint32_t pop = vx_spirv_word(module, j) & 0xFFFF;
        if (pwc == 0 || j + pwc > words || pop != OpFunctionParameter) {
          break;
        }
        ++count;
        j += pwc;
      }
      return count;
    }
    i += wc;
  }
  return -1;
}

/// The alignment that each parameter of an entry point says it has, from its
/// `.ptr .align N`, into `align[0..max)`: 0 for a parameter that is not such a
/// pointer. Returns 0 when the entry is not found.
///
/// The compiler puts `.align N` on the pointer of a buffer whose memory space
/// has `alignment: N` in the machine file. The kernel can load it with vector
/// loads of that width, and a pointer with less alignment faults there.
static inline int vx_launch_param_aligns(const char *ptx, const char *entry,
                                         long *align, int max) {
  const char *open;
  const char *close;
  const char *p;
  int k = -1;

  if (!align || !vx_launch_entry_signature(ptx, entry, &open, &close)) {
    return 0;
  }
  for (p = open; p < close; ++p) {
    const char *end;
    const char *at;
    const char *ptr;
    if (strncmp(p, ".param", 6) != 0) {
      continue;
    }
    if (++k >= max) {
      break;
    }
    align[k] = 0;
    end = strchr(p + 6, ',');
    if (!end || end > close) {
      end = close;
    }
    ptr = strstr(p, ".ptr");
    at = strstr(p, ".align ");
    if (ptr && ptr < end && at && at < end) {
      align[k] = strtol(at + 7, NULL, 10);
    }
  }
  return 1;
}

/// The first parameter whose pointer has less alignment than `align` says, or
/// -1 when there is none. A view over memory from elsewhere can start at any
/// address, so this is checked before each launch.
static inline int vx_launch_misaligned(const vx_launch_params *params,
                                       const long *align, int count) {
  int k;
  for (k = 0; k < count && k < params->count; ++k) {
    uintptr_t v;
    if (align[k] <= 1) {
      continue;
    }
    memcpy(&v, params->params[k], sizeof v);
    if (v % (uintptr_t)align[k] != 0) {
      return k;
    }
  }
  return -1;
}

/// Whether the kernel takes the flag that a failed `assert` sets
/// (`assert_flag=1`).
///
/// Such a kernel takes one more parameter than the dispatch carries, after all
/// of them: a pointer to a 4-byte integer in device memory. The dispatch
/// library sets the integer to 0 before the launch. A failed assert prints its
/// message with the device's `printf`, sets the integer, and the kernel goes
/// on. After the launch, a value that is not 0 means that an assert failed, and
/// the library stops the program, as a failed assert on the host does. An
/// OpenCL or Level Zero device has no `abort` to stop the kernel itself.
static inline int vx_launch_takes_assert_flag(const void *payload,
                                              size_t payload_size) {
  const char *flag = vx_payload_field(payload, payload_size, "assert_flag=");
  return flag && strcmp(flag, "1") == 0;
}

/* The kernel of `payload` for an error message, in `out`: for example
   "vx_npu_kernel_3 (from pdl_chain at chain.vx:18)". The function and the
   line come from the `function=` and `source=` entries, so an error tells the
   programmer which `spawn` to look at. A payload without them gives the name
   of the kernel only. Returns `out`. */
static inline const char *vx_kernel_label(const void *payload,
                                          size_t payload_size, char *out,
                                          size_t size) {
  const char *name = payload ? (const char *)payload : "?";
  const char *fn = vx_payload_field(payload, payload_size, "function=");
  const char *at = vx_payload_field(payload, payload_size, "source=");
  if (fn && at) {
    snprintf(out, size, "%s (from %s at %s)", name, fn, at);
  } else if (fn) {
    snprintf(out, size, "%s (from %s)", name, fn);
  } else if (at) {
    snprintf(out, size, "%s (at %s)", name, at);
  } else {
    snprintf(out, size, "%s", name);
  }
  return out;
}

/* One size of a launch shape, from `text`: `$j` is the `i32` launch value j,
   which the compiled code puts after the kernel's `num_args` arguments, and a
   number is that size. Moves `*text` past the entry and its comma. Returns -1
   when launch value j is not an `i32`. */
static inline long vx_launch_size(const char **text, void *const *device_args,
                                  const int32_t *arg_tags, int64_t num_args) {
  char *end = NULL;
  long value;
  if (**text == '$') {
    long j = strtol(*text + 1, &end, 10);
    /* A shape has at most four sizes. */
    if (j < 0 || j > 3 || arg_tags[num_args + j] != 4) {
      return -1;
    }
    value = *(const int32_t *)device_args[num_args + j];
  } else {
    value = strtol(*text, &end, 10);
  }
  *text = end;
  if (**text == ',') {
    ++*text;
  }
  return value;
}

/* The trip count of a region's grid-strided loop, from the text of its
   `launch=` entry, or NULL when the payload has none. The text is a number,
   or `$j` for launch value j when the loop's bounds are known only at run
   time. A two-level region gives `B,T`, and then this returns B and writes T
   to `threads`. Otherwise `threads` is 0. Returns 0 when there is no
   `launch=` entry, and -1 when launch value j is not an `i32`. */
static inline long vx_launch_trip_from(const char *launch_spec,
                                       void *const *device_args,
                                       const int32_t *arg_tags,
                                       int64_t num_args, long *threads) {
  const char *at = launch_spec;
  long trip;
  *threads = 0;
  if (!at) {
    return 0;
  }
  trip = vx_launch_size(&at, device_args, arg_tags, num_args);
  if (trip >= 0 && *at) {
    *threads = vx_launch_size(&at, device_args, arg_tags, num_args);
  }
  return trip;
}

/* vx_launch_trip_from, with the `launch=` entry of `payload`. */
static inline long vx_launch_trip(const void *payload, size_t payload_size,
                                  void *const *device_args,
                                  const int32_t *arg_tags, int64_t num_args,
                                  long *threads) {
  return vx_launch_trip_from(vx_payload_field(payload, payload_size, "launch="),
                             device_args, arg_tags, num_args, threads);
}

/* The launch shape of a region, from the text of the payload's `grid=` and
   `block=` entries, which the `across` loops give (#252). Either text is NULL
   when the payload has no such entry. `grid_loops` is 1 when the payload has
   a `grid_loops=` entry. Returns 1 and fills `grid` and `block`, 0 when the
   payload has no shape, or -1 with the reason in `why` when a size is not one
   a GPU can launch. A smaller launch would skip work, so the caller stops the
   program on -1. With `grid_loops`, a loop of blocks steps over the blocks of
   the grid, so any grid covers its passes: a grid size below 1 is 1, and one
   above what the GPU launches on that axis is that limit. */
static inline int vx_launch_shape_from(
    const char *grid_spec, const char *block_spec, int grid_loops,
    void *const *device_args, const int32_t *arg_tags, int64_t num_args,
    unsigned grid[3], unsigned *block, char *why, size_t why_size) {
  static const long limits[3] = {2147483647L, 65535L, 65535L};
  const char *at = grid_spec;
  const char *block_text = block_spec;
  if (!at || !block_text) {
    return 0;
  }
  for (int axis = 0; axis < 3; ++axis) {
    long n = *at ? vx_launch_size(&at, device_args, arg_tags, num_args) : 1;
    if (grid_loops) {
      n = n < 1 ? 1 : n > limits[axis] ? limits[axis] : n;
    } else if (n < 1 || n > limits[axis]) {
      snprintf(why, why_size,
               "grid axis %d has %ld blocks, and a GPU launches 1 to %ld on "
               "that axis",
               axis, n, limits[axis]);
      return -1;
    }
    grid[axis] = (unsigned)n;
  }
  long threads = vx_launch_size(&block_text, device_args, arg_tags, num_args);
  if (threads < 1 || threads > 1024) {
    snprintf(why, why_size,
             "a block of %ld threads, and a block holds 1 to 1024 threads",
             threads);
    return -1;
  }
  *block = (unsigned)threads;
  return 1;
}

/* vx_launch_shape_from, with the `grid=`, `block=` and `grid_loops=` entries
   of `payload`. */
static inline int vx_launch_shape(const void *payload, size_t payload_size,
                                  void *const *device_args,
                                  const int32_t *arg_tags, int64_t num_args,
                                  unsigned grid[3], unsigned *block, char *why,
                                  size_t why_size) {
  const char *grid_spec = vx_payload_field(payload, payload_size, "grid=");
  const char *block_spec = vx_payload_field(payload, payload_size, "block=");
  if (!grid_spec || !block_spec) {
    return 0;
  }
  return vx_launch_shape_from(
      grid_spec, block_spec,
      vx_payload_field(payload, payload_size, "grid_loops=") != NULL,
      device_args, arg_tags, num_args, grid, block, why, why_size);
}

#endif /* VX_KERNEL_LAUNCH_H */
