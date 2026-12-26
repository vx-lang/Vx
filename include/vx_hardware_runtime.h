#ifndef VX_HARDWARE_RUNTIME_H
#define VX_HARDWARE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>  /* vx_memref_view_bytes: fprintf */
#include <stdlib.h> /* vx_payload_topology: strtol */
#include <string.h> /* vx_payload_field: strlen, memcmp, memchr */

#ifdef __cplusplus
extern "C" {
#endif

/// What the program's machine model claimed about host access to the space a
/// transfer is staging into, passed as the `space_access` argument below.
///
/// The runtime cannot work this out for itself, and the compiler cannot decide
/// it alone either. `managed:` describes the machine the program was *declared*
/// against, while whether a device is actually present is known only here --
/// the same staged program is meant to run on a box with one and a box without.
/// So the model's claim travels down and the backend that knows which machine
/// this is compares the two.
typedef enum {
  /// The caller does not know. Nothing is checked. The remote worker passes
  /// this because the mode is not carried on the wire yet.
  VX_SPACE_ACCESS_UNKNOWN = 0,
  /// Declared `managed: explicit`: the model says movement in and out needs an
  /// explicit transfer, so device memory is what the program expects.
  VX_SPACE_ACCESS_EXPLICIT = 1,
  /// Declared `managed: cached`, or declaring nothing. The model says the host
  /// may read this space. Staging it as device memory contradicts that, and the
  /// contradiction surfaces as a host load of a device pointer somewhere later.
  VX_SPACE_ACCESS_HOST_READABLE = 2
} vx_space_access;

/// 1. Memory Transfer Operations
/// Allocates memory in the target topology's address space and optionally
/// copies data. Fulfills Vx `.to_device(Topology)` requests.
///
/// `space_access` is a `vx_space_access`. A backend that hands out memory the
/// host cannot read must refuse, or at least complain, when it is told the
/// program believes otherwise -- see the note in cuda_dispatch.cpp.
///
/// For `VX_TOPO_CPU`, the memory must come from `malloc`. A program can free a
/// tensor in CPU memory with `free`, for example when a function returns it.
void *vx_plugin_alloc_and_transfer(size_t bytes, void *host_ptr,
                                   uint32_t topology_id, uint32_t space_access);

/// As `vx_plugin_alloc_and_transfer`, for `transfer_async`: a device may still
/// copy when this returns. Each later use of the result waits for the copy. The
/// caller may free `host_ptr` when this returns.
void *vx_plugin_alloc_and_transfer_async(size_t bytes, void *host_ptr,
                                         uint32_t topology_id,
                                         uint32_t space_access);

/// Per-argument ABI tag layout, produced by abiTagForType/LaunchOpLowering in
/// src/dialect/VxLowering.cpp.
///
///   bits [7:0]    kind -- 0 for a memref descriptor, otherwise the scalar's
///                 own type code (the values below)
///   bits [15:8]   element type code, memref arguments only
///   bits [23:16]  rank, memref arguments only
///   bit  [24]     slot: the argument is storage holding a descriptor, and the
///                 element type and rank above describe that descriptor
///
/// A consumer that only reconstructs the calling convention must mask with
/// VX_ABI_KIND: the low byte is the original encoding, so tag == 0 still means
/// "pass a pointer" and the libffi mapping is unchanged.
///
/// Rank and element type are what let a runtime interpret the descriptor it was
/// handed. Without them a plugin can only guess, which is why the Apple path
/// hardcodes float and rank 2. Shapes need not be transmitted separately --
/// they live in the descriptor, and rank is what makes them readable.
///
/// The slot bit distinguishes the two things a memref argument can be. An
/// ordinary buffer argument is read and written in place. A slot -- MLIR
/// `memref<memref<...>>` -- is where a kernel publishes a result it allocated
/// itself, as `c = a @ b` does. Taken verbatim a slot is a rank-0 memref with
/// no scalar element type, which is byte-identical to the opaque-pointer
/// encoding; a plugin substituting for the kernel would have no way to tell it
/// must allocate and write a descriptor there, nor of what shape. Use
/// vx_memref_aligned() to reach the descriptor a slot holds.
#define VX_ABI_KIND(tag) ((tag) & 0xFF)
#define VX_ABI_ELEM(tag) (((tag) >> 8) & 0xFF)
#define VX_ABI_RANK(tag) (((tag) >> 16) & 0xFF)
#define VX_ABI_IS_SLOT(tag) (((tag) >> 24) & 1)
#define VX_ABI_SLOT_BIT (1 << 24)
#define VX_ABI_MEMREF_TAG(elem, rank)                                          \
  (((int32_t)(rank) << 16) | ((int32_t)(elem) << 8))
#define VX_ABI_SLOT_TAG(elem, rank)                                            \
  (VX_ABI_SLOT_BIT | VX_ABI_MEMREF_TAG(elem, rank))

/// The largest rank a consumer must be able to hold.
///
/// The tag's rank field is eight bits wide, so 255 is what it can *encode*;
/// this is what a runtime is required to *accept*. The distinction matters
/// where rank arrives from outside the process and then indexes an array --
/// runtime/vx_wire.h decodes a rank off a socket -- because an unchecked value
/// there writes past whatever it indexes. Bounding it once, here, means the
/// check reads the same in every consumer instead of each inventing a limit.
///
/// Eight is chosen against what the compiler emits (rank 1 and 2 today) with
/// room for the batched and blocked layouts a serving program would add.
/// Raising it is a recompile; a memref that exceeds it is refused, never
/// truncated.
#define VX_ABI_MAX_RANK 8

enum {
  VX_ABI_KIND_MEMREF = 0,
  VX_ABI_KIND_I1 = 1,
  VX_ABI_KIND_I8 = 2,
  VX_ABI_KIND_I16 = 3,
  VX_ABI_KIND_I32 = 4,
  VX_ABI_KIND_I64 = 5,
  VX_ABI_KIND_F32 = 6,
  VX_ABI_KIND_F64 = 7
};

/// Element type codes. The first eight coincide with the scalar kinds above;
/// f16 and bf16 exist only as element types today, since a by-value half has no
/// libffi type.
enum {
  VX_DTYPE_UNKNOWN = 0,
  VX_DTYPE_I1 = 1,
  VX_DTYPE_I8 = 2,
  VX_DTYPE_I16 = 3,
  VX_DTYPE_I32 = 4,
  VX_DTYPE_I64 = 5,
  VX_DTYPE_F32 = 6,
  VX_DTYPE_F64 = 7,
  VX_DTYPE_F16 = 8,
  VX_DTYPE_BF16 = 9
};

/// The largest value vx_dtype_bytes returns. vx_remote_stage_empty sends one
/// zero element of this size for an empty view, so raise this when you add a
/// larger element type.
#define VX_DTYPE_MAX_BYTES 8

static inline size_t vx_dtype_bytes(int32_t code) {
  switch (code) {
  case VX_DTYPE_I1:
  case VX_DTYPE_I8:
    return 1;
  case VX_DTYPE_I16:
  case VX_DTYPE_F16:
  case VX_DTYPE_BF16:
    return 2;
  case VX_DTYPE_I32:
  case VX_DTYPE_F32:
    return 4;
  case VX_DTYPE_I64:
  case VX_DTYPE_F64:
    return 8;
  default:
    return 0;
  }
}

static inline const char *vx_dtype_name(int32_t code) {
  switch (code) {
  case VX_DTYPE_I1:
    return "i1";
  case VX_DTYPE_I8:
    return "i8";
  case VX_DTYPE_I16:
    return "i16";
  case VX_DTYPE_I32:
    return "i32";
  case VX_DTYPE_I64:
    return "i64";
  case VX_DTYPE_F32:
    return "f32";
  case VX_DTYPE_F64:
    return "f64";
  case VX_DTYPE_F16:
    return "f16";
  case VX_DTYPE_BF16:
    return "bf16";
  default:
    return "?";
  }
}

/// A ranked memref descriptor is {allocated, aligned, offset, sizes[rank],
/// strides[rank]}. Sizes therefore begin after two pointers and the offset.
static inline const int64_t *vx_memref_sizes(const void *desc) {
  return (const int64_t *)((const char *)desc + 2 * sizeof(void *) +
                           sizeof(int64_t));
}

static inline const int64_t *vx_memref_strides(const void *desc, int32_t rank) {
  return vx_memref_sizes(desc) + rank;
}

/// The data pointer a descriptor points at. For a slot argument
/// (VX_ABI_IS_SLOT) this is the descriptor the slot holds, not element data.
///
/// This is the *base*: the first element sits `offset` elements further on, and
/// a view into a larger buffer has a non-zero offset. Use vx_memref_data() to
/// get the element the descriptor's index [0,...] refers to.
static inline void *vx_memref_aligned(const void *desc) {
  return ((void *const *)desc)[1];
}

/// Elements between the aligned base and the first element of this view.
static inline int64_t vx_memref_offset(const void *desc) {
  return *(const int64_t *)((const char *)desc + 2 * sizeof(void *));
}

/// Where a descriptor's elements actually start.
static inline void *vx_memref_data(const void *desc, int32_t dtype) {
  return (char *)vx_memref_aligned(desc) +
         vx_memref_offset(desc) * (int64_t)vx_dtype_bytes(dtype);
}

/// Why vx_memref_view_span could not give the bytes of a view.
enum {
  VX_VIEW_OK = 0,
  VX_VIEW_UNKNOWN_ELEMENT,   /* the element type code has no size */
  VX_VIEW_NEGATIVE,          /* a size or a stride is negative */
  VX_VIEW_TOO_MANY_ELEMENTS, /* the span is 2^64 elements or more */
  VX_VIEW_TOO_MANY_BYTES     /* the span is 2^64 bytes or more */
};

/// Set `*bytes` to the bytes from a view's first element to one past the last
/// element it can reach: `(1 + sum((sizes[d] - 1) * strides[d])) * element
/// size`. That is 0 for an empty view.
///
/// Returns VX_VIEW_OK, or the reason the view has no such size. For
/// VX_VIEW_NEGATIVE, `*dim` is the dimension. Prints nothing, so a worker can
/// refuse a descriptor that came over the wire.
static inline int vx_memref_view_span(const int64_t *sizes,
                                      const int64_t *strides, int32_t rank,
                                      int32_t elem, uint64_t *bytes,
                                      int32_t *dim) {
  uint64_t last = 0; /* the index of the last element the view reaches */
  uint64_t count;
  int empty = 0;
  if (vx_dtype_bytes(elem) == 0) {
    return VX_VIEW_UNKNOWN_ELEMENT;
  }
  for (int32_t d = 0; d < rank; ++d) {
    if (sizes[d] < 0 || strides[d] < 0) {
      *dim = d;
      return VX_VIEW_NEGATIVE;
    }
    empty |= sizes[d] == 0;
  }
  if (empty) {
    *bytes = 0;
    return VX_VIEW_OK;
  }
  for (int32_t d = 0; d < rank; ++d) {
    uint64_t step;
    if (__builtin_mul_overflow((uint64_t)(sizes[d] - 1), (uint64_t)strides[d],
                               &step) ||
        __builtin_add_overflow(last, step, &last)) {
      return VX_VIEW_TOO_MANY_ELEMENTS;
    }
  }
  if (__builtin_add_overflow(last, (uint64_t)1, &count)) {
    return VX_VIEW_TOO_MANY_ELEMENTS;
  }
  if (__builtin_mul_overflow(count, (uint64_t)vx_dtype_bytes(elem), bytes)) {
    return VX_VIEW_TOO_MANY_BYTES;
  }
  return VX_VIEW_OK;
}

/// The bytes from a view's first element to one past the last element it can
/// reach, as vx_memref_view_span gives them. Returns 0 for an empty view.
///
/// Use this to copy a view, not `sizes[0] * strides[0]`. That product is
/// correct only for a dense row-major view. A transposed view reaches more
/// elements, and a view with padded rows reaches fewer.
///
/// Stops the program for an element type that the runtime cannot copy. The
/// compiler writes code 0 for `index`, pointers and other types that it does
/// not list, so a valid program can get this.
///
/// Also stops the program for a negative size, a negative stride or a span that
/// does not fit in 64 bits. The compiler makes none of these, so the descriptor
/// is broken.
static inline uint64_t vx_memref_view_bytes(const int64_t *sizes,
                                            const int64_t *strides,
                                            int32_t rank, int32_t elem) {
  uint64_t bytes = 0;
  int32_t d = 0;
  switch (vx_memref_view_span(sizes, strides, rank, elem, &bytes, &d)) {
  case VX_VIEW_OK:
    return bytes;
  case VX_VIEW_UNKNOWN_ELEMENT:
    fprintf(stderr,
            "[Vx] FATAL: the runtime cannot copy a tensor with the element "
            "type code %d, because it does not know the size of the element. "
            "The compiler writes code 0 for index and pointer elements\n",
            elem);
    break;
  case VX_VIEW_NEGATIVE:
    fprintf(stderr,
            "[Vx] FATAL: dimension %d of a tensor view has the negative "
            "%s %lld\n",
            d, sizes[d] < 0 ? "size" : "stride",
            (long long)(sizes[d] < 0 ? sizes[d] : strides[d]));
    break;
  case VX_VIEW_TOO_MANY_ELEMENTS:
    fprintf(stderr, "[Vx] FATAL: a tensor view spans 2^64 elements or more\n");
    break;
  default:
    fprintf(stderr, "[Vx] FATAL: a tensor view spans 2^64 bytes or more\n");
    break;
  }
  abort();
}

/// Write a contiguous row-major descriptor for `data` into `desc`.
///
/// The counterpart of the reads above, for a plugin that computed a result
/// itself and must hand it back the way the outlined kernel would have: the
/// kernel's `memref.alloc` + `memref.store` through the slot becomes an
/// allocation plus this descriptor. Strides are derived row-major because that
/// is the layout the compiler's own allocation has.
static inline void vx_memref_write_desc(void *desc, void *data, int32_t rank,
                                        const int64_t *sizes) {
  void **ptrs = (void **)desc;
  int64_t *fields;
  int64_t stride;
  int32_t d;

  ptrs[0] = data; /* allocated */
  ptrs[1] = data; /* aligned   */
  fields = (int64_t *)((char *)desc + 2 * sizeof(void *));
  fields[0] = 0; /* offset */

  for (d = 0; d < rank; ++d) {
    fields[1 + d] = sizes[d];
  }
  stride = 1;
  for (d = rank - 1; d >= 0; --d) {
    fields[1 + rank + d] = stride;
    stride *= sizes[d];
  }
}

/// Where the text part of a payload ends: the offset of the first byte that is
/// not part of a NUL-terminated entry.
///
/// The payload is the kernel name, then `key=value` entries, and -- when a
/// device image is too large or too binary to ride in one entry -- a section
/// after them. An entry of zero length ends the walk, so a reader that stops
/// here never reads an image byte as the start of a key. A payload with no
/// section ends at `payload_size`.
static inline size_t vx_payload_text_end(const void *payload,
                                         size_t payload_size) {
  if (!payload || payload_size == 0) {
    return 0;
  }
  const char *base = (const char *)payload;

  /* memchr rather than a byte loop, for the reason vx_payload_field uses it: an
     `image=` entry holds a whole module's PTX, and a text-only payload has to
     walk past all of it to find out there is no section. */
  const char *name_end = (const char *)memchr(base, '\0', payload_size);
  if (!name_end) {
    return payload_size; /* unterminated: there is no section to find */
  }
  size_t pos = (size_t)(name_end - base) + 1;

  while (pos < payload_size) {
    const char *entry = base + pos;
    const char *end = (const char *)memchr(entry, '\0', payload_size - pos);
    if (!end) {
      return payload_size; /* unterminated: there is no section to find */
    }
    if (end == entry) {
      return pos + 1; /* the empty entry: the section starts after it */
    }
    pos = (size_t)(end - base) + 1;
  }

  return payload_size;
}

/// Look up a `key=` entry in a dispatch payload.
///
/// The payload is a NUL-separated blob, bounded by the `payload_size` argument
/// of vx_plugin_dispatch_async: the first entry is the kernel name, and any
/// further entries are `key=value`. Reading the payload as a `const char *`
/// therefore still yields the kernel name, so a consumer that ignores this
/// function behaves as it always did.
///
/// `key` includes the `=` (e.g. "kind="). Returns a pointer to the value, still
/// within the blob and NUL-terminated, or NULL when absent. An entry whose
/// value is empty (the entry is exactly the key, like `abi=`) returns a pointer
/// to its terminating NUL rather than NULL, so a caller can tell present from
/// absent. A zero size means a producer that predates the extension: report
/// absence rather than reading a length that was never written.
///
/// The entries the compiler writes today, in the order it writes them: `abi=`
/// (the payload format version, see `VX_PAYLOAD_ABI`), `kind=` (what the kernel
/// computes, "matmul", so a plugin can route it to a vendor library instead of
/// guessing from buffer shapes -- which cannot be done for square operands,
/// where every operand assignment conforms), `roles=`, `outkind=`, `topo=` (the
/// dispatch id, decoded by vx_payload_topology), `toponame=`, `offload=`,
/// `arch=` (the `arch:` of a declared topology), `grid=`, `block=`
/// and `grid_loops=` (the launch shape of an `across` kernel, vx_launch_shape),
/// `host_blocks=` (the host copy shares the blocks of axis x among the host's
/// workers, vx_host_worker_count_for), `launch=`, `host_split=` (the host copy
/// runs one worker's slice of the loop, vx_host_worker_count_for), `coop=`,
/// `function=` and `source=` (the Vx function and the `file:line` of the
/// `spawn`, which a runtime error names, vx_kernel_label), `assert_flag=` (the
/// kernel takes a flag that a failed `assert` sets,
/// vx_launch_takes_assert_flag), `format=` (what the image is: `ptx`, `spirv`,
/// or `msl` for the Apple GPU), and `image=` (a device image that is text,
/// which means PTX or MSL).
///
/// Every entry is optional to a reader, and that is what let each of them land
/// without breaking a consumer that predates it. `kind=` absent means
/// unclassified, which is not an error: the kernel takes the ordinary path. A
/// `format=` entry with no `image=` says the image is in the section.
///
/// A payload may also carry a binary device image in a section after the
/// entries, which vx_payload_section reads. That is where a SPIR-V image goes:
/// its first word holds NUL bytes, which would end an `image=` entry early. The
/// empty entry just before the section ends this walk, so a lookup never reads
/// an image byte as the start of a key.
///
/// One more key is read but not written yet: `chip=`, the PTX target, which
/// cuda_dispatch.cpp takes `sm_80` for when it is absent.
static inline const char *
vx_payload_field(const void *payload, size_t payload_size, const char *key) {
  if (!payload || payload_size == 0 || !key) {
    return NULL;
  }

  const char *base = (const char *)payload;
  size_t key_len = strlen(key);
  /* When the last byte is NUL, a NUL ends each entry inside the blob. Then a
     match can return before the walk finds the end of its entry, and finding
     `image=` does not read the whole image. */
  const int terminated = base[payload_size - 1] == '\0';

  /* Skip the kernel name, then walk the remaining NUL-terminated entries.
     memchr rather than a byte loop: an `image=` entry holds a whole module's
     PTX, and looking up a field that is absent walks all of it, on every
     launch. */
  const char *name_end = (const char *)memchr(base, '\0', payload_size);
  if (!name_end) {
    return NULL;
  }
  size_t pos = (size_t)(name_end - base) + 1;

  while (pos < payload_size) {
    const char *entry = base + pos;
    size_t remaining = payload_size - pos;
    if (terminated && remaining > key_len && memcmp(entry, key, key_len) == 0) {
      return entry + key_len;
    }
    const char *end = (const char *)memchr(entry, '\0', remaining);
    if (!end) {
      /* Unterminated: refuse rather than read past the blob. */
      return NULL;
    }
    size_t len = (size_t)(end - entry);
    if (len == 0) {
      /* The empty entry that ends the text part. Stop here rather than walk on:
         what follows is the section's bytes, not entries, so reading them as
         keys would make an answer depend on the image. */
      return NULL;
    }
    /* `len >= key_len`, not `>`: an entry that is exactly the key (an empty
       value, like `abi=`) still matches, so a consumer can tell "present but
       empty" from "absent" -- the promise vx_payload_abi makes. */
    if (len >= key_len && memcmp(entry, key, key_len) == 0) {
      return entry + key_len;
    }
    pos += len + 1;
  }

  return NULL;
}

/// The payload format version the compiler stamps as `abi=`.
///
/// A dispatch library that meets a version it does not know refuses rather than
/// guessing: a key it ignores is harmless, a value it misreads is not. The
/// `vx_plugin_*` interface below is not frozen, and this key is what makes
/// changing it safe (docs/gpu_backends.md, "Shared work before a second
/// backend", item 2).
#define VX_PAYLOAD_ABI 1

/// The `abi=` entry as a number, or -1 when the payload carries none.
///
/// -1 is a producer that predates the key, which a consumer must read as the
/// oldest format rather than as a violation: nothing stamped a version before
/// `VX_PAYLOAD_ABI` existed. A version that is present but not a decimal number
/// is malformed and also answers -1, so a consumer that wants to tell the two
/// apart asks vx_payload_field for "abi=" itself.
static inline int32_t vx_payload_abi(const void *payload, size_t payload_size) {
  const char *value = vx_payload_field(payload, payload_size, "abi=");
  if (!value || value[0] == '\0') {
    return -1;
  }
  int32_t version = 0;
  for (const char *p = value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return -1;
    }
    if (version > (INT32_MAX - (*p - '0')) / 10) {
      return -1; /* Refuse rather than wrap. */
    }
    version = version * 10 + (*p - '0');
  }
  return version;
}

/// The device image the payload carries in its section, or a negative code.
///
/// The section is a little-endian 64-bit length followed by that many bytes,
/// placed after the text part. It exists because a SPIR-V module's header
/// contains NUL bytes and so cannot ride in a NUL-terminated entry, and because
/// base64 inside a text format was the wrong answer to that
/// (docs/gpu_backends.md, "Shared work before a second backend", item 2).
///
/// Returns the image's length in bytes and points `out` at it. -1 means the
/// payload carries no section, which is what a producer that emits only text
/// entries (PTX today, in `image=`) answers. -2 means a section is present but
/// its length does not account for the rest of the payload: a truncated or
/// overlapping blob, which a consumer must refuse rather than read past. -3
/// means `out` was NULL, which is a caller bug and not a payload shape: it gets
/// its own answer so a NULL that was never passed anywhere cannot read as a
/// text-only payload.
///
/// The image's format is the `format=` entry, not a property of the section: a
/// consumer that meets a format it does not know refuses instead of guessing.
///
/// The section starts wherever the text part ended, so it need not be aligned.
/// A consumer that reads the image as `uint32_t` words -- SPIR-V's header --
/// has to copy it to an aligned buffer rather than cast `out`.
static inline int64_t
vx_payload_section(const void *payload, size_t payload_size, const void **out) {
  if (!out) {
    return -3;
  }
  if (!payload) {
    return -1;
  }

  size_t start = vx_payload_text_end(payload, payload_size);
  if (start == payload_size) {
    return -1;
  }

  const unsigned char *section = (const unsigned char *)payload + start;
  if (payload_size - start < 8) {
    return -2;
  }

  uint64_t length = 0;
  for (int i = 7; i >= 0; --i) {
    length = (length << 8) | section[i];
  }
  if (length != payload_size - start - 8) {
    return -2;
  }

  *out = section + 8;
  return (int64_t)length;
}

/// Topology id bands, mirroring `topology_dispatch_id` in src/arch.rs. An id is
/// a kind plus a device index, so `Topology::GPU[1]` is 501.
///
/// A plugin needs the *index* -- which of the devices it serves this launch is
/// for -- and decoding the band by hand in each backend would put the same
/// arithmetic in every one of them, to drift the first time a band moves. Hence
/// one decoder here, next to the producer it has to agree with.
#define VX_TOPO_CPU 0
#define VX_TOPO_NPU_BASE 100
#define VX_TOPO_ACCCORE_BASE 200
#define VX_TOPO_AMX 300
#define VX_TOPO_ANE 400
#define VX_TOPO_GPU_BASE 500
#define VX_TOPO_CPU_AVX512 600
#define VX_TOPO_CPU_NEON 700
// Network memory, as a `vx.transfer` target. Distinct bands rather than the
// shared 300 they used to answer, which was `VX_TOPO_AMX` -- a transfer into a
// peer's memory arrived indistinguishable from a request for Apple's matrix
// coprocessor, and the two network spaces were indistinguishable from each
// other (#348).
#define VX_TOPO_NIC_BASE 800
#define VX_TOPO_REMOTE_BASE 900
// Every hundred-wide kind band below 1000 is spoken for, so `spirv64`'s own
// device takes the band at 1000. It needs an id of its own because a backend
// has to be able to tell which accelerator an id is for: 500 means NVIDIA's
// GPU, and the CUDA library applies every pair it is given
// (`runtime/cuda_dispatch.cpp`), so it cannot be told that a SPIR-V device
// answers to 500. NUMA nodes move up one band to make room: node N is
// `VX_TOPO_NUMA_BASE + N`, and 899 is the largest node that still fits below
// the slice band.
//
// Slices hash into 2000..2999 and names declared in a machine file
// (`Topology DecodeWorker { .. }`) hash into 3000..INT32_MAX, mirroring
// `topology_dispatch_id`, `NUMA_DISPATCH_BASE` and `CUSTOM_DISPATCH_ID_BASE` in
// src/arch.rs. A name is the identity; the hash is a shortcut, which is why
// `toponame=` in the payload is what a plugin resolving a worker to an
// endpoint should key on.
#define VX_TOPO_SPIRV_BASE 1000
#define VX_TOPO_NUMA_BASE 1100
#define VX_TOPO_SLICE_BASE 2000
#define VX_TOPO_NAME_BASE 3000
#define VX_TOPO_BAND 100

/// The device ordinal within `base`'s band, or -1 when the id is not in it.
///
/// Returning -1 rather than 0 is the point: "not a GPU id" and "GPU 0" are
/// different answers, and a plugin that conflated them would set the current
/// device from a topology meant for other hardware.
static inline int vx_topology_device_index(int32_t topology_id, int32_t base) {
  if (topology_id < base || topology_id >= base + VX_TOPO_BAND) {
    return -1;
  }
  return (int)(topology_id - base);
}

/// The NUMA node an id names, or -1 when the id names no node.
///
/// This band is not `VX_TOPO_BAND` wide: node N is `VX_TOPO_NUMA_BASE + N` for
/// every node up to 899, so that the whole range fits below the slice band.
static inline int vx_topology_numa_node(int32_t topology_id) {
  if (topology_id < VX_TOPO_NUMA_BASE || topology_id >= VX_TOPO_SLICE_BASE) {
    return -1;
  }
  return (int)(topology_id - VX_TOPO_NUMA_BASE);
}

/// The `topo=` payload entry as an integer, or -1 when absent. Absence means a
/// producer predating the entry, not device 0.
static inline int32_t vx_payload_topology(const void *payload,
                                          size_t payload_size) {
  const char *value = vx_payload_field(payload, payload_size, "topo=");
  if (!value || value[0] == '\0') {
    return -1;
  }
  return (int32_t)strtol(value, NULL, 10);
}

/// 2. Asynchronous Execution
/// Takes the compiled binary payload embedded by the compiler and dispatches
/// it. `device_args[i]` points to the value of the i-th C-interface argument
/// and `arg_tags[i]` is its Vx ABI type tag (see the layout above); together
/// they let the runtime reconstruct the platform calling convention via libffi.
/// Returns a Future/Event ID immediately (Non-blocking).
uint64_t vx_plugin_dispatch_async(const void *binary_payload,
                                  size_t payload_size, void **device_args,
                                  const int32_t *arg_tags, int64_t num_args);

/// 2.5. Temporary Flat Execution (Pending Issue #31 MLIR Migration)
uint64_t vx_plugin_dispatch_async_flat(float *xout, float *x, float *w, int n,
                                       int d);

/// 3. Synchronization
/// Blocks the host CPU until the specific execution completes.
/// Called when a `Verified<T>` or `Pinned<T>` is explicitly read by the host.
void vx_plugin_await_future(uint64_t future_id);

/// 4. Memory Lifecycle & Teardown
/// Device to Host read-back (fulfills `.to_host()`). `topology_id` names the
/// device being read from, for the same reason the allocation side takes one:
/// a backend is not required to be able to infer a device from an address.
int32_t vx_plugin_transfer_device_to_host(void *device_ptr, void *host_ptr,
                                          size_t bytes, uint32_t topology_id);

/// Device to device. Allocates in `dst_topology_id`'s memory, copies `bytes`
/// there from `src_device_ptr`, and returns the new pointer; the source is left
/// alone and is the caller's to free.
///
/// This is the edge a disaggregated placement is made of (#347): the KV cache
/// prefill produced on one device has to reach the device that decodes from it,
/// and no other entry point can express a movement whose two endpoints are both
/// devices. A backend with a single device answers it with a copy, so a program
/// that names the movement stays correct on a machine that does not need it.
void *vx_plugin_transfer_peer(void *src_device_ptr, uint32_t src_topology_id,
                              uint32_t dst_topology_id, size_t bytes);

/// Frees memory allocated on the device.
void vx_plugin_free(void *device_ptr, uint32_t topology_id);

/// The count of the passes that ended, for a kernel with code after a nest of
/// blocks. `site` names the `spawn`. Gives the count that the last launch of
/// `site` on this stream gave back, if it has at least `bytes`. Otherwise
/// allocates `bytes` and copies `zeros` into them. Each launch sets the count
/// back to 0, so a kept count is 0 too.
void *vx_plugin_arrivals_take(const void *site, size_t bytes, void *zeros,
                              uint32_t topology_id, uint32_t space_access);

/// Gives back a count from `vx_plugin_arrivals_take` after the launch, to keep
/// for the next launch of `site`.
void vx_plugin_arrivals_give(const void *site, void *count, size_t bytes,
                             uint32_t topology_id);

/// Frees the future/event ID after await completes.
void vx_plugin_release_future(uint64_t future_id);

/// 5. The Configuration & Lifecycle Escape Hatch (ioctl-style)
/// Allows the host to initialize drivers, teardown, or send custom
/// configurations.
int32_t vx_plugin_control(uint32_t opcode, void *payload);

// Standard Opcodes
#define VX_CTRL_INIT_DEVICE 0x01
#define VX_CTRL_SHUTDOWN 0x02
#define VX_CTRL_GET_DEVICE_COUNT                                               \
  0x03 // Returns number of valid Topology::NPU[i] indices
// A topology or memory space declared in a machine file is a local device.
// `payload` points to two int32_t: the declared id, then the id of the device
// it stands for -- 500 for `GPU[0]`, 1000 for a `spirv64` device. A declared id
// is a hash of its name, so without this a backend cannot tell that it names a
// GPU. Programs send it at the start of `main`. A name the fleet manifest lists
// is still remote. Returns 1 if kept.
#define VX_CTRL_LOCAL_DEVICE 0x04
// Wait until every launch on a topology has finished. `payload` points to the
// int32_t topology id. A backend may wait for more than that topology. A
// backend whose launches finish before they return ignores it, and the same
// goes for the two opcodes after it. An object from an older vxc sends it where
// vxc now sends VX_CTRL_WAIT_FOR_TENSORS or VX_CTRL_WAIT_FOR_THREAD.
#define VX_CTRL_WAIT 0x05
// Wait for each launch on a topology that writes the memory of some tensors.
// `payload` points to a `vx_wait_for_tensors`. A backend may wait for more, as
// for VX_CTRL_WAIT. A transfer over a `: shared` edge sends it before the CPU
// reads a tensor in place. A `pub fn` of a library for the Apple GPU sends it
// with its tensor parameters before it returns.
#define VX_CTRL_WAIT_FOR_TENSORS 0x06
// Wait for each launch on a topology that the calling thread made. `payload`
// points to the int32_t topology id. A backend may wait for more. A `pub fn`
// of a library for the Apple GPU sends it before it returns.
#define VX_CTRL_WAIT_FOR_THREAD 0x07
#define VX_CTRL_VENDOR_BASE 0x1000 // Vendors start their custom opcodes here

// The tensors of VX_CTRL_WAIT_FOR_TENSORS. `args` and `tags` hold `count`
// tensors, as `device_args` and `arg_tags` of vx_plugin_dispatch_async do.
typedef struct vx_wait_for_tensors {
  int32_t topology;
  int32_t count;
  void **args;
  const int32_t *tags;
} vx_wait_for_tensors;

#ifdef __cplusplus
}
#endif

#endif // VX_HARDWARE_RUNTIME_H
