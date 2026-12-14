//===- kernel_launch_test.cpp - Marshalling to a kernel ---------*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Exercises runtime/vx_kernel_launch.h, which turns a dispatch's arguments into
// the parameter list a device entry point expects (#251).
//
// Worth testing away from a GPU because the failure is silent. A parameter list
// that is the wrong length or the wrong order still launches: `cuLaunchKernel`
// cannot check it against the kernel's signature, so the kernel reads its
// arguments from the wrong offsets and computes a plausible wrong answer, or
// reads a size out of a pointer field and walks off the buffer. Neither shows
// up as a failed launch.
//
// The expected counts are pinned against a real kernel: the placed region in
// tests/backend/pass/placed_kernel_four_operands.vx compiles to an entry with
// 28 parameters -- four rank-2 memrefs at seven each -- which
// tests/integration_test/device_image_test.rs reads off the emitted PTX and
// this file asserts from the ABI side.
//
// Driven by tests/integration_test/kernel_launch_test.rs.
//
//===----------------------------------------------------------------------===//

#include "../../runtime/vx_declared_gpu.h"
#include "../../runtime/vx_kernel_launch.h"
#include "../../runtime/vx_stream_policy.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

/// A ranked memref descriptor, laid out as MLIR's C interface passes it.
template <int Rank> struct Descriptor {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

using Desc2D = Descriptor<2>;

Desc2D make_2d(void *data, int64_t rows, int64_t cols) {
  Desc2D d{};
  d.allocated = data;
  d.aligned = data;
  d.offset = 0;
  d.sizes[0] = rows;
  d.sizes[1] = cols;
  d.strides[0] = cols;
  d.strides[1] = 1;
  return d;
}

/// The parameters are addresses into the caller's descriptors, so reading one
/// back is how a launch would read it.
int64_t as_i64(void *p) { return *(const int64_t *)p; }
void *as_ptr(void *p) { return *(void *const *)p; }

void widths() {
  check(vx_launch_param_width(VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2)) == 7,
        "a rank-2 memref is 2 pointers + offset + 2 sizes + 2 strides");
  check(vx_launch_param_width(VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 1)) == 5,
        "a rank-1 memref is five parameters");
  check(vx_launch_param_width(VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 0)) == 3,
        "a rank-0 memref is still allocated, aligned and offset");
  check(vx_launch_param_width(VX_ABI_KIND_F32) == 1, "a scalar is one");

  /* A slot has no descriptor yet -- refusing is the point, see #251. */
  check(vx_launch_param_width(VX_ABI_SLOT_TAG(VX_DTYPE_F32, 2)) == 0,
        "a publication slot cannot be marshalled");
}

/// Four rank-2 f32 memrefs, the signature a four-operand placed kernel has.
void the_four_operand_signature() {
  float qs[32 * 16], ks[64 * 16], os[32 * 16], vs[64 * 16];
  Desc2D q = make_2d(qs, 32, 16);
  Desc2D k = make_2d(ks, 64, 16);
  Desc2D o = make_2d(os, 32, 16);
  Desc2D v = make_2d(vs, 64, 16);

  void *descs[4] = {&q, &k, &o, &v};
  void *device_args[4] = {&descs[0], &descs[1], &descs[2], &descs[3]};
  int32_t tags[4] = {
      VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2), VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2),
      VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2), VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2)};

  vx_launch_params p;
  check(vx_launch_build_params(device_args, tags, 4, &p),
        "four rank-2 memrefs marshal");
  check(p.count == 28,
        "four rank-2 memrefs are 28 parameters, as the PTX declares");

  /* The first operand, field by field, in the order the entry declares them. */
  check(as_ptr(p.params[0]) == qs, "param 0 is the allocated pointer");
  check(as_ptr(p.params[1]) == qs, "param 1 is the aligned pointer");
  check(as_i64(p.params[2]) == 0, "param 2 is the offset");
  check(as_i64(p.params[3]) == 32, "param 3 is size[0]");
  check(as_i64(p.params[4]) == 16, "param 4 is size[1]");
  check(as_i64(p.params[5]) == 16, "param 5 is stride[0]");
  check(as_i64(p.params[6]) == 1, "param 6 is stride[1]");

  /* And the second starts where the first ended, rather than overlapping it. */
  check(as_ptr(p.params[7]) == ks, "the second operand starts at param 7");
  check(as_i64(p.params[10]) == 64, "the second operand's size[0] is its own");

  /* Nothing was copied: a parameter is an address inside the caller's
     descriptor, so a descriptor edited after marshalling is seen by the
     launch. This is what makes the list free to build, and it is also what
     makes a dangling descriptor fatal, so it should be stated somewhere that
     fails when it stops being true. */
  q.sizes[0] = 99;
  check(as_i64(p.params[3]) == 99, "parameters alias the descriptor");
}

void a_view_keeps_its_own_offset_and_strides() {
  float base[64 * 16];
  Desc2D v = make_2d(base, 8, 16);
  v.offset = 16 * 4; /* four rows in */
  v.strides[0] = 16;

  void *desc = &v;
  void *device_args[1] = {&desc};
  int32_t tags[1] = {VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2)};

  vx_launch_params p;
  check(vx_launch_build_params(device_args, tags, 1, &p), "a view marshals");
  check(p.count == 7, "a view is still seven parameters");
  check(as_ptr(p.params[0]) == base,
        "a view's pointer is the base, not the first element -- the offset is "
        "a separate parameter and adding it here would apply it twice");
  check(as_i64(p.params[2]) == 64, "the offset travels as itself");
  check(as_i64(p.params[5]) == 16, "and the row stride with it");
}

void scalars_pass_by_address() {
  int64_t n = 7;
  float alpha = 0.5f;
  void *device_args[2] = {&n, &alpha};
  int32_t tags[2] = {VX_ABI_KIND_I64, VX_ABI_KIND_F32};

  vx_launch_params p;
  check(vx_launch_build_params(device_args, tags, 2, &p), "scalars marshal");
  check(p.count == 2, "one parameter each");
  check(p.params[0] == &n && p.params[1] == &alpha,
        "a scalar parameter is the address of the value");
}

/// Every refusal, because each one is a launch that must not happen.
void refusals() {
  vx_launch_params p;

  {
    Desc2D d = make_2d(nullptr, 1, 1);
    void *desc = &d;
    void *device_args[1] = {&desc};
    int32_t tags[1] = {VX_ABI_SLOT_TAG(VX_DTYPE_F32, 2)};
    check(!vx_launch_build_params(device_args, tags, 1, &p),
          "a slot argument is refused rather than marshalled as a pointer");
  }
  {
    void *nothing = nullptr;
    void *device_args[1] = {&nothing};
    int32_t tags[1] = {VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2)};
    check(!vx_launch_build_params(device_args, tags, 1, &p),
          "an argument holding no descriptor is refused");
  }
  {
    void *device_args[1] = {nullptr};
    int32_t tags[1] = {VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 2)};
    check(!vx_launch_build_params(device_args, tags, 1, &p),
          "a null argument slot is refused");
  }
  {
    /* Twenty rank-3 memrefs is 180 parameters, past the cap. The refusal has
       to be whole: a list truncated at the cap launches, and the kernel reads
       the parameters that were never written. */
    Desc2D d = make_2d(nullptr, 1, 1);
    void *desc = &d;
    void *device_args[32];
    int32_t tags[32];
    for (int i = 0; i < 32; ++i) {
      device_args[i] = &desc;
      tags[i] = VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 3);
    }
    check(!vx_launch_build_params(device_args, tags, 32, &p),
          "a parameter list that would not fit is refused entirely");
    check(p.count == 0, "and reports no parameters rather than a prefix");
  }
}

/// The signature check that stands between a mismatch and a silent wrong
/// answer.
void entry_parameter_counting() {
  static const char kPtx[] =
      "//\n// Generated by LLVM NVPTX Back-End\n//\n\n"
      ".version 7.6\n.target sm_80\n.address_size 64\n\n"
      "\t// .globl\tvx_npu_kernel_0\n\n"
      ".visible .entry vx_npu_kernel_0(\n"
      "\t.param .u64 .ptr .align 1 vx_npu_kernel_0_param_0,\n"
      "\t.param .u64 vx_npu_kernel_0_param_1,\n"
      "\t.param .u64 vx_npu_kernel_0_param_2\n"
      ")\n"
      "{\n"
      "\t.reg .b64 \t%rd<4>;\n"
      "\tld.param.u64 \t%rd1, [vx_npu_kernel_0_param_0];\n"
      "\tret;\n"
      "}\n";

  check(vx_launch_entry_param_count(kPtx, "vx_npu_kernel_0") == 3,
        "the signature is counted, not every .param in the file");
  check(vx_launch_entry_param_count(kPtx, "vx_npu_kernel_1") == -1,
        "an entry that is not there is reported as absent");

  /* A prefix must not answer for a longer name, which starts mattering at the
     eleventh outlined region. */
  static const char kTwo[] = ".visible .entry vx_npu_kernel_10(\n"
                             "\t.param .u64 a,\n"
                             "\t.param .u64 b\n"
                             ")\n{\nret;\n}\n";
  check(vx_launch_entry_param_count(kTwo, "vx_npu_kernel_1") == -1,
        "`vx_npu_kernel_1` does not match `vx_npu_kernel_10`");
  check(vx_launch_entry_param_count(kTwo, "vx_npu_kernel_10") == 2,
        "but the full name does");

  check(vx_launch_entry_param_count(kPtx, nullptr) == -1, "no entry, no count");
  check(vx_launch_entry_param_count(nullptr, "x") == -1, "no PTX, no count");
}

/* A buffer whose space has `alignment: 16 B` has `.align 16` on its aligned
   pointer, the second field. A pointer that is not a multiple of 16 is found
   before the launch, by its parameter. */
void aligned_parameters() {
  static const char kPtx[] = ".visible .entry sum4(\n"
                             "\t.param .u64 .ptr .align 1 sum4_param_0,\n"
                             "\t.param .u64 .ptr .align 16 sum4_param_1,\n"
                             "\t.param .u64 sum4_param_2,\n"
                             "\t.param .u64 sum4_param_3,\n"
                             "\t.param .u64 sum4_param_4,\n"
                             "\t.param .u32 sum4_param_5\n"
                             ")\n{\n\tld.param.b64 %rd1, [sum4_param_1];\n}\n";
  long align[6];
  check(vx_launch_param_aligns(kPtx, "sum4", align, 6) == 1,
        "the entry is found");
  check(align[0] == 1 && align[1] == 16 && align[2] == 0 && align[5] == 0,
        "each parameter has the alignment of its `.ptr .align`, or 0");

  alignas(16) static float data[8];
  Descriptor<1> d{};
  d.allocated = data;
  d.aligned = data;
  d.sizes[0] = 8;
  d.strides[0] = 1;
  void *desc = &d;
  int32_t n = 8;
  void *args[2] = {&desc, &n};
  const int32_t tags[2] = {VX_ABI_MEMREF_TAG(VX_DTYPE_F32, 1), VX_ABI_KIND_I32};
  vx_launch_params params;
  check(vx_launch_build_params(args, tags, 2, &params) == 1,
        "the arguments are marshalled");
  check(vx_launch_misaligned(&params, align, 6) == -1,
        "a pointer at a multiple of 16 is aligned");
  d.aligned = data + 1;
  check(vx_launch_misaligned(&params, align, 6) == 1,
        "a pointer 4 bytes past it is not, and its parameter is found");
}

} // namespace

/// The launch shape of a region with `across` loops (#252): the payload names
/// the sizes. A size `$j` is the `i32` launch value
/// j, which comes after the kernel's arguments.
void launch_shapes() {
  int32_t rows = 7;
  int32_t none = 0;
  int64_t wide = 7;
  float data[4] = {};
  void *ptr = data;
  /* One kernel argument, then the launch values. */
  void *args[4] = {&ptr, &rows, &wide, &none};
  const int32_t tags[4] = {0, 4, 5, 4};
  unsigned grid[3] = {0, 0, 0};
  unsigned block = 0;
  char why[160] = "";

  const char shaped[] = "k\0grid=$0,2\0block=128\0";
  check(vx_launch_shape(shaped, sizeof shaped, args, tags, 1, grid, &block, why,
                        sizeof why) == 1,
        "a payload with grid= and block= has a shape");
  check(grid[0] == 7 && grid[1] == 2 && grid[2] == 1,
        "the grid is launch value 0, then 2, then 1 for the missing axis");
  check(block == 128, "the block is the number in block=");

  const char plain[] = "k\0launch=64\0";
  check(vx_launch_shape(plain, sizeof plain, args, tags, 1, grid, &block, why,
                        sizeof why) == 0,
        "a payload without grid= has no shape");

  const char big_block[] = "k\0grid=1\0block=2048\0";
  check(vx_launch_shape(big_block, sizeof big_block, args, tags, 1, grid,
                        &block, why, sizeof why) == -1 &&
            strstr(why, "1 to 1024 threads"),
        "a block of more than 1024 threads is refused");

  const char empty_grid[] = "k\0grid=0\0block=32\0";
  check(vx_launch_shape(empty_grid, sizeof empty_grid, args, tags, 1, grid,
                        &block, why, sizeof why) == -1 &&
            strstr(why, "grid axis 0 has 0 blocks"),
        "a grid axis with no blocks is refused");

  const char loops[] = "k\0grid=$2,100000\0block=32\0grid_loops=1\0";
  check(vx_launch_shape(loops, sizeof loops, args, tags, 1, grid, &block, why,
                        sizeof why) == 1 &&
            grid[0] == 1 && grid[1] == 65535,
        "with a loop of blocks, a grid axis of 0 blocks launches 1, and one "
        "above the limit the limit");

  const char not_i32[] = "k\0grid=$1\0block=32\0";
  check(vx_launch_shape(not_i32, sizeof not_i32, args, tags, 1, grid, &block,
                        why, sizeof why) == -1,
        "a launch value that is not an i32 is refused");
}

/// The trip of a grid-strided loop, from `launch=`: a number, `$j` for a loop
/// whose bounds are known only at run time, or `B,T` for a two-level region.
void launch_trips() {
  int32_t rows = 9000;
  int64_t wide = 9000;
  float data[4] = {};
  void *ptr = data;
  /* One kernel argument, then the launch values. */
  void *args[3] = {&ptr, &rows, &wide};
  const int32_t tags[3] = {0, 4, 5};
  long threads = -7;

  const char number[] = "k\0launch=64\0";
  check(vx_launch_trip(number, sizeof number, args, tags, 1, &threads) == 64 &&
            threads == 0,
        "launch=64 is a trip of 64 with no thread count");

  const char value[] = "k\0launch=$0\0";
  check(vx_launch_trip(value, sizeof value, args, tags, 1, &threads) == 9000 &&
            threads == 0,
        "launch=$0 is launch value 0, the first value after the arguments");

  const char two_level[] = "k\0launch=8,128\0";
  check(vx_launch_trip(two_level, sizeof two_level, args, tags, 1, &threads) ==
                8 &&
            threads == 128,
        "launch=8,128 is 8 blocks of 128 threads");

  const char none[] = "k\0abi=1\0";
  check(vx_launch_trip(none, sizeof none, args, tags, 1, &threads) == 0 &&
            threads == 0,
        "a payload without launch= has a trip of 0");

  const char not_i32[] = "k\0launch=$1\0";
  check(vx_launch_trip(not_i32, sizeof not_i32, args, tags, 1, &threads) == -1,
        "a launch value that is not an i32 gives -1");
}

/// The same shapes and trips from the text of the entries, which the CUDA
/// library reads once from a payload and keeps.
void launch_from_entry_text() {
  int32_t rows = 7;
  int64_t wide = 7;
  float data[4] = {};
  void *ptr = data;
  /* One kernel argument, then the launch values. */
  void *args[3] = {&ptr, &rows, &wide};
  const int32_t tags[3] = {0, 4, 5};
  unsigned grid[3] = {0, 0, 0};
  unsigned block = 0;
  char why[160] = "";

  check(vx_launch_shape_from("$0,2", "128", 0, args, tags, 1, grid, &block, why,
                             sizeof why) == 1 &&
            grid[0] == 7 && grid[1] == 2 && grid[2] == 1 && block == 128,
        "grid $0,2 and block 128 give a grid of 7x2x1 and a block of 128");
  check(vx_launch_shape_from(nullptr, "128", 0, args, tags, 1, grid, &block,
                             why, sizeof why) == 0,
        "no grid text means no shape");
  check(vx_launch_shape_from("4", nullptr, 0, args, tags, 1, grid, &block, why,
                             sizeof why) == 0,
        "no block text means no shape");
  check(vx_launch_shape_from("0", "32", 0, args, tags, 1, grid, &block, why,
                             sizeof why) == -1 &&
            strstr(why, "grid axis 0 has 0 blocks"),
        "without grid_loops, a grid axis of 0 blocks is refused");
  check(vx_launch_shape_from("0,100000", "32", 1, args, tags, 1, grid, &block,
                             why, sizeof why) == 1 &&
            grid[0] == 1 && grid[1] == 65535,
        "with grid_loops, a grid axis of 0 launches 1, and one above the "
        "limit launches the limit");
  check(vx_launch_shape_from("1", "$1", 0, args, tags, 1, grid, &block, why,
                             sizeof why) == -1,
        "a block size from a launch value that is not an i32 is refused");

  long threads = -7;
  check(vx_launch_trip_from("8,128", args, tags, 1, &threads) == 8 &&
            threads == 128,
        "launch text 8,128 is 8 blocks of 128 threads");
  check(vx_launch_trip_from("$0", args, tags, 1, &threads) == 7 && threads == 0,
        "launch text $0 is launch value 0");
  threads = -7;
  check(vx_launch_trip_from(nullptr, args, tags, 1, &threads) == 0 &&
            threads == 0,
        "no launch text is a trip of 0 with no thread count");
  check(vx_launch_trip_from("$1", args, tags, 1, &threads) == -1,
        "a launch value that is not an i32 gives -1");
}

/* With a stream set by the host program, a wait covers that stream, and a
   graph recording refuses a wait. Memory from cudaMallocAsync is freed in
   stream order, so a recording can hold its free. */
void caller_streams() {
  check(vx_wait_action_for(0, 0) == VX_WAIT_DEVICE,
        "with no stream, a wait covers the device");
  check(vx_wait_action_for(1, 0) == VX_WAIT_STREAM,
        "with a stream, a wait covers that stream");
  check(vx_wait_action_for(1, 1) == VX_WAIT_REFUSE,
        "a recording refuses a wait");
  check(vx_free_action_for(0, 0, 0) == VX_FREE_AFTER_DEVICE_WAIT,
        "with no stream, a free waits for the device");
  check(vx_free_action_for(0, 0, 1) == VX_FREE_ON_STREAM,
        "stream-ordered memory goes back on its stream after a reset to null");
  check(vx_free_action_for(1, 1, 1) == VX_FREE_ON_STREAM,
        "a recording holds the free of stream-ordered memory");
  check(vx_free_action_for(1, 0, 1) == VX_FREE_ON_STREAM,
        "stream-ordered memory is freed with no wait");
  check(vx_free_action_for(1, 0, 0) == VX_FREE_AFTER_STREAM_WAIT,
        "other memory waits for the stream before its free");
  check(vx_free_action_for(1, 1, 0) == VX_FREE_REFUSE,
        "a recording refuses a free that needs a wait");
}

/* The first use of a declared GPU in a process takes the GPU of the current
   context, or GPU 0. Every later use keeps it, on a thread with another context
   or with none. */
void declared_gpus() {
  check(vx_declared_gpu_for(-1, 3, 0) == 3,
        "the first use takes the GPU of the current context");
  check(vx_declared_gpu_for(-1, -1, 0) == 0,
        "the first use with no context current takes GPU 0");
  check(vx_declared_gpu_for(3, -1, 0) == 3,
        "a thread with no context keeps the first choice");
  check(vx_declared_gpu_for(3, 5, 0) == 3,
        "a thread with another GPU current keeps the first choice");
  check(vx_declared_gpu_for(3, 5, 2) == 2,
        "a declared GPU that stands for GPU 2 is GPU 2");
}

/// The words of a NUL-terminated SPIR-V string literal, padded to a whole word,
/// as `OpName` and `OpEntryPoint` both spell their name.
static std::vector<uint32_t> name_literal(const std::string &text_in) {
  std::string text = text_in;
  text.push_back('\0');
  while (text.size() % 4 != 0) {
    text.push_back('\0');
  }
  std::vector<uint32_t> words;
  for (size_t i = 0; i < text.size(); i += 4) {
    words.push_back((uint32_t)(unsigned char)text[i] |
                    ((uint32_t)(unsigned char)text[i + 1] << 8) |
                    ((uint32_t)(unsigned char)text[i + 2] << 16) |
                    ((uint32_t)(unsigned char)text[i + 3] << 24));
  }
  return words;
}

/// A SPIR-V module built word by word: the header, one `OpEntryPoint`, one
/// `OpFunction` with `params` `OpFunctionParameter`s, and the end.
///
/// Written out here rather than read from a compiled `.spv`, so the test does
/// not need the compiler: what is under test is the walk over the instruction
/// stream, and a module whose parameter count is known by construction is a
/// sharper statement about it than one whose count a comment claims.
///
/// `names` chooses which of the two shapes a real module comes in. `OpName` is
/// the debug name, and with it the module looks like what the compiler emits.
/// Without it the module is what `spirv-opt --strip-debug` leaves: entry points
/// and no names -- which is why the reader must not depend on the names.
///
/// `named_variable` adds an `OpName` for a different id carrying the same text,
/// which a real module can hold: a local variable may be called anything.
std::vector<uint32_t> make_spirv(const std::string &name, uint32_t params,
                                 uint32_t function_id = 7, bool names = true,
                                 bool named_variable = false) {
  std::vector<uint32_t> w;
  // Magic, version, generator, bound, schema.
  w.insert(w.end(),
           {0x07230203u, 0x00010000u, 0u, function_id + params + 8, 0u});

  auto instruction = [&w](uint32_t opcode,
                          std::initializer_list<uint32_t> words) {
    w.push_back(((uint32_t)(words.size() + 1) << 16) | opcode);
    w.insert(w.end(), words);
  };
  auto instruction_with_literal = [&w](uint32_t opcode,
                                       std::initializer_list<uint32_t> words,
                                       const std::vector<uint32_t> &literal) {
    w.push_back(((uint32_t)(words.size() + literal.size() + 1) << 16) | opcode);
    w.insert(w.end(), words);
    w.insert(w.end(), literal.begin(), literal.end());
  };

  /* OpEntryPoint: execution model GLCompute, the function it enters, the name
     the driver creates a kernel from, then the interface (none here). */
  instruction_with_literal(15u /* OpEntryPoint */,
                           {5u /* GLCompute */, function_id},
                           name_literal(name));

  /* Debug names, when this module carries them. OpName names any id, so a
     variable can carry the kernel's own name. */
  if (names) {
    instruction_with_literal(5u /* OpName */, {function_id},
                             name_literal(name));
  }
  if (named_variable) {
    instruction_with_literal(5u /* OpName */, {function_id + params + 5},
                             name_literal(name));
  }

  // OpFunction: result type, result id, control, function type.
  instruction(54u /* OpFunction */, {1u, function_id, 0u, 2u});
  for (uint32_t i = 0; i < params; ++i) {
    instruction(55u /* OpFunctionParameter */, {1u, function_id + 1 + i});
  }
  instruction(56u /* OpFunctionEnd */, {});
  return w;
}

/// The SPIR-V counterpart of the PTX signature scan, which a binary image
/// needs because there is no text to read.
///
/// The count it returns is compared with what the ABI produces before a launch.
/// Getting it wrong in the *permissive* direction -- reporting fewer than the
/// kernel takes -- is the dangerous one: it passes a check that then launches
/// with arguments the kernel reads past.
void spirv_parameter_counting() {
  auto module = make_spirv("vx_npu_kernel_0", 3);
  check(vx_launch_entry_param_count_spirv(module.data(), module.size() * 4,
                                          "vx_npu_kernel_0") == 3,
        "three OpFunctionParameter is three parameters");

  auto twenty_eight = make_spirv("vx_npu_kernel_0", 28);
  check(vx_launch_entry_param_count_spirv(twenty_eight.data(),
                                          twenty_eight.size() * 4,
                                          "vx_npu_kernel_0") == 28,
        "the four rank-2 operands' 28, as vx_launch_build_params counts them");

  auto none = make_spirv("vx_npu_kernel_0", 0);
  check(vx_launch_entry_param_count_spirv(none.data(), none.size() * 4,
                                          "vx_npu_kernel_0") == 0,
        "a function that takes none is zero, not absent");

  check(vx_launch_entry_param_count_spirv(module.data(), module.size() * 4,
                                          "vx_npu_kernel_1") == -1,
        "an entry that is not there is absent");

  /* A prefix must not answer for a longer name, the same trap the PTX scan
     has: `vx_npu_kernel_1` appears in `vx_npu_kernel_10`'s name. */
  auto ten = make_spirv("vx_npu_kernel_10", 2);
  check(vx_launch_entry_param_count_spirv(ten.data(), ten.size() * 4,
                                          "vx_npu_kernel_1") == -1,
        "`vx_npu_kernel_1` does not match `vx_npu_kernel_10`");
  check(vx_launch_entry_param_count_spirv(ten.data(), ten.size() * 4,
                                          "vx_npu_kernel_10") == 2,
        "but the full name does");

  /* A truncated module is refused rather than walked off the end. */
  check(vx_launch_entry_param_count_spirv(module.data(), 12,
                                          "vx_npu_kernel_0") == -1,
        "a module shorter than its header is refused");
  check(vx_launch_entry_param_count_spirv(module.data(), module.size() * 4 - 1,
                                          "vx_npu_kernel_0") == -1,
        "so is one whose last word is cut in half");

  /* And something that is not SPIR-V at all: PTX text, which is what the other
     counter takes. */
  static const char kPtx[] =
      ".version 7.6\n.visible .entry vx_npu_kernel_0()\n";
  check(vx_launch_entry_param_count_spirv(kPtx, sizeof(kPtx) - 1,
                                          "vx_npu_kernel_0") == -1,
        "a module without the magic number is refused");
  check(vx_launch_entry_param_count_spirv(nullptr, 0, "x") == -1,
        "no image, no count");
  check(vx_launch_entry_param_count_spirv(module.data(), module.size() * 4,
                                          nullptr) == -1,
        "no entry, no count");

  /* The entry point instruction is what the driver creates a kernel from, so
     it is what the count is read through. Everything below would fail if the
     count came from the debug names instead. */
  auto stripped = make_spirv("vx_npu_kernel_0", 3, 7, /*names=*/false);
  check(vx_launch_entry_param_count_spirv(stripped.data(), stripped.size() * 4,
                                          "vx_npu_kernel_0") == 3,
        "a module with no OpName still counts, which is what "
        "spirv-opt --strip-debug leaves");

  /* A variable may carry the kernel's own name. Reading the name and taking
     the last match would find the variable's id and then no function, and the
     launch would be refused as if the entry were absent. */
  auto variable = make_spirv("vx_npu_kernel_0", 3, 7, /*names=*/true,
                             /*named_variable=*/true);
  check(vx_launch_entry_param_count_spirv(variable.data(), variable.size() * 4,
                                          "vx_npu_kernel_0") == 3,
        "a variable named like the kernel does not change the count");

  /* Names alone are not an entry point: a module that has them and no
     OpEntryPoint enters nothing. */
  {
    std::vector<uint32_t> no_entrypoint;
    no_entrypoint.insert(no_entrypoint.end(),
                         {0x07230203u, 0x00010000u, 0u, 16u, 0u});
    auto push = [&no_entrypoint](uint32_t opcode,
                                 std::initializer_list<uint32_t> words) {
      no_entrypoint.push_back(((uint32_t)(words.size() + 1) << 16) | opcode);
      no_entrypoint.insert(no_entrypoint.end(), words);
    };
    std::vector<uint32_t> literal = name_literal("vx_npu_kernel_0");
    no_entrypoint.push_back(((uint32_t)(literal.size() + 2) << 16) |
                            5u /* OpName */);
    no_entrypoint.push_back(7u);
    no_entrypoint.insert(no_entrypoint.end(), literal.begin(), literal.end());
    push(54u /* OpFunction */, {1u, 7u, 0u, 2u});
    push(55u /* OpFunctionParameter */, {1u, 8u});
    push(56u /* OpFunctionEnd */, {});
    check(vx_launch_entry_param_count_spirv(no_entrypoint.data(),
                                            no_entrypoint.size() * 4,
                                            "vx_npu_kernel_0") == -1,
          "a module with a name and no OpEntryPoint has no entry");
  }
}

/* A kernel that can fail an assert takes a flag, and its payload says so. */
void assert_flags() {
  const char with[] = "k\0abi=1\0assert_flag=1\0format=spirv\0";
  check(vx_launch_takes_assert_flag(with, sizeof with),
        "a payload with assert_flag=1 asks for the flag");
  const char without[] = "k\0abi=1\0format=spirv\0";
  check(!vx_launch_takes_assert_flag(without, sizeof without),
        "a payload without assert_flag= does not");
}

/* An error names the Vx function and the line of the `spawn`, when the
   payload has them. */
void kernel_labels() {
  char out[128];
  const char both[] =
      "vx_npu_kernel_3\0abi=1\0function=pdl_chain\0source=chain.vx:18\0";
  check(strcmp(vx_kernel_label(both, sizeof both, out, sizeof out),
               "vx_npu_kernel_3 (from pdl_chain at chain.vx:18)") == 0,
        "a payload with function= and source= names both");
  const char function_only[] = "vx_npu_kernel_3\0abi=1\0function=pdl_chain\0";
  check(strcmp(vx_kernel_label(function_only, sizeof function_only, out,
                               sizeof out),
               "vx_npu_kernel_3 (from pdl_chain)") == 0,
        "a payload with function= only names the function");
  const char source_only[] = "vx_npu_kernel_3\0abi=1\0source=chain.vx:18\0";
  check(
      strcmp(vx_kernel_label(source_only, sizeof source_only, out, sizeof out),
             "vx_npu_kernel_3 (at chain.vx:18)") == 0,
      "a payload with source= only names the line");
  const char neither[] = "vx_npu_kernel_3\0abi=1\0format=ptx\0";
  check(strcmp(vx_kernel_label(neither, sizeof neither, out, sizeof out),
               "vx_npu_kernel_3") == 0,
        "a payload without them gives the name of the kernel");
  char small[8];
  check(strcmp(vx_kernel_label(both, sizeof both, small, sizeof small),
               "vx_npu_") == 0,
        "a label longer than the buffer is cut, and ends with a NUL");
}

int main() {
  widths();
  the_four_operand_signature();
  a_view_keeps_its_own_offset_and_strides();
  scalars_pass_by_address();
  refusals();
  entry_parameter_counting();
  spirv_parameter_counting();
  aligned_parameters();
  launch_shapes();
  launch_trips();
  launch_from_entry_text();
  caller_streams();
  declared_gpus();
  assert_flags();
  kernel_labels();

  if (failures != 0) {
    fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  printf("all kernel launch marshalling checks passed\n");
  return 0;
}
