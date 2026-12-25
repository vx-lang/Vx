/*===- vx_mlir_shims.c - Vx Compiler ------------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the Vx Project, under the Apache License v2.0 with LLVM            *|
|* Exceptions.                                                                *|
|* See LICENSE for license information.                                       *|
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception                    *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/
/* The half-precision memref printers MLIR does not export in the form emitted
 * code calls.
 *
 * `libmlir_runner_utils` exports printMemrefF32, F64, I32 and I64 both plainly
 * and packed as `_mlir_ciface_*`, but the half-precision printers ONLY packed
 * -- `nm` on MLIR 22 shows `_mlir_ciface_printMemrefBF16` and no plain
 * `printMemrefBF16`. Codegen emits the plain call, so a bf16 program could not
 * link, run, or emit an object. Its RUN line only emits MLIR, so nothing
 * noticed.
 *
 * `llvm.emit_c_interface` on the declaration does not fix it: MLIR then gives
 * the function a body and the ExecutionEngine wants `_mlir_printMemrefBF16`
 * instead, which no library exports either. Supplying the plain symbol here is
 * what closes it, and it belongs beside the runtime rather than in vx_std_core
 * -- the standard library has no MLIR dependency and should not gain one to
 * print a tensor.
 *
 * MLIR's unpacked convention for `memref<*xT>` passes (rank, pointer to the
 * ranked descriptor). The packed entry point takes a pointer to exactly that
 * pair.
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int64_t rank;
  void *descriptor;
} VxUnrankedMemRef;

extern void _mlir_ciface_printMemrefBF16(void *unranked);
extern void _mlir_ciface_printMemrefF16(void *unranked);
extern void _mlir_ciface_printMemrefI8(void *unranked);
extern void _mlir_ciface_printMemrefI16(void *unranked);

void printMemrefBF16(int64_t rank, void *descriptor) {
  VxUnrankedMemRef packed = {rank, descriptor};
  _mlir_ciface_printMemrefBF16(&packed);
}

void printMemrefF16(int64_t rank, void *descriptor) {
  VxUnrankedMemRef packed = {rank, descriptor};
  _mlir_ciface_printMemrefF16(&packed);
}

/* MLIR prints i8 as a character and reads unsigned values as signed.
 * It has no printers for 128-bit or 256-bit integers. Vx prints these
 * values as decimal numbers in the layout of MLIR's MemRefDataPrinter. */

typedef struct {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t sizes_and_strides[];
} VxRankedMemRef;

static void vx_print_spaces(int64_t count) {
  for (int64_t i = 0; i < count; ++i)
    putchar(' ');
}

/* The compiler sends only the element kinds that vx_print_element prints, so
 * any other kind is a compiler bug. The program stops in every build: an
 * `assert` is compiled out when NDEBUG is set, and the tensor would then print
 * wrong values or none. */
_Noreturn static void vx_no_element_printer(int bytes, int is_signed) {
  fprintf(stderr, "[Vx] FATAL: no printer for a %d-byte %s tensor element\n",
          bytes, is_signed ? "signed" : "unsigned");
  abort();
}

static void vx_print_wide_integer(const void *element, int bytes,
                                  int is_signed) {
  uint32_t words[8];
  int count = bytes / (int)sizeof(words[0]);
  memcpy(words, element, (size_t)bytes);

  /* Put the least significant word first on both byte orders. */
  const uint32_t one = 1;
  if (*(const unsigned char *)&one == 0) {
    for (int i = 0; i < count / 2; ++i) {
      uint32_t tmp = words[i];
      words[i] = words[count - 1 - i];
      words[count - 1 - i] = tmp;
    }
  }

  /* Negate in unsigned words so the smallest signed value also fits. */
  if (is_signed && (words[count - 1] >> 31)) {
    putchar('-');
    uint64_t carry = 1;
    for (int i = 0; i < count; ++i) {
      uint64_t value = (uint32_t)~words[i] + carry;
      words[i] = (uint32_t)value;
      carry = value >> 32;
    }
  }

  /* Each division gives nine decimal digits. A u256 has at most 78 digits. */
  const uint32_t base = 1000000000;
  uint32_t groups[9];
  int n = 0;
  do {
    uint64_t remainder = 0;
    for (int i = count - 1; i >= 0; --i) {
      uint64_t value = (remainder << 32) | words[i];
      words[i] = (uint32_t)(value / base);
      remainder = value % base;
    }
    groups[n++] = (uint32_t)remainder;
    while (count > 0 && words[count - 1] == 0)
      --count;
  } while (count > 0);

  printf("%" PRIu32, groups[--n]);
  while (n > 0)
    printf("%09" PRIu32, groups[--n]);
}

static void vx_print_element(const void *base, int64_t at, int bytes,
                             int is_signed) {
  if (bytes == 16 || bytes == 32) {
    vx_print_wide_integer((const unsigned char *)base + at * bytes, bytes,
                          is_signed);
    return;
  }
  if (is_signed) {
    if (bytes != 1)
      vx_no_element_printer(bytes, is_signed);
    printf("%d", (int)((const int8_t *)base)[at]);
    return;
  }
  switch (bytes) {
  case 1:
    printf("%u", (unsigned)((const uint8_t *)base)[at]);
    return;
  case 2:
    printf("%u", (unsigned)((const uint16_t *)base)[at]);
    return;
  case 4:
    printf("%" PRIu32, ((const uint32_t *)base)[at]);
    return;
  case 8:
    printf("%" PRIu64, ((const uint64_t *)base)[at]);
    return;
  }
  vx_no_element_printer(bytes, is_signed);
}

static void vx_print_data(const void *base, int bytes, int is_signed,
                          int64_t dim, int64_t rank, int64_t offset,
                          const int64_t *sizes, const int64_t *strides) {
  if (dim == 0) {
    vx_print_element(base, offset, bytes, is_signed);
    return;
  }
  printf("[");
  vx_print_data(base, bytes, is_signed, dim - 1, rank, offset, sizes + 1,
                strides + 1);
  if (sizes[0] <= 1) {
    printf("]");
    return;
  }
  printf(", ");
  if (dim > 1)
    printf("\n");
  for (int64_t i = 1; i + 1 < sizes[0]; ++i) {
    vx_print_spaces(rank - dim + 1);
    vx_print_data(base, bytes, is_signed, dim - 1, rank,
                  offset + i * strides[0], sizes + 1, strides + 1);
    printf(", ");
    if (dim > 1)
      printf("\n");
  }
  vx_print_spaces(rank - dim + 1);
  vx_print_data(base, bytes, is_signed, dim - 1, rank,
                offset + strides[0] * (sizes[0] - 1), sizes + 1, strides + 1);
  printf("]");
}

static void vx_print_memref(int64_t rank, void *descriptor, int bytes,
                            int is_signed) {
  const VxRankedMemRef *m = (const VxRankedMemRef *)descriptor;
  const int64_t *sizes = m->sizes_and_strides;
  const int64_t *strides = m->sizes_and_strides + rank;
  printf("Unranked Memref base@ = %p rank = %" PRId64 " offset = %" PRId64
         " sizes = [",
         m->aligned, rank, m->offset);
  for (int64_t i = 0; i < rank; ++i)
    printf(i ? ", %" PRId64 : "%" PRId64, sizes[i]);
  printf("] strides = [");
  for (int64_t i = 0; i < rank; ++i)
    printf(i ? ", %" PRId64 : "%" PRId64, strides[i]);
  printf("] data = \n");
  if (rank == 0)
    printf("[");
  vx_print_data(m->aligned, bytes, is_signed, rank, rank, m->offset, sizes,
                strides);
  if (rank == 0)
    printf("]");
  printf("\n");
  fflush(stdout);
}

void printMemrefI8(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 1, 1);
}

void printMemrefI16(int64_t rank, void *descriptor) {
  VxUnrankedMemRef packed = {rank, descriptor};
  _mlir_ciface_printMemrefI16(&packed);
}

void printMemrefU8(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 1, 0);
}

void printMemrefU16(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 2, 0);
}

void printMemrefU32(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 4, 0);
}

void printMemrefU64(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 8, 0);
}

void printMemrefI128(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 16, 1);
}

void printMemrefU128(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 16, 0);
}

void printMemrefI256(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 32, 1);
}

void printMemrefU256(int64_t rank, void *descriptor) {
  vx_print_memref(rank, descriptor, 32, 0);
}
