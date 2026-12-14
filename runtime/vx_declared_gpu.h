//===- vx_declared_gpu.h - Which GPU a declared GPU topology is -*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A machine file can declare a GPU (`arch: nvptx64`). The program tells the
// CUDA library that it stands for GPU 0. A process that works on GPU r makes
// the context of GPU r current before its first call to Vx, so the first use of
// a declared GPU in the process chooses the GPU whose context is current. Every
// later use keeps that GPU, on every thread, so the memory and the kernels of a
// declared GPU stay on one GPU. This header holds that choice, so that a test
// can check it on a machine with no GPU (tests/runtime/kernel_launch_test.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef VX_DECLARED_GPU_H
#define VX_DECLARED_GPU_H

/* The GPU of a declared GPU topology. `chosen` is the GPU that an earlier use
   in the process chose, or -1 before the first use. `current` is the GPU whose
   context is current on the calling thread, or -1 when no context is current.
   `builtin` is the GPU that the program said the topology stands for. Only GPU
   0 follows the context. Another GPU is that GPU. */
static inline int vx_declared_gpu_for(int chosen, int current, int builtin) {
  if (builtin != 0) {
    return builtin;
  }
  if (chosen >= 0) {
    return chosen;
  }
  return current >= 0 ? current : 0;
}

#endif // VX_DECLARED_GPU_H
