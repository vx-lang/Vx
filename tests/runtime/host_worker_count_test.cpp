//===- host_worker_count_test.cpp - CPU workers of a kernel -----*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks how many CPU workers run a kernel, from the entries of its launch.
// More than one worker is correct only when the compiler split the loop of the
// kernel. Else each worker runs the whole loop, and the work is done many
// times.
//
// Driven by tests/integration_test/host_worker_count_test.rs, which allows 8
// workers with VX_HOST_THREADS=8.
//
//===----------------------------------------------------------------------===//

#include "../../runtime/vx_host_call.h"

#include <cstdint>
#include <cstdio>
#include <string>

static int failures = 0;

/// `entries` are the entries of the launch after the kernel's name, with a `|`
/// after each one. The kernel takes no arguments, and launch value 0 (`$0`) is
/// the i32 64.
static void expect_workers(const char *entries, int expected) {
  std::string payload = std::string("k|") + entries;
  for (char &c : payload) {
    if (c == '|') {
      c = '\0';
    }
  }
  int32_t passes = 64;
  void *args[1] = {&passes};
  const int32_t tags[1] = {4}; // an i32
  int workers =
      vx_host_worker_count_for(payload.data(), payload.size(), args, tags, 0);
  if (workers != expected) {
    fprintf(stderr, "FAIL: %s gives %d workers, not %d\n", entries, workers,
            expected);
    ++failures;
  }
}

int main() {
  // The passes can run in parallel, but the compiler did not split the loop.
  expect_workers("launch=64|", 1);
  expect_workers("launch=$0|", 1);
  expect_workers("launch=64|host_split=0|", 1);

  // The compiler split the loop. There are at most as many workers as passes.
  expect_workers("launch=64|host_split=1|", 8);
  expect_workers("launch=$0|host_split=1|", 8);
  expect_workers("launch=4|host_split=1|", 4);

  // 64 blocks of 32 threads: the CPU does not share these.
  expect_workers("launch=64,32|host_split=1|", 1);

  // The number of passes is not known.
  expect_workers("host_split=1|", 1);

  // The blocks of an `across` loop.
  expect_workers("grid=64|block=32|grid_loops=1|host_blocks=1|", 8);
  expect_workers("grid=64|block=32|grid_loops=1|", 1);

  return failures ? 1 : 0;
}
