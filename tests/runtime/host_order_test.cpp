//===- host_order_test.cpp - Order of the slices of a kernel ----*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks VX_HOST_ORDER, which sets the order in which the CPU copy of a kernel
// runs its slices: the blocks of an `across` loop, or the passes of a split
// loop. Each order must run each slice once, and `seeded:N` must give the same
// order on each machine. A kernel of more than one block that cannot follow
// the order must stop the program.
//
// Driven by tests/integration_test/host_order_test.rs.
//
//===----------------------------------------------------------------------===//

#include "../../runtime/vx_host_call.h"

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static int failures = 0;

static void fail(const std::string &what) {
  fprintf(stderr, "FAIL: %s\n", what.c_str());
  ++failures;
}

static std::string text(const std::vector<long> &order) {
  std::string s;
  for (long x : order) {
    s += (s.empty() ? "" : " ") + std::to_string(x);
  }
  return s;
}

/// The slices of an order of `n`, in the order they run.
static std::vector<long> order_of(const vx_host_order &order, long n) {
  std::vector<long> slices;
  for (long i = 0; i < n; ++i) {
    slices.push_back(vx_host_order_slice(order, i, n));
  }
  return slices;
}

static bool is_permutation(const std::vector<long> &slices, long n) {
  std::vector<bool> seen((size_t)n, false);
  for (long x : slices) {
    if (x < 0 || x >= n || seen[(size_t)x]) {
      return false;
    }
    seen[(size_t)x] = true;
  }
  return (long)slices.size() == n;
}

static vx_host_order order_from(const char *value) {
  setenv("VX_HOST_ORDER", value, 1);
  vx_host_order order = vx_host_order_from_env();
  unsetenv("VX_HOST_ORDER");
  return order;
}

/// A bad value must stop the program, not run in some order.
static void expect_refused(const char *value) {
  fflush(stderr);
  pid_t child = fork();
  if (child == 0) {
    if (!freopen("/dev/null", "w", stderr)) {
      _exit(2);
    }
    order_from(value);
    _exit(0);
  }
  int status = 0;
  waitpid(child, &status, 0);
  if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
    fail(std::string("VX_HOST_ORDER=") + value + " did not stop the program");
  }
}

/// The payload of kernel `k` with `entries` (as in
/// host_worker_count_test.cpp).
static std::string payload_of(const char *entries) {
  std::string payload = std::string("k|") + entries;
  for (char &c : payload) {
    if (c == '|') {
      c = '\0';
    }
  }
  return payload;
}

// The kernel that `vx_host_call_kernel` runs: it records which slice it is.
static std::vector<long> calls;
static bool wrong_total = false;
static long expected_total = 0;

extern "C" void record_slice(void) {
  calls.push_back((long)vx_host_worker_id());
  if (vx_host_worker_count() != expected_total) {
    wrong_total = true;
  }
}

// A kernel that, in its first slice, runs another kernel of 3 slices on the
// same thread. The later slices must still see their own worker count.
static bool nest_next = false;

extern "C" void inner_slice(void) {}

extern "C" void record_and_nest(void) {
  record_slice();
  if (nest_next) {
    nest_next = false;
    std::string inner = payload_of("launch=3|host_split=1|");
    void *args[1] = {nullptr};
    const int32_t tags[1] = {4};
    vx_host_call_kernel(reinterpret_cast<void *>(&inner_slice), inner.data(),
                        inner.size(), args, tags, 0);
  }
}

/// The calls of `kernel` for `entries`, with VX_HOST_ORDER set to `value`, or
/// not set when it is null.
static std::vector<long> run(const char *entries, const char *value, long total,
                             void (*kernel)(void) = record_slice) {
  std::string payload = payload_of(entries);
  if (value) {
    setenv("VX_HOST_ORDER", value, 1);
  }
  calls.clear();
  wrong_total = false;
  expected_total = total;
  // The kernel takes no arguments. Launch value 0 is an i32, and the others
  // are not.
  void *args[4] = {nullptr, nullptr, nullptr, nullptr};
  const int32_t tags[4] = {4, 5, 5, 5};
  if (!vx_host_call_kernel(reinterpret_cast<void *>(kernel), payload.data(),
                           payload.size(), args, tags, 0)) {
    fail(std::string("no call for ") + entries);
  }
  unsetenv("VX_HOST_ORDER");
  if (wrong_total) {
    fail(std::string(entries) + " did not see " + std::to_string(total) +
         " workers");
  }
  if (vx_host_worker_id() != 0 || vx_host_worker_count() != 1) {
    fail(std::string(entries) + " did not reset the worker to 0 of 1");
  }
  return calls;
}

/// A kernel that cannot follow the order of `value` must stop the program with
/// a message that starts with `message`.
static void expect_stop(const char *entries, const char *value,
                        const char *message) {
  int out[2];
  if (pipe(out) != 0) {
    fail("no pipe");
    return;
  }
  fflush(stderr);
  pid_t child = fork();
  if (child == 0) {
    close(out[0]);
    dup2(out[1], 2);
    run(entries, value, 1);
    _exit(0);
  }
  close(out[1]);
  std::string said;
  char buffer[512];
  ssize_t got;
  while ((got = read(out[0], buffer, sizeof buffer)) > 0) {
    said.append(buffer, (size_t)got);
  }
  close(out[0]);
  int status = 0;
  waitpid(child, &status, 0);
  if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
    fail(std::string(entries) + " with VX_HOST_ORDER=" + value +
         " did not stop the program");
  } else if (said.rfind(message, 0) != 0) {
    fail(std::string(entries) + " stopped with \"" + said + "\"");
  }
}

static void expect_calls(const char *entries, const char *value, long total,
                         const char *expected) {
  std::string got = text(run(entries, value, total));
  if (got != expected) {
    fail(std::string(entries) + " with VX_HOST_ORDER=" +
         (value ? value : "(not set)") + " ran " + got + ", not " + expected);
  }
}

int main() {
  // The values of VX_HOST_ORDER.
  if (order_from("").kind != vx_host_order::UNSET) {
    fail("an empty VX_HOST_ORDER is not the same as no VX_HOST_ORDER");
  }
  if (order_from("ascending").kind != vx_host_order::ASCENDING ||
      order_from("descending").kind != vx_host_order::DESCENDING) {
    fail("ascending or descending is not read");
  }
  vx_host_order top = order_from("seeded:18446744073709551615");
  if (top.kind != vx_host_order::SEEDED || top.seed != UINT64_MAX) {
    fail("seeded:18446744073709551615 is not read");
  }
  for (const char *bad :
       {"Ascending", "seeded:", "seeded:-1", "seeded:+1", "seeded:1x",
        "seeded:18446744073709551616", "seed:1"}) {
    expect_refused(bad);
  }

  // Ascending and descending.
  vx_host_order up = order_from("ascending");
  vx_host_order down = order_from("descending");
  if (text(order_of(up, 5)) != "0 1 2 3 4") {
    fail("ascending of 5 is " + text(order_of(up, 5)));
  }
  if (text(order_of(down, 5)) != "4 3 2 1 0") {
    fail("descending of 5 is " + text(order_of(down, 5)));
  }

  // The same seed gives this order on each machine. A change of the mixing
  // function changes it, and then the orders of old test runs are lost.
  std::string one = text(order_of(order_from("seeded:1"), 8));
  if (one != "0 6 2 7 1 3 4 5") {
    fail("seeded:1 of 8 is " + one);
  }

  // Each seed gives a permutation, also for sizes that are not a power of 4,
  // so that the network runs again on results of n or more.
  for (long n : {2L, 3L, 5L, 7L, 8L, 17L, 64L, 67L, 1000L, 4097L}) {
    for (uint64_t seed = 0; seed < 40; ++seed) {
      vx_host_order order = {vx_host_order::SEEDED, seed};
      if (!is_permutation(order_of(order, n), n)) {
        fail("seeded:" + std::to_string(seed) + " of " + std::to_string(n) +
             " runs a slice twice or not at all");
      }
    }
  }
  vx_host_order big = {vx_host_order::SEEDED, 7};
  if (!is_permutation(order_of(big, (1L << 20) + 3), (1L << 20) + 3)) {
    fail("seeded:7 of 2^20 + 3 runs a slice twice or not at all");
  }

  // Different seeds give different orders, and no seed of these gives the
  // ascending order of 8 slices.
  std::vector<std::string> seen;
  for (uint64_t seed = 0; seed < 100; ++seed) {
    vx_host_order order = {vx_host_order::SEEDED, seed};
    std::string s = text(order_of(order, 8));
    if (s == "0 1 2 3 4 5 6 7") {
      fail("seeded:" + std::to_string(seed) + " of 8 is ascending");
    }
    seen.push_back(s);
  }
  std::sort(seen.begin(), seen.end());
  long distinct = std::unique(seen.begin(), seen.end()) - seen.begin();
  if (distinct < 95) {
    fail("100 seeds give only " + std::to_string(distinct) + " orders of 8");
  }

  // A kernel of 6 blocks, as `vx_host_call_kernel` runs it.
  const char *blocks = "grid=6|block=32|grid_loops=1|host_blocks=1|";
  expect_calls(blocks, "ascending", 6, "0 1 2 3 4 5");
  expect_calls(blocks, "descending", 6, "5 4 3 2 1 0");
  std::string seeded = text(run(blocks, "seeded:1", 6));
  if (seeded != text(order_of(order_from("seeded:1"), 6))) {
    fail("seeded:1 ran the blocks in the order " + seeded);
  }
  // A split loop of 5 passes.
  expect_calls("launch=5|host_split=1|", "descending", 5, "4 3 2 1 0");
  // A kernel of one block or pass, or with no launch shape, runs once, as the
  // one worker.
  expect_calls("launch=1|", "descending", 1, "0");
  expect_calls("grid=1|block=32|grid_loops=1|host_blocks=1|", "descending", 1,
               "0");
  expect_calls("abi=1|", "seeded:3", 1, "0");
  // A kernel of more than one block or pass that the compiler did not split
  // cannot follow an order, and stops the program.
  const char *stop = "[Vx] FATAL: VX_HOST_ORDER is set, but k cannot run its "
                     "blocks in another order.";
  expect_stop("launch=64|", "descending", stop);
  expect_stop("launch=64,32|host_split=1|", "ascending", stop);
  expect_stop("grid=6|block=32|grid_loops=1|", "seeded:1", stop);
  expect_stop("grid=1,4|block=32|grid_loops=1|host_blocks=1|", "ascending",
              stop);
  expect_stop("launch=64|function=main|source=t.vx:3|", "ascending",
              "[Vx] FATAL: VX_HOST_ORDER is set, but k (from main at t.vx:3) "
              "cannot run its blocks in another order.");
  // A launch that a GPU cannot run stops the program with its own reason.
  expect_stop("launch=$1|", "ascending",
              "[Vx] FATAL: VX_HOST_ORDER is set, but a GPU cannot run the "
              "launch of k: a size of its launch is not an i32.");
  expect_stop("launch=64,$1|", "ascending",
              "[Vx] FATAL: VX_HOST_ORDER is set, but a GPU cannot run the "
              "launch of k: a size of its launch is not an i32.");
  expect_stop("grid=6|block=0|grid_loops=1|", "ascending",
              "[Vx] FATAL: VX_HOST_ORDER is set, but a GPU cannot run the "
              "launch of k: a block of 0 threads");
  // Without an order, such a kernel runs as before.
  expect_calls("launch=64|", nullptr, 1, "0");
  // A kernel that runs another kernel in its first slice: the later slices
  // still see 6 workers.
  nest_next = true;
  std::string nested = text(run("grid=6|block=32|grid_loops=1|host_blocks=1|",
                                "descending", 6, record_and_nest));
  if (nested != "5 4 3 2 1 0") {
    fail("a kernel that runs another kernel ran the blocks " + nested);
  }
  // With no order and one thread, one worker runs all the slices.
  setenv("VX_HOST_THREADS", "1", 1);
  expect_calls(blocks, nullptr, 1, "0");
  unsetenv("VX_HOST_THREADS");

  return failures ? 1 : 0;
}
