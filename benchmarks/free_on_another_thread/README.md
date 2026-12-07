# Freeing memory on another thread

A Vx program gets its heap memory from the C library's `malloc` and gives it back with `free`.
Some allocators are slow when one thread frees a block that another thread allocated. In
[a Tokio service](https://dial9-rs.github.io/blog/allocator-contention-in-a-tokio-service/), glibc
was about 2.5 times slower than jemalloc or mimalloc in that case. Vx programs free memory on
another thread when they send a value on a channel, drop the last `Arc`, or move a value into a
task. This benchmark measures that cost for each allocator.

`messages.vx` builds messages, reads them and drops them. A message is a `Vec` of 64 vectors of
16 `i64`s, so it is 64 blocks of 128 bytes and one block of 1,536 bytes. The environment variable
`MODE` chooses which thread frees each block:

- `MODE=same`: each of `TASKS` tasks builds, reads and drops its own messages. The thread that
  allocates a block also frees it.
- `MODE=cross`: `TASKS / 2` tasks build messages, and each sends them on its own channel.
  `TASKS / 2` other tasks receive, read and drop them. So another thread frees each block.

The program checks the sum of all the numbers, and prints the messages per second.

## Run it

```bash
source config.local
cargo build --release --bin vxc
cargo build --release -p vx_std_core
benchmarks/free_on_another_thread/run.sh target/release/vxc target/release 5 /tmp/frees \
  jemalloc=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
  mimalloc=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2
```

On Ubuntu, the package `libjemalloc2` gives jemalloc. mimalloc is in `libmimalloc2.0`, or in
`libmimalloc3` on newer releases, where the file is `libmimalloc.so.3`. On macOS, put
`caffeinate -dims` before the command, and name `.dylib` files.

`run.sh` compiles the program once at `-O2`. It runs it with the C library's `malloc` and with
each library on the command line, loaded with `LD_PRELOAD` or `DYLD_INSERT_LIBRARIES`. With glibc,
it also runs glibc with a thread cache of 1,024 blocks for each size (`glibc_tcache`). The default
is 7. Each round runs both task runtimes: one OS thread for each task, and
`VX_TASK_RUNTIME=shared`. It also runs both modes, with 2 and 16 tasks. The next round runs the
allocators in the other order.

These environment variables change the runs: `TASK_COUNTS` (default `"2 16"`), `MESSAGES`
(960000), `NODES` (64), `RUNTIMES` (`"thread shared"`), `TCACHE_COUNT` (1024) and `LOAD_MAX` (2).

The script writes these files into the output folder:

- `setup.txt`: the date, the machine, the OS, the C library, the versions of vxc and clang, the
  commit and each allocator.
- `runs.csv`: one line for each run.
- `summary.csv`: the median, the slowest and the fastest run of each case.
- `logs/`: the output of the compile and of each run.

## Read the results

Compare the allocators in one row: the same runtime, mode and task count. A row with `same` and a
row with `cross` do different work on each thread, so their speeds do not compare directly. If
glibc falls behind the others in the `cross` rows, Vx programs have the problem of the post. The
`same` rows show the cost of the allocator when one thread allocates and frees each block.

## Results

- [results/2026-12-06-m8id.4xlarge](results/2026-12-06-m8id.4xlarge/README.md): glibc, glibc with
  a larger cache, jemalloc and mimalloc on an AWS m8id.4xlarge with Ubuntu 26.04.
