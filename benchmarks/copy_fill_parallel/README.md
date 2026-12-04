# `copy_parallel` and `fill_parallel` against one `memcpy` and one `memset`

`copy_fill.vx` measures six routines on 2 MiB to 512 MiB:

- `copy_parallel` and `fill_parallel` from `std::numa`, which split a range over a pool of threads.
- `copy_nonoverlapping` and `write_bytes` from `core::ptr`, which are one `memcpy` and one `memset`
  of the C library on the calling thread.
- `fresh_fill_parallel` and `fresh_memset`: the two fills on memory from a new `mmap` for each
  call. These fills also put each page in memory, and a new page costs more than its write.

`copy` and `fill` use buffers that the program wrote before the timed calls. The program checks the
last byte of each call and prints `wrong result` when it is wrong.

## Run it

```bash
source config.local
cargo build --release
LOAD_MAX=2 benchmarks/copy_fill_parallel/run.sh ./target/release/vxc 5 /tmp/copy-fill-bench
```

`run.sh` runs the program 5 times. Each run has 3 rounds, and each round runs the six routines in
the other order. Before each run, `run.sh` waits until the 1-minute load average is below
`LOAD_MAX`. `VX_COPY_THREADS=n` sets the number of threads of the pool. `run.sh` writes:

- `setup.txt`: the date, the CPU and its NUMA nodes, the OS and C library, the thread setting, and
  the versions of vxc and LLVM.
- `runs.csv`: one line for each run, round, size and routine, with the load at the start of the run.
- `summary.txt`: the median, the slowest and the fastest rate of each routine at each size.

It needs Linux, because the fresh fills use the `mmap` flags of Linux.

## What it does not measure

- On a machine with one NUMA node it measures the threads only. The placement of the parts on the
  nodes needs a machine with two or more nodes.
- Each size runs many calls on the same buffers. A buffer that fits in the cache of the machine
  stays there between calls.
- Only ranges of 2 MiB or more. A copy of less than 2 MiB and a fill of less than 4 MiB run on the
  calling thread, as one `memcpy` or `memset`.
