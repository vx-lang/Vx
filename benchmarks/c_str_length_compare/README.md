# `c_str_length` and `c_str_compare` against C's `strlen` and `strcmp`

`strings.vx` measures six routines on strings of 4 bytes to 64 MiB:

- `c_str_length` and `c_str_compare` from `core::ptr`.
- `strlen` and `strcmp` from the C library.
- `length_loop` and `compare_loop`: the loops over bytes that a program writes by hand. LLVM
  replaces `length_loop` with a call of `strlen`, so its rate is that of `strlen`.

The two strings of a compare are equal, so each call reads both up to the NUL. The first string
starts 16 bytes after the start of a page and the second 48 bytes after one, as two blocks from
`malloc` can. Each call starts at the strings or one byte after them in turn. The program checks
the results and prints `wrong result` when one is wrong.

## Run it

```bash
source config.local
cargo build --release
LOAD_MAX=2 benchmarks/c_str_length_compare/run.sh ./target/release/vxc 5 /tmp/c-str-bench
```

`run.sh` runs the program 5 times. Each run has 3 rounds, and each round runs the six routines in
the other order. Before each run, `run.sh` waits until the 1-minute load average is below
`LOAD_MAX`. It writes:

- `setup.txt`: the date, the CPU, the OS and C library, and the versions of vxc and LLVM.
- `runs.csv`: one line for each run, round, size and routine, with the load at the start of the run.
- `summary.txt`: the median, the slowest and the fastest rate of each routine at each size.

## What it does not measure

- Each size runs many calls on the same strings. A string that fits in the cache stays there
  between calls.
- The calls are in a loop, so the processor predicts the branches of each routine well.
- With `-O2`, LLVM puts `c_str_length` and the first block of `c_str_compare` in the loop. A C
  program calls `strlen` and `strcmp` through the C library.
