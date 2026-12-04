# The cost of a drop

Before each `drop` of a value with a `Drop` impl, the compiled code calls `vx_cancel_off` of the
runtime, and after it `vx_cancel_on`. `vx_cancel_off` starts a scope with a deadline, so that a
wait in the drop gives up at its time limit. Before #4349, the read of the clock for that deadline
was most of the cost of a drop that cannot wait, such as the drop of a `Vec`.

This benchmark times two programs with two builds of the runtime `libvx_std_core`:

- `drops.vx` makes a `Vec` with one element and drops it, 10 million times. It prints the
  nanoseconds of one round.
- `queries.vx` runs each integer query of `tests/solver/queries/` and its folder `slow/` with
  `std::algo::smt`, in a new session for each. It prints the microseconds of each query.

`run.sh` compiles each program once at `-O2`, and links it with each runtime. Each round runs
both runtimes, and the next round runs them in the other order. Before each run, it waits until
the 1-minute load average is below `LOAD_MAX` (default 2).

## Run it

Build the runtime in release mode at each of the two commits, and copy
`target/release/libvx_std_core.dylib` (`.so` on Linux) into one folder for each:

```bash
source config.local
cargo build --release -p vx_std_core
caffeinate -dims benchmarks/drop_cost/run.sh target/debug/vxc <runtime A> <runtime B> 3 /tmp/drop-cost
```

On Linux, leave out `caffeinate -dims`. The script writes these files into the output folder:

- `setup.txt`: the date, the machine, the OS, the versions of vxc and clang, the commit, and the
  two runtimes.
- `runs.csv`: one line for each run of `drops` and for each query of each run of `queries`: the
  round, the load, the runtime, the program, the query, the time and its unit, and the answer.
- `logs/`: the output of the compiles and of each run.

## Results

- [results/2026-12-02-m4](results/2026-12-02-m4/README.md): the runtime before and after the
  coarse clock of #4349, on an Apple M4.
