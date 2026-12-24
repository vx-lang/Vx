# Loops that call a function with a `panic`

`panic_loops.vx` times five loops over a `Vec<i64>` of 50 million values. Four of them call a
small function with a `panic`: two written in the program, and `Option::unwrap` and
`Option::expect`. The fifth loop has no panic, and is the control. `run.sh` runs the program with
two builds of vxc, at `-O2` and `-O3`, and `summarize.py` prints the tables.

[results/2026-12-10-m2pro](results/2026-12-10-m2pro/README.md) times #3842, which makes a
`panic` one call to the runtime.

## Run it

```bash
source config.local
cargo build --release
caffeinate -dims benchmarks/panic_inlining/run.sh <vxc of main> ./target/release/vxc 5 <output folder>
python3 benchmarks/panic_inlining/summarize.py <output folder>/runs.csv
```
