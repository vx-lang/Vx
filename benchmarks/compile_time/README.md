# Compile time

`run.sh` times `vxc <file> --action emit-llvm` with two builds of vxc, A and B, on a list of `.vx` files. It runs each file once with each build in each round, and each round takes the builds in the other order. Before each run it waits until the 1-minute load average is below `LOAD_MAX`. It writes `env.txt`, `runs.csv` and the stderr of each run into an output folder. The variables `ACTION`, `FLAGS` and `STDOUT` set another action, add flags such as `-j 8`, and send stdout to a file instead of `/dev/null`.

`summary.py <runs.csv>` prints the median, the fastest and the slowest run of each build for each file, and the ratio B / A.

Each folder under `results/` is one measurement, with its own `README.md`.

| Folder | What it measured |
|---|---|
| `results/2026-12-07-m4/` | the users of each function from one walk of the module in `ConvertVxToLLVMPass` (#4629) |
| `results/2026-12-18-m2pro/` | a buffered print of the MLIR module for `emit-mlir` (#5471) |
