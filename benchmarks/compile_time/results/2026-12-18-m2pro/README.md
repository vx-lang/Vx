# A buffered print of the MLIR module, on an Apple M2 Pro, 2026-12-18

`vxc --action emit-mlir` printed the module with `println!` (#5471). melior prints a module in many small pieces, and stdout is line-buffered. So each line of the module was its own `write` system call. Now the module goes through a 1 MiB `BufWriter` on a locked stdout.

- **`emit-mlir -j 8`, stdout to a file:** 6.360 s against 9.692 s (0.656), median of 5 runs each. B was faster in all 5 rounds. The module is 63 MB and 1.44 million lines.
- **The print alone:** the `mlir_print` phase took 1.610 s against 4.864 s (0.331). It explains 3.25 s of the 3.33 s gain.
- **`emit-llvm`, a normal compile, stdout to `/dev/null`:** 11.000 s against 10.905 s (1.009). The difference is within the range of the runs. This case prints almost nothing: a normal compile of this input gives an empty module of 155 bytes. It shows that the change does not slow the rest of a compile.
- **The same work:** A and B wrote the same 63,351,658 bytes in the first case (SHA-256 7d4c4b75...83c9). They wrote the same 155 bytes in the second case.

## Setup

What both builds share:

| | |
|---|---|
| Machine | Apple M2 Pro, 10 cores, 16 GB, macOS 27.2.1, under `caffeinate -dims` |
| vxc | vxc 0.0.7 of commit baf1aa9ec, built with Homebrew LLVM 22.1.8 by `cargo build --release -j 8` |
| Input | `all.vx` of `parallel_demo --modules 256 --fns 128 --density 1`: 256 modules, about 33k functions, 8 MB of source |
| Time | the wall time of the whole `vxc` process. The phase times come from `VX_PIPELINE_PHASES=1` |
| Runs | 5 rounds of each case. Each round takes the builds in the other order |
| Load | each run started when the 1-minute load average was below 3.5. A virtual machine used about 2 cores during all runs. The load was from 3.33 to 3.47 |

What differs:

| A (main) | B (this change) |
|---|---|
| `println!("{}", module.as_operation())` | `writeln!` into `BufWriter::with_capacity(1 << 20, stdout().lock())`, then `flush` |

## Each case

Median, with the fastest and the slowest run, in seconds.

| case | A | B | B / A |
|---|---|---|---|
| `emit-mlir -j 8 > file`, whole compile | 9.692 (9.260–9.961) | 6.360 (6.288–6.427) | 0.656 |
| `emit-mlir -j 8 > file`, `mlir_print` | 4.864 (4.665–4.953) | 1.610 (1.575–1.637) | 0.331 |
| `emit-mlir -j 8 > file`, `mlir_parse` | 2.342 (2.323–2.475) | 2.351 (2.289–2.489) | 1.004 |
| `emit-llvm > /dev/null`, whole compile | 10.905 (10.569–11.024) | 11.000 (10.752–11.428) | 1.009 |

For comparison, `mlir-opt --mlir-timing` of LLVM 22.1.8 printed the same 63 MB in 1.34 s, in one run on the same machine.

## Limits

- One input and one machine. I did not measure small programs or Linux.
- The load average was 3.3 to 3.5, not below 2, because of the virtual machine.
- `emit-mlir` ignores `-o` (#5472), so each command gives `-o /dev/null` and sends stdout to a file.

## Commands

```
VX_PIPELINE_QUIET=1 target/release/parallel_demo --modules 256 --fns 128 --density 1 --out <dir>
echo <dir>/all.vx > list.txt
caffeinate -dims env LOAD_MAX=3.5 VX_PIPELINE_PHASES=1 ACTION=emit-mlir FLAGS='-j 8' STDOUT=<dir>/out.mlir \
  benchmarks/compile_time/run.sh target/release/vxc-before target/release/vxc-after list.txt 5 <out>
caffeinate -dims env LOAD_MAX=3.5 VX_PIPELINE_PHASES=1 \
  benchmarks/compile_time/run.sh target/release/vxc-before target/release/vxc-after list.txt 5 <out>
python3 benchmarks/compile_time/summary.py <out>/runs.csv
```

`emit_mlir_j8_to_file/` and `emit_llvm_to_dev_null/` hold the `env.txt`, `runs.csv` and `logs/` of each case. `logs/` has the stderr of each run. A normal compile writes nothing to stderr, so the logs of the second case are empty. `emit_mlir_j8_to_file/phases.csv` holds the phase report of each run, from its stderr. The normal compile writes no phase report, so the second case has none. In the data, `<dir>` stands for the folder of the input.
