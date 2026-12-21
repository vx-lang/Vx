# Return-provenance benchmark

The benchmark measures the `return_prov` and `env_build` phases on the generated deferred corpus.
It does not measure code generation because the command uses `--emit none`.

## Machine and builds

- Machine: MacBook Air (Mac16,13), Apple M4, 16 GB memory.
- OS: macOS 27.2.1 (build 26B131).
- Date: 2026-12-14.
- Base build: `1f204a58b648f2a511bcd4fd6cb1390005fe03c0`.
- Branch build: `82d4192a02a09d0f156f21af2cc1d094237f5deb` (the PR head when these runs were collected).
- Both binaries used Cargo's release profile.

## Command

The runner executes this command seven times for each binary, alternating which binary runs first:

```sh
intern_bench --modules 128 --fns 128 --modes deferred \
  --threads 1,8 --reps 1 --emit none
```

Each invocation discards the benchmark's built-in warm-up run. The three scheduler rows are `seq`,
one thread (`t1`), and eight threads (`t8`). `runs.csv` retains every sample. `logs/` retains each
invocation's output, including the run order and phase summaries.

## Results

Values are milliseconds, reported as median (fastest–slowest) across seven runs.

### `return_prov`

| Scheduler | Base | Branch |
| --- | ---: | ---: |
| Sequential | 225.7 (211.5–232.5) | 168.6 (167.6–174.5) |
| One thread | 223.8 (212.4–230.1) | 170.7 (166.6–174.7) |
| Eight threads | 248.2 (237.9–254.8) | 84.1 (78.3–88.9) |

### `env_build`

| Scheduler | Base | Branch |
| --- | ---: | ---: |
| Sequential | 7.7 (7.3–8.8) | 7.5 (7.3–7.6) |
| One thread | 6.7 (6.5–6.8) | 6.5 (6.3–7.4) |
| Eight threads | 7.1 (6.9–7.8) | 6.8 (6.6–11.9) |

The eight-thread branch `env_build` range keeps its slowest run. The measurement does not establish
why that run was slower.
