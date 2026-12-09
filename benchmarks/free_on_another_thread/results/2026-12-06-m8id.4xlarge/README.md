# Four allocators on an AWS m8id.4xlarge, 2026-12-06

This run is for #4742. It compares glibc's `malloc`, glibc with a larger thread cache, jemalloc
and mimalloc on `messages.vx`.

## Summary

- **Another thread frees the memory** (`MODE=cross`): jemalloc handled 2.38 to 5.84 times as many
  messages a second as glibc's default `malloc` (geometric mean 3.96, faster in 8 of 8 rows). For
  example, 1,533 thousand against 271 thousand messages a second (5.65×), with 12 tasks on the
  default task runtime. mimalloc was 1.34 to 4.87 times faster than glibc (geometric mean 2.21).
  jemalloc was faster than mimalloc in each of the 8 rows (1.20 to 2.39 times).
- **A larger glibc cache does not help with that.** With a cache of 1,024 blocks, glibc was 0.65 to
  1.10 times as fast as with the default cache in `cross` mode (geometric mean 0.87).
- **The same thread frees the memory** (`MODE=same`): glibc's default was still about half as fast
  as the other three. jemalloc was 1.74 to 2.01 times faster (geometric mean 1.88). Here the larger
  glibc cache closed the gap: 1.78 to 2.14 times faster than the default (geometric mean 1.94).
  jemalloc and mimalloc were within 7% of each other in each `same` row.

So Vx programs on Linux have the problem of the post. With these messages, the cost is larger
than the 2.5 times of the post.

## Setup

What all runs share:

| | |
| --- | --- |
| Machine | AWS m8id.4xlarge, Intel Xeon 6975P-C, 16 CPUs (`nproc`) |
| OS | Ubuntu 26.04 LTS, Linux 7.0.0-1014-aws |
| C library | glibc 2.43 (Ubuntu GLIBC 2.43-2ubuntu2.7) |
| Vx | commit 2d68366b6, a release `vxc` and a release `libvx_std_core` |
| Compile | `vxc -O2 --action emit-obj`, linked with clang 22.1.8 |
| Program | 960,000 messages of 64 nodes. Each channel holds 64 messages. |
| Task counts | 2, 8, 12 and 16 |
| Task runtimes | one OS thread for each task (the default), and `VX_TASK_RUNTIME=shared` |
| Runs | 5 rounds. Each round runs each case once, and even rounds run the allocators in reverse order. |
| Load | `LOAD_MAX=3`. The 1-minute load at the start of each run was 2.09 to 2.99. |

What differs:

| Name in the tables | Allocator | Loaded with |
| --- | --- | --- |
| glibc | glibc 2.43 `malloc`, default settings | nothing |
| glibc, cache of 1,024 | glibc 2.43 `malloc`, 1,024 cached blocks of each size for each thread instead of 7 | `GLIBC_TUNABLES=glibc.malloc.tcache_count=1024` |
| jemalloc | jemalloc 5.3.0, Ubuntu package `libjemalloc2` 5.3.0-4 | `LD_PRELOAD` |
| mimalloc | mimalloc 3.2.8, Ubuntu package `libmimalloc3` 3.2.8+ds-2, unpacked with `dpkg -x` | `LD_PRELOAD` |

## Results

Thousands of messages a second: the median of 5 runs, with the slowest and the fastest run in
brackets. Compare the allocators in one row only. A `same` row and a `cross` row do different work
on each thread.

`MODE=cross`, one OS thread for each task (the default):

| Tasks | glibc | glibc, cache of 1,024 | jemalloc | mimalloc | jemalloc ÷ glibc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 58 (57–60) | 53 (51–57) | 338 (333–345) | 282 (162–348) | 5.84 |
| 8 | 204 (188–206) | 212 (205–270) | 1,120 (1,034–1,160) | 539 (463–542) | 5.48 |
| 12 | 271 (250–359) | 271 (259–292) | 1,533 (1,266–1,618) | 761 (757–824) | 5.65 |
| 16 | 686 (657–1,038) | 751 (703–1,040) | 1,941 (1,811–1,978) | 1,157 (1,004–1,480) | 2.83 |

`MODE=same`, one OS thread for each task (the default):

| Tasks | glibc | glibc, cache of 1,024 | jemalloc | mimalloc | jemalloc ÷ glibc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 836 (833–842) | 1,766 (1,753–1,789) | 1,676 (1,467–1,708) | 1,702 (1,688–1,717) | 2.01 |
| 8 | 2,389 (2,349–2,393) | 4,558 (4,334–4,587) | 4,448 (4,329–4,489) | 4,488 (4,376–4,530) | 1.86 |
| 12 | 3,285 (3,266–3,291) | 6,310 (6,286–6,318) | 6,228 (6,212–6,265) | 6,385 (6,381–6,397) | 1.90 |
| 16 | 3,218 (3,103–3,304) | 5,738 (5,524–5,775) | 5,661 (5,343–5,969) | 5,816 (5,769–6,016) | 1.76 |

`MODE=cross`, `VX_TASK_RUNTIME=shared`:

| Tasks | glibc | glibc, cache of 1,024 | jemalloc | mimalloc | jemalloc ÷ glibc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 145 (106–181) | 124 (103–165) | 345 (339–348) | 246 (213–303) | 2.38 |
| 8 | 363 (359–379) | 237 (224–249) | 978 (906–1,057) | 485 (479–489) | 2.69 |
| 12 | 426 (420–438) | 306 (299–313) | 1,563 (1,539–1,612) | 654 (647–669) | 3.67 |
| 16 | 401 (365–423) | 329 (317–335) | 2,034 (1,981–2,108) | 1,076 (978–1,140) | 5.07 |

`MODE=same`, `VX_TASK_RUNTIME=shared`:

| Tasks | glibc | glibc, cache of 1,024 | jemalloc | mimalloc | jemalloc ÷ glibc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 834 (830–842) | 1,786 (1,779–1,796) | 1,660 (1,565–1,702) | 1,715 (1,687–1,720) | 1.99 |
| 8 | 2,382 (2,335–2,390) | 4,566 (4,435–4,583) | 4,473 (4,290–4,491) | 4,441 (4,433–4,512) | 1.88 |
| 12 | 3,293 (3,282–3,298) | 6,290 (6,274–6,317) | 6,226 (6,200–6,242) | 6,366 (6,341–6,409) | 1.89 |
| 16 | 3,131 (2,961–3,329) | 5,686 (5,430–5,753) | 5,438 (5,281–5,870) | 5,836 (5,507–6,190) | 1.74 |

## Why glibc is slow here

- In `same` mode, the drop of a message frees 64 blocks of 128 bytes at once. glibc keeps only 7
  free blocks of each size for each thread. The other 57 go back to the heap, under its lock. A
  cache of 1,024 holds all 64, and glibc then matches jemalloc and mimalloc.
- In `cross` mode, a larger cache does not help. The cache of the thread that frees only fills,
  and the cache of the thread that builds only empties. The post explains that both threads then
  use the heap of the building thread, and wait for its lock. This run does not measure that wait.

## What this run does not explain

- With the default task runtime in `cross` mode, glibc at 16 tasks gave about 2.5 times its speed
  at 12 tasks. Its 16-task runs fall into two groups: about 660 thousand messages a second in
  rounds 1, 3 and 5, and 1,020 to 1,040 thousand in rounds 2 and 4. We do not know why.
- In 9 rows, the fastest run was more than 1.3 times the slowest. All 9 are `cross` rows. The
  widest is mimalloc with 2 tasks on the default runtime: 162 to 348 thousand.
- With the shared runtime in `cross` mode, the larger glibc cache was slower than the default
  cache (0.65 to 0.86 times).

## Limits

- One machine: one x86 CPU, one Linux distribution and one glibc version. #4744 covers macOS, and
  #4743 covers `vxc -j`.
- The machine was not idle, so `LOAD_MAX` was 3 instead of 2. A long Python job used one CPU the
  whole time. Another session ran release `vxc` compiles, one after another, on one CPU. So the
  16-task runs shared CPUs with these jobs. In `same` mode, jemalloc, mimalloc and the larger glibc
  cache were 8 to 13% slower at 16 tasks than at 12. glibc with its default cache was 2 to 5%
  slower. The order of the allocators did not change.
- The run did not measure memory use. jemalloc and mimalloc can keep more memory than glibc.
- The run used one message shape: 64 blocks of 128 bytes and one block of 1,536 bytes. Each
  message has one sender and one receiver, and each channel holds 64 messages.
- mimalloc is version 3.2.8, unpacked from its package by hand. Older Ubuntu releases ship 2.x.

## Commands

The run used `run.sh` of commit 2d68366b6. That version wrote the compiled program into the output
folder, and the program is not in this folder.

```bash
source config.local
cargo build --release --bin vxc
cargo build --release -p vx_std_core
apt-get download libmimalloc3 && dpkg -x libmimalloc3_*.deb mimalloc
LOAD_MAX=3 TASK_COUNTS="2 8 12 16" benchmarks/free_on_another_thread/run.sh \
  target/release/vxc target/release 5 benchmarks/free_on_another_thread/results/2026-12-06-m8id.4xlarge \
  jemalloc=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
  mimalloc=mimalloc/usr/lib/x86_64-linux-gnu/libmimalloc.so.3.2
```

## Files

- `setup.txt`: the machine, the versions and the settings, written by `run.sh`.
- `runs.csv`: one line for each of the 320 runs, with the load at its start.
- `summary.csv`: the median, the slowest and the fastest run of each case.
- `logs/`: the output of the compile and of each run.
