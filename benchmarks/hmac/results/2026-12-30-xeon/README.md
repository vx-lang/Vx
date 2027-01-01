# HMAC with saved key states on an Intel Xeon 6975P-C, 2026-12-30

PBKDF2-HMAC-SHA-256 with 200,000 rounds took 124.6 ms with saved key states and 242.7 ms with the
`vx_crypto` of main (1.95 times faster). The `reset` loop of a streaming `Hmac` was 1.70 to 1.90
times faster. A one-call `hmac` took the same time, 1.01 times. Each number is the median of 5 runs.

`hmac-pr` is the `vx_crypto` of the branch, where `Hmac::new` hashes K0 xor ipad and K0 xor opad
once and keeps the two SHA-2 states. Each tag then starts from clones of them. In `hmac-main`, each
message hashes K0 xor ipad again and each tag hashes K0 xor opad again.

## Setup

What both builds share:

| | |
| --- | --- |
| Machine | AWS m8id.4xlarge, Intel Xeon 6975P-C, 16 vCPUs, 61 GB, Ubuntu 26.04 LTS (`env.txt`) |
| Program | `benchmarks/hmac/hmac.vx`: 200,000 tags in each case, one timed pass, no warm-up pass |
| Compiler | a debug build of vxc 0.0.7 at f0be165c6, `-O2`, for the host CPU, bounds checks on, LLVM 22.1.8 (`build.sh`) |
| `vx_pqc` | the copy of f0be165c6 in `hmac-main` and the copy of the branch in `hmac-pr`. The branch does not change it |
| Rounds | 5. Odd rounds ran `hmac-main` first, and even rounds ran `hmac-pr` first (`run_ab.sh`) |
| Load | a run started when the 1-minute load average was below 1.0 and no build process ran. It was 0.98 before and after each run |
| Threads | one, pinned to vCPU 3 with `taskset` |

What differs:

| Program | `packages/vx_crypto` |
| --- | --- |
| `hmac-main` | commit f0be165c6 of main |
| `hmac-pr` | the branch: `Hmac` keeps the two hashed padded keys |

## Results

Median time in ms with the fastest and the slowest of 5 runs. Both programs printed the same sums
in all 60 rows of `runs.csv`.

| Case | hmac-main | hmac-pr | main over pr |
| --- | ---: | ---: | ---: |
| PBKDF2-SHA-256, 200,000 rounds, 32 bytes | 242.7 (241.7–247.1) | 124.6 (124.5–124.6) | 1.95 |
| PBKDF2-SHA-512, 200,000 rounds, 64 bytes | 366.5 (365.9–367.3) | 191.0 (190.6–214.3) | 1.92 |
| `reset`, SHA-256, 64-byte message | 285.8 (284.1–286.3) | 168.5 (168.5–168.7) | 1.70 |
| `reset`, SHA-512, 64-byte message | 365.7 (364.9–365.9) | 192.6 (192.3–195.6) | 1.90 |
| `hmac`, SHA-256, 64-byte message | 311.2 (309.6–312.9) | 309.3 (307.3–309.7) | 1.01 |
| `hmac`, SHA-512, 64-byte message | 400.2 (397.6–401.7) | 396.8 (396.5–398.3) | 1.01 |
| all, geometric mean | | | 1.52 (range 1.01–1.95) |

The ranges of the two `hmac` rows overlap, so 1.01 is not a gain. One run of `hmac-pr`
for PBKDF2-SHA-512 took 214.3 ms. It is in the range, and the median does not use it.

## Where the gain comes from

The gain follows the count of SHA-2 compressions for each tag:

| Case | hmac-main | hmac-pr |
| --- | ---: | ---: |
| PBKDF2, one round, SHA-256 or SHA-512 | 4 | 2 |
| `reset`, SHA-256, 64-byte message | 5 | 3 |
| `reset`, SHA-512, 64-byte message | 4 | 2 |
| `hmac`, SHA-256, 64-byte message | 5 | 5 |
| `hmac`, SHA-512, 64-byte message | 4 | 4 |

5 over 3 is 1.67, and 4 over 2 is 2. A one-call `hmac` still hashes each padded key once. It now
also makes two clones of a SHA-2 state.

## Limits

- One machine and one compiler build. The run did not record how busy vCPU 11, the other thread of
  core 3, was.
- Small buffers only. The run did not measure long messages. They gain less, because the two
  saved compressions are a smaller part of each tag.

## Commands

From the repository root, on the branch:

```bash
BIN=/tmp/hmac-bin VXC=target/debug/vxc MAIN=f0be165c6 benchmarks/hmac/results/2026-12-30-xeon/build.sh
BIN=/tmp/hmac-bin benchmarks/hmac/results/2026-12-30-xeon/run_ab.sh
```
