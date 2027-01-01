# Post-quantum cryptography benchmarks

`run.sh` times ML-KEM (FIPS 203) in Vx, `vx_pqc::ml_kem`, against two other libraries:

- [libcrux-ml-kem](https://crates.io/crates/libcrux-ml-kem) 0.0.13, in Rust. It picks Neon code
  on AArch64 and AVX2 code on x86-64 at run time. `libcrux-portable` is its portable code.
- [mlkem-native](https://github.com/pq-code-package/mlkem-native) v2.1.0, in C, with assembly
  backends for AArch64 and x86-64. `mlkem-native-c` is a build with no assembly (`OPT=0`).

Each program does the same work, from the same inputs, for ML-KEM-512, ML-KEM-768 and
ML-KEM-1024:

| Operation | Work |
| --- | --- |
| `keygen` | ML-KEM.KeyGen_internal, from fixed d and z |
| `encaps` | the check of the encapsulation key (section 7.2), then ML-KEM.Encaps_internal with a fixed m |
| `decaps` | the check of the decapsulation key (section 7.3), then ML-KEM.Decaps_internal |

The inputs d, z and m are the first 96 bytes of SHAKE128 of no bytes. Each program prints the
shared secret and the first bytes of the ciphertext, and `run.sh` checks that they agree.

## Files

- `ml_kem.vx`: the Vx program
- `libcrux/`: the libcrux-ml-kem program, a Rust crate outside the Vx workspace
- `mlkem_native.c`: the mlkem-native program
- `run.sh`: builds the programs, runs each one in each round, and writes `runs.csv`, `env.txt`
  and `logs/` to a results folder
- `summarize.py`: prints the tables of a results folder

## How to run

```sh
git clone --branch v2.1.0 https://github.com/pq-code-package/mlkem-native.git ~/mlkem-native
source config.local
cargo build --release
scripts/build_solver_library.sh target/release/vxc
MLKEM_NATIVE=~/mlkem-native benchmarks/pqc/run.sh benchmarks/pqc/results/<date>-<machine> 5
python3 benchmarks/pqc/summarize.py benchmarks/pqc/results/<date>-<machine>
```

Build vxc with `cargo build --release`. `cargo build --release --bin vxc` does not rebuild
`libvx_std_core`. Run the solver script again after each build. With an old library, vxc can
report wrong prover errors in `vx_pqc` (issue #5793).

`VXC` names the compiler, and `IDLE_LOAD` the load average below which a run starts. If the load
stays higher for 10 minutes, `run.sh` stops.

## Results

- [`results/2026-12-24-m4/`](results/2026-12-24-m4/README.md): on an Apple M4, Vx ran at 0.53× the
  speed of libcrux, 0.32× of mlkem-native and 0.97× of libcrux's portable code, as the geometric
  mean over the 9 operations.
- [`results/2026-12-24-xeon/`](results/2026-12-24-xeon/README.md): on an Intel Xeon 6975P-C in a
  virtual machine, Vx ran at 0.44× the speed of libcrux with AVX2, 0.16× of mlkem-native and 0.69×
  of libcrux's portable code.
- [`results/2026-12-26-xeon-vector-width/`](results/2026-12-26-xeon-vector-width/README.md): on the
  same Xeon, the vxc of #5860 made ML-KEM 1.74 times as fast, as the geometric mean over the 9
  operations. ML-KEM-768 decapsulation went from 57.62 µs to 34.08 µs.
