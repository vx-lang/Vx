# Post-quantum cryptography and proofs in Vx

Status: proposed, for review. Tracking issue: #4700.
Date: 2026-12-04. Updated 2026-12-07 with section 2.1.

## 1. Summary

This proposal defines `vx_pqc`, a post-quantum cryptography library in Vx with machine-checked proofs. Engineers write each algorithm in Vx, and `std::algo::smt` checks its contracts at compile time. Each SMT proof gives a certificate that `vxc` checks in Rust: LRAT for the Boolean part, and Farkas certificates for arithmetic. Lean 4 proves the ring rules of the Number Theoretic Transform (NTT).

**Goals:**

- Implement the NIST post-quantum standards in pure Vx: `ML-KEM` (FIPS 203), `ML-DSA` (FIPS 204), and `SLH-DSA` (FIPS 205). Add `HQC`, which NIST selected in NIST IR 8545 and has not yet published as a standard.
- Implement the IETF hybrid key agreement `X25519MLKEM768` (RFC 10024).
- Prove memory bounds, panic freedom, modular reductions, bit encodings, and rounding steps with the Vx SMT solver.
- Prove polynomial ring and NTT identities with Lean 4 and `vx.eq`, the kernel equivalence checker of the verified-kernels design (section 2).
- Reject at compile time any Vx code that lets secret data reach a branch, a division instruction, or a memory index. Check the compiled machine code for the same leaks in CI.
- Run high-throughput batch signature checks on GPUs through `spawn on(Topology::Device)`, with checked memory placement and checked host-device transfers.

**Non-goals for v1:**

- Implementing TLS 1.3 record framing or X.509 certificate parsers inside `vx_pqc`. Those belong in a higher protocol package.
- Proving floating-point Gaussian sampling for `FN-DSA` signing in v1. Only integer `FN-DSA` signature checking enters v1.
- Proving the LLVM backend itself free of bugs. Binary checks with Valgrind and `dudect` cover the compiled machine code in CI.
- A machine-checked proof of the Fujisaki-Okamoto (FO) security reduction. The FO transform turns the basic lattice encryption of `ML-KEM` into a KEM. Its game-hopping proof is a research project of its own.
- Operations that handle secrets on GPUs. Section 7.2 gives the reasons.
- Stateful hash-based signatures (`XMSS` and `LMS`, NIST SP 800-208). Section 6.3 says what types can and cannot check for them.

______________________________________________________________________

## 2. Why build this in Vx

Existing post-quantum libraries split code, proofs, and hardware targets across incompatible tools:

- `mlkem-native` and `mldsa-native` use C90, handwritten assembly, CBMC for bounds, and HOL-Light for assembly proofs.
- `libcrux` writes a subset of Rust and extracts it through `hax` to `F*`, which relies on an uncertified external Z3 binary.
- `Jasmin` and `Formosa` check assembly with `EasyCrypt` and `CryptoLine`, but target CPUs only.
- `cuPQC` runs batch `ML-KEM` and `ML-DSA` on NVIDIA GPUs in CUDA C++, with no formal proofs and no portability to Apple or Intel GPUs.

Vx already holds most of the pieces needed to unify these layers in one compiler:

| Existing Vx piece | Source location | Role in `vx_pqc` |
|---|---|---|
| Self-hosted SAT and SMT solver | `stdlib/std/algo/sat.vx`, `stdlib/std/algo/simplex.vx`, `stdlib/std/algo/smt.vx` | Discharges `QF_BV`, `QF_LIA`, and `QF_NIA` obligations with no external Z3 process. |
| Independent proof checker | `src/hir/smt_check.rs`, `src/hir/lrat.rs`, `src/hir/farkas.rs` | Checks every `sat` model and every `unsat` certificate inside `vxc`. |
| Contracts and loop invariants | `src/hir/prover.rs` | Checks `requires`, `ensures`, loop `invariant`, and pointer `valid` and `initialized` clauses. |
| Struct type invariants | `src/hir/check/type_invariants.rs` | Blocks external modules from forging keys or mutating internal key fields (`E8014`). |
| Move-only types and `Drop` | `src/hir/decl_check/copy_impls.rs` | Stops use of a moved secret key (`E4001`) and stops `Copy` on a type with `Drop` (`E3031`). The `Drop` of a key zeroes its memory. |
| Capability types | `stdlib/std/root.vx` | Passes explicit entropy access (`&Entropy`) instead of reading ambient OS state. |
| Trust boundary audit | `src/hir/check/audit.rs` | Lists every `unsafe`, `mlir!`, `assume`, and `extern` site via `vxc --audit`. |
| Portable SIMD and `comptime` | `stdlib/core/simd.vx`, `src/hir/comptime_interpreter.rs` | Generates NTT tables at compile time and lowers `<16 x i16>` and `<4 x u64>` to AVX2, AVX-512, and NEON. |
| Heterogeneous GPU kernels | `src/hir/seam.rs`, `src/hir/check/across_proof.rs`, `fleet/` | Runs race-free, capacity-checked batch kernels across CUDA, Metal, and SPIR-V. |
| Lean 4 proofs in CI | `formal/memory_model/lean/`, `.github/workflows/formal.yml` | CI already builds and checks the Lean 4 proofs of the memory model. The ring proofs of `vx_pqc` use the same setup. |

One piece is not built yet. `vx.eq`, a checker that proves an optimized kernel equal to its plain reference, is a separate proposal in `docs/discussions/design-verified-kernels.md`. Section 6.2 and Workstream E depend on it.

### 2.1 Lattice risk and replacing a scheme

On 30 November 2026, Anthropic published quantum algorithms for some lattice problems (reference 35). One algorithm runs in quasi-polynomial time, between polynomial and exponential time, on some versions of the Ring-LWE and Module-LWE problems. The security of `ML-KEM` and `ML-DSA` depends on those problems. The algorithm beats earlier attacks only when each polynomial has far more than 256 coefficients. `ML-KEM` and `ML-DSA` both use 256. The Cryptography Incident Review Group (CIRG) called the scale of the attack "galactic", far too large to run in practice (reference 36). CIRG estimated that the attack costs far more than `2^1000` quantum operations against `ML-KEM-512` and `ML-DSA-44`. Anthropic reported no faster attack against any mainstream lattice scheme that runs on a classical (non-quantum) computer.

CIRG expects the attack to improve. It recommends that systems continue the move to post-quantum cryptography, at the highest security level each application can support. CIRG also recommends hybrid schemes that combine different kinds of math, and systems that can replace a scheme quickly. This design answers each point:

- **Every security level.** `vx_pqc` implements all three levels of `ML-KEM` and `ML-DSA`. Open question 7 asks which security level the documentation should recommend.
- **Hybrids.** `hybrid.vx` combines `ML-KEM-768` with X25519. If an attack breaks `ML-KEM-768`, X25519 still protects the shared key against a classical computer.
- **Schemes without lattices.** `SLH-DSA` needs only a hash function, and `HQC` uses error-correcting codes. After Gate B, Workstream D can start both without waiting for Workstream C to finish the lattice standards.
- **Replacing a scheme.** Open question 8 asks whether all key encapsulation mechanisms (KEMs) should share one interface, and all signature schemes another.

On 2 December 2026, the NSA advised an immediate transition to post-quantum cryptography for US national security systems (reference 38). On 4 December 2026, the Rust Foundation published a guide for Rust users (reference 39). The guide shows a trap for libraries. The `rustls` crate, a Rust TLS library, enabled post-quantum key exchange by default through a Cargo feature, a build option. Many crates disabled the default features of `rustls`. Their authors did not know that this also removed post-quantum key exchange. Therefore, the default key exchange in `vx_pqc` is the hybrid. A program uses a key exchange without `ML-KEM` only when the program names that scheme.

______________________________________________________________________

## 3. Package layout and algorithm scope

### 3.1 Where the code lives

Low-level secret primitives belong in `stdlib/core/` and `stdlib/std/` so every package can share one constant-time foundation. The post-quantum schemes belong in a first-party package `packages/vx_pqc/`, compiled with `vxc --package vx_pqc=packages/vx_pqc`.

```text
stdlib/
  core/
    ct.vx                  Secret<T>, Choice, CtEq, CtSelect, and value barriers
    reset.vx               Volatile memory wipe trait and Drop helpers
  std/
    entropy.vx             Entropy capability in Root backed by OS CSPRNG
packages/
  vx_pqc/
    sha3.vx                FIPS 202 Keccak-f[1600], SHA3-256, SHA3-512, SHAKE128, SHAKE256
    shake_x4.vx            4-way SIMD SHAKE128x4 and SHAKE256x4 over <4 x u64>
    field.vx               Barrett, Montgomery, and constant-time compression math
    ntt_kem.vx             128-point NTT over Z_3329 (scalar and <16 x i16> SIMD)
    ntt_dsa.vx             256-point NTT over Z_8380417 (scalar and <8 x i32> SIMD)
    pack.vx                Bit-packing and canonical decoding with QF_BV proofs
    ml_kem.vx              FIPS 203 ML-KEM-512, ML-KEM-768, ML-KEM-1024
    ml_dsa.vx              FIPS 204 ML-DSA-44, ML-DSA-65, ML-DSA-87
    slh_dsa.vx             FIPS 205 SLH-DSA SHAKE parameter sets (128s/f, 192s/f, 256s/f)
    hqc.vx                 NIST IR 8545 HQC-128, HQC-192, HQC-256 backup KEM
    fn_dsa_check.vx        Draft FIPS 206 FN-DSA-512 and FN-DSA-1024 signature check
    x25519.vx              RFC 7748 X25519 (open question 1 asks where it lives)
    hybrid.vx              RFC 10024 X25519MLKEM768 hybrid KEM combiner
    batch_gpu.vx           GPU batch ML-DSA and SLH-DSA signature checks
    tests/                 Self-contained ACVP, CCTV, Wycheproof, and sabotage tests
formal/
  pqc/
    lean/                  Lean 4 proofs of NTT convolution and ring rules
```

### 3.2 Algorithm tiers

| Tier | Standard | Parameter sets | Core arithmetic | Primary risk to rule out |
|---|---|---|---|---|
| Foundation | FIPS 202 (`SHA-3`, `SHAKE`) | `SHA3-256/512`, `SHAKE128/256` | 24-round `Keccak-f[1600]` over 25 `u64` lanes | Padding domain-separator bugs and buffer overruns. |
| Tier 1 | FIPS 203 (`ML-KEM`) | `512`, `768`, `1024` | `Z_3329[X]/(X^256 + 1)`, `i16` NTT | KyberSlash division leaks, unreduced encapsulation keys, and timing leaks in the Fujisaki-Okamoto (FO) re-encryption check. |
| Tier 1 | FIPS 204 (`ML-DSA`) | `44`, `65`, `87` | `Z_8380417[X]/(X^256 + 1)`, `i32` NTT | Non-constant-time norm checks in rejection loop, hint unpacking bugs, and `HighBits` edge cases. |
| Tier 2 | FIPS 205 (`SLH-DSA`) | `SHAKE-128s/f`, `192s/f`, `256s/f` | WOTS+, FORS, hypertree hashes | Tree address (`ADRS`) byte layout mistakes and stack frame bloat. |
| Tier 2 | RFC 10024 (`Hybrid KEM`) | `X25519MLKEM768` | Curve25519 ladder + `ML-KEM-768` | All-zero shared secret handling and wrong concatenation order. |
| Tier 3 | NIST IR 8545 (`HQC`, draft standard) | `128`, `192`, `256` | Binary ring `F_2[X]/(X^n - 1)`, Reed-Muller/Solomon | Non-constant-time error locator and syndrome decoding. |
| Tier 3 | Draft FIPS 206 (`FN-DSA`) | `512`, `1024` (check only in v1) | NTRU ring `Z_12289[X]/(X^n + 1)` | Norm overflow during L2 signature bound check. |

______________________________________________________________________

## 4. Architecture and proof pipeline

```mermaid
flowchart TD
    SRC["vx_pqc/*.vx source\n(contracts, loop invariants, Secret<T>)"] --> HIR["vxc Parallel HIR Checker"]
    HIR --> CT["Constant-Time Checker\n(no secret branch, div, or index)"]
    HIR --> PROVER["src/hir/prover.rs\n(QF_LIA, QF_NIA, and new QF_BV mode)"]
    HIR --> SEAM["src/hir/seam.rs\n(GPU transfer visibility obligations)"]
    HIR --> EQ["vx.eq Lifter & Rewriter (proposed)\n(NTT and SIMD kernel equivalence)"]

    PROVER --> SMT["std::algo::smt\n(Vx solver: bit-blaster + CDCL + Simplex)"]
    SEAM --> SMT
    SMT --> CERT["src/hir/smt_check.rs\n(LRAT + Farkas + tangent checker)"]

    LEAN["formal/pqc/lean/\n(Lean 4 ring & NTT theorems)"] --> EQ

    CT --> MLIR["MLIR vx Dialect\n(vx.ct_select -> cmov / csel inline asm)"]
    CERT --> MLIR
    EQ --> MLIR

    MLIR --> BIN["CPU (AVX2/AVX-512/NEON) & GPU (PTX/Metal/SPIR-V)"]
    BIN --> CI["CI Binary Gates\n(ACVP + CCTV + Valgrind + dudect)"]
```

______________________________________________________________________

## 5. Upgrades to the Vx solver and compiler

`std::algo::smt` already solves `QF_BV`, `QF_LIA`, and `QF_NIA` with certificates. Four focused additions make `vxc` ready for post-quantum proofs and side-channel checks.

### 5.1 Connect `QF_BV` and integer division to `src/hir/prover.rs`

Today `src/hir/prover.rs` lowers contracts only to `Int` and `Bool`. In the `Expr::BinaryOp` arm of `lower_expr`, bitwise operators (`&`, `|`, `^`, `<<`, `>>`) and `/` return an error. Yet `stdlib/std/algo/smt.vx` already implements `T_DIV` (`(div a d)`) and many bit-vector operators. It has no shifts.

**Required changes:**

1. Lower `/` on integers in `src/hir/prover.rs` to SMT `(div ...)` with truncation toward zero, in the same way as the existing lowering of `BinaryOp::Rem`.
1. Add bit-vector shift operators (`bvshl`, `bvlshr`, `bvashr`) to `stdlib/std/algo/smt.vx` and `src/hir/smt_check.rs`. Bit-blast each shift as a barrel shifter of `ite` gates. A shift by `w` or more bits gives the SMT-LIB result: all zeros, or all sign bits for `bvashr`. Both files must make the same clauses in the same order, as they do for the other operators.
1. Add a bit-vector translation path in `src/hir/prover.rs` for bitwise operators (`&`, `|`, `^`, `!`, `<<`, `>>`) and rotations on fixed-width integers. Send those obligations to `std::algo::smt` under `(set-logic QF_BV)`.

### 5.2 Range facts for coefficients (type invariants)

`src/hir/check/type_invariants.rs` already enforces the module boundary (`E8014`), so outside code cannot build a struct literal or write a field. Two later steps of `docs/discussions/type_invariants.md` let the prover use an invariant. The module of the type proves the invariant (#3818), and each read of a field gets the invariant as facts (section 5 of that document).

The prover has no quantifiers and no array theory, so it cannot state a fact about all 256 lanes of a polynomial. Instead, the bound goes in the type of each coefficient:

<!-- vx-doctest: skip (proposed API) -->

```vx
struct Coeff<const B : i32> {
  v : i16,
  invariant -B < (v as i32) && (v as i32) < B,
}
```

A read of any lane gets the bound from the type of the lane, so the prover needs no fact about the whole array. Each NTT layer maps a polynomial of `Coeff<B>` lanes to a polynomial of `Coeff<B + 3329>` lanes. The prover checks one butterfly for each bound `B`. This needs two features. Check both before Workstream C starts:

- An invariant that names a const generic parameter.
- Const generic arithmetic in a type, such as `Coeff<B + 3329>`. Vx has it in call arguments today (`countdown<N - 1>()`).

The `<16 x i16>` SIMD kernels need the same bound on each lane of a vector. Open question 5 gives a fallback.

### 5.3 Secret types and constant-time lowering (`Secret<T>` and `vx.ct_select`)

Optimizing compilers break handwritten constant-time masks. LLVM `InstCombine` can rewrite `(mask & a) | (~mask & b)` into `select`, and a backend can lower `select` into a conditional jump (`Jcc`). Also, `stdlib/core/hint.vx` currently implements `select_unpredictable` with a plain `if`.

**Required changes:**

1. **Add `Secret<T>` and `Choice` in `stdlib/core/ct.vx`.** `Choice` is a secret Boolean, as in the Rust `subtle` crate. `Secret<T>` wraps scalars (`u8` to `u64`, `i8` to `i64`, `<N x T>`) and keeps the value in a private field. It provides wrapping `+`, `-`, `*`, `&`, `|`, `^` and `!`, shifts and rotations by a public `u32`, and `ct_eq`, which gives a `Choice`. `choice.select(a, b)` picks `a` or `b`. It omits `==`, `<`, `/`, `%`, and `fmt`. Code gets the raw value only through `pub fn declassify(self : Secret<T>) -> T`, and `vxc --audit` lists each call. Private fields need the field visibility levels of #3938. Until then, any module can read a field of a struct, and the first rule of the next item covers that gap.
1. **Add a constant-time pass (`src/hir/check/constant_time.rs`).** The types already reject `if s` for a secret `s`, because `Secret<T>` has no `==` and no conversion to `bool`. The pass covers what the types cannot see:
   - Outside `stdlib/core/ct.vx`, a read of the field of a `Secret<T>` or a `Choice` is an error. This rule goes away when #3938 makes the field private.
   - Inside a function, a value computed from such a field is secret. The pass follows it through local variables. The result of `declassify` is not secret.
   - A function in `ct.vx` returns a secret value only as `Secret<T>` or `Choice`.
   - A new `E81xx` error rejects a secret value that flows into:
     - an `if`, `while`, `match`, `&&`, or `||` condition,
     - either operand of `/` or `%` (blocking `KyberSlash` by construction),
     - a shift amount that is not a compile-time constant,
     - a tensor, slice, pointer, or `<16 x u8>::lookup` index.
1. **Lower `vx.ct_select` and `vx.ct_barrier` to target inline assembly.** Trail of Bits proposed a constant-time intrinsic for LLVM (`llvm.ct.select` and `__builtin_ct_select`, reference 31). LLVM 22.1.4, which Vx builds on, has neither. So add `vx.ct_select` and `vx.ct_barrier` to `include/VxDialect.td`, and lower them in `src/dialect/VxLowering.cpp` to LLVM inline assembly:
   - `vx.ct_select` becomes `test` and `cmov` on x86-64, and `tst` and `csel` on AArch64.
   - `vx.ct_barrier` becomes an empty inline assembly statement that takes the value in a register and gives it back. The optimizer cannot see through it, so it cannot turn a mask into a branch. BoringSSL uses the same `value_barrier`.
   - Other CPU targets use mask arithmetic on a mask that passed through `vx.ct_barrier`.
   - A vector uses mask arithmetic on each target. Its mask goes through `vx.ct_barrier` 128 bits at a time, in a vector register on x86-64 and AArch64.
   - GPU targets get no lowering in v1 (section 7.2).
1. **Add a volatile reset (`stdlib/core/reset.vx`).** `stdlib/core/ptr.vx` sets `isVolatile = false` on `write_bytes`, which Dead Store Elimination removes inside `Drop::drop`. Add `write_bytes_volatile` using `"llvm.intr.memset"` with `isVolatile = true` followed by an inline assembly memory barrier. Implement `Drop` on `DecapsKey`, `SigningKey`, `SharedSecret`, and `Seed` using `write_bytes_volatile`. A type with `Drop` cannot be `Copy` (`E3031`), so code cannot copy a secret key by assignment. The `Drop` of the key zeroes its memory when its owner leaves scope. This does not reach every copy. A move copies the bytes and leaves the old stack slot as it was. Registers can keep a secret, and an abort skips `Drop`. The Rust `zeroize` crate documents the same limits.

### 5.4 Add `Entropy` capability to `std::root::Root`

`stdlib/std/root.vx` passes explicit capabilities (`network`, `files`, `env`, `processes`, `stdin`, `stdout`, `stderr`) to `main`. Add `entropy : Entropy` to `Root`, backed in `stdlib/rust_core/` by `getrandom` on Linux and `getentropy` on macOS.

Every randomized entry point (`ml_kem_keygen`, `ml_kem_encaps`, `ml_dsa_keygen`, `ml_dsa_sign`) takes `entropy : &Entropy` and delegates immediately to the deterministic NIST internal function (`ml_kem_keygen_internal(d, z)`). Tests and reproducible builds call the `_internal` functions directly with no OS capability.

### 5.5 Parallel compiler checklist

Every proposed compiler change obeys `docs/language_rules_for_a_parallel_compiler.md`. In that document, the freeze is the point where every signature and layout becomes final, before the parallel compiler checks any function body.

| Rule | How this design complies |
|---|---|
| A signature is the whole contract | `Secret<T>`, `&Entropy`, `requires`, and `ensures` sit in the function signature. No caller reads a callee body. |
| Every layout is known at the freeze | Key and polynomial sizes (`768`, `1184`, `256`) are `const` integers or const generics, never computed by running a body. |
| A generic closes at its definition | `MlKemParams<const K : i32>` uses standard const generics with `if comptime`, not trait specialization. |
| One name, one function | Distinct parameter sets expose explicit module or function names (`ml_kem_768_keygen`) alongside const-generic kernels. |
| Copy and drop belong to the type | Public keys implement `Copy` or `Clone`. Secret keys implement `Drop` (which forbids `Copy` at the freeze). |
| A body declares nothing global | NTT twiddle tables (`ZETAS`) are module-level `const` definitions evaluated in `comptime`. |

______________________________________________________________________

## 6. Proof strategy for each cryptographic layer

### 6.1 Exhaustive proofs of scalar arithmetic

Lattice implementations fail on subtle off-by-one bounds in modular reduction, rounding, and division-free compression. Each scalar operation takes a 16-bit or 32-bit input, so `std::algo::smt` can prove a property for **all** inputs at once, with a checked certificate.

Vx `%` gives its result the sign of the left operand, as Rust does. So the contracts below compare a difference with zero. `x % q == y % q` is false when `x` and `y` have different signs, even when they are congruent.

1. **ML-KEM Barrett reduction (`q = 3329`):** Prove `barrett_reduce_kem(a)` for every `a : i16`. Check `((return as i32) - (a as i32)) % 3329i32 == 0i32` and `0i16 <= return && return < 3329i16`.
1. **ML-KEM Montgomery reduction (`q = 3329`, `R = 2^16`):** Prove `montgomery_reduce_kem(a)` over `-109084672 < a && a < 109084672`, that is, `|a| < 2^15 * q`. Check `-3328i16 <= return && return <= 3328i16` and `((return as i64) * 65536i64 - (a as i64)) % 3329i64 == 0i64`. The bound on `a` must be strict: at `a = 2^15 * q`, the reference reduction returns 3329. A brute-force run of the reference reduction over all 218,169,343 inputs in the strict range met both checks.
1. **KyberSlash-free compression:** FIPS 203 defines `Compress_d(x)` with rounded division by 3329. Implement `compress_d` with a multiply and a constant shift, using zero division instructions. Prove in `std::algo::smt` over all `x` in `[0, 3329)` that each formula matches FIPS 203 bit for bit. The width of the multiply depends on `d`:
   - For `d = 1`, the product fits in 32 bits.
   - For `d = 4` and `d = 5`, the product needs 33 bits, and the reference code lets a 32-bit multiply wrap. The result is still right. A wrap changes the shifted value by a multiple of `2^d`, and the code keeps only the low `d` bits. The proof must model the wrap as `mod 2^32`.
   - For `d = 10` and `d = 11`, the product needs 42 to 43 bits, so these use a 64-bit multiply.
1. **ML-DSA rounding and hints (`q = 8380417`):** Prove `power2round`, `decompose`, `high_bits`, `low_bits`, `make_hint`, and `use_hint` over `[0, 8380417)`. Check FIPS 204 Lemma 1 and Lemma 2 for both `gamma2` constants.
1. **Bit-packing bijection:** Prove `byte_decode_d(byte_encode_d(chunk)) == chunk` for every bit width `d`. Also prove that `ml_kem_check_ek` rejects every encapsulation key in which a decoded 12-bit coefficient is 3329 or more (FIPS 203 Section 7.2).

> **Solver routing rule:** Constant multiplies (`20159`, `80635`), constant right shifts (`div` by `2^k`), and low-bit masks (`mod` by `2^d`) stay linear in `QF_LIA` (`simplex.vx`). So Barrett and Montgomery reduction, `compress_d`, and the ML-DSA rounding go through `QF_LIA`, with Farkas and branch-and-bound certificates. Reserve `QF_BV` for `XOR`, `AND`, rotations, and bit-packing.

`std::algo::smt` proves the division-free `ML-KEM` `compress_1` identity (`(((x << 1) + 1665) * 80635) >> 28`) across all 3,329 field elements in `QF_LIA` today:

<!-- vx-doctest: run -->

```vx
import std::algo::smt;
import std::string;
import std::vec;

fn bytes_of(s : *const i8) -> Vec<u8> {
  let mut out = Vec<u8>::new();
  let mut i = 0;
  loop {
    let b = unsafe { s[i] };
    if b == 0i8 {
      break;
    }
    out.push(b as u8);
    i += 1;
  }
  return out;
}

fn main() -> i32 {
  let mut s = Session::new();
  let mut out = String::new();
  s.run(&bytes_of("(set-option :produce-proofs true)
(set-logic QF_LIA)
(declare-const x Int)
(assert (and (<= 0 x) (< x 3329)))
(define-fun spec () Int (ite (and (<= 833 x) (<= x 2496)) 1 0))
(define-fun fast () Int (mod (div (+ (* 161270 x) 134257275) 268435456) 2))
(assert (not (= spec fast)))
(check-sat)
"), &mut out);
  print!("{}", &out);
  return 0;
}
```

It prints:

```text
unsat
```

So no `x` in `[0, 3329)` makes the two formulas differ.

<!-- vx-doctest: skip (proposed API) -->

```vx
/// Constant-time 1-bit compression of x in [0, 3329), with no division instruction.
pub fn compress_1(x : Secret<u16>) -> Secret<u16> {
  // Maps x in [833, 2496] to 1 and the rest of [0, 3329) to 0.
  let shifted : Secret<u32> = ((x.widen_u32() << 1u32) + splat_secret_u32(1665u32)) * splat_secret_u32(80635u32);
  return ((shifted >> 28u32) & splat_secret_u32(1u32)).narrow_u16();
}
```

### 6.2 Polynomial and NTT proofs (Range SMT + Lean 4 / `vx.eq`)

A 256-lane polynomial has 4,096 input bits, so monolithic bit-blasting cannot prove a full NTT. Following **CryptoLine** (Tsai et al., CCS 2017) and `docs/discussions/design-verified-kernels.md`, split each NTT and SIMD kernel proof into two separate machine-checked obligations:

1. **No-overflow range proof (`QF_LIA`):** Give the coefficients of each butterfly layer a bound in their type (section 5.2). The bound grows by `q` in each of the 7 layers. In `ML-KEM`, lazy sums stay below `9q = 29,961 < 32,767` before Barrett reduction. The compiler proves that no `i16` or `i32` addition overflows.
1. **Ring equivalence proof (`formal/pqc/lean/` + `vx.eq`):** Because step 1 rules out overflow, machine operations match exact arithmetic in `Z_q`. Extend `vx.eq` (proposed in `docs/discussions/design-verified-kernels.md`) with modular ring rules proved once in Lean 4:
   - A forward NTT followed by an inverse NTT without its final scaling multiplies each coefficient by 128 for `ML-KEM` (256 for `ML-DSA`) modulo `q`.
   - Pointwise base-case multiplication in the NTT domain equals negacyclic convolution in `Z_q[X]/(X^256 + 1)`.
   - Vectorized `<16 x i16>` (AVX2/NEON) and GPU shared-memory NTT produce the exact same equations as the plain scalar reference `ntt_ref`.

### 6.3 Protocol-level properties

1. **Fujisaki-Okamoto implicit rejection (`ML-KEM.Decaps`):** `ct_eq_bytes(&c, &c_prime)` returns a `Choice`, and `ct_select_bytes(valid, &k_real, &k_reject)` picks the shared secret with it. So the constant-time pass rejects any branch on the comparison of `c` and `c_prime`. The machine-code tests of Gate C check the compiled binary for the same leak. A proof of the FO security reduction is a non-goal for v1.
1. **Stateful hash-based keys, after v1.** `XMSS` and `LMS` keep a signing state that must never be used twice. A move-only state makes `sign(key, msg)` consume the old state. So a second use of the same state value fails at compile time (`E4001`). Code can still drop a state without using it. Types also cannot stop reuse of a state that came back from a backup or a VM snapshot. That reuse is a known risk for these schemes.

______________________________________________________________________

## 7. SIMD and heterogeneous GPU design

### 7.1 Host CPU SIMD (`<N x T>` and target intrinsics)

- **Portable vector path (default, zero C FFI):**
  - `shake_x4.vx` runs four independent `Keccak-f[1600]` sponges in parallel inside 25 `<4 x u64>` vectors. It serves `ML-KEM-768` matrix generation (`SampleNTT`) and `ML-DSA-65` mask expansion (`ExpandMask`). One `<4 x u64>` fills a 256-bit AVX2 register (`ymm`) on x86-64, or two 128-bit NEON registers on AArch64.
  - `ntt_kem.vx` processes 16 coefficients at a time in `<16 x i16>` (one AVX2 register, or two NEON registers). It uses safe `mlir!` `arith.mulsi_extended` on `vector<16xi16>` for vectorized Montgomery reduction.
  - `ntt_dsa.vx` processes 8 coefficients at a time in `<8 x i32>`.
- **Optional target-specific intrinsics (`vx_pqc::arch`, audited via `vxc --audit`):**
  - On AArch64 with `FEAT_SHA3` (Apple M1–M4, AWS Graviton3+), provide an `arm_neon` fast path for `Keccak-f[1600]` using `veor3q_u64`, `vrax1q_u64`, `vxarq_u64`, and `vbcaxq_u64` inside `if comptime`. Prove 1-round bit-equivalence against the portable `Keccak` round using `std::algo::smt` `QF_BV`. This needs a bit-vector model of each intrinsic in the prover.

### 7.2 Heterogeneous GPU batch operations (`batch_gpu.vx`)

High-load servers (TLS terminators, rollup sequencers, certificate logs) check many post-quantum signatures at once. `batch_gpu.vx` provides portable GPU kernels using `spawn on(Topology::Device)`:

- **Warp-cooperative NTT:** Map one block or 32-lane subgroup to one polynomial in `Memory::SMEM`. This keeps all 7 NTT layers out of `Memory::HBM`.

- **Cross-vendor portability:** Every scalar in `ML-DSA` and `SLH-DSA` fits in `i16`, `i32`, or `u64`. One Vx kernel lowers to NVIDIA PTX (`fleet/h100-sxm.vx`), Apple Metal (`fleet/m4-uma.vx`), and Intel SPIR-V (`fleet/arc-a770.vx`).

- **Compile-time hardware checks:** `vxc` checks shared-memory capacity (`E6009`), host-device visibility (`E6003`), lane race freedom (`across_proof.rs`), and transfer synchronization (`seam.rs`).

- **Side-channel policy on GPUs:** v1 runs only signature checks on GPUs: `ml_dsa_check_batch` and `slh_dsa_check_batch`. Their inputs are public, and they take an ordinary `&Topology::Device`. Operations that handle secrets stay on the CPU in v1. This includes encapsulation, which handles the random message and the shared key. There are three reasons:

  - `vx.ct_select` has no GPU lowering.
  - Valgrind and `dudect` do not check GPU code.
  - Multi-tenant GPUs leak warp timing and shared cache state.

  A later version can add `ml_kem_encaps_batch` and `ml_kem_decaps_batch` behind a `DedicatedDeviceCap` token.

______________________________________________________________________

## 8. Workstreams, gates, and exit criteria

The project splits into five workstreams so multiple engineers can build in parallel through GitHub stacked PRs. Each workstream ends at a gate, named by the letter of the workstream. Every test follows the sabotage rule in `agents/AGENTS.md`: break each assertion separately, watch it fail, and check which assertion reported.

### Workstream A: Solver and compiler foundations (`vxc` + `stdlib/core`)

- **Owner profile:** Compiler engineer familiar with `src/hir/prover.rs`, `stdlib/std/algo/smt.vx`, and `src/dialect/VxLowering.cpp`.
- **Deliverables:**
  1. Integer `/` in `prover.rs`, plus `bvshl`, `bvlshr`, `bvashr` in `smt.vx` and `smt_check.rs`, plus `QF_BV` lowering in `prover.rs`.
  1. `stdlib/core/ct.vx` (`Secret<T>`, `Choice`), `src/hir/check/constant_time.rs` (`E81xx`), and `vx.ct_select` / `vx.ct_barrier` lowering to target inline assembly (`cmov` on x86-64, `csel` on AArch64).
  1. `stdlib/core/reset.vx` (`write_bytes_volatile`) and `std::entropy::Entropy` in `stdlib/std/root.vx`.
- **Gate A (4 weeks):**
  - `VX_SOLVER=both` passes 500 random `QF_BV` shift and mask queries with zero disagreements against Z3.
  - Mutation test: `smt_check.rs` rejects the stored LRAT proof of a shift query after the test changes the shift amount in the query.
  - Sabotage tests in `tests/frontend/fail/`: a `Secret<u16>` in `if`, `/`, `%`, or `t[idx]` fails with `E81xx`. A read of the field of a `Secret<u16>` outside `core::ct` fails too.
  - Machine-code check (`tests/optimizations/pass/`): the assembly of `ct_select` at `-O3` has no branch instruction on `x86_64` and `aarch64`.

### Workstream B: Symmetric sponge and field primitives (`sha3`, `shake_x4`, `field`, `pack`)

- **Owner profile:** Cryptographic or systems engineer comfortable with bitwise math and SIMD `<N x T>`.
- **Deliverables:**
  1. `sha3.vx` (`SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256`) and `shake_x4.vx` (`<4 x u64>`).
  1. `field.vx` (Barrett, Montgomery, `compress_d`, `decompress_d`, `power2round`, `decompose`, `make_hint`, `use_hint`) with exhaustive `std::algo::smt` proofs in `QF_LIA` (section 6.1).
  1. `pack.vx` (`byte_encode_d`, `byte_decode_d`, `ml_kem_check_ek`) with round-trip and canonicality proofs in `QF_BV`.
- **Gate B (3 weeks, can start in parallel with A):**
  - Passes 100% of NIST ACVP `SHA3` and `SHAKE` Monte Carlo and variable-length vectors.
  - `std::algo::smt` proves every scalar reduction, compression, and rounding lemma, and `vxc` checks each certificate in CI. Measure the total proof time, and set a CI time budget from that measurement.
  - Sabotage test: changing the multiplier in `compress_1` from 80635 to 80636 fails the equivalence proof at compile time. A change to 80634 still gives the right answer for all 3,329 inputs, so it does not make a sabotage test.

### Workstream C: Lattice standards (`ML-KEM` FIPS 203 & `ML-DSA` FIPS 204)

- **Owner profile:** Cryptographic engineer owning NTTs, polynomial rings, and NIST conformance.
- **Deliverables:**
  1. `ntt_kem.vx` and `ntt_dsa.vx` (scalar reference + `<16 x i16>` / `<8 x i32>` SIMD) with `comptime` twiddle generation and the per-layer coefficient bounds of section 5.2.
  1. `ml_kem.vx` (`512`, `768`, `1024`) and `ml_dsa.vx` (`44`, `65`, `87`) with zero `unsafe` outside audited `vx_pqc::arch`.
  1. CI runners for Valgrind (the `ctgrind` method) and `dudect` on encapsulation, decapsulation, and signing.
- **Gate C (6 weeks):**
  - Passes 100% of official NIST ACVP `ML-KEM` and `ML-DSA` JSON vectors (`keyGen`, `encapDecap`, `sigGen`, `sigVer`) and C2SP `CCTV` edge-case vectors (unreduced `ek`, mutated ciphertexts, boundary hints).
  - Valgrind reports no secret-dependent branch or memory access in all 6 parameter sets. The tests mark the secret inputs with `VALGRIND_MAKE_MEM_UNDEFINED`, as `ctgrind` does, on a stock Valgrind.
  - Benchmark report in `benchmarks/pqc/` following `docs/benchmarking_policy.md` at `-O3` against `libcrux` and `mlkem-native` on Apple M4 and x86-64 Xeon.

### Workstream D: Hash-based, hybrid, and code-based schemes (`SLH-DSA`, `Hybrid`, `HQC`, `FN-DSA` check)

- **Owner profile:** Systems engineer (minimal lattice background needed for `SLH-DSA` and `Hybrid`).
- **Deliverables:**
  1. `slh_dsa.vx` (FIPS 205 SHAKE sets), `x25519.vx` (RFC 7748), `hybrid.vx` (RFC 10024 `X25519MLKEM768`), `hqc.vx` (NIST IR 8545), and `fn_dsa_check.vx` (Draft FIPS 206 check).
- **Gate D (5 weeks):** `slh_dsa.vx`, `x25519.vx`, `hqc.vx`, and `fn_dsa_check.vx` can start after Gate B. `hybrid.vx` needs `ML-KEM-768`, so it starts after Gate C.
  - Passes 100% of NIST ACVP `SLH-DSA` vectors, IETF RFC 10024 test vectors, and HQC/FALCON KAT vectors.
  - `vxc --audit` lists no `unsafe`, `mlir!`, `assume`, or `extern` site in `slh_dsa.vx`, `x25519.vx`, `hybrid.vx`, `hqc.vx`, and `fn_dsa_check.vx`.

### Workstream E: Lean 4 ring proofs and GPU batch acceleration (`formal/pqc/lean/`, `batch_gpu.vx`)

- **Owner profile:** Formal methods engineer (Lean 4) + GPU kernel engineer.
- **Deliverables:**
  1. Lean 4 proofs in `formal/pqc/lean/` for NTT convolution over `Z_3329` and `Z_8380417`, hooked into `vx.eq` equivalence checking between `ntt_ref` and SIMD/GPU NTT kernels. This needs `vx.eq` from `docs/discussions/design-verified-kernels.md`.
  1. `batch_gpu.vx` running batch `ML-DSA-65` and `SLH-DSA` signature checks on NVIDIA H100 and Apple M4 GPU.
- **Gate E (5 weeks):**
  - `vxc` proves SIMD and GPU NTT kernels equal to `ntt_ref`. It also rejects 5 broken NTT kernels (wrong twiddle, missing barrier, swapped sign, bad stride, missing scale).
  - GPU batch benchmark report in `benchmarks/pqc/` against CPU SIMD and NVIDIA `cuPQC` (on H100) following `docs/benchmarking_policy.md`.

______________________________________________________________________

## 9. Trust boundary

Every release of `vx_pqc` states this table in its README:

| Status | What holds | Checked by |
|---|---|---|
| Proved with certificate | Memory safety, slice/pointer bounds, integer overflow absence, Barrett/Montgomery reductions, division-free `Compress`/`Decompress`, `ML-DSA` rounding/hints, bit-packing bijection, host-device transfers | `std::algo::smt` + `src/hir/smt_check.rs` (LRAT, Farkas, and branch-and-bound trees) |
| Proved in Lean 4 + `vx.eq` | NTT forward/inverse identity, negacyclic convolution, equivalence of SIMD and GPU NTT to scalar reference | Lean 4 kernel (`formal/pqc/lean/`) + `vx.eq` certificate checker |
| Checked by `vxc` | No secret value in a branch, a division, or an index of the source (`E81xx`). No use of a moved secret key (`E4001`). No `Copy` on a key with `Drop` (`E3031`). No forged keys from other modules (`E8014`). GPU race freedom and capacity (`E6003`/`E6009`) | `vxc` static frontend passes |
| Tested on machine code | No compiler-introduced secret branches or variable-time instructions in the binaries. NIST ACVP and CCTV bit-conformance | Valgrind (the `ctgrind` method), `dudect`, NIST ACVP and C2SP CCTV suites |
| Trusted computing base | The certificate checkers (`smt_check.rs`, `lrat.rs`, `farkas.rs`). The translation of contracts into SMT queries (`prover.rs`): a wrong translation gets a valid certificate for the wrong formula. The constant-time pass and the `vx.eq` lifter. The Lean 4 kernel and the Lean statements of the ring rules. Code generation (MLIR, LLVM 22, and the constant-time inline assembly). The Rust compiler that builds `vxc`. OS `getrandom`/`getentropy`. The hardware | Code review, small Rust checkers, `vxc --audit`, the machine-code tests above, hardware vendor docs |

______________________________________________________________________

## 10. Open questions for review

1. **Package boundary:** Should `sha3.vx` and `x25519.vx` live directly inside `packages/vx_pqc/`, or in a sibling `packages/vx_crypto/` that `vx_pqc` depends on? (`packages/README.md` prefers minimal sibling dependencies.)
1. **Secret syntax:** Should secret values use a library struct `Secret<T>` in `core::ct` (zero parser changes), or a type qualifier `secret u16` in the grammar? Starting with `struct Secret<T>` avoids grammar churn and works with existing generics. It needs private fields (#3938).
1. **`QF_BV` contract trigger:** Should `prover.rs` choose `QF_BV` whenever a contract uses bitwise operators? Or should functions opt in explicitly?
1. **Benchmark hardware:** Should the Gate C CPU baselines run on Apple M4 and Intel Xeon like `benchmarks/smt_solver/`?
1. **Range facts:** Section 5.2 puts the bound of each NTT layer in the coefficient type. The fallback is a `forall` over a constant range, such as `0..256`, that the prover expands into one fact per lane. Which one costs less proof time, and which one also covers the lanes of a SIMD vector?
   **Answer for the scalar NTTs (#4710):** they use the fallback, `range(0, 256).all(..)` on a `Tensor<i16, [256]>`. An element of a tensor of `Coeff<B>` gets no fact from the invariant of its type, and `poly.vx` already uses tensors of numbers. The loop invariants of a layer say which coefficients it changed already.
1. **Constant-time select:** When a released LLVM that Vx uses has `llvm.ct.select`, should `vx.ct_select` move to it and drop its own inline assembly?
1. **Recommended security level:** CIRG recommends the highest level that each application can support (section 2.1). Should the documentation and examples use `ML-KEM-1024` and `ML-DSA-87` by default, and use `ML-KEM-768` only inside the TLS hybrid?
1. **One interface for each kind of scheme:** Should all KEMs implement one shared interface, and all signature schemes implement another? A program could then replace a scheme by changing one type. Both interfaces must follow section 5.5, so neither can depend on trait specialization.

______________________________________________________________________

## 11. References for engineers

### 11.1 NIST standards and migration documents

1. **FIPS 202** — *SHA-3 Standard: Permutation-Based Hash and Extendable-Output Functions* (August 2015). DOI: <https://doi.org/10.6028/NIST.FIPS.202>
1. **FIPS 203** — *Module-Lattice-Based Key-Encapsulation Mechanism Standard (`ML-KEM`)* (August 2024). DOI: <https://doi.org/10.6028/NIST.FIPS.203>
1. **FIPS 204** — *Module-Lattice-Based Digital Signature Standard (`ML-DSA`)* (August 2024). DOI: <https://doi.org/10.6028/NIST.FIPS.204>
1. **FIPS 205** — *Stateless Hash-Based Digital Signature Standard (`SLH-DSA`)* (August 2024). DOI: <https://doi.org/10.6028/NIST.FIPS.205>
1. **Draft FIPS 206** — *FFT Over NTRU-Lattice-Based Digital Signature Standard (`FN-DSA` / FALCON)*. Project page: <https://csrc.nist.gov/projects/post-quantum-cryptography> and specification <https://falcon-sign.info/>
1. **NIST IR 8545** — *Status Report on the Fourth Round of the NIST Post-Quantum Cryptography Standardization Process* (March 2025, selecting `HQC`). DOI: <https://doi.org/10.6028/NIST.IR.8545> and HQC spec <https://pqc-hqc.org/>
1. **NIST SP 800-208** — *Recommendation for Stateful Hash-Based Signature Schemes (`LMS`, `XMSS`)* (October 2020). DOI: <https://doi.org/10.6028/NIST.SP.800-208>
1. **NIST IR 8547** — *Transition to Post-Quantum Cryptography Standards* (final, 27 October 2026). It deprecates RSA and elliptic-curve cryptography after 2030 and disallows both after 2035: <https://csrc.nist.gov/pubs/ir/8547/final>

### 11.2 IETF hybrid and protocol specifications

9. **RFC 9954** — Stebila, Fluhrer, Gueron, *Hybrid Key Exchange in TLS 1.3*. <https://www.rfc-editor.org/rfc/rfc9954>
1. **RFC 10024** — Kwiatkowski, Kampanakis, Westerbaan, Stebila, *Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3 (`X25519MLKEM768`)*. <https://www.rfc-editor.org/rfc/rfc10024>
1. **RFC 7748** — Langley, Hamburg, Turner, *Elliptic Curves for Security (`X25519`)*. <https://www.rfc-editor.org/rfc/rfc7748>

### 11.3 Conformance and edge-case test vectors

12. **NIST ACVP-Server Official JSON Vectors** (`ML-KEM-*`, `ML-DSA-*`, `SLH-DSA-*`, `SHA3-*`, `SHAKE-*`): <https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files>
01. **C2SP Cryptographic Test Vectors (`CCTV`)** — Filippo Valsorda et al., edge-case vectors for `ML-KEM` modulus checks, implicit rejection, and `ML-DSA` hint/norm boundaries: <https://github.com/C2SP/CCTV>
01. **Project Wycheproof** — Cryptographic edge-case test vectors: <https://github.com/C2SP/wycheproof>

### 11.4 High-assurance reference implementations to study

15. **PQCA `mlkem-native`** (Linux Foundation Post-Quantum Cryptography Alliance) — C90 + AVX2 + AArch64 `ML-KEM` with CBMC loop/range contracts and HOL-Light assembly proofs. Study `mlkem/src/poly.c` for exact Barrett/Montgomery bounds: <https://github.com/pq-code-package/mlkem-native>
01. **PQCA `mldsa-native`** — High-assurance `ML-DSA` (FIPS 204) with CBMC function contracts on `poly_decompose`, `poly_make_hint`, and NTT layers: <https://github.com/pq-code-package/mldsa-native>
01. **Cryspen `libcrux`** — Formally proved Rust `ML-KEM` and `ML-DSA` (portable, AVX2, NEON) extracted via `hax` to `F*`. Study `libcrux-ml-kem/src/vector/` for clean portable vs. SIMD trait factoring: <https://github.com/cryspen/libcrux>
01. **Formosa `formosa-mlkem` & `Jasmin`** — Jasmin implementations of `ML-KEM` proved in `EasyCrypt` for functional correctness and speculative constant-time: <https://github.com/formosa-crypto/formosa-mlkem> and <https://github.com/jasmin-lang/jasmin>
01. **Open Quantum Safe (`liboqs`)** — Broad reference C library covering `ML-KEM`, `ML-DSA`, `SLH-DSA`, `FALCON`, and `HQC`: <https://github.com/open-quantum-safe/liboqs>
01. **RustCrypto `KEMs` and `signatures`** — Clean pure-Rust `ml-kem`, `ml-dsa`, and `slh-dsa` crates using const-generic array types: <https://github.com/RustCrypto/KEMs> and <https://github.com/RustCrypto/signatures>

### 11.5 Formal verification, SMT, and algebraic proof papers

21. **CryptoLine** — Tsai et al., *Certified Verification of Algebraic Properties on Low-Level Mathematical Constructs in Cryptographic Programs* (ACM CCS 2017). Splits modular and NTT proofs into SMT range checks plus ring ideal checks. Repo: <https://github.com/fmlab-iis/cryptoline>
01. **Verified NTT multiplications** — Hwang, Liu, Seiler, Shi, Tsai, Wang, Yang, *Verified NTT Multiplications for NISTPQC KEM Lattice Finalists: Kyber, SABER, and NTRU* (IACR TCHES 2022, issue 4). Verifies AVX2 and Cortex-M4 NTT code with CryptoLine. Paper: <https://tches.iacr.org/index.php/TCHES/article/view/9838>
01. **Fast AVX2 NTT** — Gregor Seiler, *Faster AVX2 optimized NTT multiplication for Ring-LWE lattice cryptography* (IACR ePrint 2018/039). Paper: <https://eprint.iacr.org/2018/039>
01. **Neon NTT** — Becker, Hwang, Kannwischer, B.-Y. Yang, S.-Y. Yang, *Neon NTT: Faster Dilithium, Kyber, and Saber on Cortex-A72 and Apple M1* (IACR TCHES 2022). Paper: <https://eprint.iacr.org/2021/986>
01. **Fiat-Crypto** — Erbsen, Philipoom, Gross, Sloan, Chlipala, *Simple High-Level Code For Cryptographic Arithmetic* (IEEE S&P 2019). Repo: <https://github.com/mit-plv/fiat-crypto>
01. **Simplex for DPLL(T)** — Dutertre, de Moura, *A Fast Linear-Arithmetic Solver for DPLL(T)* (CAV 2006). Implemented in `stdlib/std/algo/simplex.vx`.
01. **Incremental Linearization** — Cimatti, Griggio, Irfan, Roveri, Sebastiani, *Incremental Linearization for Satisfiability Modulo Nonlinear Arithmetic* (ACM TOCL 2018). Implemented in `stdlib/std/algo/smt.vx`.
01. **LRAT Proof Certificates** — Cruz-Filipe, Heule, Hunt, Kaufmann, Schneider-Kamp, *Efficient Certified RAT Verification* (CADE 2017). Implemented in `src/hir/lrat.rs` and <https://github.com/marijnheule/drat-trim>.

### 11.6 Side-channel vulnerabilities, compiler barriers, and binary checkers

29. **KyberSlash 1 & 2** — Bernstein, Bhargavan, Bhasin, Chattopadhyay, Chia, Kannwischer et al., *KyberSlash* (2023–2024). Advisory and exploits: <https://kyberslash.cr.yp.to/>
01. **Compiler Optimization Side Channels** — Simon, Chisnall, Anderson, *What You Get Is What You C: Controlling Side Effects in Mainstream C Compilers* (IEEE EuroS&P 2018).
01. **LLVM Constant-Time Support (`__builtin_ct_select`)** — Trail of Bits RFC. It proposes `llvm.ct.select`, so that `InstCombine` and SelectionDAG cannot turn constant-time selects into branches. LLVM 22.1.4 does not have it: <https://discourse.llvm.org/t/rfc-constant-time-coding-support/87781>
01. **Valgrind `ctgrind`** — Adam Langley. Mark the secrets as undefined memory, and Valgrind reports each branch and memory index that depends on them. Stock Valgrind memcheck supports this through `VALGRIND_MAKE_MEM_UNDEFINED`: <https://github.com/agl/ctgrind>
01. **`dudect`** — Reparaz, Balasch, Verbauwhede, *dude, is my code constant time?* (DATE 2017): <https://github.com/oreparaz/dudect>
01. **NVIDIA `cuPQC` SDK** — GPU warp-cooperative NTT, SHA-3/SHAKE, `ML-KEM`, and `ML-DSA` kernels for batch throughput comparisons: <https://docs.nvidia.com/cuda/cupqc/>

### 11.7 Recent cryptanalysis and migration guidance

35. **Anthropic lattice papers** — Four papers on lattice problems, with machine-checked Lean 4 proofs of their main theorems (30 November 2026). Paper 1 is *Galactic quasi-polynomial quantum algorithms for integral and module lattices*: <https://github.com/anthropics/formal-math/tree/main/lattices>
01. **CIRG assessment** — Cryptography Incident Review Group, *Initial Assessment of Anthropic's Findings on Lattice Cryptography* (30 November 2026): <https://cirg.org/statements/1/>
01. **Trail of Bits FAQ** — Keegan Ryan, *Answering your questions about Anthropic's lattice cryptography results* (1 December 2026): <https://blog.trailofbits.com/2026/12/01/answering-your-questions-about-anthropics-lattice-cryptography-results/>
01. **NSA advisory** — *NSA Advises Immediate Transition to Post-Quantum Cryptography to Protect National Security Systems* (2 December 2026): <https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662430/nsa-advises-immediate-transition-to-post-quantum-cryptography-to-protect-nation/>
01. **Rust Foundation guide** — Adam Harvey and Walter Pearce, *Rust, Post-Quantum Cryptography, and You* (4 December 2026): <https://rustfoundation.org/media/rust-post-quantum-cryptography-and-you/>

### 11.8 Vx codebase starting points

- **Vx SMT solver & proof checkers:** [`stdlib/std/algo/smt.vx`](../../stdlib/std/algo/smt.vx), [`stdlib/std/algo/sat.vx`](../../stdlib/std/algo/sat.vx), [`stdlib/std/algo/simplex.vx`](../../stdlib/std/algo/simplex.vx), [`src/hir/smt_check.rs`](../../src/hir/smt_check.rs), [`src/hir/lrat.rs`](../../src/hir/lrat.rs), [`src/hir/farkas.rs`](../../src/hir/farkas.rs), [`docs/solver/README.md`](../solver/README.md).
- **Contract & invariant lowering:** [`src/hir/prover.rs`](../../src/hir/prover.rs), [`src/hir/seam.rs`](../../src/hir/seam.rs), [`src/hir/check/type_invariants.rs`](../../src/hir/check/type_invariants.rs), [`src/hir/check/audit.rs`](../../src/hir/check/audit.rs).
- **Capabilities, SIMD, pointers, and MLIR lowering:** [`stdlib/std/root.vx`](../../stdlib/std/root.vx), [`stdlib/core/simd.vx`](../../stdlib/core/simd.vx), [`stdlib/core/ptr.vx`](../../stdlib/core/ptr.vx), [`src/hir/check/safe_mlir.rs`](../../src/hir/check/safe_mlir.rs), [`include/VxDialect.td`](../../include/VxDialect.td), [`src/dialect/VxLowering.cpp`](../../src/dialect/VxLowering.cpp).
- **Related Vx architecture notes:** [`docs/discussions/a_solver_written_in_vx_that_replaces_z3.md`](a_solver_written_in_vx_that_replaces_z3.md), [`docs/discussions/capability_types.md`](capability_types.md), [`docs/discussions/type_invariants.md`](type_invariants.md), [`docs/lang/visibility.md`](../lang/visibility.md), [`docs/language_rules_for_a_parallel_compiler.md`](../language_rules_for_a_parallel_compiler.md), [`docs/benchmarking_policy.md`](../benchmarking_policy.md). The verified-kernels design (`docs/discussions/design-verified-kernels.md`) is a separate proposal.
