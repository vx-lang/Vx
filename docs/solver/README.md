# The solver written in Vx

vxc proves facts about programs with an SMT solver: contracts, loop invariants, `relaxed`
transfers and more. The solver was z3. The solver in these pages replaces it, and it is a program in
Vx. The tracking issue is #4268, and the design is in
[a solver written in Vx that replaces z3](../discussions/a_solver_written_in_vx_that_replaces_z3.md).

These pages say how each part works, with examples. Each Vx example is a complete program. CI
compiles and runs it, and checks that it prints the text below it.

## The parts

| Part | Source | What it does | Page |
|---|---|---|---|
| SAT solver | `stdlib/std/algo/sat.vx` | Finds values for Boolean variables that make each clause true, or writes a proof that no such values exist. | [sat.md](sat.md) |
| Proof checker | `src/hir/lrat.rs` | Checks the proofs of the SAT solver, in vxc. | [sat.md](sat.md#how-vxc-checks-a-proof) |
| Bit-vector solver | `stdlib/std/algo/smt.vx` | Reads SMT-LIB, makes one Boolean variable for each bit, and solves the clauses with the SAT solver. | [bit_vectors.md](bit_vectors.md) |
| Answer checker | `src/hir/smt_check.rs` | Checks each answer of the bit-vector solver, and each `unsat` answer of the integer solver, in vxc. | [bit_vectors.md](bit_vectors.md#how-vxc-checks-an-answer), [integers.md](integers.md#how-vxc-checks-the-proof) |
| Big numbers | `stdlib/std/bigint.vx` | Integers and fractions of any size, for the arithmetic of the next steps. | [bigint.md](bigint.md) |
| Simplex | `stdlib/std/algo/simplex.vx` | Decides whether linear bounds over the rationals have a solution, or gives a Farkas certificate that shows why not. With integer variables, it searches with branch-and-bound and Gomory cuts, and the certificate is a tree. | [simplex.md](simplex.md) |
| Certificate checker | `src/hir/farkas.rs` | Checks the Farkas certificates of the simplex, and their trees for integers, in vxc. | [simplex.md](simplex.md#farkas-certificates) |
| Integer solver | `stdlib/std/algo/smt.vx` | Reads integer queries (`QF_LIA` and `QF_NIA`), makes one Boolean variable for each comparison, and joins the SAT solver and the simplex. A product of two unknowns gets lemmas of tangent planes. | [integers.md](integers.md) |

`runtime/vx_solver.vx` makes the solver a library with four C functions.
`scripts/build_solver_library.sh` builds the library beside vxc, and `src/hir/vx_solver.rs` loads
it.

vxc uses this solver by default: `src/hir/seam.rs` sends its bit-vector queries to it, and
`src/hir/prover.rs` sends its integer queries (`QF_LIA` and `QF_NIA`). vxc checks each answer of
the solver. `VX_SOLVER=z3` chooses z3.

## vxc checks every answer

A solver is a large program, and a bug in it can give a false answer. So vxc does not trust the
solver. It checks each answer with a small checker:

- For `sat`, the solver gives a value for each name. vxc puts the values into the query, and checks
  that each assertion is true.
- For `unsat`, the solver gives a proof. vxc makes the clauses of the query itself, and checks the
  proof against them.

A bug in the solver can make a check fail. Then vxc reports that it could not prove the fact. A bug
cannot make vxc accept a false fact.

## An example: one obligation of seam.rs

A producer writes `data = 42`, and then sets `flag = 1`. A consumer reads `flag`, and its contract
says: when `flag` is 1, `data` is 42. Between the two, the values cross from one memory to another,
for example from the CPU memory to the memory of an accelerator. `seam.rs` calls that crossing a
seam. It must show that the contract still holds after the crossing.
[`lang/seam_obligations.md`](../lang/seam_obligations.md) says what a seam obliges a program to
prove.

For each memory location, the query has a tag of 2 bits and a value of 64 bits. The tag is `CONST`
when the compiler knows the value. The tag is `TOP` when the location can hold any value.

The crossing is one of two kinds:

- **A synchronizing transfer** has a release and an acquire, or it waits for the copy to finish. The
  values arrive as the producer wrote them, so each tag stays `CONST`.
- **A relaxed transfer** has no order. The consumer can read an old value of each location that the
  transfer publishes, so the tag of each such location becomes `TOP`.

`seam.rs` asks the solver for a counterexample: a state after the crossing where the premise of the
contract holds and the conclusion does not. These are the two queries, in short form:

```text
contract_sync                          contract_relaxed
tag_data = CONST, val_data = 42        tag_data = TOP, val_data is free
tag_flag = CONST, val_flag = 1         tag_flag = CONST, val_flag = 1
flag is CONST 1                        flag is CONST 1
not (data is CONST 42)                 not (data is CONST 42)
```

- `contract_sync` contradicts itself: `val_data = 42` and `not (val_data = 42)`. The answer is
  `unsat`. No counterexample exists, so the contract holds.
- In `contract_relaxed`, the tag of `data` is `TOP`, so `not (data is CONST 42)` is true. The answer
  is `sat`, with values such as `val_data = 0`. That is a stale read. vxc reports warning W1027,
  "does not preserve visibility".

The solver gets the queries as SMT-LIB text. It makes one Boolean variable for each bit, and one
clause for each condition, and it solves the clauses with the SAT solver.
[A query of seam.rs](bit_vectors.md#a-query-of-seamrs) shows the exact text of both queries, the
reply of the solver, and how vxc checks it.

## The obligations of seam.rs

The tests and the benchmark use these 7 obligations. The names come from the benchmark.

| Obligation | Question | Answer |
|---|---|---|
| `contract_sync` | Can a synchronizing transfer break `data == 42` when `flag == 1`? | `unsat` |
| `contract_relaxed` | Can a relaxed transfer of `data` break it? | `sat` |
| `buffer_sync` | Can a buffer be stale after a synchronizing transfer? | `unsat` |
| `buffer_relaxed` | Can a buffer be stale after a relaxed transfer of it? | `sat` |
| `value70000_sync` | Can a synchronizing transfer change a value above 2^16? | `unsat` |
| `value70000_relaxed` | Can a relaxed transfer change it? | `sat` |
| `valuemax_sync` | Can a synchronizing transfer change the largest `u64`? | `unsat` |

An `unsat` answer means that the program is correct at that seam. A correct program gets only
`unsat` answers, so they are the ones that each compile needs.

## Use the solver in vxc

```bash
source config.local
cargo build --release
scripts/build_solver_library.sh target/release/vxc
target/release/vxc tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx
```

`VX_SOLVER_LIB` gives the path of the library when it is not beside vxc. A release of Vx has the
library in `lib/`. With `VX_SOLVER=z3`, vxc uses z3, and needs no library.

A release must run on other machines. So on Linux x86-64, the script builds the library for the
CPU x86-64-v3 (AVX2), not for each instruction of the machine that builds it.
`VX_SOLVER_CPU` names another CPU, and `VX_SOLVER_CPU=native` builds for this machine.

## The cache of answers

Each worker of vxc keeps each answer of the solver written in Vx that passed the check of vxc. For
the same query, the same commands before it and the same library, the worker gives the answer
again, with no new search. The prover can ask one query more than once in a compile. The key is
the whole text of the query, so two queries never share an answer. Each worker has its own answers,
so no worker waits for another, and a parallel compile (`-j`) gets the same answers as a normal
one.

With `VX_SOLVER_CACHE=<folder>`, the answers go to that folder too, one file for each query, named
by a hash of the query. A file has the answer and its certificate: the values for `sat`, and the
proof for `unsat`. A file can be old, or changed by hand, so vxc checks the certificate again before
it uses an answer from the folder. An answer that fails the check is not used, and the solver
answers the query again. An `unknown` has no certificate, so vxc uses it as it is. It proves
nothing, so it cannot make vxc accept a false fact.

A new build of the library is a new version: the key has a hash of the file of the library. So a new
solver does not get the answers of an old one.

## Compare the two solvers

With `VX_SOLVER=both`, each query of `seam.rs` and `prover.rs` goes to z3 and to the solver written
in Vx, and vxc uses the answer of z3. vxc prints a warning when the two disagree:

- One answers `sat` and the other `unsat`. vxc checked the answer of the solver written in Vx, so
  z3 or the checker of vxc is wrong.
- The answer of the solver written in Vx does not pass the check of vxc. Then that solver is wrong.

An `unknown` from either solver is not a disagreement. Most tests keep the output of vxc to
themselves, so set `VX_SOLVER_QUERIES` too. Then vxc also appends each disagreement, with its
query, to `disagreements.txt` in that folder:

```bash
VX_SOLVER=both VX_SOLVER_QUERIES=/tmp/queries cargo test
cat /tmp/queries/disagreements.txt
```

With `VX_SOLVER_QUERIES`, each line of `calls.txt` also has the answer of the solver written in Vx,
its time and its steps. `tests/integration_test/solvers_agree_on_random_queries.rs` sends small random
queries to both solvers in the same way, as a fuzzer.

## The queries of prover.rs

`VX_SOLVER_QUERIES=<folder>` makes vxc write each query that `prover.rs` sends to that folder, with
the answer of the solver. Each line of `calls.txt` in that folder has the hash of a query, the
answer, the microseconds, and the steps of the solver written in Vx. The steps are the ones that
the step limit counts, and the solver gives them for `(get-info :steps)`. A query that a worker
answered before takes 0 steps. `tests/solver/queries/` keeps a sample of the `QF_LIA` queries from one
run of the test suite, and its folder `nonlinear/` a sample of the `QF_NIA` queries. The
[integer solver](integers.md#tests) must give the answer of z3 on each. Its
[README](../../tests/solver/queries/README.md) says how to make a new sample.

## Speed

The steps of a query are the same on each machine, so a test can give its proofs a budget of
steps. `scripts/tools/solver_steps_at_most.sh` adds up the steps that `VX_SOLVER_QUERIES` wrote,
and fails above the budget. The package tests of `vx_pqc` give their proofs such a budget.

`benchmarks/smt_solver/` times the solver against z3 on the 7 obligations. Its
[results](../../benchmarks/smt_solver/README.md) are in `benchmarks/smt_solver/results/`.
`benchmarks/sat_solver/` times the SAT solver against CaDiCaL and Kissat.
