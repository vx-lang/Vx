# A solver written in Vx that replaces z3

Status: proposed, for review. Issues: #4268 (the solver) and #4269 (research on SIMD and the GPU).

vxc uses z3 to prove contracts, loop invariants, `Verified<T>` asserts, `raw::` bounds and
`relaxed` transfers. This note plans a solver that replaces z3. We write the solver in Vx, and it
lives in the stdlib. At the end of this work, Vx needs no outside solver.

## 1. What vxc asks z3 today

There are two kinds of query.

- `src/hir/prover.rs` sends integer arithmetic. The logic is `QF_LIA`, or `QF_NIA` when a fact
  multiplies two variables or takes a remainder by a variable.
- Its terms are `+`, `-`, `*`, `mod` by a constant, `ite`, `and`, `or`, `not` and comparisons.
  There are no quantifiers, arrays or uninterpreted functions.
- Wrapping arithmetic is `mod 2^n`, so constants as large as 2^64 occur.
- The prover starts one z3 process for each query. It reads only `sat`, `unsat` or `unknown`. A
  step limit (`rlimit`) makes the answer the same on every machine.
- `src/hir/seam.rs` sends bit-vector queries (`QF_BV`) to one z3 process that stays open. It uses
  `push`, `pop` and `get-value`, and shows the values in its error messages.

#433 measured about 55 µs inside z3 for each seam query, plus 0.37 ms to start z3. The queries
are small and many. So the solver of the compiler runs on the CPU, and the GPU work of section 6 is
for users with large SAT problems.

## 2. Design

### 2.1 Where the code goes

The SAT solver goes in `std::algo::sat`. The arithmetic and bit-vector parts go in
`std::algo::smt`. Big integers and rationals go in `std::bigint`.

### 2.2 How vxc calls the solver

vxc compiles the solver to an object file with `extern fn` entry points. The build links it with the
Vx runtime into a shared library beside vxc, like the stdlib. vxc loads the library once for each
compile, and passes the handle to each check. The compiler has no global state
(`docs/parallel_compiler_architecture.md` 2.7), so no cell holds the handle.

### 2.3 Bootstrap

The code of the solver must compile without a solver. Two rules already make that possible:

- A program without contracts compiles without z3.
- A stdlib contract must hold by its form, with no solver.

So cargo builds vxc, vxc builds the solver library, and then vxc uses it. The solver keeps to
contracts that hold by their form, until the solver can check its own contracts.

### 2.4 Input

The first input format is the subset of SMT-LIB that vxc sends today. Then vxc can send one query
to z3 and to the Vx solver, and compare the two answers. A binary format can come later, if the
time to print and read the text shows in a measurement.

### 2.5 vxc checks every answer

For `sat`, the solver returns a value for each name, and vxc evaluates the query with those values.
For `unsat`, the solver returns a certificate, and a small checker in vxc (Rust) checks it:

- an LRAT proof for the Boolean part. LRAT is a standard SAT proof format that is fast to check.
  Each step lists the clauses that its check uses.
- a Farkas certificate for each arithmetic conflict: a weight for each fact, so that the weighted
  sum gives `0 < 0`.
- a tree of such certificates for branch-and-bound.

The checker does the simple translations itself: the Tseitin clauses of a formula, bit-blasting (one
Boolean variable for each bit), and `mod` by a constant. So the checker trusts only its own code. A
bug in the solver can make a proof fail, but it cannot make vxc accept a false fact.

This also answers a question about the bootstrap of section 2.3. The solver can prove facts about
its own code, because its answers do not need to be trusted.

### 2.6 Exact numbers

Simplex uses exact rationals, never floats. A number is an `i64` until an operation on it
overflows, and a big integer after that. The `mod 2^64` terms of wrapping arithmetic need big
integers from the first query.

### 2.7 The same answer everywhere

- The limit counts steps, never seconds.
- The heuristics use no randomness, or a fixed seed.
- Each query is independent of the others. So a normal compile and a parallel compile (`-j`) give
  the same answers.
- When the solver stops at its limit, vxc reports that it could not prove the fact. vxc does the
  same today when z3 answers `unknown`.

### 2.8 Caches

A cache can make an answer come sooner. It must never change an answer.

- **An exact-query cache.** The key is a hash of the query in a canonical form, plus the version of
  the solver. The value is the answer and its certificate.
- On a hit, vxc checks the certificate again. So a hash collision or an old entry cannot make vxc
  accept a false fact. Checking a certificate usually costs much less than solving the query.
- A cache in memory can remove the repeated queries of #3334, where the driver checks each function
  twice. A cache on disk lets the next build skip each query that did not change, as #2971 plans
  for contracts and comptime facts.
- Each worker gets its own cache in memory, so there are no locks. The cache on disk keeps one file
  for each entry, named by its hash. A worker writes a temporary file and renames it.
- **No lemmas shared between queries.** A lemma from one query can help another query finish within
  the step limit. Then the answer depends on the order of the queries, and `-j` can give a
  different answer.
- **Structural hashing inside a query.** Equal subterms share one node, so the Tseitin translation
  and the bit-blaster do the work once. ABC does the same for its and-inverter graphs.

## 3. The parts of the solver

### 3.1 SAT

A CDCL (conflict-driven clause learning) solver on the CPU:

- two watched literals for each clause, with a blocking literal beside each watch,
- a VSIDS-style variable order, phase saving and restarts,
- removal of learned clauses with a high LBD (the number of decision levels in a clause),
- an LRAT proof for each `unsat` answer.

We test it on SAT Competition instances against CaDiCaL. It does not need to match CaDiCaL to
serve the compiler, but the measurement shows where it stands.

### 3.2 Bit-vectors

Bit-blasting changes each bit-vector term into one Boolean variable for each bit, and the SAT
solver solves the result. The seam queries use 2-bit tags and small values, so they stay small.
`push` and `pop` keep a stack of assertion scopes, and `get-value` reads the model.

### 3.3 Linear arithmetic

The dual simplex of Dutertre and de Moura (CAV 2006), which Yices and z3 also use:

- Each comparison becomes a bound on a variable or on a slack variable.
- The tableau stays fixed while bounds come and go, so a backtrack is cheap.
- The solver finds new bounds from old ones, and gives them to the SAT solver as forced literals.
- A conflict comes with its Farkas certificate.

### 3.4 Integers

Branch-and-bound on top of simplex. When simplex gives `x = 2.5`, the solver tries `x <= 2` and
then `x >= 3`. Three more parts help:

- the GCD test. For example, `2x + 4y == 3` has no integer solution.
- Gomory cuts, or "cuts from proofs" (Dillig, Dillig and Aiken, CAV 2009), for queries where
  branch-and-bound does not stop.
- `x mod k` becomes `r`, with `x == k*q + r` and `0 <= r < k`.

### 3.5 DPLL(T)

DPLL(T) is the connection between the SAT solver and simplex. Each comparison becomes a SAT literal.
Simplex checks the literals that the SAT solver set. It returns each conflict as a new clause, with
the certificate of that clause.

### 3.6 Nonlinear integers

`QF_NIA` is undecidable in general, so `unknown` stays a possible answer.

- First, bit-blast the products of names whose range is a fact. Each Vx integer type has a fixed
  width, so such a product has a finite range.
- Then add incremental linearization (Cimatti, Griggio, Irfan, Roveri and Sebastiani, 2018).
- That paper treats a product as a function, so two products with the same factors are equal. A
  lemma says it: two products whose factors are equal up to their signs are equal up to their
  signs. A function of integers (`declare-fun` with parameters) has the same kind of lemma, the
  congruence lemma of docs/solver/integers.md.

## 4. Steps

1. `std::bigint`: big integers and rationals.
1. `std::algo::sat`: the CDCL solver of section 3.1, with LRAT proofs.
1. The certificate checker in vxc, first for LRAT.
1. Bit-blasting for `QF_BV`, with `push`, `pop` and `get-value`. After this step, `seam.rs` can use
   the Vx solver.
1. Linear arithmetic over the rationals (section 3.3).
1. Integers (section 3.4).
1. DPLL(T). After this step, `prover.rs` can use the Vx solver for `QF_LIA`.
1. Nonlinear integers (section 3.6).
1. Compare the two solvers. `VX_SOLVER=both` sends each query of the test suite to both solvers and
   reports each disagreement. A fuzzer sends random queries to both.
1. Add the exact-query cache, first in memory and then on disk.
1. Make the Vx solver the default. Measure the time for each query against z3, as
   `docs/benchmarking_policy.md` says.
1. Remove z3 from vxc, CI and the book. Then #375 is not needed, and the prebuilt binaries of #368
   need no z3 on the machine of the user.

## 5. Where the time of a SAT solver goes

A CDCL solver spends most of its time in unit propagation. When a literal becomes false, the solver
visits each clause that watches it. A clause with only one unassigned literal forces that literal,
and the solver adds the literal to a queue.

Two ideas look like shortcuts for this loop. Each works only in part.

**Masks over several links of a chain.** The watchers of one false literal are independent of each
other, so a vector step can check 8 or 16 of them, with a gather and a mask. The literals in the
queue are independent too, so each one can get its own lane. But link 2 of a chain needs the watch
list of the literal that link 1 forced, and its address is not known until link 1 ends. So a chain
still needs one step for each link. The gain is more memory loads at the same time.

**A table of saved chains.** A chain through a long clause holds only for some values of the other
literals. Take the clauses `(¬a ∨ ¬b ∨ c)` and `(¬c ∨ d)`. Setting `a` forces `c` only when `b` is
true. So a table that maps `a` to `c, d` gives wrong answers. A key that also holds the values of
the other literals gives right answers, but reading those values costs the same loads as the
chain.

A saved shortcut that holds for every assignment is a clause. Learned clauses already save work in
this way. A chain through binary clauses also holds for every assignment, so the solver can store
it as bitsets, or as new binary clauses (hyper-binary resolution).

## 6. SIMD and the GPU

#4269 plans this research. It extends the CPU solver of section 3.1. The goal is a measured result
against Kissat and CaDiCaL on SAT Competition instances. A gain on some kinds of instances only is
still a useful result.

1. **SIMD unit propagation with masks** (section 5). Measure first: count the queued literals at
   each propagation step. If the queue often holds 4 or more literals, build the lane version. Each
   lane records its watch changes, and the solver applies them after the step in lane order, so the
   answer is the same in every run.
1. **GPU local search beside the CDCL search.** Thousands of ProbSAT-style walkers run on the GPU.
   Their best assignment sets the preferred value of each variable in the CDCL search, as Kissat
   does with its own walker. On Apple silicon the CPU and the GPU share memory, so the handoff needs
   no copy. Local search alone cannot prove `unsat`.
1. **GPU simplification.** Bounded variable elimination, subsumption and strengthening over all
   clauses at once, as ParaFROST does (Osama and Wijs).
1. **Parallel LRAT checking.** A checker can check all RUP steps of a proof at the same time,
   because each step lists the clauses it uses. Unit propagation alone checks a RUP step. Steps
   that need the RAT rule stay in order.
1. **Cube-and-conquer across devices.** A lookahead solver splits a problem into many cubes, and
   CDCL workers solve the cubes on every CPU core. Heule, Kullmann and Marek solved the Boolean
   Pythagorean triples problem this way in 2016.
1. **Saved chains of forced literals** (section 5). Store the closure of the binary clauses as
   bitsets for the literals that the search uses most. Probe many literals at once, one probe for
   each GPU lane or CPU core.

## 7. Open questions

1. **How the build makes the library.** A cargo build script runs before vxc exists, so it cannot
   run vxc. A script or a second cargo step must build the library, and CI and the release must
   run it.
1. **Certificates for cuts.** A Gomory cut is a weighted sum of facts with its constant rounded. Its
   certificate is the weights, but the checker must also check the rounding. Is that simple enough
   for the checker?
1. **Certificates with `push` and `pop`.** Each `check-sat` gets a certificate for the assertions in
   scope. The checker must know which assertions those are.
1. **The ABI between vxc and the library.** SMT-LIB text crosses it first. When does a binary format
   pay for its cost?
