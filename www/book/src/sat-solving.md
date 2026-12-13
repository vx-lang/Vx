# Solving constraints with SAT

Many problems ask for values that keep a list of rules: a puzzle, a timetable, a set of options
that must fit together, or two pieces of code that must agree on every input. A SAT solver solves
such a problem once you write the rules as clauses over true-or-false variables. The standard
library has two solvers, both written in Vx:

- `std::algo::sat` solves clauses. It is a CDCL solver (conflict-driven clause learning), in the
  style of MiniSat.
- `std::algo::smt` solves formulas over fixed-width integers. It reads the standard SMT-LIB text
  format, and it uses `std::algo::sat` to find the answer.

vxc can use these solvers in place of z3 for some of its own checks, and
[#4268](https://github.com/vx-lang/Vx/issues/4268) plans to replace z3 with them.

## Variables, literals and clauses

- A *variable* has a number: 1, 2, 3 and so on. Its value is true or false.
- A *literal* is a variable `v`, or its negation `-v`.
- A *clause* is a list of literals. It holds when at least one of its literals is true.
- A *formula* is a list of clauses. It holds when each of its clauses holds.

`solve` gives one of three answers:

- `Answer::Sat`: values exist that make each clause hold. `value(v)` gives the value of variable
  `v`.
- `Answer::Unsat`: no such values exist.
- `Answer::Unknown`: the solver reached its step limit before it found an answer. A solver has no
  limit until you set one.

## A first program

Three rules decide who comes to a party. Variable 1 is true when Alice comes, 2 when Bob comes,
and 3 when Carol comes (`book_sat_who_comes_to_the_party.vx`):

```rust
{{#include ../../../tests/backend/pass/book_sat_who_comes_to_the_party.vx:program}}
```

It prints:

```text
sat: alice=true bob=true carol=false
sat: alice=true bob=true carol=false
unsat: no guest list keeps each rule
```

- The rule "if Alice comes, Bob comes" is the clause `-1 2`: Alice does not come, or Bob comes.
- A program can add clauses after `solve`, and call `solve` again. During a search, the solver adds
  *learned clauses*, which follow from the other clauses. It keeps them, so the next search is often
  faster.
- After the last two clauses, neither Bob nor Carol can come. Alice cannot come either, because if
  she comes, Bob comes. But Alice or Carol must come, so the answer is `Unsat`.

## Rules as clauses

Most rules become clauses in one of these ways:

| Rule | Clauses |
|---|---|
| `a` is true | `a` |
| if `a`, then `b` | `-a b` |
| `a` exactly when `b` | `-a b` and `a -b` |
| at least one of `x1` to `xn` | `x1 x2 ... xn` |
| at most one of `x1` to `xn` | `-xi -xj` for each pair `i < j` |
| exactly one of `x1` to `xn` | the clauses of "at least one" and of "at most one" |
| `c` is `a` and `b` | `-c a`, `-c b` and `c -a -b` |
| `c` is `a` or `b` | `c -a`, `c -b` and `-c a b` |
| `c` is `a` xor `b` | `-c a b`, `-c -a -b`, `c -a b` and `c a -b` |

The last three rows make a new variable `c` equal to a part of a formula. Then a large formula
becomes many short clauses, with one new variable for each part. This is the Tseitin translation.
`new_var` gives the number of a new variable.

"At most one" needs a clause for each pair. For 8 variables, that is 28 clauses. For 1000
variables, it is 499,500 clauses. With extra variables, a long list needs fewer clauses. The
sequential counter is one such translation.

## Eight queens

Put eight queens on a chess board so that no two share a row, a column or a diagonal. Variable
`r * 8 + c + 1` is true when a queen stands on row `r` and column `c`. The program prints the first
solution, then counts all of them (`book_sat_eight_queens.vx`):

```rust
{{#include ../../../tests/backend/pass/book_sat_eight_queens.vx:program}}
```

It prints:

```text
Q . . . . . . .
. . . . Q . . .
. . . . . . . Q
. . . . . Q . .
. . Q . . . . .
. . . . . . Q .
. Q . . . . . .
. . . Q . . . .
92 solutions
```

- A function such as `square` gives each fact its variable number. Keep that mapping in one place.
- To find every solution, add a *blocking clause* after each `Sat`: a clause that does not hold for
  this solution. Here the clause names the 8 squares with a queen. Each other solution moves at
  least one queen, so the clause holds for it. When no solution remains, `solve` answers `Unsat`.

## When no solution exists

Put 3 pigeons in 2 holes, so that each pigeon sits in a hole and no two pigeons share a hole.
Variable `p * 2 + h + 1` is true when pigeon `p` sits in hole `h`. The program also tries 10 pigeons
in 9 holes, with a limit on the steps of the search (`book_sat_pigeons_and_holes.vx`):

```rust
{{#include ../../../tests/backend/pass/book_sat_pigeons_and_holes.vx:program}}
```

It prints:

```text
3 pigeons, 2 holes: unsat
9 clauses, 13 proof steps
10 2 -3 0 1 4 0
11 2 -5 0 1 5 0
12 -3 -4 0 10 7 0
13 -3 -6 0 10 8 0
14 -5 -4 0 11 7 0
15 -5 -6 0 11 8 0
16 4 -5 0 2 6 0
17 4 -6 0 2 13 0
18 -5 -6 0 16 9 0
19 -5 0 16 14 0
20 -6 0 17 9 0
21 -6 -5 0 17 14 0
22 0 19 20 3 0
10 pigeons, 9 holes: unknown after 6314 conflicts
```

### A proof of `Unsat`

A wrong `Sat` is easy to check: put the values in each clause. A wrong `Unsat` is not, so the solver
can write a proof. Call `enable_proof` before the first `add_clause`. After `Unsat`, the proof is
in the LRAT format, one step on each line:

```text
id  literals  0  hints  0
```

- Each step adds a clause that follows from earlier clauses. The input clauses have the ids 1 to 9,
  in the order of `add_clause`, so the first step has the id 10.
- The *hints* are the ids of the clauses that show why the new clause follows.
- The last step adds the empty clause, which has no literals. If a formula implies the empty
  clause, the formula has no solution.

To check a step, assume that its clause is false. Then use each hint in order. Each hint must force
one more value. The clause of the last hint must become false. Step 10 says `2 -3`: pigeon 0 is in
hole 1, or pigeon 1 is not in hole 0. Assume that both are false. Then variable 2 is false, and
variable 3 is true.

| Hint | Clause | What it gives |
|---|---|---|
| 1 | `1 2` | pigeon 0 is in hole 0 |
| 4 | `-1 -3` | false: pigeons 0 and 1 are both in hole 0 |

Here the simplification before the search finds the answer alone, so the search makes no step.
Steps 10 to 21 are resolvents of the variables that it eliminates (see below). Steps 19 and 20 give
`-5` and `-6`: pigeon 2 is in no hole. Then clause 3, `5 6`, is false, and step 22 is the empty
clause.

A checker needs only this one check, so it can be short and simple. `lrat-check`, in the
[drat-trim](https://github.com/marijnheule/drat-trim) repository, reads a DIMACS file and an LRAT
proof. vxc has its own checker for the proofs of the queries that it sends.

### A step limit

Some formulas need a very long search. A CDCL search that answers `Unsat` builds a proof by
*resolution*: each step joins two clauses into one. For a pigeon formula, each such proof is
exponentially long in the number of pigeons. `set_step_limit` sets the most steps that one `solve`
may take. A step is a value that the search gives a variable, or a *conflict*: a clause with each
literal false. The limit counts steps, not seconds, so the answer is
the same on each machine. In this run, the limit of 100,000 steps stopped the search after 6314
conflicts.

## Simplification before the search

Before its first search, `solve` simplifies the clauses, as the SatELite preprocessor of MiniSat
does:

- *Subsumption* removes a clause that contains all the literals of another clause. When the
  shorter clause holds, the longer one holds too.
- *Strengthening* removes a literal from a clause. Take `a b c` and `-a b`. Their resolvent is
  `b c`, which has the literals of `a b c` but `a`. So `b c` replaces `a b c`.
- *Variable elimination* removes a variable `v`. Each clause with `v` joins each clause with `-v`
  into a *resolvent*, a clause without `v`. The resolvents replace the clauses of `v` when they
  are no more than those clauses.

After `Sat`, `value` gives each eliminated variable a value that makes its removed clauses hold. A
clause that `add_clause` adds later on an eliminated variable brings back the clauses of the
variable. `num_eliminated`, `num_subsumed` and `num_strengthened` count the changes, and
`set_simplify(false)` turns the simplification off. On large formulas, such as those of the SAT
Competition, the simplification can remove many variables and clauses before the search starts.

## Probing

After 2000 conflicts, and then after each 5000 more, the search *probes* literals. A probe gives one
literal the value true, with no other decision, and finds the values that follow. A probe can learn
three things:

- The probe ends in a conflict. Then the literal is false in each solution, and the solver adds
  that as a clause of one literal. Such a literal is a *failed literal*.
- The probe of `a` gives `d` its value through a clause of three literals or more. Then `-a d`
  holds, and the solver adds that clause. This is *hyper-binary resolution*. When the solver
  deletes learned clauses, it also deletes each such clause that no conflict used since the last
  deletion.
- The probe of `a` and the probe of `-a` both give `d` the value true. Then `d` is true in each
  solution. Only `probe_all` finds this, because a round of the search probes at most one value
  of a variable.

The solver probes a literal only when a clause of two literals gives another value after it. The
search also skips `a` when a clause `x a` exists, because the probe of `-x` gives `a` the value
true and finds more. It probes a variable again only when the values that hold with no decision
changed since its last probe. A round of probes stops after a tenth of the propagations that the
search made since the last round. `probe_all` probes each variable once at the time of the call. `num_probes`, `num_failed_probes`,
`num_hyper_binary` and `num_forced_both_ways` count the probes and what they found, and
`set_probe(false)` turns probing off. The proof has a step for each clause that a probe adds.

## Solving on several tasks

`CubeSolver` from `std::algo::sat_cubes` solves one problem on several tasks, as
*cube-and-conquer* solvers do. First, `split_cubes` splits the problem into *cubes*. It builds a
tree, and each node makes one variable true in one child and false in the other. A cube is the
list of literals from the root to a leaf, so each assignment makes the literals of exactly one cube
true. A node takes the variable whose two values force the most literals, as a *lookahead* solver
measures it. Then each task keeps one solver, and takes one cube after another. It solves the
problem with the literals of the cube as assumptions (`set_assumptions`), so the clauses that it
learns for one cube hold for the next ones. The problem has a solution when one cube has one, and
no solution when no cube has one. When the failed assumptions of a cube are fewer than its
literals, no task searches the other cubes that have them: these cubes have no solution either.
One more job solves the whole problem, so a problem that one solver solves fast stays fast. Each
task gives the other tasks the clauses of at most 8 literals that it learns, and `set_share_limit`
sets another limit. These clauses hold in each cube. The job of the whole problem adds none of
them, so that its search stays the search of one solver. This program puts 6 pigeons in 5 holes
(`book_sat_solve_in_cubes.vx`):

```rust
{{#include ../../../tests/backend/pass/book_sat_solve_in_cubes.vx:program}}
```

It prints `unsat: 8 cubes`.

The tasks read the clauses that `add_clause` kept, so call `keep_input_clauses` before the first
`add_clause`. When a cube has a solution, when each cube has none, or when a task finds that the
whole problem has none, the other tasks stop. So the solution can depend on the order in which the
tasks run, but the answer does not.

After `enable_proof`, an `Unsat` answer of `CubeSolver` has an LRAT proof. Read it with
`proof_len`, `proof_clause`, `proof_hints` and `write_lrat_step`, as for a `Solver`. The proof of
each task has a clause for each of its cubes: the negations of the failed assumptions. A task cites
a clause from another task by the step of that task, so the proof puts the steps of the tasks in an
order where each step comes after the steps that it cites. Then one step for each node of the tree
joins the clauses of its two children, up to the empty clause at the root. When a task finds that
the whole problem has no solution, the proof has the steps of that task and the steps that they
cite. `set_whole_problem_task(false)` turns the job of the whole problem off.

## Reading DIMACS files

DIMACS is the text format of the SAT Competition. A line `p cnf <variables> <clauses>` comes first,
and each clause is a list of literals that ends with 0. `add_dimacs` reads it. It gives the number
of clauses. For text with an error, it gives the position of the first wrong byte
(`book_sat_read_dimacs.vx`):

```rust
{{#include ../../../tests/backend/pass/book_sat_read_dimacs.vx:program}}
```

It prints:

```text
2 clauses
sat: x1=false x2=true
not DIMACS at byte 12
```

[`benchmarks/sat_solver/solve.vx`](https://github.com/vx-lang/Vx/blob/main/benchmarks/sat_solver/solve.vx)
is a complete program that reads a DIMACS file and solves it. The reports in
[`benchmarks/sat_solver`](https://github.com/vx-lang/Vx/tree/main/benchmarks/sat_solver) compare
the solver with CaDiCaL and Kissat.

## Clauses on the GPU

A kernel can read the clauses of a `Solver` where they are. `clause_words` gives a pointer to the
clause store, and `num_clause_words` gives its length. Each clause is `CLAUSE_HEADER` words and
then its literals. The first word is the number of literals. A literal of variable `v` is
`2 * (v - 1)`, and its negation is `2 * (v - 1) + 1`. `clause_starts` gives where each clause
starts. A clause of one literal is not in the store, because the values at level 0 hold it. The
store stays where it is until the next call that changes the solver.

`count_false_clauses` of `std::algo::sat_gpu` is such a kernel. It counts the clauses that an
assignment makes false, with one lane for each clause. On a Mac, the CPU and the GPU share one
memory, so a view of the store reaches the kernel with no copy.
`tests/optimizations/pass/a_gpu_kernel_counts_the_false_clauses_of_a_sat_solver.vx` is a complete
program.

### Local search on the GPU

`WalkSolver` of `std::algo::sat_gpu` solves a `Solver` with local search beside the search.
`WalkSolver::new(walkers, flips)` sets the number of walkers of each walk and the most flips of
each walker. A walker starts from the phases of the solver. It takes a random false clause, and
flips one of its variables, as ProbSAT does. A flip that makes fewer clauses false is more likely.
Each walker runs on a lane of the GPU, so a walk uses no core of the CPU.

`ws.solve(&mut s)` starts the first walk after 1000 conflicts, and the search goes on meanwhile. At
the next restart point, the walk stops. Each variable then gets its value at the best point of all
walkers as its phase: the point with the fewest false clauses. The next walk starts from there. The
gap between two walks grows by 1000 conflicts each time. `ws.walk(&mut s)` runs one walk to its
end, and sets the phases.

Local search cannot show that a formula has no solution. So a walk changes only the order of the
search, and the LRAT proof of `Unsat` does not change. The walkers use integers only, so the GPU
and the CPU copy of the kernels (`VX_METAL=0`) give the same walk.
`tests/optimizations/pass/local_search_on_the_gpu_gives_a_sat_solver_its_phases.vx` is a complete
program. The walkers run only with a machine file that has GPU memory, such as
`fleet/m4-uma.vx`. With no such file, a walk makes no flip.

## Integers of fixed width

Many questions about code are questions about integers of a fixed width: does this bit trick give
the right answer for every `u32`? `std::algo::smt` answers them. A `Session` reads commands in
SMT-LIB, the standard text format of SMT solvers, and writes the answers, as `z3 -in` does. It
makes one SAT variable for each bit of each number, and solves the clauses with `std::algo::sat`.

The SMT-LIB logic is `QF_BV`. Its numbers are bit-vectors: `(_ BitVec 32)` is a 32-bit number.
The operators include `bvadd`, `bvsub`, `bvmul`, `bvand`, `bvor`, `bvxor`, `bvnot`, `bvneg`, the
shifts `bvshl`, `bvlshr` and `bvashr`, the comparisons (`bvult`, `bvslt` and the others), `concat`
and `extract`. Division and remainder are not there yet.

This program factors 143, and tests two claims about `+`, `|`, `&` and `^`
(`book_smt_bit_vectors.vx`):

```rust
{{#include ../../../tests/backend/pass/book_smt_bit_vectors.vx:program}}
```

It prints:

```text
sat
((x #x000b)
 (y #x000d))
unsat
sat
((a #x7ffffffe)
 (b #x7ffffffe))
```

- `get-value` gives values in hexadecimal: `x` is 11 and `y` is 13, and 11 × 13 = 143.
- `push` and `pop` put assertions in a scope. `pop` removes the assertions made after the matching
  `push`.
- To prove a fact for every value, assert that the fact is false. If the answer is `unsat`, no
  value makes the fact false. So `a + b == (a | b) + (a & b)` holds for each of the 2^64 pairs of
  32-bit numbers.
- `a + b == a ^ b` does not hold. For the values above, `a + b` is `#xfffffffc` and `a ^ b` is
  `#x00000000`. Each bit that is 1 in both numbers gives a carry to the next bit of the sum, and
  `^` has no carry.

After `(set-option :produce-proofs true)`, `(get-proof)` gives the LRAT proof of an `unsat`
answer.

## How the solvers work

[`docs/solver/`](https://github.com/vx-lang/Vx/tree/main/docs/solver) explains the inside of the
solvers, with examples: how the CDCL search works, the LRAT format, how operators become clauses,
and how vxc checks each answer.
