# std::algo::sat: the SAT solver

`std::algo::sat` finds values for Boolean variables that make each clause of a formula true. When
no such values exist, it says so, and it can write a proof of that. It is a CDCL solver
(conflict-driven clause learning), in the style of MiniSat. The source is
`stdlib/std/algo/sat.vx`.

## The problem

A formula is a list of clauses. A clause is a list of literals, and it holds when at least one of
its literals is true. A literal is a variable or its negation. As in the DIMACS format, a variable
is a number from 1, and the literal `-v` is the negation of variable `v`.

For example, these four clauses say "exactly one of x1, x2 and x3 is true":

```text
1 2 3      x1 or x2 or x3
-1 -2      not both x1 and x2
-1 -3      not both x1 and x3
-2 -3      not both x2 and x3
```

The answer is `Sat` when values exist, and `Unsat` when none exist. The answer is `Unknown` when
the solver stops at its step limit first.

## Use it

`add_clause` adds a clause, and `solve` searches. After `Sat`, `value(v)` gives the value of
variable `v`. A program can add more clauses after `solve`, and call `solve` again.

<!-- vx-doctest: run -->

```vx
import std::algo::sat;
import std::vec;

// Adds the clause of the literals `a`, `b` and `c`. A literal 0 is left out.
fn clause(s : &mut Solver, a : i32, b : i32, c : i32) -> void {
  let mut lits = Vec<i32>::new();
  for l in [a, b, c] {
    if l != 0 {
      lits.push(l);
    }
  }
  s.add_clause(&lits);
}

fn show(s : &Solver, a : Answer) -> void {
  match a {
    Answer::Sat => {
      println!("sat: x1={} x2={} x3={}", s.value(1), s.value(2), s.value(3));
    },
    Answer::Unsat => {
      println!("unsat");
    },
    Answer::Unknown => {
      println!("unknown");
    }
  }
}

fn main() -> i32 {
  let mut s = Solver::new();
  // Exactly one of x1, x2 and x3 is true.
  clause(&mut s, 1, 2, 3);
  clause(&mut s, -1, -2, 0);
  clause(&mut s, -1, -3, 0);
  clause(&mut s, -2, -3, 0);
  let a = s.solve();
  show(&s, a);
  // And x1 is false.
  clause(&mut s, -1, 0, 0);
  let b = s.solve();
  show(&s, b);
  // And x3 is false.
  clause(&mut s, -3, 0, 0);
  let c = s.solve();
  show(&s, c);
  return 0;
}
```

It prints:

```text
sat: x1=true x2=false x3=false
sat: x1=false x2=false x3=true
sat: x1=false x2=true x3=false
```

Other functions:

- `add_dimacs` reads a formula in the DIMACS text format, the format of the SAT Competition.
  `benchmarks/sat_solver/solve.vx` uses it to solve a file.
- `set_step_limit` sets the most steps that one `solve` may take. A step is a propagated literal or
  a conflict, so the answer is the same on each machine.
- `enable_proof` makes the solver record a proof of each `Unsat` answer. See
  [proofs](#proofs-lrat).
- `reset` makes the solver empty again, as `Solver::new` does. It keeps the memory of its tables,
  so the next problem needs fewer allocations.

## How the search works

The solver gives values to the variables, one at a time. It changes its mind when a clause becomes
false. Four rules do the work:

1. **Propagation.** When each literal of a clause but one is false, the last literal must be true.
   The solver gives it that value. The clause is the *reason* of the value.
1. **Decision.** When propagation gives no more values, the solver picks a variable that has no
   value, and gives it a value. Each decision starts a new *decision level*.
1. **Conflict.** When each literal of a clause is false, the values so far cannot all stay. The
   solver looks at the reasons of the values in the clause, and finds a short clause that the
   formula implies. It adds this *learned clause*, and undoes the values of the decision levels
   that the clause does not need. The learned clause then forces a new value.
1. **The end.** When each variable has a value and no clause is false, the answer is `Sat`. When a
   conflict comes at level 0, before any decision, the answer is `Unsat`.

### An example

These four clauses have no solution:

```text
clause 1:   1  2     x1 or x2
clause 2:   1 -2     x1 or not x2
clause 3:  -1  3     not x1 or x3
clause 4:  -1 -3     not x1 or not x3
```

The solver does these steps:

| Step | What happens | Why |
|---|---|---|
| 1 | Propagation gives nothing. | Each clause has two literals with no value. |
| 2 | Decision: x1 = false, at level 1. | Each variable has the same activity, so the lowest number wins. A new variable first tries false. |
| 3 | Propagation: x2 = true. | Clause 1, `1 2`, has x1 false. |
| 4 | Conflict in clause 2, `1 -2`. | x1 is false and x2 is true. |
| 5 | The solver learns the clause `1`, so x1 is true. | Clause 1 and clause 2 together give `1`: x1 or x2, and x1 or not x2. |
| 6 | Back to level 0, with x1 = true. | The learned clause has only one literal, so it needs no decision. |
| 7 | Propagation: x3 = true. | Clause 3, `-1 3`, has x1 true. |
| 8 | Conflict in clause 4, `-1 -3`, at level 0. | x1 and x3 are true. The answer is `Unsat`. |

That is 1 decision and 2 conflicts. The program in [proofs](#proofs-lrat) runs this example and
prints these counts. The table shows the search without the
[simplification](#what-makes-it-fast). With the simplification, the solver finds `Unsat` before
the search, with no decision and no conflict.

### What makes it fast

- **Simplification.** Before the first search, the solver simplifies the clauses, as SatELite does.
  It removes each clause that another clause subsumes. It removes a literal from a clause when one
  resolution step allows it. It eliminates a variable by resolution when that adds no clauses. A
  model gives each eliminated variable a value that makes its removed clauses hold.
  `set_simplify(false)` stops the simplification.
- **Two watched literals.** Each clause watches two of its literals. The solver visits a clause
  only when one of those two becomes false. Each watch also keeps one other literal of the clause,
  the *blocking literal*. When that literal is true, the clause holds, and the visit stops early.
- **The first unique implication point.** The analysis of a conflict starts with the false clause.
  It replaces the newest literal of the current level with the other literals of its reason, until
  only one literal of the current level remains, as MiniSat does. Then it leaves out each literal
  when each other literal of its reason is in the clause or has level 0.
- **Activity.** Each variable in a conflict gets more *activity*, and later conflicts add more than
  earlier ones. A decision takes the variable with the highest activity, from a heap. Equal
  activities go by number, so each run makes the same decisions.
- **Saved values.** A decision gives a variable the value that it had last.
- **Restarts.** After a number of conflicts from the Luby sequence (100, 100, 200, 100, 100, 200,
  400, and so on), the solver undoes each decision, and keeps its learned clauses.
- **Fewer learned clauses.** After 2000 conflicts, the solver deletes learned clauses, and then
  again after each gap. Each gap is 300 conflicts longer than the one before. A clause with an LBD
  of 2 or less stays, and so does each clause that is the reason of a value. Of the others, the
  solver deletes at most half, with the highest LBD first. The LBD of a clause is the number of
  decision levels in it.
- **One array for all clauses.** Each clause is a few header words and its literals, in one
  `Vec<i32>`. When deleted clauses fill half of it, the solver compacts it.

## Proofs: LRAT

After `enable_proof`, the solver records an LRAT proof of each `Unsat` answer. LRAT is a standard
proof format for SAT, and a short program can check it.

Each step of the proof adds one clause, with these numbers on one line:

```text
id  literals  0  hints  0
```

- The input clauses have the ids 1, 2, 3 and so on, in the order of `add_clause`. Each step has the
  next id.
- The *hints* are the ids of earlier clauses. They show why the new clause follows from them.
- The last step adds the empty clause, which has no literals. A formula that implies the empty
  clause has no solution.

This program solves the example above and prints its proof. It calls `set_simplify(false)`, so the
search does the steps of the table:

<!-- vx-doctest: run -->

```vx
import std::algo::sat;
import std::string;
import std::vec;

// Adds the clause of the literals `a` and `b`.
fn clause(s : &mut Solver, a : i32, b : i32) -> void {
  let mut lits = Vec<i32>::new();
  lits.push(a);
  lits.push(b);
  s.add_clause(&lits);
}

fn main() -> i32 {
  let mut s = Solver::new();
  s.enable_proof();
  s.set_simplify(false);
  clause(&mut s, 1, 2);
  clause(&mut s, 1, -2);
  clause(&mut s, -1, 3);
  clause(&mut s, -1, -3);
  match s.solve() {
    Answer::Unsat => {
      println!("unsat");
    },
    _ => {
      println!("not unsat");
    }
  }
  let mut text = Vec<u8>::new();
  for k in 0..s.proof_len() {
    s.write_lrat_step(k, &mut text);
  }
  match String::from_utf8(&text) {
    Result<String, Utf8Error>::Ok(t) => {
      print!("{}", &t);
    },
    Result<String, Utf8Error>::Err(_) => {
      println!("the proof is not text");
    }
  }
  println!("conflicts={} decisions={}", s.num_conflicts(), s.num_decisions());
  return 0;
}
```

It prints:

```text
unsat
5 1 0 1 2 0
6 3 0 5 3 0
7 0 6 5 4 0
conflicts=2 decisions=1
```

- Step 5 is the learned clause `1` of step 5 in the table, from clauses 1 and 2.
- Step 6 is the clause `3`. When propagation gives a value at level 0, the solver records a clause
  with only that literal, so that later steps can name it. Here clause 5 and clause 3 give x3.
- Step 7 is the empty clause: the conflict in clause 4.

## How vxc checks a proof

`src/hir/lrat.rs` checks a proof in vxc. For each step, it checks that the new clause follows from
its hints by *unit propagation*:

1. Make each literal of the new clause false.
1. Visit the hints in order. Each hint but the last must have exactly one literal with no value,
   and its other literals must be false. That literal becomes true.
1. The last hint must have each literal false. That is a conflict, so the new clause follows.

For the proof above:

| Step | Start | Hints | Result |
|---|---|---|---|
| `5 1 0 1 2 0` | x1 = false | Clause 1, `1 2`, gives x2 = true. Clause 2, `1 -2`, is false. | Clause `1` follows. |
| `6 3 0 5 3 0` | x3 = false | Clause 5, `1`, gives x1 = true. Clause 3, `-1 3`, is false. | Clause `3` follows. |
| `7 0 6 5 4 0` | nothing | Clause 6 gives x3 = true. Clause 5 gives x1 = true. Clause 4, `-1 -3`, is false. | The empty clause follows. |

The checker rejects a proof when a hint names no clause, when a hint does not force a literal, when
the hints give no conflict, or when no step adds the empty clause. It does not support RAT steps,
which LRAT also has, because the solver does not write them.

The checker is much smaller than the solver, and it does no search. So a bug in the solver can give
a proof that fails the check, but it cannot make vxc accept a false `unsat`.

## Speed

`benchmarks/sat_solver/` compares the solver with CaDiCaL and Kissat. The
[report of 2026-11-29](../../benchmarks/sat_solver/results/2026-11-29-m4/README.md) has the
results. On 399 files of random 3-SAT from SATLIB, the solver took 1.25 times the time of CaDiCaL.
On 20 files of the SAT Competition 2025, it solved 3 within 60 s, and CaDiCaL solved 12. #4269 is
the research on a faster solver.
