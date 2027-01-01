# std::algo::smt: integer queries

`std::algo::smt` also answers questions about integers: linear arithmetic, the SMT-LIB logic
`QF_LIA`, products of two unknowns, the logic `QF_NIA`, and functions of integers, the logics
`QF_UFLIA` and `QF_UFNIA`. These are the questions that
`src/hir/prover.rs` asks about contracts and loop invariants. The reader and the
[bit-blaster](bit_vectors.md) are the same as for bit-vectors. Each integer comparison becomes one
Boolean variable of the [SAT solver](sat.md). The [simplex](simplex.md) checks the comparisons
that the SAT solver sets. The source is `stdlib/std/algo/smt.vx`.

## What it reads

- **Sorts:** `Int`, with `Bool` and `(_ BitVec n)`.
- **Constants:** decimal numerals of any size, such as `18446744073709551616` (2^64). A negative
  number is `(- 5)`.
- **Int operators:** `+`, `-`, `*`, `mod`, `div` and `ite` with Int branches. A product of two
  unknowns, and `mod` and `div` by an unknown, are nonlinear. [Products of two
  unknowns](#products-of-two-unknowns) says how the solver answers them.
- **Comparisons:** `<=`, `<`, `>=`, `>`, `=` and `distinct`. Each can have more than two
  arguments, such as `(<= 0 i n)`.
- **Functions:** `(declare-fun f (Int Int) Int)` declares a function with Int parameters and an
  Int value. [Functions](#functions) says how the solver answers a query with them.
- **Commands:** the commands of the bit-vector solver. `get-value` gives an Int name as `5` or
  `(- 5)`.

## Use it

<!-- vx-doctest: run -->

```vx
import std::algo::smt;
import std::string;
import std::vec;

// The bytes of the string literal `s`, without the NUL at its end.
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
(declare-const i Int)
(declare-const n Int)
(push 1)
(assert (= n (mod (+ i 1) 256)))
(assert (< n i))
(check-sat)
(get-value (i n))
(pop 1)
(push 1)
(assert (<= 0 i))
(assert (< i n))
(assert (<= n 10))
(assert (not (<= (+ i 1) 10)))
(check-sat)
(get-proof)
(pop 1)
"), &mut out);
  print!("{}", &out);
  return 0;
}
```

It prints:

```text
sat
((i 255)
 (n 0))
unsat
(proof
(lemma 6 -4 5 -3
 (leaf (1 4) (1 -5) (1 3)))
7 0 4 5 3 6 0
)
```

- The first query asks for an `i` whose next value, in 8-bit wrapping arithmetic, is below `i`.
  The answer is `i = 255`, where `(255 + 1) mod 256` is 0.
- The second query is a loop index: `0 <= i < n <= 10`. It asks whether `i + 1 <= 10` can be
  false. It cannot, and [The loop](#the-loop) follows this query step by step.

## From terms to atoms

The reader folds constants as it reads. The prover writes wrapping arithmetic as
`(- (mod (+ x 9223372036854775808) 18446744073709551616) 9223372036854775808)`. When `x` is a
constant, the reader makes one constant of the whole term. An `ite` whose condition folds to
`true` or `false` is its branch.

Each `check-sat` then makes clauses, as for bit-vectors. Each Int term is a linear sum of integer
variables plus a constant. Each comparison is a fact `s <= b`:

| Comparison | Fact |
|---|---|
| `(<= a b)` | `a - b <= 0` |
| `(< a b)` | `a - b <= -1`, because the values are integers |
| `(>= a b)`, `(> a b)` | `(<= b a)`, `(< b a)` |
| `(= a b)` | The AND gate of `a - b <= 0` and `a - b >= 0` |
| `s >= b` | The negation of `s <= b - 1` |

Two rules make equal facts one variable:

- The solver divides a fact by the GCD of its coefficients, and rounds the bound down. So
  `2x + 2y <= 7` is `x + y <= 3`. This also finds the facts with no integer solution:
  `(= (* 2 x) 1)` is the AND of `x <= 0` and its negation, which is false.
- When the coefficient of the lowest variable is below zero, `s <= b` is the negation of
  `-s <= -b - 1`. So `x >= 0` is the negation of `x <= -1`.

Each fact that remains is an *atom*: one Boolean variable, and a bound on one variable of the
simplex. That variable is a name, or a row of the simplex for a sum. The atoms `x - y <= 0` and
`x - y <= -1` share the row of `x - y`.

Two operators add variables and clauses:

- `(mod t k)` and `(div t k)` add the variables `q` and `r`, with `t == k*q + r` and
  `0 <= r <= |k| - 1`. These are four unit clauses of atoms. `(mod t k)` is `r`, and
  `(div t k)` is `q`. Two such terms with the same `t` and `k` share `q` and `r`. Two more
  clauses make `q` 0 when `t` is from 0 to `|k| - 1`. So a wrap of a sum that stays in its range
  is that sum, with no search for an integer `q`. The search tries this case first.
- `(ite c a b)` of Ints adds a variable `v`, with the clauses `c => v == a` and
  `(not c) => v == b`.

The top of `smt.vx` lists these rules exactly, with the order in which the variables get their
numbers. The checker in vxc must make the same clauses, so the order is part of the rules.

## The loop

The SAT solver and the simplex take turns:

1. The SAT solver finds values for the Boolean variables, or answers `unsat`.
1. The simplex gets a bound for each atom. A true atom `s <= b` is the bound `s <= b`, and a false
   one is `s >= b + 1`.
1. The simplex searches for integer values inside the bounds, with
   [branch-and-bound and cuts](simplex.md#integers). When it finds them, the answer is `sat`.
1. Else its certificate names some of the bounds. Their atoms cannot all have these values, so
   the negation of each is a new clause, a *lemma*. The loop goes back to step 1.

Each lemma makes the values of step 1 false, so the SAT solver never gives them again. There are
only finitely many values for the atoms, so the loop ends. `(set-option :rlimit n)` limits the
steps of the SAT solver and the simplex together. After the limit, the answer is `unknown`.

The second query of the example has four atoms. Variable 1 is true, and the names `i` and `n`
are variables 0 and 1 of the simplex.

| Assertion | Fact | Clause |
|---|---|---|
| `(<= 0 i)` | not atom 2, `i <= -1` | 2: `-2` |
| `(< i n)` | atom 3, `i - n <= -1` | 3: `3` |
| `(<= n 10)` | atom 4, `n <= 10` | 4: `4` |
| `(not (<= (+ i 1) 10))` | not atom 5, `i <= 9` | 5: `-5` |

The unit clauses set each atom. The simplex gets `i >= 0`, `i - n <= -1`, `n <= 10` and
`i >= 10`. The last three have no solution:

| Weight | Bound | Written as `e <= 0` |
|---|---|---|
| 1 | atom 4: `n <= 10` | `n - 10 <= 0` |
| 1 | not atom 5: `i >= 10` | `10 - i <= 0` |
| 1 | atom 3: `i - n <= -1` | `i - n + 1 <= 0` |
| | sum | `1 <= 0` |

The lemma is `-4 5 -3`, clause 6. With clauses 3, 4 and 5, it gives the empty clause, so the
answer is `unsat`.

### Checks during the search

The steps above check the atoms when each has a value. The simplex also checks them during the
search: the SAT solver stops each time an atom gets a value, and the simplex checks the atoms that
have one:

- The check is over the rationals. A conflict becomes a lemma at once, and the SAT solver goes back
  to the highest level of the lemma. So it does not set the other atoms first.
- An atom with no value can follow from the bound of another atom of the same sum: `x <= 3` gives
  `x <= 5`. The lemma `(x <= 3) -> (x <= 5)` then sets it.
- The simplex keeps the bound of each atom in its own scope, in the order of the search. At each
  check, it removes only the bounds that the SAT solver took back, and adds the new ones.
- When each atom has a value, the simplex searches for integer values as in the loop above, and
  the product lemmas follow.

Two random queries of `tests/solver/queries/slow/` need 3623 and 29596 steps this way, and
134583 and 263347 steps with checks only when each atom has a value. On the queries of the prover
with wrapped products, these checks found few conflicts, until the rule for `q` of a wrap made
each wrap that stays in its range a linear sum.

## The proof

With `:produce-proofs`, `get-proof` gives the lemmas, and then the [LRAT proof](sat.md#proofs-lrat)
of the SAT solver. The lemmas are input clauses of the LRAT proof, after the clauses of the
assertions.

- `(lemma <id> <literals>` starts a lemma. The literals are those of the clause.
- One line follows for each node of the certificate tree of the simplex, from node 0.
- `(leaf (<weight> <literal>) ...)` is a [Farkas certificate](simplex.md#farkas-certificates). The
  literal names an atom: positive for its bound `s <= b`, negative for `s >= b + 1`.
  `(<weight> split <n>)` is the bound of split node `n` on the path to the leaf.
- `(split <k> int|cut <below> <above> (<coefficient> <variable>) ...)` is a split of the tree, on
  a sum over the variables of the simplex.

### How vxc checks the proof

`src/hir/smt_check.rs` checks an `unsat` answer in vxc:

1. It reads the query, and makes the clauses of the assertions itself, by the rules at the top of
   `smt.vx`. It makes the atoms and the variables of the simplex too, with the same numbers.
1. For each lemma, it writes each literal of a leaf as the bound of its atom, and each row of a
   split as its sum. Then `src/hir/farkas.rs` checks the tree. The lemma must be the next clause,
   and it must have the negation of each literal in the leaves.
1. `src/hir/lrat.rs` checks the LRAT steps against the clauses of the assertions and the lemmas.

So a bug in the solver can make a check fail, but it cannot make vxc accept a false `unsat`. For the
second query of the example, the leaf is the table of [The loop](#the-loop), and the lemma
`-4 5 -3` has the negation of each of its three literals.

The numbers of a proof can be large. The constants of wrapping arithmetic reach 2^128, and a weight
of a leaf can have hundreds of digits. So the checker uses exact fractions of big integers.

## Products of two unknowns

`(* x y)` of two names, and `mod` and `div` by a name, are nonlinear: the logic `QF_NIA`. The
solver reads them with `(set-logic QF_NIA)` or `(set-logic QF_LIA)`. Nonlinear integer arithmetic
has no method that always answers, so `unknown` stays a possible answer.

The method is *incremental linearization* (Cimatti, Griggio, Irfan, Roveri and Sebastiani, 2018):

1. Each product `a * b` is one more integer variable `p` of the simplex, with no other facts.
   `(* x y)` and `(* y x)` are one product.
1. When the simplex finds values, the solver checks each product: is the value of `p` the value
   of `a` times the value of `b`? If each product is right, the answer is `sat`.
1. Else it evaluates the assertions with the values of the names. If they hold, the answer is
   `sat` too, because `get-value` gives only the names.
1. Else it adds *product lemmas*: clauses that hold for each product, and that the current values
   break. The loop goes on.

`(mod t d)` by a name `d` adds `q`, `r` and the product `p` of `d` and `q`, with `t == p + r` and
`0 <= r < |d|` when `d` is not 0. SMT-LIB gives no value to a `mod` or `div` by 0, so then `q` and
`r` can have any value. vxc does not accept a `sat` answer that needs such a value.

### Product lemmas

A product lemma of `p = a * b` at a point `(s, t)` comes from one fact:

```text
(a - s) * (b - t)  =  p - t*a - s*b + s*t
```

When `a >= s` and `b >= t`, the left side is at least 0, so `p - t*a - s*b >= -s*t`. The other
three corners give three more clauses. Each is a clause of linear atoms, so the SAT solver and the
simplex use it as any other clause. A lemma holds at any point, and the solver picks these points:

- **(0, 0)**, once for each product. These lemmas give the sign of `p`: for `a >= 0` and `b >= 0`,
  `p >= 0`. When `a` is 0, `p` is 0.
- **The values of `a` and `b`.** Two of the four lemmas make the wrong value of `p` false.
- **The corners of the bounds of `a` and `b`**, from the atoms that the SAT solver set, with three
  passes of propagation through the atoms of sums. At the corner of the low `a` and the high `b`,
  the lemma is `p <= high_b * a + low_a * b - low_a * high_b`. With the other three corners, these
  are the McCormick bounds of the product.

The corners matter for contracts such as `0 <= w <= 1000` and `0 <= h <= 1000`, with the fact that
the 32-bit wrap of `w * h` is not below 0. The lemma at the corner `(1000, 0)` gives
`w * h <= 1000 * h` at once. Without the corners, the prover did not answer that query.

### How vxc checks a product lemma

`get-proof` gives each product lemma in the order the solver added it, among the lemmas of the
simplex. This is the second lemma of the proof that `x >= 1`, `y >= 1` and `x * y < 1` have no
solution, from `tests/backend/pass/std_algo_smt_nonlinear.vx`:

```text
(product 6 2 3 8
 (tangent 2 1 1 1))
```

`(tangent <p> <s> <t> <form>)` names the product by its variable `p` of the simplex, the point
`(s, t)`, and the form, from 1 to 4. This is form 1 at `(1, 1)`:
`(x <= 0) (y <= 0) (p - x - y >= -1)`. The atoms `x <= 0` and `y <= 0` are the variables 2 and 3,
and the new atom 8 is `x + y - p <= 1`. vxc makes the clause of the form itself, with the same
atoms, and the lemma must be that clause. The clause holds at any point, so vxc does not need to
know why the solver picked it.

## Functions

`(declare-fun f (Int Int) Int)` declares a function. The solver knows one fact about `f`: equal
arguments give equal values.

1. Each application, such as `(f x (+ y 1))`, is one more integer variable of the simplex. Two
   applications of `f` to the same sums are one variable, so `(f (+ x 1))` and `(f (+ 1 x))` are
   one.
1. When the simplex finds values, the solver looks for two applications of one function whose
   arguments have equal values, and which have two values. For each such pair, it adds both forms
   of a *congruence lemma*, and the loop goes on.
1. When the solver finds no such pair, the values are an answer: each function has one value for
   each list of argument values.

A congruence lemma of the applications `v` of `f(a_1, a_2)` and `w` of `f(b_1, b_2)` says that
`v == w` when `a_1 == b_1` and `a_2 == b_2`:

```text
(a_1 - b_1 <= -1) (a_1 - b_1 >= 1) (a_2 - b_2 <= -1) (a_2 - b_2 >= 1) (v - w <= 0)   form 1
(a_1 - b_1 <= -1) (a_1 - b_1 >= 1) (a_2 - b_2 <= -1) (a_2 - b_2 >= 1) (v - w >= 0)   form 2
```

z3 keeps classes of equal terms for this rule, which is *congruence closure*. This solver adds a
clause only when the values of the simplex break the rule, as it does for products. So each step is
one clause, and vxc checks each clause. In a proof, a congruence lemma is
`(congruence <id> <literals>` and then `(apply <v> <w> <form>))`, with the variables of the two
applications in the simplex. vxc makes the clause of the form itself, and the lemma must be that
clause.

`get-value` takes an application, such as `(get-value (x (f x)))`, and writes it with the text of
the request. After a `sat` answer, vxc asks for each name and then for each application in the
assertions. Two applications of one function with equal argument values must have one value. Then
vxc evaluates each assertion with these values.

## In the prover

`src/hir/prover.rs` sends each query to a new session of this solver, unless `VX_SOLVER=z3`. The
limit is 10,000 steps for a `QF_LIA` query and 20,000 for a `QF_NIA` query. A call is a new name,
such as `$call_0`. When the callee writes only its own variables, and takes and returns integers,
the name also gets a fact such as `(= |$call_0| (|$fn:square| |i|))`. The query keeps these facts
only for a function with two calls or more, because the fact of one call says nothing. A query
with them has the logic `QF_UFLIA` or `QF_UFNIA`, with the limit of `QF_LIA` or `QF_NIA`. vxc
checks each answer before it uses it:

- For `sat`, it evaluates each assertion with the values of `get-value`. It computes `div` and
  `mod` as SMT-LIB does, so `mod` is never below 0. A `div` or `mod` by 0 has no value, so vxc
  rejects a model that needs one.
- For `unsat`, it checks the proof, as [How vxc checks the proof](#how-vxc-checks-the-proof) says.

An answer that fails its check is an error, and the condition is not proved.

In one run of the test suite, the prover sent 1600 different `QF_LIA` queries. Each answer of this
solver was the answer of z3. The most steps that a query needed was 923, and the median was 6.

In a later run, the prover sent 292 different `QF_NIA` queries. For 291, the answer of this solver
was the answer of z3: 287 `sat`, 3 `unsat`, and `unknown` for one that z3 does not answer either.
z3 found values for the last one, and this solver answers `unknown`. Of the 291 that it answers,
the median needed 27 steps, and the most 9834. So the limit is twice that.

## Tests

- `tests/backend/pass/std_algo_smt_integers.vx` has one small query for each operator. Each has
  one answer that is easy to find by hand. It also checks the proof of a small query, the step
  limit, a constant above 2^128 in a scope, and the errors.
- The unit tests of `src/hir/smt_check.rs` give the clauses of small queries, found by hand with
  the rules. They also change a proof of the solver in one place for each check of a lemma, and
  vxc must not accept it.
- `tests/integration_test/smt_integer_queries_agree_with_z3.rs` runs the 45 queries of
  `tests/solver/queries/`, the 19 of its folder `slow/` and the 13 of its folder `nonlinear/`.
  The prover sent them to z3 in a run of the test suite. It also runs the 7 queries of the folder
  `functions/`, which have functions. Each answer must be the answer of z3. For each `sat`
  answer, vxc and z3 must accept the values of `get-value`. For each `unsat` answer, vxc must
  accept the proof.
- `tests/backend/pass/std_algo_smt_functions.vx` has small queries with functions: a proof with
  congruence lemmas, `get-value` of applications, two applications that are one variable, and the
  errors.
- The unit tests of `src/hir/smt_check.rs` change a congruence lemma of a proof in one place for
  each check, and vxc must not accept it. They also give a model in which a function has two
  values for one argument, and vxc must not accept it.
- `tests/backend/pass/std_algo_smt_nonlinear.vx` has small nonlinear queries: products, `mod` and
  `div` by a name, the start of a proof with product lemmas, and the step limit.
- The unit tests of `src/hir/smt_check.rs` give the clauses of a product and of a `mod` by a name.
  They also change a product lemma of a proof in one place for each check, and vxc must not
  accept it.
- `tests/backend/pass/std_algo_sat.vx` searches in parts. At each stop of `search`, it adds
  clauses of "at most one", as a theory adds its facts, and it checks the proof of each `unsat`.
- `tests/integration_test/solvers_agree_on_random_queries.rs` sends 300 random queries to z3 and
  to this solver. Each must get the answer of z3, also each `QF_NIA` query.
- `tests/integration_test/compile_time_of_ifs_in_a_row.rs` checks contracts of programs with 30
  `if` statements in a row, or 12 `match` statements, on an `i64`. Each `t + 1` is a wrap, so the
  proofs need the rule that gives `q` the value 0, and vxc must check each program in 5 s.
- `tests/integration_test/prover_uses_the_vx_solver.rs` checks a program with contracts with each
  solver, and the errors must be the same. Three of its contracts multiply or divide two unknowns.
  A library that gives a false answer proves nothing.

## Not yet

- **Bounds through rows.** A check during the search finds a value of an atom from the bounds of
  its own sum only. #4724 tracks bounds that follow through the rows of the simplex.
