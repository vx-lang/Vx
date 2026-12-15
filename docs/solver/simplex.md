# std::algo::simplex: linear arithmetic over the rationals and the integers

`std::algo::simplex` decides whether linear bounds over rational numbers have a solution, such as
`2x + 3y <= 12` and `x >= 2`. It gives values when a solution exists. When none exists, it gives a
Farkas certificate: a short list of bounds and weights that shows why. It uses exact fractions,
never floats. The source is `stdlib/std/algo/simplex.vx`.

It is the simplex method of Dutertre and de Moura, "A Fast Linear-Arithmetic Solver for DPLL(T)"
(CAV 2006). Yices and z3 use the same method. Step 5 of #4268 adds it. The later steps connect it
to the SAT solver, so that `src/hir/prover.rs` can use it.

Some variables can be integers. Then the solver searches with branch-and-bound, Gomory cuts and
splits that the rows show, and its certificate is a tree of Farkas certificates.
[Integers](#integers) says how.

## Use it

- `new_var` adds a variable, a number from 0. `new_int_var` adds a variable that takes only
  integer values.
- `add_row` adds a variable that is a linear sum of other variables. A bound on it is a bound on
  the sum.
- `assert_upper` and `assert_lower` add a bound `<=` or `>=`, or `<` or `>` when `strict`. Each
  bound has a *reason*, a number of 0 or more that the caller chooses. An equality is an upper and
  a lower bound with one reason.
- `check` answers `Sat`, `Unsat` or `Unknown`, the `Answer` of `std::algo::sat`. After `Sat`,
  `value` gives the value of a variable. After `Unsat`, the `cert_` functions give the certificate.
  It is a tree, and without integers it is one leaf, node 0. `cert_len(0)`, `cert_reason(0, i)`,
  `cert_is_upper(0, i)` and `cert_weight(0, i)` read the bounds of that leaf.
- `push` starts a scope, and `pop` removes the bounds added after it.
- `set_step_limit` sets the most steps that one `check` may make. A step is a pivot, a branch or a
  cut. A split from a row counts as a branch. After the limit, `check` answers `Unknown`.
- `set_cuts(false)` turns off the cuts of [Integers](#cuts), and `set_row_splits(false)` turns off
  the [splits from rows](#splits-from-rows).

A bakery has 12 kg of flour and 7 hours. A kilogram of bread takes 2 kg of flour and 1 hour, and a
kilogram of cake takes 3 kg of flour and 2 hours. The orders are 2 kg of bread and 1 kg of cake.
Then a customer orders 3 kg of cake:

<!-- vx-doctest: run -->

```vx
import std::algo::sat;
import std::algo::simplex;
import std::bigint;
import std::string;
import std::vec;

// The reasons of the bounds, so that a certificate can name them.
const FLOUR : i32 = 1;
const TIME : i32 = 2;
const BREAD_ORDER : i32 = 3;
const CAKE_ORDER : i32 = 4;

fn q(n : i64) -> Rational {
  return Rational::from_i64(n);
}

fn name(reason : i32) -> *const i8 {
  if reason == FLOUR {
    return "flour";
  }
  if reason == TIME {
    return "time";
  }
  if reason == BREAD_ORDER {
    return "bread order";
  }
  return "cake order";
}

// Adds the sum `a * x + b * y` as a new variable.
fn sum(s : &mut Simplex, a : i64, x : i32, b : i64, y : i32) -> i32 {
  let mut vars = Vec<i32>::new();
  let mut coeffs = Vec<Rational>::new();
  vars.push(x);
  coeffs.push(q(a));
  vars.push(y);
  coeffs.push(q(b));
  return s.add_row(&vars, &coeffs);
}

fn report(s : &mut Simplex, bread : i32, cake : i32) -> void {
  match s.check() {
    Answer::Sat => {
      println!("sat: bread={} cake={}", s.value(bread).to_string(), s.value(cake).to_string());
    },
    Answer::Unsat => {
      print!("unsat:");
      for k in 0..s.cert_len(0) {
        let side : *const i8 = if s.cert_is_upper(0, k) {
          "upper"
        } else {
          "lower"
        };
        let text : String = unsafe {
          String::from_c_str(name(s.cert_reason(0, k)))
        };
        let side_text : String = unsafe { String::from_c_str(side) };
        print!(" {} * {} ({})", s.cert_weight(0, k).to_string(), text, side_text);
      }
      println!("");
    },
    Answer::Unknown => {
      println!("unknown");
    }
  }
}

fn main() -> i32 {
  let mut s = Simplex::new();
  // Kilograms of bread and of cake.
  let bread = s.new_var();
  let cake = s.new_var();
  // 2 bread + 3 cake <= 12 kg of flour, and bread + 2 cake <= 7 hours.
  let flour = sum(&mut s, 2i64, bread, 3i64, cake);
  let _f = s.assert_upper(flour, &q(12i64), false, FLOUR);
  let time = sum(&mut s, 1i64, bread, 2i64, cake);
  let _t = s.assert_upper(time, &q(7i64), false, TIME);
  // The orders: at least 2 kg of bread and 1 kg of cake.
  let _b = s.assert_lower(bread, &q(2i64), false, BREAD_ORDER);
  let _c = s.assert_lower(cake, &q(1i64), false, CAKE_ORDER);
  report(&mut s, bread, cake);
  // A larger cake order, in a scope.
  s.push();
  let _c3 = s.assert_lower(cake, &q(3i64), false, CAKE_ORDER);
  report(&mut s, bread, cake);
  s.pop();
  report(&mut s, bread, cake);
  return 0;
}
```

It prints:

```text
sat: bread=2 cake=1
unsat: 1 * flour (upper) 2 * bread order (lower) 3 * cake order (lower)
sat: bread=3 cake=2
```

After `pop`, the values are different. The search for the second answer moved them, and they are
still inside each bound that remains.

## Farkas certificates

To check a certificate, write each bound in the certificate so that its right side is 0:

- an upper bound `sum <= b` as `sum - b <= 0`,
- a lower bound `sum >= b` as `b - sum <= 0`.

Multiply each by its weight, and add them. Each weight is positive, so the sum is also `<= 0`. In
the certificate, the variables cancel, and only a number remains. For the second answer above:

| Weight | Bound | Written as |
|---|---|---|
| 1 | flour: `2 bread + 3 cake <= 12` | `2 bread + 3 cake - 12 <= 0` |
| 2 | bread order: `bread >= 2` | `4 - 2 bread <= 0` |
| 3 | cake order: `cake >= 3` | `9 - 3 cake <= 0` |
| | sum | `1 <= 0` |

`1 <= 0` is false, so no values keep the three bounds. When a strict bound is in the sum, it is
`< 0` instead, and a sum of `0 < 0` is false too.

A certificate is easy to check, and the check needs no simplex. So vxc checks it with a small
checker of its own, `src/hir/farkas.rs`, as it checks the LRAT proofs of the SAT solver. The
checker does what the table above does:

- Each entry must name a fact, with a side that the fact has. An equality has both sides.
- Each weight must be above zero. With a negative weight, `x <= 5` and `x <= 3` would "contradict".
- The weighted sum must have no variables. Its number must be above zero, or zero with a strict
  fact in the sum.

The checker uses exact fractions of big integers, so a number of any size fits. vxc checks the
certificate of each lemma of the [integer solver](integers.md#how-vxc-checks-the-proof) with it.

## Integers

`2x == 1` has the solution `x = 1/2`, but no integer solution. With `new_int_var`, `check` looks
for integer values. When it finds values in which an integer variable `x` has a value `v` that is
not an integer, it *branches*. It searches again with the bound `x <= floor(v)`, and then with
`x >= floor(v) + 1`. No integer is between the two bounds, so the two searches cover each integer
value of `x`.
Each branch is a `push` and a `pop`, so the search changes no bound of the caller.

Eggs come in boxes of 5 and of 7. A shop wants to pack exactly 23 eggs, and then 24. The example
turns cuts off first, to show the branches alone, and then shows the same search with
[cuts](#cuts). It turns off the [splits from rows](#splits-from-rows) in each search:

<!-- vx-doctest: run -->

```vx
import std::algo::sat;
import std::algo::simplex;
import std::bigint;
import std::vec;

const EGGS : i32 = 1;
const SMALL_AT_LEAST_0 : i32 = 2;
const LARGE_AT_LEAST_0 : i32 = 3;

fn q(n : i64) -> Rational {
  return Rational::from_i64(n);
}

fn indent(depth : i32) -> void {
  for _i in 0..depth {
    print!("  ");
  }
}

fn name(v : i32) -> *const i8 {
  if v == 0 {
    return "small";
  }
  if v == 1 {
    return "large";
  }
  return "total";
}

// Prints the sum of split node `n`, such as `small` or `-2/3 large - 1/2 total`.
fn show_sum(s : &Simplex, n : i32) -> void {
  for i in 0..s.cert_terms(n) {
    let a = s.cert_term_coeff(n, i);
    let sign : *const i8 = if a.signum() < 0 {
      "-"
    } else {
      "+"
    };
    if i > 0 {
      print!(" {} ", unsafe { String::from_c_str(sign) });
    } else if a.signum() < 0 {
      print!("-");
    }
    if a.abs().cmp(&q(1i64)) != Ordering::Equal {
      print!("{} ", a.abs().to_string());
    }
    print!("{}", unsafe { String::from_c_str(name(s.cert_term_var(n, i))) });
  }
}

// Prints the child `n` of a split: a leaf, or the split itself one level in.
fn show_child(s : &Simplex, n : i32, depth : i32) -> void {
  if s.cert_is_leaf(n) {
    println!(" leaf");
  } else {
    println!("");
    show_split(s, n, depth + 1);
  }
}

// Prints split node `n` as its two cases.
fn show_split(s : &Simplex, n : i32, depth : i32) -> void {
  let k = s.cert_bound(n);
  indent(depth);
  show_sum(s, n);
  print!(" <= {}:", k.to_string());
  show_child(s, s.cert_below(n), depth);
  indent(depth);
  show_sum(s, n);
  if s.cert_is_integer_split(n) {
    print!(" >= {}:", k.add(&q(1i64)).to_string());
  } else {
    print!(" > {}:", k.to_string());
  }
  show_child(s, s.cert_above(n), depth);
}

// Can boxes of 5 and of 7 eggs hold exactly `eggs` eggs?
fn pack(eggs : i64, cuts : bool) -> void {
  let mut s = Simplex::new();
  s.set_cuts(cuts);
  s.set_row_splits(false);
  // The numbers of small and of large boxes.
  let small = s.new_int_var();
  let large = s.new_int_var();
  let mut vars = Vec<i32>::new();
  let mut coeffs = Vec<Rational>::new();
  vars.push(small);
  coeffs.push(q(5i64));
  vars.push(large);
  coeffs.push(q(7i64));
  let total = s.add_row(&vars, &coeffs);
  let _a = s.assert_upper(total, &q(eggs), false, EGGS);
  let _b = s.assert_lower(total, &q(eggs), false, EGGS);
  let _c = s.assert_lower(small, &q(0i64), false, SMALL_AT_LEAST_0);
  let _d = s.assert_lower(large, &q(0i64), false, LARGE_AT_LEAST_0);
  match s.check() {
    Answer::Sat => {
      println!("{} eggs: {} small boxes and {} large", eggs, s.value(small).to_string(), s.value(large).to_string());
    },
    Answer::Unsat => {
      println!("{} eggs: no way, with {} branches and {} cuts", eggs, s.num_branches(), s.num_cuts());
      show_split(&s, 0, 0);
    },
    Answer::Unknown => {
      println!("{} eggs: unknown", eggs);
    }
  }
}

fn main() -> i32 {
  pack(23i64, false);
  pack(23i64, true);
  pack(24i64, true);
  return 0;
}
```

It prints:

```text
23 eggs: no way, with 8 branches and 0 cuts
small <= 4:
  large <= 0: leaf
  large >= 1:
    small <= 3:
      large <= 1: leaf
      large >= 2:
        small <= 1:
          large <= 2: leaf
          large >= 3:
            small <= 0:
              large <= 3: leaf
              large >= 4: leaf
            small >= 1: leaf
        small >= 2: leaf
    small >= 4: leaf
small >= 5: leaf
23 eggs: no way, with 3 branches and 2 cuts
-2/3 large - 1/2 total <= -25/2:
  small <= 2:
    1/3 small - total <= -70/3: leaf
    1/3 small - total > -70/3:
      small + large <= 3: leaf
      small + large >= 4: leaf
  small >= 3: leaf
-2/3 large - 1/2 total > -25/2:
  small + large <= 4: leaf
  small + large >= 5: leaf
24 eggs: 2 small boxes and 2 large
```

The tree divides the integer values into cases, and each leaf shows that its case has no solution.
The first leaf is the case `small <= 4` and `large <= 0`. Its Farkas certificate uses the bounds
of both splits on its path:

| Weight | Bound | Written as |
|---|---|---|
| 1 | split: `large <= 0` | `large <= 0` |
| 5/7 | split: `small <= 4` | `small - 4 <= 0` |
| 1/7 | eggs: `5 small + 7 large >= 23` | `23 - 5 small - 7 large <= 0` |
| | sum | `3/7 <= 0` |

In the `cert_` functions, a split node has a sum: `cert_terms` terms, each with `cert_term_var` and
`cert_term_coeff`. It also has `cert_bound` (the `k` of `sum <= k`), `cert_below` and `cert_above`.
A branch on `x` is a split with the sum `x`. A bound of a leaf with `cert_is_branch` is the bound of
a split on the path to the leaf, and its `cert_reason` is the number of that split node.

### Rounded bounds

A variable from `new_int_var` takes only integer values. A row over such variables takes only
multiples of the GCD of its coefficients. `5 small + 7 large` can be any integer, but
`6 small + 9 large` is always a multiple of 3. So the solver rounds a bound on such a row to a
multiple of the GCD:

- `x < 3` becomes `x <= 2`, and `x >= 5/2` becomes `x >= 3`.
- `6 small + 9 large <= 20` becomes `6 small + 9 large <= 18`, and
  `6 small + 9 large >= 20` becomes `6 small + 9 large >= 21`. So `assert_lower` returns false for
  the second after the first, and boxes of 6 and of 9 cannot hold 20 eggs. This is the *GCD
  test*.
- `x/2 >= 1/4` becomes `x/2 >= 1/2`, because `x/2` takes only multiples of `1/2`.

No rounded bound is strict. `is_integer` tells which variables take only integer values.

### Cuts

A *cut* is a bound that each integer solution keeps, but the current rational values do not. The
solver makes Gomory cuts, as z3 and Yices do. It takes the row of an integer variable `x` whose value
`b` is not an integer, and needs each other variable of the row at one of its bounds. The row then
gives `x` as `b` plus a sum of the distances of the other variables from their bounds. A sum of
integers with integer coefficients is an integer, and that leaves a gap around `b` with no integer
values in it. The cut is a bound on the distances that says the values are outside that gap.

In the example, the first search with cuts has `small = 23/5`, with `large = 0` and `total = 23`
at their lower bounds. The cut is `2/3 large + 1/2 (total - 23) >= 1`, which the tree prints as
`-2/3 large - 1/2 total <= -25/2`. Each packing of at least 23 eggs keeps it: with no large box, the
total is a multiple of 5, so it is at least 25.

A cut is a split of the tree. Its first child adds the cut, and the search goes on there. Its
second child adds the opposite of the cut, and then splits on the integer sum of the row
(`small + large` in the example), at the integer below `b`. In each of these two cases, no
rational values exist, so each child of that split is a leaf. The search finds these leaves
itself. So a wrong cut costs steps, but it cannot give a wrong answer.

After a cut, the next split on the same path is a branch, so cuts alone cannot go on forever. A
cut needs a row for its bound. `check` adds these rows, and removes them before it returns.

A check makes at most 4 cuts, and then it only branches. Each cut adds two rows, which stay until
the check ends, and each pivot can change them. On the query of `compress_11` of `vx_pqc`, a search
with no limit made 645 cuts and took 8 times as long. A search with no cuts stopped at its step
limit before it found the counterexample of a Montgomery reduction test.

### Splits from rows

Before a cut or a branch, the search looks at what the rows show. It finds three kinds of split,
and in each, the child that breaks the split has no rational values. So that child is a leaf, and the
search goes on only in the other child.

- **A bound from the bounds of a row.** A row `x - 4q - r == 0` with `x <= 2` and `r >= 0` gives
  `4q <= 2`, so `q <= 1/2`, and `q <= 0` for an integer `q`. The search splits on `q` at 0. Under
  `q >= 1`, the bounds of `x` and `r` contradict the row. The search makes such a split when the
  bound, rounded to an integer, is on the other side of the value of the variable, or when the
  variable has no bound on that side yet.
- **A sum with no multiple of its step in its range.** The rows `x + y == 0` and
  `x - y - 2z == 1` give `2x - 2z == 1`. The sum `2x - 2z` takes only even values, so the split on
  it at 0 has a leaf in each child: `2x - 2z <= 0` contradicts the rows, and `2x - 2z >= 1` rounds
  up to `2x - 2z >= 2`, which contradicts them too. The search finds such a sum in a row of the
  tableau, after the other variables at fixed values add their numbers. A variable with both
  bounds can stay out of the sum, and then the range of the sum follows from those bounds. This is
  the extended GCD test of z3.
- **A sum that the equalities make of a variable.** The rows with equal bounds are equalities, and
  together they can say more than any one row of the tableau. The search solves them over the
  integers, as the Omega test of Pugh does: a coefficient of 1 or -1 removes a variable, and the
  steps of Euclid's algorithm make such a coefficient. Then a bounded variable `v` is `e + g * t`,
  for a number `e`, a number `g` and an integer sum `t`. When no integer `t` keeps the bounds of
  `v`, the split on `t` has a leaf in each child. When one integer does, two splits on `t` make `t`
  an equality, and the next solve uses it. In Montgomery reduction, three wraps give
  `r3 == 65536 * (q1 + 169 r1 + 3329 q2 - q3 - 5537792)`, so `1 <= r3 <= 65535` leaves no
  integer value for the sum. A bound of `t` that leaves out only some of many integers is no
  stronger than a cut, so the search does not split on it.

These splits end the searches of the wrapping arithmetic of the prover, where `t - 2^64 q - r == 0`
and the bounds of `t` and `r` leave one or two values for `q`.

When the search branches, it picks the integer variable with the smallest range between its bounds,
of those whose value is not an integer. A bound from a row often gives a small range to a variable
such as `q`.

### When the search does not stop

Branch-and-bound stops when each integer variable has a lower and an upper bound. Without them, it
can continue forever. `x + y == 0` and `x - y - 2z == 1` have no integer solution, because together
they say `2x - 2z == 1`. But after each branch, at least one of the two cases still has a rational
solution, so branches alone can always go one level deeper. A cut ends this search, and so does a
[split from the rows](#splits-from-rows).

Cuts do not end each such search. A Gomory cut needs each other variable of its row at a bound,
so a row with a variable that has no bounds gives no cut. Set a step limit for such a system.

### The check of a tree

`check_tree` in `src/hir/farkas.rs` checks a tree. Its arguments are the facts, which variables are
integers, and the tree. It checks each leaf with the rules above, plus these:

- A leaf can name the bound of each split on its path, after the facts: the bound of the root is
  fact `facts.len()`, the next one down is `facts.len() + 1`, and so on.
- A fact whose sum is over integer variables has its bound rounded to a multiple of the GCD of the
  coefficients, as the solver does.
- An *integer split* on a sum `t` at `k` must have an integer `k`, and `t` must take only integer
  values. Then each integer value has `t <= k` or `t >= k + 1`.
- A *rational split* adds `t <= k` and `t > k`. One of the two holds for any `t` and any `k`. A cut
  is a rational split, so the checker needs no extra rule for cuts.
- Each child is a node that no other split has as a child, so the tree has no loops. The check
  walks the tree without recursion, so a deep tree cannot overflow the stack.

## How it works

### The tableau

Each variable is *basic* or *not basic*. Each basic variable has a *row*: an equation that gives
it as a sum of the variables that are not basic. At first, the basic variables are the sums of
`add_row`. The rows together are the *tableau*.

A row keeps only the variables with a coefficient that is not 0, in order, with their
coefficients. Most rows have a few such variables, also after the search adds hundreds of
rows. So a pivot changes only the rows that have the variable that enters, and for each one, it
merges two short sorted lists.

Each variable has a value. The values always keep each row. The value of a variable that is not
basic is always inside its bounds. A basic variable can be outside its bounds. `check` moves values
until each basic variable is inside its bounds too.

### A bound

`assert_upper` and `assert_lower` change only the bounds. When the new bound leaves out the value
of a variable that is not basic, the variable moves to its bound. Each basic variable moves with
it, by its row. `pop` puts back the old bounds and keeps the values and the tableau. So a
backtrack of the search is cheap.

When a new upper bound is below the lower bound of the same variable, or the other way round, the
call returns false. The two bounds are the certificate.

### `check`

`check` repeats these steps:

1. Take the basic variable with the lowest number whose value is outside its bounds. If there is
   none, the answer is `Sat`.
1. In its row, take the variable with the lowest number that can move the basic variable toward
   its bound. A variable with a positive coefficient moves in the same direction, and one with a
   negative coefficient in the other. A variable at the bound that blocks this move cannot move.
1. If no variable of the row can move, the answer is `Unsat`. The certificate is the bound of the
   basic variable, with weight 1, and the bound that blocks each variable of the row, with the
   size of its coefficient as the weight.
1. Otherwise, move the basic variable to its bound, and *pivot*: solve its row for the other
   variable, and put the result into each other row. The two variables change places, so the other
   variable is basic now.

Taking the lowest numbers is Bland's rule. With it, the search never comes back to a tableau that
it saw before, so it always ends.

### Strict bounds

A strict bound `x < 3` becomes `x <= 3 - d`, where `d` stands for a positive number as small as
the bounds need. Each value is a pair `c + k*d`, and pairs compare by `c` first and then by `k`.
After `Sat`, the solver picks a number for `d` that keeps each bound, and `value` gives `c + k*d`
with that number. For `0 < z < 1`, the value of `z` is `1/2`.

### Exact numbers

Each number is a `Rational` of [`std::bigint`](bigint.md), so no step rounds. A long search can
make large numerators and denominators. The design plans a faster path for numbers that fit in an
`i64`, which this first version does not have.

## Tests

- `src/hir/farkas.rs` has unit tests for each rule of the checker, with the certificates of this
  page and of the simplex tests.
- `tests/backend/pass/std_algo_simplex.vx` checks small systems whose answers are easy to check by
  hand. They include strict bounds, an equality, scopes and the step limit.
- `tests/backend/pass/std_algo_simplex_random.vx` solves 400 random systems. It checks each answer
  itself: the values against each constraint, and each certificate as above.
- `tests/backend/pass/std_algo_simplex_integers.vx` checks small integer systems by hand: trees
  with and without a cut, splits from rows, rounded bounds, the GCD test, the bounds and rows of a
  search after it ends, and the step limit.
- `tests/backend/pass/std_algo_simplex_integers_random.vx` solves 300 random integer systems inside
  small boxes. It tries each integer point of the box, so it knows each answer. Then it solves 300
  systems with variables that have no bounds, with cuts and without, and counts the `unknown`
  answers. It checks the values and the tree of each answer itself.

## Not yet

- **More cuts.** A row with a variable that has no bounds gives no Gomory cut. z3 has other cuts
  for such rows, such as the cuts from proofs of Dillig, Dillig and Aiken (CAV 2009).
- **Bounds from bounds for the SAT solver.** The search uses the bounds that follow from the rows
  for its splits. The SAT solver gets the literals that follow from the bounds of one sum: `s <= 3`
  sets the atom `s <= 5`. It does not get those that follow through a row (#4724).
- **The `i64` path** for small numbers.
