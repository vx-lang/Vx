# std::algo::simplex: linear arithmetic over the rationals

`std::algo::simplex` decides whether linear bounds over rational numbers have a solution, such as
`2x + 3y <= 12` and `x >= 2`. It gives values when a solution exists. When none exists, it gives a
Farkas certificate: a short list of bounds and weights that shows why. It uses exact fractions,
never floats. The source is `stdlib/std/algo/simplex.vx`.

It is the simplex method of Dutertre and de Moura, "A Fast Linear-Arithmetic Solver for DPLL(T)"
(CAV 2006). Yices and z3 use the same method. Step 5 of #4268 adds it. The later steps connect it
to the SAT solver, so that `src/hir/prover.rs` can use it.

## Use it

- `new_var` adds a variable, a number from 0.
- `add_row` adds a variable that is a linear sum of other variables. A bound on it is a bound on
  the sum.
- `assert_upper` and `assert_lower` add a bound `<=` or `>=`, or `<` or `>` when `strict`. Each
  bound has a *reason*, a number that the caller chooses. An equality is an upper and a lower bound
  with one reason.
- `check` answers `Sat`, `Unsat` or `Unknown`, the `Answer` of `std::algo::sat`. After `Sat`,
  `value` gives the value of a variable. After `Unsat`, `cert_len`, `cert_reason`, `cert_is_upper`
  and `cert_weight` give the certificate.
- `push` starts a scope, and `pop` removes the bounds added after it.
- `set_step_limit` sets the most pivots that one `check` may make. After the limit, `check`
  answers `Unknown`.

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
      for k in 0..s.cert_len() {
        let side : *const i8 = if s.cert_is_upper(k) {
          "upper"
        } else {
          "lower"
        };
        let text : String = unsafe {
          String::from_c_str(name(s.cert_reason(k)))
        };
        let side_text : String = unsafe { String::from_c_str(side) };
        print!(" {} * {} ({})", s.cert_weight(k).to_string(), text, side_text);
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

The checker uses fractions of two `i128` numbers. When a number of the sum does not fit, it reports
`TooLarge`, and vxc reports that it could not prove the fact. So a large number can make a check
fail, but it cannot make the checker accept a wrong certificate. Nothing calls the checker yet. The
step that connects simplex to the SAT solver will call it.

## How it works

### The tableau

Each variable is *basic* or *not basic*. Each basic variable has a *row*: an equation that gives
it as a sum of the variables that are not basic. At first, the basic variables are the sums of
`add_row`. The rows together are the *tableau*.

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
  page and of the simplex test.
- `tests/backend/pass/std_algo_simplex.vx` checks small systems whose answers are easy to check by
  hand. They include strict bounds, an equality, scopes and the step limit.
- `tests/backend/pass/std_algo_simplex_random.vx` solves 400 random systems. It checks each answer
  itself: the values against each constraint, and each certificate as above.

## Not yet

- **Bounds from bounds.** The paper finds new bounds from the rows. For example, `x + y <= 4` and
  `y >= 1` give `x <= 3`. The SAT solver needs this when the two solvers work together (step 7 of
  #4268).
- **The `i64` path** for small numbers.
