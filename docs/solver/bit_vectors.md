# std::algo::smt: the bit-vector solver

`std::algo::smt` answers questions about bit-vectors: numbers of a fixed width, such as a `u64`,
with wrapping arithmetic. It reads SMT-LIB commands, the text format that z3 also reads. It makes
one Boolean variable for each bit of each term, which is *bit-blasting*. Then it solves the clauses
with [`std::algo::sat`](sat.md). The source is `stdlib/std/algo/smt.vx`.

## What it reads

The SMT-LIB logic is `QF_BV`: bit-vectors, with no quantifiers. The same session also reads
integer queries, `QF_LIA`, which [integers.md](integers.md) describes.

- **Commands:** `declare-const`, `declare-fun`, `define-fun` with no parameters, `assert`, `push`,
  `pop`, `check-sat`, `get-value`, `get-proof`, `get-info :steps`, `set-logic`, `set-option`,
  `set-info`, `echo` and `exit`. `(get-info :steps)` gives the steps of the last `check-sat` as
  `(:steps n)`: the steps that the step limit `:rlimit` counts. A `declare-fun` with parameters
  declares a function of integers, and `get-value` takes names and applications of functions, as
  [integers.md](integers.md#functions) says.
- **Sorts:** `Bool` and `(_ BitVec n)`.
- **Bool operators:** `not`, `and`, `or`, `xor`, `=>`, `=`, `distinct` and `ite`.
- **Bit-vector operators:** `bvnot`, `bvand`, `bvor`, `bvxor`, `bvnand`, `bvnor`, `bvxnor`,
  `bvneg`, `bvadd`, `bvsub`, `bvmul`, the shifts `bvshl`, `bvlshr` and `bvashr`, the comparisons
  `bvult` to `bvsge`, `concat`, `extract`, `zero_extend`, `sign_extend`, `repeat`, `rotate_left`,
  `rotate_right` and `bvcomp`.
- **Constants:** `#b0101`, `#x2a` and `(_ bv42 8)`.

It does not read division or remainder, because vxc does not send them today.

## Use it

`Session::run` reads commands and appends the answers to a `String`, as `z3 -in` does. A session
keeps its names and assertions between two calls. The helper `bytes_of` makes a `Vec<u8>` from a
string literal. #4331 tracks a safe way to do that.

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
(set-logic QF_BV)
(declare-const x (_ BitVec 8))
(declare-const y (_ BitVec 8))
(push 1)
(assert (= (bvmul x #x03) #x0f))
(assert (bvult x #x10))
(check-sat)
(get-value (x))
(pop 1)
(declare-const a (_ BitVec 1))
(declare-const b (_ BitVec 1))
(push 1)
(assert (bvult a b))
(assert (bvult b a))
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
((x #x05))
unsat
(proof
14 -2 0 9 6 0
15 3 0 9 7 0
16 4 0 14 15 5 0
17 -6 0 15 10 0
18 0 17 13 0
)
```

- The first query asks for an 8-bit `x` below 16 with `3 * x == 15`. The answer is `x = 5`.
- The second query asks for 1-bit numbers `a` and `b` with `a < b` and `b < a`. No such numbers
  exist. The proof is an [LRAT proof](sat.md#proofs-lrat) of the clauses of this query.
  [The clauses of a small query](#the-clauses-of-a-small-query) lists them and checks the proof.

## Bit-blasting

Each `check-sat` makes a new set of clauses from the assertions in scope:

- Variable 1 is always true, and clause 1 is `1`. So the literal `1` means true, and `-1` means
  false. The bits of a constant are these two literals.
- Each bit of a name gets a new variable, lowest bit first, the first time the bit-blaster meets
  the name.
- Each operator becomes gates. A gate is a new variable that equals a function of two literals:

| Gate | Clauses for gate `v` with the inputs `x` and `y` |
|---|---|
| `v = x and y` | `-v x`, `-v y`, `v -x -y` |
| `v = x xor y` | `-v x y`, `-v -x -y`, `v -x y`, `v x -y` |
| `x or y` | the negation of the gate `(not x) and (not y)` |

- **Constants fold.** A gate with a constant input makes no clause. For example, `x and true` is
  `x`, `x and false` is false, and `x xor true` is `-x`.
- **Equal gates are one gate.** A table keeps each gate by its inputs. When the same gate comes
  again, the bit-blaster uses the old variable. So the number of clauses does not depend on how
  often a term occurs.

This is how each operator gets its bits:

| Operator | Bits |
|---|---|
| `bvnot` | Each bit negated. No gate. |
| `bvand`, `bvor`, `bvxor` | One gate for each bit. |
| `bvadd` | A ripple-carry adder. For bit `i`: `t = x_i xor y_i`, the sum is `t xor carry`, and the next carry is `(x_i and y_i) or (t and carry)`. |
| `bvsub`, `bvneg` | `x - y` is `x + (not y) + 1`, and `-x` is `0 + (not x) + 1`. |
| `bvmul` | Shift and add: for each bit `i` of `y`, add `x` shifted left by `i`, each bit ANDed with `y_i`. |
| `bvshl`, `bvlshr`, `bvashr` | A barrel shifter. Stage `j` shifts by `2^j` when bit `j` of the count is set, with one `ite` gate for each bit. Then one more `ite` gate for each bit gives the fill when a higher bit of the count is set: zeros, or copies of the top bit for `bvashr`. |
| `=` of bit-vectors | The AND over the bits of `not (x_i xor y_i)`. |
| `bvult` | From the lowest bit up: `less = ((not x_i) and y_i) or ((not (x_i xor y_i)) and less)`. |
| `bvslt` | As `bvult`, with the top bits negated first. |
| `ite` | For each bit: `(c and t_i) or ((not c) and e_i)`. |
| `concat`, `extract`, `zero_extend`, `sign_extend`, `repeat`, `rotate_left`, `rotate_right` | The bits move or repeat. No gate. |

The reader writes the other operators with these, for example `bvule` as `not (y < x)`.

## The clauses of a small query

The second query of the example has 13 clauses. Variable 1 is true, `a` is variable 2 and `b` is
variable 3. `a < b` for one bit is `(not a) and b`, and the bit-blaster also makes the XOR gate of
the `bvult` formula:

| Id | Clause | From |
|---|---|---|
| 1 | `1` | Variable 1 is true. |
| 2 to 5 | `-4 2 3`, `-4 -2 -3`, `4 -2 3`, `4 2 -3` | Gate 4 is `a xor b`. |
| 6 to 8 | `-5 -2`, `-5 3`, `5 2 -3` | Gate 5 is `(not a) and b`, which is `a < b`. |
| 9 | `5` | The assertion `a < b`. |
| 10 to 12 | `-6 -3`, `-6 2`, `6 3 -2` | Gate 6 is `(not b) and a`, which is `b < a`. |
| 13 | `6` | The assertion `b < a`. |

`b < a` needs the gate `b xor a`, which is gate 4 again, so it adds no clauses. These are the checks
of the proof steps, as [the LRAT checker](sat.md#how-vxc-checks-a-proof) does them:

| Step | Start | Hints | Result |
|---|---|---|---|
| `14 -2 0 9 6 0` | `a` true | Clause 9 gives gate 5 true. Clause 6, `-5 -2`, is false. | `a` is false. |
| `15 3 0 9 7 0` | `b` false | Clause 9 gives gate 5 true. Clause 7, `-5 3`, is false. | `b` is true. |
| `16 4 0 14 15 5 0` | gate 4 false | Clause 14 gives `a` false, and clause 15 gives `b` true. Clause 5, `4 2 -3`, is false. | Gate 4 is true. |
| `17 -6 0 15 10 0` | gate 6 true | Clause 15 gives `b` true. Clause 10, `-6 -3`, is false. | Gate 6 is false. |
| `18 0 17 13 0` | nothing | Clause 17 gives gate 6 false. Clause 13, `6`, is false. | The empty clause. |

Step 16 is a clause that the search learned. The empty clause does not need it.

## Two rules that make a query small

Two rules change which clauses the assertions make. They come before bit-blasting.

**A name fixed to a constant.** An assertion `(= x c)` or `(= c x)`, with a name `x` and a constant
`c`, fixes `x` to `c`. A Bool name `p` as an assertion fixes `p` to true, and `(not p)` fixes it to
false. The bits of a fixed name are the bits of its constant, so they need no variables. The
assertion that fixed the name makes no clause. Only the first such assertion of a name fixes it.

**One clause for each assertion.** An assertion splits at each `and` at its top, into *conjuncts*.
Each conjunct that fixes no name makes one clause, the OR of its *disjuncts*:

- `(or a b)` has the disjuncts of `a`, then those of `b`.
- `(=> a b)` has the disjuncts of `(not a)`, then those of `b`.
- `(not (and a b))` has the disjuncts of `(not a)`, then those of `(not b)`.
- `(not (= x y))` of bit-vectors has one disjunct for each bit: `x_i xor y_i`.
- Each other term is one disjunct, its literal.

For example, take `x != c` for a 64-bit name `x` and a constant `c`. Each bit of `x` XOR a constant
bit folds to that bit or its negation. So the assertion is one clause of 64 literals, with no
gates. Without the rule, the AND of the 64 bits needs 63 AND gates, with 3 clauses each.

The checker in vxc follows the same rules, so the two sides make the same clauses with the same
ids. The comment at the top of `stdlib/std/algo/smt.vx` gives the exact rules.

## A query of seam.rs

[The overview](README.md#an-example-one-obligation-of-seamrs) says what these two queries ask.
This program sends the same text as `seam.rs`, and prints each reply:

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

// Runs `text` in `s`, and prints the reply after a line with `label`.
fn ask(s : &mut Session, label : *const i8, text : *const i8) -> void {
  let mut out = String::new();
  s.run(&bytes_of(text), &mut out);
  println!("-- {}", label);
  print!("{}", &out);
}

fn main() -> i32 {
  let mut s = Session::new();
  // What seam.rs sends once, when it opens the session.
  ask(&mut s, "preamble", "(set-option :produce-models true)
(set-logic QF_BV)
(define-fun BOT () (_ BitVec 2) #b00)
(define-fun CONST () (_ BitVec 2) #b01)
(define-fun TOP () (_ BitVec 2) #b11)
(set-option :produce-proofs true)
");
  ask(&mut s, "contract_sync", "(push 1)
(declare-const tag_data (_ BitVec 2))
(declare-const val_data (_ BitVec 64))
(assert (= tag_data CONST))
(assert (= val_data #x000000000000002a))
(declare-const tag_flag (_ BitVec 2))
(declare-const val_flag (_ BitVec 64))
(assert (= tag_flag CONST))
(assert (= val_flag #x0000000000000001))
(assert (and (= tag_flag CONST) (= val_flag #x0000000000000001)))
(assert (not (and (= tag_data CONST) (= val_data #x000000000000002a))))
(check-sat)
(get-value (tag_data val_data tag_flag val_flag))
(get-proof)
(pop 1)
");
  ask(&mut s, "contract_relaxed", "(push 1)
(declare-const tag_data (_ BitVec 2))
(declare-const val_data (_ BitVec 64))
(assert (= tag_data TOP))
(declare-const tag_flag (_ BitVec 2))
(declare-const val_flag (_ BitVec 64))
(assert (= tag_flag CONST))
(assert (= val_flag #x0000000000000001))
(assert (and (= tag_flag CONST) (= val_flag #x0000000000000001)))
(assert (not (and (= tag_data CONST) (= val_data #x000000000000002a))))
(check-sat)
(get-value (tag_data val_data tag_flag val_flag))
(get-proof)
(pop 1)
");
  return 0;
}
```

It prints:

```text
-- preamble
-- contract_sync
unsat
(error "line 13: get-value needs a check-sat that answered sat")
(proof
5 0 1 4 0
)
-- contract_relaxed
sat
((tag_data #b11)
 (val_data #x0000000000000000)
 (tag_flag #b01)
 (val_flag #x0000000000000001))
(error "line 13: get-proof needs :produce-proofs and a check-sat that answered unsat")
```

`seam.rs` sends `get-value` and `get-proof` in one call with the query, so one of the two always
gives an error. vxc reads the one that fits the answer.

**`contract_sync`** has 1 variable and 4 clauses:

- Clause 1 is `1`.
- The first four assertions fix `tag_data`, `val_data`, `tag_flag` and `val_flag`. They make no
  clauses.
- The premise `(and (= tag_flag CONST) (= val_flag ...))` splits into two conjuncts. The names are
  fixed already, so these are ordinary conjuncts. Each compares constant bits, so each folds to
  true. They are clause 2, `1`, and clause 3, `1`.
- The goal `(not (and ...))` has one disjunct for each bit of `tag_data` and of `val_data`. Each
  compares two constant bits that are equal, so each is false. Clause 4 is `-1`, 66 times.

The proof `5 0 1 4 0` has one step. Clause 1 makes variable 1 true, and then each literal of
clause 4 is false. So the SAT solver does no search.

**`contract_relaxed`** has 65 variables and 4 clauses. The assertion `(= tag_data TOP)` fixes
`tag_data`, but no assertion fixes `val_data`, so it gets 64 variables. In clause 4, the bits of `tag_data` and `CONST`
differ in one place, so clause 4 has the literal `1`, and it always holds. Each value satisfies the
clauses. The SAT solver gives each free bit the value false, so `val_data` is 0.

## How vxc checks an answer

`src/hir/smt_check.rs` reads the same commands that vxc sends, with their `push` and `pop`. It keeps
the assertions in scope at the `check-sat`.

- **`sat`:** it reads the values of `get-value`. Then it computes each assertion with those values,
  and each one must be true. A name that an assertion uses must have a value. For `contract_relaxed`,
  `tag_data` is `#b11`, so `(= tag_data CONST)` is false, and the goal is true.
- **`unsat`:** it bit-blasts the assertions with its own code, by the same rules. Then it checks the
  LRAT proof against its own clauses with `src/hir/lrat.rs`. For `contract_sync`, its clause 4 is
  also `-1`, 66 times, so the step `5 0 1 4 0` passes.

When a check fails, vxc does not accept the answer, and it reports error E6024 for the obligation. The test
`tests/integration_test/seam_uses_the_vx_solver.rs` gives vxc a library that answers wrongly, and
checks that vxc does not accept the answer.

## push, pop and the cost of each query

`push` starts a scope, and `pop` ends it. A `pop` removes the assertions and the names of the
scope. `seam.rs` keeps one session for a whole compile, and sends each obligation inside its own
`push` and `pop`.

Each `check-sat` makes its clauses again, from the assertions in scope. The session reuses the
memory of its tables, and `Solver::reset` empties the SAT solver for the next query. Each obligation of
`seam.rs` takes 3.6 to 9.9 µs on an Apple M4, against 45.7 to 127.5 µs for z3. On an Intel Xeon
6975P-C, it takes 4.4 to 14.2 µs, against 44.5 to 171.8 µs. The reports for the
[M4](../../benchmarks/smt_solver/results/2026-11-30-m4-after-the-speedups/README.md) and the
[Xeon](../../benchmarks/smt_solver/results/2026-11-30-xeon-after-the-speedups/README.md) have the
details.
