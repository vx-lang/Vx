# vx-gen: a fuzzer that makes valid Vx programs

> **Status: implemented in part.** Tracked in #5063. The code is in #5064. Written for
> contributors who add a language feature, and who want vx-gen to test it.

## The problem

CI already runs a fuzzer of valid programs, `differential_fuzz` (see
[The other fuzzers](#the-other-fuzzers)). It checks the output of the code generators, but not the
checker. Its generators write a few fixed shapes, so it misses a bug outside them. Today, people
find such bugs in the checker and in the two code generators by chance. The fixtures do not
contain the shapes that fail. A metamorphic run over 1,382 `pass` fixtures found no bug, while
small programs written by hand found #5054 and #5021. #4997 asks for a way to catch bugs in the
code generators, and the checker has the same gap.

A fuzzer of random text does not help much. Most of its programs are invalid, so a refusal by
`vxc` says nothing about `vxc`.

## Goals

1. Make random programs that are valid by construction, so that a refusal by `vxc` is a bug.
1. Check each program in several ways: the check, crashes, the two code generators, changes that
   keep the meaning, and inserted mistakes.
1. Shrink each failure to a few lines, and give one key to each cause.
1. Run as a normal program, the same way on every machine. No person or LLM runs it or
   shrinks with it.
1. Let a new language feature reach vx-gen as a few local changes, not a rewrite.

Out of scope: programs that do not type check, and performance testing. A parser fuzzer already
exists (see [The other fuzzers](#the-other-fuzzers)).

## How vx-gen works

vx-gen is the crate `vx-gen/`. It does not link the compiler: it runs `vxc` as a separate
process. A panic in `vxc` is then a finding, and the crate builds in seconds.

| File | What it does |
| --- | --- |
| `choices.rs` | The list of decisions that makes one program |
| `features.rs` | The features that one program may use |
| `ir.rs` | vx-gen's own small model of a program |
| `gen.rs` | Makes a program in the model from the decisions |
| `print.rs` | Writes the model as Vx source |
| `validate.rs` | Checks a program of the model against vx-gen's own rules |
| `oracle.rs` | Runs `vxc` and decides whether the result is a bug |
| `variants.rs` | Changes that keep the meaning |
| `mistakes.rs` | One mistake put into a valid program |
| `shape.rs` | The likely cause of a finding, for its key |
| `shrink.rs`, `reduce.rs` | The two steps of shrinking |
| `runner.rs` | `vx-gen run`: the cases, the report, the findings |

### 1. A program is a list of decisions

Every decision of the generator reads the next number from a list (`Choices::pick`). Option 0
of every decision is the simplest choice: no more statements, a literal, the feature off. So a
shorter list, or a list of smaller numbers, gives a smaller program.

A run fills the list from a seed. The same seed gives the same program. The shrinker changes the
list of a failing program, not its text. The generator also records which part of the list
makes each statement and each expression (a span). The shrinker deletes a whole statement or
replaces a whole expression with a literal, and the decisions after it keep their meaning. This
is the method of the Hypothesis reducer [4]. A second step works on the program itself: it
inlines calls, and deletes unused functions, structs and parameters (`reduce.rs`), as C-Reduce
does on text [5].

### 2. Each program picks its features and its weights

The first decisions turn each feature on or off: structs, methods, references, borrow clauses,
`Option`, vectors, tensors, loops, `break`, early `return`, `&mut` references, raw pointers
with `unsafe` reads and `requires`, and others (`Feature` in `features.rs`). Different programs
then have very different mixes, so a rare pair of features appears. This is swarm testing [3].
`--require` forces some features on. In target mode, forcing `mut_refs` and `raw_pointers`
also adds a small pointer-and-mutable-borrow shape that is the form of #5002.

Each program also picks a weight for each expression rule, so that some programs use a few
rules a lot. A chain of six rare choices, which a uniform choice almost never makes, then
appears in those programs.

### 3. The generator makes each expression from its type

`expr(want, depth)` in `gen.rs` makes an expression of the type `want`. It offers only the rules
that can make `want`, and option 0 is always a literal or a variable. A call can add a new
function that returns `want`, so the program grows calls in depth, as in Csmith and YARPGen
[1, 2].

The generator keeps a record of each variable while it writes a function. The record makes its
rules stricter than the rules of Vx, so every program is valid:

| Record | Rule |
| --- | --- |
| moved | A moved variable is never used again. A branch that moves a variable counts as a move. A variable declared before a loop is not moved inside the loop, because the next pass would use it after the move. |
| borrowed | A variable that `&` borrowed is never moved again in the function. |
| where references point | A function returns references only into what its parameters point to. Each function keeps a summary of the parameters that its result points into. The generator writes a borrow clause `!reaches(return, *p)` only when the record shows that it is true. |
| mutable borrow | A temporary `&mut` call argument lasts only for that call. The generator pins a variable that a stored `&mut` borrows or names. It treats the borrow as persistent, so it refuses a second mutable borrow or a move through it. |
| raw pointer | The generator makes a raw pointer only from a mutable struct variable or reads one from a pointer field. It writes a read through a raw pointer inside `unsafe`. A function with a raw pointer parameter gets `requires valid(vN, 1i64)`, and the printer puts a call that cannot prove the pointer inside `unsafe`. |
| bound | Vx has no `%` on vectors and tensors, so each vector or tensor keeps a bound on its lanes. The generator allows an operation only if no lane can overflow. |

Scalars stay small: the printer reduces each `+`, `-` and `*`, as in `((a * b) % 1000003i64)`, and
`main` prints a hash of every value that it computes.

### 4. vx-gen checks its own programs first

`validate.rs` checks every program against vx-gen's rules before `vxc` sees it: types, scopes,
moves, borrows, references that outlive their variable, and the truth of each borrow clause. A
program that breaks a rule is a finding about vx-gen, not about `vxc`. The tests run the check
over thousands of generated programs, their variants, and every change that the shrinker tries.

### 5. The checks on each program

| Check | `vxc` command | A bug when |
| --- | --- | --- |
| valid | `--action audit` | `vxc` refuses the program |
| crash | any | a panic, a signal, or a timeout |
| codegen | `--run`, and `--run --legacy-codegen` | the outputs or the exit codes differ |
| variants | `--action audit` on each variant | `vxc` refuses a change that keeps the meaning |
| mistakes | `--action audit` with one mistake in | `vxc` accepts it |

The variants are: every `let` without its type, a field of a call moved into a `let`, and every
method written as a free function. This is metamorphic testing, as EMI does for C [6].

The mistakes are: a use after a move, a move while borrowed (by a free function and by a method
that takes `self` by value), a false borrow clause, and a reference to a local that escapes. The
generator knows each move and borrow, so it puts each mistake where it breaks exactly one rule.

When the default code generator declines a program, `vxc` prints the reason, and the report
counts it. That count is what #4997 asks for.

### 5.1 Assumptions that the new shapes test

Vx checks borrows and moves mostly on the order of the source statements. The following
assumptions are easy to make in an analysis and become false with loops, early returns,
`&mut` and raw pointers. vx-gen generates legal programs that break each one.

| Assumption | Legal program shape that breaks it |
| --- | --- |
| A statement runs once, in source order | `while` and `for` loops with a fixed number of passes, `break`, and an early `return` in a branch |
| A borrow ends when the statement that starts it ends | A stored `&mut` local or field, and two calls in a row that each take `&mut` of the same variable |
| A call result points only into reference arguments | A function that reads through a raw pointer and returns a struct with a reference field (#5002) |
| A pointer argument does not change the borrows of the result | `unsafe` reads through a `*mut` field, with `requires valid(..)` on the pointer parameter |
| A checker looks for a move only at the statement that moves the value | A move in a loop body (`E4001`), a move in one branch and a move in the other, and a move after an early return |
| A field read has the provenance of its base value | A field of a struct literal, a field of a call result, and a field of a `match` binding |
| A path that breaks the control flow still has the same drop and borrow state | `break` and early `return` with locals that hold references, tensors or structs that need a drop |
| Method arguments do not change the receiver's variable before the method uses the receiver | A method whose argument mutates or moves the receiver's variable, and a method call used as a field base |

These are also the assumptions that the two code generators can make. The generator stays
inside the language, and `validate.rs` checks the model before `vxc` sees it. For example, it
refuses a move of an outer variable inside a loop, a second persistent mutable borrow, a read
through a pointer outside `unsafe`, and a `requires` call that is neither proven nor inside
`unsafe`.

### 5.2 Speed comparison

Loops make it possible to write a generated program that runs long enough to measure. A speed
check must compare a count of the instructions that each code generator executes on the same
program, not wall-clock time, because a busy machine makes a time comparison noisy. The count
must come from the compiler or the runtime: `perf` and `valgrind` are not available on every
test machine. The intended oracle runs the same program with `--run` and
`--run --legacy-codegen`, first checks that the outputs and exit codes agree, and only then
compares the counts. A program needs a loop with enough passes and a body that cannot be
folded away, such as a chain of arithmetic and tensor operations whose value reaches the final
hash. This is not yet a pass/fail oracle in `oracle.rs`.

### 6. Keys, the run, and the findings

Each failure gets a key: the check, the error code, and the message with each number written as `#`. E4016
gives one message for different causes, so for an error that names a function, the key also
names the likely cause in that function, such as `[field-of-call]` (`shape.rs`). The shrinker
keeps the whole key, so a program cannot drift from one bug to another.

A run first checks all its cases and records only the failures. Then, for each key, it runs the
case with the smallest number again alone, and shrinks it. So the results do not depend on the
number of jobs, and a timeout on a busy machine does not count unless it happens again.

`--around <choices.txt>` starts each case from a known program, with a few small changes. It
finds bugs next to a known one, and it checks that a fix also covers its neighbours.

The findings go to `vx-gen-findings/`, which git ignores. When a person agrees that a finding is
a bug, its shrunk program becomes a fixture under `tests/`, marked `// XFAIL: *` while the bug
is open. A list of decisions is not kept in the repository: when the generator changes, the same
list makes a different program.

### 7. Tests that keep the findings

`tests/known_bugs.rs` has two tests for each bug that vx-gen found:

- `makes_*`: the generator still writes the bug's shape, at a measured rate.
- `reports_*`: a program of that shape, built in the model, passes vx-gen's own check, and the
  checks report the bug. These run `vxc`, so `cargo test` skips them by default. Set `VX_GEN_VXC` to a
  `vxc` and pass `--ignored` to run them. When someone fixes the bug, the test fails and says so.

## The other fuzzers

| Tool | What it makes | What it checks | Where it runs |
| --- | --- | --- | --- |
| `scripts/tools/differential_fuzz/` | Valid programs from six generators written in Python: shadowing, tensors, views, owners, drops and tasks | Both code generators and a Rust twin built with `rustc` print the same output. With `--heap`, each program frees every block that it allocates. It shrinks a failing program. | CI, five generators with 100 seeds each, with `--heap` |
| `tests/integration_test/fuzz.rs` | Random text, with proptest | The lexer and the parser do not panic | `cargo test` |
| `tests/integration_test/solvers_agree_on_random_queries.rs` | Random SMT queries: QF_LIA, QF_NIA and QF_BV | z3 and the solver written in Vx do not give opposite answers | `cargo test` |

**Where vx-gen overlaps.** vx-gen and `differential_fuzz` both make valid programs and run both
code generators. Their checks of the code generators differ:

- `differential_fuzz` compares the output with a Rust twin. So it finds a bug that both code
  generators share, and it finds leaks. vx-gen only compares the two code generators.
- vx-gen makes many shapes from one set of rules, and it shrinks each finding to a few lines.
  It found the wrong result of an `if` on the left of a comparison in the AST code generator,
  which `differential_fuzz` did not find.

Only vx-gen checks the checker. It knows the type, the moves and the borrows of every
expression. So `vxc` must accept each program and each variant, and refuse each inserted
mistake. A generator of `differential_fuzz` knows only its own shapes, so it cannot put in a
mistake that breaks exactly one rule.

**Why vx-gen has no Rust twin and no heap check.** A Rust twin needs a Rust form of every
feature, with the same output. vx-gen writes borrow clauses, vectors, tensors and methods in many
mixes, and each new feature would need its Rust form too. `differential_fuzz` already has the
twin and the heap check for the shapes that it makes. vx-gen could reuse `heap_count.c` from
`differential_fuzz`, but this is not built yet. Whether to merge the two tools is an open
question on #5064.

**Which tool to extend for a new language feature:**

- **The checker decides it**, such as a type rule, a move, a borrow or a contract: extend vx-gen.
  Add a variant that `vxc` must accept, and a mistake that `vxc` must refuse.
- **The risk is in the generated code**, such as arithmetic, the order of drops, tasks, or memory
  that must be freed: add a generator to `differential_fuzz`, with a Rust twin if Rust has the
  same feature.
- **New syntax:** `fuzz.rs` checks only that the parser does not panic. Add a strategy there for
  the new syntax.
- **The solver:** extend `solvers_agree_on_random_queries.rs`.

A feature that does both, such as a new operator on tensors, can go into both tools.

## How to add a language feature

The model is a set of Rust enums: `Ty`, `Expr` and `Stmt` in `ir.rs`. Each `match` on them
lists every variant, so a new variant makes the compiler point at each place that must handle
it. The other steps are rules that the compiler cannot check. The list below names them.

1. **The feature flag.** Add a variant to `Feature`, with its name and the features that it
   needs. The swarm then turns it on in about half of the programs.
1. **The model.** Add what the feature writes to `Ty`, `Expr` or `Stmt`. Keep `Ty` small and
   `Copy`.
1. **The printer.** `print.rs` writes the new variant.
1. **The rule.** In `expr_inner` in `gen.rs`, add a rule that makes the feature, guarded by its
   flag and by the types that it can make. Option 0 must stay the simplest choice. If the
   feature adds a new kind of type, make it a separate decision with a chance of 1 in 4, as
   `Option` and the vectors are. Otherwise its types crowd out the others, and the rates of the
   known bugs drop.
1. **The validity rules.** Write each rule of Vx that the feature brings in two places: the
   generator follows it, and `validate.rs` checks it. Read the error codes of the feature in the
   compiler first. Each gap found so far was a deliberate rule that vx-gen did not know.
1. **Shrinking and walking.** `reduce.rs`, `mistakes.rs` and `shape.rs` walk the model. The
   compiler points at each of their `match`es.
1. **Variants and mistakes.** Add a change that keeps the meaning, and a mistake that `vxc`
   must refuse. Each mistake needs a test in `tests/smoke.rs` that it breaks exactly its rule.
1. **Measure.** Run `vx-gen run --require <feature>`. Look at each finding by hand before you
   call it a bug in `vxc`. Then measure the rates of the known shapes again
   (`print_shape_rates` in `tests/known_bugs.rs`), and set their thresholds from the rates.

### Example: `elementwise fn`

The design note [`tensor_arithmetic.md`](tensor_arithmetic.md) (tracked in #4992) proposes the
keyword `elementwise` on a method of a scalar type. `t.exp()` then applies `f32::exp` to each
element. When the compiler has the keyword, vx-gen changes like this:

1. **Flag:** `Feature::Elementwise`, which needs `Calls` and `Vectors` or `Tensors`.
1. **Model:** a method today belongs to a struct (`FnDef::method_of`). Add an `elementwise` flag
   to `FnDef`, and let `method_of` name a scalar type as well as a struct.
1. **Printer:** `impl i64 { pub elementwise fn fn3(self: i64, v1: i64) -> i64 { .. } }`, and the
   call `v.fn3(x)`.
1. **Rule:** when `new_fn` makes a method of `i64`, it may mark it `elementwise`. The rules of
   the proposal already hold for every function that vx-gen writes: the receiver and the other
   parameters are scalars by value, the result is a scalar, and the body writes only its own
   locals. A new rule `Lift` for a vector or tensor `want` calls such a method on a receiver of
   the same shape. Each other argument is a scalar, or a vector or tensor of the same shape
   (section 2 of the proposal). The scalar body reduces its result, so the lifted result has
   the bound of a scalar.
1. **Validity rules:** `validate.rs` checks the three conditions of the keyword, and the
   operand shapes of a lifted call.
1. **Variants:** the proposal says that the scalar rule is the definition. So a new variant
   writes `t.fn3(x)` as a tensor literal of scalar calls, `[t[0].fn3(x), t[1].fn3(x), ..]`.
   Both must print the same output. Today the oracles check only that `vxc` accepts a variant,
   so this needs a check that compares the output of a variant.
1. **Mistakes:** `elementwise` on a method that returns an `Option`, takes a reference, or writes
   a variable that it does not own. A lifted call with an argument of another shape. `vxc`
   must refuse each one.
1. **Run-time stops:** a lifted method whose scalar body divides by zero must stop the program
   with the scalar message, on both code generators (section 3 of the proposal). This needs the
   expected-stop check in the plan below.

The rest of the proposal reaches vx-gen the same way:

| Change in the proposal | Change in vx-gen |
| --- | --- |
| A scalar operand of a vector or tensor operator | A rule that offers a scalar as one operand |
| `%` on vectors and tensors | Reduce each lane, as for scalars. The bounds then matter only for `/`. |
| A comparison of vectors or tensors gives `<N x bool>` or a tensor of `bool` | New types, and `.all()` and `.any()` as rules that give `bool` |
| Explicit broadcast | A rule that makes `b.broadcast::<[..]>()` with the rules of NumPy |
| One table of operations for both code generators | Nothing to add. The codegen check tests it on every program. |

## How vx-gen changes without a rewrite

- **A feature adds rules.** It does not change the old ones. A new rule is one more option in a
  list that its flag guards.
- **A seed makes a different program after any change.** The decisions shift. So the tests of a
  known bug build their programs in the model, which does not depend on seeds, and the shape
  tests count a rate over at least 20,000 programs.
- **A language rule that changes** is one change in the generator and one in `validate.rs`. If
  Vx starts to accept something that it refused, the mistake for it moves to the valid side.
- **A feature that is not merged yet** can wait behind a flag that the swarm does not turn on.
  Only `--require` turns it on. This is not built yet.

## Decisions

1. **Valid programs only, plus inserted mistakes.** vx-gen makes a program that `vxc` should
   refuse only by putting a known mistake into a valid program. So every finding has an expected
   result.
1. **vx-gen's own shrinker, not proptest's.** Proptest deletes one number of a list in each
   step, and here each step runs `vxc`.
1. **The repository keeps programs, not decisions.** A finding becomes a fixture as Vx source,
   which does not change when vx-gen changes.
1. **vx-gen does not link the compiler.** It runs `vxc` as a process, so a panic is a finding,
   and vx-gen needs no change when the compiler's internals change.

## Plan

#5063 tracks the work. The first part is in #5064.

1. Element types `i32`, `u32` and `usize`, and the expected-stop check: one inserted run-time
   error, such as a zero divisor lane or `MIN / -1`. Both code generators must stop with the
   same message.
1. Reductions, tensors of rank 2, `&Tensor` parameters, and floats with exact or rounded output.
1. Capability types (`docs/discussions/capability_types.md`), with mistakes for rights that a
   function does not have.
1. Borrows that last across statements, and `&mut`.
1. Coverage-guided runs: `cargo fuzz` feeds its bytes to `Choices`, so every input still makes a
   valid program.

## References

1. X. Yang, Y. Chen, E. Eide, J. Regehr. *Finding and Understanding Bugs in C Compilers.*
   PLDI 2011. Csmith.
1. V. Livinskii, D. Babokin, J. Regehr. *Random Testing for C and C++ Compilers with YARPGen.*
   OOPSLA 2020.
1. A. Groce, C. Zhang, E. Eide, Y. Chen, J. Regehr. *Swarm Testing.* ISSTA 2012.
1. D. R. MacIver, A. F. Donaldson. *Test-Case Reduction via Test-Case Generation: Insights from
   the Hypothesis Reducer.* ECOOP 2020.
1. J. Regehr, Y. Chen, P. Cuoq, E. Eide, C. Ellison, X. Yang. *Test-Case Reduction for C
   Compiler Bugs.* PLDI 2012. C-Reduce.
1. V. Le, M. Afshari, Z. Su. *Compiler Validation via Equivalence Modulo Inputs.* PLDI 2014.
