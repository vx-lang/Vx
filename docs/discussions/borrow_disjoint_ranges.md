# RFC: Borrows of disjoint ranges

**Status:** Proposed
**Author:** Aditya
**Builds on:** `docs/discussions/borrow_facts_in_contracts.md`
([#2563](https://github.com/vx-lang/Vx/issues/2563)): the borrow clauses `points_into`,
`reaches` and `keeps`.
**Related:** the bounded-extents RFC, the race checker's iteration domains
([#3561](https://github.com/vx-lang/Vx/issues/3561)), and `DisjointRanges::check` in
`stdlib/core/distinct.vx`.

### Issues

| Issue | State | How this RFC relates |
| --- | --- | --- |
| [#1166](https://github.com/vx-lang/Vx/issues/1166) Views: disjoint mutable ranges of one tensor (split-K) | open | Step 1 of section 9 is this issue. |
| [#400](https://github.com/vx-lang/Vx/issues/400) A first-class view type over tensor storage | open | #1166 is part of it. |
| [#1501](https://github.com/vx-lang/Vx/issues/1501) [Tracking] Make the borrow checker sound and robust | open | The tracking issue for borrow checker work. |
| [#534](https://github.com/vx-lang/Vx/issues/534) Slices `&[T]` and `&mut [T]` as fat references | open | Section 6: `SliceMut<T>` and slices of any `T`. |
| [#1119](https://github.com/vx-lang/Vx/issues/1119) Two rows of different constant indices are different places | closed | Made an index a path element. Ranges extend it. |
| [#1060](https://github.com/vx-lang/Vx/issues/1060) Two mutable rows of different indices are refused | closed | Two `let mut` row views of different rows are allowed. |
| [#1158](https://github.com/vx-lang/Vx/issues/1158) Range slicing `q[a..b]` crashes the compiler | closed | #1166 needed it. |
| [#1598](https://github.com/vx-lang/Vx/issues/1598) Refuse two `&mut` borrows of elements of one tensor | closed | Section 2.2: a limit of the code generator that this RFC keeps. |
| [#1513](https://github.com/vx-lang/Vx/issues/1513) Prove two indices differ from `if` conditions and loop bounds | closed, not needed | Section 3.5: tier 2 and 3 do this proof for ranges. |
| [#4654](https://github.com/vx-lang/Vx/issues/4654) Replace loop borrow predictions with a fixed-point pass | closed | Section 5: how borrows across passes of a loop are checked today. |
| [#3657](https://github.com/vx-lang/Vx/issues/3657) `DisjointRanges<..>`: row ranges that do not overlap | closed | Section 3.5: the runtime check a program can write. |
| [#5538](https://github.com/vx-lang/Vx/issues/5538) [Tracking] Proof-directed optimization from ownership and disjointness | open | Disjoint ranges are facts that the optimizer can use. |
| [#5540](https://github.com/vx-lang/Vx/issues/5540) Alias scopes from BorrowCx, Distinct and DisjointRanges onto tensor views | open | A proved disjoint range can give LLVM alias scopes. |

______________________________________________________________________

## 0. For the implementing engineer

This RFC lets a program borrow parts of one vector or tensor at the same time, when the parts do
not overlap. Today any borrow of a part borrows the whole owner.

Read sections 3 and 4 first. Section 3 is the model. Section 4 lists the rules that keep the
model sound. Do not weaken a rule in section 4 to make a test pass. Each rule there prevents a
dangling reference or a data race.

The work comes in four steps (section 9). Each step ends with tests that must reject wrong
programs. A step is not done when the accepted programs pass. It is done when every program in
its "must reject" list fails with the right error.

______________________________________________________________________

## 1. Summary

A borrow records a range of indexes as well as a place. Two borrows of one owner conflict only
when at least one of them is mutable **and** the compiler cannot prove that their ranges are
disjoint.

An owner such as `Vec<T>` has two parts:

- **The header:** the data pointer, the length and the capacity.
- **The elements.**

A borrow of a range of elements also holds a shared borrow of the header. So `push`, `clear`
and a drop conflict with every live slice, but a write to an element outside every live slice
does not.

The compiler proves disjointness in three tiers. Constant ranges are compared directly.
Difference constraints such as `j <= k` go to a small check inside vxc. Only the remaining
queries go to the solver. Every fact comes from the function body and from signatures, so the
check fits the parallel compiler.

______________________________________________________________________

## 2. Problem

### 2.1 Example

```rust
let mut v = Vec<i32>::with_capacity(100);
for i in 0..100 {
  v.push(i);
}
let a = v.slice(7, 20);    // borrows v
let b = v.slice(40, 49);   // also borrows v: allowed, both are shared
v.set(70, 5);              // error today: v is borrowed while a and b are in use
use(a, b);
```

The write to element 70 is safe. No live borrow covers element 70, and `set` does not move
the buffer. Today the checker rejects it, because `v.slice` borrows all of `v`.

The same happens with two mutable parts. A program cannot hold `&mut` access to elements
`0..50` and to elements `50..100` at once, unless a library function splits the vector with
unsafe code.

### 2.2 What the checker does today

- `BorrowRecord` (`src/hir/env.rs`) holds a root variable and a `path` of fields and indexes.
- `paths_may_alias` (`src/hir/places.rs`) treats two different fields as disjoint, and two
  different **constant** indexes as disjoint. Any other index is `[?]` (`ANY_INDEX`). A range
  is `[..]` (`RANGE_INDEX`). Both of these overlap with everything.
- A tensor view `q[1..3]` records the path `[..]`, so it conflicts with every other view of
  `q`.
- `Vec::slice` takes `self : &Vec<T>`. The return summary in `provenance.rs` says that the
  result keeps all of `self` borrowed.
- Two `let mut` row views of different rows are allowed
  ([#1060](https://github.com/vx-lang/Vx/issues/1060)). Two live `&mut` borrows of elements of
  one tensor are refused (E4004), whatever the indices, because the flat code generator cannot
  hold them ([#1598](https://github.com/vx-lang/Vx/issues/1598)). This RFC keeps that rule.
  Disjoint mutable ranges are views (`let mut a = q[0..2]`), and `SliceMut` values for `Vec`,
  not two `&mut` expressions into one tensor.

So the checker already has places with paths. It lacks a path element that holds a symbolic
range, and a way to compare two of them.

### 2.3 Why not prove everything with the solver

Every write and every mutable borrow would need a query against every live borrow of the same
owner. A function with many slices could send hundreds of queries. Most of them are trivial,
such as `20 <= 40` or `j <= j`. The design must answer those without the solver.

______________________________________________________________________

## 3. Design

### 3.1 A range is a path element

Add a path element `[lo..hi]` where `lo` and `hi` are integer terms over the function's values:
constants, local variables, parameters, `+` and `-`, and `*` by a constant.

- `v.slice(7, 20)` records the place `v.elements[7..20]`.
- `v.set(70, x)` touches `v.elements[70..71]`.
- `q[i..j]` on a tensor records `q[i..j]` in place of `q[..]`.

A term that is not of this form becomes `[?]`, as today. That is always sound: `[?]` overlaps
everything.

An index or a range after a range is on the same axis: `q[1..3][1]` is row 2 of `q`
(`places.rs`, `RANGE_INDEX`). So the checker rewrites `q[a..b][i]` as `q[a + i]`, and
`q[a..b][c..d]` as `q[a + c..a + d]`, before it compares two places. It never compares a path
level by level across a range. `q[0..2][1]` and `q[1][0..1]` both hold `q[1][0]`, but level by
level they look disjoint. When the rewrite is not possible, each level after the range becomes
`[?]`.

So a path holds a range on one axis only. GPU tiles (rows `a..b` and columns `c..d`) and stage B
of section 5 need a range on each axis. So the path element is a box, with one range for each
axis. Step 1 fills only the first axis.

A reshape and a broadcast keep their path elements `[*]` and `[*a/b]` (`places.rs`). Both
match any element. A range after one of them changes nothing: `q.reshape(..)[0..2]` is still all
of `q`. A range before one keeps its range: `q[0..2].reshape(..)` holds only rows `0..2`. A
broadcast repeats elements (`repeats` in `check/views.rs`), so two different indexes of it can
be one element. A broadcast is read-only (E4019), so no mutable borrow goes through one.

Each term means the value that the program computes. Every integer type except `usize` wraps
(`machine_result` in `prover.rs`), and the index of a `Vec` is an `i32`. Section 3.5 says how
the tiers deal with this.

### 3.2 Header and elements

A type that holds elements names the field that points to them. This is an annotation on the
type, so it is a frozen global fact:

```rust
#[elements(data, len)]   // proposed syntax: the elements are data[0..len]
struct Vec<T> { data : *mut T, len : i32, capacity : i32 }
```

The annotation promises that each index from `0` to `len` names a different memory location.
It promises nothing about the layout. So a ring buffer or a vector with inline storage can use it
later. A broadcast view cannot make the promise.

The fields of the struct are the **header**. The elements are a separate place,
`v.elements`. Tensors get the same split from the compiler. Their elements are their memory,
and their header is the shape and the pointer.

| Operation | Header | Elements |
| --- | --- | --- |
| `v.slice(a, b)` | shared | shared over `[a, b)` |
| `v.slice_mut(a, b)` | shared | exclusive over `[a, b)` |
| `v.set(i, x)`, `v[i] = x` | shared | exclusive over `[i, i + 1)` |
| `v.get(i)`, `v[i]` | shared | shared over `[i, i + 1)` |
| `v.len()`, `v.capacity()`, `v.is_empty()` | shared | none |
| `push`, `pop`, `clear`, `reserve`, drop, move | exclusive | exclusive over all |

The row for `len` matters in a common loop: `for i in k..v.len() { v.set(i, 0) }` while
`a = v.slice_mut(0, k)` is live. Without it, `v.len()` borrows all of `v`, and the loop fails.

Two results follow from the table:

- `push` needs the header exclusively, so it conflicts with every live slice. A slice can
  never point into a buffer that `push` freed.
- While any element borrow is live, the header is frozen. So `len` cannot change, and the
  bounds check that the slice made at its creation stays true for its whole life.

### 3.3 Signatures say which range a call borrows

A call reads only the signature of the function it calls. So a function states the range in a
borrow clause:

```rust
pub fn slice(self : &Vec<T>, from : i32, to : i32) -> Slice<T>
ensures points_only_into(return, self.elements[from..to])
{ ... }

pub fn set(self : &mut Vec<T>, index : i32, val : T) -> i32
ensures writes_only(self.elements[index..index + 1])
{ ... }
```

Both clauses are positive. In #2563, a clause with `!` removes a place from what the result can
point into. So `!points_into(return, P)` says that the result does not point into `P`, the
opposite of what a slice needs.

- `points_only_into(return, P)` is new. The result points into `P` and into nothing else of the
  argument. It does not point into the header. When the result has elements and `P` is
  `self.elements[from..to]`, the clause also gives the order: element `i` of the result is
  element `from + i` of `self`. Section 3.4 needs this order.
- `writes_only(P)` already exists for `mlir!` blocks, with ranges such as
  `writes_only(out[b * 32..b * 32 + 32])` (`docs/spawn_on.md`). On a function, it says that the
  call writes only `P`. The call also reads no element outside `P`, because another borrow can
  hold those elements. It can read the header. The caller then records a shared borrow of the
  header and an exclusive borrow of `P`, not an exclusive borrow of all of `self`. The race
  checker can read the same clause.
- `reads_only(P)` already exists for tensors (`docs/spawn_on.md`): the call reads `P` and writes
  none of it. `len` says `ensures reads_only(self.len)`.

A call with one of these clauses about a parameter touches only the places that its clauses
name, and the header. Section 3.6 needs this rule.

These clauses narrow what a caller assumes, but they have no `!`. Today only a clause with `!`
narrows, and a clause without `!` keeps the default (the comment at the top of
`check/borrow_clauses.rs`).
This RFC changes that rule, and `contradiction()` must learn the new clauses.
`!points_into(return, *self)` with `points_only_into(return, self.elements[a..b])` is a
contradiction. `points_into(return, *self)` with the same clause is not: the narrower clause
wins.

The checker proves each range clause against the body, as it proves a `!` clause today
(`check_borrow_clauses`, also through `unsafe` blocks). So a safe body that writes `self.len`
fails `writes_only(self.elements[index..index + 1])`. The walk cannot follow a body that makes
its result with `from_raw_parts`, so it reports "the checker cannot show it". Such a body uses
an explicit trusted form of the clause (open question 2). `--audit` lists each trusted clause,
and `--no-trusted-code` refuses it. The stdlib gives `Vec`, `Slice`, `SliceMut` and `Tensor`
these clauses once.

A call reads the clauses through the summary of its callee. Today that summary,
`ReturnProvenance::FromParams { into, held }` (`provenance.rs`), holds one bit for each
parameter, and a clause names only `*p`. A range clause needs a summary that holds a place, with
terms over parameters that are not references (`from`, `to`). Each call puts its arguments in
place of those parameters. This changes `provenance.rs`, `rename_params` and the frozen
signature summary.

A call with no range clause borrows all of the argument, as today. Nothing changes for code
that does not opt in.

### 3.4 Where a check happens

A check happens at each new borrow and at each read or write through the owner. The checker
takes the live borrows of the same root (`BorrowCx::live_borrows`, which already drops the dead
ones):

- It compares a write or a new mutable borrow with every live borrow.
- It compares a read or a new shared borrow with every live mutable borrow. Without this check,
  `let mut a = q[0..4]; let h = spawn { a[2] = 1; }; let b = q[2..6]; print(b[0]); h.join();`
  is a data race.

For each pair, the checker asks one question:

> Are `[lo1, hi1)` and `[lo2, hi2)` disjoint ranges, that is,
> `lo1 <= hi1 && lo2 <= hi2 && (hi1 <= lo2 || hi2 <= lo1)`?

The test needs `lo <= hi` for both ranges, because a range with no check can have `lo > hi`.
Two shared borrows are never compared. So the work is (accesses and new borrows) × (live borrows
of the same root), not all pairs.

Sub-slices are normalized to the root. A slice `s = v.slice(7, 20)` followed by `s.slice(2, 5)`
records `v.elements[9..12]`. All borrows of one owner then use one axis. This needs the order
that `points_only_into` gives (section 3.3). Without the order, the checker knows only that the
sub-slice points into `v.elements[7..20]`.

### 3.5 Three tiers

| Tier | Handles | How | Cost |
| --- | --- | --- | --- |
| 1 | Both ranges are constants | Compare the integers | Nothing |
| 2 | Each comparison is `x + c <= y + d` | A check of difference constraints inside vxc | Small: a shortest-path search over the few variables in scope |
| 3 | Everything else, such as `k * b` with an unknown `k` | `src/hir/prover.rs` with its step limit and its cache | One solver query |

Tier 2 collects facts from four places: branch conditions (`if j < n`), loop bounds
(`for i in k..n` gives `k <= i` and `i < n`), `requires` clauses, and the range checks that the
borrows made (`0 <= from <= to <= len`). Most real code needs
only tier 2. Example: `v.slice_mut(0, k)` and `v.slice_mut(k, n)` are disjoint because the end
of one is the start of the other.

Two limits keep tier 2 sound:

- **A range check gives facts only where it runs.** `Vec::slice` always checks its range
  (`slice_check_range`). A tensor view checks its range only with `-fbounds-checks`, only in
  CPU code, and never in a GPU kernel. Without the check, the range gives no facts, so `lo <= hi`
  must come from another fact.
- **Tier 2 reasons over integers with no bound, and the program's integers wrap.** A range check
  gives facts only about the values that it computed, each as a fresh name. A term such as
  `x - 5` is equal to its fresh name only where the bounds of `x` show that it does not wrap.
  A check that passed does not show this, because `slice_check_range` sees only the computed
  values. Tier 3 already uses the result that the machine gives.

Two examples of the second limit. In both, `v` is a `Vec<u8>` with `len == i32::MAX`.

- `y == i32::MAX - 5`, and `a = v.slice_mut(y, y + 1)` is live. In
  `if y + 10 > x {} else { v.set(x, 0) }` with `x == y`, the sum wraps to a negative number, so
  the `else` branch runs. Tier 2 must not read `x >= y + 10` there, because the write goes to
  the element that `a` holds.
- `x == i32::MIN + 1`, and `a = v.slice_mut(x - 5, x - 4)` is live. It computes
  `from == i32::MAX - 3`, and its check passes. Read as a sum, `0 <= x - 5` gives `x >= 5`,
  which is false. Tier 2 then finds that `if x < 0 { v.set(i32::MAX - 3, 0) }` cannot run, but
  the write goes to the element that `a` holds.

Tier 3 decides whether some programs compile. Its step limit (`Z3_STEP_LIMIT`) is
deterministic. But a new Z3 version, or a new way to encode a query, can make a program that
compiled fail. So `--audit` lists each borrow that the solver proved (open question 4).

If no tier proves disjointness, the checker reports an error. The error names both borrows and
the fact it could not prove:

```text
error: `v.elements[i..j]` is borrowed mutably while `a` borrows `v.elements[7..20]`
  note: the compiler could not show that `j <= 7` or `20 <= i`
  help: add `requires j <= 7` or check it with an `if`
```

The checker never adds a runtime check on its own. A program that wants one writes it, for
example an `if` or `DisjointRanges::check`, and the `if` then gives tier 2 its fact.

### 3.6 What a `&mut` promises

Today nothing else uses the value of a `&mut` during a call. After this RFC, `v.set(i, x)` takes
`&mut v` while a slice of `v` is live. The `&mut` is then unique only for the places that the
clauses of `set` name. These parts of the compiler read a `&mut` as unique:

- The flat code generator marks a `&mut T` parameter `llvm.noalias` (`borrow_alias_attr` in
  `src/codegen/flat.rs`).
- The AST code generator gives a `&mut` tensor `vx.tensor_access = "noalias"`
  (`src/codegen/generator.rs`).
- `VxLowering.cpp` copies these marks onto the buffers of a kernel. A kernel reads a `&` buffer
  with `ld.global.nc`.

LLVM `noalias` covers only the memory that the call accesses, and only when something writes it.
So these marks stay correct when a call touches only what its clauses name (section 3.3), and
the checker proves the clauses. Step 3 must also check the prover, the race checker and the
optimizations of [#5538](https://github.com/vx-lang/Vx/issues/5538), and say why each stays
correct.

`paths_may_alias` also gives the flat lowering its `noalias` scopes, through
`reduce_place_alias` in `flatten.rs`. So a wrong range rule there gives wrong code for a correct
program, not only an accepted bad program. The lowering has no fresh names and no facts. If
`q[0..k]` and `q[k..n]` went into the shared function, a store before `k = k + 1` and a store
after it would look disjoint. So the shared function compares only constant ranges, and the
symbolic comparison stays in the borrow checker. The AST code generator does not call
`paths_may_alias`, so the two code generators get different alias facts.

A proved range can also make code faster. It can give LLVM alias scopes
([#5540](https://github.com/vx-lang/Vx/issues/5540)). A frozen header lets the compiler move a
bounds check out of a loop.

______________________________________________________________________

## 4. Rules that keep it sound

1. **A range borrow always holds a shared borrow of the header.** Without this rule, `push`
   could free the buffer under a live slice.
1. **A term that is not affine becomes `[?]`.** Never guess a range.
1. **A variable in a range term must not change while the borrow is live.** `v.slice(i, j)`
   followed by `i = i + 1` must not move the recorded range. Record the values at the point of
   the borrow. In practice, give each term a fresh name for the value at that point, as the
   prover already does for `$end` names.
1. **A call with no range clause borrows the whole argument.** No range is inferred from a
   body. That would make a global fact depend on a body (see
   `docs/language_rules_for_a_parallel_compiler.md`).
1. **A borrow that a task holds stays live until the task is joined** (`check/tasks.rs`). A
   range given to a `spawn` is no exception.
1. **The checker compares a read and a new shared borrow too,** with every live mutable borrow.
1. **A range gives facts only where a run-time check made them true.** A disjointness proof
   also proves `lo <= hi` for both ranges.
1. **A sum in a term counts as a sum only where the bounds of its parts show that it cannot
   wrap.** A range check gives facts only about the values that it computed.
1. **An index after a range is on the axis of the range.** Rewrite the path before a
   comparison, or make each later level `[?]`.
1. **The checker proves each range clause against the body.** A body that it cannot follow uses
   the trusted form, and `--audit` lists it.
1. **A call with a range clause touches only the places that its clauses name, and the
   header.** The `noalias` marks of section 3.6 depend on this rule.
1. **A write that can cover more than its range writes the whole owner.** Check two cases: a
   transfer to a device that copies the bounding box of a view and writes it back, and a vector
   loop whose last pass reads, blends and writes a full vector. Both can write elements that
   another borrow owns.
1. **Only the borrow checker compares symbolic ranges.** `paths_may_alias` also gives the flat
   lowering its `noalias` scopes, so it compares only constant ranges.
1. **Unproved means rejected.** The checker does not fall back to a runtime check.

______________________________________________________________________

## 5. Loops

Straight-line code needs only sections 3 and 4. A loop is harder when a borrow made in one pass
is still live in a later pass:

```rust
let mut parts = Vec<SliceMut<i32>>::new();
for i in 0..n {
  parts.push(v.slice_mut(i * k, (i + 1) * k));   // live across passes
}
```

Each pass borrows a different range, but the checker sees one borrow site with a variable `i`.
Proving disjointness here means proving that two different passes give disjoint ranges. That is
a statement about all pairs of passes, so it needs a quantifier.

This RFC handles loops in two stages:

- **Stage A (this RFC):** a borrow that outlives its pass is checked as `[?]`, as today
  (`check/loop_borrows.rs`, the fixed-point pass of
  [#4654](https://github.com/vx-lang/Vx/issues/4654)). Programs use the library functions
  `split_at_mut`, `chunks_mut` and `split_disjoint` (section 6). They are unsafe code, so their
  clauses use the trusted form, and `--audit` lists them. Each piece they return is a new owner
  with its own header. No proof is needed at the call.
- **Stage B (later RFC):** quantified borrows, "for each `i` in `0..n`,
  `[i * k, (i + 1) * k)`". Allow them only where the race checker builds an iteration domain
  (#3561). Proving that these ranges do not overlap is the same question as `Distinct` for GPU
  block loops that write disjoint tiles. One disjointness check can then serve the borrow
  checker and the race checker.

______________________________________________________________________

## 6. Prerequisites

- `SliceMut<T>`: a library type like `Slice<T>` with a `*mut T`. Today only `Slice<T>` exists
  (`stdlib/core/slice.vx`). The core library plan (item A17) already lists it, and
  [#534](https://github.com/vx-lang/Vx/issues/534) tracks `&[T]` and `&mut [T]`.
- The `#[elements(..)]` annotation on types, or an equivalent way to name the elements of a
  type.
- The new `points_only_into` clause, `writes_only(P)` and `reads_only(P)` on a function, and
  the trusted form of each, in `check/borrow_clauses.rs`.
- A call summary that holds a place, with terms over parameters (section 3.3).
- `split_at_mut`, `chunks_mut` and `split_disjoint` for `Vec` and `Slice`. None of them is in
  the stdlib yet.

______________________________________________________________________

## 7. The parallel compiler

Every fact that the check uses comes from one of two places:

- the function body that is being checked, or
- frozen signatures and type annotations.

Range clauses are written in signatures. The `#[elements]` annotation is on a type. No range is
inferred from another body. So each body is still checked alone.

______________________________________________________________________

## 8. Compile time

The cost per function is about the cost of the liveness pass that vxc already runs, plus one
small check for each pair that section 3.4 compares.

Tier 2 also needs the facts at each point of the program. Where branches join, and at a loop
head in the fixed-point pass of #4654, the checker keeps only the facts that hold on every path
in. The borrow checker has nothing like this today
([#1513](https://github.com/vx-lang/Vx/issues/1513) closed without it). Keep the facts to the
atoms that the source writes, with no derived facts. Then the fixed point ends, and the cost
stays linear in the number of facts.

Measure two numbers on the test corpus, per function:

- how many disjointness questions each tier answered, and
- the time that tier 3 used.

If tier 3 answers more than a small share of the questions, tier 2 is missing a kind of fact.
Fix tier 2 before the queries reach users.

______________________________________________________________________

## 9. The work, in order

### Step 1. Constant ranges on tensors ([#1166](https://github.com/vx-lang/Vx/issues/1166))

Record `q[2..5]` as a range path element in place of `[..]`. Rewrite an index after a range
(section 3.1). Compare constant ranges in `paths_may_alias`. A range and a constant index are
disjoint when the index is outside the range. The flat lowering reads the same function
(section 3.6), so the rewrite goes into it too. Check the two cases of rule 12.

- Must accept: `let mut a = q[0..2]; let mut b = q[2..4];`, with writes through both.
- Must reject: `q[0..2]` with `q[1..3]` live at once. `q[0..2]` with `q[i]` live at once. A
  write to `q[1]` while `let a = q[0..2]` is live. `let mut a = q[0..2][1]` with
  `let mut b = q[1][0..1]` live at once. `let b = q[2..6]` while `let mut a = q[0..4]` is
  live, also when a task writes through `a`. `let mut a = q[0..2]` while
  `let b = q.reshape(s)[2..4]` is live.
- Tests in the style of `two_mutable_rows_of_different_indices.vx` and
  `rows_that_may_overlap_are_one_borrow.vx`, as #1166 asks.

### Step 2. Symbolic ranges and tier 2

Add affine terms, rule 3 (values fixed at the borrow), the difference-constraint check, and
the two limits of section 3.5.

- Must accept: `let mut a = q[0..k]; let mut b = q[k..n];` at once, with
  `requires 0 <= k && k <= n`. A write to `q[j]` after `if j >= k` while `let a = q[0..k]` is
  live. A write to `q[j]` in `for j in k..n` while `let mut a = q[0..k]` is live, with
  `requires 0 <= k`.
- Must reject: the same write without the `if`. A change to `k` while `q[0..k]` is borrowed,
  followed by a write that the old `k` made safe. The two ranges without the `requires`, with
  bounds checks off. Both wrap-around examples of section 3.5.
- Must not get `noalias` scopes in the flat lowering: a store to `q[0..k]` before `k = k + 1`
  and one after it.

### Step 3. Header and elements for `Vec`

Add `#[elements]`, `SliceMut`, `points_only_into`, and `writes_only(P)` and `reads_only(P)` on
functions. Change the call summary (section 3.3). Give `Vec` its clauses. Check each pass of
section 3.6, and say in the PR why each stays correct.

- Must accept: the example in section 2.1. `for i in k..v.len() { v.set(i, 0) }` while
  `a = v.slice_mut(0, k)` is live.
- Must reject: `push`, `clear` and a drop of `v` while any slice of it is live. A move of `v`
  into a function while a slice is live. A safe body that writes `self.len` and says
  `writes_only(self.elements[index..index + 1])`. `!points_into(return, *self)` with
  `points_only_into` on `self`.

### Step 4. Tier 3

Send the remaining questions to `prover.rs`. Add the counts of section 8 to the test report.
List each borrow that the solver proved in `--audit`.

- Must accept: `v.slice_mut(i * b, (i + 1) * b)` and `v.slice_mut((i + 1) * b, (i + 2) * b)`
  with `requires b >= 0`.
- Must reject: the same pair without `requires b >= 0`.

For each "must reject" program, check that the error names the right two borrows. Then break
the rule it tests and watch that exact test fail.

Run each "must accept" program with both code generators, and check the values that it writes.
These programs compile for the first time, so neither code generator ran them before.

______________________________________________________________________

## 10. Open questions

1. Syntax for the elements of a type: an attribute `#[elements(data, len)]`, a clause on the
   struct, or a trait. `v[i] = x` calls `IndexMut::index_mut`, and a trait method cannot name
   `self.elements` for every `Self`. That is a reason to choose a trait.
1. The syntax of the trusted form of a range clause (section 3.3).
1. Whether tier 2 is worth its own code from the start, or only after the measurements of
   section 8 show that tier 3 is too slow. Starting with tiers 1 and 3 is simpler.
1. Whether tier 3 runs for every borrow, or only where a `requires` asks for it. With the second
   choice, a new Z3 version cannot change which programs compile.
1. Whether `Vec` should get `v[a..b]` syntax for slices, as tensors have, before or after this
   RFC.
1. How a range borrow appears in the IDE: hover on a slice could show the range it borrows.

______________________________________________________________________

## 11. Prior art

- **Rust.** `split_at_mut` and `chunks_mut` split a slice with unsafe code in the library. The
  borrow checker splits the elements and the subslices that a slice pattern names, as in
  `let [a, b, rest @ ..] = s;`, which is prior art for step 1. It does not split `&mut s[0]`
  and `&mut s[1]`. RFC 2229 lets a closure capture disjoint fields of a struct, the field
  version of this idea.
- **Prusti and Viper.** Quantified permissions over arrays: the formal version of section 5,
  stage B.
- **Fractional permissions** in separation logic: many readers share a part, and one writer
  owns it whole. Section 3.2 uses the same split between shared and exclusive access.
