# Contracts and verification

Most languages let you write down what a function expects only in a comment. Vx lets you write it
in the signature, where the compiler can act on it.

There are four pieces: `requires`, `ensures`, `invariant`, and `assert`.

## requires and ensures

`requires` states what must be true when the function is called. `ensures` states what will be true
when it returns.

```rust
fn halve(x : i32) -> i32
    requires x > 0
    ensures return > 0
{
    return x;
}

fn main() -> i32 {
    return halve(4) - 4;
}
```

Inside `ensures`, the word `return` means the value the function is about to return.

A function may carry more than one of each. They are read as a list, all of which must hold:

```rust
fn clamp_positive(x : i32, hi : i32) -> i32
    requires x > 0
    requires hi > x
    ensures return > 0
{
    return x;
}

fn main() -> i32 {
    return clamp_positive(1, 2) - 1;
}
```

The condition may be written bare or in parentheses — `requires x > 0` and `requires (x > 0)` are
the same.

### The value where the function starts

In an `ensures`, `old(p)` is the parameter `p` as it was when the function started. So an `ensures`
can say how the function changes a value behind a `&mut`, such as `old(c).n`:

```rust
struct Counter {
    n : i32,
}

fn bump(c : &mut Counter) -> void
    requires c.n < 100
    ensures c.n == old(c).n + 1
{
    c.n = c.n + 1;
}

fn bump_twice(c : &mut Counter) -> void
    requires c.n < 50
    ensures c.n == old(c).n + 2
{
    bump(c);
    bump(c);
}

fn main() -> i32 {
    let mut c = Counter { n : 1 };
    bump_twice(&mut c);
    return c.n - 3;
}
```

At a call, the value of the argument before the call takes the place of `old(..)`. So after each
call of `bump`, the prover knows the new `c.n`, and it proves the `ensures` of `bump_twice`.

`old(..)` takes the name of one parameter, and the prover reads it only as an integer, such as
`old(c).n` or `old(k)` for a `mut k : i64`. Anything else, or an `old` in a `requires`, is error
E8022.

Verus writes `old(..)` in the same way. Eiffel, Ada (`X'Old`), JML, Dafny, Prusti and Kani also
use the word `old`.

## invariant

An `invariant` on a loop states something that is true on every turn.

```rust
fn main() -> i32 {
    let limit : i32 = 3;
    let mut i : i32 = 0;
    loop invariant(limit > 0) {
        if i >= limit {
            break;
        }
        i = i + 1;
    }
    return 0;
}
```

Like `requires` and `ensures`, an invariant may be written bare or in parentheses:
`invariant limit > 0` and `invariant(limit > 0)` are equivalent. An invariant can also be about `i`,
such as `i >= 0`. The prover knows `i == 0` when the loop starts, and the effect of `i = i + 1` at the
end of the body.

The prover checks an invariant when the loop starts, and before each next pass: at the end of the body
and at each `continue`. A `for i in a..b` loop runs as `let mut i = a;` and then
`while i < b { ..; i = i + 1; }`. So its invariant must hold for `i == a` when the loop starts, and
for `i + 1` after a pass. For example, `invariant i <= b` holds, and `invariant i < b` does not.

When a `for` loop starts, the prover also knows `a <= b`. A loop with `a > b` runs no pass. So
`for i in 0..n invariant i <= n` needs no `requires 0 <= n`.

An invariant can also be a pointer clause, such as `initialized(p, i)` (see
[Unsafe Code and FFI](unsafe-and-ffi.md)). The compiler checks it at the same places, and each pass
starts with it as a fact. Here each pass writes one more element, so a call in the body can read
all the elements so far:

```rust
import core::ptr;

fn last(p : *const i64, n : i64) -> i64
    requires valid(p, n)
    requires initialized(p, n)
    requires n > 0i64
    ensures !frees(p)
{
    return unsafe { p[n - 1i64] };
}

fn fill(p : *mut i64, n : i64) -> i64
    requires valid(p, n)
{
    let mut total = 0i64;
    for i in 0i64..n invariant initialized(p, i) {
        unsafe { p[i] = i; }
        total = total + last(p as *const i64, i + 1i64);
    }
    return total;
}

fn main() -> i32 {
    let mut x = 0i64;
    let p : *mut i64 = &mut x;
    return fill(p, 1i64) as i32;
}
```

After a loop, each invariant is a fact when it holds at each place where the loop ends. A
`while c` loop ends with `!c`. A `for i in a..b` loop ends with `i == b`, so its invariant holds
with `b` in place of `i`. This needs a prover that knows `a <= b`. Here the loop gives
`total == n`:

```rust
fn count(n : i64) -> i64
    requires n >= 0i64
    ensures return == n
{
    let mut total = 0i64;
    for i in 0i64..n invariant total == i {
        total = total + 1i64;
    }
    return total;
}

fn main() -> i32 {
    return (count(3i64) - 3i64) as i32;
}
```

A `break` can also end a loop. A `break` where an invariant may not hold is not an error, because
no pass starts after it. But then the invariant gives no fact after the loop, and `!c` and
`i == b` hold only when no `break` ends the loop. An error that the lost invariant would prevent
has a note with the line of that `break`.

## Type invariants

A contract can also be about data. An `invariant` on a struct states a fact about each value of the
type. It comes inside the braces, after the last field, and it ends with a comma as a field does:

```rust
struct Interval {
    lo : i64,
    hi : i64,

    invariant lo <= hi,
}

fn widen(r : &mut Interval) -> i32 {
    if r.hi < 1000000 {
        r.hi = r.hi + 1;
    }
    return 0;
}

fn main() -> i32 {
    let mut r = Interval { lo : 0, hi : 1 };
    widen(&mut r);
    return 0;
}
```

An invariant names the fields of the struct directly: `lo`, not `self.lo`. It can use the fields at
any depth, as in `pair.a`, numbers, operators, `as` and the pointer clauses `valid`, `initialized`
and `overlaps`. It calls no other function, and it names no constant (`E8013`).

An invariant can also name an integer const parameter of the struct. Each value gets the parameter
from its type, so a `Coeff<100>` below holds a number between -100 and 100:

```rust
struct Coeff<const B : i32> {
    v : i32,

    invariant -B < v && v < B,
}

// `a.v + b.v` is at most (B - 1) + 99.
fn add<const B : i32>(a : Coeff<B>, b : Coeff<100>) -> Coeff<B + 100> {
    return Coeff { v : a.v + b.v };
}

fn main() -> i32 {
    let a : Coeff<100> = Coeff { v : 99 };
    let b : Coeff<100> = Coeff { v : 99 };
    println!("{}", add(a, b).v);
    return 0;
}
```

The prover checks `add` once for each `B` that a call uses. Here `B` is 100, so it proves that
the sum fits in a `Coeff<200>`. The prover uses a type argument only when it computes to a number,
as `100 + 100` does. In `Coeff<N + 1>`, `N` can mean a different value in each function, so the
prover knows nothing about `B`.

Only the module (the `.vx` file) that declares the type can change its fields. Code in another
module can read each field. It cannot do these things (`E8014`):

- write a field
- take a `&mut` to a field
- call a method that takes `&mut self` on a field
- move a field out of the value
- make a value of the type with a struct literal or an `mlir!` block

It calls a function of the module instead. For example, `Vec` has an invariant, so `v.len = 5` is an
error outside `std::vec`. Code in another module can still assign a whole value, as in
`v = Vec::new()`.

A `safe` extern function cannot return a value of such a type, or take a `&mut` or a `*mut` to such
a value (`E8015`). Nor can it return a function that returns one, or take a function that C code calls
with one. C code does not keep the invariant. Without `safe`, each call is in an `unsafe` block.

In the module of the type, the prover checks the invariant (`E8019`):

- A function of the module assumes the invariant when its body starts, for each value of the type
  that it gets: a parameter, a field of a parameter, or a value behind a reference.
- After a call, it assumes the invariant for the value that the call returns, and for each value
  that the call can change.
- At each `return`, the invariant must hold for the value that the function returns, and for each
  value behind a `&mut`, also in a field of a parameter.
- Before each call, the invariant must hold for each value of the type that the call gets.
- Each struct literal of the type must make a value for which the invariant holds.
- A value of the type that goes into a struct literal, a tuple or an enum value must have its
  invariant there.

A closure follows the same rules. At the end of its body, the invariant must also hold for each
captured variable that a call of the closure can change.

So `widen` needs its `if`. Without it, `r.hi + 1` wraps to a negative number when `r.hi` is the
largest `i64`, and the prover reports `E8019` at the `return` of `widen`.

A helper of the module can get a value whose invariant does not hold. It states `without invariant`
after its other clauses:

```rust
struct Interval {
    lo : i64,
    hi : i64,

    invariant lo <= hi,
}

fn set_lo(r : &mut Interval, lo : i64) -> void
without invariant {
    r.lo = lo;
}

fn main() -> i32 {
    let mut r = Interval { lo : 0, hi : 1 };
    set_lo(&mut r, 5);
    r.hi = 9;
    return 0;
}
```

Such a function does not assume the invariant, and does not give it back. Its caller proves nothing
before the call, and gets no invariant after it. Only code in the module can call it (`E8020`).

The prover checks the clauses that it can reason about, such as `lo <= hi`. It does not check a
pointer clause, such as `valid(data, capacity)`, and `vxc --audit` lists each such clause. When no
solver can start, the compiler does not check invariants. It gives one warning for the compile,
which names each type whose invariant it did not check.

The compiler checks the invariants of the types of `core` and `std`, such as the invariant of
`Vec`, only with `vxc --prove-library-invariants`. The library has its own tests for them, so a
program does not need to check them again.

Code outside the module cannot break the invariant, so it gets the invariant as facts and proves
nothing. It gets them where a function of the module does: when its body starts, and after a call.
So code that uses a `Vec` knows that `v.len()` is at least 0. It gets only the clauses that the
prover can reason about. A pointer clause does not give a fact outside the module yet
([Vx#2832](https://github.com/vx-lang/Vx/issues/2832)).

## What checks these

Conditions are discharged by an SMT solver at compile time: the solver written in Vx, or z3 with
`VX_SOLVER=z3`. vxc checks each answer of the solver written in Vx before it uses it. If the prover
cannot show a condition holds, compilation fails with a diagnostic in the `E8xxx` range rather than
the program being allowed through.

This means two things worth understanding:

- **The solver must be there** for contracts to be checked. A release has it. In a source
  checkout, [Getting started](getting-started.md#the-solver) says how to build it.
- **The prover can fail to prove something true.** A condition it cannot discharge is reported, not
  assumed. If you hit that, the usual fix is to state an intermediate fact the prover needs, rather
  than to remove the contract.

## What the prover knows

The prover checks each function on its own, from the facts it has at each point in the body.

**Where facts come from:**

- the function's own `requires`;
- `let x = e;` and `let mut x = e;`, which give `x == e` (but not when `e` names an older `x`, as in
  `let x = x + 1;`);
- an assignment `x = e` or `x += e` to an integer variable, which gives `x == e`. The facts about the
  old value stay, with a new name for it, so after `x = x + 1` the prover knows that `x` grew by one;
- `assert(c, ..)`, which gives `c` after the `assert`;
- the condition of an `if`: the `then` branch knows it is true, the `else` branch knows it is false;
- a loop's `invariant`, inside the loop, and `a <= i && i < b` inside `for i in a..b`;
- what a called function promises in its `ensures` (see below).

**Facts follow the paths.** The code after an `if` knows the facts of one branch or the other. After
`if c { x = 1; } else { x = 2; }`, the prover knows that `x` is 1 or 2. A branch that does not
assign `x` keeps what was known about `x` before the `if`. The arms of a `match` join in the same
way. After `let x = if c { 1 } else { 2 };`, the prover also knows that `x` is 1 or 2, when each
branch is only a value that calls no function.

An arm of a `match` on a number knows its pattern. In `match x`, the arm `5 =>` knows `x == 5`,
and each later arm knows `x != 5`. The arm `n =>` knows `n == x`.

When a branch ends early, by `return`, `break`, `continue`, `panic`, `abort` or a call to a function
that never returns (`-> !`), the code after the `if` is reached only through the other branch, so
it keeps what that branch knew:

```rust
fn positive(x : i32) -> i32
    ensures return > 0
{
    if x <= 0 {
        return 1;
    }
    return x;
}

fn main() -> i32 {
    return positive(3) - 3;
}
```

At `return x`, the prover knows `x > 0`, because the only way there is past the `if`.

**Facts stay with their variable.** A fact about a variable ends with the variable's block. A new
variable with an old name starts with no facts. The new variable can come from a `let`, a pattern or
a closure's parameter. What a closure's body learns holds only inside the body, because the body
runs only when something calls the closure.

**`ensures` is checked at each `return`,** from what is known there, with `return` standing for that
value. An error (`E8001`) points at the `return` that fails. When the solver found values for
which the `ensures` is false, a note gives them, such as `x = 0, return = 0`.

**Each number of a range.** `range(a, b).all(| i : i64 | c)` states `c` for each `i` from `a` up
to, but not including, `b`. `range(a, b).any(| i : i64 | c)` states `c` for at least one of them.
These are the methods `all` and `any` of `core::iter`, so the same condition can also run in an
`assert`. When `a` and `b` are constants, the prover gets one fact for each number. It writes out at
most 1024 facts for one `requires`, `ensures` or `assert`:

```rust
import core::iter;

fn sum_two(a : &Tensor<i64, [4]>) -> i64
    requires range(0, 4).all(| i : i64 | a[i as usize] >= 0 && a[i as usize] < 10)
    ensures return < 20
{
    return a[1] + a[3];
}

fn main() -> i32 {
    let mut a = Tensor<i64, [4]>::new();
    for i in 0..4 {
        a[i] = 2;
    }
    assert(range(0, 4).all(| i : i64 | a[i as usize] == 2), "each element is 2");
    return (sum_two(&a) - 4) as i32;
}
```

The `assert` checks each element when the program runs. After it, the prover knows `a[0] == 2`,
`a[1] == 2`, `a[2] == 2` and `a[3] == 2`, and these meet the `requires` of `sum_two`.

When an end is not a constant, as in `range(0, n)`, or the range has more than 1024 numbers, the
condition stays one fact. A fact `all` with constant ends also stays one fact, next to its fact for
each number, so a read `a[j]` gets the condition for any `j` in the range. Each proof writes it out
for the numbers that the proof needs: the index of each element that it reads, and the start of the
range. A goal `all` holds when it holds for one number that nothing else names. This works in a
loop `invariant` too:

```rust
import core::iter;

fn small(x : i64) -> i64
    requires x < 10
{
    return x;
}

fn sum_small(a : &Tensor<i64, [8]>, n : usize) -> i64
    requires n <= 8
    requires range(0, n as i64).all(| i : i64 | a[i as usize] < 10)
{
    let mut s : i64 = 0;
    for j in 0..n {
        s = s + small(a[j]);
    }
    return s;
}

fn main() -> i32 {
    let mut a = Tensor<i64, [8]>::new();
    for i in 0..8 {
        a[i] = 1;
    }
    assert(range(0, 8).all(| i : i64 | a[i as usize] == 1), "each element is 1");
    return (sum_small(&a, 8) - 8) as i32;
}
```

In each pass, the loop reads `a[j]`, and the prover writes the `requires` out for `j`.

A range can also read the elements of a chunk of a tensor, as
`range(0, n).all(| g : i64 | range(0, 4).all(| l : i64 | f[4 * (g as usize) + (l as usize)] < 10))`.
A read of the same form, `f[4 * (k as usize) + 2]`, gets the condition for chunk `k`. A read at a
number, such as `f[6]`, gets it for chunk 1.

A write `a[i] = v` changes only the element `a[i]`. After the write, a fact about `a[t]` still holds
when `t != i`, and the prover knows that `a[i] == v`. After writes to neighbouring elements at a
`usize` index, as `a[k]` to `a[k + 15]`, a fact about `a[t]` holds when `t` is not from `k` to
`k + 15`. So a loop that writes 16 elements in each pass keeps a short fact. A loop that writes the
elements can keep a fact about each element that it wrote:

<!-- vx-doctest: run -->

```rust
import core::iter;

fn zero(a : &mut Tensor<i64, [8]>, n : usize) -> i64
    requires n <= 8
    ensures range(0, n as i64).all(| i : i64 | a[i as usize] == 0)
{
    for k in 0..n
        invariant range(0, k as i64).all(| i : i64 | a[i as usize] == 0)
    {
        a[k] = 0;
    }
    return 0;
}

fn main() -> i32 {
    let mut a = Tensor<i64, [8]>::new();
    for i in 0..8 {
        a[i] = 5;
    }
    zero(&mut a, 3);
    println!("{} {}", a[2], a[3]);
    return 0;
}
```

It prints:

```text
0 5
```

The prover does this for a tensor with one dimension. The value of the write can read the same
tensor, as in `a[i] = a[i] + 1`. It reads the elements before the write, and the prover keeps what
it knew about them. So a loop can add 1 to each element and keep that as its invariant.

A copy of a tensor has the elements of the original. After `let b = a;`, `b = a;`, or `*b = a;`
with a reference `b`, a fact about `a[i]` holds for `b[i]` too, until a write to `a` or `b`.

**A table of numbers.** A contract can read an element of a module `const` table at a constant
index, and the prover knows its value. A range then states a fact about each element of the table:

```rust
import core::iter;

const STEPS : Tensor<i32, [4]> = [3i32, 1i32, 4i32, 1i32];

fn total() -> i32
    requires range(0, 4).all(| i : i64 | STEPS[i as usize] < 10i32)
{
    return STEPS[0] + STEPS[1] + STEPS[2] + STEPS[3];
}

fn main() -> i32 {
    println!("{}", total());
    return 0;
}
```

The prover proves the `requires` at the call in `main` from the four numbers of `STEPS`.

**The lanes of a vector.** The prover knows each lane `v[k]` of a vector as a number. A vector value
gives a fact about each lane: after `let c = a + b`, it knows `c[k] == a[k] + b[k]`. The same holds
for `-`, `*` and `>>`, for `-a`, for a cast such as `a as i32`, and for `splat(x)`, which has `x` in
each lane. A write of one lane, `v[2] = x`, keeps the facts about the other lanes:

```rust
import core::iter;
import core::simd;

fn add_small(a : <4 x i16>, b : <4 x i16>) -> <4 x i16>
    requires range(0, 4).all(| k : i64 | 0i16 <= a[k as usize] && a[k as usize] < 100i16)
    requires range(0, 4).all(| k : i64 | 0i16 <= b[k as usize] && b[k as usize] < 100i16)
    ensures range(0, 4).all(| k : i64 | return[k as usize] < 200i16)
{
    return a + b;
}

fn main() -> i32 {
    let a : <4 x i16> = splat(50i16);
    let s = add_small(a, a);
    println!("{}", s[0]);
    return 0;
}
```

The prover proves the `ensures` from the lanes of `a + b`, and the `requires` at the call from the
lanes of `splat(50i16)`. An assignment whose value reads the vector itself, as `v = v + w`, ends
the facts about `v`.

**Calls.** At a call, each `requires` of the called function must follow from what is known there,
with the call's arguments in place of its parameters. If it does not, the call is an error
(`E8006`). The call's result is then known through the called function's `ensures`:

```rust
fn halve(x : i32) -> i32
    requires x > 0
    ensures return > 0
{
    return x;
}

fn twice_halved(x : i32) -> i32
    requires x > 0
    ensures return > 0
{
    return halve(halve(x));
}

fn main() -> i32 {
    return twice_halved(4) - 4;
}
```

The inner `halve(x)` meets `x > 0` from `twice_halved`'s own `requires`. The outer call meets it
from the inner call's `ensures`. A function with no `ensures` promises nothing, so the prover knows
nothing about what it returns.

A call that changes a value through a `&mut` parameter ends what the caller knew about that value.
Then each `ensures` about the value holds, with the caller's value, such as `c` or `h.counter`, in
place of the parameter:

```rust
struct Counter {
    n : i32,
    cap : i32,
}

fn fill(c : &mut Counter) -> void
    ensures c.n == c.cap
{
    c.n = c.cap;
}

fn left(c : &mut Counter) -> i32
    ensures return == 0
{
    fill(c);
    return c.cap - c.n;
}

fn main() -> i32 {
    let mut c = Counter { n : 1, cap : 5 };
    return left(&mut c);
}
```

An `ensures` that names both `return` and the changed value gives no fact. Nor does one that names a
parameter whose argument the call read before it changed the value, as `v` in `bump(&mut c, c.n)`.

A mutable view also ends what the prover knew. After `let mut part = q[0..2];`, the write
`part[0] = 7` changes `q[0]`. So the facts about `q` end at the `let` of the view, as at `&mut q`.

One more fact holds for a function that writes only its own variables, and takes and returns
whole numbers: equal arguments give equal results. So `i == j` proves `square(i) == square(j)`.
The prover can also learn `i == j` from other facts, such as `i <= j && j <= i`.

**What it can reason about:** whole numbers with `+`, `-`, `*`, `/` and `%`, the bit operators `&`,
`|` and `^` and shifts, `bool` values, comparisons, `&&`, `||` and `!`, fields and elements of
those, and calls. A goal with `|`, `^` or a shift by a value that is not a constant gets a query of
bits. This query keeps unsigned remainders by a positive power-of-two literal that fits the operand
type. It leaves out division and other remainders. A fact that uses anything else, such as a float,
gives the prover nothing, and the compiler warns: "the prover ignores a condition here". A condition
that the prover must prove is never ignored. If it uses a float, the prover cannot prove it, so the
compiler reports an error. When the solver cannot decide a goal `a && b` in one query, the prover
tries `a` and `b` in queries of their own. An integer operation wraps, and a `usize` operation stops
the program on overflow. When the facts keep the value of such an operation in range, as
`0 <= c && c < 16` keeps `16 * c + 5`, the prover writes it as the plain value, which the solver
decides in far fewer steps.

After a loop, the prover knows the facts that its invariants and its end give. It does not know the
other facts that the body learned.

**Not yet:**

- An arm of a `match` on an enum does not know which variant matched.
- A contract cannot state a fact about each element of a range, or name the value that a variable
  had when the function started. [Vx#5223](https://github.com/vx-lang/Vx/issues/5223) lists these
  and the other steps to the verification of Lean 4.

## assert

`assert` is the run-time counterpart. It takes a condition and an optional message:

```rust
fn main() -> i32 {
    let x : i32 = 1;
    assert(x == 1, "x should be one");
    return 0;
}
```

If the condition is false at run time, the program stops and reports the message.

Use `assert` for what you cannot state statically. Use `requires` and `ensures` where you can, so
the error arrives at compile time instead.

## Functions that never return

A function that always stops the program has the return type `!`:

```rust
fn fail(msg : *const i8) -> ! {
    panic(msg);
}

fn positive(x : i32) -> i32
    ensures return > 0
{
    if x <= 0 {
        fail("x must be positive");
    }
    return x;
}

fn main() -> i32 {
    return positive(3) - 3;
}
```

The prover knows that no path continues after a call to `fail`. So after the `if`, it knows
`x > 0`, and it proves the `ensures`. If `fail` returns `void`, the prover cannot prove it (E8001),
because it must assume that `fail` returns.

Write `-> !`, not `ensures false`. The prover does not use `ensures false` to end a path, so the
example above with `fail(msg : *const i8) -> void ensures false` also gives E8001.

The compiler checks the body of a `-> !` function:

- Each path must end in `panic`, `abort`, a call to another `-> !` function, or a `loop` that no
  `break` leaves. A body that can finish gives E3028.
- A `return` gives E3002.

A `-> !` function can have a `requires`. Each call must meet it, as with any other function.
[A tour of Vx](tour.md#stopping-a-program) shows a call to a `-> !` function where a value is
expected, and the `-> !` functions of `core::panic`.

## Verified

`Verified<T>` is a type that carries the fact that a value has been checked. A plain `T` and a
`Verified<T>` are different types, so a function that demands a checked value cannot be handed an
unchecked one by mistake.

```rust
fn main() -> i32 {
    let x : i32 = 1;
    let v = Verified(x);
    return 0;
}
```

This is the same idea as `requires`, moved into the type: rather than every function re-stating the
condition, one function establishes it and the type carries it onwards.

## Borrow clauses

Vx has no lifetime syntax. When a function returns a reference, the caller must know which
arguments the result keeps borrowed. The compiler finds this in the body of the function. It cannot
follow a method call there, so after one it assumes that the result can point into each argument.

A borrow clause states the fact in the signature:

```rust
import std::vec;

fn find(v : &Vec<i64>, key : &i64) -> &i64
    ensures !reaches(return, *key)
{
    for i in 0..v.len() {
        if *v.get_ref(i) == *key {
            return v.get_ref(i);
        }
    }
    return v.get_ref(0);
}

fn main() -> i32 {
    let mut v = Vec<i64>::new();
    v.push(3i64);
    let mut k = 3i64;
    let r = find(&v, &k);
    k = 7i64;
    println!("{} {}", *r, k);
    return 0;
}
```

Without the clause, `k = 7i64` is an error, because `r` keeps `k` borrowed.

- `points_into(return, *p)`: the result can point into the memory under `*p`. That is `*p` itself,
  and the memory behind its `&mut` fields and raw pointer fields, such as the buffer of a `Vec`.
- `reaches(return, *p)`: the result can also point where a reference in `*p` points.
- `keeps(p)`: after the call, a place outside the call can hold `p`, or a reference read through
  `p`. Without a clause, the compiler assumes that a call keeps each reference that it gets in each
  `&mut` that it gets, unless it finds in the body that the call stores the reference nowhere. So
  `ensures !keeps(x)` lets a caller pass a reference to a local together with a `&mut` to memory
  that outlives the local, also where the compiler cannot follow the body.

`p` is a reference parameter. A clause with `!` says that the relation does not hold, so the caller
does not keep that borrow. The compiler checks each `!` clause against the body, and reports E4016
when the body does not keep it. A clause without `!` keeps the default for its parameter, even
where the compiler could find less in the body. A library can use it to keep the freedom to change
the body.

Write each borrow clause as an `ensures` of its own. The prover does not read borrow clauses. A
trait method can have `ensures` clauses too, written after its signature. Each impl of the method
gets them, also when the impl names a parameter differently, and the compiler checks them against
each body.

`vxc --print-borrow-clauses file.vx` prints each `!` clause that the compiler can prove for each
function of the file, such as `find: ensures !reaches(return, *key)`. Copy a clause into the
signature to make it part of the contract.

[Borrow checking in Vx](borrow-checking.md) shows where the checker gets each borrow fact when a
function has no clause.

## Diagnostics

Contract failures report under their own codes. The full list is in the
[diagnostic index](error-index.md); the `E8xxx` group is the prover.

## Where to next

- [Control flow](control-flow.md) — where `invariant` attaches
- [Ownership and borrowing](ownership.md) — the other thing checked at compile time
- [Unsafe and FFI](unsafe-and-ffi.md) — what the checks do *not* cover
