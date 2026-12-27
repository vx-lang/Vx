# Borrow checking in Vx

Vx has no garbage collector. Its borrow checker runs at compile time, and for every reference in a
program it enforces two guarantees:

- A reference never outlives the value it points to.
- While a reference is live, nothing accesses that value in a conflicting way: a value can have any
  number of shared (`&`) borrows or one exclusive (`&mut`) borrow, never both at once.

[Ownership and borrowing](ownership.md) lists each rule and its diagnostic code. This chapter
explains how the compiler enforces those rules — first inside a single function, and then across
function calls, where Vx works without lifetime annotations like Rust's `'a`.

## Inside a function

The compiler checks one function body at a time. It walks the statements in order and tracks which
borrows are currently live:

- Taking `&x` or `&mut x` records a borrow of `x` (or of a specific field like `&mut x.pos`) on the
  variable that receives the reference.
- Copying a reference passes its borrow along to the new variable. A reborrow such as `&mut *m`
  passes it along too, and it also borrows `m` until the last use of the new reference.
- A borrow ends after the last use of the variable holding it, rather than waiting for the end of
  the block.
- Passing a reference to a call borrows the value for the duration of the call. If the call returns
  something that can hold a reference, the variable receiving the result inherits whatever borrows
  the return value can carry.
- Reading, writing or borrowing `x` fails whenever an incompatible borrow of `x` is still live.

Loops need a second pass because a reference stored during one iteration can still be live on the
next turn. The checker walks a loop body once, feeds the surviving borrows back to the top of the
loop, and walks it again:

```rust
let w = 10i64;
let mut r = &w;
for i in 0..3 {
    v.push(2i64);             // E4003 on pass 2: `r` already points into `v`
    total = total + *r;
    r = v.get_ref(0);
}
```

On the first iteration `r` points at `w`, so `v.push(2i64)` looks harmless. At the end of that
iteration `r` points into `v`, and the second pass catches the conflicting `v.push(2i64)`.

Struct values, closures, tensor views and tasks follow the same tracking:

- **Structs need no lifetime parameters.** A struct with a reference field, such as `Cursor` below,
  carries the borrows of the references stored inside it:

  ```rust
  let c = Cursor { data : &v, pos : 0 };
  v.push(6i64);               // E4003: `c` still borrows `v`
  println!("{}", c.data.len());
  ```

- **Local borrows cannot escape.** A function cannot return a reference to one of its own local
  variables, return a struct that holds one or a closure that captures one, or store one through an
  outer `&mut` reference (`E4005`).

- **Tensor views and tasks.** Slicing or indexing a row of a tensor creates a borrow of that tensor
  ([Views of a tensor](ownership.md#views-of-a-tensor)). A `tasks` block waits for every spawned
  task before finishing, so tasks can safely borrow local variables from the surrounding scope
  ([Tasks and channels](tasks.md)).

## Across function calls

Inside a single function, even Rust rarely needs lifetime annotations. Annotations appear at
function boundaries because the compiler checks each caller without re-checking the body of every
function it calls.

In Rust, lifetime parameters like `'a` connect inputs and outputs in signatures and struct types. Vx
writes the same declarations without them:

| Situation | Rust | Vx |
| --- | --- | --- |
| Returned reference borrows an input | `fn longer<'a>(a: &'a Vec<i64>, b: &'a Vec<i64>) -> &'a Vec<i64>` | `fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64>` |
| Call stores a reference in an output | `fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64)` | `fn keep(out : &mut Vec<&i64>, x : &i64) -> void` |
| Struct holds a reference | `struct Cursor<'a> { data: &'a Vec<i64>, pos: usize }` | `struct Cursor { data : &Vec<i64>, pos : i32 }` |

At a call site, the checker must answer two questions about the called function. First, which
arguments can a returned reference borrow? Second, can the call store a reference argument somewhere
that outlives the call? Vx answers them in three ways:

1. **A syntax pass over function bodies.** Before type checking starts, the compiler scans the
   syntax of every body and struct declaration. It records which parameters can reach `return` and
   which ones are never stored, freezes those summaries, and then checks all bodies in parallel.
1. **A conservative default when syntax is not enough.** Because that scan runs before type
   checking, it cannot tell which function a method call or a closure call runs. It does not follow
   recursion either. Whenever it cannot trace a path, it assumes the worst: the result may borrow
   any parameter, and any `&mut` parameter that can hold references may keep any reference argument.
1. **An explicit [borrow clause](#borrow-clauses) in the signature.** When the conservative default
   is too strict, an `ensures` clause such as `ensures !reaches(return, *key)` states the exact
   rule in the signature. During full type checking, the compiler checks that the body obeys the
   clause (`E4016`).

## Returning references

When a function returns a parameter directly, the syntax pre-pass sees every `return` path on its
own. `longer` returns either `a` or `b`, and its signature needs no annotations:

<!-- vx-doctest: run -->

```rust
import std::vec;

fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64> {
    if a.len() >= b.len() {
        return a;
    }
    return b;
}

fn main() -> i32 {
    let mut x = Vec<i64>::new();
    x.push(1i64);
    let mut y = Vec<i64>::new();
    y.push(2i64);
    y.push(3i64);
    let l = longer(&x, &y);
    println!("longer has {}", l.len());
    y.push(4i64);
    println!("y has {}", y.len());
    return 0;
}
```

It prints:

```text
longer has 2
y has 3
```

Because `longer` can return `a` or `b`, `l` keeps both `x` and `y` borrowed until the first
`println!`. Once `l` is no longer used, `y.push(4i64)` succeeds. Mutating either vector while `l` is
still live fails:

```rust
let l = longer(&x, &y);
x.push(4i64);                 // E4003: `l` may point into `x`
println!("longer has {}", l.len());
```

A call ends any argument borrow that never flows into `return` as soon as it finishes. `pick`
compares `*key` and always returns `v`, so `k` is free right after the call:

<!-- vx-doctest: run -->

```rust
import std::vec;

fn pick(v : &Vec<i64>, key : &i64) -> &Vec<i64> {
    if *key > 0i64 {
        return v;
    }
    return v;
}

fn main() -> i32 {
    let mut v = Vec<i64>::new();
    v.push(3i64);
    let mut k = 3i64;
    let r = pick(&v, &k);
    k = 7i64;
    println!("{} {}", r.len(), k);
    return 0;
}
```

It prints:

```text
1 7
```

### Returning through struct fields

When a function returns a reference reached through a field of a parameter, the declared type of
that field determines what stays borrowed:

- **Through a `&` field**, the returned reference points at the same target as the field. It
  inherits what the field borrows, without keeping the outer struct borrowed.
- **Through a `&mut` field**, the returned reference keeps the outer struct borrowed, so the caller
  cannot mutate through that field a second time while the result is live.
- **Through a raw pointer field**, the returned reference also keeps the outer struct borrowed. No
  separate borrow tracks a raw pointer, so borrowing an element of a `Vec` keeps the `Vec` itself
  borrowed and stops `push` from reallocating its buffer.

In the next example, `data` returns `c.data`, which is a `&Vec<i64>` field. The result `d` borrows
`v`, leaving `c.pos` free to change:

<!-- vx-doctest: run -->

```rust
import std::vec;

struct Cursor {
    data : &Vec<i64>,
    pos : i32,
}

fn data(c : &Cursor) -> &Vec<i64> {
    return c.data;
}

fn main() -> i32 {
    let mut v = Vec<i64>::new();
    v.push(5i64);
    let mut c = Cursor { data : &v, pos : 0 };
    let d = data(&c);
    c.pos = 1;
    println!("{} {}", d.len(), c.pos);
    return 0;
}
```

It prints:

```text
1 1
```

Iterators rely on the same rule. `VecIter` holds a `&Vec<T>` field, and `VecIter::next` returns an
element reference through it. Each item borrows the underlying vector rather than the iterator, so
two items from one iterator can stay live together:

<!-- vx-doctest: run -->

```rust
import std::vec;
import core::option;

fn main() -> i32 {
    let mut v = Vec<i64>::new();
    v.push(5i64);
    v.push(6i64);
    let mut it = v.iter();
    let a = it.next();
    let b = it.next();
    println!("{} {}", *a.unwrap(), *b.unwrap());
    return 0;
}
```

It prints:

```text
5 6
```

### Reading only a function's declaration

When you read only a function's declaration, without its body, you can use one rule. If the
declaration has no borrow clause, assume that the returned reference can point into any argument
taken by reference, or into anything an argument points to. A caller cannot tell which one, so all
of them stay borrowed while the reference is in use. For `longer`, this rule gives the same answer
as Rust's `'a` on all three references.

| Declaration | Call | Stays borrowed while `r` is in use |
| --- | --- | --- |
| `fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64>` | `let r = longer(&x, &y);` | `x` and `y` |
| `fn get(v : &Vec<i64>, i : i32) -> &i64` | `let r = get(&x, n);` | Only `x`. The call copies `n`. |
| `fn find(v : &Vec<i64>, key : &i64) -> &i64 ensures !reaches(return, *key)` | `let r = find(&x, &k);` | Only `x`. The clause rules out `key`, so `k` stays free. |

The compiler reads the body, so it can find fewer borrows than the rule assumes, as it did for
`pick` and `data`. It never finds more. So code that follows the rule never gets a borrow error
from what the returned reference borrows.

If a caller instead relies on fewer borrows than the rule assumes, that caller depends on the
body. The caller of `pick` does this when it assigns to `k`. A later edit to the body can break
such a caller, as [Safety, stability and limits](#safety-stability-and-limits) explains. To make
a fact about fewer borrows part of the declaration, write it as a
[borrow clause](#borrow-clauses).

## Storing references through parameters

A function need not return a reference to extend a borrow. It can also stash a reference parameter
inside a `&mut` parameter, as `keep` does here:

```rust
import std::vec;

fn keep(out : &mut Vec<&i64>, x : &i64) -> void {
    out.push(x);
}
```

In Rust, `fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64)` needs `'a` to tie `x` to `out`. Vx
starts from the opposite default. Whenever a call takes both a reference and a `&mut` argument that
can hold references, the checker assumes the call stores that reference there. It drops that
assumption when the syntax pre-pass sees that the body never stores the parameter.

Because `keep` calls `out.push(x)`, `keep(&mut out, &a)` transfers `a`'s borrow to `out`. Assigning
to `a` while `out` is still live fails with `E4009`. Passing a local variable when `out` outlives
the current function fails with `E4005`:

```rust
fn fill(out : &mut Vec<&i64>) -> void {
    let a = 1i64;
    keep(out, &a);              // E4005: `a` does not live past `fill`
}
```

If a helper only reads `x` in plain syntax and never stores it, the pre-pass sees that directly and
adds no borrow to `out`.

## Borrow clauses

The syntax pre-pass works without expression types, so it stops whenever a reference passes through
a method call or a closure value. It also stops at a recursive call. Take `find`, which returns the
result of the method call `v.get_ref(i)`:

```rust
import std::vec;

fn find(v : &Vec<i64>, key : &i64) -> &i64 {
    for i in 0..v.len() {
        if *v.get_ref(i) == *key {
            return v.get_ref(i);
        }
    }
    return v.get_ref(0);
}
```

Because `v.get_ref(i)` is a method call, the pre-pass cannot tell which function it invokes. Without
that information, callers assume the returned `&i64` might borrow either `v` or `key`. After
`let r = find(&v, &k);`, assigning `k = 7i64` while `r` is still live fails with `E4009`.

An `ensures` borrow clause rules that out in the signature:

<!-- vx-doctest: run -->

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

It prints:

```text
3 7
```

During the main check pass, the compiler knows expression types, so it resolves `v.get_ref(i)` and
checks every borrow clause against the body. If a clause lies about the body, compilation fails at
the clause with `E4016`. Writing `ensures !reaches(return, *v)` on `find` produces:

```text
Error[E4016] at find.vx:4:13: `find` says `!reaches(return, *v)`, but the result can point into `*v`
```

You do not have to work out a clause by hand. Running `vxc --print-borrow-clauses file.vx` uses that
same typed pass to print every `!` clause the compiler can prove for the functions in `file.vx`. On
`find` without a clause, it prints:

```text
find: ensures !reaches(return, *key)
```

Paste that line into `find`'s signature so callers can rely on it. Because the compiler checks
bodies in parallel, callers read only signatures and pre-pass summaries. The printer does not show
which of its clauses callers already get. On `pick`, it prints the same clause, though callers of
`pick` already get that fact from the pre-pass.

Vx has three borrow clauses. In the table below, the memory *under* `*p` means `*p` itself plus any
memory behind its `&mut` or raw pointer fields (such as a `Vec`'s heap buffer). Memory behind a
shared `&` field does not count as under `*p`:

| Clause | Meaning |
| --- | --- |
| `!points_into(return, *p)` | The result does not point into memory under `*p`. It may still borrow targets reached through `&` fields of `*p`. |
| `!reaches(return, *p)` | The result neither points into `*p` nor borrows anything reached through references inside `*p`. |
| `!keeps(p)` | The call does not store `p` (or any reference read through `p`) into memory that outlives the call. |

The difference between `!points_into` and `!reaches` shows up in cursor and iterator helpers. Here
`next` advances a `Cursor` and returns an element with `c.data.get_ref(c.pos)`:

<!-- vx-doctest: run -->

```rust
import std::vec;

struct Cursor {
    data : &Vec<i64>,
    pos : i32,
}

fn next(c : &mut Cursor) -> &i64
    ensures !points_into(return, *c)
{
    let r = c.data.get_ref(c.pos);
    c.pos = c.pos + 1;
    return r;
}

fn main() -> i32 {
    let mut v = Vec<i64>::new();
    v.push(5i64);
    v.push(6i64);
    let mut c = Cursor { data : &v, pos : 0 };
    let a = next(&mut c);
    let b = next(&mut c);
    println!("{} {}", *a, *b);
    return 0;
}
```

It prints:

```text
5 6
```

Without the clause, `get_ref` forces the conservative default, so `a` keeps `c` exclusively borrowed
and the second `next(&mut c)` fails with `E4004`. Adding `!points_into(return, *c)` tells callers
that the returned `&i64` does not point into the `Cursor` itself — only into `v`, behind the shared
reference `c.data`. Both `a` and `b` keep `v` borrowed, while `c` stays free for the next step.

See [Borrow clauses](contracts.md#borrow-clauses) for the full contract rules, including positive
clauses and trait methods.

## Safety, stability and limits

By design, omitting lifetime annotations does not weaken memory safety in safe code. Every
call-site borrow rule comes from one of three sources, and none of them can understate a borrow:

- A pre-pass summary names a subset of parameters only when the full path is visible in syntax.
- The compiler checks every borrow clause against the typed function body (`E4016`).
- Whenever neither applies, the conservative default assumes every possible borrow.

At worst, the conservative default rejects a valid program until you add a borrow clause or split a
statement. Two limits still apply. Inside `unsafe` blocks and C FFI calls, keeping pointers valid is
up to you ([Unsafe and FFI](unsafe-and-ffi.md)). The borrow checker also still has bugs. Some of
them reject a valid program, and some let an invalid program compile. The
[issue tracker](https://github.com/vx-lang/Vx/issues) lists the known ones.

Relying on body summaries has one trade-off for libraries: editing a function's implementation (for
instance, replacing a direct field read with a method call) can widen its inferred summary and break
a caller. Adding an explicit `ensures` clause locks that guarantee into the signature, so any later
edit that violates it fails with `E4016` inside the function you changed.

### Where Vx is stricter than Rust

Rust's lifetime parameters can express three distinctions that Vx borrow clauses cannot write yet.
In each case below, Rust accepts the program when annotated, while Vx rejects it:

| What Rust can express | What Vx assumes today |
| --- | --- |
| Independent borrows per struct field: `struct Pair<'a, 'b> { x: &'a i64, y: &'b i64 }` | One struct value carries a single combined borrow set. After `let p = pick(&a, &b); let y = p.y;`, assigning to `a` while `y` is live fails with `E4009`. |
| Which `&mut` parameter receives a stored reference: `fn put<'a, 'b>(a: &mut Vec<&'a i64>, b: &mut Vec<&'b i64>, x: &'a i64)` | The checker assumes the call may store `x` into either `a` or `b`. After `put(&mut a, &mut b, &x)`, assigning to `x` while `b` is live fails with `E4009`. |
| Lifetime relationships on function types: `for<'a> fn(&'a Vec<i64>, &i64) -> &'a Vec<i64>` | Closure types such as `\|&Vec<i64>, &i64\| -> &Vec<i64>` carry no borrow clauses, so a reference returned from a closure call borrows every argument. Assigning to the other argument while the result is live fails with `E4009`. |

When you hit one of these cases, finish reading the borrowed result before mutating the unrelated
input, or get each reference in a separate call.

A closure or a task is stricter too. It holds the whole variable that it uses, but Rust 2021
captures only the fields. [Closures and function values](closures.md) and
[One field of a struct](tasks.md#one-field-of-a-struct) show how to borrow only one field.

### Why Vx omits lifetime annotations

- **Most code needs zero annotations.** Vx's entire standard library compiles without a single
  borrow clause.
- **Signatures stay readable.** `fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64>` carries no
  extra type-level bookkeeping.
- **Function bodies still check in parallel.** Freezing syntactic summaries and `ensures` clauses up
  front lets every worker thread borrow-check function bodies concurrently with no locks. See
  [Language rules for a parallel compiler](https://github.com/vx-lang/Vx/blob/main/docs/language_rules_for_a_parallel_compiler.md)
  and [Borrow facts in contracts](https://github.com/vx-lang/Vx/blob/main/docs/discussions/borrow_facts_in_contracts.md)
  for the compiler architecture behind this design.
