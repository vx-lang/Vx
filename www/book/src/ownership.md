# Ownership and borrowing

Vx has no garbage collector and no mandatory reference counting. Memory is managed by ownership,
checked at compile time, in the same family as Rust's model.

## Owning and borrowing

A binding owns its value. Passing it to a function by value moves it, and the original binding is
no longer usable:

```rust
let v = make_buffer();
consume(v);      // v is moved
// reading v here is an error
```

Borrow instead of moving to keep the original alive:

```rust
fn total(v : &Vec<i32>) -> i32 { /* ... */ }
fn append(v : &mut Vec<i32>, x : i32) -> void { /* ... */ }
```

`&T` is a shared borrow, `&mut T` is an exclusive one. The usual rule applies: any number of shared
borrows, or exactly one exclusive borrow, never both at once. The checker tracks variance and
regions, so a borrow cannot outlive what it points into.

[Borrow checking in Vx](borrow-checking.md) shows how the checker works. It also shows how the
checker finds what a reference borrows across a call, with no lifetime markers such as Rust's `'a`.

## The rules the checker enforces

Each rule below is a compile error, with the code the error index lists it under.

**A moved value cannot be used (E4001).** Assigning a value, or passing it by value, moves it
unless its type is `Copy`; numbers are. Giving the variable a new value makes it usable again. A
method that takes `self` by value moves the value it is called on: `v.into_iter()` moves `v`.

```rust
let a = S { v : 1 };
let b = a;          // a is moved
print(a.v);         // E4001
```

Only one branch of an `if` or arm of a `match` runs, so each may move the same value. After the
`if`, the value counts as moved if any branch that reaches the next line moved it.

Inside a loop, a value moved in the body is used again on the next pass, so it is refused at the
loop unless the body gives it a new value first. A `continue` goes round again as well. A move
just before `break` is fine; the value then counts as moved after the loop.

```rust
let a = S { v : 1 };
while more() {      // E4001: a is moved on every pass
    take(a);
}
```

**A value cannot move while it is borrowed (E4007).** If a borrow of `a` is used after `a` moves,
the borrow would point at a value that has gone.

```rust
let r = &a;
let b = a;          // E4007: r is used below
print(r.v);
```

**A reference cannot give away what it points at (E4008).** `let b = *r;` would move the value out
of `r`, which only borrows it. Copy or clone it instead; for a number, `*r` is a copy and is fine.
A method that takes `self` by value is the same: `r.f()` passes `*r`, so it needs a `Copy` value.

**Reading a field that has something to drop moves it out of its struct.** After `let x = s.a;`,
`s.a` has no value and `s` cannot be used whole, but its other fields can, and `s` drops only the
fields it still holds. Assigning `s.a` gives it a value again. A field cannot be moved out through
a reference (E4008), out of a struct whose type implements `Drop`, since its `drop` needs every
field, or out of a value with no name, such as `make().a`, which drops all its fields at the end
of the statement (E4013). Borrow it (`&s.a`) or clone it (`s.a.clone()`) instead. A field with
nothing to drop is copied.

**A variable without `mut` is read-only (E4010).** As in Rust, `let x = ..` and a parameter `x : T`
cannot be assigned, nor can a field or element of `x`; `x` cannot be borrowed `&mut`; and a method
that takes `&mut self` cannot be called on it. Write `let mut x = ..`, or `mut x : T` for a
parameter (`mut self : T` for a method that takes `self` by value). A `&mut` held in a variable
without `mut` can still be written through, since that changes what it points at, not the variable.

```rust
let x = 1;
x = 2;              // E4010
let mut y = 1;
y = 2;              // fine
let r = &mut y;
*r = 3;             // fine: writes y, not r
```

**Shared or exclusive, never both (E4002, E4003, E4004).** While a `&mut` borrow of `x` is still
going to be used, `x` cannot be read, written or borrowed again. While a `&` borrow is still going
to be used, `x` cannot be borrowed `&mut`. Two borrows passed to one call count as alive together.
So do two borrows in one tuple or struct literal: `(&mut x, &x)` is an error (E4003). A method
that takes `&self` or `&mut self` borrows its receiver before its arguments run. So an argument
may read `v`, as in `v.push(v.len())`, but `v[0].add(grow(&mut v))` is an error (E4003).

```rust
let m = &mut x;
print(x);           // E4002: m is used below
*m = 2;
```

**A borrow ends at its last use.** It does not last to the end of the block, so this is fine:

```rust
let m = &mut x;
*m = 2;
print(x);           // m is not used again
```

The value of a `let` holds what its earlier parts borrow while its later parts run. A later part
may read the place, but may not move it (E4007), write it (E4002) or borrow it `&mut` (E4003,
E4004). So `let a = keep(&mut t, consume(t));` is an error, and `let a = keep(&mut t, t.len());`
is fine: the `&mut t` of a call starts when the call runs. A `&mut` that an earlier call returned
is in use at once, so `let a = keep(id(&mut t), t.len());` is an error (E4004).

**Different fields are borrowed separately.** `&mut p.a` and `&mut p.b` can be alive together;
`&mut p.a` twice, or `&p.a` while `&mut p` is alive, cannot. In the same way, `p.a` can move out
while a borrow of `p.b` is in use, but not while a borrow of `p.a` or of `p` is (E4007).

**A reborrow borrows the reference (E4002, E4004).** `let n = &mut *m;` borrows `m` for as long as
`n` is used. Until then `m` cannot be read, written or reborrowed `&mut` again. After `n`'s last use,
`m` works as before.

```rust
let m = &mut x;
let n = &mut *m;
*m = 4;             // E4002: n is used below
*n = 5;
```

**A borrowed variable cannot be assigned (E4009).** While a `&` borrow of `x`, or of a field or
element of it, is still going to be used, that part of `x` cannot be given a new value. A borrow
passed only to a call, as in `v.cmp(&best)`, ends with the call.

```rust
let r = &x;
x = 2;              // E4009: r is used below
print(*r);
```

**Only a `&mut` can be written through (E4006).** `*r = v`, `r.f = v` and `r[i] = v` need `r` to be
a `&mut`. So does a `&mut` field reached through a `&`. A `&` cannot be turned into a `&mut` either:
`&mut *r`, or calling a method that takes `&mut self` through `r`, needs `r` to be a `&mut`.
A view through a `&` only reads too. With `t : &Tensor<..>`, `let mut row = t[2]` is an error, and
so are a write to `row`, `&mut t[2]` and `t[2].scale(2.0)`. This holds for a view through a `&`
field, of `(*t)`, of a view of `t`, and of `t.reshape(..)`.

**A reference cannot outlive what it points at (E4005).** A reference to a local, or a value or
closure holding one, cannot be returned, stored through a reference, or passed to a call that could
store it. Inside a function, a variable declared outside a block cannot be given a reference to a
variable declared inside it.

A value whose `drop` reads a reference follows one more rule, because a block drops its values
in reverse order of declaration ([Dropping values](#dropping-values)). The value cannot hold a
reference to a variable that is declared after it, when the type of that variable implements
`Drop`. That variable is dropped first, and the `drop` of the value would read it afterwards:

```rust
let mut p = Peek { r : &a };   // `Peek` has a `drop` that reads `r`
let b = Vec<i64>::new();
p.r = &b;                      // E4005: `b` is dropped before `p`
```

Declare `b` before `p`.

## Views of a tensor

A row `q[i]`, a field `h.t` that holds a tensor, and a view of either are *views*: they share
their owner's memory instead of copying it. Writing `r[0]` through a row `r = q[1]` changes
`q[1][0]`, and the other way round. So a view is a borrow of its owner, exactly as `&q` is, and the
rules above apply to it.

```rust
let mut q = Tensor<f32, [2, 4]>::new();
let mut r = q[1];   // borrows q mutably, since r is `mut`
r[0] = 5.0;         // writes q[1][0]
print(q[1][0]);     // fine: r is not used again
```

- A view is made by indexing to a row (`q[1]`) or to a range of rows (`q[1..3]`), reading a
  tensor field (`h.t`), reshaping (`q.reshape([8])`), or taking a view of a view. A view chosen by an `if` or a `match` borrows
  every tensor it may come from, and a view taken through a reference (`rq[1]` with `rq = &q`)
  borrows the tensor behind the reference. A closure that uses a view keeps the view's tensor
  borrowed for as long as the closure is used.
- The ends of a range can be values that the program computes, as in `q[a..b]`. Then the view
  has `?` rows. A range with `b < a` or past the last row stops the program, unless you
  compile it with `-fno-bounds-checks`.
- An index into a reshape or a broadcast borrows all of what the view shows. After
  `let mut v = m.reshape([4, 2])`, `f(&mut v[2], &mut m[1])` is an error (E4004). For
  `w = m[0].reshape([2, 2])`, the view borrows `m[0]` only, so `m[1]` stays free.
- A view declared `mut` is a `&mut` borrow, and its owner must be `mut` (E4010). Any other view
  is a `&` borrow, so two of them can be used together. A view through a `&` reference cannot be
  declared `mut` (E4006).
- A view borrows only its own rows. While `let mut a = q[0..4]` is in use, `q[5] = 1` is fine.
  For a row that a variable gives, as `q[j]`, the checker uses what it knows about `j` at that
  point: the condition of an `if`, a `requires` clause, the range of a `for` loop, or an earlier
  `return`. So `q[j] = 1` is fine inside `if j >= 4`, and an error without the `if` (E4002). It
  knows this only for a variable that is not `mut`, and for `j + 1` only where the sum cannot
  overflow. The ends of a range work the same way. With `requires 0 <= k && k <= n`, the views
  `q[0..k]` and `q[k..n]` can both be `mut`. In CPU code they need no `requires`: the program
  stops at `q[a..b]` unless `0 <= a <= b <= rows`, so the checker knows these facts after the
  view. In a GPU kernel, or with `-fno-bounds-checks`, nothing checks the view. There, without
  the `requires`, `q[0..k]` can end before it starts, and the second view is an error (E4004).
- The owner cannot be moved (E4007), assigned (E4009) or, under a `mut` view, read (E4002) while
  the view is still going to be used. As with `&`, the borrow ends at the view's last use. A
  reference into a view, as `&v[1]`, borrows the same elements of the owner, until the last use
  of the reference.
- A view of a tensor the function owns, a local or a parameter taken by value, cannot be
  returned (E4005). A view of a tensor taken by reference (`q : &Tensor<..>`) can be returned
  as a reference: `-> &Tensor<..>` or `-> &mut Tensor<..>`, with `return &q[1]`. The result
  borrows the caller's tensor, and a write through a `&mut` result changes that tensor. A view
  of memory from a raw pointer, `tensor_view_1d(p, ..)` or `tensor_view_2d(p, ..)`, is returned
  the same way.
- A function that returns a tensor by value (`-> Tensor<..>`) cannot return a view (E4011): the
  caller would get a copy, and its writes would not reach the owner. Return a reference, or
  return a copy with `q[1].clone()`.
- A view cannot be stored where a tensor of its own is held: a variable that already exists
  (`keep = q[1]`) or a struct field (`h.t = q[1]`, `Holder { t : q[1] }`) (E4011). It would
  replace that tensor with a window onto another. Bind it to a new variable with `let` instead.
  Writing a row into another row, `p[0] = q[1]`, copies the elements and is fine.
- A view cannot be passed to a function that takes a tensor by value (E4011): the function
  would own memory that is the owner's. Pass a copy, `f(q[1].clone())`, or make the function
  take the tensor by reference, `f(&q[1])`. `t.clone()` makes a new tensor of `t`'s type with
  a copy of its elements.

**Why views are checked this strictly.** Vx frees memory automatically
([Dropping values](#dropping-values)). It frees a tensor that only holds memory after the last use
of the tensor *and of every view of it*. It drops a type with a `Drop` of its own at the end of
its block. Freeing at the last use is only safe if the checker sees every view, so
a free that comes too early is a borrow checker bug, not a rule for the programmer to remember.
The checker tells a view from an owner by where the value came from, since both have the type
`Tensor`; a separate view type (#400) may replace this later.

## Dropping values

When its owner goes away, a value is *dropped*: what it owns is released. A value that was moved
is not dropped, because its new owner drops it. Giving a variable a new value drops the old one.

- **Memory only:** a tensor is freed after its last use. The `drop` of a value that holds a
  reference to it is a use, so it is freed after that `drop`.
- **A `Drop` implementation:** a value whose type implements `Drop` waits for the end of its block,
  and values in one block are dropped in reverse order of declaration. Its `drop` runs first, then
  its fields are dropped in the order they are declared. Dropping an enum drops the payload of the
  variant it holds.

```rust
import core::ops;

struct Noisy {
    id : i32,
}

impl Drop for Noisy {
    fn drop(self : &mut Noisy) -> void {
        print(self.id);
    }
}

fn main() -> i32 {
    let a = Noisy { id : 1 };
    let b = Noisy { id : 2 };
    return 0;   // prints 2, then 1
}
```

A `match` arm that moves a part out of the matched value takes all of the value. For example,
`match t { Two::Pair(a, _) => .. }` moves all of `t` into the arm. An arm that moves nothing leaves
`t` as it is, and when that arm runs, `t` drops at the end of its block. Each arm of a `match` on a
value with no name, such as `match make() { .. }`, takes the value too. At its end, the arm drops the
names that it binds, and then the parts that it does not name, such as the `_` part. Rust keeps
the `_` part in `t` and drops it at the end of the block of `t`.

In a `let`, `_` is a name like any other. `let _ = e;` drops the value at the same point as
`let _x = e;`, and `let _ = a;` moves `a`. In Rust, `let _ = e;` drops the value at the end of the
statement, and `let _ = a;` moves nothing. The reasons are in
[the language semantics](https://github.com/vx-lang/Vx/blob/main/docs/lang/semantics.md#26-drops).

`Vec`, `Box`, `String`, `File` and the socket types implement `Drop`, so none of them is freed by
hand. `drop` cannot be called directly (E4012). To end a value's life early, `core::mem` has
`drop(x)`; `forget(x)` ends it without dropping anything, and `needs_drop<T>()` says whether
dropping a `T` does anything.

## Linear values

Some values are *linear*: they must be consumed exactly once, and the checker enforces it. Device
buffers are the motivating case. A buffer that has been handed off to an accelerator has left your
control, and reading it again is a use-after-move — reported as a compile error rather than as
corrupted data.

This is stronger than an ordinary move check. A linear value cannot be quietly dropped either,
because dropping a device allocation without releasing it is a leak the runtime cannot detect for
you.

## Boxing

Recursive types must be boxed. `Box<T>` is a heap allocation with a single owner:

```rust
import std::box;

struct Node {
    value: i32,
    next: Box<Node>,
}
```

The requirement is not an oversight — it is what lets the compiler give every nominal type a size
without solving a fixpoint across module boundaries, which in turn is what lets the frontend compile
modules in parallel with no shared state.

## Raw pointers

`*const T` and `*mut T` are raw pointers, and they opt out of all of the above. Because of that,
the operations that can go wrong with them require `unsafe`:

- dereferencing one
- indexing through one
- reading a field through one
- calling an `unsafe fn`

A function that takes a caller's raw pointer and dereferences it should be declared `unsafe fn`, so
the obligation is visible in the signature rather than buried in the body. Marking a function
`unsafe` does not allow raw pointer operations in its body. Each one still needs an `unsafe` block,
as in [Unsafe and FFI](unsafe-and-ffi.md).

```rust
unsafe fn read_first(p : *const i32) -> i32 {
    return unsafe { *p };
}

fn main() -> i32 {
    let x : i32 = 42;
    unsafe {
        return read_first(&x) - 42;
    }
}
```

Keep `unsafe` blocks small. The point of the annotation is that the region a human has to verify by
hand is written down and searchable.
