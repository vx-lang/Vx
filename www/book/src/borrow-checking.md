# Borrow checking in Vx

The borrow checker runs when Vx compiles a program. For each reference, it checks two things:

- The reference does not outlive the value that it points at.
- While the reference is in use, the program does not use the value in a way that the borrow
  forbids. A value can have any number of `&` borrows or one `&mut` borrow, never both at once.

[Ownership and borrowing](ownership.md) lists the rules and their error codes. This chapter shows
how the checker applies them. Vx has no lifetime markers such as Rust's `'a`, so most of the
chapter shows how the checker finds what a reference borrows without them.

## How the checker works

The compiler checks each function body on its own. It goes through the body in order, and it keeps
a list of the borrows that are alive:

- `&x` or `&mut x` adds a borrow of `x`, or of the field of `x` that it names. The borrow belongs
  to the variable that holds the reference.
- A copy of the reference carries the borrow to the new variable.
- A borrow ends at the last use of the variable that holds it. It does not last to the end of the
  block.
- A call ends the borrows of its arguments when it returns, unless its result can hold a reference.
  Then the variable that gets the result keeps the borrows that the result can hold.
- A read, a write or a new borrow of `x` is an error when it conflicts with a borrow of `x` that is
  alive.

A loop needs one more step, because a reference that one iteration stores can still be in use in
the next iteration. So the checker checks the body of a loop a second time, with the borrows that
the first iteration left:

```vx
let w = 10i64;
let mut r = &w;
for i in 0..3 {
  v.push(2i64);               // E4003 in the second iteration: `r` points into `v`
  total = total + *r;
  r = v.get_ref(0);
}
```

A view of a tensor is a borrow too ([Views of a tensor](ownership.md#views-of-a-tensor)), and a task
can borrow the variables of the code around it ([Tasks and channels](tasks.md)).

These rules need no markers inside one function. Rust also needs a marker there only in rare
cases. A call is different, because the check of one body needs facts about each function that the
body calls. Before it checks any body, the compiler reads every body once to find these facts.
Then it checks all bodies in parallel, and each check reads only the facts. The rest of this
chapter is about these facts.

## Lifetime markers, and what Vx uses instead

In Rust, a signature or a struct type can carry lifetime markers such as `'a`. They tell the
compiler how long a reference must stay valid, by linking it to other references. A Rust signature
uses markers to say three things. Vx writes the same signatures with no markers:

| Fact | Rust | Vx |
| --- | --- | --- |
| A result points into an argument | `fn longer<'a>(a: &'a Vec<i64>, b: &'a Vec<i64>) -> &'a Vec<i64>` | `fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64>` |
| A call stores a reference | `fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64)` | `fn keep(out : &mut Vec<&i64>, x : &i64) -> void` |
| A struct holds a reference | `struct Cursor<'a> { data: &'a Vec<i64>, pos: usize }` | `struct Cursor { data : &Vec<i64>, pos : i32 }` |

Vx gets each fact from one of three places:

1. The body of the called function. The compiler reads every body before it checks any body.
1. A [borrow clause](#a-borrow-clause-states-the-fact) in the signature, such as
   `ensures !reaches(return, *key)`. The compiler checks the clause against the body.
1. A default that assumes the worst, when neither of the other two gives the fact.

## Where a result points

`longer` returns one of its two arguments. Vx needs no marker for this:

<!-- vx-doctest: run -->

```vx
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

The compiler reads `return a;` and `return b;` in the body. So the result can point into `x` or
`y`, and both stay borrowed while `l` is in use. The last use of `l` is the first `println!`, so the
`push` after it compiles. A `push` before the last use of `l` is an error:

```vx
let l = longer(&x, &y);
x.push(4i64);                 // E4003: `l` can point into `x`
println!("longer has {}", l.len());
```

The compiler finds only the arguments that the result can point into. `pick` returns `v` on each
path, so `k` is free when the call returns:

<!-- vx-doctest: run -->

```vx
import std::vec;

// The result points into `v`, and never into `key`.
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

### A result that comes from a field

When the result comes from a field of an argument, the type of the field decides what the result
borrows:

- Through a `&` field, the result points where the field points. So it borrows what the field
  borrows, and it does not borrow the struct that holds the field.
- Through a `&mut` field, the result borrows the struct that holds the field.
- Through a raw pointer field, the result points into the struct that holds the field. So a
  reference into the buffer of a `Vec` keeps the `Vec` borrowed, and a `push` cannot move the
  buffer while the reference is in use.

`data` returns the `&` field of a `Cursor`. So `d` borrows `v`, and the program can still change
`c`:

<!-- vx-doctest: run -->

```vx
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

The same rule lets two items of one iterator be in use at the same time. `VecIter::next` returns a
reference through the `&` field that points at the vector. So each item borrows the vector, and
the iterator stays free for the next call:

<!-- vx-doctest: run -->

```vx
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

## When the body does not show it

To find these facts, the compiler reads the syntax of each body and the declared types of structs.
At that point, it does not know the types of expressions. So when a body calls a method, the
compiler cannot tell which function that call calls. It cannot follow recursion or a call through a
closure value either. In each of these cases, it assumes that the result of the function can point
into each of its arguments.

`find` returns the result of `v.get_ref(i)`, which is a method call:

```vx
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

So after `let r = find(&v, &k);`, the checker assumes that `r` can point into `k`. An assignment to
`k` while `r` is in use is E4009.

This default is safe. It can make the checker refuse a correct program. It cannot let a reference
outlive the value that it points at.

## A borrow clause states the fact

A borrow clause puts the fact in the signature, and the compiler checks the body against it:

<!-- vx-doctest: run -->

```vx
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

`!reaches(return, *key)` says two things. The result does not point into `*key`, and it does not
point into memory that a reference in `*key` points at. If the body breaks a clause, the compiler
reports E4016 at the clause. For example, `ensures !reaches(return, *v)` on `find` gives this
error:

```text
Error[E4016] at find.vx:4:13: `find` says `!reaches(return, *v)`, but the result can point into `*v`
```

`vxc --print-borrow-clauses file.vx` prints each clause that the compiler can prove for each
function of the file. For `find` without the clause, it prints this line:

```text
find: ensures !reaches(return, *key)
```

Copy the line into the signature. The compiler can prove the clause because it checks the body of
`find` with types. It checks all bodies in parallel, so a caller reads only the facts that the
compiler found before the checks started. A caller gets a proved fact only when the signature
states it.

There are three kinds of borrow clause. In the table, the memory under `*p` is `*p` itself, and the
memory behind its `&mut` fields and raw pointer fields, such as the buffer of a `Vec`.

| Clause | It says |
| --- | --- |
| `!points_into(return, *p)` | The result does not point into the memory under `*p`. It can still hold the borrows that `*p` holds. |
| `!reaches(return, *p)` | The result does not point into `*p`, or into memory that a reference in `*p` points at. |
| `!keeps(p)` | The call does not store `p`, or a reference read through `p`, in a place that outlives the call. |

`next` gives the items of a `Cursor` one at a time. It calls the method `get_ref`, so without a
clause the checker assumes that `a` borrows `c`. Then the second call is an error (E4004), because
`a` still borrows `c`. The clause `!points_into(return, *c)` says that the result does not point
into the cursor. It can still point into the vector that the cursor borrows:

<!-- vx-doctest: run -->

```vx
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

[Borrow clauses](contracts.md#borrow-clauses) in the chapter on contracts gives the exact rules.

## A call that stores a reference

A call can store a reference argument in a `&mut` argument. In Rust, the markers of
`fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64)` say that `x` can go into `out`.

Vx assumes that a call can store each reference argument in each `&mut` argument that can hold a
reference. The compiler drops this assumption for a parameter when it finds that the body does
not store that parameter. So `keep` needs no marker:

```vx
import std::vec;

fn keep(out : &mut Vec<&i64>, x : &i64) -> void {
  out.push(x);
}
```

After `keep(&mut out, &a)`, `out` holds the borrow of `a`. While `out` is in use, an assignment to
`a` is E4009. When `out` can outlive the function that owns `a`, the call is E4005:

```vx
fn fill(out : &mut Vec<&i64>) -> void {
  let a = 1i64;
  keep(out, &a);              // E4005: `a` is gone when `fill` returns
}
```

A function that only reads `x` gives the caller no such borrow. The compiler finds this in the
body. `ensures !keeps(x)` states it in the signature, for a body that the compiler cannot follow.

## A struct that holds a reference

A Vx struct can have a reference field with no marker. A value of the struct holds the borrows of
the references in it:

```vx
let c = Cursor { data : &v, pos : 0 };
v.push(6i64);                 // E4003: `c` borrows `v`
println!("{}", c.data.len());
```

A function cannot return a value that holds a reference to one of its own variables. That is E4005
too.

## A reference cannot outlive its owner

These rules end every borrow before its owner goes away:

- A function cannot return a reference to one of its own variables, or a struct or closure that
  holds one (E4005).
- A call cannot store such a reference through a `&mut` that outlives the function (E4005).
- A `tasks` block ends only after each of its tasks ends. So a task can borrow the variables of the
  code around it. [Tasks and channels](tasks.md) gives the rules.

## Why the checker needs no markers to stay safe

None of the three places where a fact comes from can make a wrong program compile:

- The compiler finds a fact in a body only where the syntax shows the path of the reference. So
  the fact is true for that body.
- The compiler checks each borrow clause against the body (E4016).
- A default assumes the worst. It can only refuse more programs.

So in safe code, the design needs no markers to stop a reference that outlives its value. At worst,
the checker refuses a correct program. Then a borrow clause or a small change to the code makes it
compile.

There are two limits to this. In `unsafe` code and at a call to C, the programmer must keep the
rules ([Unsafe and FFI](unsafe-and-ffi.md)). The checker also still has bugs. Some of them refuse a
correct program, and some let a wrong program compile. The
[issue tracker](https://github.com/vx-lang/Vx/issues) lists the known bugs.

## Where Vx refuses a program that Rust accepts

Rust markers can state three facts that Vx cannot state yet. With the markers in the code, Rust
accepts each of these programs. Vx refuses it:

| Rust can say | Vx today |
| --- | --- |
| A struct result holds two references, each with its own borrow: `struct Pair<'a, 'b> { x: &'a i64, y: &'b i64 }` | A struct value holds one set of borrows. After `let p = pick(&a, &b); let y = p.y;`, an assignment to `a` while `y` is in use is E4009. |
| Which `&mut` argument gets a reference: `fn put<'a, 'b>(a: &mut Vec<&'a i64>, b: &mut Vec<&'b i64>, x: &'a i64)` | The checker assumes that `x` can go into `a` or `b`. After `put(&mut a, &mut b, &x)`, an assignment to `x` while `b` is in use is E4009. |
| What a function value returns: `for<'a> fn(&'a Vec<i64>, &i64) -> &'a Vec<i64>` | A closure type such as `\|&Vec<i64>, &i64\| -> &Vec<i64>` has no place for a clause. So the result of a call through a closure value borrows each argument. |

In each case, end the use of the result before the change, or get each reference from a call of
its own.

Facts from a body have one more cost: an edit to the body can change them. So an edit to one
function can make a caller stop compiling. A borrow clause puts the fact in the signature. Then an
edit that breaks the fact gives E4016 at the clause, in the function that the edit changed.

## Why Vx has no lifetime markers

- **Most code needs no clause.** For example, the standard library of Vx has none.
- **Signatures are shorter.** `fn longer<'a>(a: &'a Vec<i64>, b: &'a Vec<i64>) -> &'a Vec<i64>`
  in Rust is `fn longer(a : &Vec<i64>, b : &Vec<i64>) -> &Vec<i64>` in Vx.
- **The facts suit a parallel compiler.** The compiler finds them from the syntax of each body
  before it checks any body. Then it checks all bodies in parallel, and each check only reads the
  facts. [Language rules for a parallel compiler](https://github.com/vx-lang/Vx/blob/main/docs/language_rules_for_a_parallel_compiler.md)
  lists the rules that make this possible.

The design of borrow clauses is in
[Borrow facts in contracts](https://github.com/vx-lang/Vx/blob/main/docs/discussions/borrow_facts_in_contracts.md).
