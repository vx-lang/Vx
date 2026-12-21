# Type invariants

Status: proposed, for review. Issues: #2832 and #2840. Part of #2829.

## 1. The problem

The `unsafe` code of a type often trusts a fact about its fields. `Vec<T>` trusts that `len` is at
most `capacity`, that `data` points at `capacity` elements, and that the first `len` of them hold
values. Today no code states these facts, and nothing keeps them:

- Safe code can write a field. After `v.len = 100000000`, `v.get(99999999)` reads outside the
  buffer, and the program stops with a segmentation fault (#2840).
- The raw-pointer facts cannot use the facts. A pointer read from a field gets a new base with no
  facts (limit 1 in section 11 of `raw_pointer_facts.md`). So `Vec::as_mut_ptr` states its
  `ensures` with two `assume`s.

A type invariant states such a fact once, in the type. The checker keeps it true, and each use of
the type gets it as a fact.

This gives contracts a new place. Until now, each contract of Vx is about code: `requires` and
`ensures` describe a function, and `invariant` describes a loop. A type invariant is about data. It
describes each value of the type, in each function that gets the value.

## 2. The syntax

An `invariant` clause comes inside the braces of the struct, after its last field. Each one ends
with a comma, as a field does:

```vx
struct Vec<T> {
  data : *mut T,
  len : i32,
  capacity : i32,

  invariant 0i32 <= len && len <= capacity,
  invariant valid(data, capacity as i64),
  invariant initialized(data, len as i64),
}
```

An invariant names the fields directly, as a field declaration does: `len`, not `self.len`. A
`requires` comes after the parameters, so the names that it uses are declared before it. An
invariant after the fields keeps that order. D and Eiffel also put the invariant inside the body of
the type, with bare field names (#2873).

An invariant can name the fields at any depth, as in `pair.a`. It is an expression that the prover
models, or a pointer clause: `valid`, `initialized` or `!overlaps`. It calls no function, and it
names no constant. `self` is an error in an invariant. The parser reads each field `len` as
`self.len`, so the checker sees the value of the type as `self`.

An invariant can also name an integer const parameter of the struct. Each value gets the parameter
from its type. In `struct Coeff<const B : i32> { v : i32, invariant -B < v && v < B }`, a
`Coeff<3329>` holds a number between -3329 and 3329. A generic function is checked once for each
`B` that a call uses, so a `Coeff<B + 3329>` result is proved for each of these values. The
prover uses a type argument only when it computes to a number. A name in an argument, such as `N`
in `Coeff<N + 1>`, can mean a different value in each function. So such a type gets its own
unknown `B`, named after the type, as `B of Coeff<N + 1>`.

The rules of the syntax:

- A field after an invariant is an error.
- The comma after the last invariant is optional.
- An invariant before the braces is an error. The message says to move it after the last field.

## 3. Who can write the fields

Only the module that declares the type can write its fields. A module is one `.vx` file. Code in
another module can read each field of a type with an invariant. It cannot do these things:

- write a field, at any depth, as in `v.len = 0` or `v.len += 1`
- take a `&mut` to a field, or to a place under one
- move a field out of the value
- build a value of the type with a struct literal

Each one gets a new error. Such code calls a function of the module, such as
`Vec::new` or `push`. An `unsafe` block does not lift this rule.

Code in another module can still write a whole value. `v = Vec::new()` and a swap of two `Vec`s
are legal. Each one puts a value whose invariant holds in the place of another such value.

So the invariant holds for each value of the type in code outside the module. Unsafe code can
still change a field through a raw pointer. It must keep the invariant, as it keeps each other
promise of unsafe code.

This rule does not make the invariant sound. Section 4 does that: the checker proves the invariant
at each `return` of each function that can write a field. This rule decides only where the
invariant can be false for a short time:

- Inside the module, a function can break the invariant. It must give it back before a call or a
  `return`.
- Outside the module, the invariant is never false.

**Why the module, and not the impl blocks of the type.** In C++, only the member functions and the
friends of a class can write its private fields. The class body declares each of them, so the class
body is the full list of writers. In Vx, an impl block is a separate item, and a trait impl can be
in any module. So the impl blocks of a type are a closed set only if the type also lists its
friends.

`VecIntoIter::drop` needs this access, because it sets `vec.len` to 0. Without a list of friends,
`Vec` must give a function that sets `len`, such as the `unsafe fn set_len` of Rust's `Vec`. That
function becomes part of the API of `Vec`. With the module as the boundary, `VecIntoIter` gets the
access because it is in the same file. `Vec` adds nothing to its API.

C++ needs a small boundary, because there the boundary is the only thing that keeps an invariant.
In Vx, the checker keeps it. A larger boundary gives the checker more proofs to do. It does not
make the invariant weaker.

**A struct literal outside the module.** It is an error, for two reasons. A literal writes each
field, so it needs the right to write each field. A literal also ties the code to the full list of
fields. Then a new field in a `pub` type breaks each such literal, and that is a semver break. Rust
adds `#[non_exhaustive]` to a struct to prevent this.

**Later: visibility (#489).** `visibility-and-semver-package-management.md` gives each field a read
level and a write level. Each module can read the field `pub get len`, and only the module that
declares it can write it. The rule of this section is the same as `pub get` on each field of a type
with an invariant. When Vx gets these levels, the rule becomes a rule about the write level:

- Code that can write a field of the type has the duties of section 4.
- Code that can only read the fields gets the facts of section 5.
- A field of a type with an invariant cannot have a write level wider than its module.

A type with an invariant can also make a field private. Then other modules cannot read it either.

**Later: `final` fields.** After the struct literal, no code writes a `final` field. This includes
code in the module. So `final` is the narrowest write level: `final`, then the module, `pkg`, `ws`
and `pub`. For an invariant, a `final` field has two effects:

- A clause that names only `final` fields needs a proof only at the struct literal. Section 4 asks
  for no other proof of it.
- A `final` field stops a write of the field, not a write of the whole value.
  `*r = FixedBuf::new(8)` through a `&mut` is still legal. So a call that gets a `&mut` to the value
  still ends the facts about a `final` field.

A `final` field in Java has this meaning, and Vx has no inheritance for the word to clash with. Vx
does not use `const`, because `const` already names a value known at compile time, as in
`const N : i32`. `readonly` reads like `pub get`.

In C++, a class with a `const` member has no copy assignment. So C++ also stops a write of the
whole value. `Vec` cannot use `final`, because `push` gives `data` and `capacity` new values. A
fixed buffer can:

<!-- vx-doctest: skip (proposed syntax) -->

```vx
struct FixedBuf<T> {
  final data : *mut T,
  final cap : i32,
  len : i32,

  invariant valid(data, cap as i64),
  invariant 0i32 <= len && len <= cap,
}
```

The first invariant needs a proof only where a struct literal builds a `FixedBuf`.

## 4. Inside the module

Code in the module can break the invariant for a short time, for example to change `len` and then
`capacity`. A function of the module gets the invariant and must give it back:

- **When the body starts**, the invariant holds for each value of the type that the function gets:
  a parameter, a field of a parameter at any depth, and a value behind a `&` or `&mut` parameter.
- **After a call**, the invariant holds for each value of the type that the call returns or can
  change.
- **At each `return`**, the invariant must hold for each value of the type that the function
  returns, and for each one behind a `&mut`, also a `&mut` in a field of a parameter. The checker
  proves it, or it reports a new error.
- **Before each call**, the invariant must hold for each value of the type that the call gets. The
  callee assumes it when its body starts.
- **At a struct literal** of the type, the invariant must hold for the new value.
- **At a struct literal, a tuple or an enum value** that takes a value of the type, the invariant
  must hold for that value. A `return` of the literal reads only the literal, and the prover does
  not follow a value into an enum value.

**A closure** follows the same rules, because a call of a closure gives the invariant back as a
call of a function does. At the end of its body and at each `return`, the invariant must also hold
for each captured variable that a call of the closure can change: a variable behind a captured
`&mut`, and a variable that the body changes.

**Which clauses, and without a solver.** The prover proves the clauses that it models, such as
`0 <= len && len <= capacity`. A pointer clause, such as `valid(data, capacity)`, stays trusted
until step 3 of section 9 gives the prover facts about the pointer in a field. `vxc --audit` lists
each trusted clause, and counts the ones of `core` and `std`, as it does for their trusted code. The
proofs need a solver. When no solver can start, the compiler does not prove invariants, and it gives
one warning for each compile. The warning names each type whose invariant it did not prove.

**The invariants of `core` and `std`.** The compiler proves them only with
`vxc --prove-library-invariants`. A program checks each function of the library that it calls, so
by default each program that uses `Vec` would prove the invariant of `Vec` again.

A value behind a `&` parameter cannot change, so the function proves nothing for it at a `return`.
A `SharedCell` field is the exception, and a type with such a field cannot have an invariant in v1.

In `VecIntoIter::drop`, the body takes the elements out of `self.vec` and breaks its invariant
`initialized(data, len)`. Then it sets `self.vec.len` to 0, and the invariant holds
again at the `return`.

**A helper that gets a broken value.** A function of the module can state the clause
`without invariant`. Then the rules of this section change for it and for its callers:

- When its body starts, it does not assume the invariant. At a `return`, it does not give it back.
- Before a call to it, the caller proves nothing about the invariant.
- After a call to it, the caller does not get the invariant for the values that the call can
  change. The caller must still give the invariant back at its own `return`.

Only code in the module can call such a function, so code outside the module never sees a broken
value. A call from another module gets an error (`E8020`), also when the function is `pub` or
`pkg`.

A caller learns the invariant again from the `ensures` of the helper, once the prover gives a
caller the `ensures` about a `&mut` argument (#3829).

## 5. Facts from an invariant

Outside the module, the invariant holds at each read of a field. Inside the module, it holds
where section 4 says, until code writes a field. At each read of a field of a value whose
invariant holds, the checker adds the invariant as facts. Each field `len` becomes the field of
that value, as in `v.len`:

- The prover gets each invariant that it models, such as `v.len <= v.capacity`. A read of
  `v.len` through `v.len()` reads no field in the code, only in an `ensures`. So the prover gets
  these facts where section 4 gives them inside the module: when a body starts, for the result of
  a call, and after a call that can change a value. Outside the module the checker proves nothing.
- For a pointer clause about the field that the code reads, the tracker gives the new base of the
  pointer the facts of the clause. After `let p = v.data;`, `p` has
  `Valid(b, 0, v.capacity as i64)` and `Init(b, 0, v.len as i64)`.

These facts follow the rules of `raw_pointer_facts.md`:

- The base has other memory (section 3), so an event that can free memory ends its facts
  (section 5). Another read of `v.data` gets them again, while the invariant holds.
- A call that can change `v` ends each fact that names `v.len` or `v.capacity` (section 3).

So `as_mut_ptr` proves its `ensures` with no `assume`. Outside the module, safe code that reads
`v.data` gets facts too.

## 6. Generic types and traits

- The invariant of `Vec<T>` holds for each `T`. A generic function outside the module gets the
  facts of a `Vec<T>`.
- An impl of a trait for the type belongs to the module that holds the impl. An impl in the
  module of the type can write its fields. An impl in another module cannot.
- A value reached through a raw pointer, such as `*mut Vec<T>`, gets no facts. A read through a raw
  pointer is `unsafe`, and the pointer can point at memory that holds no value.

## 7. The parallel compiler

| Rule | This design |
| --- | --- |
| A signature is the whole contract | The invariant is part of the declaration of the type, so it is frozen with the type. |
| A body declares nothing global | A body check reads the invariant. The rule of section 3 needs only the module of the type and the module of the body. |

## 8. Open questions

1. A type with a `SharedCell` field cannot have an invariant in v1.
1. A write level wider than the module, such as `pkg`, for a field of a type with an invariant. It
   is sound, because each function that writes a field must give the invariant back. But then the
   invariant can be false in more than one file.
1. An invariant about memory behind a pointer. `initialized(data, len)` is a fact about
   the buffer, not about a field, so the rule of section 3 does not keep it. It holds because safe
   code cannot write through a `*mut T`, and unsafe code must keep the invariant. This is enough
   while one value owns the buffer. It is not enough for a type whose invariant uses the invariant
   of a value behind a pointer. Spec# (owners and `expose`) and Dafny (`Repr` sets) solve that case
   with the ownership of memory. A later version of Vx can do the same. This note uses "own" only
   in this sense, as `drop_semantics.md` does.

## 9. The work, in order

1. The syntax, and the rule of section 3. Then `Vec` states its invariant, and that fixes #2840.
   The contracts page of the book gets a section on type invariants.
1. The proofs of section 4, and the clause `without invariant`.
1. The facts of section 5: first the prover's facts, then the pointer facts. Remove the `assume`s of
   `Vec::as_mut_ptr`.
1. The invariants of `VecIter`, `VecIterMut` and `VecIntoIter`.
