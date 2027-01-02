# Visibility

This document says which code can name an item of a Vx program, and what that means for the
object file and for the version of a library. The design comes from the discussion
[Visibility in Rust and problems associated with it](https://github.com/vx-lang/Vx/discussions/1849)
and the post
[Visibility is a versioning decision](https://hiraditya.github.io/posts/visibility-is-a-versioning-decision/).
Section 8 lists the steps that build it, in order.

## 1. The four levels

Each level opens one boundary more than the level before it.

| Level | Written | Code that can name the item |
| --------- | ------------ | ----------------------------------------------- |
| private | `fn f()` | The file that declares it. A file is a module. |
| package | `pkg fn f()` | Each file of the package of that file. |
| workspace | `ws fn f()` | Each package of the workspace group of that package. |
| public | `pub fn f()` | Any file. This is the API that the package exports. |

The levels have an order: private < `pkg` < `ws` < `pub`. Section 6 uses this order.

Rust has `pub(crate)`, `pub(super)` and `pub(in path)`. Vx has none of them. `pkg` is the level of
`pub(crate)`. A Vx module is one file and has no parent module, so `pub(super)` has no meaning.

## 2. Packages and workspace groups

A package is one of these:

- `core` or `std`.
- Another library under `stdlib/`, such as `graph` for `import graph::traversal`.
- A package that `vxc --package NAME=DIR` gives.
- The program: the files that `vxc` compiles, and the files that they import from beside them.

The compiler finds the package of a module from the folder that holds its file, whatever import
path reads the file. When two package folders hold the file, the inner folder gives the package.
A file that `vxc` compiles is in the program. The compiler knows the package before it reads any
function body.

A workspace group is a set of packages that a manifest declares, and that always release
together. Vx has no manifest yet, so `ws` waits for it (section 8).

## 3. Where a level can be written

- A function, an associated function, a method of an inherent `impl`, and a function in an
  `extern` block can have each of the four levels. So `std::libc` writes
  `pub fn malloc(size : usize) -> *mut i8;`.
- A method of a trait, and a method of a trait impl, have no level of their own. They have the
  level of the trait. Otherwise an implementor and a caller could disagree about what the trait
  contains.
- A trait impl can be `pkg`: `pkg impl Debug for Plan` (section 7). An impl with no level has the
  level of its trait. An inherent impl takes no level. Nor does an impl of a trait that the
  compiler uses by itself, such as `Drop`, `Copy` or `Iterator`.
- `main` has no level. The runtime calls it, and a program cannot (E5004).
- A struct, an enum, a trait and a constant have a level too: `pub struct Point`,
  `pkg const LIMIT : i64 = 8;`. With no level, each is private to its file.
- The level comes first: `pub unsafe fn`, `pkg extern fn`. The parser refuses `unsafe pub fn`.
- A `pub { }` or `pkg { }` block gives its level to each item in it. The block can be at the top
  of a file, where it holds functions, structs, enums, traits and constants. It can also be in an
  inherent `impl`, where it holds methods. An item in the block cannot write a level of its own,
  and blocks do not nest. C++20 has the same form in `export { }`.

```rust
pub {
  struct Square {
    side : i64,
  }

  fn area(s : &Square) -> i64 {
    return s.side * s.side;
  }

  fn perimeter(s : &Square) -> i64 {
    return 4 * s.side;
  }
}
```

- An `impl`, and a field of a struct, have no level yet (section 7).

## 4. The rules

1. A name of an item must be in code that the level of the item reaches. The item can be a
   function that the code calls or uses as a value, a type, a trait or a constant. Otherwise the
   name is the error E5005, which names the item and its file.
1. The body of a generic function belongs to the file that declares it, in each copy that the
   compiler makes for a type. So a `pub` generic function can call the private functions of its
   file, wherever a program uses it.
1. A name that a macro definition writes has the privileges of the file that defines the macro. A
   name that the caller gives the macro as an argument has the privileges of the caller. So `std`
   can write a macro that calls a `pkg` function of `std`. A caller cannot use the macro to reach
   a function that its own code cannot reach. Code that an MLIR dialect generates follows the same
   rule.
1. A call that the compiler makes, such as `drop`, or `Iterator::next` for a `for` loop, is not
   text of the program. It gets no check.
1. A `pub` item must be reachable from outside its package. Today each module of a package can be
   imported, so each `pub` item is reachable. If Vx gets a module that only its own package can
   import, a `pub` item in it is an error.
1. A signature names only types and traits that are at least as visible as the signature. A
   `pkg` type cannot be in the signature of a `pub` function (E5006). A method of a type is no
   more visible than the type, so a `pub fn` of a private struct can name the private types of
   its file. The signatures are those of functions, methods, traits and constants, and the
   payloads of an enum. The type of a field counts at the level to read the field, and a field is
   no more visible than its struct. An opaque return type, such as `-> impl Trait`, is the
   exception.
1. Visibility is separate from placement. A `pkg` kernel can start from the host, as a `pub`
   kernel can.

The check of a call reads the level and the file of the callee, and the packages of the two
files. Each of these comes from a declaration or an import path, so no global fact depends on a
function body
([language_rules_for_a_parallel_compiler.md](../language_rules_for_a_parallel_compiler.md)).

## 5. Visibility and the object file

The level of an item sets the most that its symbol can be exported. The kind of output can only
narrow it. A package can be built as an object file, a static library, a shared library or an
executable, and the level of an item is the same in each.

| Level | Object file or static library | Shared library | Executable |
| ------------ | ----------------------------- | ------------------------------------ | -------------- |
| private | internal linkage | internal linkage | internal linkage |
| `pkg` | hidden | hidden | hidden |
| `ws` | hidden | exported, with a private version tag | not exported |
| `pub` | hidden | exported, with a public version | not exported |
| `extern fn` | exported | exported | exported |

- `extern fn` is the entry point for C. Each kind of output exports it under its C name
  ([abi.md](abi.md), section 4). Its level says only which Vx files can call it, so a function that C and
  other Vx files call is a `pub extern fn`.
- Each kind of output exports the entry point of a kernel to the dispatch runtime, as for an
  `extern fn`.
- A `ws` symbol of a shared library has the version tag `VX_<group>_<fingerprint>_PRIVATE`. The
  fingerprint is a hash of the sources and the compiler of the group build. So a library built
  against another group build fails to load, with a symbol that the loader cannot find. Without
  the fingerprint, it could run with an ABI that does not match. Packages that deploy on their own
  must talk through `pub`.
- A `pub` symbol of a shared library needs a stable Vx ABI: the names of symbols, the calling
  convention, and generic functions that each caller copies for its types. `pkg` and `ws` need
  none of this.

Today Vx builds executables and object files, and it links Vx code statically. So today the
compiler exports only `extern fn`, `main` and the entry points of kernels. A private function has
internal linkage, and each other function is `hidden` and `dso_local`. Each object has its own
copy of the functions of `core` and `std` that it uses, so these have internal linkage too.
Shared libraries that export `pub` come later (section 8).

## 6. Visibility and versions

A release of a library must raise its version by the most that any change in it needs. The
level of the item that a change touches sets what the change needs.

- The obligations have an order: none < patch < minor < major.
- `b(kind, level)` is the obligation of one change of the given kind to an item of the given
  level. It only grows as the level grows. A change to a private item needs no new version. The
  same change to a `pub` item can need a major one.
- The bump of a release is the largest `b` of its changes:
  `bump(release) = max { b(kind(c), level(c)) | c in diff(old, new) }`.
- A change can keep the source of a caller working and still break the ABI. For example, a new
  private field changes the layout of a `pub` struct. So there are two functions: `b_src` for a
  caller that compiles again, and `b_abi` for a binary that does not.
- With separate levels to read and to write a field (section 7), and with sealed traits, the
  levels are a partial order, not a line. `b` must still only grow along it.

`src/api_diff.rs` compares the `.vxlib` files of two versions and reports patch, minor or major
(#2251). The interface file keeps the level of each function, method, struct, enum, trait and
constant, and the levels to read and to change each field. A method of a trait impl gets the lower
level of its trait and its impl. A program that links the library through it can call or name only
the `pub` ones (E5005), and use a field only as its `pub` levels allow (E5007). So the comparison
counts only those. An item that loses `pub` needs a major release, and so does a field that other
packages can no longer read or change. The file holds the value of a `pub` constant only, and a
program uses that value in place of the name. A program cannot use a trait of the library yet (#293),
but the comparison counts the methods of a `pub` trait, and whether it is sealed.

## 7. Levels for other items

**Fields** get one level to read and one to change. A field with no level is private to its file.
`pub` or `pkg` gives a field one level for both. The level to change is never more than the level
to read. Any file can read `len` below, and only this file can change it. Any file can read
`cursor`, and each file of the package can change it.

```rust
struct Stream {
  pub get len : u64,
  pub get pkg set cursor : u64,
  pkg buf : *mut u8,
}
```

An assignment, a `&mut`, and a call of a method that takes `&mut self` each change a field. A
struct literal sets each field, so only code that can change each field can build a value with
one. A move out of a field reads it. The error is E5007. The type of a field names only types that
are at least as visible as the field (rule 6). A program that links a library through its `.vxlib`
file is another package. So it can read a field of the library only when the level to read is
`pub`, and change it only when the level to change is `pub`. Code that cannot name a struct gets
E5005 for its name, and no error for its fields.

The other items:

- **Traits** can be `sealed`. Any file can use a `pub sealed trait`, but only its own package can
  implement it (E5008). So the package knows each impl, and it can add a method to the trait
  without breaking other packages. `sealed` needs `pub`, because a file that cannot name a trait
  cannot implement it either. An impl that a macro writes belongs to the file that calls the
  macro. So a macro of the package cannot implement the trait in another package. The `.vxlib`
  file does not hold traits yet, so it does not keep `sealed` either.

  ```rust
  pub sealed trait Shape {
    fn sides(self : &Self) -> i64;
  }
  ```

- **Impls** can be `pkg`. Only the package of a `pkg impl Debug for Plan` can use the impl. A call
  of a method of the impl uses it, and so does an operator that the impl gives. A call of a
  generic function with the bound `T : Debug` uses it when `T` is `Plan`. So does a call of a
  method that `impl<T : Debug> Debug for Option<T>` gives for `Option<Plan>`. The error is E5009.
  The impl still holds its place for coherence in the whole program, so no other package can write
  a second one.

  The checker checks the body of a generic function once for each type that the function gets.
  There, a use of an impl for a type argument gets no check, because the call that chose the type
  checked the bounds. A body can also call a method that no bound gives. So today another package
  can still use a `pkg impl` through such a body (#5462).

- **Capability types** need only a private field, and no `invariant true`. Code that cannot change
  each field of a struct cannot make a value of it: not with a struct literal, and not with an
  `mlir!` block, even in `unsafe` (E5007). A `safe` extern function cannot return or change such a
  value either, unless its own file can change each field (E8015). Nor can it return a function
  that returns one, or take a function that C code calls with one. A capability with no data holds
  a private `PhantomData`, as `Files` of `std::fs` does:

  ```rust
  import core::marker;

  pub struct Files {
    private : PhantomData<Files>,
  }
  ```

  Here `private` is the name of the field, not a keyword. No keyword writes the private level: a
  field with no level has it.

## 8. Steps

1. A function with no level is private to its file, `pub` makes it public, and `extern fn`
   exports it to C (#3895, #3896, #3901). The error is E5005.
1. `pkg fn`.
1. The helpers of `std::sync` in #3884 become private or `pkg`. So they stay safe functions.
1. Macros get the privileges of the file that defines them (rule 3).
1. The interface file keeps the level of each item (#3900). The API diff then uses it (#2251).
1. Private functions get internal linkage.
1. Types, constants, fields, traits and impls get levels, with rule 6 of section 4. Structs,
   enums, traits and constants come first. Fields, sealed traits and impls follow.
1. A manifest declares workspace groups. `ws` and its fingerprint follow.
1. A shared library built from Vx exports its `pub` symbols, with version tags.

## 9. Open questions

1. An `impl` that a macro writes belongs to the file that calls the macro (#3754). So a macro
   cannot write an impl of a type with an invariant outside the file of the type (E3066). Must a
   macro in the file of the type be able to? Rule 3 suggests yes.
1. The identifier of a function keeps no level, as it keeps no `unsafe` (#489). Must two functions
   that differ only in level have two identifiers?
