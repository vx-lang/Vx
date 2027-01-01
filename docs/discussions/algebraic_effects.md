# Algebraic effects

Status: proposed, for review. Issue: #5468.

An *algebraic effect* is an operation that code calls and a *handler* outside the code carries out.
The handler can give a value back, end the handled code, or keep the rest of the handled code (its
*continuation*) and continue it later. Exceptions, generators, `async` and dependency injection are
special cases. Koka, OCaml 5 and Effekt have effect handlers.

Vx has no effect handlers. This note asks which parts of them Vx needs, and in which form. The
short answer:

- Two of the four kinds of handler exist in Vx already, as parameters and as `Result` (sections 2
  and 3).
- The third kind, a handler that continues the code later, is new. Vx can get it as a library
  type, `Coroutine`, on the task stacks of the runtime (section 4).
- The fourth kind continues the code more than once. It does not fit ownership (section 5).

No part needs new syntax.

## 1. Four kinds of handler

| Kind | The handler | Used for | In Vx |
|---|---|---|---|
| A | gives a value back at once | logging, a clock, random numbers, a mock file system in a test | a parameter (section 2) |
| B | ends the handled code | exceptions, an early exit | `Result` and `?` (section 3) |
| C | keeps the continuation, and continues it later at most once | generators, coroutines, a parser that asks for more input | proposed: `Coroutine` (section 4) |
| D | continues the continuation more than once | backtracking, search | not proposed (section 5) |

Two rules of Vx decide the form of each kind:

- **A signature is the whole contract**
  ([language_rules_for_a_parallel_compiler.md](../language_rules_for_a_parallel_compiler.md)). So
  nothing about effects can come from a function body.
- **Vx has no unwinding** ([errors.md](../../www/book/src/errors.md#a-panic-does-not-unwind), and
  T6 in [waiting_tasks_channels_and_task_errors.md](waiting_tasks_channels_and_task_errors.md)).
  Each frame leaves by a normal return. So a handler cannot jump over the frames between it and
  the operation.

## 2. Kind A: the handler is a parameter

Koka and OCaml use the nearest handler on the call stack. Koka writes the effect in the type of each
function, so a higher-order function such as `map` needs an effect variable. Effekt passes the
handler to the code as a parameter, a *capability* (Brachthäuser, Schuster and Ostermann, "Effects
as Capabilities", OOPSLA 2020). Vx can work as Effekt does, with no new feature. The handler is a
type that implements a trait, and a function that logs takes the logger:

<!-- vx-doctest: run -->

```vx
trait Log {
  fn log(self : &mut Self, value : i64) -> void;
}

struct Total {
  sum : i64,
}

impl Log for Total {
  fn log(self : &mut Total, value : i64) -> void {
    self.sum = self.sum + value;
    return;
  }
}

fn double<L : Log>(log : &mut L, n : i64) -> i64 {
  log.log(n);
  return n * 2;
}

fn apply_twice(f : |i64| -> i64, n : i64) -> i64 {
  return f(f(n));
}

fn main() -> i32 {
  let mut t = Total { sum : 0 };
  let a = double(&mut t, 3);
  let b = apply_twice(|x : i64| -> i64 { return double(&mut t, x); }, 1);
  println!("{} {} {}", a, b, t.sum);
  return 0;
}
```

```text
6 4 6
```

A test passes another `impl Log`. Each operation is a normal call, so it costs no more than a call.

`apply_twice` does not name `Log`, but the closure that it calls reaches the logger. The closure
borrows `t` as `&mut`, by the rules of [closures.md](../../www/book/src/closures.md). So
`apply_twice` needs no effect variable in its signature. A borrow cannot outlive its value, so the
handler cannot outlive its scope.

[capability_types.md](capability_types.md) uses the same form for rights, such as `&Files` and
`&Network`.

## 3. Kind B: ending the handled code is a `Result`

To end the handled code, each frame between the operation and the handler must leave. In Vx each
frame leaves by a normal return, so each frame must check after the call. Today the program writes
this check as `?` (F2).

The compiler could add the check instead. Then it must know which calls can end the handled code.
A closure that captures the handler can end it from inside `apply_twice`. So the compiler needs a
check after each call to a closure, in each function, also on the paths that never end early.
Unwinding avoids that cost, but Vx has no unwinding.

So kind B stays `Result` and `?`. A higher-order function that must stop early takes a closure that
returns a `Result`, as Rust's `try_fold` does. This is the cost of the design: some library
functions need a second form.

## 4. Kind C: `Coroutine`

A coroutine runs a closure on a stack of its own. The closure gives values to the code that resumes
it, one at a time. `yield` switches to the stack of that code, and `resume` switches back. This is
an asymmetric stackful coroutine, as in Lua.

<!-- vx-doctest: skip (a sketch: `Coroutine`, `Yield`, `Step` and `Cancelled` do not exist yet) -->

```vx
fn main() -> i32 {
  let mut co = Coroutine<i64, void, void>::new(
    |out : &Yield<i64, void>| -> Result<void, Cancelled> {
      for i in 0..4 {
        out.yield(i * i)?;
      }
      return Ok(());
    },
  );
  let mut sum = 0;
  loop {
    match co.resume(()) {
      Step::Yielded(x) => { sum = sum + x; }
      Step::Done(_) => { break; }
    }
  }
  println!("{}", sum);
  return 0;
}
```

It prints `14`. `Coroutine<Y, In, R>` yields values of type `Y`, and its closure returns
`Result<R, Cancelled>`. `resume(x)` gives `x : In` to the `yield` that waits, so `yield` returns
`Result<In, Cancelled>`. A parser that asks for more input uses `In`. A handler with several
operations yields an enum, and the code that resumes the coroutine matches on it.

- **C1. A stack from the pool.** `new` takes a stack from the pool in
  `stdlib/rust_core/src/ffi/stack.rs`, with its guard page and its shadow stack (W3). `yield` and
  `resume` are each one call of `switch`. The pool does not need the shared runtime, so both
  runtimes can use it.
- **C2. At most once.** `resume` continues the closure from its last `yield`. The continuation is
  inside the `Coroutine`, which moves and has no `Copy` or `Clone`. So the program cannot continue
  one continuation twice.
- **C3. Cancel.** A drop of a coroutine that did not finish resumes it once more, and that `yield`
  returns `Err(Cancelled)`. The closure leaves by `?`, each frame by a normal return, and the drops
  of each frame run. Each later `yield` returns `Err(Cancelled)` at once, as a wait does in a
  cancelled task (F4). The drop returns when the closure returns.
- **C4. Borrows.** The closure follows the rules of closures: its borrows last until the last use of
  the coroutine. While the closure borrows `sum` as `&mut`, the code that resumes it cannot read
  `sum` (E4002). This needs the checker to keep the borrows of a closure that a struct holds. Step 5
  checks that it does.
- **C5. One task.** A coroutine stays in the task that made it. Its frames can hold values that are
  not `Send`, and only the bodies of those frames show it. Rust's `async fn` has this problem:
  whether a future is `Send` comes from its body. So `Coroutine` is not `Send` and not `Sync`. In
  the shared runtime a task can move to another OS thread when it parks (W9). Its coroutines move
  with it, as its own stack does.
- **C6. Foreign frames.** A `yield` with a foreign frame between it and its `resume` stops the
  program with a message. Foreign code can keep state of its OS thread (W9). OCaml 5 does not let
  an effect cross a C frame either.
- **C7. Host only.** A device body cannot make or resume a coroutine, as it cannot call a host wait
  (F8). A GPU thread has no stack that the runtime can switch.
- **C8. Waits inside.** A wait inside a coroutine parks the task as usual. In the shared runtime the
  stack that parks is then the stack of the coroutine, so the runtime must save the current stack,
  not the stack of the task.

**Cost.** A live coroutine holds one stack from the pool. It costs address space and the pages that
it touches. The limits of W3 apply: with the Linux defaults, about 30,000 stacks can exist at once.
Each value costs two switches.

## 5. Kind D: not proposed

To continue a continuation twice, the runtime must copy its stack. The copy duplicates each value
that the frames own, so a drop frees a buffer twice. It duplicates each `&mut`, so two writers
exist. A pointer into the stack still points into the first copy, because a Vx stack never moves
(W3). Koka allows it, because its values are reference counted and no pointer points into a stack.
OCaml 5 allows only one-shot continuations. A Vx program that searches keeps its choices in a
`Vec`.

## 6. The `effects(...)` clause of types.md

Section 5 of [types.md](../lang/types.md) plans an `effects(...)` clause for data movement. As
written, a caller must repeat the clause or handle the effect, so the clause spreads to the
callers. W5 keeps such marks out of Vx, for the same reason that Vx has no `async`. With this design the
clause becomes a capability parameter, for example `&Transfers`, or it goes away (question 5).

## 7. The parallel compiler

| Rule | This design |
| --- | --- |
| A signature is the whole contract | A handler is a parameter (A). An early end is in the return type (B). A coroutine type names what it yields, takes and returns (C). `Coroutine` is never `Send`, so no body decides whether it can move. |
| Every layout is known at the freeze | `Coroutine<Y, In, R>` is a library struct that points at its stack. The frames live on that stack, so the size of the struct does not come from a body. A Rust future gets its size from its body. |
| A generic closes at its definition | `Coroutine` is an ordinary generic struct. |
| A body declares nothing global | `Coroutine::new` is a call. |
| No implicit conversions | `?` does not convert `Cancelled` (F2). |

## 8. Other languages

- **Koka**: effect types with rows, the nearest handler, and multi-shot continuations. It compiles
  handlers by evidence passing (Xie and Leijen, ICFP 2021).
- **OCaml 5**: effects with no types, and one-shot continuations on fibers. The Vx runtime is
  closest to it.
- **Effekt**: handlers as capabilities, in lexical scope. The typing of this design is closest to
  it.
- **WebAssembly stack switching** (WasmFX): typed one-shot continuations as instructions.
- **Lua**: asymmetric stackful coroutines, as `Coroutine` here.
- **Rust and C++20**: stackless coroutines. Each function between a `yield` and its `resume` must be
  a coroutine too. Vx rejected this form when it rejected `async` (W1).

## 9. Open questions

1. **Syntax.** `Coroutine` as a library type with no new syntax (recommended), or `effect`,
   `handle` and `resume` as syntax over it later, as Koka writes them.
1. **Where `Coroutine` goes.** `core` or `std`. It needs the stack pool of the runtime.
1. **Cancel.** Each `yield` after a cancel returns `Err(Cancelled)` at once (recommended, as F4), or
   a second `yield` after a cancel stops the program.
1. **Foreign frames.** A `yield` over a foreign frame stops the program (recommended), or the
   coroutine keeps its task on its OS thread.
1. **The `effects(...)` clause of types.md.** Rewrite it as a capability, or remove it.
1. **Kind B.** Keep `Result` and `?` (recommended), or let the compiler add a check after each call
   to a closure.
1. **Kind D.** No multi-shot continuations (recommended), or a design for them later.

## 10. Steps

1. Decide the open questions.
1. The book: a section that shows kinds A and B with the tools of today. Its example is a test.
1. The runtime: start, resume, yield and drop of a coroutine on the stack pool, on x86-64, arm64
   and riscv64, with shadow stacks. Tests under QEMU.
1. The library: `Coroutine`, `Yield` and `Step`, with a drop that cancels. A test with both code
   generators, and a test that the drops of a cancelled coroutine run.
1. The checker: `Coroutine` is not `Send` or `Sync`, and a device body cannot use it. A borrow of the
   closure lasts until the last use of the coroutine.
1. The shared runtime: a wait inside a coroutine, and a `tasks` block inside a coroutine.
