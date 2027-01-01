# Tasks and channels

A Vx program can do several things at the same time on the CPU. It starts each one as a task. This
chapter shows how to start tasks, how they share data, and how they send values to each other.
[What Vx guarantees about concurrency](guarantees.md) lists what you can rely on when tasks run at
the same time, and how we check each promise.

Each program in this chapter is also a test of the compiler. You can find it under
`tests/backend/pass/` with the name that its section gives.

## A `tasks` block and `spawn`

A `tasks` block holds tasks. `spawn { .. }` starts a task, and the task runs on a thread of its
own. The block ends only after each of its tasks ends. So a task can borrow the locals of the
code around it: the locals live longer than the task.

`spawn` gives a handle to the task. `join()` waits for the task and gives the value of its last
expression. A `return` in the task ends the task early, and its value is then the value of the
task. The value of the block is the value of its last expression too.

A task can give a reference to a variable from outside it, with its last value or with a `return`.
That variable stays borrowed while the value of the `join()` is in use. A reference to a variable
of the task gets the error E4005, because that variable is gone once the task ends.

This program adds the numbers 1 to 100 with two tasks. Each task borrows the vector `v` from `main`
and adds one half of it (`book_tasks_split_the_work.vx`):

```rust
{{#include ../../../tests/backend/pass/book_tasks_split_the_work.vx:program}}
```

It prints `total 5050`.

A task must not outlive its block, so the compiler checks two rules:

- A `spawn` outside a `tasks` block gets the error E3056. A `spawn` in a closure, or directly in
  another task, is outside the block too. Give the inner tasks a `tasks` block of their own.
- The only use of a task handle is `h.join()`. A program cannot return a handle, store it, or pass
  it to a function (E3057).

## A task that fails

A task fails when its value is the `Err` of a `Result`. Then its `join()` leaves the block, and that
`Err` is the value of the block. A `join()` of a task that did not fail gives the value inside the
`Ok`. So the code of the block works with plain values, and the block gives the first failure
(`book_tasks_join_a_failure.vx`). A `?` in a task ends the task with the `Err`:

```rust
{{#include ../../../tests/backend/pass/book_tasks_join_a_failure.vx:program}}
```

It prints:

```text
read 1 and 2: Ok 30
read 1 and 4: Err 4
```

The block must join each task that can fail, in a statement of its own that always runs. Otherwise
the compiler gives the error E3060. A task that fails also cancels the other tasks of its block, so
that they do not wait for nothing. The section on channels below says what a cancel does.

## What a task can take

A task can take a value from the code around it in two ways:

- It moves the value. Then the type of the value must be `Send`.
- It borrows the value, while the code around it can use the value too. Then the type must be
  `Sync`, because two threads can read it at the same time.

The compiler finds both traits from the fields of a type. A number, a `bool` and a struct of them
are `Send` and `Sync`. A raw pointer is neither, so a type with a raw pointer field must say what
it allows with `unsafe impl`. The library does this for `Vec<T>`, the atomics and the types below.

For example, two tasks cannot borrow one `Receiver` of a channel, because two `recv` calls at the
same time would take the same value. The compiler says:

```text
Error[E3055]: the task reads 'rx', which the code around the task can read at the same time, so
its type 'Receiver<i64>' must be `Sync`: field 'words' of 'Receiver<i64>' has type
'*mut AtomicI64', and '*mut AtomicI64' is a raw pointer, which is not `Sync`
```

The rule depends only on the types, never on the body of a function. So the compiler can check each
function on its own, and in parallel.

### One field of a struct

A task holds the whole variable that it uses, also when it uses only one field. So until the join
of a task that uses `s.v`:

- If the task writes `s.v`, the code after the `spawn` cannot read, write or move any field of `s`
  (E4002, E4004).
- If the task reads or moves `s.v`, the code after the `spawn` cannot write or move any field of
  `s` (E4003, E4007). After a move, `s.v` has no value outside the task (E4001).
- If the code moved `s.v` before the `spawn`, `s.v` has no value in the task (E4001).

To give a task only one field, borrow the field before the `tasks` block, and use the reference in
the task. Then the other fields stay free:

<!-- vx-doctest: run -->

```rust
import std::vec;

struct Numbers {
  evens : Vec<i64>,
  odds : Vec<i64>,
}

fn main() -> i32 {
  let mut n = Numbers {
    evens : Vec<i64>::new(), odds : Vec<i64>::new()
  };
  n.odds.push(1);
  n.odds.push(3);
  let evens = &mut n.evens;
  tasks {
    let h = spawn {
      evens.push(2);
      evens.push(4);
      evens.push(6);
    };
    let odds = n.odds;
    println!("odds {}", odds.len());
    h.join();
  };
  println!("evens {}", n.evens.len());
  return 0;
}
```

It prints:

```text
odds 2
evens 3
```

Rust captures only the fields that a closure uses. So in Rust, a thread of `std::thread::scope`
that pushes to `n.evens` leaves `n.odds` free, with no reference first.

## Atomics that tasks share

An atomic is a number that many tasks can change at the same time, from `core::sync::atomic`. Each
task here borrows the same counter and adds 1 to it 10000 times (`book_tasks_share_an_atomic.vx`):

```rust
{{#include ../../../tests/backend/pass/book_tasks_share_an_atomic.vx:program}}
```

It prints `count 40000`. A plain `i64` in place of the atomic does not compile: a task cannot
write a value that another task can read at the same time.

The element atomics of `core::sync::atomic`, such as `atomic_fetch_add_i32(&t, i, 1, ordering)`,
change one element of a tensor `t` through a `&`. A task that uses `t` only in such operations
changes `t`. Until its join, other tasks and the code after the `spawn` may use `t` only in
atomic operations too. A plain read of `t`, such as `t[0]` or a call that reads `t`, is an error
(E4002, E4003 or E4004).

A task sees only the signature of a function that it calls. So a function that changes a `&`
tensor parameter with an atomic operation says so, with `ensures atomic(t)` (E8021). Such a
function may use `t` only in atomic operations, and may ask for its size with `t.len()`.

### Memory orders

Each operation on an atomic takes an `AtomicOrdering`: `Relaxed`, `Release`, `Acquire`, `AcqRel`
or `SeqCst`. They mean what they mean in Rust and C++. The counter above uses `Relaxed`, because
only the count matters. To pass other data from one task to another, write it, and then store a
flag with `Release`. The task that reads the flag with `Acquire` then sees the data
(`book_release_and_acquire.vx`):

```rust
{{#include ../../../tests/backend/pass/book_release_and_acquire.vx:program}}
```

It prints `data 42`.

One difference from Rust: Vx compiles each `Relaxed` read as an `Acquire` read. This rules out
values "out of thin air", which C++ and Rust allow on AArch64 and on GPUs. On x86 it costs
nothing. Do not rely on it for order: ask for `Acquire` where you need it.
`-fweak-relaxed-atomics` keeps `Relaxed` reads relaxed. Use it with `--sanitize=thread` to check
that a program does not depend on the stronger read. The full rules are in
[the semantics of Vx](https://github.com/vx-lang/Vx/blob/main/docs/lang/semantics.md#25-atomic-orders).

## Channels

A channel moves values from tasks that send to one task that receives. `channel<T>(n)` makes a
channel with room for `n` values, and gives a `Sender<T>` and a `Receiver<T>`:

- `send(v)` puts `v` in the channel. It waits while the channel is full.
- `recv()` takes the next value. It waits while the channel is empty. It gives `Closed` when the
  program dropped each `Sender` and the channel holds no value.
- Clone the `Sender` to send from many tasks. A channel has one `Receiver`.

The values of one sender arrive in the order that it sent them. The type `T` must be `Send`, and it
must not hold a reference: a value in a channel can outlive the data that a reference points to.

In this program, four tasks send squares, and the code of the block receives them
(`book_channel_from_workers.vx`):

```rust
{{#include ../../../tests/backend/pass/book_channel_from_workers.vx:program}}
```

It prints `got 40 values, sum 20540`.

### Tensors in a channel

A channel can carry tensors, also tensors in the memory of a GPU. A `send` moves only the handle of
the tensor, and its data stays where it is. Here a task sends six tensors that live in the GPU
memory `W`, and the code of the block copies each one back to read it
(`book_channel_of_gpu_tensors.vx`):

```rust
{{#include ../../../tests/backend/pass/book_channel_of_gpu_tensors.vx:program}}
```

It prints `got 6 tensors, sum 15`.

The channel can hold 4 tensors at the same time, so the compiler counts 4 tensors in `W` from the
`channel` call. The check of the memory capacity adds them to the other tensors in `W`. With room
for 20 tensors, the program does not compile:

```text
Error[E6009]: the room of this channel, 20 of `Tensor<f32, [1024], Memory::W>`, needs 81920 bytes
but memory space 'W' has capacity 65536 bytes
```

### Cancellation

When the code of a `tasks` block leaves it early, with `return` or `break`, or when a task fails,
the block cancels its tasks. A wait that can be cancelled then gives an error at once: `recv()`
gives `Cancelled`, and `send(v)` gives `v` back with `cancelled` set. The task should then end. The
compiler warns about a loop that waits again after a `Cancelled` (W1035), because each wait in a
cancelled task gives `Cancelled` at once, and such a loop never ends.

`sleep(d)` and the `tick()` of an `Interval` can be cancelled too: `sleep` gives `false`, and `tick`
gives `None`. A `join()` and a `lock()` cannot be cancelled.

When each task waits and nothing can wake one, the program has a deadlock. The runtime then stops
the program with the message `vx: deadlock: ...`, so that it does not hang. It never reports a
deadlock for a program that can still continue.

A `drop` runs with cancellation off, so that a cleanup can finish. So a wait in a `drop` should
have a time limit: `send_for(v, limit)` and `recv_for(limit)` take a `Duration`, and give
`timed_out` and `TimedOut` after it. The compiler warns about a `send` or `recv` in a `drop` that
has no limit (W1036).

A `drop` also has a limit of its own. Its type says how long its waits can take, with a method of
`Drop` that returns 10 seconds unless the type writes its own:

```rust
impl Drop for SlotGuard {
  fn drop(self : &mut SlotGuard) -> void {
    // The cleanup. Its waits get the limit below.
  }

  fn wait_limit(self : &SlotGuard) -> Duration {
    return Duration::from_millis(50);
  }
}
```

After the limit, a `send` or `recv` in the `drop` gives up as in a cancelled block. This includes
the waits of the tasks that the `drop` spawns.
`VX_DROP_WAIT_SECONDS` can make the limit of each `drop` shorter, for a test or to find a `drop`
that hangs, but never longer.

`within(limit, body)`, from `std::sync::wait`, gives the waits in the closure `body` one time
limit, in a `drop` or anywhere else. It gives the value of `body`:

```rust
let flushed = within(Duration::from_millis(50), || -> bool {
  // A flush, a close and a send here share the 50 ms.
  true
});
```

The limit also holds in the functions that `body` calls, and in the tasks that it spawns. After the limit, a wait gives up as in a
cancelled block, and `cancelled()` is true until `body` returns. Outside a `drop`, a cancel still
stops the waits in `body`. A `return` in `body` ends `body`, and not the function around the call.

## `select`

`Selector::new(receivers)` takes a list of receivers, and `select()` on it takes the first value
from any of them. It gives the value and the index of its channel in the list. It gives `Closed`
when each channel is closed and empty. Each search starts after the channel of the last value, so a
channel that always has a value does not hide the others (`book_select_from_two_channels.vx`):

```rust
{{#include ../../../tests/backend/pass/book_select_from_two_channels.vx:program}}
```

It prints `from 0: 3 values, from 1: 3 values`.

So for `n` channels, if one channel has a value at each of `n` calls in a row, one of those calls
takes a value from it. [What Vx guarantees about concurrency](guarantees.md) lists this promise
and the others about tasks, and says how we check each one.

### Sources of different types

`select2` to `select6` from `std::sync::select` wait on sources of different types: a `Receiver`
of any element type, a `Deadline`, and a `TcpListener`, `TcpStream`, `UdpSocket` or `TcpBufReader`
from `std::net`. A socket is ready when its `accept`, `read` or `recv` does not wait. The receivers
of the channels in the next section, a `Semaphore` and an `Interval` from `std::time` are sources
too. So is `t.copy_end()` for the token `t` of a `transfer_async`: it is ready when the copy ended
(see [Topologies and memory](heterogeneous.md)). Each `select` gives the index of the first source
that is ready, and starts its search after the last choice of the task. The caller then takes the value, for example
with `try_recv`. A `select` takes no value itself, so a source that loses keeps its value.

A closed channel is ready, and its `try_recv` gives `Closed`. `when(false, &source)` turns a source
off. `select_list` waits on a `Vec` of sources of one type. A cancel of the `tasks` block and the
limit of `within` end the wait with `SelectError::Cancelled`. This program takes jobs and notes
until both channels are closed, and gives up when nothing comes for five seconds
(`book_select_on_two_kinds_of_channel_and_a_deadline.vx`):

```rust
{{#include ../../../tests/backend/pass/book_select_on_two_kinds_of_channel_and_a_deadline.vx:program}}
```

It prints `3 jobs and 2 notes`.

## Other kinds of channel

`std::sync` has four more kinds of channel. Each one is a library on the atomics and the waits
that `channel` uses, so each one works as `channel` does in these ways:

- A wait parks only its task. On the shared runtime, the thread runs other tasks.
- A cancel of the `tasks` block ends a wait: `recv` gives `Cancelled`, and a `send` that waits
  gives its value back with `cancelled` set.
- `within` limits each wait. `recv_for(limit)` and `recv_until(deadline)` give `TimedOut`, and
  `send_for` and `send_until` give the value back with `timed_out` set.
- The deadlock report names each wait, with the line that made the channel and the task that
  can end the wait.

| Kind | Make it with | Who gets a value | Use it for |
| --- | --- | --- | --- |
| `channel` | `channel<T>(n)` | One receiver | A stream of values to one task |
| oneshot | `oneshot<T>()` | The one receiver, once | The reply to a request |
| work queue | `work_queue<T>(n)` | One of many receivers | Jobs that many workers share |
| broadcast | `broadcast<T>(n)` | Each receiver | Events that each task must see |
| watch | `watch<T>(v)` | Each receiver sees the latest value | A setting or a status |

- **oneshot** (`std::sync::oneshot`): `send(v)` takes the `OneshotSender` by value, so the type
  allows only one `send`. It never waits. After the value, `recv` gives `Closed`.
- **work queue** (`std::sync::work_queue`): it sends with the `Sender` of `channel`. Clone the
  `WorkReceiver` for each worker. Each value goes to one worker.
- **broadcast** (`std::sync::broadcast`): each `BroadcastReceiver` gets each value that a
  sender sends after the program makes the receiver. `subscribe()` on the sender makes a new
  receiver, and `clone()` on a receiver makes one that gets the same values. `T` must be `Clone`.
  When the room is full, `send` waits for the slowest receiver. So no receiver misses a value.
- **watch** (`std::sync::watch`): the channel holds one value. `send(v)` replaces it and never
  waits. `recv()` waits for a value that this receiver did not see, and gives only the latest one.
  `get()` gives the value now, and `has_changed()` says if it is new. `try_recv()` gives the value
  only when it is new, and does not wait. `T` must be `Clone`.

In this program, three workers take jobs from a work queue. Each job carries a oneshot channel for
its answer (`book_workers_reply_on_oneshot_channels.vx`):

```rust
{{#include ../../../tests/backend/pass/book_workers_reply_on_oneshot_channels.vx:program}}
```

It prints `the squares of 1 to 5 add up to 55`.

Rust's tokio has the same four kinds. The Vx kinds differ in these ways:

- A cancel of a `tasks` block ends each wait in its tasks, with `Cancelled`. In tokio, each
  program writes its own cancel, with `select!` and a `CancellationToken`, or with `abort`.
- A deadlock in Vx stops the program with a report that names each wait and each cycle. In tokio,
  a deadlock is a program that hangs.
- A broadcast `send` in Vx waits for the slowest receiver, so no receiver misses a value. In
  tokio, a slow receiver loses the old values and gets the error `Lagged`.
- The waits are normal calls. They need no `async` and no `.await`.

## `Mutex`

A `Mutex<T>` guards a value that many tasks change. `lock()` waits until no other task holds the
lock, and gives a guard. `get()` on the guard gives a pointer to the value. The drop of the guard
unlocks the `Mutex` (`book_mutex_guards_a_total.vx`):

```rust
{{#include ../../../tests/backend/pass/book_mutex_guards_a_total.vx:program}}
```

It prints `total 20000`. Use an atomic for one number, and a `Mutex` when a change touches more
than one number.

A `Mutex` in Vx has no poisoning, and `lock()` gives the guard, not a `Result`. A `panic` stops
the whole program, so no task sees a value that a panic left half changed.
[A panic does not unwind](errors.md#a-panic-does-not-unwind) says more.

## `Semaphore`

A `Semaphore` from `std::sync::semaphore` limits how many tasks do a thing at the same time.
`Semaphore::new(n)` makes `n` permits. `acquire()` takes a permit, and waits while none is
free. It gives a `Permit`, and the drop of the `Permit` gives the permit back. In this program,
at most 2 of 10 tasks "download" at the same time (`book_semaphore_limits_the_tasks_that_download.vx`):

```rust
{{#include ../../../tests/backend/pass/book_semaphore_limits_the_tasks_that_download.vx:program}}
```

It prints `10 downloads, at most 2 at once`.

An `acquire` can be cancelled, as a `recv` can. It gives `Cancelled` when the `tasks` block of
the task was cancelled. `acquire_for(limit)` also gives `TimedOut` after the time limit, and
`acquire_until(deadline)` at a deadline. `try_acquire()` does not wait: it gives `None` when no
permit is free. The tasks do not get the permits in the order of their `acquire` calls. So when
many tasks compete, one waiter can wait without limit.

### Compared with tokio

tokio's `Semaphore` gives the permits in the order of the `acquire` calls, and the Vx
`Semaphore` does not. tokio's also has `acquire_many`, `add_permits` and `close`, which the Vx
`Semaphore` does not have yet. Two things differ in the other direction:

- A cancel of the `tasks` block stops a task that waits in `acquire`. The cancel follows the
  blocks of the program, so it needs no extra code. In tokio, a task stops at its next `.await`
  when `JoinHandle::abort` or the drop of a `JoinSet` cancels it.
- When each task waits and nothing can wake one, the runtime stops the program. Its report names
  each `acquire` that waits, its line, and the line that made the `Semaphore`.

## Run jobs with at most `n` tasks

`run_jobs(jobs, n, work)` from `std::sync::jobs` calls `work(job)` for each job in the vector
`jobs`. `work` can be a closure or a function. It starts at most `n` tasks, and gives the results in the order of the
jobs (`book_run_jobs_gives_results_in_job_order.vx`):

```rust
{{#include ../../../tests/backend/pass/book_run_jobs_gives_results_in_job_order.vx:program}}
```

It prints `scaled 10 20 30 40 50 60 70 80`.

`run_jobs` starts its tasks in a `tasks` block, so the call returns only after each task ends.
Each task takes the next job from a counter, so a slow job does not hold up the other tasks.
When each job keeps a CPU busy, `available_parallelism()` from the same module is a good `n`. It
counts the CPUs that the program may use, so `taskset -c 0-3` makes it 4.

The tasks borrow `jobs` and call `work` at the same time, so both must be `Sync`. A closure is
`Sync` when each value that it captures is, and a call of it cannot write any of them. So a
closure that captures a `Receiver`, or that adds to a local that it captures, is an error at the
call. Give the result a type, as the program above does. The compiler does not find the
type of the results from the closure.

When the `tasks` block around the call is cancelled, the jobs that did not start do not run, and
`run_jobs` gives `Cancelled`. `try_run_jobs` takes a `work` that gives a `Result`. The first `Err`
cancels the tasks, so the jobs that did not start do not run. The call then gives `Failed` with
that error, and drops the results that arrived before it. A panic in `work` stops the program,
as a panic in any task does.

### Compared with Rust

`run_jobs` does parallel work on a list, as `std::thread::scope` and rayon's
`par_iter().map().collect()` do. As with those, the tasks borrow the data of the caller, and the
results come in the order of the jobs. A cancel of the `tasks` block around the call stops the
jobs that did not start. The cancel follows the blocks of the program, so it needs no extra code.

## `Arc`

A task can borrow the locals of its parent, so most programs need no `Arc`. Use an `Arc<T>` when a
value must live longer than its `tasks` block. `clone()` gives another `Arc` that shares the value,
and `get()` gives `&T`. The drop of the last `Arc` drops the value. It works as Rust's `Arc` does.
An `Arc<T>` can move to another task only when `T` is `Send` and `Sync`
(`book_arc_outlives_its_task.vx`):

```rust
{{#include ../../../tests/backend/pass/book_arc_outlives_its_task.vx:program}}
```

It prints `scale 10, owners 2`, and then `owners 1`. To change a shared value, put a `Mutex` in the
`Arc`.

`downgrade()` gives a `Weak<T>` pointer that does not keep the value alive. `upgrade()` gives an
`Arc<T>` while an `Arc` exists, and `None` after the last `Arc` drops the value. `weak_count()`
counts the `Weak` pointers, without the implicit one that each `Arc` holds, and `strong_count()` of
a `Weak` gives the number of `Arc`s. A `Weak<T>` can move to another task only when `T` is `Send`
and `Sync`, as an `Arc<T>` can. The last `Weak` or `Arc` frees the block, so a `Weak` pointer keeps
the block alive after the value drops.

## How tasks run

By default, each task runs on an OS thread of its own. With `VX_TASK_RUNTIME=shared`, the program
runs many tasks on a few OS threads instead. Each task then gets a stack of its own, and a task
that waits gives its thread to another task. A program needs no change to use the shared runtime.
Set these variables when the program starts:

- `VX_TASK_RUNTIME=threads` gives the default: one OS thread for each task. A value other than
  `shared` or `threads` stops the program with a message.
- `VX_TASK_WORKERS=n` starts `n` threads. Without it, the runtime starts one thread for each CPU.
- A task that blocks in a C function, or runs a long loop with no wait, holds its thread. When
  tasks are ready and each thread is busy, the runtime starts one more thread.
  `VX_TASK_MAX_WORKERS=n` sets the largest number of threads.
- `VX_TASK_SEED=n` runs all tasks on one thread, and the seed picks the next task to run. The same
  seed gives the same order each time, so a bug that depends on the order happens again in the
  next run. Try other seeds to find such a bug. A seed cannot go with `VX_TASK_WORKERS` or
  `VX_TASK_MAX_WORKERS`. Only a wait, such as `recv`, `lock` or `sleep`, lets another task run.
  So with a seed, a task that loops with no wait until another task acts never ends.

A program can also choose the shared runtime itself: `use_shared_runtime(n)` of `std::task_runtime`
runs its tasks on `n` worker threads. Call it before the first `tasks` block. A wait with no time
limit that blocks, such as a `recv` on an empty channel, also chooses the runtime. A call after that
returns the error `AlreadyChosen`. The variables above still win, so the user who runs the program
can change the choice for one run.

## Finding a data race at run time

The compiler cannot see a race through a raw pointer in `unsafe` code. To find one, run the program
with `vxc --sanitize=thread program.vx`. LLVM's ThreadSanitizer then checks each memory access of
the program. It prints `WARNING: ThreadSanitizer: data race` for each race, and the program fails.

ThreadSanitizer sees the start and the end of a task, the atomics, and the waits of channels and
`Mutex`, with both runtimes. It finds only the races that happen in that run. The option works
only when `vxc` runs the program. On Ubuntu, the runtime of ThreadSanitizer is in the package
`libclang-rt-22-dev`.

## Why Vx has no `async`

In Vx, a function that waits is a normal function. `recv`, `join`, `lock` and a network read wait
for an event, and `sleep` waits for a time. The task continues after the wait. A function that
calls them is a normal function too.
So Vx has no `async` and no `await`.

In a language with `async`, a function that waits must be `async`, and so must each function that
calls it. Such a function has a "color", and a program must keep the two colors apart. Vx does not
have that problem. A borrow that lives across a wait is a borrow across a call, so the borrow
checker needs no new rule.

A task that waits holds no OS thread in the shared runtime, so a program can have many waiting
tasks. The language is the same for both runtimes. [Networks](files-input-time.md#networks) shows
a TCP server and a client as two tasks.

## Compared with Rust and Go

| | Vx | Rust | Go |
| --------------------------- | ----------------------------------- | ------------------------------------ | -------------------------------- |
| Start a task | `spawn` in a `tasks` block | `thread::scope` and `spawn` | `go f()` |
| A task borrows locals | Yes, the block outlives its tasks | Yes, in `thread::scope` | No borrows, a race is possible |
| A task uses one field of a struct | It holds the whole struct | It holds only that field | No borrows, a race is possible |
| What can move to a task | `Send`, from the types | `Send`, from the types | Anything |
| A task that fails | Its `join` leaves the block | `join` gives a `Result` | Each program writes it |
| Cancel the other tasks | When the block leaves or a task fails | Each program writes it | `context`, by hand |
| Functions that wait | Normal functions | `async fn`, or a blocked thread | Normal functions |
| Wait on many channels | `select2` to `select6`, or `select` over a list of receivers | A crate, such as `crossbeam` | `select` statement |
| Kinds of channel | `channel`, oneshot, work queue, broadcast, watch | The same in tokio | One kind, `chan` |
| Run jobs with at most `n` tasks | `run_jobs`, results in job order | A `JoinSet` and a `Semaphore` | Each program writes it |
