# The borrow checker of Vx next to the borrow checker of Rust

Each pair in this folder is one program written two times: `name.rs` in Rust and `name.vx` in Vx.
The test `tests/integration_test/borrow_check_vs_rust.rs` checks both programs with their
compilers. It runs `rustc --emit=metadata`, which stops after the borrow checker, and
`vxc --action print-ast`, which stops after the checks of Vx. Neither compiler makes code.

## The header

The `.vx` file starts with a block of `//` lines:

```text
// The program pushes to a vector while a `&` borrow of the vector is still in use.
//
// RUST: E0502
// VX: E4003
```

- `RUST:` is `accepts`, or the error codes that rustc gives. Separate two codes with a comma.
- `VX:` is `accepts`, or the error codes that vxc gives.
- `DIFFERS:` is necessary when the two results do not agree. It names the reason: a bug with its
  issue, or a case where Vx is stricter on purpose. The test fails when a pair whose results agree
  still has a `DIFFERS:` line, so a fixed bug cannot hide here.

The two results agree when both compilers accept the program, or when both refuse it with codes
that the map below joins. The `.rs` file starts with `// The Rust twin of name.vx.`

## The map of error codes

| Rust | Vx | Rule |
| --- | --- | --- |
| E0382 | E4001 | The program uses a value after a move. |
| E0503 | E4002, E4004 | The program uses a value while a `&mut` borrow of it is in use. |
| E0502 | E4002, E4003, E4004 | The program uses a `&` borrow and a `&mut` borrow of one value at the same time. |
| E0499 | E4004 | The program takes a second `&mut` borrow while the first is in use. |
| E0597, E0515, E0373 | E4005 | A reference outlives the value that it points at. |
| E0594, E0596 | E4006 | The program writes through a `&`. |
| E0505 | E4007 | The program moves a value while a borrow of it is in use. |
| E0507 | E4008 | The program moves a value out of a reference. |
| E0506 | E4002, E4009 | The program assigns to a value while a borrow of it is in use. |
| E0384, E0596 | E4010 | The program assigns to a variable without `mut`, or borrows it as `&mut`. |

## Adding a pair

1. Write the Rust program first, and check that rustc gives the code that you expect.
1. Write the Vx twin with the same borrows. A type error (E3xxx) in vxc means that the twin is
   wrong, not the borrow checker.
1. Record what each compiler gives. Do not guess it.
1. Name the pair for what the program does, such as `move_while_borrowed`.

## Pairs from the tests of rustc

Some pairs come from the borrow tests of rustc 1.95.0, in `tests/ui/borrowck/` and `tests/ui/nll/`
of rust-lang/rust. The header of such a pair names its test. `rustc_1.95.0_borrow_tests.tsv` lists
all 808 of those tests, with the codes that each one expects. It puts each test in one group:

| Group | Tests | Meaning |
| --- | --- | --- |
| `shared` | 171 | The program uses only what Vx has. |
| `needs-feature` | 287 | The program needs something that Vx does not have, such as a trait object. |
| `annotations` | 139 | The test is about lifetime annotations. |
| `not-borrowck` | 211 | The test checks something other than a borrow error. |

`scripts/tools/borrow_check_vs_rust/sort_rustc_tests.py` wrote the list. It sorts each test by the
words in it, so a group can be wrong. To compare a later release of Rust, run the script on that
release and compare the two lists.

## The fuzzer

`scripts/tools/borrow_check_vs_rust/fuzz.py` writes small random programs in both languages from a
seed. It checks each pair with both compilers and puts the differences into groups. It then reduces
a few programs of each group to a short pair, and writes them to `target/borrow_fuzz/found/`. A
pair from the fuzzer names its seed and program number, so a run can make it again.

`scripts/tools/borrow_check_vs_rust/check_pairs.py` checks a folder of pairs as the test does. Use
it to check a new pair before you move it into this folder.

To run only this test:

```text
cargo test --test integration_test -- borrow_check_vs_rust
```

Issue #5165 tracks this work.
