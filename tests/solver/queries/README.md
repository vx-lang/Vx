# Integer queries of the prover

Each file here is a query that `src/hir/prover.rs` sent to z3 during a run of the test suite. Its
first line gives the answer of z3: `(set-info :status sat)` or `(set-info :status unsat)`. The name
of the file is a hash of the query.

They are tests for the integer solver written in Vx.
`tests/integration_test/smt_integer_queries_agree_with_z3.rs` runs each of them. The answer of the
solver must be the answer of z3, and vxc and z3 must accept the values of each `sat` answer.

## Make a new sample

`VX_SOLVER_QUERIES=<folder>` makes vxc write each query of the prover to `<folder>/<hash>.smt2`. It
also adds one line for each call to `<folder>/calls.txt`: the hash, the answer of the solver, and
the microseconds that it took. With `VX_SOLVER=both`, the line has the answer of z3 and its
microseconds, and then those of the solver written in Vx. That answer is `rejected` when it does not
pass the check of vxc. The first line of each query file is the answer of z3 with `VX_SOLVER=z3` or
`both`, so make the sample with `VX_SOLVER=z3`. A script then copies a sample of the `QF_LIA`
queries to this folder, and a sample of the `QF_NIA` queries to its folder `nonlinear/`:

```bash
VX_SOLVER=z3 VX_SOLVER_QUERIES=/tmp/queries cargo test
python3 scripts/tools/sample_solver_queries.py /tmp/queries tests/solver/queries
python3 scripts/tools/sample_solver_queries.py /tmp/queries tests/solver/queries/nonlinear \
    --logic QF_NIA --per-answer 10
```

The sample of `QF_LIA` queries is the first 20 queries by name for each answer, and the 5 largest
queries. The sample of `QF_NIA` queries is each `unsat` query and the 10 smallest `sat` queries,
because a large nonlinear query can take seconds. The script removes the old sample first.

## Nonlinear queries

The folder `nonlinear/` has 13 `QF_NIA` queries: 3 `unsat` and 10 `sat`. The step limit of each is
20,000, as in the prover, in place of the 1000000 of z3. So a slower search that needs more steps
than the prover allows answers `unknown`, and the test fails. Two of the `unsat` proofs have product
lemmas.

## Slow queries

The folder `slow/` has 19 queries. The integer search of #4389 did not answer 13 of them within
10 s. An early version of the splits from rows did not answer `47d691dd18154ec8`. Each of these 14
now needs at most 145 steps. Three of them need no step, because the clauses alone are `unsat`.

The query `07649242af852e21` is a `QF_NIA` query of `tests/backend/pass/llama2.vx`. It needs 549
steps. A version of the solver put the two sums of each product in a fixed order, in place of the
order of the query. That version did not answer it in 5000 steps. It needed 1760 steps when each
copy of an Int `ite` got a variable of its own.

`fuzzer_seed_1_query_43` and `fuzzer_seed_1_query_136` are two `QF_NIA` queries of
`tests/integration_test/solvers_agree_on_random_queries.rs`. They need 3631 and 29590 steps. With
checks of the atoms only when each atom has a value, they needed 134583 and 263347 steps.

The query `e123c43010cbbba8` is the `QF_NIA` query of #4488, from the llama programs, with wrapped
products. It needs 549 steps. Before the rule that makes `q` of a wrap 0 when its sum stays in
range, the solver did not answer it in 20000 steps.

The query `8c96da79172343a1` is the query of #4817: `(x / d) * d + x % d == x` for an unknown `d`.
It needs 604 steps. Without the equality lemmas of two products, or with a variable for each copy
of an Int `ite`, the solver did not answer it in 20000 steps.

Each query has a step limit of twice the steps that it needs, and at least 20, in place of the
1000000 of the prover. So a slower search answers `unknown`, and the test fails. Each step of a bad
search can also get slower, because its numbers grow. So the test stops vxc after 10 minutes, and
fails. Without the bound splits, the test failed in this way. The sample script does not remove
these queries. z3 checks the values of a `sat` answer without the step limit, because it counts its
work in other units.
