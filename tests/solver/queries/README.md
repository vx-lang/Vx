# Integer queries of the prover

Each file here is a query that `src/hir/prover.rs` sent to z3 during a run of the test suite. Its
first line gives the answer of z3: `(set-info :status sat)` or `(set-info :status unsat)`. The name
of the file is a hash of the query.

They are tests for the integer solver written in Vx. Each answer of the solver must be the
answer of z3, or `unknown`.

## Make a new sample

`VX_SOLVER_QUERIES=<folder>` makes vxc write each query of the prover to `<folder>/<hash>.smt2`.
It also adds one line for each call to `<folder>/calls.txt`: the hash, the answer of z3, and the
microseconds that z3 took. A script then copies a sample of the `QF_LIA` queries to this folder:

```bash
VX_SOLVER_QUERIES=/tmp/queries cargo test
python3 scripts/tools/sample_solver_queries.py /tmp/queries tests/solver/queries
```

The sample is the first 20 queries by name for each answer, and the 5 largest queries. The script
removes the old sample first.
