#!/bin/bash
# Adds up the steps that the solver written in Vx took for the queries in <folder>/calls.txt,
# which vxc writes with VX_SOLVER_QUERIES=<folder>. Prints the sum, and fails when it is more
# than <most>. A test uses it to give the proofs of a program a budget of solver steps.
#
# Usage: scripts/tools/solver_steps_at_most.sh <folder> <most>
#
# Each query counts once. A query that a worker answered before takes 0 steps, so the script takes
# the largest count of each query. The steps are the last field of a line of the solver written in
# Vx alone (4 fields) or of VX_SOLVER=both (6 fields). A line of z3 alone has no steps.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <folder> <most>" >&2
    exit 2
fi
calls="$1/calls.txt"
if [ ! -f "$calls" ]; then
    echo "error: $calls is missing. Run vxc with VX_SOLVER_QUERIES=$1 first." >&2
    exit 1
fi
awk -v most="$2" '
    NF == 4 || NF == 6 { if ($NF + 0 > steps[$1] + 0) steps[$1] = $NF }
    END {
        for (q in steps) sum += steps[q]
        printf "%d solver steps, at most %d\n", sum, most
        if (sum > most) {
            print "error: the proofs took more solver steps than their budget" > "/dev/stderr"
            exit 1
        }
    }' "$calls"
