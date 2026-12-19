#!/usr/bin/env bash
set -euo pipefail

: "${BASE_BIN:?Set BASE_BIN to the release intern_bench from 1f204a58}"
: "${BRANCH_BIN:?Set BRANCH_BIN to the release intern_bench for this branch}"

result_dir="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$result_dir/logs"

run_one() {
  local label="$1"
  local binary="$2"
  local run="$3"
  "$binary" --modules 128 --fns 128 --modes deferred \
    --threads 1,8 --reps 1 --emit none \
    > "$result_dir/logs/$label-r$run.txt" 2>&1
}

for run in 1 2 3 4 5 6 7; do
  if (( run % 2 )); then
    run_one base "$BASE_BIN" "$run"
    run_one branch "$BRANCH_BIN" "$run"
  else
    run_one branch "$BRANCH_BIN" "$run"
    run_one base "$BASE_BIN" "$run"
  fi
done
