"""Compare the Vx model's logits with the oracle's.

    python3 packages/vx_models/rwkv_hils3/compare_run.py target/rwkv_run

Reads `logits_<case>.f32` (written by `tests/rwkv_model_run.vx`, raw fp32, rows
of 4096) and the oracle's `<case>` JSON entry plus its `.npy`, and reports per
case:

  * whether the sixteen greedy tokens are the same, and if not where the first
    one differs and how far apart the two distributions are there;
  * the worst and the mean absolute logit difference over every row both sides
    have.

The greedy token of row r is that row's argmax; the oracle's `greedy_ids[i]` is
the argmax of row `prompt_len - 1 + i` (its saved rows L..L+15 predict tokens
2..17, so the sixteen greedy ids start one row earlier).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ORACLE = Path("/home/violetw/projects/rwkv-oracle")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_run")
    doc = json.loads((ORACLE / "oracle_xpu_fp32.json").read_text())
    rows = []
    for run in doc["runs"]:
        case = run["case"]
        mine_path = out / ("logits_%s.f32" % case)
        if not mine_path.exists():
            print("%-24s not run" % case)
            continue
        ref = np.load(run["logits_file"])
        raw = np.fromfile(mine_path, dtype=np.float32)
        if raw.size % 4096:
            print("%-24s %d floats is not whole rows" % (case, raw.size))
            continue
        mine = raw.reshape(-1, 4096)
        n = min(ref.shape[0], mine.shape[0])
        delta = np.abs(mine[:n] - ref[:n])
        L = run["prompt_len"]
        base = L - 1
        mine_greedy = [int(mine[base + i].argmax())
                       for i in range(16) if base + i < mine.shape[0]]
        ref_greedy = run["greedy_ids"]
        first = next((i for i in range(min(len(mine_greedy), len(ref_greedy)))
                      if mine_greedy[i] != ref_greedy[i]), None)
        row = {
            "case": case,
            "prompt_len": L,
            "rows": n,
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "greedy_identical": mine_greedy == ref_greedy[:len(mine_greedy)],
            "first_diff": first,
            "greedy_mine": mine_greedy,
            "greedy_ref": ref_greedy,
        }
        if first is not None:
            at = base + first
            row["delta_at_first_diff"] = float(np.abs(mine[at] - ref[at]).max())
            row["logit_gap"] = float(mine[at][mine_greedy[first]]
                                     - mine[at][ref_greedy[first]])
        rows.append(row)
        print("%-24s L=%-5d rows=%-5d max %.3e mean %.3e greedy %s%s"
              % (case, L, n, row["max_abs"], row["mean_abs"],
                 "same" if row["greedy_identical"] else "DIFFER",
                 "" if first is None else " at %d (delta %.3e, gap %.3e)"
                 % (first, row["delta_at_first_diff"], row["logit_gap"])))
        if first is not None:
            print("    mine %s" % mine_greedy)
            print("    ref  %s" % ref_greedy)
    (out / "compare.json").write_text(json.dumps(rows, indent=1))
    matched = sum(1 for r in rows if r["greedy_identical"])
    print("greedy sequences identical: %d of %d" % (matched, len(rows)))


if __name__ == "__main__":
    main()
