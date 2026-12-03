"""Compare the Vx graph's per-stage values with the reference's.

    python3 packages/vx_models/rwkv_hils3/graph_compare.py \
        target/rwkv_graph_oracle target/rwkv_graph_check

`graph_oracle.py` writes one file per stage for the prompt "The sea was",
`(T, W)` rows: `emb`, `layer<i>_h` (norm1's output), `layer<i>_a` (the
attention sub-layer, before the residual), `layer<i>_x` (the residual after the
layer), `final_h` and `logits`. `tests/rwkv_graph_check.vx` writes the same
stages the other way round: `t<t>_h`, `t<t>_a` and `t<t>_x` hold every layer's
`W` values end to end in one row, and `t2_logits` is the last position's
logits.

This reports, for each stage, the worst difference over every token and layer,
and the first token and layer that goes past the tolerance, so a stage that is
wrong is named rather than hidden behind the layers above it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 1e-3


def rows(path: Path, width: int) -> np.ndarray:
    flat = np.fromfile(path, dtype=np.float32)
    if flat.size % width:
        raise SystemExit("%s holds %d floats, not whole rows of %d" % (path, flat.size, width))
    return flat.reshape(-1, width)


def main() -> None:
    oracle = Path(sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_graph_oracle")
    mine = Path(sys.argv[2] if len(sys.argv) > 2 else "target/rwkv_graph_check")
    meta = json.loads((oracle / "layers.json").read_text())
    ids = meta["ids"]
    T, layers = len(ids), len(meta["kinds"])
    width = np.fromfile(oracle / "emb.f32", dtype=np.float32).size // T

    worst = {"h": 0.0, "a": 0.0, "x": 0.0}
    first_bad = None
    for t in range(T):
        for stage, name in (("h", "_h"), ("a", "_a"), ("x", "_x")):
            # Every layer's `width` values end to end, in one row.
            flat = np.fromfile(mine / ("t%d_%s.f32" % (t, stage)), dtype=np.float32)
            if flat.size != layers * width:
                raise SystemExit("%s/t%d_%s.f32 holds %d floats, not %d layers of %d"
                                 % (mine, t, stage, flat.size, layers, width))
            for i in range(layers):
                ref = rows(oracle / ("layer%d%s.f32" % (i, name)), width)[t]
                delta = float(np.abs(flat[i * width:(i + 1) * width] - ref).max())
                worst[stage] = max(worst[stage], delta)
                if delta > TOLERANCE and first_bad is None:
                    first_bad = (t, i, stage, delta)

    logits_mine = rows(mine / "t2_logits.f32", 1)[:, 0]
    logits_ref = rows(oracle / "logits.f32", logits_mine.size)
    logits_delta = float(np.abs(logits_mine - logits_ref[T - 1]).max())
    worst["logits"] = logits_delta

    for stage in ("h", "a", "x", "logits"):
        print("worst difference, %-20s %.10g" % (stage, worst[stage]))
    if first_bad is not None:
        t, i, stage, delta = first_bad
        print("first stage past %g: token %d, layer %d, %s: %.6g" % (TOLERANCE, t, i, stage, delta))
        raise SystemExit(1)
    print("every stage of every token is within %g" % TOLERANCE)


if __name__ == "__main__":
    main()
