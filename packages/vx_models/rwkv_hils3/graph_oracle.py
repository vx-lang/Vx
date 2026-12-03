"""Per-stage values of the reference model, for checking the Vx graph.

    python3 packages/vx_models/rwkv_hils3/graph_oracle.py target/rwkv_graph_oracle

Writes raw little-endian fp32 arrays for a short prompt, one file per stage:

    emb            (T, D)   the embedding rows, before any layer
    layer<i>_h     (T, D)   norm1's output, i.e. what the attention sub-layer sees
    layer<i>_a     (T, D)   the attention sub-layer's output, before the residual
    layer<i>_x     (T, D)   the residual stream after the layer, FFN included
    final_h        (T, D)   the last LayerNorm's output
    logits         (T, V)   the output projection

Every value comes from the reference's own modules, through hooks: nothing here
reimplements the arithmetic the Vx graph is checked against.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path("/home/violetw/projects/nonsequitor/hils/rwkv-hils-4")
RELEASE = Path("/home/violetw/projects/nonsequitor/hils/rwkv-hils-3/"
               "release/rwkv-hils-3-m10")
sys.path.insert(0, str(CODE))

from rwkv_hils4.config import ModelConfig      # noqa: E402
from rwkv_hils4.model import HybridModel       # noqa: E402

# "The sea was", the shortest of the oracle's own prompts.
IDS = [697, 2351, 557]


def write(out: Path, name: str, array: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(array, dtype=np.float32).tofile(out / (name + ".f32"))


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_graph_oracle")
    cfg_raw = json.loads((RELEASE / "config.json").read_text())
    fields = {f.name for f in __import__("dataclasses").fields(ModelConfig)}
    config = ModelConfig(**{k: v for k, v in cfg_raw.items() if k in fields})

    model = HybridModel(config).to("cpu").eval()
    from safetensors.torch import load_file
    state = load_file(str(RELEASE / "model.safetensors"))
    model.load_state_dict(state, strict=True)

    recorded: dict[str, torch.Tensor] = {}

    def hook(name: str):
        def run(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            recorded[name] = value.detach().to(torch.float32).clone()
        return run

    handles = [model.emb.register_forward_hook(hook("emb"))]
    for i, layer in enumerate(model.layers):
        handles.append(layer.norm1.register_forward_hook(hook("layer%d_h" % i)))
        handles.append(layer.attn.register_forward_hook(hook("layer%d_a" % i)))
        handles.append(layer.register_forward_hook(hook("layer%d_x" % i)))
    handles.append(model.norm.register_forward_hook(hook("final_h")))
    handles.append(model.lm_head.register_forward_hook(hook("logits")))

    ids = torch.tensor([IDS], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)[0]

    for h in handles:
        h.remove()

    for name, value in recorded.items():
        flat = value.reshape(value.shape[0], value.shape[1], -1)
        # (1, T, W) -> (T, W)
        write(out, name, flat[0].numpy())

    # The layer pattern, so a reader of the fixture can tell the kinds apart.
    (out / "layers.json").write_text(json.dumps({
        "ids": IDS,
        "kinds": [layer.kind for layer in model.layers],
        "logits_shape": list(logits.shape),
    }, indent=1))
    print("wrote", out, "positions", len(IDS))
    print("layers", [layer.kind for layer in model.layers])


if __name__ == "__main__":
    main()
