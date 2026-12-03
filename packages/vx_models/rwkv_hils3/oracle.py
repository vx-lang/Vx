# -*- coding: utf-8 -*-
"""Reference values for one RWKV-7 layer, dumped for the Vx port to compare against.

This module is not part of the Vx port's arithmetic. It runs the *reference*
implementation in `nonsequitor/hils/rwkv-hils-3` (read-only, not modified) on a
fixed input and writes every value of one layer's eager path to disk as raw
little-endian fp32, one file per tensor. `tests/rwkv_layer_oracle.vx` reads the
same input and writes the same tensors to the same names, so a step that is
wrong can be found by name instead of being hidden by the layers above it.

What is captured, and where each value comes from:

  h_r .. h_g     the six token-shifted inputs. Taken from the *inputs* of the
                 reference's own projections (`r_proj` sees `h_r`, and so on),
                 so the harness does not reimplement the shift.
  r, k_pre, v_pre, w_pre, a_pre, g
                 the projection and LoRA outputs, from forward hooks on the
                 reference's own modules.
  v_lerp, kk, k_post, a_act, w_decay
                 the delta-rule gates. Taken from the arguments the reference
                 passes to its recurrence (`naive_rwkv7`), so they are the
                 values the recurrence actually used.
  o_pre_gn       the recurrence's output, from the input of `g_norm`.
  gn_out         the GroupNorm's output.
  y_pre_op       `(gn + corr) * g`, from the input of `o_proj`.
  out            the layer's return value, i.e. what the residual adds.
  state_in, state_out
                 the recurrence state before and after the token.

Run with a Python that has torch and safetensors:

    python3 packages/vx_models/rwkv_hils3/oracle.py target/rwkv_layer_oracle
"""

from __future__ import annotations

import json
import os
import sys

import torch

reference_root = os.environ.get(
    "RWKV_HILS3_REFERENCE",
    "/home/violetw/projects/nonsequitor/hils/rwkv-hils-3",
)
sys.path.insert(0, reference_root)

from rwkv_hils3 import rwkv7 as rwkv7_module  # noqa: E402
from rwkv_hils3.config import ModelConfig  # noqa: E402
from rwkv_hils3.model import HybridModel  # noqa: E402

release = os.environ.get(
    "RWKV_HILS3_RELEASE",
    reference_root + "/release/rwkv-hils-3-m10",
)

D = 512
H = 8
DH = 64

# The two tokens this fixture runs. Deterministic, and deliberately not tiny:
# values of order one exercise every gate in its non-linear region.
torch.manual_seed(20261111)


def write_tensor(out_dir: str, case: str, name: str, t: torch.Tensor) -> None:
    path = os.path.join(out_dir, "%s_%s.f32" % (case, name))
    flat = t.detach().to(torch.float32).reshape(-1).contiguous()
    with open(path, "wb") as f:
        f.write(flat.numpy().tobytes())


def run_case(attn, layer_idx, h, x_prev, v_first, state_in):
    """Run one token through the reference layer, recording every step.

    Returns (out, state_out, v_first_out, recorded).
    """
    recorded = {}

    def hook(name, take_input):
        def fn(module, inputs, output):
            recorded[name + "_in"] = inputs[0]
            recorded[name + "_out"] = output
        return fn

    handles = []
    for attr in ("r_proj", "k_proj", "v_proj", "w_lora", "a_lora", "g_lora",
                 "g_norm", "o_proj"):
        handles.append(getattr(attn, attr).register_forward_hook(
            hook(attr, True)))
    if layer_idx != 0:
        handles.append(attn.v_lora.register_forward_hook(hook("v_lora", True)))

    real_naive = rwkv7_module.naive_rwkv7

    def recording_naive(q, k, v, a, b, gk, **kwargs):
        recorded["r_q"] = q
        recorded["k_post"] = k
        recorded["v_lerp"] = v
        recorded["neg_kk"] = a
        recorded["b"] = b
        recorded["w_decay"] = gk
        recorded["state_in"] = kwargs.get("initial_state")
        out, final_state = real_naive(q, k, v, a, b, gk, **kwargs)
        recorded["o"] = out
        recorded["state_out"] = final_state
        return out, final_state

    rwkv7_module.naive_rwkv7 = recording_naive
    try:
        out, state_out = attn(h, state_in, v_first=v_first, x_prev=x_prev)
    finally:
        rwkv7_module.naive_rwkv7 = real_naive
        for handle in handles:
            handle.remove()

    v_first_out = attn.v_first_out if layer_idx == 0 else None
    return out, state_out, v_first_out, recorded


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_layer_oracle"
    os.makedirs(out_dir, exist_ok=True)

    cfg_json = json.load(open(os.path.join(release, "config.json")))
    config = ModelConfig(**{
        k: v for k, v in cfg_json.items()
        if k in ModelConfig.__dataclass_fields__
    })
    model = HybridModel(config)
    from safetensors.torch import load_file
    state_dict = load_file(os.path.join(release, "model.safetensors"))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise SystemExit("unexpected tensors: %r" % (unexpected,))
    model.eval()
    model.float()

    # The layer input is `norm1(x)`, as the model calls it (spec section 3).
    # Two tokens and a fresh state, then the second token carried on the first
    # token's state and with the first token's `h` as the previous input.
    h = [torch.randn(1, 1, D), torch.randn(1, 1, D)]
    v_first = [torch.randn(1, 1, D), torch.randn(1, 1, D)]
    zero_prev = torch.zeros(1, D)
    zero_state = torch.zeros(1, H, DH, DH)

    for case, layer_idx in (("layer2", 2), ("layer0", 0)):
        attn = model.layers[layer_idx].attn
        state = zero_state.clone()
        prev = zero_prev
        for token in range(2):
            out, state, v_first_out, rec = run_case(
                attn, layer_idx, h[token], prev, v_first[token], state)
            with torch.no_grad():
                steps = {
                    "h_in": h[token],
                    "h_prev": prev,
                    "h_r": rec["r_proj_in"],
                    "h_w": rec["w_lora_in"],
                    "h_k": rec["k_proj_in"],
                    "h_v": rec["v_proj_in"],
                    "h_a": rec["a_lora_in"],
                    "h_g": rec["g_lora_in"],
                    "r": rec["r_proj_out"],
                    "k_pre": rec["k_proj_out"],
                    "v_pre": rec["v_proj_out"],
                    "w_pre": rec["w_lora_out"],
                    "a_pre": rec["a_lora_out"],
                    "g": rec["g_lora_out"],
                    "v_lerp": rec["v_lerp"],
                    "a_act": rec["a_lora_out"].sigmoid(),
                    "kk": -rec["neg_kk"],
                    "k_post": rec["k_post"],
                    "w_decay": rec["w_decay"],
                    "o_pre_gn": rec["g_norm_in"],
                    "gn_out": rec["g_norm_out"],
                    "y_pre_op": rec["o_proj_in"],
                    "out": out,
                    "state_out": state,
                }
                if layer_idx != 0:
                    steps["v_gate_pre"] = rec["v_lora_out"]
                    steps["v_gate"] = rec["v_lora_out"].sigmoid()
                if token == 0:
                    steps["state_in"] = zero_state
                else:
                    steps["state_in"] = rec["state_in"]
                tag = "%s_t%d" % (case, token)
                for name, value in steps.items():
                    write_tensor(out_dir, tag, name, value)
                if layer_idx == 0:
                    write_tensor(out_dir, tag, "v_first_out", v_first_out)
                # The input the next token consumes, so the Vx side can be
                # given the same bytes without re-deriving them.
                write_tensor(out_dir, tag, "v_first", v_first[token])
            print("%s: out[0]=%.9g state_sum=%.9g" % (
                tag, out.reshape(-1)[0].item(), state.sum().item()))
            prev = h[token].reshape(1, D)
    print("wrote the fixture to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
