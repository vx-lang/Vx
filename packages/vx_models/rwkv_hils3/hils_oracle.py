# -*- coding: utf-8 -*-
"""Reference values for one HiLS layer, dumped for the Vx port to compare against.

This module is not part of the Vx port. It runs the *reference*
implementation in `nonsequitor/hils/rwkv-hils-3` (read-only, not modified) and
writes every value of one HiLS layer's eager path to disk as raw little-endian
fp32, one file per tensor. `tests/rwkv_hils_layer_oracle.vx` computes the same
values and compares them step by step.

The layer is layer 3, the first HiLS layer of the run, with the shipped
`hils_share="full"` setting, so it computes its own K/V and its own Top-K.

Where each number comes from. Nothing here reimplements the layer's arithmetic:

  q_head, k_head  the `q_proj`/`k_proj` outputs, from forward hooks on those
                  modules. They are the projections *before* the head split.
  q, k            the HoPE module's own outputs, from a forward hook on
                  `hope` (it is called once for q and once for k).
  v               the `v_proj` output, from its hook.
  k_sum, b_sum,   the layer's own chunk summaries and selection: `_summaries`
  q_cal, scores,  and `_select` are wrapped, and `q_cal` comes from wrapping
  indices         `_calibrated`. Each wrapper calls the original and records
                  what it returned, so the numbers are the ones the layer used.
  all_scores      every chunk's score for every query, from wrapping
                  `torch.topk`: `_select` hands it the scored and masked
                  `(B, H, T, C)` tensor, `-inf` where a chunk is not a
                  candidate. This is what pins the candidate rule, not just
                  the sixteen winners.
  logits, shift,  recorded inside `forward` by wrapping the two `torch.einsum`
  weights         calls and the one `torch.maximum` it makes, for a handful of
                  query positions. The logits are recorded times the layer's own
                  `scale`, which `forward` applies immediately after the einsum.
  attn_out        the input of `o_proj`: the attended mix, per position.
  out             the layer's return value, i.e. what the residual adds.

The layer input is `norm1(x)` after layers 0, 1 and 2 of the real model on 1603
fixed token ids, so the K/V it sees are the ones a real forward produces rather
than random numbers.

Two cases, because a length that is a multiple of the chunk length and one that
is not take different paths: 1600 positions (25 complete chunks) and 1603 (25
complete chunks plus a 3-position tail). The tail chunk is only ever summarised
by the full-sequence path; the decode path summarises a chunk when it completes
and never sees a partial one, and a partial chunk is never selectable (spec
section 10.4), so the fixture holds the complete chunks only.

Run with a Python that has torch and safetensors:

    python3 packages/vx_models/rwkv_hils3/hils_oracle.py target/rwkv_hils_layer_oracle
"""

from __future__ import annotations

import json
import os
import sys

import torch

reference_root = os.environ.get(
    "RWKV_HILS_SOURCE",
    "/home/violetw/projects/nonsequitor/hils/rwkv-hils-3",
)
sys.path.insert(0, reference_root)

from rwkv_hils3.config import ModelConfig  # noqa: E402
from rwkv_hils3.model import HybridModel  # noqa: E402

release = os.environ.get(
    "RWKV_HILS_RELEASE",
    os.path.join(reference_root, "release/rwkv-hils-3-m10"),
)

D = 512
H = 8
DH = 64
S = 64
W = 512
TOPK = 16
MAX_LOCAL = W + S - 1  # 575: the window never has more positions than this
LAYER = 3

# The longer case. The shorter one is its prefix: layers 0, 1 and 2 are causal,
# so the layer input at position t is the same in both, and so is everything the
# HiLS layer does up to t. The two reference runs still happen separately, so
# the fixture says whether that is true rather than assuming it.
TOKENS = 1603
CASE_LENGTHS = (1600, 1603)

# The query positions whose logits, shift and weights are written out in full.
# Position 0 has a one-position window; 63 is the end of the first chunk; 511
# and 575 straddle the first retrieval (n_cand goes from 0 to 1 at t = 575);
# 1023 and 1535 are deeper in; 1599 and 1602 are the ends of the two cases.
SAMPLE_QUERIES = (0, 63, 511, 575, 576, 1023, 1536, 1599, 1600, 1602)

# The sample arrays always have this many rows; a row past the end of a case's
# list holds -1. The check then needs no file length to know where to stop.
SAMPLE_ROWS = 12


def write_tensor(out_dir, case, name, t):
    path = os.path.join(out_dir, "%s_%s.f32" % (case, name))
    flat = t.detach().to(torch.float32).reshape(-1).contiguous()
    with open(path, "wb") as f:
        f.write(flat.numpy().tobytes())


def leading(t, positions=CASE_LENGTHS[0]):
    """The first `positions` positions of a `(H, T, Dh)` or `(T, D)` tensor."""
    if t.dim() == 2:
        return t[:positions]
    return t[:, :positions]


def window_length(t, chunk_size=S, window=W):
    """The window's length at `t`, spec section 4.5: chunk aligned, so between
    `W` and `W + S - 1` positions once `t` is past `W`, and `t + 1` before."""
    left = (max(0, t - window + 1) // chunk_size) * chunk_size
    return t - left + 1


def run_and_record(attn, h_in, samples):
    """Run one forward and collect every value the fixture holds."""
    rec = {}
    hope_calls = []
    handles = []

    def make_hook(name):
        def fn(module, inputs, output):
            rec[name + "_in"] = inputs[0]
            rec[name + "_out"] = output
        return fn

    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        handles.append(getattr(attn, name).register_forward_hook(make_hook(name)))
    handles.append(attn.hope.register_forward_hook(
        lambda module, inputs, output: hope_calls.append((inputs[0], output))))

    original = (attn._summaries, attn._calibrated, attn._select)

    def summaries(k, T, _orig=original[0]):
        k_summary, b_summary = _orig(k, T)
        rec["k_summary"] = k_summary
        rec["b_summary"] = b_summary
        return k_summary, b_summary

    def calibrated(x, q, _orig=original[1]):
        q_cal = _orig(x, q)
        rec["q_cal"] = q_cal
        return q_cal

    def select(q_cal, k_summary, b_summary, _orig=original[2]):
        scores, indices = _orig(q_cal, k_summary, b_summary)
        rec["scores"] = scores
        rec["indices"] = indices
        return scores, indices

    attn._summaries = summaries
    attn._calibrated = calibrated
    attn._select = select

    # The group loop in `forward` runs queries in blocks, so the einsum wrapper
    # keeps the current block's first row and length to map a sample to it.
    state = {"row": 0, "block": 0, "block_rows": 0}
    detail = {}
    real_einsum = torch.einsum
    real_maximum = torch.maximum
    real_topk = torch.topk

    def recording_topk(input, *args, **kwargs):
        rec["all_scores"] = input
        return real_topk(input, *args, **kwargs)

    def recording_einsum(equation, *operands, **kwargs):
        out = real_einsum(equation, *operands, **kwargs)
        key = equation.replace(" ", "")
        if key == "bhmd,bhmgd->bhmg":
            state["block"] = state["row"]
            state["block_rows"] = out.shape[2]
            state["row"] += out.shape[2]
            for t in samples:
                if state["block"] <= t < state["block"] + state["block_rows"]:
                    detail.setdefault(t, {})["logits"] = (
                        out[:, :, t - state["block"], :] * attn.scale)
        elif key == "bhmg,bhmgd->bhmd":
            weights = operands[0]
            first = state["block"]
            # The chunk slots are `k_sel * S` long and the window is
            # `MAX_LOCAL`, which is not a multiple of the chunk length.
            is_chunk = weights.shape[-1] % S == 0
            for t in samples:
                if first <= t < first + state["block_rows"]:
                    detail.setdefault(t, {})[
                        "chunk_w" if is_chunk else "window_w"
                    ] = weights[:, :, t - first, :].clone()
        return out

    def recording_maximum(a, b, **kwargs):
        out = real_maximum(a, b, **kwargs)
        first = state["block"]
        for t in samples:
            if first <= t < first + state["block_rows"]:
                detail.setdefault(t, {})["shift"] = out[:, :, t - first, :].clone()
        return out

    torch.einsum = recording_einsum
    torch.maximum = recording_maximum
    torch.topk = recording_topk
    try:
        out, shared = attn(h_in, None)
    finally:
        torch.einsum = real_einsum
        torch.maximum = real_maximum
        torch.topk = real_topk
        attn._summaries, attn._calibrated, attn._select = original
        for handle in handles:
            handle.remove()

    rec["out"] = out
    rec["attn_out"] = rec["o_proj_in"]
    rec["k"] = shared.k
    rec["v"] = shared.v
    rec["scores"] = shared.scores
    rec["indices"] = shared.indices
    rec["q"] = hope_calls[0][1]
    rec["detail"] = detail
    return rec


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_hils_layer_oracle"
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(20261111)
    torch.set_grad_enabled(False)
    torch.set_num_threads(12)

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

    if config.layer_kinds[LAYER] != "hils":
        raise SystemExit("layer %d is not a HiLS layer in this checkpoint" % LAYER)

    generator = torch.Generator().manual_seed(7)
    ids = torch.randint(258, 4096, (1, TOKENS), generator=generator)

    # The layer input, from the real model: the residual after layers 0..2, with
    # `norm1` of layer 3 applied, which is what `HybridLayer.forward` hands to
    # `attn`.
    x = model.emb(ids)
    v_first = None
    for i in range(LAYER):
        x, _, v_first = model.layers[i](x, None, v_first=v_first)
    h_in = model.layers[LAYER].norm1(x)

    attn = model.layers[LAYER].attn
    if attn.mode != "full":
        raise SystemExit("layer %d is mode %r, not 'full'" % (LAYER, attn.mode))

    k_sel = min(TOPK, -(-TOKENS // S))
    prefix = None
    for length in CASE_LENGTHS:
        case = "t%d" % length
        samples = tuple(t for t in SAMPLE_QUERIES if t < length)
        rec = run_and_record(attn, h_in[:, :length], samples)

        write_tensor(out_dir, case, "h_in", h_in[0, :length])
        write_tensor(out_dir, case, "q_head", rec["q_proj_out"][0])
        write_tensor(out_dir, case, "k_head", rec["k_proj_out"][0])
        write_tensor(out_dir, case, "q", rec["q"][0])
        write_tensor(out_dir, case, "k", rec["k"][0])
        write_tensor(out_dir, case, "v", rec["v"][0])
        write_tensor(out_dir, case, "q_cal", rec["q_cal"][0])

        # Only the chunks that are complete. `_summaries` also summarises a
        # padded tail chunk; the decode path never does, and it is never
        # selectable, so the two agree at inference (spec section 10.4).
        complete = length // S
        write_tensor(out_dir, case, "k_sum", rec["k_summary"][0, :, :complete])
        write_tensor(out_dir, case, "b_sum", rec["b_summary"][0, :, :complete])
        write_tensor(out_dir, case, "k_sum_chunks", torch.tensor([complete]))

        write_tensor(out_dir, case, "all_scores", rec["all_scores"][0])
        write_tensor(out_dir, case, "scores", rec["scores"][0])
        write_tensor(out_dir, case, "indices", rec["indices"][0])
        write_tensor(out_dir, case, "attn_out", rec["attn_out"][0])
        write_tensor(out_dir, case, "out", rec["out"][0])

        lengths = torch.tensor([window_length(t) for t in range(length)],
                               dtype=torch.float32)
        write_tensor(out_dir, case, "window_len", lengths)
        rows = torch.full((SAMPLE_ROWS,), -1.0)
        rows[:len(samples)] = torch.tensor(samples, dtype=torch.float32)
        write_tensor(out_dir, case, "samples", rows)

        # One row per sampled query, so the check indexes by row and needs no
        # name built from a number.
        logits_rows = torch.zeros(SAMPLE_ROWS, H, k_sel * S + MAX_LOCAL)
        chunk_w_rows = torch.zeros(SAMPLE_ROWS, H, k_sel * S)
        window_w_rows = torch.zeros(SAMPLE_ROWS, H, MAX_LOCAL)
        shift_rows = torch.zeros(SAMPLE_ROWS, H)
        for row, t in enumerate(samples):
            d = rec["detail"][t]
            logits_rows[row] = d["logits"][0]
            chunk_w_rows[row] = d["chunk_w"][0]
            window_w_rows[row] = d["window_w"][0]
            shift_rows[row] = d["shift"][0].reshape(H)
        # Head-major, like every other per-head fixture here, so a row of
        # samples is one contiguous run inside a head.
        write_tensor(out_dir, case, "logits_samples",
                     logits_rows.permute(1, 0, 2))
        write_tensor(out_dir, case, "chunk_w_samples",
                     chunk_w_rows.permute(1, 0, 2))
        write_tensor(out_dir, case, "window_w_samples",
                     window_w_rows.permute(1, 0, 2))
        write_tensor(out_dir, case, "shift_samples",
                     shift_rows.permute(1, 0))

        # Whether the shorter case really is the longer one's prefix, so the check
        # can compare one run against both.
        # `scores` and `indices` both hold `-inf` placeholders, and `torch.topk`
        # orders ties among them arbitrarily, so they are not compared here.
        carried = ("q", "k", "v", "q_cal", "attn_out", "out")
        if prefix is None:
            prefix = {name: leading(rec[name][0]) for name in carried}
        else:
            worst = 0.0
            for name in carried:
                worst = max(
                    worst,
                    (prefix[name] - leading(rec[name][0])).abs().max().item(),
                )
            print("the two reference runs agree on the %d-position prefix to %.3g"
                  % (CASE_LENGTHS[0], worst))

        print("%s: %d positions, %d chunks (%d complete), k_sel=%d, out[0]=%.9g"
              % (case, length, -(-length // S), complete, k_sel,
                 rec["out"].reshape(-1)[0].item()))

    print("wrote the fixture to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
