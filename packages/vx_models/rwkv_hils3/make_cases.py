"""Write the prompt fixture the model run and the tokenizer check read.

    python3 packages/vx_models/rwkv_hils3/make_cases.py target/rwkv_run

The oracle's report (`oracle_xpu_fp32.json` in /home/violetw/projects/rwkv-oracle)
holds, for every prompt it ran, the ids it fed the model, the text they decode
to, and the sixteen greedy ids it produced. `tests/rwkv_model_run.vx` and
`tests/tokenizer_roundtrip.vx` read the same ids from `cases.bin`, in the
layout the tokenizer check's header describes:

  i32 count
  per case: i32 name length, name bytes,
            i32 prompt length, prompt ids,
            i32 greedy length, greedy ids,
            i32 text length, text bytes,
            i32 reference-encode length, that many ids

The last field is the reference tokenizer's own `encode` of the case's text.
The oracle report does not record it, so it is written as an empty run when the
prompt is a text case whose ids *are* that encoding -- the tokenizer check then
compares the text's encoding with the prompt ids, which is the same comparison
-- and left empty for the bracket cases, whose prompts are reserved token ids
rather than the byte-level pieces of their text. The check counts what it
compared and says how many cases it could not.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ORACLE = Path("/home/violetw/projects/rwkv-oracle/oracle_xpu_fp32.json")


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "target/rwkv_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = json.loads(ORACLE.read_text())
    runs = doc["runs"]
    blob = bytearray(struct.pack("<i", len(runs)))
    for run in runs:
        name = run["case"].encode()
        ids = run["prompt_ids"]
        greedy = run["greedy_ids"]
        text = run["prompt_text"].encode()
        # A text case's ids and its text agree, so the encoding is known to be
        # the ids. The synthetic cases -- Dyck and bracket prompts -- are id
        # sequences, not the tokenizer's answer for their text, and the oracle
        # report does not carry what that answer was.
        encodable = "dyck" not in run["case"] and "brackets" not in run["case"]
        reference = ids if encodable else []
        blob += struct.pack("<i", len(name)) + name
        blob += struct.pack("<i", len(ids)) + struct.pack(f"<{len(ids)}i", *ids)
        blob += struct.pack("<i", len(greedy)) + struct.pack(f"<{len(greedy)}i", *greedy)
        blob += struct.pack("<i", len(text)) + text
        blob += struct.pack("<i", len(reference)) + struct.pack(f"<{len(reference)}i", *reference)
    (out_dir / "cases.bin").write_bytes(bytes(blob))
    print("wrote %s/cases.bin: %d cases" % (out_dir, len(runs)))


if __name__ == "__main__":
    main()
