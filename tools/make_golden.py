#!/usr/bin/env python3
"""Sinh "golden logits" từ HuggingFace để kiểm chứng engine Rust.

Đây là bước không được bỏ (docs/B-v0-spec.md mục 14.2): engine chỉ được coi là
đúng khi logits trùng `transformers` trong ngưỡng cho phép.

    python tools/make_golden.py --model Qwen/Qwen3-0.6B \
        --out tests/fixtures/golden/qwen3-0.6b --positions 0,3,last

Cần: `transformers`, `torch`. File xuất ra:

    tokens.json        {"ids": [...]}
    meta.json          {"model": ..., "dtype": ..., "shape": [L, V], ...}
    logits_pos_N.bin   f32 little-endian, V phần tử
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="Xin chào, mình là một trợ lý nhỏ.")
    ap.add_argument("--dtype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--positions", default="last", help="vd: 0,3,last")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = torch.float32 if args.dtype == "f32" else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch_dtype, device_map="cpu"
    ).eval()

    enc = tok(args.prompt, return_tensors="pt")
    ids = enc["input_ids"][0].tolist()

    with torch.no_grad():
        out = model(**enc, use_cache=False)
    logits = out.logits[0].float().cpu().numpy()  # [L, V]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "tokens.json").write_text(
        json.dumps({"ids": ids}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    positions: List[int] = []
    for p in args.positions.split(","):
        p = p.strip()
        if p == "last":
            positions.append(len(ids) - 1)
        elif p.isdigit():
            idx = int(p)
            if idx >= len(ids):
                raise SystemExit(f"vị trí {idx} vượt độ dài {len(ids)}")
            positions.append(idx)

    for pos in positions:
        arr = np.ascontiguousarray(logits[pos], dtype="<f4")
        name = f"logits_pos_{pos}.bin"
        (out_dir / name).write_bytes(arr.tobytes())
        print(f"· {name}: {arr.size} phần tử, logit max = {float(arr.max()):.4f}")

    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "dtype": args.dtype,
                "prompt": args.prompt,
                "shape": [int(logits.shape[0]), int(logits.shape[1])],
                "positions": positions,
                "byte_order": "little",
                "float": "f32",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"· xong: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
