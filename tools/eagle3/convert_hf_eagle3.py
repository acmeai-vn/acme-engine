#!/usr/bin/env python3
"""Convert an official HuggingFace `LlamaForCausalLMEagle3` (SGLang / SpecForge) checkpoint
into Engine B's `MMEG` v1 binary sidecar (`.eagle3`).

Pure Python + NumPy reader for `model.safetensors` (no `safetensors` or `transformers` package required).
Example:
    python engine/tools/eagle3/convert_hf_eagle3.py \\
        --src GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge \\
        --out qwen3-0.6b-specforge.eagle3 \\
        --cache-dir ./hf_eagle3_cache
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

MMEG_MAGIC = b"MMEG"
MMEG_VERSION = 1
MMEG_DTYPE_F16 = 1


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"cached: {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "acme-engine-converter/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0 and done % (16 * 1024 * 1024) < len(chunk):
                print(f"  {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB")
    tmp.replace(dst)
    print(f"saved: {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")


def load_safetensors_raw(path: Path) -> tuple[dict, memoryview]:
    data = path.read_bytes()
    hdr_len = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    body = memoryview(data)[8 + hdr_len :]
    return hdr, body


def bf16_bytes_to_f32(raw: bytes | memoryview) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def read_tensor_f32(hdr: dict, body: memoryview, name: str) -> np.ndarray:
    if name not in hdr:
        raise KeyError(f"Missing tensor `{name}` in safetensors")
    info = hdr[name]
    a, b = info["data_offsets"]
    raw = body[a:b]
    dt = info["dtype"]
    shape = tuple(info["shape"])
    if dt == "BF16":
        arr = bf16_bytes_to_f32(raw)
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dt == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    else:
        raise ValueError(f"Unsupported float dtype `{dt}` for `{name}`")
    return arr.reshape(shape)


def read_tensor_int(hdr: dict, body: memoryview, name: str) -> np.ndarray:
    info = hdr[name]
    a, b = info["data_offsets"]
    raw = body[a:b]
    dt = info["dtype"]
    shape = tuple(info["shape"])
    if dt == "I64":
        return np.frombuffer(raw, dtype="<i8").reshape(shape).astype(np.int64)
    if dt == "I32":
        return np.frombuffer(raw, dtype="<i4").reshape(shape).astype(np.int64)
    raise ValueError(f"Unsupported int dtype `{dt}` for `{name}`")


def to_f16_bytes(arr: np.ndarray, expect_shape: tuple[int, ...], name: str) -> bytes:
    if tuple(arr.shape) != expect_shape:
        raise ValueError(f"{name}: shape {arr.shape} != expected {expect_shape}")
    clipped = np.clip(arr, -65504.0, 65504.0)
    return clipped.astype("<f2").tobytes()


def to_f32_bytes(arr: np.ndarray, expect_shape: tuple[int, ...], name: str) -> bytes:
    if tuple(arr.shape) != expect_shape:
        raise ValueError(f"{name}: shape {arr.shape} != expected {expect_shape}")
    return arr.astype("<f4").tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF LlamaForCausalLMEagle3 to MMEG v1 (.eagle3)")
    ap.add_argument("--src", required=True, help="Local directory OR HuggingFace repo id")
    ap.add_argument("--out", required=True, help="Output .eagle3 file path")
    ap.add_argument("--target-layers", type=int, default=0, help="Target model num_hidden_layers (auto from config if 0)")
    ap.add_argument("--tap-layers", default="", help="Override comma-separated 0-indexed post_ffn layer ids, e.g. 1,13,24")
    ap.add_argument("--d2t-mode", choices=["offset", "direct"], default="offset", help="SGLang/SpecForge uses offset mode")
    ap.add_argument("--cache-dir", default="", help="Directory to cache downloaded HF files")
    args = ap.parse_args()

    src_path = Path(args.src)
    if src_path.is_dir():
        model_dir = src_path
    else:
        base_cache = Path(args.cache_dir) if args.cache_dir else Path(tempfile.gettempdir()) / "mm_eagle3_hf"
        safe_name = args.src.replace("/", "__")
        model_dir = base_cache / safe_name
        download_file(f"https://huggingface.co/{args.src}/resolve/main/config.json", model_dir / "config.json")
        download_file(
            f"https://huggingface.co/{args.src}/resolve/main/model.safetensors",
            model_dir / "model.safetensors",
        )

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    d_model = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim") or (d_model // n_heads))
    draft_ffn = int(cfg["intermediate_size"])
    target_vocab = int(cfg["vocab_size"])
    draft_vocab = int(cfg.get("draft_vocab_size") or target_vocab)
    n_layers_target = args.target_layers or int(cfg.get("max_window_layers") or cfg.get("target_num_hidden_layers") or 0)
    if n_layers_target <= 0:
        raise ValueError("Could not infer target layer count from config.json; pass --target-layers")

    if args.tap_layers.strip():
        tap_layers = [int(x.strip()) for x in args.tap_layers.split(",")]
        if len(tap_layers) != 3:
            raise ValueError(f"--tap-layers must have exactly 3 integers, got {tap_layers}")
    else:
        # Official SGLang Qwen3 formula: layers_to_capture = [2, L//2, L-3] (pre-layer -> post_ffn = idx - 1)
        l_max = n_layers_target - 1
        tap_layers = [
            min(1, l_max),
            min(max(n_layers_target // 2 - 1, 0), l_max),
            min(max(n_layers_target - 4, 0), l_max),
        ]

    hdr, body = load_safetensors_raw(model_dir / "model.safetensors")
    print(f"loaded safetensors header: {len(hdr) - int('__metadata__' in hdr)} tensors")

    if "d2t" in hdr:
        d2t_raw = read_tensor_int(hdr, body, "d2t")
        if d2t_raw.shape != (draft_vocab,):
            raise ValueError(f"d2t shape {d2t_raw.shape} != ({draft_vocab},)")
        if args.d2t_mode == "offset":
            d2t = np.arange(draft_vocab, dtype=np.int64) + d2t_raw
        else:
            d2t = d2t_raw
    else:
        if draft_vocab != target_vocab:
            raise ValueError("Missing d2t tensor while draft_vocab != target_vocab")
        d2t = np.arange(draft_vocab, dtype=np.int64)

    if int(d2t.min()) < 0 or int(d2t.max()) >= target_vocab:
        raise ValueError(f"d2t out of bounds [0, {target_vocab}): min={d2t.min()}, max={d2t.max()}")

    qw = n_heads * head_dim
    kvw = n_kv_heads * head_dim

    fc_fuse = read_tensor_f32(hdr, body, "fc.weight")
    norm_emb = read_tensor_f32(hdr, body, "midlayer.input_layernorm.weight")
    norm_feat = read_tensor_f32(hdr, body, "midlayer.hidden_norm.weight")
    attn_q = read_tensor_f32(hdr, body, "midlayer.self_attn.q_proj.weight")
    attn_k = read_tensor_f32(hdr, body, "midlayer.self_attn.k_proj.weight")
    attn_v = read_tensor_f32(hdr, body, "midlayer.self_attn.v_proj.weight")
    attn_out = read_tensor_f32(hdr, body, "midlayer.self_attn.o_proj.weight")
    ffn_norm = read_tensor_f32(hdr, body, "midlayer.post_attention_layernorm.weight")
    ffn_gate = read_tensor_f32(hdr, body, "midlayer.mlp.gate_proj.weight")
    ffn_up = read_tensor_f32(hdr, body, "midlayer.mlp.up_proj.weight")
    ffn_down = read_tensor_f32(hdr, body, "midlayer.mlp.down_proj.weight")
    out_norm = read_tensor_f32(hdr, body, "norm.weight")
    lm_head = read_tensor_f32(hdr, body, "lm_head.weight")

    header = struct.pack(
        "<4s13I",
        MMEG_MAGIC,
        MMEG_VERSION,
        n_layers_target,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        draft_ffn,
        draft_vocab,
        target_vocab,
        tap_layers[0],
        tap_layers[1],
        tap_layers[2],
        MMEG_DTYPE_F16,
    )

    parts = [
        header,
        d2t.astype("<u4").tobytes(),
        to_f16_bytes(fc_fuse, (d_model, 3 * d_model), "fc.weight"),
        to_f32_bytes(norm_emb, (d_model,), "midlayer.input_layernorm.weight"),
        to_f32_bytes(norm_feat, (d_model,), "midlayer.hidden_norm.weight"),
        to_f16_bytes(attn_q, (qw, 2 * d_model), "midlayer.self_attn.q_proj.weight"),
        to_f16_bytes(attn_k, (kvw, 2 * d_model), "midlayer.self_attn.k_proj.weight"),
        to_f16_bytes(attn_v, (kvw, 2 * d_model), "midlayer.self_attn.v_proj.weight"),
        to_f16_bytes(attn_out, (d_model, qw), "midlayer.self_attn.o_proj.weight"),
        to_f32_bytes(ffn_norm, (d_model,), "midlayer.post_attention_layernorm.weight"),
        to_f16_bytes(ffn_gate, (draft_ffn, d_model), "midlayer.mlp.gate_proj.weight"),
        to_f16_bytes(ffn_up, (draft_ffn, d_model), "midlayer.mlp.up_proj.weight"),
        to_f16_bytes(ffn_down, (d_model, draft_ffn), "midlayer.mlp.down_proj.weight"),
        to_f32_bytes(out_norm, (d_model,), "norm.weight"),
        to_f16_bytes(lm_head, (draft_vocab, d_model), "lm_head.weight"),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join(parts))
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"exported {out_path} ({sz_mb:.2f} MB) | L_tgt={n_layers_target} d={d_model} "
        f"H={n_heads} Hkv={n_kv_heads} D={head_dim} ffn={draft_ffn} "
        f"V_d={draft_vocab}/{target_vocab} tap={tap_layers} d2t_mode={args.d2t_mode}"
    )
    print(f"d2t sample[0..8]={d2t[:8].tolist()} ... max={int(d2t.max())}")


if __name__ == "__main__":
    main()
