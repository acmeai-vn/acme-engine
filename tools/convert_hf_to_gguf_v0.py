#!/usr/bin/env python3
"""Chuyển checkpoint HuggingFace → GGUF cho engine v0.

Khác với `convert_hf_to_gguf.py` của llama.cpp: script này **không hoán vị**
trọng số q/k và **giữ nguyên quy ước RoPE của HuggingFace** (half-split).
Nhờ vậy logits của engine khớp trực tiếp với `transformers` — thứ được dùng
làm oracle để kiểm chứng (xem docs/B-v0-spec.md mục 5.2 và 14.2).

Ví dụ:

    python tools/convert_hf_to_gguf_v0.py \
        --model Qwen/Qwen3-0.6B \
        --out models/qwen3-0.6b-f16.gguf \
        --dtype f16 --verify

Chỉ cần `numpy` và `safetensors` (không cần torch).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Hằng số GGUF
# ---------------------------------------------------------------------------

MAGIC = b"GGUF"
VERSION = 3

T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

# ggml type
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0, GGML_Q4_K, GGML_Q6_K, GGML_BF16 = 0, 1, 2, 8, 12, 14, 30
QK = 32
QK_K = 256

DTYPE_TO_GGML = {
    "f32": GGML_F32,
    "f16": GGML_F16,
    "q4_0": GGML_Q4_0,
    "q8_0": GGML_Q8_0,
    "q4_k": GGML_Q4_K,
    "q6_k": GGML_Q6_K,
}

# tên tensor của HuggingFace → tên trong GGUF
SIMPLE_RENAMES = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}

LAYER_RENAMES = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def gguf_name(hf_name: str) -> Optional[str]:
    """Đổi tên tensor HF sang GGUF; trả None nếu không nhận ra."""
    if hf_name in SIMPLE_RENAMES:
        return SIMPLE_RENAMES[hf_name]
    marker = "model.layers."
    if hf_name.startswith(marker):
        rest = hf_name[len(marker):]
        idx_text, _, tail = rest.partition(".")
        if not idx_text.isdigit():
            return None
        short = LAYER_RENAMES.get(tail)
        if short is None:
            return None
        return f"blk.{idx_text}.{short}"
    return None


# ---------------------------------------------------------------------------
# Đọc checkpoint
# ---------------------------------------------------------------------------


def load_config(model_dir: Path) -> Dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise SystemExit(f"không thấy {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_checkpoint_tensors(model_dir: Path) -> Iterator[Tuple[str, np.ndarray]]:
    """Sinh (tên tensor, mảng float32) từ mọi file safetensors trong thư mục."""
    try:
        from safetensors import safe_open
    except ImportError:
        raise SystemExit(
            "cần thư viện `safetensors` (pip install safetensors numpy)"
        )

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"không thấy file .safetensors nào trong {model_dir}")

    # Ưu tiên torch: nó hiểu bf16 (Qwen3) mà numpy thường không hiểu.
    framework = "np"
    try:
        import torch  # noqa: F401

        framework = "pt"
    except ImportError:
        pass

    for path in files:
        with safe_open(str(path), framework=framework) as f:
            for name in f.keys():
                arr = f.get_tensor(name)
                if framework == "pt":
                    yield name, arr.detach().to("cpu", dtype=__import__("torch").float32).numpy()
                else:
                    yield name, to_float32(np.asarray(arr))


def to_float32(arr: np.ndarray) -> np.ndarray:
    """Đưa mọi dtype (kể cả bf16) về float32."""
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)

    # bfloat16: numpy chưa có kiểu này → đọc thô qua uint16, dịch trái 16 bit.
    if arr.dtype == np.uint16 or str(arr.dtype) in ("bfloat16", "torch.bfloat16"):
        raw = arr.view(np.uint16).astype(np.uint32) << 16
        return raw.view(np.float32)

    return arr.astype(np.float32)


# ---------------------------------------------------------------------------
# Ghi GGUF
# ---------------------------------------------------------------------------


class Writer:
    def __init__(self, fh):
        self.fh = fh
        self.pos = 0

    def raw(self, data: bytes) -> None:
        self.fh.write(data)
        self.pos += len(data)

    def u32(self, v: int) -> None:
        self.raw(struct.pack("<I", v))

    def u64(self, v: int) -> None:
        self.raw(struct.pack("<Q", v))

    def u8(self, v: int) -> None:
        self.raw(struct.pack("<B", v))

    def f32(self, v: float) -> None:
        self.raw(struct.pack("<f", v))

    def string(self, s: str) -> None:
        b = s.encode("utf-8")
        self.u64(len(b))
        self.raw(b)

    def value(self, v: Any) -> None:
        """Ghi một giá trị metadata kèm mã kiểu."""
        if isinstance(v, bool):
            self.u32(T_BOOL)
            self.u8(1 if v else 0)
        elif isinstance(v, int):
            self.u32(T_UINT32)
            self.u32(v)
        elif isinstance(v, float):
            self.u32(T_FLOAT32)
            self.f32(v)
        elif isinstance(v, str):
            self.u32(T_STRING)
            self.string(v)
        elif isinstance(v, (list, tuple)):
            self.u32(T_ARRAY)
            self._array(v)
        else:
            raise TypeError(f"không ghi được metadata kiểu {type(v)}")

    def _array(self, items: List[Any]) -> None:
        if not items:
            # GGUF không có mảng rỗng "không kiểu" — dùng mảng chuỗi rỗng.
            self.u32(T_STRING)
            self.u64(0)
            return
        first = items[0]
        if isinstance(first, bool):
            self.u32(T_BOOL)
            self.u64(len(items))
            for x in items:
                self.u8(1 if x else 0)
        elif isinstance(first, int):
            self.u32(T_INT32)
            self.u64(len(items))
            for x in items:
                self.raw(struct.pack("<i", int(x)))
        elif isinstance(first, float):
            self.u32(T_FLOAT32)
            self.u64(len(items))
            for x in items:
                self.f32(float(x))
        else:
            self.u32(T_STRING)
            self.u64(len(items))
            for x in items:
                self.string(str(x))


def align_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) & ~(alignment - 1)


def read_tokenizer(model_dir: Path) -> Optional[Dict[str, Any]]:
    """Đọc tokenizer.json → tokens / merges / token_type. Trả None nếu không có."""
    path = model_dir / "tokenizer.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        tj = json.load(f)

    model = tj.get("model") or {}
    vocab = model.get("vocab")
    merges = model.get("merges") or []

    added = tj.get("added_tokens", []) or []
    added_max = max((a["id"] for a in added if isinstance(a.get("id"), int)), default=-1)

    if isinstance(vocab, dict):
        vocab_max = max((int(idx) for idx in vocab.values()), default=-1)
        size = max(vocab_max, added_max) + 1
        tokens = [""] * size
        for tok, idx in vocab.items():
            tokens[int(idx)] = tok
    elif isinstance(vocab, list):
        size = max(len(vocab) - 1, added_max) + 1
        tokens = list(vocab) + [""] * max(0, size - len(vocab))
    else:
        return None

    # merges có thể là "a b" hoặc ["a", "b"]
    flat_merges: List[str] = []
    for m in merges:
        if isinstance(m, str):
            flat_merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            flat_merges.append(f"{m[0]} {m[1]}")

    # token_type: 1 = normal, 3 = control, 4 = user_defined (bao gồm cả added_tokens ngoài vocab chính)
    token_type = [1] * len(tokens)
    for item in added:
        tid = item.get("id")
        if isinstance(tid, int) and 0 <= tid < len(tokens):
            content = item.get("content")
            if isinstance(content, str):
                tokens[tid] = content
            token_type[tid] = 4 if not item.get("special", False) else 3

    return {
        "tokens": tokens,
        "merges": flat_merges,
        "token_type": token_type,
    }


def build_metadata(cfg: Dict[str, Any], tok: Optional[Dict[str, Any]], names: List[str]) -> List[Tuple[str, Any]]:
    arch = cfg.get("model_type") or "llama"
    heads = int(cfg.get("num_attention_heads") or 0)
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    d_model = int(cfg.get("hidden_size") or 0)
    head_dim = int(cfg.get("head_dim") or (d_model // heads if heads else 0))

    has_qk_norm = any(n.endswith("attn_q_norm.weight") for n in names)
    tied = bool(cfg.get("tie_word_embeddings", "output.weight" not in names))

    rope_theta = cfg.get("rope_theta")
    if rope_theta is None:
        rope_theta = (cfg.get("rope_scaling") or {}).get("rope_theta", 10000.0)

    md: List[Tuple[str, Any]] = [
        ("general.architecture", arch),
        ("general.name", str(cfg.get("_name_or_path") or "converted")),
        ("general.alignment", 32),
        (f"{arch}.block_count", int(cfg.get("num_hidden_layers") or 0)),
        (f"{arch}.embedding_length", d_model),
        (f"{arch}.feed_forward_length", int(cfg.get("intermediate_size") or 0)),
        (f"{arch}.attention.head_count", heads),
        (f"{arch}.attention.head_count_kv", kv_heads),
        (f"{arch}.attention.key_length", head_dim),
        (f"{arch}.attention.value_length", head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", float(cfg.get("rms_norm_eps") if cfg.get("rms_norm_eps") is not None else 1e-5)),
        (f"{arch}.rope.freq_base", float(rope_theta)),
        (f"{arch}.rope.dimension_count", head_dim),
        (f"{arch}.context_length", int(cfg.get("max_position_embeddings") or 2048)),
        (f"{arch}.vocab_size", int(cfg.get("vocab_size") or (len(tok["tokens"]) if tok else 0))),
        (f"{arch}.attention.qk_norm", has_qk_norm),
        (f"{arch}.tie_word_embeddings", tied),
    ]

    if tok:
        ids = {t: i for i, t in enumerate(tok["tokens"])}
        eos = next(
            (ids[t] for t in ("<|im_end|>", "<|endoftext|>", "</s>", "<|end_of_text|>") if t in ids),
            2,
        )
        bos = next(
            (ids[t] for t in ("<|endoftext|>", "<s>", "<|im_start|>") if t in ids),
            1,
        )
        md += [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.tokens", tok["tokens"]),
            ("tokenizer.ggml.merges", tok["merges"]),
            ("tokenizer.ggml.token_type", tok["token_type"]),
            ("tokenizer.ggml.bos_token_id", bos),
            ("tokenizer.ggml.eos_token_id", eos),
        ]
    return md


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Lượng tử hoá tensor sang Q8_0 (34 byte/khối 32 phần tử, ties-away, clamp [-127, 127])."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, QK)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d_f16 = (amax / 127.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    scaled = flat * inv_d
    # Làm tròn ties-away chuẩn C/Rust round() thay vì banker's rounding của np.round().
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    qs = np.clip(rounded, -127.0, 127.0).astype(np.int8)

    d_bytes = d_f16.astype("<f2").view(np.uint8).reshape(-1, 2)
    q_bytes = qs.view(np.uint8).reshape(-1, QK)
    return np.ascontiguousarray(np.concatenate([d_bytes, q_bytes], axis=1)).tobytes()


def quantize_q4_0(arr: np.ndarray) -> bytes:
    """Lượng tử hoá tensor sang Q4_0 chuẩn GGML (18 byte/khối, low=0..16, high=16..32)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, QK)
    idx = np.argmax(np.abs(flat), axis=1)
    max_val = flat[np.arange(flat.shape[0]), idx][:, None]
    d_f16 = np.where(max_val == 0.0, 0.0, max_val / -8.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)

    q0 = np.clip(np.floor(flat[:, :16] * inv_d + 8.5), 0.0, 15.0).astype(np.uint8)
    q1 = np.clip(np.floor(flat[:, 16:] * inv_d + 8.5), 0.0, 15.0).astype(np.uint8)
    packed = (q0 | (q1 << 4)).astype(np.uint8)

    d_bytes = d_f16.astype("<f2").view(np.uint8).reshape(-1, 2)
    return np.ascontiguousarray(np.concatenate([d_bytes, packed], axis=1)).tobytes()


def _ties_away_round(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_q4_k(arr: np.ndarray) -> bytes:
    """Lượng tử hoá tensor sang Q4_K chuẩn GGML (144 byte/256 phần tử)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, QK_K)
    n_blocks = flat.shape[0]
    subs = flat.reshape(n_blocks, 8, 32)
    min_v = np.minimum(np.min(subs, axis=2), 0.0)
    max_v = np.max(subs, axis=2)
    sub_scales = np.maximum((max_v - min_v) / 15.0, 0.0)
    sub_mins = np.maximum(-min_v, 0.0)

    d_f16 = (np.max(sub_scales, axis=1, keepdims=True) / 63.0).astype(np.float16)
    dmin_f16 = (np.max(sub_mins, axis=1, keepdims=True) / 63.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    dmin = dmin_f16.astype(np.float32)

    inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    inv_dm = np.where(dmin != 0.0, 1.0 / np.where(dmin != 0.0, dmin, 1.0), 0.0)
    sc_q = np.clip(_ties_away_round(sub_scales * inv_d), 0.0, 63.0).astype(np.uint8)
    m_q = np.clip(_ties_away_round(sub_mins * inv_dm), 0.0, 63.0).astype(np.uint8)

    scales_packed = np.zeros((n_blocks, 12), dtype=np.uint8)
    for j in range(4):
        scales_packed[:, j] = (sc_q[:, j] & 0x3F) | ((sc_q[:, j + 4] & 0x30) << 2)
        scales_packed[:, j + 4] = (m_q[:, j] & 0x3F) | ((m_q[:, j + 4] & 0x30) << 2)
        scales_packed[:, j + 8] = (sc_q[:, j + 4] & 0x0F) | ((m_q[:, j + 4] & 0x0F) << 4)

    eff_d = (d * sc_q.astype(np.float32))[:, :, None]
    eff_m = (dmin * m_q.astype(np.float32))[:, :, None]
    inv_eff = np.where(eff_d != 0.0, 1.0 / np.where(eff_d != 0.0, eff_d, 1.0), 0.0)
    q_sub = np.clip(_ties_away_round((subs + eff_m) * inv_eff), 0.0, 15.0).astype(np.uint8)
    q_groups = q_sub.reshape(n_blocks, 4, 2, 32)
    qs = (q_groups[:, :, 0, :] | (q_groups[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    d_bytes = d_f16.astype("<f2").view(np.uint8).reshape(n_blocks, 2)
    dmin_bytes = dmin_f16.astype("<f2").view(np.uint8).reshape(n_blocks, 2)
    return np.ascontiguousarray(np.concatenate([d_bytes, dmin_bytes, scales_packed, qs], axis=1)).tobytes()


def quantize_q6_k(arr: np.ndarray) -> bytes:
    """Lượng tử hoá tensor sang Q6_K chuẩn GGML (210 byte/256 phần tử, d nằm cuối)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, QK_K)
    n_blocks = flat.shape[0]
    subs = flat.reshape(n_blocks, 16, 16)
    ideal_scales = np.max(np.abs(subs), axis=2) / 31.0

    d_f16 = (np.max(ideal_scales, axis=1, keepdims=True) / 127.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    isc = np.clip(_ties_away_round(ideal_scales * inv_d), -127.0, 127.0).astype(np.int8)

    eff_d = (d * isc.astype(np.float32))[:, :, None]
    inv_eff = np.where(eff_d != 0.0, 1.0 / np.where(eff_d != 0.0, eff_d, 1.0), 0.0)
    q_u6 = np.clip(_ties_away_round(subs * inv_eff + 32.0), 0.0, 63.0).astype(np.uint8).reshape(n_blocks, 256)

    ql = np.zeros((n_blocks, 128), dtype=np.uint8)
    qh = np.zeros((n_blocks, 64), dtype=np.uint8)
    for n_idx in range(2):
        yb = n_idx * 128
        qlb = n_idx * 64
        qhb = n_idx * 32
        u1 = q_u6[:, yb : yb + 32]
        u2 = q_u6[:, yb + 32 : yb + 64]
        u3 = q_u6[:, yb + 64 : yb + 96]
        u4 = q_u6[:, yb + 96 : yb + 128]
        ql[:, qlb : qlb + 32] = (u1 & 0x0F) | ((u3 & 0x0F) << 4)
        ql[:, qlb + 32 : qlb + 64] = (u2 & 0x0F) | ((u4 & 0x0F) << 4)
        qh[:, qhb : qhb + 32] = (
            (u1 >> 4) & 3
        ) | (((u2 >> 4) & 3) << 2) | (((u3 >> 4) & 3) << 4) | (((u4 >> 4) & 3) << 6)

    sc_bytes = isc.view(np.uint8).reshape(n_blocks, 16)
    d_bytes = d_f16.astype("<f2").view(np.uint8).reshape(n_blocks, 2)
    return np.ascontiguousarray(np.concatenate([ql, qh, sc_bytes, d_bytes], axis=1)).tobytes()


def _fallback_for_in_dim(gname: str, want: str, in_dim: int) -> str:
    if want in ("q4_k", "q6_k") and in_dim % QK_K != 0:
        if in_dim % QK == 0:
            fb = "q8_0" if want == "q6_k" else "q4_0"
            print(f"· cảnh báo  : {gname} in_dim={in_dim} % {QK_K} != 0 → fallback {want} -> {fb}")
            return fb
        print(f"· cảnh báo  : {gname} in_dim={in_dim} % {QK} != 0 → giữ f16")
        return "f16"
    if want in ("q8_0", "q4_0") and in_dim % QK != 0:
        print(f"· cảnh báo  : {gname} in_dim={in_dim} % {QK} != 0 → giữ f16")
        return "f16"
    return want


def _layer_idx(gname: str) -> Optional[int]:
    if not gname.startswith("blk."):
        return None
    head = gname[4:].split(".", 1)[0]
    return int(head) if head.isdigit() else None


def choose_tensor_dtype(
    gname: str, shape: Tuple[int, ...], req_dtype: str, embed_type: Optional[str]
) -> str:
    """Quy tắc chọn kiểu tensor theo docs/B-v1-spec.md §5.4 & B-v2-spec.md §5.1, §5.3."""
    if req_dtype in ("f16", "f32"):
        return req_dtype

    in_dim = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    if gname.endswith("_norm.weight") or len(shape) == 1:
        return "f32"
    if gname in ("token_embd.weight", "output.weight"):
        default_emb = "q6_k" if req_dtype in ("q4_k_m", "q6_k") else "f16"
        return _fallback_for_in_dim(gname, embed_type or default_emb, in_dim)

    if req_dtype == "q4_k_m":
        if gname.endswith(".attn_v.weight"):
            want = "q6_k"
        elif gname.endswith(".ffn_down.weight"):
            idx = _layer_idx(gname)
            want = "q6_k" if idx is not None and idx % 2 == 0 else "q4_k"
        else:
            want = "q4_k"
    else:
        want = req_dtype
    return _fallback_for_in_dim(gname, want, in_dim)


def encode_tensor(arr: np.ndarray, dtype_name: str) -> Tuple[int, bytes]:
    f32 = to_float32(arr)
    if dtype_name == "f32":
        return GGML_F32, np.ascontiguousarray(f32, dtype="<f4").tobytes()
    if dtype_name == "f16":
        return GGML_F16, np.ascontiguousarray(f32.astype("<f2")).tobytes()
    if dtype_name == "q8_0":
        return GGML_Q8_0, quantize_q8_0(f32)
    if dtype_name == "q4_0":
        return GGML_Q4_0, quantize_q4_0(f32)
    if dtype_name == "q4_k":
        return GGML_Q4_K, quantize_q4_k(f32)
    if dtype_name == "q6_k":
        return GGML_Q6_K, quantize_q6_k(f32)
    raise ValueError(f"dtype không hỗ trợ: {dtype_name}")


def convert(args: argparse.Namespace) -> None:
    model_dir = Path(args.model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_config(model_dir)
    tok = read_tokenizer(model_dir)
    if getattr(args, "pad_vocab", False) and tok is not None:
        vocab_size = int(cfg.get("vocab_size") or len(tok["tokens"]))
        cur = len(tok["tokens"])
        if cur < vocab_size:
            for idx in range(cur, vocab_size):
                tok["tokens"].append(f"<|extra_pad_{idx}|>")
                tok["token_type"].append(3)
            print(f"· pad-vocab : {cur} → {vocab_size} tokens")

    # Thu thập tensor f32 trước để kiểm tra tie embedding, sau đó mới mã hoá đích.
    raw_tensors: List[Tuple[str, np.ndarray]] = []
    skipped: List[str] = []
    for hf_name, arr in iter_checkpoint_tensors(model_dir):
        gname = gguf_name(hf_name)
        if gname is None:
            skipped.append(hf_name)
            continue
        raw_tensors.append((gname, np.ascontiguousarray(to_float32(arr))))

    if not raw_tensors:
        raise SystemExit("không đổi được tên tensor nào — kiểm tra kiến trúc")

    # Tie embedding: bỏ output.weight nếu trùng token_embd TRƯỚC khi dựng metadata
    # để tie_word_embeddings khớp 100% với tập tensor thực ghi.
    by_name = {n: i for i, (n, _) in enumerate(raw_tensors)}
    if "output.weight" in by_name and "token_embd.weight" in by_name:
        o = raw_tensors[by_name["output.weight"]][1]
        e = raw_tensors[by_name["token_embd.weight"]][1]
        if o.shape == e.shape and np.array_equal(o, e):
            raw_tensors.pop(by_name["output.weight"])
            print("· output.weight trùng token_embd → bỏ (tie_word_embeddings)")

    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    for gname, arr in raw_tensors:
        tdtype = choose_tensor_dtype(gname, arr.shape, args.dtype, args.embed_type)
        ggml_ty, raw_bytes = encode_tensor(arr, tdtype)
        tensors.append((gname, tuple(int(d) for d in arr.shape), ggml_ty, raw_bytes))

    names = [n for n, _, _, _ in tensors]
    metadata = build_metadata(cfg, tok, names)

    alignment = 32
    # tính offset dữ liệu
    offsets: List[int] = []
    cursor = 0
    for _, _, _, raw_bytes in tensors:
        cursor = align_up(cursor, alignment)
        offsets.append(cursor)
        cursor += len(raw_bytes)
    data_bytes = cursor

    with out_path.open("wb") as fh:
        w = Writer(fh)
        w.raw(MAGIC)
        w.u32(VERSION)
        w.u64(len(tensors))
        w.u64(len(metadata))
        for key, value in metadata:
            w.string(key)
            w.value(value)

        for (name, shape, ggml_ty, _), off in zip(tensors, offsets):
            w.string(name)
            w.u32(len(shape))
            # GGML ghi chiều nhanh nhất trước → đảo so với numpy
            for d in reversed(shape):
                w.u64(int(d))
            w.u32(ggml_ty)
            w.u64(off)

        data_start = align_up(w.pos, alignment)
        w.raw(b"\x00" * (data_start - w.pos))

        for (_, _, _, raw_bytes), off in zip(tensors, offsets):
            w.raw(b"\x00" * (off - (w.pos - data_start)))
            w.raw(raw_bytes)

        # đảm bảo đúng độ dài dữ liệu
        written = w.pos - data_start
        if written < data_bytes:
            w.raw(b"\x00" * (data_bytes - written))

    # ---- báo cáo ----
    total = sum(len(b) for _, _, _, b in tensors)
    print(f"· kiến trúc : {metadata[0][1]}")
    print(f"· tensor    : {len(tensors)} ({total / 1e6:.1f} MB)")
    print(f"· dtype     : {args.dtype}")
    print(f"· file      : {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"· metadata  : {len(metadata)} key")
    for k, v in metadata:
        if isinstance(v, list):
            print(f"    - {k} = [array len={len(v)}]")
        else:
            print(f"    - {k} = {v}")
    if skipped:
        print(f"· bỏ qua    : {len(skipped)} tensor không nhận ra")
        for s in skipped[:5]:
            print(f"    - {s}")
    if tok is None:
        print("· cảnh báo  : không có tokenizer.json → file không chạy được, chỉ để test")

    if args.verify:
        verify(out_path, tensors, metadata, alignment)


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f, tag: int) -> None:
    fixed = {
        0: 1, 1: 1, 2: 2, 3: 2,
        4: 4, 5: 4, 6: 4, 7: 1,
        10: 8, 11: 8, 12: 8,
    }
    if tag in fixed:
        f.read(fixed[tag])
    elif tag == T_STRING:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif tag == T_ARRAY:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        if elem_type in fixed:
            f.seek(count * fixed[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(f, elem_type)
    else:
        raise AssertionError(f"kiểu metadata không hợp lệ trong verify: {tag}")


def verify(path: Path, tensors, metadata, alignment: int) -> None:
    """Đọc lại file vừa ghi và so byte từng tensor với bản gốc."""
    with path.open("rb") as f:
        assert f.read(4) == MAGIC, "magic sai"
        version = struct.unpack("<I", f.read(4))[0]
        assert version == VERSION, f"version {version}"
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        assert n_tensors == len(tensors), "số tensor lệch"
        assert n_kv == len(metadata), "số metadata lệch"

        for _ in range(n_kv):
            _ = _read_gguf_str(f)
            tag = struct.unpack("<I", f.read(4))[0]
            _skip_gguf_val(f, tag)

        parsed_infos = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ty = struct.unpack("<I", f.read(4))[0]
            rel_off = struct.unpack("<Q", f.read(8))[0]
            parsed_infos.append((name, dims, ty, rel_off))

        data_start = align_up(f.tell(), alignment)
        for (parsed_name, parsed_dims, parsed_ty, rel_off), (orig_name, orig_shape, orig_ty, raw_want) in zip(parsed_infos, tensors):
            assert parsed_name == orig_name, f"tên tensor lệch: {parsed_name} vs {orig_name}"
            assert parsed_dims == [int(d) for d in reversed(orig_shape)], f"shape lệch ở {orig_name}"
            assert parsed_ty == orig_ty, f"kiểu tensor lệch ở {orig_name}: {parsed_ty} vs {orig_ty}"
            f.seek(data_start + rel_off)
            raw_got = f.read(len(raw_want))
            assert raw_got == raw_want, f"dữ liệu byte lệch ở tensor {orig_name}"

    print(f"· verify    : OK ({n_tensors} tensor khớp byte-for-byte, {n_kv} metadata)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HF → GGUF cho engine v0/v1/v2")
    ap.add_argument("--model", required=True, help="thư mục chứa config.json + *.safetensors")
    ap.add_argument("--out", required=True, help="đường dẫn .gguf đầu ra")
    ap.add_argument(
        "--dtype",
        "--outtype",
        dest="dtype",
        choices=["f16", "f32", "q8_0", "q4_0", "q4_k", "q4_k_m", "q6_k"],
        default="f16",
    )
    ap.add_argument(
        "--embed-type",
        choices=["f16", "q8_0", "q4_0", "q6_k"],
        default=None,
    )
    ap.add_argument("--pad-vocab", action="store_true", help="đệm tokenizer.ggml.tokens tới vocab_size cho khớp llama.cpp")
    ap.add_argument("--verify", action="store_true", help="đọc lại và kiểm tra")
    args = ap.parse_args(argv)
    convert(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
