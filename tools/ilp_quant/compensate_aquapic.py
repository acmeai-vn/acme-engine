"""Offline input-wise error compensation (AquaPIC / block-Cholesky GPTQ) for GGUF.

Implements layer-by-layer streaming activation collection (on-policy, passing
quantized layer outputs forward) with:
  1. Block-level Cholesky GPTQ error propagation matched to each tensor's exact
     GGUF quantization block size (`32` for q4_0/iq4_nl/q5_0/q8_0, `256` for
     q4_k/q6_k) using bit-exact `quant_sim.quant_dequant`.
  2. Optional AquaPIC Hessian-weighted per-block pre-scale search (`--scale-search`)
     minimizing local output reconstruction error before locking each block.
  3. Zero runtime overhead and zero GGUF format changes: saves compensated
     pre-quantized `F32` tensors into a temporary GGUF and invokes
     `engine quantize --plan <plan.json> --verify`.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_fisher import DEFAULT_CALIB_TEXTS, hf_to_gguf_name, load_calib_texts  # noqa: E402
from quant_sim import QK, QK_K, quant_dequant  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0

EXTRA_CALIB_TEXTS = [
    "To solve a linear system efficiently on a modern CPU, block matrix algorithms keep tiles inside L2 cache to maximize data reuse and avoid memory stalls.",
    "Một hệ thống suy luận mô hình ngôn ngữ lớn cần cân bằng giữa độ chính xác, băng thông bộ nhớ, dung lượng bộ đệm KV và độ trễ sinh token đầu tiên.",
    "In computer architecture, SIMD instructions such as AVX-512 VNNI execute dot products of packed 8-bit integers in a single clock cycle per vector lane.",
    "Thuật toán nén trọng số sau huấn luyện dựa trên ma trận Hessian thực nghiệm giúp bù trừ sai số lượng tử hoá giữa các cột liên tiếp trong cùng một ma trận.",
    "def mergesort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    left = mergesort(xs[:mid])\n    right = mergesort(xs[mid:])\n    out, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
    "When designing a Vulkan compute shader for RDNA3 GPUs, Wave32 subgroups and 128-bit uvec4 buffer loads help saturate integrated memory bandwidth.",
    "Khi lượng tử hoá một mô hình có embedding gắn kết với đầu ra lm_head, cần bảo vệ bảng tra cứu token đầu vào để tránh làm méo biểu diễn ngữ nghĩa ngay từ tầng đầu.",
    "Probability theory models uncertainty using random variables, expectations, variance, and KL divergence between teacher and student predictive distributions.",
]

# Scalar byte sizes for GGUF metadata value types (excluding string=8, array=9).
_GGUF_SCALAR_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}

_GGML_BLOCK_SPECS: dict[int, tuple[int, int]] = {
    0: (1, 4),      # f32
    1: (1, 2),      # f16
    2: (32, 18),    # q4_0
    3: (32, 20),    # q4_1
    6: (32, 22),    # q5_0
    7: (32, 24),    # q5_1
    8: (32, 34),    # q8_0
    9: (32, 36),    # q8_1
    10: (256, 84),  # q2_k
    11: (256, 110), # q3_k
    12: (256, 144), # q4_k
    13: (256, 176), # q5_k
    14: (256, 210), # q6_k
    15: (256, 292), # q8_k
    20: (32, 18),   # iq4_nl
    24: (1, 1),     # i8
    25: (1, 2),     # i16
    26: (1, 4),     # i32
    27: (1, 8),     # i64
    28: (1, 8),     # f64
    29: (256, 56),  # iq1_m
    30: (1, 2),     # bf16
}


def format_block_size(fmt: str) -> int:
    key = fmt.strip().lower()
    if key in ("q4_k", "q6_k"):
        return QK_K
    if key in ("q4_0", "q5_0", "iq4_nl", "q8_0"):
        return QK
    if key in ("f16", "f32"):
        return 0
    raise ValueError(f"Unsupported quantization format `{fmt}`")


def align_up(pos: int, align: int) -> int:
    return (pos + align - 1) & ~(align - 1)


def _skip_gguf_value(buf: memoryview, pos: int, vtype: int) -> int:
    if vtype == 8:  # string
        (slen,) = struct.unpack_from("<Q", buf, pos)
        return pos + 8 + slen
    if vtype == 9:  # array
        (etype, count) = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        fixed = _GGUF_SCALAR_SIZES.get(etype)
        if fixed is not None:
            return pos + fixed * count
        for _ in range(count):
            pos = _skip_gguf_value(buf, pos, etype)
        return pos
    fixed = _GGUF_SCALAR_SIZES.get(vtype)
    if fixed is None:
        raise ValueError(f"Unsupported GGUF metadata value type {vtype}")
    return pos + fixed


def _ggml_tensor_nbytes(dims: list[int], ty: int) -> int:
    spec = _GGML_BLOCK_SPECS.get(ty)
    if spec is None:
        raise ValueError(f"Unknown GGML tensor type {ty}")
    blk_elems, blk_bytes = spec
    n_elems = 1
    for d in dims:
        n_elems *= d
    if blk_elems == 1:
        return n_elems * blk_bytes
    if dims[0] % blk_elems != 0:
        raise ValueError(f"Tensor dim[0]={dims[0]} not divisible by {blk_elems} for type {ty}")
    n_rows = n_elems // dims[0]
    return n_rows * (dims[0] // blk_elems) * blk_bytes


def rewrite_gguf_with_f32_overrides(
    src_path: Path,
    dst_path: Path,
    overrides: dict[str, np.ndarray],
) -> None:
    """Clone `src_path` GGUF, replacing named tensors with `F32` arrays from `overrides`.

    Preserves version, all metadata KV entries verbatim, tensor order, tensor
    dimensions, and alignment padding.
    """
    raw = src_path.read_bytes()
    mv = memoryview(raw)
    if bytes(mv[:4]) != GGUF_MAGIC:
        raise ValueError(f"{src_path}: invalid GGUF magic")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", mv, 4)
    pos = 24
    alignment = 32
    kv_start = pos
    for _ in range(kv_count):
        (klen,) = struct.unpack_from("<Q", mv, pos)
        key = bytes(mv[pos + 8 : pos + 8 + klen]).decode("utf-8")
        pos += 8 + klen
        (vtype,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        if key == "general.alignment":
            if vtype == 4:
                (alignment,) = struct.unpack_from("<I", mv, pos)
            elif vtype == 10:
                (alignment,) = struct.unpack_from("<Q", mv, pos)
        pos = _skip_gguf_value(mv, pos, vtype)
    kv_end = pos

    tensors: list[tuple[str, list[int], int, int]] = []
    for _ in range(tensor_count):
        (nlen,) = struct.unpack_from("<Q", mv, pos)
        name = bytes(mv[pos + 8 : pos + 8 + nlen]).decode("utf-8")
        pos += 8 + nlen
        (n_dims,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", mv, pos))
        pos += 8 * n_dims
        (ty, rel_off) = struct.unpack_from("<IQ", mv, pos)
        pos += 12
        tensors.append((name, dims, ty, rel_off))

    src_data_start = align_up(pos, alignment)

    # Verify overrides match tensor element counts.
    checked_overrides: dict[str, bytes] = {}
    for name, dims, _ty, _rel_off in tensors:
        if name in overrides:
            arr = np.ascontiguousarray(overrides[name], dtype=np.float32)
            want_elems = 1
            for d in dims:
                want_elems *= d
            if arr.size != want_elems:
                raise ValueError(
                    f"Override `{name}` size mismatch: got {arr.size}, expected {want_elems} (dims={dims})"
                )
            checked_overrides[name] = arr.tobytes()

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as f:
        # Header + verbatim metadata KV section
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", version, len(tensors), kv_count))
        f.write(mv[kv_start:kv_end])

        # Tensor info table with recalculated relative offsets
        cur_rel = 0
        payload_plan: list[tuple[str, int, int, int, bool]] = []
        for name, dims, ty, src_rel in tensors:
            is_ovr = name in checked_overrides
            new_ty = GGML_TYPE_F32 if is_ovr else ty
            nbytes = len(checked_overrides[name]) if is_ovr else _ggml_tensor_nbytes(dims, ty)
            cur_rel = align_up(cur_rel, alignment)
            name_b = name.encode("utf-8")
            f.write(struct.pack("<Q", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", new_ty, cur_rel))
            payload_plan.append((name, cur_rel, src_rel, nbytes, is_ovr))
            cur_rel += nbytes

        cur_pos = f.tell()
        pad = align_up(cur_pos, alignment) - cur_pos
        if pad:
            f.write(b"\x00" * pad)

        # Tensor data section
        written_rel = 0
        for name, dst_rel, src_rel, nbytes, is_ovr in payload_plan:
            if dst_rel > written_rel:
                f.write(b"\x00" * (dst_rel - written_rel))
                written_rel = dst_rel
            if is_ovr:
                f.write(checked_overrides[name])
            else:
                abs_src = src_data_start + src_rel
                f.write(mv[abs_src : abs_src + nbytes])
            written_rel += nbytes


def build_hessian_inv_chol(
    xtx_sum: np.ndarray,
    n_tok: int,
    damp: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute `(H, U)` where `U = cholesky(inv(H), upper=True)` in float64."""
    if n_tok <= 0:
        return None
    h = (2.0 / float(n_tok)) * xtx_sum.astype(np.float64, copy=True)
    diag = np.diag(h)
    mean_diag = float(np.mean(diag))
    if not np.isfinite(mean_diag) or mean_diag <= 0.0:
        return None
    d_add = damp * mean_diag
    idx = np.arange(h.shape[0])
    h[idx, idx] += d_add

    # Increase damping geometrically only if ill-conditioned.
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            h_t = torch.from_numpy(h)
            l_chol = torch.linalg.cholesky(h_t)
            h_inv = torch.cholesky_inverse(l_chol)
            # Symmetrize numerically before upper Cholesky.
            h_inv = 0.5 * (h_inv + h_inv.t())
            u_upper = torch.linalg.cholesky(h_inv, upper=True)
            return h, u_upper.numpy()
        except RuntimeError:
            h[idx, idx] += d_add * mult
    return None


def _search_block_prescale(
    w_blk: np.ndarray,
    fmt: str,
    h_diag_blk: np.ndarray,
    alphas: tuple[float, ...] = (0.90, 0.94, 0.97, 1.00, 1.03, 1.06),
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a single scalar multiplier per block minimizing Hessian-weighted MSE."""
    w32 = np.asarray(w_blk, dtype=np.float32)
    best_tilde = w32
    best_q = quant_dequant(w32, fmt)
    diff0 = (w32 - best_q).astype(np.float64)
    best_err = float(np.sum((diff0 * diff0) * h_diag_blk[None, :]))
    for a in alphas:
        if a == 1.0:
            continue
        cand = (w32 * np.float32(a)).astype(np.float32)
        q_cand = quant_dequant(cand, fmt)
        diff = (w32 - q_cand).astype(np.float64)
        err = float(np.sum((diff * diff) * h_diag_blk[None, :]))
        if err < best_err:
            best_err = err
            best_tilde = cand
            best_q = q_cand
    return best_tilde, best_q


def compensate_matrix_aquapic(
    w_np: np.ndarray,
    fmt: str,
    h_mat: np.ndarray | None,
    u_upper: np.ndarray | None,
    scale_search: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Apply block-Cholesky GPTQ (+ optional Hessian scale search) to one matrix.

    Returns `(w_tilde_f32, q_deq_f32, mse_rtn, mse_comp)` where `quant_dequant(w_tilde_f32, fmt)`
    matches `q_deq_f32` bit-for-bit, so storing `w_tilde_f32` in `F32` GGUF and running
    `engine quantize` produces the exact compensated quantized blocks with 0 runtime overhead.
    """
    w_orig = np.asarray(w_np, dtype=np.float32)
    block = format_block_size(fmt)
    if block == 0 or h_mat is None or u_upper is None:
        q_rtn = quant_dequant(w_orig, fmt)
        return w_orig.copy(), q_rtn, 0.0, 0.0

    _out_dim, in_dim = w_orig.shape
    if in_dim % block != 0:
        q_rtn = quant_dequant(w_orig, fmt)
        return w_orig.copy(), q_rtn, 0.0, 0.0

    q_rtn = quant_dequant(w_orig, fmt)
    dw_rtn = (w_orig - q_rtn).astype(np.float64)
    mse_rtn = float(np.sum((dw_rtn @ h_mat) * dw_rtn))

    w_work = w_orig.astype(np.float64, copy=True)
    w_tilde = np.empty_like(w_orig, dtype=np.float32)
    q_full = np.empty_like(w_orig, dtype=np.float32)
    h_diag = np.maximum(np.diag(h_mat), 1e-12)

    for c0 in range(0, in_dim, block):
        c1 = c0 + block
        w_blk_f64 = w_work[:, c0:c1]
        w_blk_f32 = w_blk_f64.astype(np.float32)
        if scale_search:
            w_t_blk, q_blk = _search_block_prescale(w_blk_f32, fmt, h_diag[c0:c1])
        else:
            w_t_blk = w_blk_f32
            q_blk = quant_dequant(w_t_blk, fmt)

        w_tilde[:, c0:c1] = w_t_blk
        q_full[:, c0:c1] = q_blk

        if c1 < in_dim:
            err_blk = w_blk_f64 - q_blk.astype(np.float64)
            u_bb = torch.from_numpy(u_upper[c0:c1, c0:c1])
            u_rem = torch.from_numpy(u_upper[c0:c1, c1:])
            # Solve E @ U_bb = err_blk  <=>  U_bb^T @ E^T = err_blk^T
            # and apply W[:, c1:] -= E @ U_rem  <=>  W[:, c1:] -= err_blk @ (U_bb^-1 @ U_rem).
            coeff = torch.linalg.solve_triangular(u_bb, u_rem, upper=True).numpy()
            w_work[:, c1:] -= err_blk @ coeff

    dw_comp = (w_orig - q_full).astype(np.float64)
    mse_comp = float(np.sum((dw_comp @ h_mat) * dw_comp))

    # Guardrail: never degrade Hessian-weighted MSE on an individual matrix.
    if not np.isfinite(mse_comp) or mse_comp > mse_rtn:
        return w_orig.copy(), q_rtn, mse_rtn, mse_rtn
    return w_tilde, q_full, mse_rtn, mse_comp


def _make_rotary_emb(model: Any, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    rotary = getattr(model.model, "rotary_emb", None)
    if rotary is None:
        return None
    return rotary(hidden_states, position_ids)


def _forward_layer_compat(
    layer: Any,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {
        "position_ids": position_ids,
        "use_cache": False,
    }
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _collect_calib_ids(
    model: Any,
    tokenizer: Any,
    calib_file: Path | None,
    samples: int,
    seq_len: int,
    self_gen: int,
    seed: int,
) -> list[torch.Tensor]:
    torch.manual_seed(seed)
    if calib_file is not None:
        texts = load_calib_texts(calib_file, samples)
    else:
        pool = DEFAULT_CALIB_TEXTS + EXTRA_CALIB_TEXTS
        texts = [pool[i % len(pool)] for i in range(samples)]

    token_batches: list[torch.Tensor] = []
    for txt in texts:
        enc = tokenizer(
            txt,
            return_tensors="pt",
            truncation=True,
            max_length=seq_len,
            add_special_tokens=True,
        )
        ids = enc["input_ids"]
        if ids.shape[1] >= 2:
            token_batches.append(ids)

    if self_gen > 0:
        with torch.no_grad():
            for i in range(self_gen):
                base = token_batches[i % len(token_batches)]
                seed_len = min(12, base.shape[1])
                seed_ids = base[:, :seed_len]
                gen = model.generate(
                    seed_ids,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    max_new_tokens=max(16, seq_len - seed_len),
                    pad_token_id=tokenizer.pad_token_id,
                )
                if gen.shape[1] >= 2:
                    token_batches.append(gen[:, :seq_len])
    return token_batches


def _accumulate_xtx(
    layer: Any,
    hidden_list: list[torch.Tensor],
    pos_list: list[torch.Tensor],
    pos_emb_list: list[tuple[torch.Tensor, torch.Tensor] | None],
    target_modules: dict[str, torch.nn.Linear],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    xtx: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    handles = []

    def make_hook(key: str):
        def hook(_mod: torch.nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
            x = inp[0].detach().to(dtype=torch.float64).reshape(-1, inp[0].shape[-1])
            if key not in xtx:
                xtx[key] = torch.matmul(x.t(), x).numpy()
                counts[key] = int(x.shape[0])
            else:
                xtx[key] += torch.matmul(x.t(), x).numpy()
                counts[key] += int(x.shape[0])
        return hook

    for key, mod in target_modules.items():
        handles.append(mod.register_forward_hook(make_hook(key)))

    try:
        with torch.no_grad():
            for h, pids, pemb in zip(hidden_list, pos_list, pos_emb_list):
                _ = _forward_layer_compat(layer, h, pids, pemb)
    finally:
        for handle in handles:
            handle.remove()

    return xtx, counts


def run_compensation(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    plan_obj = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    plan_map: dict[str, str] = plan_obj["tensors"] if "tensors" in plan_obj else plan_obj

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    model.eval()
    tied = bool(getattr(model.config, "tie_word_embeddings", False))

    token_batches = _collect_calib_ids(
        model,
        tokenizer,
        Path(args.calib_file) if args.calib_file else None,
        args.samples,
        args.seq_len,
        args.self_gen,
        args.seed,
    )
    total_calib_tokens = sum(int(t.shape[1]) for t in token_batches)
    print(
        f"[aquapic] {len(token_batches)} seqs, {total_calib_tokens} tokens "
        f"(tied_embeddings={tied}, damp={args.damp}, scale_search={args.scale_search})",
        flush=True,
    )

    # Initial hidden states entering layer 0
    hidden_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    pos_emb_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    with torch.no_grad():
        for ids in token_batches:
            h0 = model.model.embed_tokens(ids)
            pids = torch.arange(ids.shape[1], dtype=torch.long).unsqueeze(0)
            hidden_list.append(h0)
            pos_list.append(pids)
            pos_emb_list.append(_make_rotary_emb(model, h0, pids))

    overrides: dict[str, np.ndarray] = {}
    mse_rtn_total = 0.0
    mse_comp_total = 0.0
    n_comp = 0
    n_fallback = 0

    layers = model.model.layers
    subgroups = [
        [("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v")],
        [("self_attn.o_proj", "attn_output")],
        [("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up")],
        [("mlp.down_proj", "ffn_down")],
    ]

    for l_idx, layer in enumerate(layers):
        for grp in subgroups:
            mod_map: dict[str, torch.nn.Linear] = {}
            gguf_map: dict[str, str] = {}
            for attr_path, gguf_suffix in grp:
                parent_name, child_name = attr_path.split(".")
                mod = getattr(getattr(layer, parent_name), child_name)
                gname = f"blk.{l_idx}.{gguf_suffix}.weight"
                if gname in plan_map and format_block_size(plan_map[gname]) > 0:
                    mod_map[attr_path] = mod
                    gguf_map[attr_path] = gname
            if not mod_map:
                continue

            # All projections in a subgroup share identical input activations; capture once.
            first_key = next(iter(mod_map.keys()))
            xtx_dict, cnt_dict = _accumulate_xtx(
                layer, hidden_list, pos_list, pos_emb_list, {first_key: mod_map[first_key]}
            )
            chol = build_hessian_inv_chol(xtx_dict[first_key], cnt_dict[first_key], args.damp)
            h_mat, u_upper = chol if chol is not None else (None, None)

            for attr_path, mod in mod_map.items():
                gname = gguf_map[attr_path]
                fmt = plan_map[gname]
                w_np = mod.weight.detach().cpu().numpy().astype(np.float32)
                w_tilde, q_full, mr, mc = compensate_matrix_aquapic(
                    w_np, fmt, h_mat, u_upper, scale_search=args.scale_search
                )
                overrides[gname] = w_tilde
                # On-policy: update module with quantized weights for downstream subgroups/layers.
                with torch.no_grad():
                    mod.weight.copy_(torch.from_numpy(q_full))
                mse_rtn_total += mr
                mse_comp_total += mc
                if mc < mr:
                    n_comp += 1
                else:
                    n_fallback += 1

            del xtx_dict, chol, h_mat, u_upper

        # Advance quantized hidden states to next layer.
        new_hidden: list[torch.Tensor] = []
        with torch.no_grad():
            for h, pids, pemb in zip(hidden_list, pos_list, pos_emb_list):
                new_hidden.append(_forward_layer_compat(layer, h, pids, pemb))
        hidden_list = new_hidden

        if (l_idx + 1) % 7 == 0 or (l_idx + 1) == len(layers):
            ratio = (mse_comp_total / mse_rtn_total) if mse_rtn_total > 0 else 1.0
            print(
                f"[aquapic] layer {l_idx + 1}/{len(layers)} done "
                f"(comp={n_comp}, rtn_guard={n_fallback}, mse_ratio={ratio:.4f})",
                flush=True,
            )

    # Optionally compensate untied lm_head (tied embeddings stay untouched to protect input lookup).
    if args.compensate_lm_head and not tied and "output.weight" in plan_map:
        fmt = plan_map["output.weight"]
        if format_block_size(fmt) > 0:
            xtx_head = None
            n_head = 0
            with torch.no_grad():
                for h in hidden_list:
                    hn = model.model.norm(h)
                    x = hn.to(dtype=torch.float64).reshape(-1, hn.shape[-1])
                    if xtx_head is None:
                        xtx_head = torch.matmul(x.t(), x).numpy()
                    else:
                        xtx_head += torch.matmul(x.t(), x).numpy()
                    n_head += int(x.shape[0])
            if xtx_head is not None:
                chol = build_hessian_inv_chol(xtx_head, n_head, max(args.damp, 0.05))
                if chol is not None:
                    h_mat, u_upper = chol
                    w_np = model.lm_head.weight.detach().cpu().numpy().astype(np.float32)
                    w_tilde, _q_full, mr, mc = compensate_matrix_aquapic(
                        w_np, fmt, h_mat, u_upper, scale_search=args.scale_search
                    )
                    overrides["output.weight"] = w_tilde
                    mse_rtn_total += mr
                    mse_comp_total += mc
                    if mc < mr:
                        n_comp += 1
                    else:
                        n_fallback += 1

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix="aquapic_tmp_", suffix=".gguf", dir=str(out_path.parent), delete=False
    ) as tf:
        tmp_gguf = Path(tf.name)

    try:
        print(f"[aquapic] writing temporary compensated F32 GGUF ({len(overrides)} overrides)...", flush=True)
        rewrite_gguf_with_f32_overrides(Path(args.src_gguf), tmp_gguf, overrides)
        # Drop large Python arrays before spawning engine quantize.
        overrides.clear()
        del model, hidden_list

        cmd = [
            str(args.engine_bin),
            "quantize",
            "--in",
            str(tmp_gguf),
            "--out",
            str(out_path),
            "--plan",
            str(args.plan),
            "--verify",
        ]
        print(f"[aquapic] running: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"engine quantize failed with exit code {res.returncode}")
    finally:
        if tmp_gguf.exists():
            tmp_gguf.unlink()

    elapsed = time.perf_counter() - t0
    ratio = (mse_comp_total / mse_rtn_total) if mse_rtn_total > 0 else 1.0
    summary = {
        "out": str(out_path),
        "plan": str(args.plan),
        "calib_seqs": len(token_batches),
        "calib_tokens": total_calib_tokens,
        "damp": args.damp,
        "scale_search": bool(args.scale_search),
        "compensated_matrices": n_comp,
        "rtn_guard_matrices": n_fallback,
        "mse_rtn_total": mse_rtn_total,
        "mse_comp_total": mse_comp_total,
        "mse_ratio": ratio,
        "elapsed_s": elapsed,
    }
    print(
        f"[aquapic] DONE in {elapsed:.1f}s: comp={n_comp}, guard={n_fallback}, "
        f"weighted_mse_ratio={ratio:.4f} (-{(1.0 - ratio) * 100.0:.1f}%)",
        flush=True,
    )
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="AquaPIC input-wise error compensation for GGUF ILP plans")
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--calib-file", default=None)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--self-gen", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--scale-search", action="store_true")
    ap.add_argument("--compensate-lm-head", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--summary-out", default=None)
    args = ap.parse_args()
    run_compensation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
