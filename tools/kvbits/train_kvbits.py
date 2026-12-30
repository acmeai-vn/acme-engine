"""Offline trainer for KVBits (`MMKV` v1) shared cross-head `int4` KV cache sidecars.

Inspired by `arXiv:2612.40502` ("The 2KB Token"): freezes all LLM weights,
initializes per-layer rank-`r` projections `(E_k, D_k, E_v, D_v)` from post-RoPE
K/V activations via truncated SVD, then runs self-distilled KL healing with
simulated symmetric `int4` group-32 quantization + straight-through estimator (STE).

Exports `MMKV` v1 binary sidecar (32-byte header + per-layer `f16` matrices):
  - `E_k[l]`: `[rank, kv_width]`
  - `D_k[l]`: `[kv_width, rank]`
  - `E_v[l]`: `[rank, kv_width]`
  - `D_v[l]`: `[kv_width, rank]`
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache

SCRIPT_DIR = Path(__file__).resolve().parent
ILP_DIR = SCRIPT_DIR.parent / "ilp_quant"
if str(ILP_DIR) not in sys.path:
    sys.path.insert(0, str(ILP_DIR))

from calibrate_fisher import DEFAULT_CALIB_TEXTS, load_calib_texts  # noqa: E402
from compensate_aquapic import EXTRA_CALIB_TEXTS  # noqa: E402

MMKV_MAGIC = b"MMKV"
MMKV_VERSION = 1
MMKV_DTYPE_F16 = 1
KVBITS_GROUP = 32


def quant_int4_g32_ste(u: torch.Tensor) -> torch.Tensor:
    """Symmetric group-32 `int4` (`[-7, 7]`) with `f16`-rounded scale and STE."""
    orig_shape = u.shape
    r = orig_shape[-1]
    assert r % KVBITS_GROUP == 0, f"rank {r} must be divisible by {KVBITS_GROUP}"
    g = u.reshape(*orig_shape[:-1], r // KVBITS_GROUP, KVBITS_GROUP)
    amax = g.detach().abs().amax(dim=-1, keepdim=True)
    # Match runtime `f16` scale precision.
    scale = (amax / 7.0).to(torch.float16).to(g.dtype)
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q_f = (g / safe_scale).round().clamp(-7.0, 7.0)
    u_q = torch.where(scale > 0.0, q_f * scale, torch.zeros_like(g))
    # Straight-through estimator
    u_ste = g + (u_q - g).detach()
    return u_ste.reshape(orig_shape)


def pack_int4_g32_numpy(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack `[..., rank]` float32 vector into `(q4_bytes, scales_f16)` matching Rust `kvbits.rs`."""
    u32 = np.asarray(u, dtype=np.float32)
    lead = u32.shape[:-1]
    r = u32.shape[-1]
    assert r % KVBITS_GROUP == 0
    n_grp = r // KVBITS_GROUP
    g = u32.reshape(*lead, n_grp, KVBITS_GROUP)
    amax = np.max(np.abs(g), axis=-1, keepdims=True)
    scales_f16 = (amax / np.float32(7.0)).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe_s = np.where(scales_f32 != 0.0, scales_f32, np.float32(1.0))
    scaled = g / safe_s
    ax = np.abs(scaled)
    fl = np.floor(ax)
    rnd = np.copysign(np.where((ax - fl) >= np.float32(0.5), fl + np.float32(1.0), fl), scaled)
    q = np.where(scales_f32 != 0.0, np.clip(rnd, -7.0, 7.0), 0.0).astype(np.int8) + np.int8(8)
    q_u8 = q.astype(np.uint8)
    lo = q_u8[..., :16]
    hi = q_u8[..., 16:]
    packed = (lo | (hi << 4)).reshape(*lead, r // 2)
    return packed, scales_f16.reshape(*lead, n_grp)


def write_mmkv_file(
    out_path: Path,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    rank: int,
    e_k_list: list[np.ndarray],
    d_k_list: list[np.ndarray],
    e_v_list: list[np.ndarray],
    d_v_list: list[np.ndarray],
) -> int:
    """Write `MMKV` v1 sidecar with `f16` matrices and return total file bytes."""
    kv_width = n_kv_heads * head_dim
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MMKV_MAGIC)
        f.write(
            struct.pack(
                "<IIIIIII",
                MMKV_VERSION,
                n_layers,
                n_kv_heads,
                head_dim,
                rank,
                MMKV_DTYPE_F16,
                0,
            )
        )
        for l in range(n_layers):
            for mat, expected_shape in (
                (e_k_list[l], (rank, kv_width)),
                (d_k_list[l], (kv_width, rank)),
                (e_v_list[l], (rank, kv_width)),
                (d_v_list[l], (kv_width, rank)),
            ):
                arr = np.ascontiguousarray(mat, dtype=np.float16)
                if arr.shape != expected_shape:
                    raise ValueError(f"layer {l}: got {arr.shape}, expected {expected_shape}")
                f.write(arr.tobytes())
        return f.tell()


def read_mmkv_header(path: Path) -> dict[str, int]:
    raw = path.read_bytes()[:32]
    magic = raw[:4]
    if magic != MMKV_MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    version, n_layers, n_kv_heads, head_dim, rank, dtype, reserved = struct.unpack_from("<IIIIIII", raw, 4)
    return {
        "version": version,
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rank": rank,
        "dtype": dtype,
        "reserved": reserved,
    }


class KvBitsCaptureCache(Cache):
    """Minimal HF Cache collecting post-RoPE K and V activations without modifying them."""

    def __init__(self, n_layers: int) -> None:
        super().__init__(layers=[])
        self.k_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
        self.v_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
        self.seq_lens: list[int] = [0] * n_layers

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # key_states: [B, H_kv, T, D]
        k_flat = key_states.detach().transpose(1, 2).reshape(-1, key_states.shape[1] * key_states.shape[3])
        v_flat = value_states.detach().transpose(1, 2).reshape(-1, value_states.shape[1] * value_states.shape[3])
        self.k_samples[layer_idx].append(k_flat.cpu())
        self.v_samples[layer_idx].append(v_flat.cpu())
        self.seq_lens[layer_idx] = key_states.shape[2]
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0

    def get_max_cache_shape(self) -> int | None:
        return None


class KvBitsAdapter(nn.Module):
    """Learnable per-layer `(E_k, D_k, E_v, D_v)` projections."""

    def __init__(self, n_layers: int, kv_width: int, rank: int) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.kv_width = kv_width
        self.rank = rank
        self.e_k = nn.ParameterList([nn.Parameter(torch.empty(rank, kv_width)) for _ in range(n_layers)])
        self.d_k = nn.ParameterList([nn.Parameter(torch.empty(kv_width, rank)) for _ in range(n_layers)])
        self.e_v = nn.ParameterList([nn.Parameter(torch.empty(rank, kv_width)) for _ in range(n_layers)])
        self.d_v = nn.ParameterList([nn.Parameter(torch.empty(kv_width, rank)) for _ in range(n_layers)])

    def init_from_svd(
        self,
        k_lists: list[list[torch.Tensor]],
        v_lists: list[list[torch.Tensor]],
    ) -> dict[str, float]:
        k_err_sum = 0.0
        v_err_sum = 0.0
        k_norm_sum = 0.0
        v_norm_sum = 0.0
        with torch.no_grad():
            for l in range(self.n_layers):
                k_mat = torch.cat(k_lists[l], dim=0).to(torch.float32)
                v_mat = torch.cat(v_lists[l], dim=0).to(torch.float32)

                _, _, vh_k = torch.linalg.svd(k_mat, full_matrices=False)
                r_eff_k = min(self.rank, vh_k.shape[0])
                ek = torch.zeros(self.rank, self.kv_width, dtype=torch.float32)
                ek[:r_eff_k, :] = vh_k[:r_eff_k, :]
                self.e_k[l].copy_(ek)
                self.d_k[l].copy_(ek.t())

                _, _, vh_v = torch.linalg.svd(v_mat, full_matrices=False)
                r_eff_v = min(self.rank, vh_v.shape[0])
                ev = torch.zeros(self.rank, self.kv_width, dtype=torch.float32)
                ev[:r_eff_v, :] = vh_v[:r_eff_v, :]
                self.e_v[l].copy_(ev)
                self.d_v[l].copy_(ev.t())

                # Diagnostics: reconstruction error after int4 bottleneck
                k_hat = F.linear(quant_int4_g32_ste(F.linear(k_mat, self.e_k[l])), self.d_k[l])
                v_hat = F.linear(quant_int4_g32_ste(F.linear(v_mat, self.e_v[l])), self.d_v[l])
                k_err_sum += float(((k_mat - k_hat) ** 2).sum().item())
                v_err_sum += float(((v_mat - v_hat) ** 2).sum().item())
                k_norm_sum += float((k_mat ** 2).sum().item())
                v_norm_sum += float((v_mat ** 2).sum().item())
        return {
            "init_k_rel_mse": k_err_sum / max(k_norm_sum, 1e-12),
            "init_v_rel_mse": v_err_sum / max(v_norm_sum, 1e-12),
        }


class KvBitsSteCache(Cache):
    """HF Cache executing differentiable `D @ QuantInt4_STE(E @ x)` on post-RoPE K and V."""

    def __init__(self, adapter: KvBitsAdapter) -> None:
        super().__init__(layers=[])
        self.adapter = adapter
        self.rec_loss: torch.Tensor = torch.tensor(0.0)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_kv_heads, seq_len, hd = key_states.shape
        k_flat = key_states.transpose(1, 2).reshape(bsz, seq_len, n_kv_heads * hd)
        v_flat = value_states.transpose(1, 2).reshape(bsz, seq_len, n_kv_heads * hd)

        zk = quant_int4_g32_ste(F.linear(k_flat, self.adapter.e_k[layer_idx]))
        zv = quant_int4_g32_ste(F.linear(v_flat, self.adapter.e_v[layer_idx]))
        k_hat_flat = F.linear(zk, self.adapter.d_k[layer_idx])
        v_hat_flat = F.linear(zv, self.adapter.d_v[layer_idx])

        self.rec_loss = self.rec_loss + (
            F.mse_loss(k_hat_flat, k_flat.detach()) + F.mse_loss(v_hat_flat, v_flat.detach())
        )

        k_hat = k_hat_flat.view(bsz, seq_len, n_kv_heads, hd).transpose(1, 2)
        v_hat = v_hat_flat.view(bsz, seq_len, n_kv_heads, hd).transpose(1, 2)
        return k_hat, v_hat

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0

    def get_max_cache_shape(self) -> int | None:
        return None


def _collect_batches(
    tokenizer: Any,
    calib_file: Path | None,
    samples: int,
    seq_len: int,
) -> list[torch.Tensor]:
    if calib_file is not None:
        texts = load_calib_texts(calib_file, samples)
    else:
        pool = DEFAULT_CALIB_TEXTS + EXTRA_CALIB_TEXTS
        texts = [pool[i % len(pool)] for i in range(samples)]
    batches: list[torch.Tensor] = []
    for txt in texts:
        enc = tokenizer(
            txt,
            return_tensors="pt",
            truncation=True,
            max_length=seq_len,
            add_special_tokens=True,
        )
        ids = enc["input_ids"]
        if ids.shape[1] >= 4:
            batches.append(ids)
    return batches


def train_kvbits(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    kv_width = n_kv_heads * head_dim
    rank = int(args.rank)
    if rank % KVBITS_GROUP != 0 or rank <= 0 or rank > kv_width:
        raise ValueError(f"rank={rank} must be in (0, {kv_width}] and divisible by {KVBITS_GROUP}")

    bytes_per_tok_f16_kv = n_layers * 2 * kv_width * 2
    bytes_per_tok_kvbits = n_layers * 2 * ((rank // 2) + (rank // KVBITS_GROUP) * 2)
    comp_ratio = bytes_per_tok_f16_kv / bytes_per_tok_kvbits
    print(
        f"[kvbits] model layers={n_layers}, n_kv_heads={n_kv_heads}, head_dim={head_dim}, "
        f"kv_width={kv_width}, rank={rank} -> {bytes_per_tok_kvbits} B/tok "
        f"(vs {bytes_per_tok_f16_kv} B/tok f16 = {comp_ratio:.1f}x compression)",
        flush=True,
    )

    batches = _collect_batches(
        tokenizer,
        Path(args.calib_file) if args.calib_file else None,
        args.samples,
        args.seq_len,
    )

    # Phase 1: Capture post-RoPE K/V & teacher logits in one pass
    capture = KvBitsCaptureCache(n_layers)
    teacher_log_probs: list[torch.Tensor] = []
    with torch.no_grad():
        for ids in batches:
            out = model(input_ids=ids, past_key_values=capture, use_cache=True)
            teacher_log_probs.append(F.log_softmax(out.logits.detach(), dim=-1))

    adapter = KvBitsAdapter(n_layers, kv_width, rank)
    init_stats = adapter.init_from_svd(capture.k_samples, capture.v_samples)
    del capture
    print(
        f"[kvbits] SVD init done: K rel_mse={init_stats['init_k_rel_mse']:.4f}, "
        f"V rel_mse={init_stats['init_v_rel_mse']:.4f}",
        flush=True,
    )

    # Phase 2: Self-distilled KL healing (arXiv:2612.40502)
    final_kl = 0.0
    final_rec = 0.0
    if args.steps > 0:
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
        for step in range(args.steps):
            b_idx = step % len(batches)
            ids = batches[b_idx]
            t_lp = teacher_log_probs[b_idx]

            ste_cache = KvBitsSteCache(adapter)
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=ids, past_key_values=ste_cache, use_cache=True)
            s_lp = F.log_softmax(out.logits, dim=-1)
            kl = F.kl_div(s_lp, t_lp, reduction="batchmean", log_target=True) / float(ids.shape[1])
            rec = ste_cache.rec_loss / float(n_layers)
            loss = kl + args.rec_weight * rec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            final_kl = float(kl.item())
            final_rec = float(rec.item())
            if (step + 1) % max(1, args.steps // 5) == 0 or step == 0 or (step + 1) == args.steps:
                print(
                    f"[kvbits] step {step + 1:3d}/{args.steps}: kl={final_kl:.5f} "
                    f"rec={final_rec:.5f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

    out_path = Path(args.out).resolve()
    nbytes = write_mmkv_file(
        out_path,
        n_layers,
        n_kv_heads,
        head_dim,
        rank,
        [p.detach().cpu().numpy() for p in adapter.e_k],
        [p.detach().cpu().numpy() for p in adapter.d_k],
        [p.detach().cpu().numpy() for p in adapter.e_v],
        [p.detach().cpu().numpy() for p in adapter.d_v],
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "out": str(out_path),
        "file_bytes": nbytes,
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_width": kv_width,
        "rank": rank,
        "bytes_per_token_f16_kv": bytes_per_tok_f16_kv,
        "bytes_per_token_kvbits": bytes_per_tok_kvbits,
        "compression_vs_f16": comp_ratio,
        "init_k_rel_mse": init_stats["init_k_rel_mse"],
        "init_v_rel_mse": init_stats["init_v_rel_mse"],
        "final_kl": final_kl,
        "final_rec": final_rec,
        "steps": args.steps,
        "elapsed_s": elapsed,
    }
    print(f"[kvbits] wrote {out_path} ({nbytes / (1024 * 1024):.2f} MiB) in {elapsed:.1f}s", flush=True)
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Train KVBits MMKV v1 sidecar via SVD init + KL healing")
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--calib-file", default=None)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--rec-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--summary-out", default=None)
    args = ap.parse_args()
    train_kvbits(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
