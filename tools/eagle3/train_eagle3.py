#!/usr/bin/env python3
"""Train an official `LlamaForCausalLMEagle3`-compatible 1-layer EAGLE-3 sidecar (`MMEG` v1).

Supports both local CPU smoke tests and Google Colab / CUDA GPU training (`--device cuda --bf16`,
`--hf-dataset`, `--batch-size`, `--save-every`).

Matches `engine/src/eagle3.rs` and SGLang `LlamaForCausalLMEagle3` exactly:
- Extracts 3-layer `post_ffn` hidden states `[l0, l1, l2]` (`[1, L//2-1, L-4]` by default).
- Concatenates `[input_layernorm(emb) || hidden_norm(prev_feat)]` (width `2 * d_model`)
  directly into `q_proj`, `k_proj`, `v_proj`, keeping `prev_feat` as the attention residual.
- Trains with KL divergence + multi-step Training-Time Test (TTT) feature feedback.
"""

from __future__ import annotations

import argparse
import math
import struct
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MMEG_MAGIC = b"MMEG"
MMEG_VERSION = 1
MMEG_DTYPE_F16 = 1

DEFAULT_CORPUS = [
    "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Vietnam is Hanoi.",
    "Explain briefly in 3 bullet points why Rust is great for systems programming: memory safety without garbage collection, zero-cost abstractions, and fearless concurrency.",
    "Repeat exactly: The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog.",
    '{"service":"acme-engine","backend":"vulkan","kv_type":"q8","status":"ok","note":"verified"}',
    "pub struct ServerConfig { pub host: String, pub port: u16, pub parallel: usize, pub max_queue: usize, pub ctx_size: usize, pub enable_metrics: bool }",
    "Xin chao, toi la tro ly AI chay tren Engine B viet bang Rust. Hom nay toi co the giup gi cho ban?",
    "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
    "Speculative decoding speeds up autoregressive LLM inference without changing the output distribution by verifying drafted tokens in parallel.",
    "AMD Radeon 780M supports Vulkan 1.3 cooperative matrices and integer dot products (dp4a) for fast matrix multiplication on integrated graphics.",
    "SELECT id, name, score FROM benchmarks WHERE engine = 'acme-engine' ORDER BY score DESC LIMIT 10;",
]


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w


def apply_rope(x: torch.Tensor, rope_dim: int, theta: float) -> torch.Tensor:
    # x: [B, T, H, D], half-split layout matching Engine B default (`RopeLayout::HalfSplit`)
    _, seq, _, hd = x.shape
    half = rope_dim // 2
    pos = torch.arange(seq, device=x.device, dtype=torch.float32)
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = torch.exp(-2.0 * idx / rope_dim * math.log(theta))
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, :, None, :].to(x.dtype)
    sin = torch.sin(angles)[None, :, None, :].to(x.dtype)
    x0 = x[..., :half]
    x1 = x[..., half:rope_dim]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    if rope_dim < hd:
        return torch.cat([y0, y1, x[..., rope_dim:]], dim=-1)
    return torch.cat([y0, y1], dim=-1)


class Eagle3Head(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        draft_ffn_len: int,
        draft_vocab: int,
        rope_dim: int,
        rope_theta: float,
        rms_eps: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.draft_ffn_len = draft_ffn_len
        self.draft_vocab = draft_vocab
        self.rope_dim = rope_dim
        self.rope_theta = rope_theta
        self.rms_eps = rms_eps

        qw = n_heads * head_dim
        kvw = n_kv_heads * head_dim
        self.fc_fuse = nn.Linear(3 * d_model, d_model, bias=False)
        self.norm_emb = nn.Parameter(torch.ones(d_model))
        self.norm_feat = nn.Parameter(torch.ones(d_model))
        self.attn_q = nn.Linear(2 * d_model, qw, bias=False)
        self.attn_k = nn.Linear(2 * d_model, kvw, bias=False)
        self.attn_v = nn.Linear(2 * d_model, kvw, bias=False)
        self.attn_out = nn.Linear(qw, d_model, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(d_model))
        self.ffn_gate = nn.Linear(d_model, draft_ffn_len, bias=False)
        self.ffn_up = nn.Linear(d_model, draft_ffn_len, bias=False)
        self.ffn_down = nn.Linear(draft_ffn_len, d_model, bias=False)
        self.out_norm = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, draft_vocab, bias=False)

    def forward_layer(self, emb: torch.Tensor, prev_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq, _ = emb.shape
        x = prev_feat
        ne = rmsnorm(emb, self.norm_emb, self.rms_eps)
        nf = rmsnorm(prev_feat, self.norm_feat, self.rms_eps)
        cat = torch.cat([ne, nf], dim=-1)

        q = self.attn_q(cat).view(bsz, seq, self.n_heads, self.head_dim)
        k = self.attn_k(cat).view(bsz, seq, self.n_kv_heads, self.head_dim)
        v = self.attn_v(cat).view(bsz, seq, self.n_kv_heads, self.head_dim)
        q = apply_rope(q, self.rope_dim, self.rope_theta)
        k = apply_rope(k, self.rope_dim, self.rope_theta)

        group = self.n_heads // self.n_kv_heads
        if group > 1:
            k = k.repeat_interleave(group, dim=2)
            v = v.repeat_interleave(group, dim=2)
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seq, self.n_heads * self.head_dim)
        x = x + self.attn_out(attn_out)

        h2 = rmsnorm(x, self.ffn_norm, self.rms_eps)
        ff = F.silu(self.ffn_gate(h2)) * self.ffn_up(h2)
        x = x + self.ffn_down(ff)

        logits = self.lm_head(rmsnorm(x, self.out_norm, self.rms_eps))
        return x, logits


def export_mmeg(
    out_path: Path,
    head: Eagle3Head,
    n_layers_target: int,
    target_vocab: int,
    tap_layers: list[int],
    d2t: list[int],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4s13I",
        MMEG_MAGIC,
        MMEG_VERSION,
        n_layers_target,
        head.d_model,
        head.n_heads,
        head.n_kv_heads,
        head.head_dim,
        head.draft_ffn_len,
        head.draft_vocab,
        target_vocab,
        tap_layers[0],
        tap_layers[1],
        tap_layers[2],
        MMEG_DTYPE_F16,
    )

    def f16_bytes(t: torch.Tensor) -> bytes:
        arr = np.clip(t.detach().cpu().to(torch.float32).numpy(), -65504.0, 65504.0)
        return arr.astype("<f2").tobytes()

    def f32_bytes(t: torch.Tensor) -> bytes:
        return t.detach().cpu().to(torch.float32).numpy().astype("<f4").tobytes()

    parts = [
        header,
        np.asarray(d2t, dtype="<u4").tobytes(),
        f16_bytes(head.fc_fuse.weight),
        f32_bytes(head.norm_emb),
        f32_bytes(head.norm_feat),
        f16_bytes(head.attn_q.weight),
        f16_bytes(head.attn_k.weight),
        f16_bytes(head.attn_v.weight),
        f16_bytes(head.attn_out.weight),
        f32_bytes(head.ffn_norm),
        f16_bytes(head.ffn_gate.weight),
        f16_bytes(head.ffn_up.weight),
        f16_bytes(head.ffn_down.weight),
        f32_bytes(head.out_norm),
        f16_bytes(head.lm_head.weight),
    ]
    out_path.write_bytes(b"".join(parts))


def load_texts(args: argparse.Namespace) -> list[str]:
    texts = list(DEFAULT_CORPUS)
    if args.corpus_file:
        raw = Path(args.corpus_file).read_text(encoding="utf-8")
        texts.extend([line for line in raw.splitlines() if line.strip()])
    if args.hf_dataset:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, split="train", streaming=True)
        taken = 0
        for row in ds:
            if "conversations" in row and isinstance(row["conversations"], list):
                joined = "\n".join(str(m.get("value", "")) for m in row["conversations"] if m.get("value"))
            elif "text" in row and row["text"]:
                joined = str(row["text"])
            else:
                continue
            if len(joined) >= 24:
                texts.append(joined)
                taken += 1
            if taken >= args.max_samples:
                break
        print(f"loaded {taken} samples from HF dataset `{args.hf_dataset}`")
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description="Train EAGLE-3 1-layer sidecar (LlamaForCausalLMEagle3 / MMEG v1)")
    ap.add_argument("--hf-model", required=True, help="Local HF model directory or repo id")
    ap.add_argument("--out", required=True, help="Output .eagle3 sidecar path")
    ap.add_argument("--draft-vocab", type=int, default=4096)
    ap.add_argument("--draft-ffn-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--ttt-steps", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--bf16", action="store_true", help="Enable bf16 autocast on CUDA (fp16 fallback on T4)")
    ap.add_argument("--hf-dataset", default="", help="Optional HF dataset id (e.g. Aeala/ShareGPT_Vicuna_unfiltered)")
    ap.add_argument("--max-samples", type=int, default=20000)
    ap.add_argument("--save-every", type=int, default=0, help="Periodically save .eagle3 checkpoint every N steps")
    ap.add_argument("--corpus-file", default=None, help="Optional UTF-8 corpus text file")
    args = ap.parse_args()

    t0 = time.perf_counter()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    model_dtype = amp_dtype if (use_cuda and args.bf16) else torch.float32
    print(f"device={device} model_dtype={model_dtype} amp={args.bf16 and use_cuda}")

    tok = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model, dtype=model_dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
    head_dim = getattr(cfg, "head_dim", None) or (d_model // n_heads)
    target_vocab = cfg.vocab_size
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    l_max = n_layers - 1
    tap_layers = [
        min(1, l_max),
        min(max(n_layers // 2 - 1, 0), l_max),
        min(max(n_layers - 4, 0), l_max),
    ]

    texts = load_texts(args)
    token_seqs: list[list[int]] = []
    counts: Counter[int] = Counter()
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= 6:
            ids = ids[: args.seq_len]
            token_seqs.append(ids)
            counts.update(ids)
    if not token_seqs:
        raise RuntimeError("No valid training sequences found")

    if target_vocab <= args.draft_vocab:
        draft_vocab = target_vocab
        d2t = list(range(target_vocab))
    else:
        chosen = [tid for tid, _ in counts.most_common(args.draft_vocab)]
        seen = set(chosen)
        tid = 0
        while len(chosen) < args.draft_vocab and tid < target_vocab:
            if tid not in seen:
                chosen.append(tid)
                seen.add(tid)
            tid += 1
        d2t = sorted(chosen)
        draft_vocab = len(d2t)
    d2t_t = torch.tensor(d2t, dtype=torch.long, device=device)

    draft_ffn_len = max(32, (args.draft_ffn_len // 32) * 32)
    head = Eagle3Head(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        draft_ffn_len=draft_ffn_len,
        draft_vocab=draft_vocab,
        rope_dim=head_dim,
        rope_theta=rope_theta,
        rms_eps=rms_eps,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    embed_layer = model.get_input_embeddings()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    out_path = Path(args.out)

    # For small local CPU runs, pre-cache target features in RAM once for speed.
    use_cache = not use_cuda and len(token_seqs) <= 256
    cached = []
    if use_cache:
        with torch.no_grad():
            for ids in token_seqs:
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                out = model(inp, output_hidden_states=True)
                f3 = torch.cat([out.hidden_states[l + 1] for l in tap_layers], dim=-1).float()
                embs = embed_layer(inp).float()
                tgt_p = F.softmax(out.logits.float()[:, :, d2t_t], dim=-1)
                cached.append((embs, f3, tgt_p))

    torch.manual_seed(42)
    last_loss = 0.0
    last_acc = 0.0
    bsz = max(1, args.batch_size)
    ctx_amp = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (use_cuda and args.bf16) else nullcontext

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        if use_cache:
            embs, f3, target_p = cached[step % len(cached)]
            if embs.shape[1] < 4:
                continue
        else:
            batch_seqs = [token_seqs[(step * bsz + b) % len(token_seqs)] for b in range(bsz)]
            max_len = max(len(s) for s in batch_seqs)
            if max_len < 4:
                continue
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            for b, s in enumerate(batch_seqs):
                inp[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            with torch.no_grad(), ctx_amp():
                out = model(inp, output_hidden_states=True)
                f3 = torch.cat([out.hidden_states[l + 1] for l in tap_layers], dim=-1).float()
                embs = embed_layer(inp).float()
                target_p = F.softmax(out.logits.float()[:, :, d2t_t], dim=-1)

        with ctx_amp():
            fused = head.fc_fuse(f3[:, :-1, :])
            emb_next = embs[:, 1:, :]
            tgt_next = target_p[:, 1:, :]
            a_out, d_logits = head.forward_layer(emb_next, fused)
            log_q = F.log_softmax(d_logits.float(), dim=-1)
            loss = F.kl_div(log_q, tgt_next.float(), reduction="batchmean")

            if args.ttt_steps >= 2 and emb_next.shape[1] >= 2:
                _, d_logits2 = head.forward_layer(emb_next[:, 1:, :], a_out[:, :-1, :])
                log_q2 = F.log_softmax(d_logits2.float(), dim=-1)
                loss = loss + 0.5 * F.kl_div(log_q2, tgt_next[:, 1:, :].float(), reduction="batchmean")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
        with torch.no_grad():
            pred = d_logits.argmax(dim=-1)
            gold = tgt_next.argmax(dim=-1)
            last_acc = float((pred == gold).float().mean().item())
        if (step + 1) % max(1, args.steps // 4) == 0 or step == 0:
            print(f"step {step+1:4d}/{args.steps}: kl_loss={last_loss:.4f}, top1_acc={last_acc*100:.1f}%")
        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            export_mmeg(out_path, head, n_layers, target_vocab, tap_layers, d2t)
            print(f"  [checkpoint saved -> {out_path}]")

    export_mmeg(out_path, head, n_layers, target_vocab, tap_layers, d2t)
    dt = time.perf_counter() - t0
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"exported {out_path} ({sz_mb:.2f} MB) | tap={tap_layers} draft_vocab={draft_vocab}/{target_vocab} "
        f"| ffn={draft_ffn_len} | kl={last_loss:.4f} acc={last_acc*100:.1f}% | {dt:.1f}s"
    )


if __name__ == "__main__":
    main()
