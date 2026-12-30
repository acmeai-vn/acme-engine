"""Estimate True Fisher quantization sensitivity D_hat_{t,f} for acme-engine.

Implements 1 forward + 1 backward pass per sample with labels sampled from the
model's own predictive distribution (y_hat ~ softmax(logits)). For models with
tied embeddings (`tie_word_embeddings=True`), accumulates BOTH the `lm_head`
output-projection perturbation AND the `embed_tokens` input-lookup perturbation
into the same per-sample score before squaring.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quant_sim import quant_error  # noqa: E402

DEFAULT_CALIB_TEXTS = [
    "Xin chào, hôm nay mình muốn tìm hiểu cách xây dựng một mô hình ngôn ngữ nhỏ gọn chạy nhanh trên máy tính cá nhân bằng Rust và Vulkan.",
    "Trong kiến trúc Transformer hiện đại, cơ chế Grouped-Query Attention giúp giảm mạnh dung lượng KV cache khi suy luận chuỗi dài.",
    "Lượng tử hoá hỗn hợp giữ các tầng nhạy cảm ở độ chính xác cao hơn như Q6_K hoặc Q8_0 trong khi nén các ma trận còn lại xuống Q4_K.",
    "Khi tối ưu độ trễ sinh token trên GPU tích hợp, phép nhân ma trận-vector bị giới hạn bởi băng thông bộ nhớ DRAM hơn là năng lực tính toán ALU.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "The key insight behind two-constraint mixed-precision quantization is to measure real kernel latency per shape and combine it with True Fisher sensitivity.",
    "Một chế độ ăn cân bằng nên kết hợp protein dễ tiêu, chất xơ từ rau xanh, tinh bột phức hợp và uống đủ nước mỗi ngày để duy trì năng lượng ổn định.",
    "Khi viết mã Rust hướng hiệu năng cao, việc tránh cấp phát heap trong vòng lặp nóng và kiểm soát bố cục căn lề bộ nhớ mang lại khác biệt rõ rệt.",
]


def hf_to_gguf_name(hf_name: str) -> str | None:
    if hf_name == "model.embed_tokens":
        return "token_embd.weight"
    if hf_name == "lm_head":
        return "output.weight"
    parts = hf_name.split(".")
    if len(parts) == 5 and parts[0] == "model" and parts[1] == "layers":
        layer = parts[2]
        group, proj = parts[3], parts[4]
        mapping = {
            ("self_attn", "q_proj"): f"blk.{layer}.attn_q.weight",
            ("self_attn", "k_proj"): f"blk.{layer}.attn_k.weight",
            ("self_attn", "v_proj"): f"blk.{layer}.attn_v.weight",
            ("self_attn", "o_proj"): f"blk.{layer}.attn_output.weight",
            ("mlp", "gate_proj"): f"blk.{layer}.ffn_gate.weight",
            ("mlp", "up_proj"): f"blk.{layer}.ffn_up.weight",
            ("mlp", "down_proj"): f"blk.{layer}.ffn_down.weight",
        }
        return mapping.get((group, proj))
    return None


def load_calib_texts(path: Path | None, samples: int) -> list[str]:
    if path is None:
        return [DEFAULT_CALIB_TEXTS[i % len(DEFAULT_CALIB_TEXTS)] for i in range(samples)]
    texts: list[str] = []
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                texts.append(obj)
            elif "text" in obj and isinstance(obj["text"], str):
                texts.append(obj["text"])
            elif "messages" in obj and isinstance(obj["messages"], list):
                joined = "\n".join(str(m.get("content", "")) for m in obj["messages"])
                if joined.strip():
                    texts.append(joined)
    else:
        chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
        texts = chunks if chunks else [raw.strip()]
    if not texts:
        raise ValueError(f"No calibration text found in {path}")
    return [texts[i % len(texts)] for i in range(samples)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute True Fisher sensitivity for ILP quantization")
    ap.add_argument("--hf-model", required=True, help="Local HuggingFace model directory")
    ap.add_argument("--profile", required=True, help="Path to kernel_profile.json from engine")
    ap.add_argument("--out", required=True, help="Output sensitivity.json path")
    ap.add_argument("--calib-file", default=None, help="Optional .txt or .jsonl calibration file")
    ap.add_argument("--samples", type=int, default=16, help="Number of calibration sequences")
    ap.add_argument("--seq-len", type=int, default=64, help="Max tokens per sequence")
    ap.add_argument("--self-gen", type=int, default=0, help="Optional T=1 self-generated prompts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    eligible_map: dict[str, list[str]] = {
        t["name"]: list(t["eligible"]) for t in profile["tensors"]
    }
    tied_profile = bool(profile.get("tied_embeddings", False))

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    model.eval()
    tied = tied_profile or bool(getattr(model.config, "tie_word_embeddings", False))

    texts = load_calib_texts(Path(args.calib_file) if args.calib_file else None, args.samples)
    token_batches: list[torch.Tensor] = []
    for txt in texts:
        enc = tokenizer(
            txt,
            return_tensors="pt",
            truncation=True,
            max_length=args.seq_len,
            add_special_tokens=True,
        )
        ids = enc["input_ids"]
        if ids.shape[1] >= 2:
            token_batches.append(ids)

    if args.self_gen > 0:
        with torch.no_grad():
            for i in range(args.self_gen):
                seed_ids = token_batches[i % len(token_batches)][:, : min(8, token_batches[i % len(token_batches)].shape[1])]
                gen = model.generate(
                    seed_ids,
                    do_sample=True,
                    temperature=1.0,
                    max_new_tokens=max(8, args.seq_len - seed_ids.shape[1]),
                    pad_token_id=tokenizer.pad_token_id,
                )
                if gen.shape[1] >= 2:
                    token_batches.append(gen[:, : args.seq_len])

    if not token_batches:
        raise ValueError("No calibration sequences with >= 2 tokens")

    # Precompute quantization error tensors E_{t,f} = Q_f(W_t) - W_t once on CPU.
    tracked_modules: dict[str, tuple[torch.nn.Module, str]] = {}
    errors: dict[str, dict[str, torch.Tensor]] = {}
    for hf_name, mod in model.named_modules():
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            continue
        gguf_name = hf_to_gguf_name(hf_name)
        if gguf_name is None:
            continue
        target_key = "token_embd.weight" if (tied and gguf_name == "output.weight") else gguf_name
        elig = eligible_map.get(target_key)
        if not elig:
            continue
        tracked_modules[hf_name] = (mod, target_key)
        if target_key not in errors:
            w_np = mod.weight.detach().cpu().numpy().astype(np.float32)
            errors[target_key] = {}
            for fmt in elig:
                if fmt == "f32":
                    errors[target_key][fmt] = torch.zeros_like(mod.weight.detach())
                else:
                    e_np = quant_error(w_np, fmt)
                    errors[target_key][fmt] = torch.from_numpy(e_np)

    # Accumulate True Fisher D_hat_{t,f} = mean_s (sum_sources g_s^T E_{t,f} h_s)^2.
    fisher_sum: dict[str, dict[str, float]] = {
        tname: {fmt: 0.0 for fmt in fmts} for tname, fmts in errors.items()
    }

    linear_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    embed_state: dict[str, torch.Tensor] = {}
    handles = []

    def make_linear_hook(hf_name: str):
        def fwd_hook(_mod, inp, out):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            h = inp[0].detach()
            def bwd_hook(grad_out: torch.Tensor):
                linear_cache[hf_name] = (h, grad_out.detach())
            if out.requires_grad:
                out.register_hook(bwd_hook)
        return fwd_hook

    def make_embed_hook(hf_name: str):
        def fwd_hook(_mod, inp, out):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            embed_state[hf_name + "_ids"] = inp[0].detach()
            def bwd_hook(grad_out: torch.Tensor):
                embed_state[hf_name + "_grad"] = grad_out.detach()
            if out.requires_grad:
                out.register_hook(bwd_hook)
        return fwd_hook

    for hf_name, (mod, _tkey) in tracked_modules.items():
        if isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(make_linear_hook(hf_name)))
        elif isinstance(mod, torch.nn.Embedding):
            handles.append(mod.register_forward_hook(make_embed_hook(hf_name)))

    n_used = 0
    for ids in token_batches:
        linear_cache.clear()
        embed_state.clear()
        model.zero_grad(set_to_none=True)

        out = model(input_ids=ids, use_cache=False)
        logits = out.logits[:, :-1, :]  # [1, T-1, V]
        with torch.no_grad():
            probs = F.softmax(logits.detach(), dim=-1)
            sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).view(
                logits.shape[0], logits.shape[1]
            )
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), sampled.reshape(-1))
        loss.backward()

        # Accumulate signed linear perturbation per tensor for this sample (so tied embd sums BOTH paths).
        sample_delta: dict[str, dict[str, float]] = {
            tname: {fmt: 0.0 for fmt in fmts} for tname, fmts in errors.items()
        }

        for hf_name, (mod, target_key) in tracked_modules.items():
            if isinstance(mod, torch.nn.Linear):
                pair = linear_cache.get(hf_name)
                if pair is None:
                    continue
                h, g = pair
                h2 = h.reshape(-1, h.shape[-1])
                g2 = g.reshape(-1, g.shape[-1])
                # g^T E h = trace(E (h^T g)^T) = <E, g^T h>
                grad_w = g2.t().matmul(h2)
                for fmt, e_mat in errors[target_key].items():
                    sample_delta[target_key][fmt] += float(torch.sum(e_mat * grad_w).item())
            elif isinstance(mod, torch.nn.Embedding):
                e_ids = embed_state.get(hf_name + "_ids")
                e_grad = embed_state.get(hf_name + "_grad")
                if e_ids is None or e_grad is None:
                    continue
                flat_ids = e_ids.reshape(-1)
                flat_g = e_grad.reshape(-1, e_grad.shape[-1])
                for fmt, e_mat in errors[target_key].items():
                    e_rows = e_mat.index_select(0, flat_ids)
                    sample_delta[target_key][fmt] += float(torch.sum(e_rows * flat_g).item())

        for tname, fmts in sample_delta.items():
            for fmt, d_val in fmts.items():
                fisher_sum[tname][fmt] += d_val * d_val
        n_used += 1

    for h in handles:
        h.remove()

    tensors_out = {
        tname: {fmt: val / float(n_used) for fmt, val in fmts.items()}
        for tname, fmts in sorted(fisher_sum.items())
    }

    report = {
        "schema_version": 1,
        "hf_model": str(args.hf_model),
        "samples": n_used,
        "seq_len": args.seq_len,
        "self_gen": args.self_gen,
        "tied_embeddings": tied,
        "loss_type": "true_fisher",
        "tensors": tensors_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"sensitivity : {len(tensors_out)} tensors, {n_used} samples, tied={tied} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
