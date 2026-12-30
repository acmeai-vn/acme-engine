"""Recalibrate per-format latency factors and fixed decode overhead via anchor benchmarks.

Fits non-negative `T_real_us ≈ c0 + sum_f alpha_f * tau_profile(f)` against real
`engine bench` decode latencies across uniform anchors (and a mixed anchor),
producing an updated `kernel_profile.json` with `fixed_overhead_us` and scaled
per-format `latency_us` values for `solve_ilp.py`.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DECODE_RE = re.compile(r"decode:\s+\d+\s+tok\s+in\s+[0-9.]+\s+s\s+->\s+([0-9.]+)\s+tok/s")


def predicted_fmt_breakdown(profile: dict, plan_tensors: dict[str, str]) -> dict[str, float]:
    n_layers = int(profile["n_layers"])
    pgroups = profile["groups"]
    tied = bool(profile.get("tied_embeddings", False))
    acc: dict[str, float] = {}

    def add(gname: str, fmt: str) -> None:
        lat = float(pgroups[gname]["formats"][fmt]["latency_us"])
        acc[fmt] = acc.get(fmt, 0.0) + lat

    for l in range(n_layers):
        fq = plan_tensors[f"blk.{l}.attn_q.weight"]
        fk = plan_tensors[f"blk.{l}.attn_k.weight"]
        fv = plan_tensors[f"blk.{l}.attn_v.weight"]
        fo = plan_tensors[f"blk.{l}.attn_output.weight"]
        fg = plan_tensors[f"blk.{l}.ffn_gate.weight"]
        fu = plan_tensors[f"blk.{l}.ffn_up.weight"]
        fd = plan_tensors[f"blk.{l}.ffn_down.weight"]
        if fq == fk == fv:
            add("qkv_fused", fq)
        elif fq == fk:
            add("qk_fused", fq)
            add("v_split", fv)
        else:
            add("q_split", fq)
            add("k_split", fk)
            add("v_split", fv)
        add("attn_out", fo)
        if fg == fu:
            add("ffn_gate_up_fused", fg)
        else:
            add("ffn_gate_split", fg)
            add("ffn_gate_split", fu)
        add("ffn_down", fd)

    head_key = "token_embd.weight" if tied else "output.weight"
    add("lm_head", plan_tensors[head_key])
    return acc


def build_anchor_plans(profile: dict) -> list[tuple[str, dict[str, str]]]:
    tensors = profile["tensors"]
    backend = profile["backend"]
    use_f16 = backend != "vulkan" and bool(profile.get("include_f16", False))

    all_fmts = sorted(
        {
            f
            for t in tensors
            for f in t["eligible"]
            if use_f16 or f != "f16"
        }
    )
    anchors: list[tuple[str, dict[str, str]]] = []
    for fmt in all_fmts:
        if fmt == "f32":
            continue
        plan: dict[str, str] = {}
        for t in tensors:
            elig = [f for f in t["eligible"] if use_f16 or f != "f16"]
            if fmt in elig:
                plan[t["name"]] = fmt
            elif fmt in ("q4_k",) and "q4_0" in elig:
                plan[t["name"]] = "q4_0"
            elif fmt in ("q6_k",) and "q8_0" in elig:
                plan[t["name"]] = "q8_0"
            else:
                plan[t["name"]] = elig[0]
        anchors.append((f"anchor_{fmt}", plan))

    # Add a mixed anchor (q4_k / q4_0 + q6_k / q8_0 on attn_v & even ffn_down).
    mixed: dict[str, str] = {}
    for t in tensors:
        elig = [f for f in t["eligible"] if use_f16 or f != "f16"]
        name = t["name"]
        want_hi = name.endswith(".attn_v.weight") or (
            name.endswith(".ffn_down.weight")
            and (t.get("layer") is not None and int(t["layer"]) % 2 == 0)
        )
        if want_hi:
            pick = next((x for x in ("q6_k", "q8_0", "q5_0") if x in elig), elig[0])
        else:
            pick = next((x for x in ("q4_k", "q4_0", "iq4_nl") if x in elig), elig[0])
        mixed[name] = pick
    anchors.append(("anchor_mixed", mixed))
    return anchors


def bench_anchor(
    engine: str,
    src_gguf: str,
    gguf_out: Path,
    plan_path: Path,
    device: str,
    gpu_backend: str,
    kv_type: str,
    n_prompt: int,
    tokens: int,
) -> float:
    subprocess.run(
        [engine, "quantize", "--in", src_gguf, "--out", str(gguf_out), "--plan", str(plan_path)],
        check=True,
        capture_output=True,
    )
    cmd = [
        engine,
        "bench",
        "--model",
        str(gguf_out),
        "--device",
        device,
        "--gpu-backend",
        gpu_backend,
        "--kv-type",
        kv_type,
        "--n-prompt",
        str(n_prompt),
        "--tokens",
        str(tokens),
    ]
    if device != "cpu":
        cmd.extend(["--gpu-offload", "all"])
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = DECODE_RE.search(res.stdout)
    if not m:
        raise RuntimeError(f"Could not parse decode tok/s from bench output:\n{res.stdout}")
    tok_s = float(m.group(1))
    return 1e6 / tok_s


def fit_affine_scales(
    fmt_names: list[str], rows: list[dict[str, float]], targets_us: list[float]
) -> tuple[float, dict[str, float]]:
    # Solve ridge-regularized least squares around alpha_f = 1.0, c0 >= 0.
    n = len(rows)
    k = len(fmt_names)
    X = np.zeros((n, 1 + k), dtype=np.float64)
    X[:, 0] = 1.0
    for i, r in enumerate(rows):
        for j, f in enumerate(fmt_names):
            X[i, 1 + j] = r.get(f, 0.0)
    y = np.asarray(targets_us, dtype=np.float64)

    # Prior: c0 = max(0, median(y - sum(tau))), alpha_f = 1.0
    raw_sums = X[:, 1:].sum(axis=1)
    c0_prior = max(0.0, float(np.median(y - raw_sums)))
    prior = np.ones(1 + k, dtype=np.float64)
    prior[0] = c0_prior

    # Mild ridge keeps under-determined alpha_f anchored near 1.0.
    scale_col = np.maximum(np.mean(np.abs(X), axis=0), 1.0)
    lam = np.full(1 + k, 1e-2, dtype=np.float64)
    lam[0] = 1e-5
    reg = np.diag(lam * (scale_col ** 2))
    theta = np.linalg.solve(X.T @ X + reg, X.T @ y + reg @ prior)

    c0 = max(0.0, float(theta[0]))
    alphas: dict[str, float] = {}
    for j, f in enumerate(fmt_names):
        alphas[f] = float(np.clip(theta[1 + j], 0.5, 2.0))

    # Re-center c0 with clamped alphas so mean residual is ~0.
    pred_scaled = np.array([sum(r.get(f, 0.0) * alphas[f] for f in fmt_names) for r in rows])
    c0 = max(0.0, float(np.mean(y - pred_scaled)))
    return c0, alphas


def main() -> int:
    ap = argparse.ArgumentParser(description="Recalibrate ILP kernel latencies against real engine bench")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-profile", required=True)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--gpu-backend", default="vulkan")
    ap.add_argument("--kv-type", default="q8")
    ap.add_argument("--n-prompt", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()

    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    anchors = build_anchor_plans(profile)
    fmt_names = sorted({f for _, p in anchors for f in p.values()})

    rows: list[dict[str, float]] = []
    targets_us: list[float] = []
    raw_errs: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for label, plan in anchors:
            plan_path = td_path / f"{label}.json"
            gguf_path = td_path / f"{label}.gguf"
            plan_path.write_text(json.dumps({"schema_version": 1, "tensors": plan}), encoding="utf-8")
            real_us = bench_anchor(
                args.engine,
                args.src_gguf,
                gguf_path,
                plan_path,
                args.device,
                args.gpu_backend,
                args.kv_type,
                args.n_prompt,
                args.tokens,
            )
            bd = predicted_fmt_breakdown(profile, plan)
            raw_us = sum(bd.values())
            err_pct = (raw_us - real_us) / real_us * 100.0
            raw_errs.append(abs(err_pct))
            rows.append(bd)
            targets_us.append(real_us)
            print(
                f"  {label:<16}: raw={raw_us:8.1f} us | real={real_us:8.1f} us ({1e6/real_us:6.1f} tok/s) | err={err_pct:+5.1f}%"
            )
            gguf_path.unlink(missing_ok=True)

    c0, alphas = fit_affine_scales(fmt_names, rows, targets_us)
    fit_errs = []
    for (label, _), bd, real_us in zip(anchors, rows, targets_us):
        fit_us = c0 + sum(bd.get(f, 0.0) * alphas[f] for f in fmt_names)
        err_pct = (fit_us - real_us) / real_us * 100.0
        fit_errs.append(abs(err_pct))
        print(f"  {label:<16}: fit={fit_us:8.1f} us | real={real_us:8.1f} us | fit_err={err_pct:+5.1f}%")

    out_prof = copy.deepcopy(profile)
    for g in out_prof["groups"].values():
        for fname, m in g["formats"].items():
            if fname in alphas:
                m["latency_us"] = float(m["latency_us"]) * alphas[fname]
    out_prof["fixed_overhead_us"] = c0
    out_prof["calibration"] = {
        "n_anchors": len(anchors),
        "kv_type": args.kv_type,
        "n_prompt": args.n_prompt,
        "tokens": args.tokens,
        "raw_max_err_pct": max(raw_errs),
        "fit_max_err_pct": max(fit_errs),
        "alphas": alphas,
    }
    out_path = Path(args.out_profile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_prof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"recalibrated: c0={c0:.1f} us | max_err {max(raw_errs):.1f}% -> {max(fit_errs):.1f}% "
        f"| alphas={ {k: round(v, 3) for k, v in alphas.items()} } -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
