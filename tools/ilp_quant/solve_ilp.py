"""Two-constraint True-Fisher ILP solver for acme-engine mixed-precision quantization.

Uses `scipy.optimize.milp` (HiGHS) when installed, and automatically falls back to a
zero-dependency pure-NumPy 2D Lagrangian dual ascent + feasibility repair + 1-opt/2-opt
polisher otherwise. Enforces acme-engine runtime fusion and activation-family rules.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LEGACY_FMTS = {"q4_0", "q5_0", "iq4_nl", "q8_0"}
KQUANT_FMTS = {"q4_k", "q6_k"}


@dataclass
class Choice:
    label: str
    assignments: dict[str, str]
    distortion: float
    storage_bytes: float
    latency_us: float


@dataclass
class DecisionGroup:
    name: str
    choices: list[Choice]


def pick_storage_key(backend: str, mode: str) -> str:
    if mode == "auto":
        return "vk_vram_bytes" if backend == "vulkan" else "cpu_repack_bytes"
    return {"disk": "disk_bytes", "cpu_repack": "cpu_repack_bytes", "vk_vram": "vk_vram_bytes"}[mode]


def act_family(fmt: str) -> str:
    if fmt in LEGACY_FMTS:
        return "legacy"
    if fmt in KQUANT_FMTS:
        return "kquant"
    return "float"


def build_groups(
    profile: dict[str, Any],
    sens: dict[str, dict[str, float]],
    storage_key: str,
    allow_f16: bool,
    allow_split_v: bool,
) -> tuple[list[DecisionGroup], int]:
    backend = profile["backend"]
    use_f16 = allow_f16 or (backend != "vulkan" and bool(profile.get("include_f16", False)))
    tied = bool(profile.get("tied_embeddings", False))
    n_layers = int(profile["n_layers"])
    pgroups = profile["groups"]
    tinfo = {t["name"]: t for t in profile["tensors"]}

    def allowed_fmts(tname: str) -> list[str]:
        fmts = list(tinfo[tname]["eligible"])
        if not use_f16:
            fmts = [f for f in fmts if f != "f16"]
        if not fmts:
            raise ValueError(f"No eligible formats left for {tname} (allow_f16={use_f16})")
        return fmts

    def common_fmts(names: list[str], gname: str) -> list[str]:
        gfmts = set(pgroups[gname]["formats"].keys())
        cand = set(allowed_fmts(names[0])) & gfmts
        for n in names[1:]:
            cand &= set(allowed_fmts(n))
        return sorted(cand)

    def fmt_metrics(gname: str, fmt: str) -> tuple[float, float]:
        m = pgroups[gname]["formats"][fmt]
        return float(m[storage_key]), float(m["latency_us"])

    act_q8_0 = float(profile.get("act_quant_q8_0_us", 0.0))
    act_q8_k = float(profile.get("act_quant_q8_k_us", 0.0))

    groups: list[DecisionGroup] = []
    for l in range(n_layers):
        nq = f"blk.{l}.attn_q.weight"
        nk = f"blk.{l}.attn_k.weight"
        nv = f"blk.{l}.attn_v.weight"
        no = f"blk.{l}.attn_output.weight"
        ng = f"blk.{l}.ffn_gate.weight"
        nu = f"blk.{l}.ffn_up.weight"
        nd = f"blk.{l}.ffn_down.weight"

        # 1) QKV: always keep q == k; fused QKV if q == k == v, else qk_fused + v_split.
        qkv_choices: list[Choice] = []
        for f in common_fmts([nq, nk, nv], "qkv_fused"):
            st, lat = fmt_metrics("qkv_fused", f)
            d = sens[nq][f] + sens[nk][f] + sens[nv][f]
            qkv_choices.append(
                Choice(f"qkv={f}", {nq: f, nk: f, nv: f}, d, st, lat)
            )
        if allow_split_v:
            qk_fmts = common_fmts([nq, nk], "qk_fused")
            v_fmts = [f for f in allowed_fmts(nv) if f in pgroups["v_split"]["formats"]]
            for fqk in qk_fmts:
                for fv in v_fmts:
                    if fqk == fv:
                        continue
                    st_qk, lat_qk = fmt_metrics("qk_fused", fqk)
                    st_v, lat_v = fmt_metrics("v_split", fv)
                    extra_act = 0.0
                    if backend == "cpu" and act_family(fqk) != act_family(fv):
                        if act_family(fv) == "kquant":
                            extra_act = act_q8_k
                        elif act_family(fv) == "legacy":
                            extra_act = act_q8_0
                    d = sens[nq][fqk] + sens[nk][fqk] + sens[nv][fv]
                    qkv_choices.append(
                        Choice(
                            f"qk={fqk},v={fv}",
                            {nq: fqk, nk: fqk, nv: fv},
                            d,
                            st_qk + st_v,
                            lat_qk + lat_v + extra_act,
                        )
                    )
        groups.append(DecisionGroup(f"blk.{l}.qkv", qkv_choices))

        # 2) attn_out
        ao_choices = []
        for f in common_fmts([no], "attn_out"):
            st, lat = fmt_metrics("attn_out", f)
            ao_choices.append(Choice(f"o={f}", {no: f}, sens[no][f], st, lat))
        groups.append(DecisionGroup(f"blk.{l}.attn_out", ao_choices))

        # 3) ffn_gate_up (always fused: gate == up)
        gu_choices = []
        for f in common_fmts([ng, nu], "ffn_gate_up_fused"):
            st, lat = fmt_metrics("ffn_gate_up_fused", f)
            d = sens[ng][f] + sens[nu][f]
            gu_choices.append(Choice(f"gu={f}", {ng: f, nu: f}, d, st, lat))
        groups.append(DecisionGroup(f"blk.{l}.ffn_gate_up", gu_choices))

        # 4) ffn_down
        dn_choices = []
        for f in common_fmts([nd], "ffn_down"):
            st, lat = fmt_metrics("ffn_down", f)
            dn_choices.append(Choice(f"down={f}", {nd: f}, sens[nd][f], st, lat))
        groups.append(DecisionGroup(f"blk.{l}.ffn_down", dn_choices))

    # 5) Embeddings / LM head
    emb_name = "token_embd.weight"
    out_name = "output.weight"
    if tied:
        e_choices = []
        for f in common_fmts([emb_name], "lm_head"):
            st, lat = fmt_metrics("lm_head", f)
            e_choices.append(Choice(f"emb_tied={f}", {emb_name: f}, sens[emb_name][f], st, lat))
        groups.append(DecisionGroup("tied_embed_lm_head", e_choices))
    else:
        e_choices = []
        for f in common_fmts([emb_name], "lm_head"):
            st, _lat = fmt_metrics("lm_head", f)
            e_choices.append(Choice(f"emb={f}", {emb_name: f}, sens[emb_name][f], st, 0.0))
        groups.append(DecisionGroup("token_embd", e_choices))
        o_choices = []
        for f in common_fmts([out_name], "lm_head"):
            st, lat = fmt_metrics("lm_head", f)
            o_choices.append(Choice(f"lm_head={f}", {out_name: f}, sens[out_name][f], st, lat))
        groups.append(DecisionGroup("lm_head", o_choices))

    total_params = sum(int(t["rows"]) * int(t["cols"]) for t in profile["tensors"])
    return groups, total_params


def totals(
    groups: list[DecisionGroup], idxs: list[int], fixed_overhead_us: float = 0.0
) -> tuple[float, float, float]:
    d = st = 0.0
    lat = fixed_overhead_us
    for g, i in zip(groups, idxs):
        c = g.choices[i]
        d += c.distortion
        st += c.storage_bytes
        lat += c.latency_us
    return d, st, lat


def solve_with_scipy(
    groups: list[DecisionGroup], max_bytes: float, max_lat: float
) -> list[int] | None:
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:
        return None

    offsets: list[int] = []
    n_vars = 0
    for g in groups:
        offsets.append(n_vars)
        n_vars += len(g.choices)

    c_vec = np.zeros(n_vars, dtype=np.float64)
    A_rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    st_row = np.zeros(n_vars, dtype=np.float64)
    lt_row = np.zeros(n_vars, dtype=np.float64)
    for gi, g in enumerate(groups):
        off = offsets[gi]
        eq_row = np.zeros(n_vars, dtype=np.float64)
        for ci, ch in enumerate(g.choices):
            k = off + ci
            c_vec[k] = ch.distortion
            st_row[k] = ch.storage_bytes
            lt_row[k] = ch.latency_us
            eq_row[k] = 1.0
        A_rows.append(eq_row)
        lbs.append(1.0)
        ubs.append(1.0)

    A_rows.append(st_row)
    lbs.append(-np.inf)
    ubs.append(max_bytes)

    A_rows.append(lt_row)
    lbs.append(-np.inf)
    ubs.append(max_lat)

    res = milp(
        c=c_vec,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(np.vstack(A_rows), lbs, ubs),
    )
    if not res.success or res.x is None:
        return None

    idxs: list[int] = []
    for gi, g in enumerate(groups):
        off = offsets[gi]
        seg = res.x[off : off + len(g.choices)]
        idxs.append(int(np.argmax(seg)))
    return idxs


def repair_feasible(
    groups: list[DecisionGroup],
    idxs: list[int],
    max_bytes: float,
    max_lat: float,
    fixed_overhead_us: float = 0.0,
) -> list[int] | None:
    cur = list(idxs)
    for _ in range(len(groups) * 8):
        _, st, lat = totals(groups, cur, fixed_overhead_us)
        over_s = max(0.0, st - max_bytes)
        over_l = max(0.0, lat - max_lat)
        if over_s <= 0.0 and over_l <= 0.0:
            return cur
        w_s = over_s / max(max_bytes, 1.0)
        w_l = over_l / max(max_lat, 1.0)
        best_move = None
        best_ratio = float("inf")
        for gi, g in enumerate(groups):
            c0 = g.choices[cur[gi]]
            for ci, c1 in enumerate(g.choices):
                if ci == cur[gi]:
                    continue
                red_s = max(0.0, c0.storage_bytes - c1.storage_bytes) / max(max_bytes, 1.0)
                red_l = max(0.0, c0.latency_us - c1.latency_us) / max(max_lat, 1.0)
                gain = w_s * red_s + w_l * red_l
                if gain <= 1e-12:
                    continue
                inc_d = max(0.0, c1.distortion - c0.distortion)
                ratio = inc_d / gain
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_move = (gi, ci)
        if best_move is None:
            return None
        cur[best_move[0]] = best_move[1]
    _, st, lat = totals(groups, cur, fixed_overhead_us)
    return cur if (st <= max_bytes and lat <= max_lat) else None


def polish_local(
    groups: list[DecisionGroup],
    idxs: list[int],
    max_bytes: float,
    max_lat: float,
    fixed_overhead_us: float = 0.0,
) -> list[int]:
    cur = list(idxs)
    improved = True
    while improved:
        improved = False
        cur_d, cur_s, cur_l = totals(groups, cur, fixed_overhead_us)
        # 1-opt upgrade pass
        best = None
        best_d = cur_d
        for gi, g in enumerate(groups):
            c0 = g.choices[cur[gi]]
            for ci, c1 in enumerate(g.choices):
                if ci == cur[gi] or c1.distortion >= c0.distortion - 1e-15:
                    continue
                ns = cur_s - c0.storage_bytes + c1.storage_bytes
                nl = cur_l - c0.latency_us + c1.latency_us
                if ns <= max_bytes and nl <= max_lat:
                    nd = cur_d - c0.distortion + c1.distortion
                    if nd < best_d - 1e-15:
                        best_d = nd
                        best = (gi, ci)
        if best is not None:
            cur[best[0]] = best[1]
            improved = True
            continue

        # 2-opt swap pass (downgrade one group, upgrade another)
        best_pair = None
        best_pair_d = cur_d
        for i, gi in enumerate(groups):
            ci0 = gi.choices[cur[i]]
            for ci1_idx, ci1 in enumerate(gi.choices):
                if ci1_idx == cur[i] or ci1.distortion <= ci0.distortion:
                    continue
                ds1 = ci1.storage_bytes - ci0.storage_bytes
                dl1 = ci1.latency_us - ci0.latency_us
                if ds1 >= 0.0 and dl1 >= 0.0:
                    continue
                dd1 = ci1.distortion - ci0.distortion
                for j, gj in enumerate(groups):
                    if j == i:
                        continue
                    cj0 = gj.choices[cur[j]]
                    for cj1_idx, cj1 in enumerate(gj.choices):
                        if cj1_idx == cur[j]:
                            continue
                        dd2 = cj1.distortion - cj0.distortion
                        if dd1 + dd2 >= -1e-15:
                            continue
                        ns = cur_s + ds1 + (cj1.storage_bytes - cj0.storage_bytes)
                        nl = cur_l + dl1 + (cj1.latency_us - cj0.latency_us)
                        if ns <= max_bytes and nl <= max_lat and (cur_d + dd1 + dd2 < best_pair_d - 1e-15):
                            best_pair_d = cur_d + dd1 + dd2
                            best_pair = (i, ci1_idx, j, cj1_idx)
        if best_pair is not None:
            i, ci1_idx, j, cj1_idx = best_pair
            cur[i] = ci1_idx
            cur[j] = cj1_idx
            improved = True
    return cur


def solve_with_numpy_lagrangian(
    groups: list[DecisionGroup],
    max_bytes: float,
    max_lat: float,
    fixed_overhead_us: float = 0.0,
) -> list[int]:
    scale_d = max(
        sum(max(c.distortion for c in g.choices) - min(c.distortion for c in g.choices) for g in groups),
        1e-12,
    )
    lam_s = 0.0
    lam_l = 0.0
    best_idxs: list[int] | None = None
    best_d = float("inf")

    for step in range(400):
        idxs = []
        for g in groups:
            scores = [
                (c.distortion / scale_d)
                + lam_s * (c.storage_bytes / max(max_bytes, 1.0))
                + lam_l * (c.latency_us / max(max_lat, 1.0))
                for c in g.choices
            ]
            idxs.append(int(np.argmin(scores)))
        cand = repair_feasible(groups, idxs, max_bytes, max_lat, fixed_overhead_us)
        if cand is not None:
            cand = polish_local(groups, cand, max_bytes, max_lat, fixed_overhead_us)
            cd, _cs, _cl = totals(groups, cand, fixed_overhead_us)
            if cd < best_d:
                best_d = cd
                best_idxs = cand
        _, st, lat = totals(groups, idxs, fixed_overhead_us)
        eta = 2.0 / np.sqrt(step + 1.0)
        lam_s = max(0.0, lam_s + eta * (st - max_bytes) / max(max_bytes, 1.0))
        lam_l = max(0.0, lam_l + eta * (lat - max_lat) / max(max_lat, 1.0))

    if best_idxs is None:
        min_s = [int(np.argmin([c.storage_bytes for c in g.choices])) for g in groups]
        repaired = repair_feasible(groups, min_s, max_bytes, max_lat, fixed_overhead_us)
        if repaired is None:
            min_l = [int(np.argmin([c.latency_us for c in g.choices])) for g in groups]
            repaired = repair_feasible(groups, min_l, max_bytes, max_lat, fixed_overhead_us)
        if repaired is None:
            raise RuntimeError(
                f"Infeasible constraints: max_bytes={max_bytes:.0f}, max_latency_us={max_lat:.2f}"
            )
        best_idxs = polish_local(groups, repaired, max_bytes, max_lat, fixed_overhead_us)
    return best_idxs


def main() -> int:
    ap = argparse.ArgumentParser(description="Solve two-constraint True-Fisher ILP quantization plan")
    ap.add_argument("--profile", required=True, help="Path to kernel_profile.json")
    ap.add_argument("--sensitivity", required=True, help="Path to sensitivity.json")
    ap.add_argument("--out", required=True, help="Output plan.json path")
    ap.add_argument("--max-bytes", type=float, default=None, help="Hard storage budget (bytes)")
    ap.add_argument("--avg-bits", type=float, default=None, help="Target avg bits per linear param")
    ap.add_argument("--max-latency-us", type=float, default=None, help="Hard latency budget (us)")
    ap.add_argument(
        "--target-tok-s",
        type=float,
        default=None,
        help="Target min decode tok/s (sets max_latency_us = 1e6 / target_tok_s)",
    )
    ap.add_argument(
        "--latency-ratio",
        type=float,
        default=1.0,
        help="Latency cap relative to max possible latency when --max-latency-us is omitted",
    )
    ap.add_argument(
        "--storage-metric",
        choices=("auto", "disk", "cpu_repack", "vk_vram"),
        default="auto",
    )
    ap.add_argument("--allow-f16", action="store_true", help="Allow f16 on Vulkan")
    ap.add_argument(
        "--allow-split-v",
        action="store_true",
        help="Allow qk_fused + v_split (default off on Vulkan to keep fused QKV/RoPE/KV)",
    )
    args = ap.parse_args()

    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    sens_doc = json.loads(Path(args.sensitivity).read_text(encoding="utf-8"))
    sens = sens_doc["tensors"]
    storage_key = pick_storage_key(profile["backend"], args.storage_metric)

    groups, total_params = build_groups(
        profile,
        sens,
        storage_key=storage_key,
        allow_f16=args.allow_f16,
        allow_split_v=args.allow_split_v,
    )

    fixed_overhead_us = float(profile.get("fixed_overhead_us", 0.0))
    min_bytes = sum(min(c.storage_bytes for c in g.choices) for g in groups)
    max_poss_bytes = sum(max(c.storage_bytes for c in g.choices) for g in groups)
    min_lat = fixed_overhead_us + sum(min(c.latency_us for c in g.choices) for g in groups)
    max_poss_lat = fixed_overhead_us + sum(max(c.latency_us for c in g.choices) for g in groups)

    if args.max_bytes is not None:
        max_bytes = float(args.max_bytes)
    elif args.avg_bits is not None:
        max_bytes = total_params * (float(args.avg_bits) / 8.0)
    else:
        max_bytes = min_bytes + 0.35 * (max_poss_bytes - min_bytes)

    if args.max_latency_us is not None:
        max_lat = float(args.max_latency_us)
    elif args.target_tok_s is not None:
        max_lat = 1e6 / float(args.target_tok_s)
    else:
        max_lat = max_poss_lat * float(args.latency_ratio)

    if max_bytes + 1.0 < min_bytes:
        raise SystemExit(
            f"Storage budget infeasible: max_bytes={max_bytes:.0f} < min_possible={min_bytes:.0f}"
        )
    if max_lat + 1e-6 < min_lat:
        raise SystemExit(
            f"Latency budget infeasible: max_latency_us={max_lat:.2f} < min_possible={min_lat:.2f}"
        )

    eff_max_lat = max_lat - fixed_overhead_us
    solver_name = "scipy-highs"
    idxs = solve_with_scipy(groups, max_bytes, eff_max_lat)
    if idxs is None:
        solver_name = "numpy-lagrangian"
        idxs = solve_with_numpy_lagrangian(groups, max_bytes, max_lat, fixed_overhead_us)

    tot_d, tot_s, tot_l = totals(groups, idxs, fixed_overhead_us)
    assert tot_s <= max_bytes + 1e-3, f"Storage violated: {tot_s} > {max_bytes}"
    assert tot_l <= max_lat + 1e-3, f"Latency violated: {tot_l} > {max_lat}"

    tensors_plan: dict[str, str] = {}
    counts: dict[str, int] = {}
    for g, ci in zip(groups, idxs):
        for tname, fmt in g.choices[ci].assignments.items():
            tensors_plan[tname] = fmt
            counts[fmt] = counts.get(fmt, 0) + 1

    # Also mirror tied output.weight if absent in GGUF (harmless & explicit).
    eff_bpe = (tot_s * 8.0) / max(total_params, 1)
    plan = {
        "schema_version": 1,
        "metadata": {
            "model": profile["model"],
            "backend": profile["backend"],
            "solver": solver_name,
            "storage_metric": storage_key,
            "max_bytes": max_bytes,
            "max_latency_us": max_lat,
            "total_bytes": tot_s,
            "total_latency_us": tot_l,
            "fixed_overhead_us": fixed_overhead_us,
            "pred_decode_tok_s": (1e6 / tot_l) if tot_l > 0 else 0.0,
            "total_fisher_distortion": tot_d,
            "effective_bpe": eff_bpe,
            "dtype_counts": dict(sorted(counts.items())),
            "min_possible_bytes": min_bytes,
            "min_possible_latency_us": min_lat,
        },
        "tensors": dict(sorted(tensors_plan.items())),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"plan        : solver={solver_name} metric={storage_key} "
        f"bytes={tot_s / (1024*1024):.2f}/{max_bytes / (1024*1024):.2f} MiB ({eff_bpe:.3f} bpe) "
        f"lat={tot_l:.1f}/{max_lat:.1f} us fisher={tot_d:.6g} counts={dict(sorted(counts.items()))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
