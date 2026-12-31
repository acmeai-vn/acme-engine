#!/usr/bin/env python3
"""Reproducible concurrent OpenAI HTTP/SSE benchmark harness (pure Python stdlib).

Usage:
  python tools/bench_serve.py --url http://127.0.0.1:8080 --name acme-engine \
      --model Qwen3-0.6B-Q4_K_M.gguf --concurrency 1,4,8 \
      --requests-per-level 8 --max-tokens 64 --prompt-tokens 256 \
      --warmup 2 --json-out bench_acme.json

  python tools/bench_serve.py --compare bench_acme.json bench_llama.json
"""

import argparse
import concurrent.futures
import http.client
import json
import math
import statistics
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def make_prompt(approx_tokens: int) -> str:
    seed_sentence = (
        "Summarize how quantized KV caches and continuous batching reduce latency "
        "for concurrent language model inference on modern GPUs and CPUs. "
    )
    words_per_repeat = len(seed_sentence.split())
    repeats = max(1, math.ceil(approx_tokens / max(words_per_repeat, 1)))
    words = (seed_sentence * repeats).split()[: max(approx_tokens, 8)]
    return " ".join(words)


def stats_of(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n
    std = statistics.stdev(s) if n > 1 else 0.0

    def pct(p: float) -> float:
        if n == 1:
            return s[0]
        pos = (p / 100.0) * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return {
        "mean": mean,
        "std": std,
        "min": s[0],
        "p50": pct(50.0),
        "p95": pct(95.0),
        "p99": pct(99.0),
        "max": s[-1],
    }


def open_conn(parsed: urllib.parse.SplitResult, timeout: float) -> http.client.HTTPConnection:
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def scrape_metrics(url: str, timeout: float) -> Dict[str, float]:
    parsed = urllib.parse.urlsplit(url)
    conn = None
    out: Dict[str, float] = {}
    try:
        conn = open_conn(parsed, timeout)
        conn.request("GET", "/metrics", headers={"Connection": "close"})
        resp = conn.getresponse()
        if resp.status != 200:
            return out
        text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()
    return out


def send_one(
    parsed: urllib.parse.SplitResult,
    endpoint: str,
    payload_bytes: bytes,
    headers: Dict[str, str],
    stream: bool,
    timeout: float,
) -> Dict[str, Any]:
    conn = None
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    chunk_count = 0
    completion_tokens = 0
    status = 0
    err: Optional[str] = None
    try:
        conn = open_conn(parsed, timeout)
        conn.request("POST", endpoint, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            _ = resp.read()
            return {
                "status": status,
                "ok": False,
                "e2e_ms": (time.perf_counter() - t0) * 1000.0,
                "ttft_ms": None,
                "tpot_ms": None,
                "tokens": 0,
                "error": f"HTTP {status}",
            }
        if not stream:
            raw = resp.read()
            now = time.perf_counter()
            data = json.loads(raw.decode("utf-8", errors="replace"))
            usage = data.get("usage") or {}
            completion_tokens = int(usage.get("completion_tokens") or 0)
            e2e_ms = (now - t0) * 1000.0
            tpot_ms = (e2e_ms / completion_tokens) if completion_tokens > 0 else None
            return {
                "status": status,
                "ok": True,
                "e2e_ms": e2e_ms,
                "ttft_ms": e2e_ms,
                "tpot_ms": tpot_ms,
                "tokens": completion_tokens,
                "error": None,
            }

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                text_piece = ""
                if isinstance(c0.get("delta"), dict):
                    text_piece = c0["delta"].get("content") or ""
                elif isinstance(c0.get("text"), str):
                    text_piece = c0["text"]
                if text_piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    chunk_count += 1

        end_t = time.perf_counter()
        tokens = completion_tokens if completion_tokens > 0 else chunk_count
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((end_t - t0) * 1000.0)
        if first_tok_t is not None and last_tok_t is not None and tokens > 1:
            tpot_ms = ((last_tok_t - first_tok_t) * 1000.0) / max(tokens - 1, 1)
        elif tokens > 0:
            tpot_ms = ((end_t - t0) * 1000.0) / tokens
        else:
            tpot_ms = None
        return {
            "status": status,
            "ok": True,
            "e2e_ms": (end_t - t0) * 1000.0,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "tokens": tokens,
            "error": None,
        }
    except Exception as exc:
        err = str(exc)
        return {
            "status": status,
            "ok": False,
            "e2e_ms": (time.perf_counter() - t0) * 1000.0,
            "ttft_ms": None,
            "tpot_ms": None,
            "tokens": 0,
            "error": err,
        }
    finally:
        if conn is not None:
            conn.close()


def build_payload(endpoint: str, model: str, prompt: str, max_tokens: int, temperature: float, stream: bool) -> bytes:
    body: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if endpoint.endswith("/chat/completions"):
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    return json.dumps(body).encode("utf-8")


def run_level(
    parsed: urllib.parse.SplitResult,
    endpoint: str,
    payload: bytes,
    headers: Dict[str, str],
    stream: bool,
    timeout: float,
    concurrency: int,
    requests_per_level: int,
) -> Dict[str, Any]:
    total = max(requests_per_level, concurrency)
    t_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(send_one, parsed, endpoint, payload, headers, stream, timeout)
            for _ in range(total)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_s = max(time.perf_counter() - t_start, 1e-6)

    ok_res = [r for r in results if r["ok"]]
    rejected_503 = sum(1 for r in results if r["status"] == 503)
    failed = len(results) - len(ok_res)
    total_tokens = sum(int(r["tokens"]) for r in ok_res)
    ttfts = [float(r["ttft_ms"]) for r in ok_res if r["ttft_ms"] is not None]
    tpots = [float(r["tpot_ms"]) for r in ok_res if r["tpot_ms"] is not None]
    e2es = [float(r["e2e_ms"]) for r in ok_res]

    return {
        "concurrency": concurrency,
        "total_requests": total,
        "ok_requests": len(ok_res),
        "rejected_503": rejected_503,
        "failed_requests": failed,
        "wall_s": wall_s,
        "total_tokens": total_tokens,
        "agg_tok_s": total_tokens / wall_s,
        "req_s": len(ok_res) / wall_s,
        "ttft_ms": stats_of(ttfts),
        "tpot_ms": stats_of(tpots),
        "e2e_ms": stats_of(e2es),
    }


def print_summary_table(report: Dict[str, Any]) -> None:
    print(f"\n### Serve Benchmark: `{report['name']}` ({report['model']})")
    print(
        "| Concurrency | OK/Total | 503 | Agg tok/s | Req/s | TTFT mean±std (p50/p95/p99 ms) | TPOT mean±std (p50/p95/p99 ms) | E2E p95 ms |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lvl in report["levels"]:
        tt = lvl["ttft_ms"]
        tp = lvl["tpot_ms"]
        e2e = lvl["e2e_ms"]
        print(
            f"| {lvl['concurrency']} | {lvl['ok_requests']}/{lvl['total_requests']} | {lvl['rejected_503']} | "
            f"{lvl['agg_tok_s']:.1f} | {lvl['req_s']:.2f} | "
            f"{tt['mean']:.1f}±{tt['std']:.1f} ({tt['p50']:.1f}/{tt['p95']:.1f}/{tt['p99']:.1f}) | "
            f"{tp['mean']:.2f}±{tp['std']:.2f} ({tp['p50']:.2f}/{tp['p95']:.2f}/{tp['p99']:.2f}) | "
            f"{e2e['p95']:.1f} |"
        )


def compare_reports(path_a: str, path_b: str) -> int:
    with open(path_a, encoding="utf-8") as fa:
        a = json.load(fa)
    with open(path_b, encoding="utf-8") as fb:
        b = json.load(fb)
    map_a = {int(x["concurrency"]): x for x in a["levels"]}
    map_b = {int(x["concurrency"]): x for x in b["levels"]}
    concs = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not concs:
        print("No overlapping concurrency levels to compare.", file=sys.stderr)
        return 1
    na, nb = a.get("name", path_a), b.get("name", path_b)
    print(f"\n### Concurrent Serving Comparison: `{na}` vs. `{nb}`")
    print(
        f"| Concurrency | {na} tok/s | {nb} tok/s | Delta | {na} TTFT p95 | {nb} TTFT p95 | {na} TPOT p95 | {nb} TPOT p95 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in concs:
        la, lb = map_a[c], map_b[c]
        ta, tb = la["agg_tok_s"], lb["agg_tok_s"]
        delta = f"{((ta / tb) - 1.0) * 100.0:+.1f}%" if tb > 0 else "N/A"
        print(
            f"| {c} | {ta:.1f} | {tb:.1f} | **{delta}** | "
            f"{la['ttft_ms']['p95']:.1f} ms | {lb['ttft_ms']['p95']:.1f} ms | "
            f"{la['tpot_ms']['p95']:.2f} ms | {lb['tpot_ms']['p95']:.2f} ms |"
        )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Concurrent OpenAI HTTP/SSE benchmark harness")
    p.add_argument("--compare", nargs=2, metavar=("JSON_A", "JSON_B"), help="Compare two JSON reports")
    p.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    p.add_argument("--name", default="acme-engine", help="Display name for report")
    p.add_argument("--model", default="default", help="Model field in request payload")
    p.add_argument("--endpoint", default="/v1/chat/completions", help="OpenAI endpoint path")
    p.add_argument("--concurrency", default="1,4,8", help="Comma-separated concurrency levels")
    p.add_argument("--requests-per-level", type=int, default=8, help="Requests per concurrency level")
    p.add_argument("--prompt-tokens", type=int, default=256, help="Approximate prompt length in tokens")
    p.add_argument("--max-tokens", type=int, default=64, help="max_tokens per request")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--warmup", type=int, default=2, help="Sequential warmup requests")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout (s)")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    p.add_argument("--json-out", default=None, help="Output JSON path (UTF-8 without BOM)")
    args = p.parse_args()

    if args.compare:
        return compare_reports(args.compare[0], args.compare[1])

    parsed = urllib.parse.urlsplit(args.url)
    stream = not args.no_stream
    prompt = make_prompt(args.prompt_tokens)
    payload = build_payload(args.endpoint, args.model, prompt, args.max_tokens, args.temperature, stream)
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Connection": "close",
    }
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    for _ in range(max(0, args.warmup)):
        _ = send_one(parsed, args.endpoint, payload, headers, stream, args.timeout)

    metrics_before = scrape_metrics(args.url, min(args.timeout, 5.0))
    concs = [max(1, int(x.strip())) for x in args.concurrency.split(",") if x.strip()]
    levels = [
        run_level(parsed, args.endpoint, payload, headers, stream, args.timeout, c, args.requests_per_level)
        for c in concs
    ]
    metrics_after = scrape_metrics(args.url, min(args.timeout, 5.0))

    metrics_delta: Dict[str, float] = {}
    for key in (
        "acme_requests_total",
        "acme_http_connections_rejected_total",
        "acme_queue_rejected_total",
        "acme_ttft_ms_count",
        "acme_tpot_ms_count",
    ):
        if key in metrics_after:
            metrics_delta[key] = metrics_after[key] - metrics_before.get(key, 0.0)

    report = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": args.name,
        "url": args.url,
        "model": args.model,
        "endpoint": args.endpoint,
        "stream": stream,
        "prompt_tokens_approx": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "requests_per_level": args.requests_per_level,
        "warmup": args.warmup,
        "levels": levels,
        "metrics_delta": metrics_delta,
    }
    print_summary_table(report)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nJSON report written -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
