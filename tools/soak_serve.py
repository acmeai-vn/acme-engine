#!/usr/bin/env python3
"""Long-running HTTP/SSE soak & leak-detection harness for `acme-engine serve`.

Uses only Python 3 standard library. Exercises persistent HTTP/1.1 Keep-Alive
requests, SSE streaming responses, and intentional mid-stream disconnects to
verify zero slot leaks, bounded connection counts, stable RSS, and low error
rates over minutes or hours.

Example:
  python tools/soak_serve.py --url http://127.0.0.1:8080 --duration-sec 1800 \
      --concurrency 4 --max-tokens 32 --json-out soak_report.json
"""

import argparse
import concurrent.futures
import http.client
import json
import math
import random
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def make_prompt(approx_tokens: int) -> str:
    seed = (
        "Explain briefly how quantized KV cache and continuous batching keep "
        "local language model serving responsive under concurrent traffic. "
    )
    words_per_rep = max(1, len(seed.split()))
    reps = max(1, math.ceil(approx_tokens / words_per_rep))
    return " ".join((seed * reps).split()[: max(approx_tokens, 8)])


def open_conn(parsed: urllib.parse.SplitResult, timeout: float) -> http.client.HTTPConnection:
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def scrape_json(parsed: urllib.parse.SplitResult, path: str, timeout: float) -> Optional[Dict[str, Any]]:
    conn = None
    try:
        conn = open_conn(parsed, timeout)
        conn.request("GET", path, headers={"Connection": "close"})
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def scrape_metrics(parsed: urllib.parse.SplitResult, timeout: float) -> Dict[str, float]:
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
            try:
                conn.close()
            except Exception:
                pass
    return out


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def worker_loop(
    worker_id: int,
    parsed: urllib.parse.SplitResult,
    args: argparse.Namespace,
    prompt: str,
    stop_at: float,
    stats_lock: threading.Lock,
    agg: Dict[str, Any],
) -> None:
    rng = random.Random(1000 + worker_id)
    ka_conn: Optional[http.client.HTTPConnection] = None

    def close_ka() -> None:
        nonlocal ka_conn
        if ka_conn is not None:
            try:
                ka_conn.close()
            except Exception:
                pass
            ka_conn = None

    base_headers = {"Content-Type": "application/json"}
    if args.api_key:
        base_headers["Authorization"] = f"Bearer {args.api_key}"

    while time.monotonic() < stop_at:
        roll = rng.random()
        do_stream = roll < args.stream_ratio
        do_cancel = do_stream and (rng.random() < args.cancel_rate)
        payload = json.dumps(
            {
                "model": args.model,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": do_stream,
            }
        ).encode("utf-8")

        t0 = time.monotonic()
        ok = False
        cancelled = False
        err_msg: Optional[str] = None
        toks = 0

        if not do_stream:
            headers = dict(base_headers)
            headers["Connection"] = "keep-alive" if args.keep_alive else "close"
            for attempt in range(2):
                try:
                    if ka_conn is None or not args.keep_alive:
                        close_ka()
                        ka_conn = open_conn(parsed, args.timeout)
                    ka_conn.request("POST", "/v1/completions", body=payload, headers=headers)
                    resp = ka_conn.getresponse()
                    raw = resp.read()
                    if resp.status == 200:
                        data = json.loads(raw.decode("utf-8", errors="replace"))
                        toks = int(data.get("usage", {}).get("completion_tokens", 0))
                        ok = True
                    else:
                        err_msg = f"HTTP {resp.status}"
                    if not args.keep_alive or resp.getheader("Connection", "").lower() == "close":
                        close_ka()
                    break
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError) as e:
                    close_ka()
                    if attempt == 0 and args.keep_alive:
                        continue
                    err_msg = str(e)
                except Exception as e:
                    close_ka()
                    err_msg = str(e)
                    break
        else:
            conn = None
            headers = dict(base_headers)
            headers["Connection"] = "close"
            try:
                conn = open_conn(parsed, args.timeout)
                conn.request("POST", "/v1/completions", body=payload, headers=headers)
                resp = conn.getresponse()
                if resp.status != 200:
                    err_msg = f"HTTP {resp.status}"
                    _ = resp.read()
                else:
                    cancel_after = 1 if do_cancel else 0
                    chunks = 0
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        if line.startswith(b"data: "):
                            data_str = line[6:].strip()
                            if data_str == b"[DONE]":
                                ok = True
                                break
                            chunks += 1
                            if do_cancel and chunks >= cancel_after:
                                cancelled = True
                                ok = True
                                break
                    if not ok and not cancelled:
                        err_msg = "incomplete_sse"
            except Exception as e:
                err_msg = str(e)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        dt_ms = (time.monotonic() - t0) * 1e3
        with stats_lock:
            agg["requests"] += 1
            if cancelled:
                agg["cancelled"] += 1
            elif ok:
                agg["ok"] += 1
                agg["tokens"] += toks
                agg["latencies_ms"].append(dt_ms)
            else:
                agg["errors"] += 1
                if err_msg and len(agg["sample_errors"]) < 10:
                    agg["sample_errors"].append(err_msg)

    close_ka()


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-running soak test for acme-engine serve")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--duration-sec", type=float, default=1800.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--keep-alive", dest="keep_alive", action="store_true", default=True)
    ap.add_argument("--no-keep-alive", dest="keep_alive", action="store_false")
    ap.add_argument("--stream-ratio", type=float, default=0.4)
    ap.add_argument("--cancel-rate", type=float, default=0.1)
    ap.add_argument("--sample-interval-sec", type=float, default=10.0)
    ap.add_argument("--warmup-sec", type=float, default=5.0)
    ap.add_argument("--max-rss-growth-pct", type=float, default=15.0)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    parsed = urllib.parse.urlsplit(args.url)
    health0 = scrape_json(parsed, "/health", args.timeout)
    if health0 is None:
        print(f"[ERROR] Cannot reach {args.url}/health", file=sys.stderr)
        return 2

    prompt = make_prompt(args.prompt_tokens)
    stats_lock = threading.Lock()
    agg: Dict[str, Any] = {
        "requests": 0,
        "ok": 0,
        "cancelled": 0,
        "errors": 0,
        "tokens": 0,
        "latencies_ms": [],
        "sample_errors": [],
    }
    samples: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    stop_at = t_start + max(1.0, args.duration_sec)
    baseline_rss: Optional[float] = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [
            pool.submit(worker_loop, i, parsed, args, prompt, stop_at, stats_lock, agg)
            for i in range(max(1, args.concurrency))
        ]
        while any(not f.done() for f in futs):
            time.sleep(min(args.sample_interval_sec, max(0.2, stop_at - time.monotonic())))
            elapsed = time.monotonic() - t_start
            m = scrape_metrics(parsed, args.timeout)
            rss = m.get("acme_rss_peak_bytes")
            if baseline_rss is None and rss is not None and elapsed >= min(args.warmup_sec, args.duration_sec * 0.4):
                baseline_rss = rss
            samples.append(
                {
                    "elapsed_sec": round(elapsed, 2),
                    "rss_peak_bytes": rss,
                    "slots_busy": m.get("acme_slots_busy", 0.0),
                    "conn_active": m.get("acme_http_connections_active", 0.0),
                    "keepalive_total": m.get("acme_http_keepalive_requests_total", 0.0),
                    "timed_out_total": m.get("acme_requests_timed_out_total", 0.0),
                }
            )
        for f in futs:
            f.result()

    # Wait briefly for in-flight cancellations to drain before final leak check.
    drain_deadline = time.monotonic() + 2.0
    final_health: Optional[Dict[str, Any]] = None
    final_metrics: Dict[str, float] = {}
    while time.monotonic() < drain_deadline:
        final_health = scrape_json(parsed, "/health", args.timeout)
        final_metrics = scrape_metrics(parsed, args.timeout)
        busy = int(final_health.get("slots_busy", 0)) if final_health else 0
        if busy == 0:
            break
        time.sleep(0.1)

    total_reqs = agg["requests"]
    err_rate = (agg["errors"] / total_reqs) if total_reqs > 0 else 1.0
    final_rss = final_metrics.get("acme_rss_peak_bytes")
    if baseline_rss is None and samples:
        for s in samples:
            if s.get("rss_peak_bytes"):
                baseline_rss = float(s["rss_peak_bytes"])
                break
    rss_growth_pct = 0.0
    if baseline_rss and final_rss and baseline_rss > 0:
        rss_growth_pct = ((final_rss - baseline_rss) / baseline_rss) * 100.0

    slots_busy_final = int(final_health.get("slots_busy", -1)) if final_health else -1
    conn_active_final = int(final_health.get("connections_active", -1)) if final_health else -1
    keepalive_total = int(final_metrics.get("acme_http_keepalive_requests_total", 0))
    timed_out_total = int(final_metrics.get("acme_requests_timed_out_total", 0))
    elapsed_total = time.monotonic() - t_start

    passed = (
        total_reqs > 0
        and err_rate <= args.max_error_rate
        and slots_busy_final == 0
        and conn_active_final <= 1
        and rss_growth_pct <= args.max_rss_growth_pct
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "duration_sec": round(elapsed_total, 2),
        "concurrency": args.concurrency,
        "keep_alive": args.keep_alive,
        "stream_ratio": args.stream_ratio,
        "cancel_rate": args.cancel_rate,
        "requests_total": total_reqs,
        "ok": agg["ok"],
        "cancelled": agg["cancelled"],
        "errors": agg["errors"],
        "error_rate": round(err_rate, 6),
        "tokens_total": agg["tokens"],
        "latency_p50_ms": round(percentile(agg["latencies_ms"], 50.0), 2),
        "latency_p95_ms": round(percentile(agg["latencies_ms"], 95.0), 2),
        "latency_p99_ms": round(percentile(agg["latencies_ms"], 99.0), 2),
        "keepalive_requests_total": keepalive_total,
        "timed_out_total": timed_out_total,
        "slots_busy_final": slots_busy_final,
        "connections_active_final": conn_active_final,
        "baseline_rss_bytes": baseline_rss,
        "final_rss_bytes": final_rss,
        "rss_growth_pct": round(rss_growth_pct, 2),
        "sample_errors": agg["sample_errors"],
        "samples": samples,
        "passed": passed,
    }

    print("### Soak Test Summary (`acme-engine serve`)")
    print("| Metric | Value | Status |")
    print("|---|---:|---|")
    print(f"| Duration / Concurrency | `{elapsed_total:.1f}s` / `{args.concurrency}` | — |")
    print(f"| Requests (OK / Cancel / Err) | `{total_reqs}` (`{agg['ok']}` / `{agg['cancelled']}` / `{agg['errors']}`) | `{'OK' if err_rate <= args.max_error_rate else 'FAIL'}` ({err_rate*100:.2f}%) |")
    print(f"| Latency P50 / P95 / P99 | `{report['latency_p50_ms']} / {report['latency_p95_ms']} / {report['latency_p99_ms']} ms` | — |")
    print(f"| Keep-Alive reused requests | `{keepalive_total}` | — |")
    print(f"| Timed-out requests | `{timed_out_total}` | — |")
    print(f"| Post-drain `slots_busy` | `{slots_busy_final}` | `{'OK' if slots_busy_final == 0 else 'FAIL'}` |")
    print(f"| Post-drain `connections_active` | `{conn_active_final}` | `{'OK' if conn_active_final <= 1 else 'FAIL'}` |")
    print(f"| RSS growth vs baseline | `{rss_growth_pct:.2f}%` (limit `{args.max_rss_growth_pct:.1f}%`) | `{'OK' if rss_growth_pct <= args.max_rss_growth_pct else 'FAIL'}` |")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"JSON report written -> {args.json_out}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
