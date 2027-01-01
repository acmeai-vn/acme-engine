# Reproducible Benchmarks

This directory stores verified raw benchmark artifacts and the exact commands used to reproduce them.

## Files

- [`v0.12.4_colab_t4_qwen3_0.6b.json`](v0.12.4_colab_t4_qwen3_0.6b.json) — Google Colab NVIDIA Tesla T4 (`sm_75`) measurements for `Qwen3-0.6B-Q4_K_M.gguf` (`v0.12.4`, commit `b7623ed`), including single-stream (`pp512`, `pp2048`, `kv=q8/f16`), `--draft-ngram 3`, 5-run statistical summary, `serve --parallel 8` (`24` req/level), and `llama.cpp` CUDA baselines (`-d 0`, `-d 512`, `-d 2048`).

## Reproduction Commands

### Single-Stream Multi-Run (`acme-engine bench`)

```bash
acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf \
  --gpu-backend cuda --gpu-offload all --kv-type q8 \
  --n-prompt 512 --tokens 128 --runs 5 --warmup 1 \
  --json-out bench_qwen3_0.6b.json
```

### Concurrent Serving (`tools/bench_serve.py`)

```bash
acme-engine serve --model Qwen3-0.6B-Q4_K_M.gguf \
  --gpu-backend cuda --gpu-offload all --kv-type q8 \
  --host 127.0.0.1 --port 18080 --parallel 8 --ctx-size 16384 \
  --max-connections 64 --metrics

python3 tools/bench_serve.py \
  --url http://127.0.0.1:18080 --name acme-engine \
  --model Qwen3-0.6B-Q4_K_M.gguf \
  --concurrency 1,4,8 --requests-per-level 24 \
  --prompt-tokens 256 --max-tokens 64 --warmup 2 \
  --json-out serve_acme.json
```

### `llama.cpp` Fair-Depth Comparison (`llama-bench`)

`acme-engine bench` decodes `tg128` at full prompt KV depth (`pos=512..639` for `pp512`, `pos=2048..2175` for `pp2048`). Always compare both `-d 0` and fair-depth `-d 512` / `-d 2048`:

```bash
llama-bench -m Qwen3-0.6B-Q4_K_M.gguf -ngl 99 -fa 1 -p 512 -n 128 -ctk q8_0 -ctv q8_0
llama-bench -m Qwen3-0.6B-Q4_K_M.gguf -ngl 99 -fa 1 -p 0 -n 128 -d 512 -ctk q8_0 -ctv q8_0
llama-bench -m Qwen3-0.6B-Q4_K_M.gguf -ngl 99 -fa 1 -p 0 -n 128 -d 2048 -ctk q8_0 -ctv q8_0
```

One-click Colab runner: [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb).
