#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-../models/qwen3-0.6b-q4_0.gguf}"
PROMPT_TOKENS="${2:-512}"
GEN_TOKENS="${3:-128}"
THREADS="${4:-auto}"
KERNEL="${5:-auto}"
CSV="${6:-../bench/results.csv}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$ENGINE_DIR"
cargo build --release
ARGS=(bench --model "$MODEL" --n-prompt "$PROMPT_TOKENS" --tokens "$GEN_TOKENS" --threads "$THREADS" --kernel "$KERNEL")
if [[ -n "$CSV" ]]; then
    ARGS+=(--csv "$CSV")
fi
./target/release/engine "${ARGS[@]}"
