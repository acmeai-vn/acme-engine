#!/usr/bin/env bash
set -euo pipefail

if ! command -v cargo >/dev/null 2>&1; then
  if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "[build_cuda] Installing minimal Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

if [ -n "${ACME_CUDA_ARCHS:-}" ]; then
  echo "[build_cuda] Building acme-engine (--features gpu-cuda) with ACME_CUDA_ARCHS=${ACME_CUDA_ARCHS}..."
else
  echo "[build_cuda] Building acme-engine (--features gpu-cuda) with auto-detected sm_75+ targets..."
fi

cargo build --release --features gpu-cuda

./target/release/acme-engine version
TMP_GGUF="/tmp/acme-cuda-selftest.gguf"
./target/release/acme-engine selftest --out "${TMP_GGUF}"
echo "[build_cuda] Running NumericBridge parity check (CPU ref vs CUDA)..."
./target/release/acme-engine parity --model "${TMP_GGUF}" --ref cpu --cand cuda
rm -f "${TMP_GGUF}"

if [ -n "${OUT_BIN:-}" ]; then
  mkdir -p "$(dirname "${OUT_BIN}")"
  cp target/release/acme-engine "${OUT_BIN}"
  echo "[build_cuda] Installed binary to ${OUT_BIN}"
fi
