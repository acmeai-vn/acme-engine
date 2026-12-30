"""Unit tests for AquaPIC input-wise error compensation (`compensate_aquapic.py`)."""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compensate_aquapic import (  # noqa: E402
    build_hessian_inv_chol,
    compensate_matrix_aquapic,
    rewrite_gguf_with_f32_overrides,
)
from quant_sim import quant_dequant  # noqa: E402


def _make_correlated_problem(seed: int = 7, out_dim: int = 48, in_dim: int = 512, n_tok: int = 1024):
    rng = np.random.default_rng(seed)
    # Strong 100:1 eigenvalue spectrum with cross-channel correlation across blocks.
    q_orth, _ = np.linalg.qr(rng.standard_normal((in_dim, in_dim)))
    eig = np.geomspace(10.0, 0.1, in_dim)
    x = (rng.standard_normal((n_tok, in_dim)) * eig[None, :]) @ q_orth.T
    w = rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.08
    return x.astype(np.float64), w


def test_all_six_formats_improve_mse() -> None:
    x, w = _make_correlated_problem()
    xtx = x.T @ x
    chol = build_hessian_inv_chol(xtx, x.shape[0], damp=0.01)
    assert chol is not None
    h_mat, u_upper = chol

    y_ref = x @ w.astype(np.float64).T
    for fmt in ("q4_0", "iq4_nl", "q5_0", "q4_k", "q6_k", "q8_0"):
        w_tilde, q_full, mse_rtn, mse_comp = compensate_matrix_aquapic(
            w, fmt, h_mat, u_upper, scale_search=True
        )
        # Re-quantizing saved F32 `w_tilde` must match `q_full` bit-for-bit.
        q_re = quant_dequant(w_tilde, fmt)
        max_diff = float(np.max(np.abs(q_re - q_full)))
        assert max_diff == 0.0, f"{fmt}: re-quant diff {max_diff} != 0"

        y_rtn = x @ quant_dequant(w, fmt).astype(np.float64).T
        y_comp = x @ q_re.astype(np.float64).T
        err_rtn = float(np.mean((y_ref - y_rtn) ** 2))
        err_comp = float(np.mean((y_ref - y_comp) ** 2))
        assert err_comp < err_rtn, f"{fmt}: comp MSE {err_comp:.6e} >= rtn MSE {err_rtn:.6e}"
        ratio = err_comp / err_rtn
        print(
            f"[test_aquapic] {fmt:6s}: output_mse rtn={err_rtn:.6e} comp={err_comp:.6e} "
            f"(ratio={ratio:.4f}, hessian_ratio={mse_comp / mse_rtn:.4f})"
        )


def test_gguf_f32_override_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.gguf"
        dst = Path(td) / "dst.gguf"
        # Minimal GGUF v3 with 1 metadata KV and 1 F16 tensor [4, 2]
        w_orig = np.arange(8, dtype=np.float16).reshape(2, 4)
        w_new = (np.arange(8, dtype=np.float32).reshape(2, 4) + 0.25)
        with src.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, 1, 1))
            key = b"general.architecture"
            val = b"test"
            f.write(struct.pack("<Q", len(key)) + key)
            f.write(struct.pack("<IQ", 8, len(val)) + val)
            tname = b"blk.0.attn_q.weight"
            f.write(struct.pack("<Q", len(tname)) + tname)
            f.write(struct.pack("<IQQIQ", 2, 4, 2, 1, 0))  # F16
            pos = f.tell()
            pad = ((pos + 31) & ~31) - pos
            f.write(b"\x00" * pad)
            f.write(w_orig.tobytes())

        rewrite_gguf_with_f32_overrides(src, dst, {"blk.0.attn_q.weight": w_new})
        raw = dst.read_bytes()
        assert raw[:4] == b"GGUF"
        data_start = ((pos + 31) & ~31)
        got = np.frombuffer(raw[data_start : data_start + 8 * 4], dtype=np.float32).reshape(2, 4)
        assert np.array_equal(got, w_new)
        print("[test_aquapic] gguf override roundtrip OK")


if __name__ == "__main__":
    test_all_six_formats_improve_mse()
    test_gguf_f32_override_roundtrip()
    print("[test_aquapic] ALL PASSED")
