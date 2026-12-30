"""Unit tests for KVBits Python trainer & MMKV v1 binary serialization."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_kvbits import (  # noqa: E402
    pack_int4_g32_numpy,
    quant_int4_g32_ste,
    read_mmkv_header,
    write_mmkv_file,
)


def test_int4_pack_matches_ste() -> None:
    rng = np.random.default_rng(11)
    u = (rng.standard_normal((5, 64)) * 1.5).astype(np.float32)
    packed, scales_f16 = pack_int4_g32_numpy(u)
    assert packed.shape == (5, 32)
    assert scales_f16.shape == (5, 2)

    # Unpack and compare against PyTorch STE
    deq = np.empty_like(u)
    for g in range(2):
        sc = scales_f16[:, g : g + 1].astype(np.float32)
        b = packed[:, g * 16 : (g + 1) * 16]
        lo = (b & 0x0F).astype(np.int8) - 8
        hi = (b >> 4).astype(np.int8) - 8
        deq[:, g * 32 : g * 32 + 16] = lo.astype(np.float32) * sc
        deq[:, g * 32 + 16 : g * 32 + 32] = hi.astype(np.float32) * sc

    u_ste = quant_int4_g32_ste(torch.from_numpy(u)).numpy()
    max_diff = float(np.max(np.abs(deq - u_ste)))
    assert max_diff < 1e-5, f"pack vs ste mismatch: {max_diff}"
    print(f"[test_kvbits_py] pack vs ste max_diff={max_diff:.3e} OK")


def test_mmkv_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny.kvbits"
        ek = [np.zeros((32, 64), dtype=np.float32) for _ in range(2)]
        dk = [np.zeros((64, 32), dtype=np.float32) for _ in range(2)]
        ev = [np.zeros((32, 64), dtype=np.float32) for _ in range(2)]
        dv = [np.zeros((64, 32), dtype=np.float32) for _ in range(2)]
        nbytes = write_mmkv_file(p, 2, 2, 32, 32, ek, dk, ev, dv)
        want = 32 + 2 * 4 * (32 * 64) * 2
        assert nbytes == want
        hdr = read_mmkv_header(p)
        assert hdr["version"] == 1
        assert hdr["n_layers"] == 2
        assert hdr["n_kv_heads"] == 2
        assert hdr["head_dim"] == 32
        assert hdr["rank"] == 32
        assert hdr["dtype"] == 1
        print(f"[test_kvbits_py] mmkv header roundtrip ({nbytes} B) OK")


if __name__ == "__main__":
    test_int4_pack_matches_ste()
    test_mmkv_roundtrip()
    print("[test_kvbits_py] ALL PASSED")
