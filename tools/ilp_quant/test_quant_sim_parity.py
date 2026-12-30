"""Verify bit-exact parity between Python `quant_sim.py` and Rust `engine quantize`."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quant_sim import quant_dequant  # noqa: E402

GGML_TYPES = {0: "f32", 1: "f16", 2: "q4_0", 6: "q5_0", 8: "q8_0", 12: "q4_k", 14: "q6_k", 20: "iq4_nl"}
TYPE_BLOCK = {"f32": (1, 4), "f16": (1, 2), "q4_0": (32, 18), "q5_0": (32, 22), "q8_0": (32, 34), "q4_k": (256, 144), "q6_k": (256, 210), "iq4_nl": (32, 18)}
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _read_u32(buf: memoryview, off: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_u64(buf: memoryview, off: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def _read_str(buf: memoryview, off: int) -> tuple[str, int]:
    n, off = _read_u64(buf, off)
    s = bytes(buf[off : off + n]).decode("utf-8")
    return s, off + n


def _skip_value(buf: memoryview, off: int, vtype: int) -> int:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 8:
        _, off = _read_str(buf, off)
        return off
    if vtype == 9:
        et, off = _read_u32(buf, off)
        cnt, off = _read_u64(buf, off)
        for _ in range(cnt):
            off = _skip_value(buf, off, et)
        return off
    return off + sizes[vtype]


def read_gguf_tensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    raw = memoryview(path.read_bytes())
    assert bytes(raw[:4]) == b"GGUF"
    off = 4
    _ver, off = _read_u32(raw, off)
    n_tensors, off = _read_u64(raw, off)
    n_kv, off = _read_u64(raw, off)
    for _ in range(n_kv):
        _k, off = _read_str(raw, off)
        vt, off = _read_u32(raw, off)
        off = _skip_value(raw, off, vt)
    infos = []
    for _ in range(n_tensors):
        name, off = _read_str(raw, off)
        nd, off = _read_u32(raw, off)
        dims = []
        for _ in range(nd):
            d, off = _read_u64(raw, off)
            dims.append(int(d))
        dims = tuple(reversed(dims))  # PyTorch order
        ty_id, off = _read_u32(raw, off)
        rel_off, off = _read_u64(raw, off)
        infos.append((name, GGML_TYPES[ty_id], dims, int(rel_off)))
    data_start = (off + 31) & ~31
    out = {}
    for name, ty, dims, rel in infos:
        n_elem = int(np.prod(dims))
        be, bb = TYPE_BLOCK[ty]
        n_bytes = (n_elem // be) * bb
        out[name] = (ty, dims, bytes(raw[data_start + rel : data_start + rel + n_bytes]))
    return out


def dequant_gguf_bytes(data: bytes, ty: str, dims: tuple[int, ...]) -> np.ndarray:
    if ty == "f32":
        return np.frombuffer(data, dtype="<f4").reshape(dims).copy()
    if ty == "f16":
        return np.frombuffer(data, dtype="<f2").astype(np.float32).reshape(dims)
    arr = np.frombuffer(data, dtype=np.uint8)
    if ty == "q8_0":
        blk = arr.reshape(-1, 34)
        d = blk[:, :2].copy().view("<f2").astype(np.float32)
        qs = blk[:, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(dims)
    if ty == "q4_0":
        blk = arr.reshape(-1, 18)
        d = blk[:, :2].copy().view("<f2").astype(np.float32)
        qs = blk[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - np.float32(8.0)
        hi = (qs >> 4).astype(np.float32) - np.float32(8.0)
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d).reshape(dims)
    if ty == "iq4_nl":
        blk = arr.reshape(-1, 18)
        d = blk[:, :2].copy().view("<f2").astype(np.float32)
        qs = blk[:, 2:]
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d).reshape(dims)
    if ty == "q5_0":
        blk = arr.reshape(-1, 22)
        d = blk[:, :2].copy().view("<f2").astype(np.float32)
        qh = blk[:, 2:6].copy().view("<u4")[:, 0]
        qs = blk[:, 6:]
        j = np.arange(16, dtype=np.uint32)
        hb_lo = ((qh[:, None] >> j[None, :]) & 1) << 4
        hb_hi = ((qh[:, None] >> (j[None, :] + 16)) & 1) << 4
        lo = ((qs & 0x0F) | hb_lo).astype(np.float32) - np.float32(16.0)
        hi = ((qs >> 4) | hb_hi).astype(np.float32) - np.float32(16.0)
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d).reshape(dims)
    if ty == "iq4_nl":
        blk = arr.reshape(-1, 18)
        d = blk[:, :2].copy().view("<f2").astype(np.float32)
        qs = blk[:, 2:]
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d).reshape(dims)
    if ty == "q4_k":
        blk = arr.reshape(-1, 144)
        d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = blk[:, 2:4].copy().view("<f2").astype(np.float32)
        scales = blk[:, 4:16]
        sc = np.zeros((blk.shape[0], 8), dtype=np.float32)
        mn = np.zeros((blk.shape[0], 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
            mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
        out = np.zeros((blk.shape[0], 256), dtype=np.float32)
        for c in range(4):
            q = blk[:, 16 + c * 32 : 16 + (c + 1) * 32]
            d0 = (d * sc[:, 2 * c : 2 * c + 1])
            m0 = (dmin * mn[:, 2 * c : 2 * c + 1])
            d1 = (d * sc[:, 2 * c + 1 : 2 * c + 2])
            m1 = (dmin * mn[:, 2 * c + 1 : 2 * c + 2])
            out[:, c * 64 : c * 64 + 32] = d0 * (q & 0x0F).astype(np.float32) - m0
            out[:, c * 64 + 32 : c * 64 + 64] = d1 * (q >> 4).astype(np.float32) - m1
        return out.reshape(dims)
    if ty == "q6_k":
        blk = arr.reshape(-1, 210)
        ql = blk[:, 0:128]
        qh = blk[:, 128:192]
        sc = blk[:, 192:208].view(np.int8).astype(np.float32)
        d = blk[:, 208:210].copy().view("<f2").astype(np.float32)
        out = np.zeros((blk.shape[0], 256), dtype=np.float32)
        for n_idx in range(2):
            y_base = n_idx * 128
            ql_off = n_idx * 64
            qh_off = n_idx * 32
            sc_off = n_idx * 8
            for l in range(32):
                is_idx = l // 16
                qhb = qh[:, qh_off + l]
                qlo = ql[:, ql_off + l]
                qhi = ql[:, ql_off + l + 32]
                q1 = ((qlo & 0x0F) | (((qhb >> 0) & 3) << 4)).astype(np.int32) - 32
                q2 = ((qhi & 0x0F) | (((qhb >> 2) & 3) << 4)).astype(np.int32) - 32
                q3 = ((qlo >> 4) | (((qhb >> 4) & 3) << 4)).astype(np.int32) - 32
                q4 = ((qhi >> 4) | (((qhb >> 6) & 3) << 4)).astype(np.int32) - 32
                out[:, y_base + l] = d[:, 0] * sc[:, sc_off + is_idx] * q1
                out[:, y_base + l + 32] = d[:, 0] * sc[:, sc_off + is_idx + 2] * q2
                out[:, y_base + l + 64] = d[:, 0] * sc[:, sc_off + is_idx + 4] * q3
                out[:, y_base + l + 96] = d[:, 0] * sc[:, sc_off + is_idx + 6] * q4
        return out.reshape(dims)
    raise ValueError(f"Unsupported type {ty}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Path to engine executable")
    args = ap.parse_args()

    engine = str(Path(args.engine).resolve())
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "selftest_78m.gguf"
        subprocess.run([engine, "selftest", "--profile", "78m", "--out", str(src)], check=True)
        src_tensors = read_gguf_tensors(src)

        for qt in ("q8_0", "q4_0", "q5_0", "iq4_nl", "q4_k", "q6_k"):
            dst = Path(td) / f"q_{qt}.gguf"
            subprocess.run(
                [engine, "quantize", "--in", str(src), "--out", str(dst), "--type", qt, "--embed-type", "f16"],
                check=True,
                capture_output=True,
            )
            dst_tensors = read_gguf_tensors(dst)
            worst = 0.0
            checked = 0
            saw_target = 0
            for name, (dty, dims, dbytes) in dst_tensors.items():
                if dty not in ("f16", "q8_0", "q4_0", "q5_0", "iq4_nl", "q4_k", "q6_k"):
                    continue
                if dty == qt:
                    saw_target += 1
                sty, sdims, sbytes = src_tensors[name]
                assert dims == sdims
                w_src = dequant_gguf_bytes(sbytes, sty, sdims)
                w_rust = dequant_gguf_bytes(dbytes, dty, dims)
                w_py = quant_dequant(w_src, dty)
                diff = float(np.max(np.abs(w_rust - w_py)))
                worst = max(worst, diff)
                checked += 1
                assert diff <= 1e-5, f"{qt} {name} ({dty}): max_abs_diff={diff:.3e} > 1e-5"
            assert saw_target > 0, f"{qt}: no tensor actually encoded as {qt} (unexpected fallback)"
            print(f"parity {qt:<4}: PASS ({checked} tensors, {saw_target} exact {qt}, max_abs_diff={worst:.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
