"""Bit-accurate NumPy simulation of acme-engine GGUF quantization formats.

Matches `engine/src/ops/quant.rs` (`q4_0`, `q8_0`) and `engine/src/ops/kquants.rs`
(`q4_k`, `q6_k`), including round-half-away-from-zero (`f32::round()`).
"""

from __future__ import annotations

import numpy as np

QK = 32
QK_K = 256
SUPPORTED_FORMATS = ("f32", "f16", "q4_0", "q5_0", "iq4_nl", "q8_0", "q4_k", "q6_k")
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def round_away(x: np.ndarray) -> np.ndarray:
    """Match Rust `f32::round()` / libm `roundf` bit-for-bit (handles 0.49999997 accurately)."""
    x32 = np.asarray(x, dtype=np.float32)
    ax = np.abs(x32)
    fl = np.floor(ax)
    rounded = np.where((ax - fl) >= np.float32(0.5), fl + np.float32(1.0), fl)
    return np.copysign(rounded, x32).astype(np.float32)


def _check_divisible(w: np.ndarray, block: int, fmt: str) -> tuple[tuple[int, ...], int]:
    if w.ndim < 1 or w.shape[-1] == 0 or (w.shape[-1] % block) != 0:
        raise ValueError(f"{fmt}: last dim {w.shape[-1] if w.ndim else 0} not divisible by {block}")
    return w.shape[:-1], w.shape[-1]


def quant_dequant(w: np.ndarray, fmt: str) -> np.ndarray:
    """Quantize and dequantize `w` (any shape, last dim divisible by block size)."""
    key = fmt.strip().lower()
    w32 = np.asarray(w, dtype=np.float32)

    if key == "f32":
        return w32.copy()

    if key == "f16":
        return w32.astype(np.float16).astype(np.float32)

    if key == "q8_0":
        lead, last = _check_divisible(w32, QK, key)
        blocks = w32.reshape(-1, QK)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        d = (amax / np.float32(127.0)).astype(np.float16).astype(np.float32)
        safe_d = np.where(d != np.float32(0.0), d, np.float32(1.0))
        inv = np.where(d != np.float32(0.0), np.float32(1.0) / safe_d, np.float32(0.0))
        q = np.clip(round_away(blocks * inv), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
        deq = d * q.astype(np.float32)
        return deq.reshape(*lead, last)

    if key == "q4_0":
        lead, last = _check_divisible(w32, QK, key)
        blocks = w32.reshape(-1, QK)
        abs_b = np.abs(blocks)
        idx = np.argmax(abs_b, axis=1)
        max_val = blocks[np.arange(blocks.shape[0]), idx][:, None]
        d = np.where(
            max_val == np.float32(0.0),
            np.float32(0.0),
            max_val / np.float32(-8.0),
        ).astype(np.float16).astype(np.float32)
        safe_d = np.where(d != np.float32(0.0), d, np.float32(1.0))
        inv = np.where(d != np.float32(0.0), np.float32(1.0) / safe_d, np.float32(0.0))
        q = np.clip(np.floor(blocks * inv + np.float32(8.5)), np.float32(0.0), np.float32(15.0))
        deq = (q - np.float32(8.0)) * d
        return deq.reshape(*lead, last)

    if key == "q5_0":
        lead, last = _check_divisible(w32, QK, key)
        blocks = w32.reshape(-1, QK)
        abs_b = np.abs(blocks)
        idx = np.argmax(abs_b, axis=1)
        max_val = blocks[np.arange(blocks.shape[0]), idx][:, None]
        d = np.where(
            max_val == np.float32(0.0),
            np.float32(0.0),
            max_val / np.float32(-16.0),
        ).astype(np.float16).astype(np.float32)
        safe_d = np.where(d != np.float32(0.0), d, np.float32(1.0))
        inv = np.where(d != np.float32(0.0), np.float32(1.0) / safe_d, np.float32(0.0))
        q = np.clip(np.floor(blocks * inv + np.float32(16.5)), np.float32(0.0), np.float32(31.0))
        deq = (q - np.float32(16.0)) * d
        return deq.reshape(*lead, last)

    if key == "iq4_nl":
        lead, last = _check_divisible(w32, QK, key)
        blocks = w32.reshape(-1, QK)
        abs_b = np.abs(blocks)
        idx = np.argmax(abs_b, axis=1)
        max_val = blocks[np.arange(blocks.shape[0]), idx][:, None]
        nonzero = max_val[:, 0] != np.float32(0.0)
        d0 = np.where(max_val == np.float32(0.0), np.float32(0.0), max_val / np.float32(-127.0)).astype(np.float32)

        # Initial argmin (ties -> smaller index, matching strict `<` loop in Rust)
        err0 = np.abs(blocks[:, :, None] - (d0[:, :, None] * KVALUES_IQ4NL[None, None, :]))
        k0 = np.argmin(err0, axis=2)
        lv0 = KVALUES_IQ4NL[k0]
        # Sequential float32 accumulation along QK=32 matches Rust `for &v in src` bit-for-bit.
        prod = (blocks * lv0).astype(np.float32)
        sq = (lv0 * lv0).astype(np.float32)
        num = np.zeros((blocks.shape[0], 1), dtype=np.float32)
        den = np.zeros((blocks.shape[0], 1), dtype=np.float32)
        for t in range(QK):
            num += prod[:, t : t + 1]
            den += sq[:, t : t + 1]
        d_refined = np.where(den > np.float32(0.0), num / np.where(den > np.float32(0.0), den, np.float32(1.0)), d0)
        d = np.where(nonzero[:, None], d_refined, np.float32(0.0)).astype(np.float16).astype(np.float32)

        err1 = np.abs(blocks[:, :, None] - (d[:, :, None] * KVALUES_IQ4NL[None, None, :]))
        k1 = np.argmin(err1, axis=2)
        deq = np.where(d != np.float32(0.0), d * KVALUES_IQ4NL[k1], np.float32(0.0)).astype(np.float32)
        return deq.reshape(*lead, last)

    if key == "q4_k":
        lead, last = _check_divisible(w32, QK_K, key)
        subs = w32.reshape(-1, 8, 32)
        min_v = np.minimum(np.float32(0.0), np.min(subs, axis=2))
        max_v = np.max(subs, axis=2)
        sub_scales = np.maximum(np.float32(0.0), (max_v - min_v) / np.float32(15.0))
        sub_mins = np.maximum(np.float32(0.0), -min_v)

        d = (np.max(sub_scales, axis=1, keepdims=True) / np.float32(63.0)).astype(np.float16).astype(np.float32)
        dmin = (np.max(sub_mins, axis=1, keepdims=True) / np.float32(63.0)).astype(np.float16).astype(np.float32)

        safe_d = np.where(d != np.float32(0.0), d, np.float32(1.0))
        safe_dm = np.where(dmin != np.float32(0.0), dmin, np.float32(1.0))
        sc_q = np.where(
            d != np.float32(0.0),
            np.clip(round_away(sub_scales / safe_d), np.float32(0.0), np.float32(63.0)),
            np.float32(0.0),
        )
        m_q = np.where(
            dmin != np.float32(0.0),
            np.clip(round_away(sub_mins / safe_dm), np.float32(0.0), np.float32(63.0)),
            np.float32(0.0),
        )

        eff_d = d * sc_q
        eff_m = dmin * m_q
        safe_ed = np.where(eff_d != np.float32(0.0), eff_d, np.float32(1.0))
        inv = np.where(eff_d != np.float32(0.0), np.float32(1.0) / safe_ed, np.float32(0.0))

        q = np.clip(
            round_away((subs + eff_m[:, :, None]) * inv[:, :, None]),
            np.float32(0.0),
            np.float32(15.0),
        )
        deq = eff_d[:, :, None] * q - eff_m[:, :, None]
        return deq.reshape(*lead, last)

    if key == "q6_k":
        lead, last = _check_divisible(w32, QK_K, key)
        subs = w32.reshape(-1, 16, 16)
        ideal_scales = np.max(np.abs(subs), axis=2) / np.float32(31.0)
        d = (np.max(ideal_scales, axis=1, keepdims=True) / np.float32(127.0)).astype(np.float16).astype(np.float32)

        safe_d = np.where(d != np.float32(0.0), d, np.float32(1.0))
        isc = np.where(
            d != np.float32(0.0),
            np.clip(round_away(ideal_scales / safe_d), np.float32(-127.0), np.float32(127.0)),
            np.float32(0.0),
        ).astype(np.int8).astype(np.float32)

        eff_d = d * isc
        safe_ed = np.where(eff_d != np.float32(0.0), eff_d, np.float32(1.0))
        inv = np.where(eff_d != np.float32(0.0), np.float32(1.0) / safe_ed, np.float32(0.0))
        q_u6 = np.clip(
            round_away(subs * inv[:, :, None] + np.float32(32.0)),
            np.float32(0.0),
            np.float32(63.0),
        )
        deq = eff_d[:, :, None] * (q_u6 - np.float32(32.0))
        return deq.reshape(*lead, last)

    raise ValueError(f"Unsupported format `{fmt}`; expected one of {SUPPORTED_FORMATS}")


def quant_error(w: np.ndarray, fmt: str) -> np.ndarray:
    """Return quantization perturbation `E = Q_f(W) - W` as float32."""
    w32 = np.asarray(w, dtype=np.float32)
    return quant_dequant(w32, fmt) - w32
