//! Kernel `NEON` cho `aarch64` (`docs/B-v1-spec.md §7.3`, `B-v2-spec.md`).
//!
//! - `dot_q8_q8` / `dot_q4_q8` / `dot_q4_k_q8_k` / `dot_q6_k_q8_k` / `dot_i8_i8`: tự động
//!   chọn `sdot` khi CPU có feature `dotprod`, ngược lại fallback về `vmull_s8`/`vpaddlq_s16` hoặc scalar.
//! - `dot_f16`: vector hoá qua `vfmaq_f32` với 2 thanh ghi tích luỹ `float32x4_t`.

use core::arch::aarch64::*;
use std::mem::size_of;

use crate::model::repack::{
    RepackedQ4KBlock4, RepackedQ4KBlock8, RepackedQ4_0Block4, RepackedQ4_0Block8,
    RepackedQ6KBlock4, RepackedQ6KBlock8, RepackedQ8_0Block4, RepackedQ8_0Block8,
};
use crate::ops::kquants::{
    copy_arr, unpack_q4_k_scales, BlockQ8_K, K_SCALE_SIZE, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
};
use crate::ops::quant::{BlockQ8_0, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES};

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: `aarch64` luôn có NEON; `n` bị chặn bởi độ dài nhỏ nhất của `a` và `b`.
    unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;

    while i + 8 <= n {
        let va0 = vld1q_f32(a.add(i));
        let vb0 = vld1q_f32(b.add(i));
        acc0 = vfmaq_f32(acc0, va0, vb0);

        let va1 = vld1q_f32(a.add(i + 4));
        let vb1 = vld1q_f32(b.add(i + 4));
        acc1 = vfmaq_f32(acc1, va1, vb1);
        i += 8;
    }

    let mut acc = vaddq_f32(acc0, acc1);
    if i + 4 <= n {
        let va = vld1q_f32(a.add(i));
        let vb = vld1q_f32(b.add(i));
        acc = vfmaq_f32(acc, va, vb);
        i += 4;
    }

    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

pub fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let f32_bytes = size_of::<f32>();
    let n = (w_bytes.len() / f32_bytes).min(x.len());
    // SAFETY: `aarch64` luôn có NEON; `w_bytes` có ít nhất `n * 4` byte.
    unsafe { dot_f32_bytes_neon(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn dot_f32_bytes_neon(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let f32_bytes = size_of::<f32>();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;

    while i + 8 <= n {
        let vw0 = vld1q_f32(w_ptr.add(i * f32_bytes) as *const f32);
        let vx0 = vld1q_f32(x_ptr.add(i));
        acc0 = vfmaq_f32(acc0, vw0, vx0);

        let vw1 = vld1q_f32(w_ptr.add((i + 4) * f32_bytes) as *const f32);
        let vx1 = vld1q_f32(x_ptr.add(i + 4));
        acc1 = vfmaq_f32(acc1, vw1, vx1);
        i += 8;
    }

    let mut acc = vaddq_f32(acc0, acc1);
    if i + 4 <= n {
        let vw = vld1q_f32(w_ptr.add(i * f32_bytes) as *const f32);
        let vx = vld1q_f32(x_ptr.add(i));
        acc = vfmaq_f32(acc, vw, vx);
        i += 4;
    }

    let mut sum = vaddvq_f32(acc);
    while i < n {
        let p = w_ptr.add(i * f32_bytes);
        let wv = f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
        sum += wv * *x_ptr.add(i);
        i += 1;
    }
    sum
}

pub fn dot_f16(w_bytes: &[u8], x: &[f32]) -> f32 {
    let f16_bytes = size_of::<u16>();
    let n = (w_bytes.len() / f16_bytes).min(x.len());
    // SAFETY: `aarch64` luôn có NEON; `w_bytes` có ít nhất `n * 2` byte và `x` có ít nhất `n` phần tử.
    unsafe { dot_f16_neon(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[inline]
unsafe fn load_f16x4(ptr: *const u8) -> float32x4_t {
    let mut tmp = [0.0f32; 4];
    for (k, slot) in tmp.iter_mut().enumerate() {
        let p = ptr.add(k * size_of::<u16>());
        *slot = half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32();
    }
    vld1q_f32(tmp.as_ptr())
}

#[target_feature(enable = "neon")]
unsafe fn dot_f16_neon(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let f16_bytes = size_of::<u16>();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;

    while i + 8 <= n {
        let vw0 = load_f16x4(w_ptr.add(i * f16_bytes));
        let vx0 = vld1q_f32(x_ptr.add(i));
        acc0 = vfmaq_f32(acc0, vw0, vx0);

        let vw1 = load_f16x4(w_ptr.add((i + 4) * f16_bytes));
        let vx1 = vld1q_f32(x_ptr.add(i + 4));
        acc1 = vfmaq_f32(acc1, vw1, vx1);
        i += 8;
    }

    let mut acc = vaddq_f32(acc0, acc1);
    if i + 4 <= n {
        let vw = load_f16x4(w_ptr.add(i * f16_bytes));
        let vx = vld1q_f32(x_ptr.add(i));
        acc = vfmaq_f32(acc, vw, vx);
        i += 4;
    }

    let mut sum = vaddvq_f32(acc);
    while i < n {
        let p = w_ptr.add(i * f16_bytes);
        let wv = half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32();
        sum += wv * *x_ptr.add(i);
        i += 1;
    }
    sum
}

pub fn dot_q8_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / Q8_0_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU đã xác nhận hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { dot_q8_q8_neon_dotprod(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { dot_q8_q8_neon(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_i8x16(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: CPU đã kiểm tra `dotprod` lúc chạy; thanh ghi SIMD thuần túy (`pure, nomem, nostack`).
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_q8_neon_dotprod(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let w0 = vld1q_s8(wb.add(2) as *const i8);
        let w1 = vld1q_s8(wb.add(18) as *const i8);
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        let mut acc = vdupq_n_s32(0);
        acc = sdot_i8x16(acc, w0, x0);
        acc = sdot_i8x16(acc, w1, x1);
        let isum = vaddvq_s32(acc);
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

#[target_feature(enable = "neon")]
unsafe fn dot_q8_q8_neon(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let mut acc = vdupq_n_s32(0);
        for chunk in 0..2 {
            let w8 = vld1q_s8(wb.add(2 + chunk * 16) as *const i8);
            let x8 = vld1q_s8(xb.qs.as_ptr().add(chunk * 16));
            let p_lo = vmull_s8(vget_low_s8(w8), vget_low_s8(x8));
            let p_hi = vmull_s8(vget_high_s8(w8), vget_high_s8(x8));
            acc = vaddq_s32(acc, vpaddlq_s16(p_lo));
            acc = vaddq_s32(acc, vpaddlq_s16(p_hi));
        }
        let isum = vaddvq_s32(acc);
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

pub fn dot_q4_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / Q4_0_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU đã xác nhận hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { dot_q4_q8_neon_dotprod(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { dot_q4_q8_neon(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_q8_neon_dotprod(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();

        let raw = vld1q_u8(wb.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let mut acc = vdupq_n_s32(0);
        acc = sdot_i8x16(acc, lo, x_lo);
        acc = sdot_i8x16(acc, hi, x_hi);
        let isum = vaddvq_s32(acc);
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

#[target_feature(enable = "neon")]
unsafe fn dot_q4_q8_neon(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();

        let raw = vld1q_u8(wb.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let mut acc = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(x_lo)));
        acc = vaddq_s32(
            acc,
            vpaddlq_s16(vmull_s8(vget_high_s8(lo), vget_high_s8(x_lo))),
        );
        acc = vaddq_s32(
            acc,
            vpaddlq_s16(vmull_s8(vget_low_s8(hi), vget_low_s8(x_hi))),
        );
        acc = vaddq_s32(
            acc,
            vpaddlq_s16(vmull_s8(vget_high_s8(hi), vget_high_s8(x_hi))),
        );

        let isum = vaddvq_s32(acc);
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

pub fn dot_q4_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q4_K_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU đã xác nhận hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { dot_q4_k_q8_k_neon_dotprod(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { dot_q4_k_q8_k_neon(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_q8_k_neon_dotprod(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask = vdupq_n_u8(0x0F);
    let mut total = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let dmin_w = half::f16::from_bits(u16::from_le_bytes([*wb.add(2), *wb.add(3)])).to_f32();
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut sum_mins = 0i32;
        for (j, &mj) in m.iter().enumerate() {
            sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
        }

        let mut sum_pos = 0i32;
        for c in 0..4 {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            for half_i in 0..2 {
                let raw = vld1q_u8(wb.add(16 + c * 32 + half_i * 16));
                let q0 = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                let q1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                let x0 = vld1q_s8(xb.qs.as_ptr().add(c * 64 + half_i * 16));
                let x1 = vld1q_s8(xb.qs.as_ptr().add(c * 64 + 32 + half_i * 16));
                acc0 = sdot_i8x16(acc0, q0, x0);
                acc1 = sdot_i8x16(acc1, q1, x1);
            }
            sum_pos +=
                (sc[2 * c] as i32) * vaddvq_s32(acc0) + (sc[2 * c + 1] as i32) * vaddvq_s32(acc1);
        }
        total += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn dot_q4_k_q8_k_neon(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask = vdupq_n_u8(0x0F);
    let mut total = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let dmin_w = half::f16::from_bits(u16::from_le_bytes([*wb.add(2), *wb.add(3)])).to_f32();
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut sum_mins = 0i32;
        for (j, &mj) in m.iter().enumerate() {
            sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
        }

        let mut sum_pos = 0i32;
        for c in 0..4 {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            for half_i in 0..2 {
                let raw = vld1q_u8(wb.add(16 + c * 32 + half_i * 16));
                let q0 = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                let q1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                let x0 = vld1q_s8(xb.qs.as_ptr().add(c * 64 + half_i * 16));
                let x1 = vld1q_s8(xb.qs.as_ptr().add(c * 64 + 32 + half_i * 16));
                acc0 = vaddq_s32(
                    acc0,
                    vpaddlq_s16(vmull_s8(vget_low_s8(q0), vget_low_s8(x0))),
                );
                acc0 = vaddq_s32(
                    acc0,
                    vpaddlq_s16(vmull_s8(vget_high_s8(q0), vget_high_s8(x0))),
                );
                acc1 = vaddq_s32(
                    acc1,
                    vpaddlq_s16(vmull_s8(vget_low_s8(q1), vget_low_s8(x1))),
                );
                acc1 = vaddq_s32(
                    acc1,
                    vpaddlq_s16(vmull_s8(vget_high_s8(q1), vget_high_s8(x1))),
                );
            }
            sum_pos +=
                (sc[2 * c] as i32) * vaddvq_s32(acc0) + (sc[2 * c + 1] as i32) * vaddvq_s32(acc1);
        }
        total += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }
    total
}

pub fn dot_q6_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q6_K_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU đã xác nhận hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { dot_q6_k_q8_k_neon_dotprod(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { dot_q6_k_q8_k_neon(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q6_k_q8_k_neon_dotprod(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = vdupq_n_u8(0x0F);
    let mask_03 = vdupq_n_u8(0x03);
    let mut total = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q6_K_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let ql = wb;
        let qh = wb.add(128);
        let sc_ptr = wb.add(192) as *const i8;
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb.add(208), *wb.add(209)])).to_f32();

        let mut sum_bsums = 0i32;
        for sb in 0..16 {
            sum_bsums += (*sc_ptr.add(sb) as i32) * (xb.bsums[sb] as i32);
        }

        let mut sum_pos = 0i32;
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let sc_off = n_idx * 8;
            for is in 0..2 {
                let l = is * 16;
                let ql0 = vld1q_u8(ql.add(n_idx * 64 + l));
                let ql1 = vld1q_u8(ql.add(n_idx * 64 + 32 + l));
                let qh_v = vld1q_u8(qh.add(n_idx * 32 + l));

                // 0..=63 khớp i8 không dấu
                let u1 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql0, mask_0f),
                    vshlq_n_u8::<4>(vandq_u8(qh_v, mask_03)),
                ));
                let u2 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql1, mask_0f),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh_v), mask_03)),
                ));
                let u3 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh_v), mask_03)),
                ));
                let u4 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql1),
                    vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh_v)),
                ));

                let d1 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), u1, vld1q_s8(x_base.add(l))));
                let d2 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), u2, vld1q_s8(x_base.add(32 + l))));
                let d3 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), u3, vld1q_s8(x_base.add(64 + l))));
                let d4 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), u4, vld1q_s8(x_base.add(96 + l))));

                sum_pos += (*sc_ptr.add(sc_off + is) as i32) * d1
                    + (*sc_ptr.add(sc_off + is + 2) as i32) * d2
                    + (*sc_ptr.add(sc_off + is + 4) as i32) * d3
                    + (*sc_ptr.add(sc_off + is + 6) as i32) * d4;
            }
        }
        let isum = sum_pos - 32 * sum_bsums;
        total += (isum as f32) * (d_w * xb.d);
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn dot_q6_k_q8_k_neon(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..nb {
        let wb = std::slice::from_raw_parts(w_ptr.add(b * Q6_K_BLOCK_BYTES), Q6_K_BLOCK_BYTES);
        let xb = std::slice::from_raw_parts(x_ptr.add(b), 1);
        total += crate::ops::simd::scalar::dot_q6_k_q8_k(wb, xb);
    }
    total
}

pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU đã xác nhận hỗ trợ `dotprod`; `n` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { dot_i8_i8_neon_dotprod(a.as_ptr(), b.as_ptr(), n) };
    }
    // SAFETY: `aarch64` luôn có NEON; `n` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { dot_i8_i8_neon(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_i8_neon_dotprod(a: *const i8, b: *const i8, n: usize) -> i32 {
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        acc = sdot_i8x16(acc, vld1q_s8(a.add(i)), vld1q_s8(b.add(i)));
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < n {
        sum += (*a.add(i) as i32) * (*b.add(i) as i32);
        i += 1;
    }
    sum
}

#[target_feature(enable = "neon")]
unsafe fn dot_i8_i8_neon(a: *const i8, b: *const i8, n: usize) -> i32 {
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let va = vld1q_s8(a.add(i));
        let vb = vld1q_s8(b.add(i));
        acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(vget_low_s8(va), vget_low_s8(vb))));
        acc = vaddq_s32(
            acc,
            vpaddlq_s16(vmull_s8(vget_high_s8(va), vget_high_s8(vb))),
        );
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < n {
        sum += (*a.add(i) as i32) * (*b.add(i) as i32);
        i += 1;
    }
    sum
}

pub fn dot_f16_x4(w_bytes: &[u8], cols: [&[f32]; 4]) -> [f32; 4] {
    crate::ops::simd::scalar::dot_x4_via(w_bytes, cols, dot_f16)
}

pub fn dot_q8_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    crate::ops::simd::scalar::dot_x4_via(w_bytes, cols, dot_q8_q8)
}

pub fn dot_q4_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    crate::ops::simd::scalar::dot_x4_via(w_bytes, cols, dot_q4_q8)
}

pub fn dot_q4_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    crate::ops::simd::scalar::dot_x4_via(w_bytes, cols, dot_q4_k_q8_k)
}

pub fn dot_q6_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    crate::ops::simd::scalar::dot_x4_via(w_bytes, cols, dot_q6_k_q8_k)
}

pub fn axpy_f32(acc: &mut [f32], weight: f32, src: &[f32]) {
    let n = acc.len().min(src.len());
    // SAFETY: `aarch64` luôn có NEON; `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_f32_neon(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(acc: *mut f32, weight: f32, src: *const f32, n: usize) {
    let vw = vdupq_n_f32(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = vld1q_f32(acc.add(i));
        let s0 = vld1q_f32(src.add(i));
        vst1q_f32(acc.add(i), vfmaq_f32(a0, vw, s0));

        let a1 = vld1q_f32(acc.add(i + 4));
        let s1 = vld1q_f32(src.add(i + 4));
        vst1q_f32(acc.add(i + 4), vfmaq_f32(a1, vw, s1));
        i += 8;
    }
    if i + 4 <= n {
        let a = vld1q_f32(acc.add(i));
        let s = vld1q_f32(src.add(i));
        vst1q_f32(acc.add(i), vfmaq_f32(a, vw, s));
        i += 4;
    }
    while i < n {
        *acc.add(i) += weight * *src.add(i);
        i += 1;
    }
}

pub fn axpy_f16(acc: &mut [f32], weight: f32, src_bytes: &[u8]) {
    let n = acc.len().min(src_bytes.len() / size_of::<u16>());
    // SAFETY: `aarch64` luôn có NEON; `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { axpy_f16_neon(acc.as_mut_ptr(), weight, src_bytes.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn axpy_f16_neon(acc: *mut f32, weight: f32, src: *const u8, n: usize) {
    let vw = vdupq_n_f32(weight);
    let f16_bytes = size_of::<u16>();
    let mut i = 0usize;
    while i + 8 <= n {
        let s0 = load_f16x4(src.add(i * f16_bytes));
        let a0 = vld1q_f32(acc.add(i));
        vst1q_f32(acc.add(i), vfmaq_f32(a0, vw, s0));

        let s1 = load_f16x4(src.add((i + 4) * f16_bytes));
        let a1 = vld1q_f32(acc.add(i + 4));
        vst1q_f32(acc.add(i + 4), vfmaq_f32(a1, vw, s1));
        i += 8;
    }
    if i + 4 <= n {
        let s = load_f16x4(src.add(i * f16_bytes));
        let a = vld1q_f32(acc.add(i));
        vst1q_f32(acc.add(i), vfmaq_f32(a, vw, s));
        i += 4;
    }
    while i < n {
        let p = src.add(i * f16_bytes);
        let wv = half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32();
        *acc.add(i) += weight * wv;
        i += 1;
    }
}

pub fn cvt_f16_to_f32(src_bytes: &[u8], dst: &mut [f32]) {
    let n = (src_bytes.len() / size_of::<u16>()).min(dst.len());
    // SAFETY: `aarch64` luôn có NEON; `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { cvt_f16_to_f32_neon(src_bytes.as_ptr(), dst.as_mut_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn cvt_f16_to_f32_neon(src: *const u8, dst: *mut f32, n: usize) {
    let f16_bytes = size_of::<u16>();
    let mut i = 0usize;
    while i + 8 <= n {
        vst1q_f32(dst.add(i), load_f16x4(src.add(i * f16_bytes)));
        vst1q_f32(dst.add(i + 4), load_f16x4(src.add((i + 4) * f16_bytes)));
        i += 8;
    }
    if i + 4 <= n {
        vst1q_f32(dst.add(i), load_f16x4(src.add(i * f16_bytes)));
        i += 4;
    }
    while i < n {
        let p = src.add(i * f16_bytes);
        *dst.add(i) = half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32();
        i += 1;
    }
}

pub fn axpy_i8(acc: &mut [f32], weight: f32, src: &[i8]) {
    let n = acc.len().min(src.len());
    // SAFETY: `aarch64` luôn có NEON; `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_i8_neon(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn axpy_i8_neon(acc: *mut f32, weight: f32, src: *const i8, n: usize) {
    let vw = vdupq_n_f32(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let s8 = vld1_s8(src.add(i));
        let s16 = vmovl_s8(s8);
        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        let a0 = vld1q_f32(acc.add(i));
        let a1 = vld1q_f32(acc.add(i + 4));
        vst1q_f32(acc.add(i), vfmaq_f32(a0, vw, f0));
        vst1q_f32(acc.add(i + 4), vfmaq_f32(a1, vw, f1));
        i += 8;
    }
    while i < n {
        *acc.add(i) += weight * (*src.add(i) as f32);
        i += 1;
    }
}

pub fn gemv_4rows_f16(rows: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    let n = rows
        .iter()
        .map(|r| r.len() / size_of::<u16>())
        .min()
        .unwrap_or(0)
        .min(x.len());
    let ptrs = [
        rows[0].as_ptr(),
        rows[1].as_ptr(),
        rows[2].as_ptr(),
        rows[3].as_ptr(),
    ];
    // SAFETY: `aarch64` luôn có NEON; `n` bị chặn bởi độ dài nhỏ nhất của 4 hàng `f16` và `x`.
    unsafe { gemv_4rows_f16_neon(ptrs, x.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn gemv_4rows_f16_neon(rows: [*const u8; 4], x_ptr: *const f32, n: usize) -> [f32; 4] {
    let mut acc = [vdupq_n_f32(0.0); 4];
    let f16_bytes = size_of::<u16>();
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(x_ptr.add(i));
        for r in 0..4 {
            let vw = load_f16x4(rows[r].add(i * f16_bytes));
            acc[r] = vfmaq_f32(acc[r], vw, vx);
        }
        i += 4;
    }
    let mut out = [
        vaddvq_f32(acc[0]),
        vaddvq_f32(acc[1]),
        vaddvq_f32(acc[2]),
        vaddvq_f32(acc[3]),
    ];
    while i < n {
        let xv = *x_ptr.add(i);
        for r in 0..4 {
            let p = rows[r].add(i * f16_bytes);
            let bits = u16::from_le_bytes([*p, *p.add(1)]);
            out[r] += half::f16::from_bits(bits).to_f32() * xv;
        }
        i += 1;
    }
    out
}

#[inline]
unsafe fn q4k_bsum_pair(xb: &BlockQ8_K) -> [i32; 8] {
    let mut out = [0i32; 8];
    for (j, v) in out.iter_mut().enumerate() {
        *v = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
    }
    out
}

pub fn gemv_4rows_q4k(blocks: &[RepackedQ4KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { gemv_4rows_q4k_dotprod(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { gemv_4rows_q4k_neon(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_4rows_q4k_dotprod(
    w_ptr: *const RepackedQ4KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask = vdupq_n_u8(0x0F);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let bp = q4k_bsum_pair(xb);
        let mut sum_pos = [0i32; 4];
        for c in 0..4 {
            let mut x_lo = [vdupq_n_s8(0); 2];
            let mut x_hi = [vdupq_n_s8(0); 2];
            for h in 0..2 {
                x_lo[h] = vld1q_s8(xb.qs.as_ptr().add(c * 64 + h * 16));
                x_hi[h] = vld1q_s8(xb.qs.as_ptr().add(c * 64 + 32 + h * 16));
            }
            for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                let mut acc0 = vdupq_n_s32(0);
                let mut acc1 = vdupq_n_s32(0);
                for h in 0..2 {
                    let raw = vld1q_u8(blk.qs[c * 4 + r].as_ptr().add(h * 16));
                    let q0 = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                    let q1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                    acc0 = sdot_i8x16(acc0, q0, x_lo[h]);
                    acc1 = sdot_i8x16(acc1, q1, x_hi[h]);
                }
                *pos_acc += (blk.sc[r][2 * c] as i32) * vaddvq_s32(acc0)
                    + (blk.sc[r][2 * c + 1] as i32) * vaddvq_s32(acc1);
            }
        }
        for (r, &pos_val) in sum_pos.iter().enumerate() {
            let mut sum_mins = 0i32;
            for (j, &bval) in bp.iter().enumerate() {
                sum_mins += (blk.mins[r][j] as i32) * bval;
            }
            let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
            let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
            total[r] += xb.d * (d_w * (pos_val as f32) - dmin_w * (sum_mins as f32));
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn gemv_4rows_q4k_neon(
    w_ptr: *const RepackedQ4KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask = vdupq_n_u8(0x0F);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let bp = q4k_bsum_pair(xb);
        let mut sum_pos = [0i32; 4];
        for c in 0..4 {
            let mut x_lo = [vdupq_n_s8(0); 2];
            let mut x_hi = [vdupq_n_s8(0); 2];
            for h in 0..2 {
                x_lo[h] = vld1q_s8(xb.qs.as_ptr().add(c * 64 + h * 16));
                x_hi[h] = vld1q_s8(xb.qs.as_ptr().add(c * 64 + 32 + h * 16));
            }
            for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                let mut acc0 = vdupq_n_s32(0);
                let mut acc1 = vdupq_n_s32(0);
                for h in 0..2 {
                    let raw = vld1q_u8(blk.qs[c * 4 + r].as_ptr().add(h * 16));
                    let q0 = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                    let q1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                    acc0 = vaddq_s32(
                        acc0,
                        vpaddlq_s16(vmull_s8(vget_low_s8(q0), vget_low_s8(x_lo[h]))),
                    );
                    acc0 = vaddq_s32(
                        acc0,
                        vpaddlq_s16(vmull_s8(vget_high_s8(q0), vget_high_s8(x_lo[h]))),
                    );
                    acc1 = vaddq_s32(
                        acc1,
                        vpaddlq_s16(vmull_s8(vget_low_s8(q1), vget_low_s8(x_hi[h]))),
                    );
                    acc1 = vaddq_s32(
                        acc1,
                        vpaddlq_s16(vmull_s8(vget_high_s8(q1), vget_high_s8(x_hi[h]))),
                    );
                }
                *pos_acc += (blk.sc[r][2 * c] as i32) * vaddvq_s32(acc0)
                    + (blk.sc[r][2 * c + 1] as i32) * vaddvq_s32(acc1);
            }
        }
        for (r, &pos_val) in sum_pos.iter().enumerate() {
            let mut sum_mins = 0i32;
            for (j, &bval) in bp.iter().enumerate() {
                sum_mins += (blk.mins[r][j] as i32) * bval;
            }
            let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
            let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
            total[r] += xb.d * (d_w * (pos_val as f32) - dmin_w * (sum_mins as f32));
        }
    }
    total
}

pub fn gemv_4rows_q6k(blocks: &[RepackedQ6KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { gemv_4rows_q6k_dotprod(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { gemv_4rows_q6k_neon(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_4rows_q6k_dotprod(
    w_ptr: *const RepackedQ6KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = vdupq_n_u8(0x0F);
    let mask_30 = vdupq_n_u8(0x30);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let mut sum_pos = [0i32; 4];
        for n_idx in 0..2 {
            let xp = xb.qs.as_ptr().add(n_idx * 128);
            let sc_off = n_idx * 8;
            for is in 0..2 {
                let x1 = vld1q_s8(xp.add(is * 16));
                let x2 = vld1q_s8(xp.add(32 + is * 16));
                let x3 = vld1q_s8(xp.add(64 + is * 16));
                let x4 = vld1q_s8(xp.add(96 + is * 16));
                for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                    let ql = blk.ql[n_idx * 4 + r].as_ptr();
                    let qh = vld1q_u8(blk.qh[n_idx * 4 + r].as_ptr().add(is * 16));
                    let ql_lo = vld1q_u8(ql.add(is * 16));
                    let ql_hi = vld1q_u8(ql.add(32 + is * 16));
                    let q1 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_lo, mask_0f),
                        vandq_u8(vshlq_n_u8::<4>(qh), mask_30),
                    ));
                    let q2 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_hi, mask_0f),
                        vandq_u8(vshlq_n_u8::<2>(qh), mask_30),
                    ));
                    let q3 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql_lo),
                        vandq_u8(qh, mask_30),
                    ));
                    let q4 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql_hi),
                        vandq_u8(vshrq_n_u8::<2>(qh), mask_30),
                    ));
                    let d1 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q1, x1));
                    let d2 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q2, x2));
                    let d3 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q3, x3));
                    let d4 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q4, x4));
                    *pos_acc += (blk.sc[r][sc_off + is] as i32) * d1
                        + (blk.sc[r][sc_off + 2 + is] as i32) * d2
                        + (blk.sc[r][sc_off + 4 + is] as i32) * d3
                        + (blk.sc[r][sc_off + 6 + is] as i32) * d4;
                }
            }
        }
        for r in 0..4 {
            let mut sum_bsums = 0i32;
            for (&sc, &bs) in blk.sc[r].iter().zip(xb.bsums.iter()) {
                sum_bsums += (sc as i32) * (bs as i32);
            }
            let isum = sum_pos[r] - 32 * sum_bsums;
            total[r] += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn gemv_4rows_q6k_neon(
    w_ptr: *const RepackedQ6KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = vdupq_n_u8(0x0F);
    let mask_30 = vdupq_n_u8(0x30);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let mut sum_pos = [0i32; 4];
        for n_idx in 0..2 {
            let xp = xb.qs.as_ptr().add(n_idx * 128);
            let sc_off = n_idx * 8;
            for is in 0..2 {
                let x1 = vld1q_s8(xp.add(is * 16));
                let x2 = vld1q_s8(xp.add(32 + is * 16));
                let x3 = vld1q_s8(xp.add(64 + is * 16));
                let x4 = vld1q_s8(xp.add(96 + is * 16));
                for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                    let ql = blk.ql[n_idx * 4 + r].as_ptr();
                    let qh = vld1q_u8(blk.qh[n_idx * 4 + r].as_ptr().add(is * 16));
                    let ql_lo = vld1q_u8(ql.add(is * 16));
                    let ql_hi = vld1q_u8(ql.add(32 + is * 16));
                    let q1 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_lo, mask_0f),
                        vandq_u8(vshlq_n_u8::<4>(qh), mask_30),
                    ));
                    let q2 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_hi, mask_0f),
                        vandq_u8(vshlq_n_u8::<2>(qh), mask_30),
                    ));
                    let q3 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql_lo),
                        vandq_u8(qh, mask_30),
                    ));
                    let q4 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql_hi),
                        vandq_u8(vshrq_n_u8::<2>(qh), mask_30),
                    ));
                    let dot16 = |q: int8x16_t, x: int8x16_t| -> i32 {
                        let lo = vpaddlq_s16(vmull_s8(vget_low_s8(q), vget_low_s8(x)));
                        let hi = vpaddlq_s16(vmull_s8(vget_high_s8(q), vget_high_s8(x)));
                        vaddvq_s32(vaddq_s32(lo, hi))
                    };
                    *pos_acc += (blk.sc[r][sc_off + is] as i32) * dot16(q1, x1)
                        + (blk.sc[r][sc_off + 2 + is] as i32) * dot16(q2, x2)
                        + (blk.sc[r][sc_off + 4 + is] as i32) * dot16(q3, x3)
                        + (blk.sc[r][sc_off + 6 + is] as i32) * dot16(q4, x4);
                }
            }
        }
        for r in 0..4 {
            let mut sum_bsums = 0i32;
            for (&sc, &bs) in blk.sc[r].iter().zip(xb.bsums.iter()) {
                sum_bsums += (sc as i32) * (bs as i32);
            }
            let isum = sum_pos[r] - 32 * sum_bsums;
            total[r] += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

pub fn gemv_4rows_q8_0(blocks: &[RepackedQ8_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { gemv_4rows_q8_0_dotprod(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { gemv_4rows_q8_0_neon(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_4rows_q8_0_dotprod(
    w_ptr: *const RepackedQ8_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        for (r, dst_t) in total.iter_mut().enumerate() {
            let w0 = vld1q_s8(blk.qs[r].as_ptr());
            let w1 = vld1q_s8(blk.qs[r].as_ptr().add(16));
            let acc = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0, x0), w1, x1);
            *dst_t += (vaddvq_s32(acc) as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn gemv_4rows_q8_0_neon(
    w_ptr: *const RepackedQ8_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        for (r, dst_t) in total.iter_mut().enumerate() {
            let w0 = vld1q_s8(blk.qs[r].as_ptr());
            let w1 = vld1q_s8(blk.qs[r].as_ptr().add(16));
            let mut acc = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
            acc = vaddq_s32(
                acc,
                vpaddlq_s16(vmull_s8(vget_high_s8(w0), vget_high_s8(x0))),
            );
            acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(vget_low_s8(w1), vget_low_s8(x1))));
            acc = vaddq_s32(
                acc,
                vpaddlq_s16(vmull_s8(vget_high_s8(w1), vget_high_s8(x1))),
            );
            *dst_t += (vaddvq_s32(acc) as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

pub fn gemv_4rows_q4_0(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU hỗ trợ `dotprod`; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
        return unsafe { gemv_4rows_q4_0_dotprod(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `aarch64` luôn có NEON; `nb` bị chặn bởi độ dài hợp lệ của cả hai slice.
    unsafe { gemv_4rows_q4_0_neon(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_4rows_q4_0_dotprod(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        for (r, dst_t) in total.iter_mut().enumerate() {
            let raw = vld1q_u8(blk.qs[r].as_ptr());
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let acc = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), lo, x0), hi, x1);
            *dst_t += (vaddvq_s32(acc) as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn gemv_4rows_q4_0_neon(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let mut total = [0.0f32; 4];
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        for (r, dst_t) in total.iter_mut().enumerate() {
            let raw = vld1q_u8(blk.qs[r].as_ptr());
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let mut acc = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(x0)));
            acc = vaddq_s32(
                acc,
                vpaddlq_s16(vmull_s8(vget_high_s8(lo), vget_high_s8(x0))),
            );
            acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(vget_low_s8(hi), vget_low_s8(x1))));
            acc = vaddq_s32(
                acc,
                vpaddlq_s16(vmull_s8(vget_high_s8(hi), vget_high_s8(x1))),
            );
            *dst_t += (vaddvq_s32(acc) as f32) * (blk.d_w[r] * xb.d);
        }
    }
    total
}

pub fn gemm_tile4_q4k(
    tile_blocks: &[RepackedQ4KBlock4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile4_q4k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

pub fn gemm_tile4_q6k(
    tile_blocks: &[RepackedQ6KBlock4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile4_q6k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

pub fn gemm_tile4_q8_0(
    tile_blocks: &[RepackedQ8_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile4_q8_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

pub fn gemm_tile4_q4_0(
    tile_blocks: &[RepackedQ4_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile4_q4_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_q4k(
    blocks: &[RepackedQ4KBlock4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_mtile4_q4k(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_q6k(
    blocks: &[RepackedQ6KBlock4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_mtile4_q6k(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_q8_0(
    blocks: &[RepackedQ8_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_mtile4_q8_0(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_q4_0(
    blocks: &[RepackedQ4_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_mtile4_q4_0(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

pub fn gemv_8rows_q4k(blocks: &[RepackedQ4KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    crate::ops::simd::scalar::gemv_8rows_q4k(blocks, x_blocks)
}

pub fn gemv_8rows_q6k(blocks: &[RepackedQ6KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    crate::ops::simd::scalar::gemv_8rows_q6k(blocks, x_blocks)
}

pub fn gemv_8rows_q8_0(blocks: &[RepackedQ8_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    crate::ops::simd::scalar::gemv_8rows_q8_0(blocks, x_blocks)
}

pub fn gemv_8rows_q4_0(blocks: &[RepackedQ4_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    crate::ops::simd::scalar::gemv_8rows_q4_0(blocks, x_blocks)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_q4k(
    tile_blocks: &[RepackedQ4KBlock8],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile8_q4k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        valid_rows,
        dst_8xb,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_q6k(
    tile_blocks: &[RepackedQ6KBlock8],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile8_q6k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        valid_rows,
        dst_8xb,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_q8_0(
    tile_blocks: &[RepackedQ8_0Block8],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile8_q8_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        valid_rows,
        dst_8xb,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_q4_0(
    tile_blocks: &[RepackedQ4_0Block8],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    crate::ops::simd::scalar::gemm_tile8_q4_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        valid_rows,
        dst_8xb,
    );
}

pub use crate::ops::simd::scalar::{
    dot_iq4_nl_q8, dot_iq4_nl_q8_x4, dot_q5_0_q8, dot_q5_0_q8_x4, gemm_mtile4_iq4_nl,
    gemm_mtile4_q5_0, gemm_tile4_iq4_nl, gemm_tile4_q5_0, gemm_tile8_iq4_nl, gemm_tile8_q5_0,
    gemv_4rows_iq4_nl, gemv_4rows_q5_0, gemv_8rows_iq4_nl, gemv_8rows_q5_0,
};
