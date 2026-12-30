//! Kernel `AVX2 + FMA + F16C` cho `x86_64` (`docs/B-v1-spec.md §7.2`).
//!
//! Mọi hàm công khai kiểm tra độ dài slice ở biên an toàn trước khi gọi hàm nội bộ
//! gắn `#[target_feature(enable = "avx2,fma,f16c")]`. Chỉ được chọn bởi `KernelTable`
//! khi CPU đã được xác nhận hỗ trợ đủ cả ba cờ `avx2`, `fma`, `f16c`.

use core::arch::x86_64::*;

use crate::model::repack::{
    RepackedQ4KBlock4, RepackedQ4KBlock8, RepackedQ4_0Block4, RepackedQ4_0Block8,
    RepackedQ5_0Block4, RepackedQ6KBlock4, RepackedQ6KBlock8, RepackedQ8_0Block4,
    RepackedQ8_0Block8,
};
use crate::ops::kquants::{
    copy_arr, unpack_q4_k_scales, BlockQ8_K, K_SCALE_SIZE, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
};
use crate::ops::quant::{
    BlockQ8_0, IQ4_NL_BLOCK_BYTES, KVALUES_IQ4NL, Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_i32_256(v: [__m256i; 4]) -> __m128i {
    let p01 = _mm256_hadd_epi32(v[0], v[1]);
    let p23 = _mm256_hadd_epi32(v[2], v[3]);
    let s = _mm256_hadd_epi32(p01, p23);
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_f32_256(v: [__m256; 4]) -> __m128 {
    let p01 = _mm256_hadd_ps(v[0], v[1]);
    let p23 = _mm256_hadd_ps(v[2], v[3]);
    let s = _mm256_hadd_ps(p01, p23);
    _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s))
}

#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_256(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
    _mm_cvtsi128_si32(s32)
}

#[target_feature(enable = "avx2")]
unsafe fn hsum_f32_256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(s64, s64);
    let s32 = _mm_add_ss(s64, shuf2);
    _mm_cvtss_f32(s32)
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_bits_to_f32_f16c(bits: u16) -> f32 {
    let v = _mm_cvtsi32_si128(bits as i32);
    let f = _mm_cvtph_ps(v);
    _mm_cvtss_f32(f)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }

    let mut acc = _mm256_add_ps(acc0, acc1);
    if i + 8 <= n {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }

    let mut sum = hsum_f32_256(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

pub fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = (w_bytes.len() / 4).min(x.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `n * 4` byte và `x` có ít nhất `n` phần tử.
    unsafe { dot_f32_bytes_avx2(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let vw0 = _mm256_loadu_ps(w_ptr.add(i * 4) as *const f32);
        let vx0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(vw0, vx0, acc0);

        let vw1 = _mm256_loadu_ps(w_ptr.add((i + 8) * 4) as *const f32);
        let vx1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(vw1, vx1, acc1);
        i += 16;
    }

    let mut acc = _mm256_add_ps(acc0, acc1);
    if i + 8 <= n {
        let vw = _mm256_loadu_ps(w_ptr.add(i * 4) as *const f32);
        let vx = _mm256_loadu_ps(x_ptr.add(i));
        acc = _mm256_fmadd_ps(vw, vx, acc);
        i += 8;
    }

    let mut sum = hsum_f32_256(acc);
    while i < n {
        let p = w_ptr.add(i * 4);
        let wv = f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
        sum += wv * *x_ptr.add(i);
        i += 1;
    }
    sum
}

pub fn dot_f16(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = (w_bytes.len() / 2).min(x.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `n * 2` byte và `x` có ít nhất `n` phần tử.
    unsafe { dot_f16_avx2(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let h0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
        let vw0 = _mm256_cvtph_ps(h0);
        let vx0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(vw0, vx0, acc0);

        let h1 = _mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i);
        let vw1 = _mm256_cvtph_ps(h1);
        let vx1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(vw1, vx1, acc1);
        i += 16;
    }

    let mut acc = _mm256_add_ps(acc0, acc1);
    if i + 8 <= n {
        let h = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
        let vw = _mm256_cvtph_ps(h);
        let vx = _mm256_loadu_ps(x_ptr.add(i));
        acc = _mm256_fmadd_ps(vw, vx, acc);
        i += 8;
    }

    let mut sum = hsum_f32_256(acc);
    while i < n {
        let p = w_ptr.add(i * 2);
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        sum += f16_bits_to_f32_f16c(bits) * *x_ptr.add(i);
        i += 1;
    }
    sum
}

pub fn dot_q8_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / Q8_0_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `nb * 34` byte và `x_blocks` có ít nhất `nb` khối.
    unsafe { dot_q8_q8_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_q8_block(wb: *const u8, xb: &BlockQ8_0, ones: __m256i) -> f32 {
    let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
    let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
    let x = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    let p16 = _mm256_maddubs_epi16(aw, sx);
    let p32 = _mm256_madd_epi16(p16, ones);
    let isum = hsum_i32_256(p32);
    (isum as f32) * (d_w * xb.d)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_q8_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        sum0 += dot_q8_q8_block(w_ptr.add(b * Q8_0_BLOCK_BYTES), &*x_ptr.add(b), ones);
        sum1 += dot_q8_q8_block(
            w_ptr.add((b + 1) * Q8_0_BLOCK_BYTES),
            &*x_ptr.add(b + 1),
            ones,
        );
        b += 2;
    }

    if b < nb {
        sum0 += dot_q8_q8_block(w_ptr.add(b * Q8_0_BLOCK_BYTES), &*x_ptr.add(b), ones);
    }

    sum0 + sum1
}

pub fn dot_q4_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / Q4_0_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `nb * 18` byte và `x_blocks` có ít nhất `nb` khối.
    unsafe { dot_q4_q8_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_q8_block(
    wb: *const u8,
    xb: &BlockQ8_0,
    mask_0f: __m128i,
    const_8: __m256i,
    ones: __m256i,
) -> f32 {
    let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
    let raw = _mm_loadu_si128(wb.add(2) as *const __m128i);
    let lo = _mm_and_si128(raw, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f);
    let wu8 = _mm256_set_m128i(hi, lo);
    let x = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
    let wx = _mm256_maddubs_epi16(wu8, x);
    let bx = _mm256_maddubs_epi16(const_8, x);
    let p16 = _mm256_sub_epi16(wx, bx);
    let p32 = _mm256_madd_epi16(p16, ones);
    let isum = hsum_i32_256(p32);
    (isum as f32) * (d_w * xb.d)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_q8_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        sum0 += dot_q4_q8_block(
            w_ptr.add(b * Q4_0_BLOCK_BYTES),
            &*x_ptr.add(b),
            mask_0f,
            const_8,
            ones,
        );
        sum1 += dot_q4_q8_block(
            w_ptr.add((b + 1) * Q4_0_BLOCK_BYTES),
            &*x_ptr.add(b + 1),
            mask_0f,
            const_8,
            ones,
        );
        b += 2;
    }

    if b < nb {
        sum0 += dot_q4_q8_block(
            w_ptr.add(b * Q4_0_BLOCK_BYTES),
            &*x_ptr.add(b),
            mask_0f,
            const_8,
            ones,
        );
    }

    sum0 + sum1
}

pub fn dot_q4_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q4_K_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `nb * 144` byte và `x_blocks` có ít nhất `nb` khối.
    unsafe { dot_q4_k_q8_k_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_k_q8_k_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let dmin_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut sum_mins = 0i32;
        for (j, &mj) in m.iter().enumerate() {
            let bsum = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
            sum_mins += (mj as i32) * bsum;
        }

        let mut sum_pos = 0i32;
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(raw, mask_0f);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);

            let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones);

            sum_pos +=
                (sc[2 * c] as i32) * hsum_i32_256(p0) + (sc[2 * c + 1] as i32) * hsum_i32_256(p1);
        }

        total += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }

    total
}

pub fn dot_q6_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q6_K_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // `w_bytes` có ít nhất `nb * 210` byte và `x_blocks` có ít nhất `nb` khối.
    unsafe { dot_q6_k_q8_k_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q6_scale_pair(sc_lo: i8, sc_hi: i8) -> __m256i {
    let lo = _mm_set1_epi16(sc_lo as i16);
    let hi = _mm_set1_epi16(sc_hi as i16);
    _mm256_set_m128i(hi, lo)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6_k_q8_k_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut total = 0.0f32;

    for b in 0..nb {
        let wb = w_ptr.add(b * Q6_K_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let ql = wb;
        let qh = wb.add(128);
        let sc_ptr = wb.add(192) as *const i8;
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));

        let mut sum_bsums = 0i32;
        for sb in 0..16 {
            sum_bsums += (*sc_ptr.add(sb) as i32) * (xb.bsums[sb] as i32);
        }

        let mut acc = _mm256_setzero_si256();
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let ql_v0 = _mm256_loadu_si256(ql.add(n_idx * 64) as *const __m256i);
            let ql_v1 = _mm256_loadu_si256(ql.add(n_idx * 64 + 32) as *const __m256i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql_v0, mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qh_v, mask_03)),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql_v1, mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03)),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_v0), mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_v1), mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03)),
            );

            let x1 = _mm256_loadu_si256(x_base as *const __m256i);
            let x2 = _mm256_loadu_si256(x_base.add(32) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_base.add(64) as *const __m256i);
            let x4 = _mm256_loadu_si256(x_base.add(96) as *const __m256i);

            let p1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1, x1),
                q6_scale_pair(*sc_ptr.add(sc_off), *sc_ptr.add(sc_off + 1)),
            );
            let p2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q2, x2),
                q6_scale_pair(*sc_ptr.add(sc_off + 2), *sc_ptr.add(sc_off + 3)),
            );
            let p3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q3, x3),
                q6_scale_pair(*sc_ptr.add(sc_off + 4), *sc_ptr.add(sc_off + 5)),
            );
            let p4 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q4, x4),
                q6_scale_pair(*sc_ptr.add(sc_off + 6), *sc_ptr.add(sc_off + 7)),
            );

            acc = _mm256_add_epi32(
                acc,
                _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)),
            );
        }

        let isum = hsum_i32_256(acc) - 32 * sum_bsums;
        total += (isum as f32) * (d_w * xb.d);
    }

    total
}

pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { dot_i8_i8_avx2(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_avx2(a: *const i8, b: *const i8, n: usize) -> i32 {
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;

    while i + 16 <= n {
        let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.add(i) as *const __m128i));
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(i) as *const __m128i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
        i += 16;
    }

    let mut sum = hsum_i32_256(acc);
    while i < n {
        sum += (*a.add(i) as i32) * (*b.add(i) as i32);
        i += 1;
    }
    sum
}

#[inline]
fn min_len4<T>(cols: [&[T]; 4]) -> usize {
    cols[0]
        .len()
        .min(cols[1].len())
        .min(cols[2].len())
        .min(cols[3].len())
}

pub fn dot_f16_x4(w_bytes: &[u8], cols: [&[f32]; 4]) -> [f32; 4] {
    let n = (w_bytes.len() / 2).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // `w_bytes` có ít nhất `n * 2` byte và mỗi slice cột có ít nhất `n` phần tử.
    unsafe { dot_f16_x4_avx2(w_bytes.as_ptr(), ptrs, n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_x4_avx2(w_ptr: *const u8, x: [*const f32; 4], n: usize) -> [f32; 4] {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 8 <= n {
        let vw = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i));
        acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x[0].add(i)), acc0);
        acc1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x[1].add(i)), acc1);
        acc2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x[2].add(i)), acc2);
        acc3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x[3].add(i)), acc3);
        i += 8;
    }

    let mut out = [
        hsum_f32_256(acc0),
        hsum_f32_256(acc1),
        hsum_f32_256(acc2),
        hsum_f32_256(acc3),
    ];
    while i < n {
        let p = w_ptr.add(i * 2);
        let wv = f16_bits_to_f32_f16c(u16::from_le_bytes([*p, *p.add(1)]));
        for c in 0..4 {
            out[c] += wv * *x[c].add(i);
        }
        i += 1;
    }
    out
}

pub fn dot_q8_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let nb = (w_bytes.len() / Q8_0_BLOCK_BYTES).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // `w_bytes` có ít nhất `nb * 34` byte và mỗi slice cột có ít nhất `nb` khối.
    unsafe { dot_q8_q8_x4_avx2(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_q8_x4_avx2(w_ptr: *const u8, x: [*const BlockQ8_0; 4], nb: usize) -> [f32; 4] {
    let ones = _mm256_set1_epi16(1);
    let mut sum = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let aw = _mm256_sign_epi8(w, w);

        for c in 0..4 {
            let xb = &*x[c].add(b);
            let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let sx = _mm256_sign_epi8(xv, w);
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
            sum[c] += (hsum_i32_256(p32) as f32) * (d_w * xb.d);
        }
    }
    sum
}

pub fn dot_q4_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let nb = (w_bytes.len() / Q4_0_BLOCK_BYTES).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // `w_bytes` có ít nhất `nb * 18` byte và mỗi slice cột có ít nhất `nb` khối.
    unsafe { dot_q4_q8_x4_avx2(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_q8_x4_avx2(w_ptr: *const u8, x: [*const BlockQ8_0; 4], nb: usize) -> [f32; 4] {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut sum = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let raw = _mm_loadu_si128(wb.add(2) as *const __m128i);
        let lo = _mm_and_si128(raw, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f);
        let wu8 = _mm256_set_m128i(hi, lo);

        for c in 0..4 {
            let xb = &*x[c].add(b);
            let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let p16 = _mm256_sub_epi16(
                _mm256_maddubs_epi16(wu8, xv),
                _mm256_maddubs_epi16(const_8, xv),
            );
            let isum = hsum_i32_256(_mm256_madd_epi16(p16, ones));
            sum[c] += (isum as f32) * (d_w * xb.d);
        }
    }
    sum
}

pub fn dot_q4_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    let nb = (w_bytes.len() / Q4_K_BLOCK_BYTES).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // `w_bytes` có ít nhất `nb * 144` byte và mỗi slice cột có ít nhất `nb` khối.
    unsafe { dot_q4_k_q8_k_x4_avx2(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_k_q8_k_x4_avx2(w_ptr: *const u8, x: [*const BlockQ8_K; 4], nb: usize) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let dmin_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut sum_pos = [0i32; 4];
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(raw, mask_0f);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
            let sc0 = sc[2 * c] as i32;
            let sc1 = sc[2 * c + 1] as i32;

            for col in 0..4 {
                let xb = &*x[col].add(b);
                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                let d0 = hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones));
                let d1 = hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones));
                sum_pos[col] += sc0 * d0 + sc1 * d1;
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_mins = 0i32;
            for (j, &mj) in m.iter().enumerate() {
                sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
            }
            total[col] += xb.d * (d_w * (sum_pos[col] as f32) - dmin_w * (sum_mins as f32));
        }
    }
    total
}

pub fn dot_q6_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    let nb = (w_bytes.len() / Q6_K_BLOCK_BYTES).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // `w_bytes` có ít nhất `nb * 210` byte và mỗi slice cột có ít nhất `nb` khối.
    unsafe { dot_q6_k_q8_k_x4_avx2(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6_k_q8_k_x4_avx2(w_ptr: *const u8, x: [*const BlockQ8_K; 4], nb: usize) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q6_K_BLOCK_BYTES);
        let ql = wb;
        let qh = wb.add(128);
        let sc_ptr = wb.add(192) as *const i8;
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));

        let mut acc = [_mm256_setzero_si256(); 4];
        for n_idx in 0..2 {
            let ql_v0 = _mm256_loadu_si256(ql.add(n_idx * 64) as *const __m256i);
            let ql_v1 = _mm256_loadu_si256(ql.add(n_idx * 64 + 32) as *const __m256i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql_v0, mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qh_v, mask_03)),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql_v1, mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03)),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_v0), mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_v1), mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03)),
            );

            let sp0 = q6_scale_pair(*sc_ptr.add(sc_off), *sc_ptr.add(sc_off + 1));
            let sp1 = q6_scale_pair(*sc_ptr.add(sc_off + 2), *sc_ptr.add(sc_off + 3));
            let sp2 = q6_scale_pair(*sc_ptr.add(sc_off + 4), *sc_ptr.add(sc_off + 5));
            let sp3 = q6_scale_pair(*sc_ptr.add(sc_off + 6), *sc_ptr.add(sc_off + 7));

            for col in 0..4 {
                let x_base = (*x[col].add(b)).qs.as_ptr().add(n_idx * 128);
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q1, _mm256_loadu_si256(x_base as *const __m256i)),
                    sp0,
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q2, _mm256_loadu_si256(x_base.add(32) as *const __m256i)),
                    sp1,
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q3, _mm256_loadu_si256(x_base.add(64) as *const __m256i)),
                    sp2,
                );
                let p4 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4, _mm256_loadu_si256(x_base.add(96) as *const __m256i)),
                    sp3,
                );
                acc[col] = _mm256_add_epi32(
                    acc[col],
                    _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)),
                );
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_bsums = 0i32;
            for sb in 0..16 {
                sum_bsums += (*sc_ptr.add(sb) as i32) * (xb.bsums[sb] as i32);
            }
            let isum = hsum_i32_256(acc[col]) - 32 * sum_bsums;
            total[col] += (isum as f32) * (d_w * xb.d);
        }
    }
    total
}

pub fn axpy_f32(acc: &mut [f32], weight: f32, src: &[f32]) {
    let n = acc.len().min(src.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_f32_avx2(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(acc: *mut f32, weight: f32, src: *const f32, n: usize) {
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(acc.add(i));
        let s0 = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, s0, a0));

        let a1 = _mm256_loadu_ps(acc.add(i + 8));
        let s1 = _mm256_loadu_ps(src.add(i + 8));
        _mm256_storeu_ps(acc.add(i + 8), _mm256_fmadd_ps(vw, s1, a1));
        i += 16;
    }
    if i + 8 <= n {
        let a = _mm256_loadu_ps(acc.add(i));
        let s = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, s, a));
        i += 8;
    }
    while i < n {
        *acc.add(i) += weight * *src.add(i);
        i += 1;
    }
}

pub fn axpy_f16(acc: &mut [f32], weight: f32, src_bytes: &[u8]) {
    let n = acc.len().min(src_bytes.len() / 2);
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { axpy_f16_avx2(acc.as_mut_ptr(), weight, src_bytes.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_avx2(acc: *mut f32, weight: f32, src: *const u8, n: usize) {
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(src.add(i * 2) as *const __m128i);
        let s0 = _mm256_cvtph_ps(h0);
        let a0 = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, s0, a0));

        let h1 = _mm_loadu_si128(src.add((i + 8) * 2) as *const __m128i);
        let s1 = _mm256_cvtph_ps(h1);
        let a1 = _mm256_loadu_ps(acc.add(i + 8));
        _mm256_storeu_ps(acc.add(i + 8), _mm256_fmadd_ps(vw, s1, a1));
        i += 16;
    }
    if i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i * 2) as *const __m128i);
        let s = _mm256_cvtph_ps(h);
        let a = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, s, a));
        i += 8;
    }
    while i < n {
        let p = src.add(i * 2);
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        *acc.add(i) += weight * f16_bits_to_f32_f16c(bits);
        i += 1;
    }
}

pub fn cvt_f16_to_f32(src_bytes: &[u8], dst: &mut [f32]) {
    let n = (src_bytes.len() / 2).min(dst.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { cvt_f16_to_f32_avx2(src_bytes.as_ptr(), dst.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn cvt_f16_to_f32_avx2(src: *const u8, dst: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(src.add(i * 2) as *const __m128i);
        _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(h0));
        let h1 = _mm_loadu_si128(src.add((i + 8) * 2) as *const __m128i);
        _mm256_storeu_ps(dst.add(i + 8), _mm256_cvtph_ps(h1));
        i += 16;
    }
    if i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i * 2) as *const __m128i);
        _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    while i < n {
        let p = src.add(i * 2);
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        *dst.add(i) = f16_bits_to_f32_f16c(bits);
        i += 1;
    }
}

pub fn axpy_i8(acc: &mut [f32], weight: f32, src: &[i8]) {
    let n = acc.len().min(src.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_i8_avx2(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_avx2(acc: *mut f32, weight: f32, src: *const i8, n: usize) {
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            src.add(i) as *const __m128i
        )));
        let a0 = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, v0, a0));

        let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            src.add(i + 8) as *const __m128i
        )));
        let a1 = _mm256_loadu_ps(acc.add(i + 8));
        _mm256_storeu_ps(acc.add(i + 8), _mm256_fmadd_ps(vw, v1, a1));
        i += 16;
    }
    if i + 8 <= n {
        let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            src.add(i) as *const __m128i
        )));
        let a = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, v, a));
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
        .map(|r| r.len() / 2)
        .min()
        .unwrap_or(0)
        .min(x.len());
    let ptrs = [
        rows[0].as_ptr(),
        rows[1].as_ptr(),
        rows[2].as_ptr(),
        rows[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`;
    // mỗi con trỏ đọc tối đa `n * 2` byte (`f16`) và `x` có ít nhất `n` phần tử `f32`.
    unsafe { gemv_4rows_f16_avx2(ptrs, x.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_f16_avx2(rows: [*const u8; 4], x_ptr: *const f32, n: usize) -> [f32; 4] {
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x_ptr.add(i));
        for r in 0..4 {
            let h = _mm_loadu_si128(rows[r].add(i * 2) as *const __m128i);
            let vw = _mm256_cvtph_ps(h);
            acc[r] = _mm256_fmadd_ps(vw, vx, acc[r]);
        }
        i += 8;
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), hsum4_f32_256(acc));
    while i < n {
        let xv = *x_ptr.add(i);
        for r in 0..4 {
            let p = rows[r].add(i * 2);
            let bits = u16::from_le_bytes([*p, *p.add(1)]);
            out[r] += f16_bits_to_f32_f16c(bits) * xv;
        }
        i += 1;
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4k_mins4_avx2(blk: &RepackedQ4KBlock4, xb: &BlockQ8_K) -> __m128i {
    let b_lo = _mm_loadu_si128(xb.bsums.as_ptr() as *const __m128i);
    let b_hi = _mm_loadu_si128(xb.bsums.as_ptr().add(8) as *const __m128i);
    let b_pairs = _mm_hadd_epi16(b_lo, b_hi);
    let mut d = [_mm_setzero_si128(); 4];
    for (r, d_item) in d.iter_mut().enumerate() {
        let m = _mm_cvtepu8_epi16(_mm_loadl_epi64(blk.mins[r].as_ptr() as *const __m128i));
        *d_item = _mm_madd_epi16(m, b_pairs);
    }
    let p01 = _mm_hadd_epi32(d[0], d[1]);
    let p23 = _mm_hadd_epi32(d[2], d[3]);
    _mm_hadd_epi32(p01, p23)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q6k_bsums4_avx2(blk: &RepackedQ6KBlock4, xb: &BlockQ8_K) -> __m128i {
    let b_vec = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
    let d0 = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.sc[0].as_ptr() as *const __m128i)),
        b_vec,
    );
    let d1 = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.sc[1].as_ptr() as *const __m128i)),
        b_vec,
    );
    let d2 = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.sc[2].as_ptr() as *const __m128i)),
        b_vec,
    );
    let d3 = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.sc[3].as_ptr() as *const __m128i)),
        b_vec,
    );
    hsum4_i32_256([d0, d1, d2, d3])
}

pub fn gemv_4rows_q4k(blocks: &[RepackedQ4KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_q4k_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_q4k_avx2(
    w_ptr: *const RepackedQ4KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let mut acc = [_mm256_setzero_si256(); 4];
        for c in 0..4 {
            let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let raw = _mm256_loadu_si256(blk.qs[c * 4 + r].as_ptr() as *const __m256i);
                let q_lo = _mm256_and_si256(raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
                let sc0 = _mm256_set1_epi16(blk.sc[r][2 * c] as i16);
                let sc1 = _mm256_set1_epi16(blk.sc[r][2 * c + 1] as i16);
                *acc_r = _mm256_add_epi32(
                    *acc_r,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), sc0),
                );
                *acc_r = _mm256_add_epi32(
                    *acc_r,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), sc1),
                );
            }
        }
        let sum_pos = hsum4_i32_256(acc);
        let sum_mins = q4k_mins4_avx2(blk, xb);
        let dm = _mm256_cvtph_ps(_mm_loadu_si128(blk.dm_f16.as_ptr() as *const __m128i));
        let dm_lo = _mm256_castps256_ps128(dm);
        let dm_hi = _mm256_extractf128_ps::<1>(dm);
        let d_w = _mm_shuffle_ps::<0x88>(dm_lo, dm_hi);
        let dmin_w = _mm_shuffle_ps::<0xDD>(dm_lo, dm_hi);
        let term = _mm_fmsub_ps(
            d_w,
            _mm_cvtepi32_ps(sum_pos),
            _mm_mul_ps(dmin_w, _mm_cvtepi32_ps(sum_mins)),
        );
        total = _mm_fmadd_ps(_mm_set1_ps(xb.d), term, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_4rows_q6k(blocks: &[RepackedQ6KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_q6k_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_q6k_avx2(
    w_ptr: *const RepackedQ6KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mut total = _mm_setzero_ps();
    let shift32 = _mm_set1_epi32(32);
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let mut acc = [_mm256_setzero_si256(); 4];
        for n_idx in 0..2 {
            let xp = xb.qs.as_ptr().add(n_idx * 128);
            let x0 = _mm256_loadu_si256(xp as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
            let sc_off = n_idx * 8;
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let ql_ptr = blk.ql[n_idx * 4 + r].as_ptr();
                let ql_lo = _mm256_loadu_si256(ql_ptr as *const __m256i);
                let ql_hi = _mm256_loadu_si256(ql_ptr.add(32) as *const __m256i);
                let qh_v = _mm256_loadu_si256(blk.qh[n_idx * 4 + r].as_ptr() as *const __m256i);

                let u1 = _mm256_or_si256(
                    _mm256_and_si256(ql_lo, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh_v), mask_30),
                );
                let u2 = _mm256_or_si256(
                    _mm256_and_si256(ql_hi, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh_v), mask_30),
                );
                let u3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask_0f),
                    _mm256_and_si256(qh_v, mask_30),
                );
                let u4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_30),
                );

                let p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u1, x0),
                    q6_scale_pair(blk.sc[r][sc_off], blk.sc[r][sc_off + 1]),
                );
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u2, x1),
                    q6_scale_pair(blk.sc[r][sc_off + 2], blk.sc[r][sc_off + 3]),
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u3, x2),
                    q6_scale_pair(blk.sc[r][sc_off + 4], blk.sc[r][sc_off + 5]),
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u4, x3),
                    q6_scale_pair(blk.sc[r][sc_off + 6], blk.sc[r][sc_off + 7]),
                );
                *acc_r = _mm256_add_epi32(
                    *acc_r,
                    _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
                );
            }
        }
        let sum_pos = hsum4_i32_256(acc);
        let sum_bsums = q6k_bsums4_avx2(blk, xb);
        let isum = _mm_sub_epi32(sum_pos, _mm_mullo_epi32(shift32, sum_bsums));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_4rows_q8_0(blocks: &[RepackedQ8_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_q8_0_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_q8_0_avx2(
    w_ptr: *const RepackedQ8_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let ones = _mm256_set1_epi16(1);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let wv = _mm256_loadu_si256(blk.qs[r].as_ptr() as *const __m256i);
            let aw = _mm256_sign_epi8(wv, wv);
            let sx = _mm256_sign_epi8(xv, wv);
            *p_r = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
        }
        let isum = hsum4_i32_256(p);
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_4rows_q4_0(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_q4_0_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_q4_0_avx2(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let bx = _mm256_maddubs_epi16(const_8, xv);
        let bias = hsum_i32_256(_mm256_madd_epi16(bx, ones));
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let raw = _mm_loadu_si128(blk.qs[r].as_ptr() as *const __m128i);
            let lo = _mm_and_si128(raw, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f);
            let wu8 = _mm256_set_m128i(hi, lo);
            *p_r = _mm256_madd_epi16(_mm256_maddubs_epi16(wu8, xv), ones);
        }
        let isum = _mm_sub_epi32(hsum4_i32_256(p), _mm_set1_epi32(bias));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_acc_4x16(
    acc_lo: &[__m256; 4],
    acc_hi: &[__m256; 4],
    dst: *mut f32,
    b: usize,
    t0: usize,
    rem: usize,
) {
    if rem == 16 {
        for r in 0..4 {
            _mm256_storeu_ps(dst.add(r * b + t0), acc_lo[r]);
            _mm256_storeu_ps(dst.add(r * b + t0 + 8), acc_hi[r]);
        }
    } else {
        for r in 0..4 {
            let mut tmp = [0.0f32; 16];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc_lo[r]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc_hi[r]);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(r * b + t0), rem);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q6k_row_avx2(ql: &[u8; 64], qh: &[u8; 32], dst: &mut [[i32; 8]; 4]) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let ql_lo = _mm256_loadu_si256(ql.as_ptr() as *const __m256i);
    let ql_hi = _mm256_loadu_si256(ql.as_ptr().add(32) as *const __m256i);
    let qh_v = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);
    let u1 = _mm256_or_si256(
        _mm256_and_si256(ql_lo, mask_0f),
        _mm256_and_si256(_mm256_slli_epi16::<4>(qh_v), mask_30),
    );
    let u2 = _mm256_or_si256(
        _mm256_and_si256(ql_hi, mask_0f),
        _mm256_and_si256(_mm256_slli_epi16::<2>(qh_v), mask_30),
    );
    let u3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask_0f),
        _mm256_and_si256(qh_v, mask_30),
    );
    let u4 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_30),
    );
    _mm256_storeu_si256(dst[0].as_mut_ptr() as *mut __m256i, u1);
    _mm256_storeu_si256(dst[1].as_mut_ptr() as *mut __m256i, u2);
    _mm256_storeu_si256(dst[2].as_mut_ptr() as *mut __m256i, u3);
    _mm256_storeu_si256(dst[3].as_mut_ptr() as *mut __m256i, u4);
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
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst_4xb.len() >= 4 * b
    );
    // SAFETY: đã xác nhận toàn bộ biên slice `tile_blocks`, panel, `dst_4xb` ở trên.
    unsafe {
        gemm_tile4_q4k_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            dst_4xb.as_mut_ptr(),
        )
    }
}

#[repr(align(32))]
struct AlignedAcc256 {
    lo: [[[f32; 8]; 4]; 4],
    hi: [[[f32; 8]; 4]; 4],
}

#[repr(align(32))]
struct UnpackedQ4K256 {
    w0: [[[i32; 8]; 4]; 4],
    w1: [[[i32; 8]; 4]; 4],
}

#[repr(align(32))]
struct UnpackedQ6K256([[[[i32; 8]; 4]; 4]; 2]);

#[repr(align(32))]
struct UnpackedQ8_256([[i32; 8]; 4]);

#[repr(align(16))]
struct UnpackedQ4_256 {
    w0: [[i32; 4]; 4],
    w1: [[i32; 4]; 4],
}

#[repr(align(32))]
struct Pos256 {
    lo: [[i32; 8]; 4],
    hi: [[i32; 8]; 4],
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4k_avx2(
    w_ptr: *const RepackedQ4KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ4K256 {
        w0: [[[0; 8]; 4]; 4],
        w1: [[[0; 8]; 4]; 4],
    };

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc256 {
            lo: [[[0.0f32; 8]; 4]; 4],
            hi: [[[0.0f32; 8]; 4]; 4],
        };

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            let dm = _mm256_cvtph_ps(_mm_loadu_si128(blk.dm_f16.as_ptr() as *const __m128i));
            let mut dm_arr = [0.0f32; 8];
            _mm256_storeu_ps(dm_arr.as_mut_ptr(), dm);

            for c in 0..4 {
                for r in 0..4 {
                    let raw = _mm256_loadu_si256(blk.qs[c * 4 + r].as_ptr() as *const __m256i);
                    _mm256_store_si256(
                        w_buf.w0[c][r].as_mut_ptr() as *mut __m256i,
                        _mm256_and_si256(raw, mask_0f),
                    );
                    _mm256_store_si256(
                        w_buf.w1[c][r].as_mut_ptr() as *mut __m256i,
                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f),
                    );
                }
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

                let mut pos = Pos256 {
                    lo: [[0; 8]; 4],
                    hi: [[0; 8]; 4],
                };
                for c in 0..4 {
                    let mut sub0_lo = [_mm256_setzero_si256(); 4];
                    let mut sub0_hi = [_mm256_setzero_si256(); 4];
                    for k4 in 0..8 {
                        let x0_ptr = p_ptr.add((c * 16 + k4) * 16);
                        let x0_lo = _mm256_loadu_si256(x0_ptr as *const __m256i);
                        let x0_hi = _mm256_loadu_si256(x0_ptr.add(8) as *const __m256i);
                        for r in 0..4 {
                            let w0 = _mm256_set1_epi32(w_buf.w0[c][r][k4]);
                            sub0_lo[r] =
                                _mm256_add_epi16(sub0_lo[r], _mm256_maddubs_epi16(w0, x0_lo));
                            sub0_hi[r] =
                                _mm256_add_epi16(sub0_hi[r], _mm256_maddubs_epi16(w0, x0_hi));
                        }
                    }
                    for r in 0..4 {
                        let sc0 = _mm256_set1_epi16(blk.sc[r][2 * c] as i16);
                        let p_lo = _mm256_add_epi32(
                            _mm256_load_si256(pos.lo[r].as_ptr() as *const __m256i),
                            _mm256_madd_epi16(sub0_lo[r], sc0),
                        );
                        let p_hi = _mm256_add_epi32(
                            _mm256_load_si256(pos.hi[r].as_ptr() as *const __m256i),
                            _mm256_madd_epi16(sub0_hi[r], sc0),
                        );
                        _mm256_store_si256(pos.lo[r].as_mut_ptr() as *mut __m256i, p_lo);
                        _mm256_store_si256(pos.hi[r].as_mut_ptr() as *mut __m256i, p_hi);
                    }

                    let mut sub1_lo = [_mm256_setzero_si256(); 4];
                    let mut sub1_hi = [_mm256_setzero_si256(); 4];
                    for k4 in 0..8 {
                        let x1_ptr = p_ptr.add((c * 16 + 8 + k4) * 16);
                        let x1_lo = _mm256_loadu_si256(x1_ptr as *const __m256i);
                        let x1_hi = _mm256_loadu_si256(x1_ptr.add(8) as *const __m256i);
                        for r in 0..4 {
                            let w1 = _mm256_set1_epi32(w_buf.w1[c][r][k4]);
                            sub1_lo[r] =
                                _mm256_add_epi16(sub1_lo[r], _mm256_maddubs_epi16(w1, x1_lo));
                            sub1_hi[r] =
                                _mm256_add_epi16(sub1_hi[r], _mm256_maddubs_epi16(w1, x1_hi));
                        }
                    }
                    for r in 0..4 {
                        let sc1 = _mm256_set1_epi16(blk.sc[r][2 * c + 1] as i16);
                        let p_lo = _mm256_add_epi32(
                            _mm256_load_si256(pos.lo[r].as_ptr() as *const __m256i),
                            _mm256_madd_epi16(sub1_lo[r], sc1),
                        );
                        let p_hi = _mm256_add_epi32(
                            _mm256_load_si256(pos.hi[r].as_ptr() as *const __m256i),
                            _mm256_madd_epi16(sub1_hi[r], sc1),
                        );
                        _mm256_store_si256(pos.lo[r].as_mut_ptr() as *mut __m256i, p_lo);
                        _mm256_store_si256(pos.hi[r].as_mut_ptr() as *mut __m256i, p_hi);
                    }
                }

                let mut mins_lo = [_mm256_setzero_si256(); 4];
                let mut mins_hi = [_mm256_setzero_si256(); 4];
                for j in 0..8 {
                    let p0_b = b_ptr.add((2 * j) * 16);
                    let p1_b = b_ptr.add((2 * j + 1) * 16);
                    let bp_l = _mm256_add_epi32(
                        _mm256_loadu_si256(p0_b as *const __m256i),
                        _mm256_loadu_si256(p1_b as *const __m256i),
                    );
                    let bp_h = _mm256_add_epi32(
                        _mm256_loadu_si256(p0_b.add(8) as *const __m256i),
                        _mm256_loadu_si256(p1_b.add(8) as *const __m256i),
                    );
                    for r in 0..4 {
                        let mv = _mm256_set1_epi32(blk.mins[r][j] as i32);
                        mins_lo[r] = _mm256_add_epi32(mins_lo[r], _mm256_mullo_epi32(mv, bp_l));
                        mins_hi[r] = _mm256_add_epi32(mins_hi[r], _mm256_mullo_epi32(mv, bp_h));
                    }
                }
                let xd_lo = _mm256_loadu_ps(d_ptr);
                let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
                for r in 0..4 {
                    let d_w = _mm256_set1_ps(dm_arr[r * 2]);
                    let dmin_w = _mm256_set1_ps(dm_arr[r * 2 + 1]);
                    let t_lo = _mm256_fmsub_ps(
                        d_w,
                        _mm256_cvtepi32_ps(_mm256_load_si256(pos.lo[r].as_ptr() as *const __m256i)),
                        _mm256_mul_ps(dmin_w, _mm256_cvtepi32_ps(mins_lo[r])),
                    );
                    let t_hi = _mm256_fmsub_ps(
                        d_w,
                        _mm256_cvtepi32_ps(_mm256_load_si256(pos.hi[r].as_ptr() as *const __m256i)),
                        _mm256_mul_ps(dmin_w, _mm256_cvtepi32_ps(mins_hi[r])),
                    );
                    let a_lo = _mm256_load_ps(acc_buf.lo[dp][r].as_ptr());
                    let a_hi = _mm256_load_ps(acc_buf.hi[dp][r].as_ptr());
                    _mm256_store_ps(
                        acc_buf.lo[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(xd_lo, t_lo, a_lo),
                    );
                    _mm256_store_ps(
                        acc_buf.hi[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(xd_hi, t_hi, a_hi),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc_lo = [
                _mm256_load_ps(acc_buf.lo[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][3].as_ptr()),
            ];
            let acc_hi = [
                _mm256_load_ps(acc_buf.hi[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][3].as_ptr()),
            ];
            store_acc_4x16(&acc_lo, &acc_hi, dst, b, t0, rem);
        }
        p0 += p_cnt;
    }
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
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst_4xb.len() >= 4 * b
    );
    // SAFETY: đã xác nhận toàn bộ biên slice `tile_blocks`, panel, `dst_4xb` ở trên.
    unsafe {
        gemm_tile4_q6k_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            dst_4xb.as_mut_ptr(),
        )
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q6k_avx2(
    w_ptr: *const RepackedQ6KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let shift32 = _mm256_set1_epi32(32);
    let n_panels = b.div_ceil(16);
    let mut u_buf = UnpackedQ6K256([[[[0i32; 8]; 4]; 4]; 2]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc256 {
            lo: [[[0.0f32; 8]; 4]; 4],
            hi: [[[0.0f32; 8]; 4]; 4],
        };

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            for n_idx in 0..2 {
                for r in 0..4 {
                    unpack_q6k_row_avx2(
                        &blk.ql[n_idx * 4 + r],
                        &blk.qh[n_idx * 4 + r],
                        &mut u_buf.0[n_idx][r],
                    );
                }
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

                let mut pos = Pos256 {
                    lo: [[0; 8]; 4],
                    hi: [[0; 8]; 4],
                };
                for n_idx in 0..2 {
                    let k4_off = n_idx * 32;
                    let sc_off = n_idx * 8;
                    for g in 0..4 {
                        for is in 0..2 {
                            let base_k4 = k4_off + g * 8 + is * 4;
                            let sc_idx = sc_off + g * 2 + is;
                            for half in 0..2 {
                                let mut s_lo = [_mm256_setzero_si256(); 4];
                                let mut s_hi = [_mm256_setzero_si256(); 4];
                                for pair_i in 0..2 {
                                    let xp = p_ptr.add((base_k4 + half * 2 + pair_i) * 16);
                                    let x_lo = _mm256_loadu_si256(xp as *const __m256i);
                                    let x_hi = _mm256_loadu_si256(xp.add(8) as *const __m256i);
                                    for (r, u_r) in u_buf.0[n_idx].iter().enumerate() {
                                        let w0 =
                                            _mm256_set1_epi32(u_r[g][is * 4 + half * 2 + pair_i]);
                                        s_lo[r] = _mm256_add_epi16(
                                            s_lo[r],
                                            _mm256_maddubs_epi16(w0, x_lo),
                                        );
                                        s_hi[r] = _mm256_add_epi16(
                                            s_hi[r],
                                            _mm256_maddubs_epi16(w0, x_hi),
                                        );
                                    }
                                }
                                for r in 0..4 {
                                    let scv = _mm256_set1_epi16(blk.sc[r][sc_idx] as i16);
                                    let p_lo = _mm256_add_epi32(
                                        _mm256_load_si256(pos.lo[r].as_ptr() as *const __m256i),
                                        _mm256_madd_epi16(s_lo[r], scv),
                                    );
                                    let p_hi = _mm256_add_epi32(
                                        _mm256_load_si256(pos.hi[r].as_ptr() as *const __m256i),
                                        _mm256_madd_epi16(s_hi[r], scv),
                                    );
                                    _mm256_store_si256(
                                        pos.lo[r].as_mut_ptr() as *mut __m256i,
                                        p_lo,
                                    );
                                    _mm256_store_si256(
                                        pos.hi[r].as_mut_ptr() as *mut __m256i,
                                        p_hi,
                                    );
                                }
                            }
                        }
                    }
                }

                let mut bs_lo = [_mm256_setzero_si256(); 4];
                let mut bs_hi = [_mm256_setzero_si256(); 4];
                for sb in 0..16 {
                    let bp = b_ptr.add(sb * 16);
                    let b_lo = _mm256_loadu_si256(bp as *const __m256i);
                    let b_hi = _mm256_loadu_si256(bp.add(8) as *const __m256i);
                    for r in 0..4 {
                        let scv = _mm256_set1_epi32(blk.sc[r][sb] as i32);
                        bs_lo[r] = _mm256_add_epi32(bs_lo[r], _mm256_mullo_epi32(scv, b_lo));
                        bs_hi[r] = _mm256_add_epi32(bs_hi[r], _mm256_mullo_epi32(scv, b_hi));
                    }
                }
                let xd_lo = _mm256_loadu_ps(d_ptr);
                let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
                for r in 0..4 {
                    let isum_lo = _mm256_sub_epi32(
                        _mm256_load_si256(pos.lo[r].as_ptr() as *const __m256i),
                        _mm256_mullo_epi32(shift32, bs_lo[r]),
                    );
                    let isum_hi = _mm256_sub_epi32(
                        _mm256_load_si256(pos.hi[r].as_ptr() as *const __m256i),
                        _mm256_mullo_epi32(shift32, bs_hi[r]),
                    );
                    let d_w = _mm256_set1_ps(blk.d_w[r]);
                    let a_lo = _mm256_load_ps(acc_buf.lo[dp][r].as_ptr());
                    let a_hi = _mm256_load_ps(acc_buf.hi[dp][r].as_ptr());
                    _mm256_store_ps(
                        acc_buf.lo[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_lo),
                            _mm256_cvtepi32_ps(isum_lo),
                            a_lo,
                        ),
                    );
                    _mm256_store_ps(
                        acc_buf.hi[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_hi),
                            _mm256_cvtepi32_ps(isum_hi),
                            a_hi,
                        ),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc_lo = [
                _mm256_load_ps(acc_buf.lo[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][3].as_ptr()),
            ];
            let acc_hi = [
                _mm256_load_ps(acc_buf.hi[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][3].as_ptr()),
            ];
            store_acc_4x16(&acc_lo, &acc_hi, dst, b, t0, rem);
        }
        p0 += p_cnt;
    }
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
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst_4xb.len() >= 4 * b
    );
    // SAFETY: đã xác nhận toàn bộ biên slice `tile_blocks`, panel, `dst_4xb` ở trên.
    unsafe {
        gemm_tile4_q8_0_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            nb,
            b,
            dst_4xb.as_mut_ptr(),
        )
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q8_0_avx2(
    w_ptr: *const RepackedQ8_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let ones = _mm256_set1_epi16(1);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ8_256([[0i32; 8]; 4]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc256 {
            lo: [[[0.0f32; 8]; 4]; 4],
            hi: [[[0.0f32; 8]; 4]; 4],
        };

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            for r in 0..4 {
                let qv = _mm256_loadu_si256(blk.qs[r].as_ptr() as *const __m256i);
                _mm256_store_si256(w_buf.0[r].as_mut_ptr() as *mut __m256i, qv);
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let mut isum_lo = [_mm256_setzero_si256(); 4];
                let mut isum_hi = [_mm256_setzero_si256(); 4];
                for k4 in 0..8 {
                    let xp = p_ptr.add(k4 * 16);
                    let x_lo = _mm256_loadu_si256(xp as *const __m256i);
                    let x_hi = _mm256_loadu_si256(xp.add(8) as *const __m256i);
                    for r in 0..4 {
                        let w_raw = _mm256_set1_epi32(w_buf.0[r][k4]);
                        let aw = _mm256_sign_epi8(w_raw, w_raw);
                        let sx_lo = _mm256_sign_epi8(x_lo, w_raw);
                        let sx_hi = _mm256_sign_epi8(x_hi, w_raw);
                        isum_lo[r] = _mm256_add_epi32(
                            isum_lo[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx_lo), ones),
                        );
                        isum_hi[r] = _mm256_add_epi32(
                            isum_hi[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx_hi), ones),
                        );
                    }
                }
                let xd_lo = _mm256_loadu_ps(d_ptr);
                let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
                for r in 0..4 {
                    let d_w = _mm256_set1_ps(blk.d_w[r]);
                    let a_lo = _mm256_load_ps(acc_buf.lo[dp][r].as_ptr());
                    let a_hi = _mm256_load_ps(acc_buf.hi[dp][r].as_ptr());
                    _mm256_store_ps(
                        acc_buf.lo[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_lo),
                            _mm256_cvtepi32_ps(isum_lo[r]),
                            a_lo,
                        ),
                    );
                    _mm256_store_ps(
                        acc_buf.hi[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_hi),
                            _mm256_cvtepi32_ps(isum_hi[r]),
                            a_hi,
                        ),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc_lo = [
                _mm256_load_ps(acc_buf.lo[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][3].as_ptr()),
            ];
            let acc_hi = [
                _mm256_load_ps(acc_buf.hi[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][3].as_ptr()),
            ];
            store_acc_4x16(&acc_lo, &acc_hi, dst, b, t0, rem);
        }
        p0 += p_cnt;
    }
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
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst_4xb.len() >= 4 * b
    );
    // SAFETY: đã xác nhận toàn bộ biên slice `tile_blocks`, panel, `dst_4xb` ở trên.
    unsafe {
        gemm_tile4_q4_0_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            dst_4xb.as_mut_ptr(),
        )
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4_0_avx2(
    w_ptr: *const RepackedQ4_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ4_256 {
        w0: [[0i32; 4]; 4],
        w1: [[0i32; 4]; 4],
    };

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc256 {
            lo: [[[0.0f32; 8]; 4]; 4],
            hi: [[[0.0f32; 8]; 4]; 4],
        };

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            for r in 0..4 {
                let raw = _mm_loadu_si128(blk.qs[r].as_ptr() as *const __m128i);
                _mm_store_si128(
                    w_buf.w0[r].as_mut_ptr() as *mut __m128i,
                    _mm_and_si128(raw, mask_0f_128),
                );
                _mm_store_si128(
                    w_buf.w1[r].as_mut_ptr() as *mut __m128i,
                    _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f_128),
                );
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let b_ptr = panel_bsum.add((p * nb + blk_i) * 16);
                let mut dot_lo = [_mm256_setzero_si256(); 4];
                let mut dot_hi = [_mm256_setzero_si256(); 4];
                for k4 in 0..4 {
                    let xp0 = p_ptr.add(k4 * 16);
                    let x0_lo = _mm256_loadu_si256(xp0 as *const __m256i);
                    let x0_hi = _mm256_loadu_si256(xp0.add(8) as *const __m256i);
                    let xp1 = p_ptr.add((4 + k4) * 16);
                    let x1_lo = _mm256_loadu_si256(xp1 as *const __m256i);
                    let x1_hi = _mm256_loadu_si256(xp1.add(8) as *const __m256i);
                    for r in 0..4 {
                        let w0 = _mm256_set1_epi32(w_buf.w0[r][k4]);
                        let w1 = _mm256_set1_epi32(w_buf.w1[r][k4]);
                        dot_lo[r] = _mm256_add_epi16(dot_lo[r], _mm256_maddubs_epi16(w0, x0_lo));
                        dot_lo[r] = _mm256_add_epi16(dot_lo[r], _mm256_maddubs_epi16(w1, x1_lo));
                        dot_hi[r] = _mm256_add_epi16(dot_hi[r], _mm256_maddubs_epi16(w0, x0_hi));
                        dot_hi[r] = _mm256_add_epi16(dot_hi[r], _mm256_maddubs_epi16(w1, x1_hi));
                    }
                }
                let bias_lo = _mm256_slli_epi32::<3>(_mm256_loadu_si256(b_ptr as *const __m256i));
                let bias_hi =
                    _mm256_slli_epi32::<3>(_mm256_loadu_si256(b_ptr.add(8) as *const __m256i));
                let xd_lo = _mm256_loadu_ps(d_ptr);
                let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
                for r in 0..4 {
                    let isum_lo = _mm256_sub_epi32(_mm256_madd_epi16(dot_lo[r], ones), bias_lo);
                    let isum_hi = _mm256_sub_epi32(_mm256_madd_epi16(dot_hi[r], ones), bias_hi);
                    let d_w = _mm256_set1_ps(blk.d_w[r]);
                    let a_lo = _mm256_load_ps(acc_buf.lo[dp][r].as_ptr());
                    let a_hi = _mm256_load_ps(acc_buf.hi[dp][r].as_ptr());
                    _mm256_store_ps(
                        acc_buf.lo[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_lo),
                            _mm256_cvtepi32_ps(isum_lo),
                            a_lo,
                        ),
                    );
                    _mm256_store_ps(
                        acc_buf.hi[dp][r].as_mut_ptr(),
                        _mm256_fmadd_ps(
                            _mm256_mul_ps(d_w, xd_hi),
                            _mm256_cvtepi32_ps(isum_hi),
                            a_hi,
                        ),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc_lo = [
                _mm256_load_ps(acc_buf.lo[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.lo[dp][3].as_ptr()),
            ];
            let acc_hi = [
                _mm256_load_ps(acc_buf.hi[dp][0].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][1].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][2].as_ptr()),
                _mm256_load_ps(acc_buf.hi[dp][3].as_ptr()),
            ];
            store_acc_4x16(&acc_lo, &acc_hi, dst, b, t0, rem);
        }
        p0 += p_cnt;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k_dm_8_avx2(dm_f16: &[[u16; 2]; 8]) -> (__m256, __m256) {
    let mut d_arr = [0.0f32; 8];
    let mut m_arr = [0.0f32; 8];
    for r in 0..8 {
        d_arr[r] = f16_bits_to_f32_f16c(dm_f16[r][0]);
        m_arr[r] = f16_bits_to_f32_f16c(dm_f16[r][1]);
    }
    (
        _mm256_loadu_ps(d_arr.as_ptr()),
        _mm256_loadu_ps(m_arr.as_ptr()),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_acc_8x16_256(
    acc_lo: &[__m256; 8],
    acc_hi: &[__m256; 8],
    dst: *mut f32,
    b: usize,
    t0: usize,
    rem: usize,
    valid_rows: usize,
) {
    if rem == 16 {
        for r in 0..valid_rows {
            _mm256_storeu_ps(dst.add(r * b + t0), acc_lo[r]);
            _mm256_storeu_ps(dst.add(r * b + t0 + 8), acc_hi[r]);
        }
    } else {
        for r in 0..valid_rows {
            let mut tmp = [0.0f32; 16];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc_lo[r]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc_hi[r]);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(r * b + t0), rem);
        }
    }
}

pub fn gemv_8rows_q4k(blocks: &[RepackedQ4KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    if nb == 0 {
        return [0.0; 8];
    }
    // SAFETY: `KernelTable` đảm bảo CPU có `avx2 + fma + f16c`, đã giới hạn theo `nb`.
    unsafe { gemv_8rows_q4k_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_8rows_q4k_avx2(
    blocks: *const RepackedQ4KBlock8,
    x_blocks: *const BlockQ8_K,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);
        let mut sum_pos = _mm256_setzero_si256();
        let mut sum_mins = _mm256_setzero_si256();

        for j in 0..8 {
            let bp = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
            let mins_v =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.mins[j].as_ptr() as *const __m128i));
            sum_mins =
                _mm256_add_epi32(sum_mins, _mm256_mullo_epi32(mins_v, _mm256_set1_epi32(bp)));
        }

        for c in 0..4 {
            let x_lo = xb.qs.as_ptr().add(c * 64);
            let x_hi = x_lo.add(32);
            let mut acc0_16 = _mm256_setzero_si256();
            let mut acc1_16 = _mm256_setzero_si256();
            for k4 in 0..8 {
                let raw = _mm256_loadu_si256(blk.qs[c][k4].as_ptr() as *const __m256i);
                let w_lo = _mm256_and_si256(raw, mask_0f);
                let w_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
                let xv0 = _mm256_set1_epi32(*(x_lo.add(k4 * 4) as *const i32));
                let xv1 = _mm256_set1_epi32(*(x_hi.add(k4 * 4) as *const i32));
                acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(w_lo, xv0));
                acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(w_hi, xv1));
            }
            let dot0 = _mm256_madd_epi16(acc0_16, ones_16);
            let dot1 = _mm256_madd_epi16(acc1_16, ones_16);
            let sc0 =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.sc[2 * c].as_ptr() as *const __m128i));
            let sc1 =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.sc[2 * c + 1].as_ptr() as *const __m128i));
            sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(dot0, sc0));
            sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(dot1, sc1));
        }

        let (d_w, dmin_w) = q4k_dm_8_avx2(&blk.dm_f16);
        let term = _mm256_fmsub_ps(
            d_w,
            _mm256_cvtepi32_ps(sum_pos),
            _mm256_mul_ps(dmin_w, _mm256_cvtepi32_ps(sum_mins)),
        );
        total = _mm256_fmadd_ps(_mm256_set1_ps(xb.d), term, total);
    }

    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_8rows_q6k(blocks: &[RepackedQ6KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    if nb == 0 {
        return [0.0; 8];
    }
    // SAFETY: `KernelTable` đảm bảo CPU có `avx2 + fma + f16c`, đã giới hạn theo `nb`.
    unsafe { gemv_8rows_q6k_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_8rows_q6k_avx2(
    blocks: *const RepackedQ6KBlock8,
    x_blocks: *const BlockQ8_K,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);
        let mut sum_bsums = _mm256_setzero_si256();
        for sb in 0..16 {
            let sc_v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blk.sc[sb].as_ptr() as *const __m128i));
            sum_bsums = _mm256_add_epi32(
                sum_bsums,
                _mm256_mullo_epi32(sc_v, _mm256_set1_epi32(xb.bsums[sb] as i32)),
            );
        }

        let mut sum_pos = _mm256_setzero_si256();
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let sc_off = n_idx * 8;
            for is in 0..2 {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();
                for dk4 in 0..4 {
                    let k4 = is * 4 + dk4;
                    let ql_lo = _mm256_loadu_si256(blk.ql[n_idx][0][k4].as_ptr() as *const __m256i);
                    let ql_hi = _mm256_loadu_si256(blk.ql[n_idx][1][k4].as_ptr() as *const __m256i);
                    let qh_v = _mm256_loadu_si256(blk.qh[n_idx][k4].as_ptr() as *const __m256i);

                    let u1 = _mm256_or_si256(
                        _mm256_and_si256(ql_lo, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(qh_v), mask_30),
                    );
                    let u2 = _mm256_or_si256(
                        _mm256_and_si256(ql_hi, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(qh_v), mask_30),
                    );
                    let u3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask_0f),
                        _mm256_and_si256(qh_v, mask_30),
                    );
                    let u4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_30),
                    );

                    let x0 = _mm256_set1_epi32(*(x_base.add(k4 * 4) as *const i32));
                    let x1 = _mm256_set1_epi32(*(x_base.add(32 + k4 * 4) as *const i32));
                    let x2 = _mm256_set1_epi32(*(x_base.add(64 + k4 * 4) as *const i32));
                    let x3 = _mm256_set1_epi32(*(x_base.add(96 + k4 * 4) as *const i32));

                    acc0 = _mm256_add_epi32(
                        acc0,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x0), ones_16),
                    );
                    acc1 = _mm256_add_epi32(
                        acc1,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x1), ones_16),
                    );
                    acc2 = _mm256_add_epi32(
                        acc2,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x2), ones_16),
                    );
                    acc3 = _mm256_add_epi32(
                        acc3,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u4, x3), ones_16),
                    );
                }
                let s0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    blk.sc[sc_off + is].as_ptr() as *const __m128i
                ));
                let s1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    blk.sc[sc_off + is + 2].as_ptr() as *const __m128i
                ));
                let s2 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    blk.sc[sc_off + is + 4].as_ptr() as *const __m128i
                ));
                let s3 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    blk.sc[sc_off + is + 6].as_ptr() as *const __m128i
                ));
                sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(acc0, s0));
                sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(acc1, s1));
                sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(acc2, s2));
                sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(acc3, s3));
            }
        }
        let isum = _mm256_sub_epi32(sum_pos, _mm256_slli_epi32::<5>(sum_bsums));
        let scale = _mm256_mul_ps(_mm256_loadu_ps(blk.d_w.as_ptr()), _mm256_set1_ps(xb.d));
        total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), scale, total);
    }

    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_8rows_q8_0(blocks: &[RepackedQ8_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    if nb == 0 {
        return [0.0; 8];
    }
    // SAFETY: `KernelTable` đảm bảo CPU có `avx2 + fma + f16c`, đã giới hạn theo `nb`.
    unsafe { gemv_8rows_q8_0_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_8rows_q8_0_avx2(
    blocks: *const RepackedQ8_0Block8,
    x_blocks: *const BlockQ8_0,
    nb: usize,
) -> [f32; 8] {
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);
        let mut isum = _mm256_setzero_si256();
        for k4 in 0..8 {
            let w_raw = _mm256_loadu_si256(blk.qs[k4].as_ptr() as *const __m256i);
            let xv_256 = _mm256_set1_epi32(*(xb.qs.as_ptr().add(k4 * 4) as *const i32));
            let p_lo = _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_raw)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv_256)),
            );
            let p_hi = _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w_raw)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv_256)),
            );
            let sum4 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(p_lo, p_hi));
            isum = _mm256_add_epi32(isum, sum4);
        }
        let scale = _mm256_mul_ps(_mm256_loadu_ps(blk.d_w.as_ptr()), _mm256_set1_ps(xb.d));
        total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), scale, total);
    }

    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_8rows_q4_0(blocks: &[RepackedQ4_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    if nb == 0 {
        return [0.0; 8];
    }
    // SAFETY: `KernelTable` đảm bảo CPU có `avx2 + fma + f16c`, đã giới hạn theo `nb`.
    unsafe { gemv_8rows_q4_0_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_8rows_q4_0_avx2(
    blocks: *const RepackedQ4_0Block8,
    x_blocks: *const BlockQ8_0,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let ones_u8 = _mm256_set1_epi8(1);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);
        let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let x_sum = hsum_i32_256(_mm256_madd_epi16(
            _mm256_maddubs_epi16(ones_u8, x_vec),
            ones_16,
        ));
        let bias = _mm256_set1_epi32(8 * x_sum);

        let mut acc16 = _mm256_setzero_si256();
        for k4 in 0..4 {
            let raw = _mm256_loadu_si256(blk.qs[k4].as_ptr() as *const __m256i);
            let w0 = _mm256_and_si256(raw, mask_0f);
            let w1 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
            let x0 = _mm256_set1_epi32(*(xb.qs.as_ptr().add(k4 * 4) as *const i32));
            let x1 = _mm256_set1_epi32(*(xb.qs.as_ptr().add(16 + k4 * 4) as *const i32));
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(w0, x0));
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(w1, x1));
        }
        let isum = _mm256_sub_epi32(_mm256_madd_epi16(acc16, ones_16), bias);
        let scale = _mm256_mul_ps(_mm256_loadu_ps(blk.d_w.as_ptr()), _mm256_set1_ps(xb.d));
        total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), scale, total);
    }

    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), total);
    out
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
    if nb == 0 || b == 0 || valid_rows == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        valid_rows <= 8
            && tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst_8xb.len() >= valid_rows * b
    );
    // SAFETY: đã kiểm tra đầy đủ biên slice và `KernelTable` đảm bảo `avx2 + fma + f16c`.
    unsafe {
        gemm_tile8_q4k_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            valid_rows,
            dst_8xb.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile8_q4k_avx2(
    w_ptr: *const RepackedQ4KBlock8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let ones = _mm256_set1_epi16(1);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);

    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut facc_lo = [_mm256_setzero_ps(); 8];
        let mut facc_hi = [_mm256_setzero_ps(); 8];

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
            let d_ptr = panel_d.add((p * nb + blk_i) * 16);
            let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

            let mut pos_lo = [_mm256_setzero_si256(); 8];
            let mut pos_hi = [_mm256_setzero_si256(); 8];

            for c in 0..4 {
                let mut d0_lo = [_mm256_setzero_si256(); 8];
                let mut d0_hi = [_mm256_setzero_si256(); 8];
                let mut d1_lo = [_mm256_setzero_si256(); 8];
                let mut d1_hi = [_mm256_setzero_si256(); 8];

                for k4 in 0..8 {
                    let xp0 = p_ptr.add((c * 16 + k4) * 16);
                    let x0_lo = _mm256_loadu_si256(xp0 as *const __m256i);
                    let x0_hi = _mm256_loadu_si256(xp0.add(8) as *const __m256i);
                    let xp1 = p_ptr.add((c * 16 + 8 + k4) * 16);
                    let x1_lo = _mm256_loadu_si256(xp1 as *const __m256i);
                    let x1_hi = _mm256_loadu_si256(xp1.add(8) as *const __m256i);
                    let raw = _mm256_loadu_si256(blk.qs[c][k4].as_ptr() as *const __m256i);
                    let w0_v = _mm256_and_si256(raw, mask_0f);
                    let w1_v = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
                    let mut w0_arr = [0i32; 8];
                    let mut w1_arr = [0i32; 8];
                    _mm256_storeu_si256(w0_arr.as_mut_ptr() as *mut __m256i, w0_v);
                    _mm256_storeu_si256(w1_arr.as_mut_ptr() as *mut __m256i, w1_v);
                    for r in 0..valid_rows {
                        let w0 = _mm256_set1_epi32(w0_arr[r]);
                        let w1 = _mm256_set1_epi32(w1_arr[r]);
                        d0_lo[r] = _mm256_add_epi16(d0_lo[r], _mm256_maddubs_epi16(w0, x0_lo));
                        d0_hi[r] = _mm256_add_epi16(d0_hi[r], _mm256_maddubs_epi16(w0, x0_hi));
                        d1_lo[r] = _mm256_add_epi16(d1_lo[r], _mm256_maddubs_epi16(w1, x1_lo));
                        d1_hi[r] = _mm256_add_epi16(d1_hi[r], _mm256_maddubs_epi16(w1, x1_hi));
                    }
                }
                for r in 0..valid_rows {
                    let sc0 = _mm256_set1_epi32(blk.sc[2 * c][r] as i32);
                    let sc1 = _mm256_set1_epi32(blk.sc[2 * c + 1][r] as i32);
                    pos_lo[r] = _mm256_add_epi32(
                        pos_lo[r],
                        _mm256_mullo_epi32(_mm256_madd_epi16(d0_lo[r], ones), sc0),
                    );
                    pos_hi[r] = _mm256_add_epi32(
                        pos_hi[r],
                        _mm256_mullo_epi32(_mm256_madd_epi16(d0_hi[r], ones), sc0),
                    );
                    pos_lo[r] = _mm256_add_epi32(
                        pos_lo[r],
                        _mm256_mullo_epi32(_mm256_madd_epi16(d1_lo[r], ones), sc1),
                    );
                    pos_hi[r] = _mm256_add_epi32(
                        pos_hi[r],
                        _mm256_mullo_epi32(_mm256_madd_epi16(d1_hi[r], ones), sc1),
                    );
                }
            }

            let mut bp_lo = [_mm256_setzero_si256(); 8];
            let mut bp_hi = [_mm256_setzero_si256(); 8];
            for j in 0..8 {
                let p0_lo = _mm256_loadu_si256(b_ptr.add(2 * j * 16) as *const __m256i);
                let p1_lo = _mm256_loadu_si256(b_ptr.add((2 * j + 1) * 16) as *const __m256i);
                bp_lo[j] = _mm256_add_epi32(p0_lo, p1_lo);
                let p0_hi = _mm256_loadu_si256(b_ptr.add(2 * j * 16 + 8) as *const __m256i);
                let p1_hi = _mm256_loadu_si256(b_ptr.add((2 * j + 1) * 16 + 8) as *const __m256i);
                bp_hi[j] = _mm256_add_epi32(p0_hi, p1_hi);
            }

            let xd_lo = _mm256_loadu_ps(d_ptr);
            let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
            for r in 0..valid_rows {
                let mut msum_lo = _mm256_setzero_si256();
                let mut msum_hi = _mm256_setzero_si256();
                for j in 0..8 {
                    let mv = _mm256_set1_epi32(blk.mins[j][r] as i32);
                    msum_lo = _mm256_add_epi32(msum_lo, _mm256_mullo_epi32(mv, bp_lo[j]));
                    msum_hi = _mm256_add_epi32(msum_hi, _mm256_mullo_epi32(mv, bp_hi[j]));
                }
                let d_w = _mm256_set1_ps(f16_bits_to_f32_f16c(blk.dm_f16[r][0]));
                let dmin_w = _mm256_set1_ps(f16_bits_to_f32_f16c(blk.dm_f16[r][1]));
                let term_lo = _mm256_fmsub_ps(
                    d_w,
                    _mm256_cvtepi32_ps(pos_lo[r]),
                    _mm256_mul_ps(dmin_w, _mm256_cvtepi32_ps(msum_lo)),
                );
                let term_hi = _mm256_fmsub_ps(
                    d_w,
                    _mm256_cvtepi32_ps(pos_hi[r]),
                    _mm256_mul_ps(dmin_w, _mm256_cvtepi32_ps(msum_hi)),
                );
                facc_lo[r] = _mm256_fmadd_ps(xd_lo, term_lo, facc_lo[r]);
                facc_hi[r] = _mm256_fmadd_ps(xd_hi, term_hi, facc_hi[r]);
            }
        }
        store_acc_8x16_256(&facc_lo, &facc_hi, dst, b, t0, rem, valid_rows);
    }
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
    if nb == 0 || b == 0 || valid_rows == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        valid_rows <= 8
            && tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst_8xb.len() >= valid_rows * b
    );
    // SAFETY: đã kiểm tra đầy đủ biên slice và `KernelTable` đảm bảo `avx2 + fma + f16c`.
    unsafe {
        gemm_tile8_q6k_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            valid_rows,
            dst_8xb.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile8_q6k_avx2(
    w_ptr: *const RepackedQ6KBlock8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let ones = _mm256_set1_epi16(1);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let n_panels = b.div_ceil(16);

    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut facc_lo = [_mm256_setzero_ps(); 8];
        let mut facc_hi = [_mm256_setzero_ps(); 8];

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
            let d_ptr = panel_d.add((p * nb + blk_i) * 16);
            let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

            let mut sum_pos_lo = [_mm256_setzero_si256(); 8];
            let mut sum_pos_hi = [_mm256_setzero_si256(); 8];

            for n_idx in 0..2 {
                let k4_off = n_idx * 32;
                let sc_off = n_idx * 8;
                for is in 0..2 {
                    let mut acc_lo = [[_mm256_setzero_si256(); 8]; 4];
                    let mut acc_hi = [[_mm256_setzero_si256(); 8]; 4];
                    for dk4 in 0..4 {
                        let k4 = is * 4 + dk4;
                        let ql_lo =
                            _mm256_loadu_si256(blk.ql[n_idx][0][k4].as_ptr() as *const __m256i);
                        let ql_hi =
                            _mm256_loadu_si256(blk.ql[n_idx][1][k4].as_ptr() as *const __m256i);
                        let qh_v = _mm256_loadu_si256(blk.qh[n_idx][k4].as_ptr() as *const __m256i);

                        let u_vecs = [
                            _mm256_or_si256(
                                _mm256_and_si256(ql_lo, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh_v), mask_30),
                            ),
                            _mm256_or_si256(
                                _mm256_and_si256(ql_hi, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh_v), mask_30),
                            ),
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask_0f),
                                _mm256_and_si256(qh_v, mask_30),
                            ),
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask_0f),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_30),
                            ),
                        ];
                        for (s, &u_v) in u_vecs.iter().enumerate() {
                            let xp = p_ptr.add((k4_off + s * 8 + k4) * 16);
                            let x_lo = _mm256_loadu_si256(xp as *const __m256i);
                            let x_hi = _mm256_loadu_si256(xp.add(8) as *const __m256i);
                            let mut w_arr = [0i32; 8];
                            _mm256_storeu_si256(w_arr.as_mut_ptr() as *mut __m256i, u_v);
                            for r in 0..valid_rows {
                                let w_r = _mm256_set1_epi32(w_arr[r]);
                                acc_lo[s][r] = _mm256_add_epi32(
                                    acc_lo[s][r],
                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_r, x_lo), ones),
                                );
                                acc_hi[s][r] = _mm256_add_epi32(
                                    acc_hi[s][r],
                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_r, x_hi), ones),
                                );
                            }
                        }
                    }
                    for s in 0..4 {
                        let sb = sc_off + is + 2 * s;
                        let bsum_lo = _mm256_slli_epi32::<5>(_mm256_loadu_si256(
                            b_ptr.add(sb * 16) as *const __m256i,
                        ));
                        let bsum_hi = _mm256_slli_epi32::<5>(_mm256_loadu_si256(
                            b_ptr.add(sb * 16 + 8) as *const __m256i,
                        ));
                        for r in 0..valid_rows {
                            let sc_r = _mm256_set1_epi32(blk.sc[sb][r] as i32);
                            let d_lo = _mm256_sub_epi32(acc_lo[s][r], bsum_lo);
                            let d_hi = _mm256_sub_epi32(acc_hi[s][r], bsum_hi);
                            sum_pos_lo[r] =
                                _mm256_add_epi32(sum_pos_lo[r], _mm256_mullo_epi32(d_lo, sc_r));
                            sum_pos_hi[r] =
                                _mm256_add_epi32(sum_pos_hi[r], _mm256_mullo_epi32(d_hi, sc_r));
                        }
                    }
                }
            }
            let xd_lo = _mm256_loadu_ps(d_ptr);
            let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
            for r in 0..valid_rows {
                let dw = _mm256_set1_ps(blk.d_w[r]);
                facc_lo[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(dw, xd_lo),
                    _mm256_cvtepi32_ps(sum_pos_lo[r]),
                    facc_lo[r],
                );
                facc_hi[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(dw, xd_hi),
                    _mm256_cvtepi32_ps(sum_pos_hi[r]),
                    facc_hi[r],
                );
            }
        }
        store_acc_8x16_256(&facc_lo, &facc_hi, dst, b, t0, rem, valid_rows);
    }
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
    if nb == 0 || b == 0 || valid_rows == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        valid_rows <= 8
            && tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst_8xb.len() >= valid_rows * b
    );
    // SAFETY: đã kiểm tra đầy đủ biên slice và `KernelTable` đảm bảo `avx2 + fma + f16c`.
    unsafe {
        gemm_tile8_q8_0_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            valid_rows,
            dst_8xb.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile8_q8_0_avx2(
    w_ptr: *const RepackedQ8_0Block8,
    panel_i32: *const i32,
    panel_d: *const f32,
    _panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let n_panels = b.div_ceil(16);

    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut facc_lo = [_mm256_setzero_ps(); 8];
        let mut facc_hi = [_mm256_setzero_ps(); 8];

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
            let d_ptr = panel_d.add((p * nb + blk_i) * 16);

            let mut isum_lo = [_mm256_setzero_si256(); 8];
            let mut isum_hi = [_mm256_setzero_si256(); 8];
            for k4 in 0..8 {
                let xp = p_ptr.add(k4 * 16);
                let x_lo = _mm256_loadu_si256(xp as *const __m256i);
                let x_hi = _mm256_loadu_si256(xp.add(8) as *const __m256i);
                let x0_a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x_lo));
                let x0_b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(x_lo));
                let x1_a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x_hi));
                let x1_b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(x_hi));
                let mut w_arr = [0i32; 8];
                _mm256_storeu_si256(
                    w_arr.as_mut_ptr() as *mut __m256i,
                    _mm256_loadu_si256(blk.qs[k4].as_ptr() as *const __m256i),
                );
                for r in 0..valid_rows {
                    let w16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(w_arr[r]));
                    let m0 = _mm256_madd_epi16(w16, x0_a);
                    let m1 = _mm256_madd_epi16(w16, x0_b);
                    let m2 = _mm256_madd_epi16(w16, x1_a);
                    let m3 = _mm256_madd_epi16(w16, x1_b);
                    let s_lo = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(m0, m1));
                    let s_hi = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(m2, m3));
                    isum_lo[r] = _mm256_add_epi32(isum_lo[r], s_lo);
                    isum_hi[r] = _mm256_add_epi32(isum_hi[r], s_hi);
                }
            }
            let xd_lo = _mm256_loadu_ps(d_ptr);
            let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
            for r in 0..valid_rows {
                let d_w = _mm256_set1_ps(blk.d_w[r]);
                facc_lo[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(d_w, xd_lo),
                    _mm256_cvtepi32_ps(isum_lo[r]),
                    facc_lo[r],
                );
                facc_hi[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(d_w, xd_hi),
                    _mm256_cvtepi32_ps(isum_hi[r]),
                    facc_hi[r],
                );
            }
        }
        store_acc_8x16_256(&facc_lo, &facc_hi, dst, b, t0, rem, valid_rows);
    }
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
    if nb == 0 || b == 0 || valid_rows == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        valid_rows <= 8
            && tile_blocks.len() >= nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst_8xb.len() >= valid_rows * b
    );
    // SAFETY: đã kiểm tra đầy đủ biên slice và `KernelTable` đảm bảo `avx2 + fma + f16c`.
    unsafe {
        gemm_tile8_q4_0_avx2(
            tile_blocks.as_ptr(),
            panel_i32.as_ptr(),
            panel_d.as_ptr(),
            panel_bsum.as_ptr(),
            nb,
            b,
            valid_rows,
            dst_8xb.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile8_q4_0_avx2(
    w_ptr: *const RepackedQ4_0Block8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let ones = _mm256_set1_epi16(1);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);

    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut facc_lo = [_mm256_setzero_ps(); 8];
        let mut facc_hi = [_mm256_setzero_ps(); 8];

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
            let d_ptr = panel_d.add((p * nb + blk_i) * 16);
            let b_ptr = panel_bsum.add((p * nb + blk_i) * 16);

            let mut acc_lo = [_mm256_setzero_si256(); 8];
            let mut acc_hi = [_mm256_setzero_si256(); 8];
            for k4 in 0..4 {
                let xp0 = p_ptr.add(k4 * 16);
                let x0_lo = _mm256_loadu_si256(xp0 as *const __m256i);
                let x0_hi = _mm256_loadu_si256(xp0.add(8) as *const __m256i);
                let xp1 = p_ptr.add((4 + k4) * 16);
                let x1_lo = _mm256_loadu_si256(xp1 as *const __m256i);
                let x1_hi = _mm256_loadu_si256(xp1.add(8) as *const __m256i);
                let raw = _mm256_loadu_si256(blk.qs[k4].as_ptr() as *const __m256i);
                let w0_v = _mm256_and_si256(raw, mask_0f);
                let w1_v = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
                let mut w0_arr = [0i32; 8];
                let mut w1_arr = [0i32; 8];
                _mm256_storeu_si256(w0_arr.as_mut_ptr() as *mut __m256i, w0_v);
                _mm256_storeu_si256(w1_arr.as_mut_ptr() as *mut __m256i, w1_v);
                for r in 0..valid_rows {
                    let w0 = _mm256_set1_epi32(w0_arr[r]);
                    let w1 = _mm256_set1_epi32(w1_arr[r]);
                    acc_lo[r] = _mm256_add_epi16(acc_lo[r], _mm256_maddubs_epi16(w0, x0_lo));
                    acc_lo[r] = _mm256_add_epi16(acc_lo[r], _mm256_maddubs_epi16(w1, x1_lo));
                    acc_hi[r] = _mm256_add_epi16(acc_hi[r], _mm256_maddubs_epi16(w0, x0_hi));
                    acc_hi[r] = _mm256_add_epi16(acc_hi[r], _mm256_maddubs_epi16(w1, x1_hi));
                }
            }
            let bias_lo = _mm256_slli_epi32::<3>(_mm256_loadu_si256(b_ptr as *const __m256i));
            let bias_hi =
                _mm256_slli_epi32::<3>(_mm256_loadu_si256(b_ptr.add(8) as *const __m256i));
            let xd_lo = _mm256_loadu_ps(d_ptr);
            let xd_hi = _mm256_loadu_ps(d_ptr.add(8));
            for r in 0..valid_rows {
                let d_w = _mm256_set1_ps(blk.d_w[r]);
                let isum_lo = _mm256_sub_epi32(_mm256_madd_epi16(acc_lo[r], ones), bias_lo);
                let isum_hi = _mm256_sub_epi32(_mm256_madd_epi16(acc_hi[r], ones), bias_hi);
                facc_lo[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(d_w, xd_lo),
                    _mm256_cvtepi32_ps(isum_lo),
                    facc_lo[r],
                );
                facc_hi[r] = _mm256_fmadd_ps(
                    _mm256_mul_ps(d_w, xd_hi),
                    _mm256_cvtepi32_ps(isum_hi),
                    facc_hi[r],
                );
            }
        }
        store_acc_8x16_256(&facc_lo, &facc_hi, dst, b, t0, rem, valid_rows);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_round_clamp_127(v: __m256, id_v: __m256) -> (__m256i, bool) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let neg127 = _mm256_set1_ps(-127.0);
    let pos127 = _mm256_set1_ps(127.0);

    let scaled = _mm256_mul_ps(v, id_v);
    let ax = _mm256_and_ps(scaled, abs_mask);
    let t = _mm256_round_ps::<0x0B>(ax);
    let frac = _mm256_sub_ps(ax, t);
    let up = _mm256_cmp_ps::<_CMP_GE_OQ>(frac, half);
    let mag = _mm256_blendv_ps(t, _mm256_add_ps(t, one), up);
    let signed = _mm256_or_ps(mag, _mm256_and_ps(scaled, sign_mask));
    let clamped = _mm256_min_ps(_mm256_max_ps(signed, neg127), pos127);
    let qi32 = _mm256_cvttps_epi32(clamped);
    let nan = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v, v)) != 0;
    (qi32, nan)
}

pub fn quantize_block_q8_k(src: &[f32; 256]) -> BlockQ8_K {
    // SAFETY: `ops/simd/mod.rs` chỉ gọi hàm này khi CPU hỗ trợ `avx2 + fma` và `src` có đúng 256 phần tử.
    unsafe { quantize_block_q8_k_avx2(src) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_block_q8_k_avx2(src: &[f32; 256]) -> BlockQ8_K {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ptr = src.as_ptr();
    let mut m0 = _mm256_setzero_ps();
    let mut m1 = _mm256_setzero_ps();
    let mut has_nan = false;
    let mut i = 0usize;
    while i < 256 {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0)) != 0
            || _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1)) != 0
        {
            has_nan = true;
            break;
        }
        m0 = _mm256_max_ps(m0, _mm256_and_ps(v0, abs_mask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(v1, abs_mask));
        i += 16;
    }
    let m = _mm256_max_ps(m0, m1);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    let amax = _mm_cvtss_f32(m32);
    if has_nan || !amax.is_finite() {
        return crate::ops::simd::scalar::quantize_block_q8_k(src);
    }
    if amax == 0.0 {
        return BlockQ8_K::default();
    }

    let d = amax / 127.0;
    let id = 1.0 / d;
    let id_v = _mm256_set1_ps(id);
    let mut qs = [0i8; 256];
    let mut bsums = [0i16; 16];
    for (j, bsum_slot) in bsums.iter_mut().enumerate() {
        let v0 = _mm256_loadu_ps(ptr.add(j * 16));
        let v1 = _mm256_loadu_ps(ptr.add(j * 16 + 8));
        let (q0, _) = avx2_round_clamp_127(v0, id_v);
        let (q1, _) = avx2_round_clamp_127(v1, id_v);
        let p0 = _mm_packs_epi32(
            _mm256_castsi256_si128(q0),
            _mm256_extracti128_si256::<1>(q0),
        );
        let p1 = _mm_packs_epi32(
            _mm256_castsi256_si128(q1),
            _mm256_extracti128_si256::<1>(q1),
        );
        let p8 = _mm_packs_epi16(p0, p1);
        _mm_storeu_si128(qs.as_mut_ptr().add(j * 16) as *mut __m128i, p8);
        *bsum_slot = hsum_i32_256(_mm256_add_epi32(q0, q1)) as i16;
    }
    BlockQ8_K { qs, bsums, d }
}

pub fn quantize_block_q8_0(src: &[f32; 32]) -> BlockQ8_0 {
    // SAFETY: `ops/simd/mod.rs` chỉ gọi hàm này khi CPU hỗ trợ `avx2 + fma` và `src` có đúng 32 phần tử.
    unsafe { quantize_block_q8_0_avx2(src) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_block_q8_0_avx2(src: &[f32; 32]) -> BlockQ8_0 {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ptr = src.as_ptr();
    let v0 = _mm256_loadu_ps(ptr);
    let v1 = _mm256_loadu_ps(ptr.add(8));
    let v2 = _mm256_loadu_ps(ptr.add(16));
    let v3 = _mm256_loadu_ps(ptr.add(24));
    let s01 = _mm256_sub_ps(v0, v1);
    let s23 = _mm256_sub_ps(v2, v3);
    if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(s01, s23)) != 0 {
        return crate::ops::simd::scalar::quantize_block_q8_0(src);
    }
    let m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
    let m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
    let m = _mm256_max_ps(m0, m1);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    let amax = _mm_cvtss_f32(m32);
    if !amax.is_finite() {
        return crate::ops::simd::scalar::quantize_block_q8_0(src);
    }
    if amax == 0.0 {
        return BlockQ8_0 {
            qs: [0; 32],
            d: 0.0,
        };
    }

    let d = amax / 127.0;
    let id_v = _mm256_set1_ps(1.0 / d);
    let (q0, _) = avx2_round_clamp_127(v0, id_v);
    let (q1, _) = avx2_round_clamp_127(v1, id_v);
    let (q2, _) = avx2_round_clamp_127(v2, id_v);
    let (q3, _) = avx2_round_clamp_127(v3, id_v);

    let mut qs = [0i8; 32];
    let p0 = _mm_packs_epi32(
        _mm256_castsi256_si128(q0),
        _mm256_extracti128_si256::<1>(q0),
    );
    let p1 = _mm_packs_epi32(
        _mm256_castsi256_si128(q1),
        _mm256_extracti128_si256::<1>(q1),
    );
    let p2 = _mm_packs_epi32(
        _mm256_castsi256_si128(q2),
        _mm256_extracti128_si256::<1>(q2),
    );
    let p3 = _mm_packs_epi32(
        _mm256_castsi256_si128(q3),
        _mm256_extracti128_si256::<1>(q3),
    );
    _mm_storeu_si128(qs.as_mut_ptr() as *mut __m128i, _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(
        qs.as_mut_ptr().add(16) as *mut __m128i,
        _mm_packs_epi16(p2, p3),
    );
    BlockQ8_0 { qs, d }
}

pub fn rmsnorm_scale_slice(x: &[f32], w: &[f32], inv: f64, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    // SAFETY: `ops/simd/mod.rs` đảm bảo CPU hỗ trợ `avx2 + fma` và `n` bị chặn bởi 3 slice.
    unsafe { rmsnorm_scale_slice_avx2(x.as_ptr(), w.as_ptr(), inv, out.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_scale_slice_avx2(
    x: *const f32,
    w: *const f32,
    inv: f64,
    out: *mut f32,
    n: usize,
) {
    let vinv = _mm256_set1_pd(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        let x0 = _mm256_cvtps_pd(_mm_loadu_ps(x.add(i)));
        let x1 = _mm256_cvtps_pd(_mm_loadu_ps(x.add(i + 4)));
        let n0 = _mm256_cvtpd_ps(_mm256_mul_pd(x0, vinv));
        let n1 = _mm256_cvtpd_ps(_mm256_mul_pd(x1, vinv));
        let n256 = _mm256_set_m128(n1, n0);
        let w256 = _mm256_loadu_ps(w.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(n256, w256));
        i += 8;
    }
    while i < n {
        *out.add(i) = (*x.add(i) as f64 * inv) as f32 * *w.add(i);
        i += 1;
    }
}

pub fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    // SAFETY: `ops/simd/mod.rs` đảm bảo CPU hỗ trợ `avx2 + fma` và `n` bị chặn bởi 3 slice.
    unsafe { swiglu_slice_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_neg_half4_avx2(g4: __m128) -> __m128 {
    let gd = _mm256_cvtps_pd(g4);
    let ud = _mm256_min_pd(
        _mm256_max_pd(
            _mm256_sub_pd(_mm256_setzero_pd(), gd),
            _mm256_set1_pd(-105.0),
        ),
        _mm256_set1_pd(105.0),
    );
    let nd = _mm256_round_pd::<0x08>(_mm256_mul_pd(ud, _mm256_set1_pd(core::f64::consts::LOG2_E)));
    let ln2_hi_val = f64::from_bits(0x3fe6_2e42_fefa_0000);
    let ln2_lo_val = core::f64::consts::LN_2 - ln2_hi_val;
    let r = _mm256_fnmadd_pd(
        nd,
        _mm256_set1_pd(ln2_lo_val),
        _mm256_fnmadd_pd(nd, _mm256_set1_pd(ln2_hi_val), ud),
    );
    let one_d = _mm256_set1_pd(1.0);
    let mut p = _mm256_fmadd_pd(
        _mm256_set1_pd(1.0 / 362_880.0),
        r,
        _mm256_set1_pd(1.0 / 40_320.0),
    );
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5_040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, one_d);
    p = _mm256_fmadd_pd(p, r, one_d);
    let ni32 = _mm256_cvtpd_epi32(nd);
    let ni64 = _mm256_cvtepi32_epi64(ni32);
    let exp2n = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
        ni64,
        _mm256_set1_epi64x(1023),
    )));
    _mm256_cvtpd_ps(_mm256_mul_pd(p, exp2n))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_slice_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    let one = _mm256_set1_ps(1.0);

    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.add(i));
        let u_val = _mm256_loadu_ps(up.add(i));
        let chk = _mm256_sub_ps(_mm256_sub_ps(g, g), _mm256_sub_ps(u_val, u_val));
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(chk, chk)) != 0 {
            for k in 0..8 {
                let gk = *gate.add(i + k);
                *out.add(i + k) = (gk / (1.0 + (-gk).exp())) * *up.add(i + k);
            }
            i += 8;
            continue;
        }
        let exp_lo = exp_neg_half4_avx2(_mm256_castps256_ps128(g));
        let exp_hi = exp_neg_half4_avx2(_mm256_extractf128_ps::<1>(g));
        let exp_u = _mm256_set_m128(exp_hi, exp_lo);
        let silu_g = _mm256_div_ps(g, _mm256_add_ps(one, exp_u));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(silu_g, u_val));
        i += 8;
    }
    while i < n {
        let gk = *gate.add(i);
        *out.add(i) = (gk / (1.0 + (-gk).exp())) * *up.add(i);
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_mtile4_loop<B>(
    blocks: &[B],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: &mut [f32],
    gemm: crate::ops::simd::GemmTile4Fn<B>,
) {
    let stride = 4 * b;
    for t in 0..n_tiles {
        gemm(
            &blocks[t * nb..(t + 1) * nb],
            panel_i32,
            panel_d,
            panel_bsum,
            nb,
            b,
            &mut dst[t * stride..(t + 1) * stride],
        );
    }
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
    gemm_mtile4_loop(
        blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        n_tiles,
        dst,
        gemm_tile4_q4k,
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
    gemm_mtile4_loop(
        blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        n_tiles,
        dst,
        gemm_tile4_q6k,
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
    gemm_mtile4_loop(
        blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        n_tiles,
        dst,
        gemm_tile4_q8_0,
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
    gemm_mtile4_loop(
        blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        n_tiles,
        dst,
        gemm_tile4_q4_0,
    );
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_q5_0_u8(qs_ptr: *const u8, qh: u32) -> __m256i {
    let mask_0f = _mm_set1_epi8(0x0F);
    let bit_pos = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf);
    let masked = _mm256_and_si256(qh_bytes, bit_pos);
    let hi_bit = _mm256_and_si256(_mm256_cmpeq_epi8(masked, bit_pos), _mm256_set1_epi8(0x10));
    let raw = _mm_loadu_si128(qs_ptr as *const __m128i);
    let nibs = _mm256_set_m128i(
        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f),
        _mm_and_si128(raw, mask_0f),
    );
    _mm256_or_si256(nibs, hi_bit)
}

pub fn dot_q5_0_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / Q5_0_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ chọn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { dot_q5_0_q8_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q5_0_q8_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let const_16 = _mm256_set1_epi8(16);
    let ones = _mm256_set1_epi16(1);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q5_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_bits = u16::from_le_bytes([*wb, *wb.add(1)]);
        let d_w = half::f16::from_bits(d_bits).to_f32();
        let qh = u32::from_le_bytes([*wb.add(2), *wb.add(3), *wb.add(4), *wb.add(5)]);
        let wu8 = unpack_q5_0_u8(wb.add(6), qh);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let dot = hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(wu8, xv), ones));
        let bias = hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(const_16, xv), ones));
        sum += ((dot - bias) as f32) * (d_w * xb.d);
    }
    sum
}

pub fn dot_q5_0_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    [
        dot_q5_0_q8(w_bytes, cols[0]),
        dot_q5_0_q8(w_bytes, cols[1]),
        dot_q5_0_q8(w_bytes, cols[2]),
        dot_q5_0_q8(w_bytes, cols[3]),
    ]
}

pub fn gemv_4rows_q5_0(blocks: &[RepackedQ5_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ chọn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_q5_0_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_q5_0_avx2(
    w_ptr: *const RepackedQ5_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let const_16 = _mm256_set1_epi8(16);
    let ones = _mm256_set1_epi16(1);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let bias = hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(const_16, xv), ones));
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let wu8 = unpack_q5_0_u8(blk.qs[r].as_ptr(), blk.qh[r]);
            *p_r = _mm256_madd_epi16(_mm256_maddubs_epi16(wu8, xv), ones);
        }
        let isum = _mm_sub_epi32(hsum4_i32_256(p), _mm_set1_epi32(bias));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub use crate::ops::simd::scalar::{
    gemm_mtile4_iq4_nl, gemm_mtile4_q5_0, gemm_tile4_iq4_nl, gemm_tile4_q5_0, gemm_tile8_iq4_nl,
    gemm_tile8_q5_0, gemv_8rows_iq4_nl, gemv_8rows_q5_0,
};

/// Tích vô hướng `IQ4_NL` × `Q8_0` trên AVX2 dùng signed `cvtepi8_epi16 + madd_epi16`
/// (tránh bão hoà `i16` của `maddubs_epi16` khi `lut + 128` lên tới `241`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_nl_block_avx2(
    qs_ptr: *const u8,
    xv_lo: __m128i,
    xv_hi: __m128i,
    lut: __m128i,
) -> i32 {
    let raw = _mm_loadu_si128(qs_ptr as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let w_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_0f));
    let w_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f));
    let p_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_lo), _mm256_cvtepi8_epi16(xv_lo));
    let p_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_hi), _mm256_cvtepi8_epi16(xv_hi));
    hsum_i32_256(_mm256_add_epi32(p_lo, p_hi))
}

pub fn dot_iq4_nl_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let nb = (w_bytes.len() / IQ4_NL_BLOCK_BYTES).min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ chọn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { dot_iq4_nl_q8_avx2(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq4_nl_q8_avx2(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let xv_lo = _mm_loadu_si128(xb.qs.as_ptr() as *const __m128i);
        let xv_hi = _mm_loadu_si128(xb.qs.as_ptr().add(16) as *const __m128i);
        let isum = dot_iq4_nl_block_avx2(wb.add(2), xv_lo, xv_hi, lut);
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

pub fn dot_iq4_nl_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    [
        dot_iq4_nl_q8(w_bytes, cols[0]),
        dot_iq4_nl_q8(w_bytes, cols[1]),
        dot_iq4_nl_q8(w_bytes, cols[2]),
        dot_iq4_nl_q8(w_bytes, cols[3]),
    ]
}

pub fn gemv_4rows_iq4_nl(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    // SAFETY: `KernelTable` chỉ chọn hàm này khi CPU có `avx2 + fma + f16c`; `nb` bị chặn bởi slice.
    unsafe { gemv_4rows_iq4_nl_avx2(blocks.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_4rows_iq4_nl_avx2(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv_lo = _mm_loadu_si128(xb.qs.as_ptr() as *const __m128i);
        let xv_hi = _mm_loadu_si128(xb.qs.as_ptr().add(16) as *const __m128i);
        let mut isums = [0i32; 4];
        for (r, slot) in isums.iter_mut().enumerate() {
            *slot = dot_iq4_nl_block_avx2(blk.qs[r].as_ptr(), xv_lo, xv_hi, lut);
        }
        let iv = _mm_loadu_si128(isums.as_ptr() as *const __m128i);
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(iv), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}
