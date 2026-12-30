//! Kernel `AVX-512 (F + BW + VL + FMA + F16C + optional VNNI)` cho `x86_64` (`docs/B-v2-spec.md §9.2`).
//!
//! Mọi hàm công khai kiểm tra độ dài slice ở biên an toàn trước khi gọi hàm nội bộ
//! gắn `#[target_feature(enable = "...")]`.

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
fn min_len4<T>(cols: [&[T]; 4]) -> usize {
    cols[0]
        .len()
        .min(cols[1].len())
        .min(cols[2].len())
        .min(cols[3].len())
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_i32_512(v: __m512i) -> i32 {
    _mm512_reduce_add_epi32(v)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_f32_512(v: __m512) -> f32 {
    _mm512_reduce_add_ps(v)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_256(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
    _mm_cvtsi128_si32(s32)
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
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { dot_f32_avx512(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        let va0 = _mm512_loadu_ps(a.add(i));
        let vb0 = _mm512_loadu_ps(b.add(i));
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm512_loadu_ps(a.add(i + 16));
        let vb1 = _mm512_loadu_ps(b.add(i + 16));
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
        i += 32;
    }

    let mut acc = _mm512_add_ps(acc0, acc1);
    if i + 16 <= n {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }

    let mut sum = hsum_f32_512(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

pub fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = (w_bytes.len() / 4).min(x.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`;
    // `w_bytes` có ít nhất `n * 4` byte và `x` có ít nhất `n` phần tử.
    unsafe { dot_f32_bytes_avx512(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_f32_bytes_avx512(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        let vw0 = _mm512_loadu_ps(w_ptr.add(i * 4) as *const f32);
        let vx0 = _mm512_loadu_ps(x_ptr.add(i));
        acc0 = _mm512_fmadd_ps(vw0, vx0, acc0);

        let vw1 = _mm512_loadu_ps(w_ptr.add((i + 16) * 4) as *const f32);
        let vx1 = _mm512_loadu_ps(x_ptr.add(i + 16));
        acc1 = _mm512_fmadd_ps(vw1, vx1, acc1);
        i += 32;
    }

    let mut acc = _mm512_add_ps(acc0, acc1);
    if i + 16 <= n {
        let vw = _mm512_loadu_ps(w_ptr.add(i * 4) as *const f32);
        let vx = _mm512_loadu_ps(x_ptr.add(i));
        acc = _mm512_fmadd_ps(vw, vx, acc);
        i += 16;
    }

    let mut sum = hsum_f32_512(acc);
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
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`;
    // `w_bytes` có ít nhất `n * 2` byte và `x` có ít nhất `n` phần tử.
    unsafe { dot_f16_avx512(w_bytes.as_ptr(), x.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma,f16c")]
unsafe fn dot_f16_avx512(w_ptr: *const u8, x_ptr: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        let h0 = _mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i);
        let vw0 = _mm512_cvtph_ps(h0);
        let vx0 = _mm512_loadu_ps(x_ptr.add(i));
        acc0 = _mm512_fmadd_ps(vw0, vx0, acc0);

        let h1 = _mm256_loadu_si256(w_ptr.add((i + 16) * 2) as *const __m256i);
        let vw1 = _mm512_cvtph_ps(h1);
        let vx1 = _mm512_loadu_ps(x_ptr.add(i + 16));
        acc1 = _mm512_fmadd_ps(vw1, vx1, acc1);
        i += 32;
    }

    let mut acc = _mm512_add_ps(acc0, acc1);
    if i + 16 <= n {
        let h = _mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i);
        let vw = _mm512_cvtph_ps(h);
        let vx = _mm512_loadu_ps(x_ptr.add(i));
        acc = _mm512_fmadd_ps(vw, vx, acc);
        i += 16;
    }

    let mut sum = hsum_f32_512(acc);
    while i < n {
        let p = w_ptr.add(i * 2);
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        sum += f16_bits_to_f32_f16c(bits) * *x_ptr.add(i);
        i += 1;
    }
    sum
}

pub fn dot_q8_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / Q8_0_BLOCK_BYTES).min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q8_q8_vnni256(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::dot_q8_q8(w_bytes, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q8_q8_vnni256(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        let wb0 = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let xb0 = &*x_ptr.add(b);
        let d0 = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb0, *wb0.add(1)])) * xb0.d;
        let w0 = _mm256_loadu_si256(wb0.add(2) as *const __m256i);
        let x0 = _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i);
        let p0 = _mm256_dpbusd_epi32(
            _mm256_setzero_si256(),
            _mm256_sign_epi8(w0, w0),
            _mm256_sign_epi8(x0, w0),
        );
        sum0 += (hsum_i32_256(p0) as f32) * d0;

        let wb1 = w_ptr.add((b + 1) * Q8_0_BLOCK_BYTES);
        let xb1 = &*x_ptr.add(b + 1);
        let d1 = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb1, *wb1.add(1)])) * xb1.d;
        let w1 = _mm256_loadu_si256(wb1.add(2) as *const __m256i);
        let x1 = _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i);
        let p1 = _mm256_dpbusd_epi32(
            _mm256_setzero_si256(),
            _mm256_sign_epi8(w1, w1),
            _mm256_sign_epi8(x1, w1),
        );
        sum1 += (hsum_i32_256(p1) as f32) * d1;
        b += 2;
    }

    if b < nb {
        let wb = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)])) * xb.d;
        let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let x = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let p = _mm256_dpbusd_epi32(
            _mm256_setzero_si256(),
            _mm256_sign_epi8(w, w),
            _mm256_sign_epi8(x, w),
        );
        sum0 += (hsum_i32_256(p) as f32) * d;
    }
    sum0 + sum1
}

pub fn dot_q4_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / Q4_0_BLOCK_BYTES).min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q4_q8_vnni256(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::dot_q4_q8(w_bytes, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q4_q8_vnni256(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= nb {
        let wb0 = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let xb0 = &*x_ptr.add(b);
        let d0 = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb0, *wb0.add(1)])) * xb0.d;
        let raw0 = _mm_loadu_si128(wb0.add(2) as *const __m128i);
        let wu0 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(raw0), mask_0f),
            _mm_and_si128(raw0, mask_0f),
        );
        let x0 = _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i);
        let p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0, x0);
        let b0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), const_8, x0);
        sum0 += (hsum_i32_256(_mm256_sub_epi32(p0, b0)) as f32) * d0;

        let wb1 = w_ptr.add((b + 1) * Q4_0_BLOCK_BYTES);
        let xb1 = &*x_ptr.add(b + 1);
        let d1 = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb1, *wb1.add(1)])) * xb1.d;
        let raw1 = _mm_loadu_si128(wb1.add(2) as *const __m128i);
        let wu1 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(raw1), mask_0f),
            _mm_and_si128(raw1, mask_0f),
        );
        let x1 = _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i);
        let p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu1, x1);
        let b1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), const_8, x1);
        sum1 += (hsum_i32_256(_mm256_sub_epi32(p1, b1)) as f32) * d1;
        b += 2;
    }

    if b < nb {
        let wb = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)])) * xb.d;
        let raw = _mm_loadu_si128(wb.add(2) as *const __m128i);
        let wu = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f),
            _mm_and_si128(raw, mask_0f),
        );
        let x = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, x);
        let bias = _mm256_dpbusd_epi32(_mm256_setzero_si256(), const_8, x);
        sum0 += (hsum_i32_256(_mm256_sub_epi32(p, bias)) as f32) * d;
    }
    sum0 + sum1
}

pub fn dot_q4_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q4_K_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
        // và đã kiểm thêm `avx512vnni`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q4_k_q8_k_vnni512(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { dot_q4_k_q8_k_avx512(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q4_k_q8_k_vnni512(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm512_set1_epi8(0x0F);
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
            sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
        }

        let mut acc = _mm512_setzero_si512();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let q_both =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(raw), _mm256_srli_epi16::<4>(raw));
            let wu8 = _mm512_and_si512(q_both, mask_0f);
            let x = _mm512_loadu_si512(xb.qs.as_ptr().add(c * 64) as *const __m512i);
            let p32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu8, x);
            let sc_vec = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * c] as i32)),
                _mm256_set1_epi32(sc[2 * c + 1] as i32),
            );
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(p32, sc_vec));
        }

        let sum_pos = hsum_i32_512(acc);
        total += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }

    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn dot_q4_k_q8_k_avx512(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm512_set1_epi8(0x0F);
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

        let mut acc = _mm512_setzero_si512();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let q_both =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(raw), _mm256_srli_epi16::<4>(raw));
            let wu8 = _mm512_and_si512(q_both, mask_0f);
            let x = _mm512_loadu_si512(xb.qs.as_ptr().add(c * 64) as *const __m512i);
            let p16 = _mm512_maddubs_epi16(wu8, x);
            let sc_vec = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi16(sc[2 * c] as i16)),
                _mm256_set1_epi16(sc[2 * c + 1] as i16),
            );
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, sc_vec));
        }

        let sum_pos = hsum_i32_512(acc);
        total += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }

    total
}

pub fn dot_q6_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let nb = (w_bytes.len() / Q6_K_BLOCK_BYTES).min(x_blocks.len());
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q6_k_q8_k_vnni512(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { dot_q6_k_q8_k_avx512(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q6_scale_quad_i16(s0: i8, s1: i8, s2: i8, s3: i8) -> __m512i {
    let lo = _mm256_set_m128i(_mm_set1_epi16(s1 as i16), _mm_set1_epi16(s0 as i16));
    let hi = _mm256_set_m128i(_mm_set1_epi16(s3 as i16), _mm_set1_epi16(s2 as i16));
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn q6_scale_quad_i32(s0: i8, s1: i8, s2: i8, s3: i8) -> __m512i {
    let lo = _mm256_set_m128i(_mm_set1_epi32(s1 as i32), _mm_set1_epi32(s0 as i32));
    let hi = _mm256_set_m128i(_mm_set1_epi32(s3 as i32), _mm_set1_epi32(s2 as i32));
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q6_k_q8_k_vnni512(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm512_set1_epi8(0x0F);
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

        let mut acc = _mm512_setzero_si512();
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let ql_64 = _mm512_loadu_si512(ql.add(n_idx * 64) as *const __m512i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q12 = _mm512_or_si512(
                _mm512_and_si512(ql_64, mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(qh_v, mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03),
                )),
            );
            let q34 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(ql_64), mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03),
                )),
            );

            let p12 = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                q12,
                _mm512_loadu_si512(x_base as *const __m512i),
            );
            let p34 = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                q34,
                _mm512_loadu_si512(x_base.add(64) as *const __m512i),
            );

            let sc12 = q6_scale_quad_i32(
                *sc_ptr.add(sc_off),
                *sc_ptr.add(sc_off + 1),
                *sc_ptr.add(sc_off + 2),
                *sc_ptr.add(sc_off + 3),
            );
            let sc34 = q6_scale_quad_i32(
                *sc_ptr.add(sc_off + 4),
                *sc_ptr.add(sc_off + 5),
                *sc_ptr.add(sc_off + 6),
                *sc_ptr.add(sc_off + 7),
            );

            acc = _mm512_add_epi32(
                acc,
                _mm512_add_epi32(_mm512_mullo_epi32(p12, sc12), _mm512_mullo_epi32(p34, sc34)),
            );
        }

        let isum = hsum_i32_512(acc) - 32 * sum_bsums;
        total += (isum as f32) * (d_w * xb.d);
    }

    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn dot_q6_k_q8_k_avx512(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32 {
    let mask_0f = _mm512_set1_epi8(0x0F);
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

        let mut acc = _mm512_setzero_si512();
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let ql_64 = _mm512_loadu_si512(ql.add(n_idx * 64) as *const __m512i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q12 = _mm512_or_si512(
                _mm512_and_si512(ql_64, mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(qh_v, mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03),
                )),
            );
            let q34 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(ql_64), mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03),
                )),
            );

            let x12 = _mm512_loadu_si512(x_base as *const __m512i);
            let x34 = _mm512_loadu_si512(x_base.add(64) as *const __m512i);

            let sc12 = q6_scale_quad_i16(
                *sc_ptr.add(sc_off),
                *sc_ptr.add(sc_off + 1),
                *sc_ptr.add(sc_off + 2),
                *sc_ptr.add(sc_off + 3),
            );
            let sc34 = q6_scale_quad_i16(
                *sc_ptr.add(sc_off + 4),
                *sc_ptr.add(sc_off + 5),
                *sc_ptr.add(sc_off + 6),
                *sc_ptr.add(sc_off + 7),
            );

            let p12 = _mm512_madd_epi16(_mm512_maddubs_epi16(q12, x12), sc12);
            let p34 = _mm512_madd_epi16(_mm512_maddubs_epi16(q34, x34), sc34);
            acc = _mm512_add_epi32(acc, _mm512_add_epi32(p12, p34));
        }

        let isum = hsum_i32_512(acc) - 32 * sum_bsums;
        total += (isum as f32) * (d_w * xb.d);
    }

    total
}

pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: `KernelTable` đã kiểm tra `avx512f/bw/vl`, `avx512vnni` được xác nhận qua
        // `is_x86_feature_detected!`, và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
        return unsafe { dot_i8_i8_vnni512(a.as_ptr(), b.as_ptr(), n) };
    }
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { dot_i8_i8_avx512(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_i8_i8_vnni512(a: *const i8, b: *const i8, n: usize) -> i32 {
    let mask_80_512 = _mm512_set1_epi8(-128i8);
    let mut acc = _mm512_setzero_si512();
    let mut bias = _mm512_setzero_si512();
    let mut i = 0usize;

    while i + 64 <= n {
        let va = _mm512_loadu_si512(a.add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(b.add(i) as *const __m512i);
        let ua = _mm512_xor_si512(va, mask_80_512);
        acc = _mm512_dpbusd_epi32(acc, ua, vb);
        bias = _mm512_dpbusd_epi32(bias, mask_80_512, vb);
        i += 64;
    }

    let mut sum = hsum_i32_512(_mm512_sub_epi32(acc, bias));
    if i + 32 <= n {
        let mask_80_256 = _mm256_set1_epi8(-128i8);
        let va = _mm256_loadu_si256(a.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.add(i) as *const __m256i);
        let ua = _mm256_xor_si256(va, mask_80_256);
        let p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ua, vb);
        let bp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), mask_80_256, vb);
        sum += hsum_i32_256(_mm256_sub_epi32(p, bp));
        i += 32;
    }
    while i < n {
        sum += (*a.add(i) as i32) * (*b.add(i) as i32);
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dot_i8_i8_avx512(a: *const i8, b: *const i8, n: usize) -> i32 {
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;

    while i + 32 <= n {
        let va = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.add(i) as *const __m256i));
        let vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b.add(i) as *const __m256i));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
        i += 32;
    }

    let mut sum = hsum_i32_512(acc);
    if i + 16 <= n {
        let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.add(i) as *const __m128i));
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(i) as *const __m128i));
        sum += hsum_i32_256(_mm256_madd_epi16(va, vb));
        i += 16;
    }

    while i < n {
        sum += (*a.add(i) as i32) * (*b.add(i) as i32);
        i += 1;
    }
    sum
}

pub fn dot_f16_x4(w_bytes: &[u8], cols: [&[f32]; 4]) -> [f32; 4] {
    let n = (w_bytes.len() / 2).min(min_len4(cols));
    let ptrs = [
        cols[0].as_ptr(),
        cols[1].as_ptr(),
        cols[2].as_ptr(),
        cols[3].as_ptr(),
    ];
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // `w_bytes` có ít nhất `n * 2` byte và mỗi slice cột có ít nhất `n` phần tử.
    unsafe { dot_f16_x4_avx512(w_bytes.as_ptr(), ptrs, n) }
}

#[target_feature(enable = "avx512f,fma,f16c")]
unsafe fn dot_f16_x4_avx512(w_ptr: *const u8, x: [*const f32; 4], n: usize) -> [f32; 4] {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let vw = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i));
        acc0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x[0].add(i)), acc0);
        acc1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x[1].add(i)), acc1);
        acc2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x[2].add(i)), acc2);
        acc3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x[3].add(i)), acc3);
        i += 16;
    }

    let mut out = [
        hsum_f32_512(acc0),
        hsum_f32_512(acc1),
        hsum_f32_512(acc2),
        hsum_f32_512(acc3),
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / Q8_0_BLOCK_BYTES).min(min_len4(cols));
        let ptrs = [
            cols[0].as_ptr(),
            cols[1].as_ptr(),
            cols[2].as_ptr(),
            cols[3].as_ptr(),
        ];
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q8_q8_x4_vnni256(w_bytes.as_ptr(), ptrs, nb) };
    }
    crate::ops::simd::avx2::dot_q8_q8_x4(w_bytes, cols)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q8_q8_x4_vnni256(w_ptr: *const u8, x: [*const BlockQ8_0; 4], nb: usize) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for b in 0..nb {
        let wb = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let aw = _mm256_sign_epi8(w, w);

        for c in 0..4 {
            let xb = &*x[c].add(b);
            let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, _mm256_sign_epi8(xv, w));
            sum[c] += (hsum_i32_256(p) as f32) * (d_w * xb.d);
        }
    }
    sum
}

pub fn dot_q4_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / Q4_0_BLOCK_BYTES).min(min_len4(cols));
        let ptrs = [
            cols[0].as_ptr(),
            cols[1].as_ptr(),
            cols[2].as_ptr(),
            cols[3].as_ptr(),
        ];
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q4_q8_x4_vnni256(w_bytes.as_ptr(), ptrs, nb) };
    }
    crate::ops::simd::avx2::dot_q4_q8_x4(w_bytes, cols)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q4_q8_x4_vnni256(w_ptr: *const u8, x: [*const BlockQ8_0; 4], nb: usize) -> [f32; 4] {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let mut sum = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let raw = _mm_loadu_si128(wb.add(2) as *const __m128i);
        let wu8 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f),
            _mm_and_si128(raw, mask_0f),
        );

        for c in 0..4 {
            let xb = &*x[c].add(b);
            let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv);
            let bias = _mm256_dpbusd_epi32(_mm256_setzero_si256(), const_8, xv);
            let isum = hsum_i32_256(_mm256_sub_epi32(p, bias));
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q4_k_q8_k_x4_vnni512(w_bytes.as_ptr(), ptrs, nb) };
    }
    // SAFETY: CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { dot_q4_k_q8_k_x4_avx512(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q4_k_q8_k_x4_vnni512(
    w_ptr: *const u8,
    x: [*const BlockQ8_K; 4],
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let dmin_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut acc = [_mm512_setzero_si512(); 4];
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let wu8 = _mm512_and_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(raw), _mm256_srli_epi16::<4>(raw)),
                mask_0f,
            );
            let sc_vec = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * c] as i32)),
                _mm256_set1_epi32(sc[2 * c + 1] as i32),
            );
            for col in 0..4 {
                let xv =
                    _mm512_loadu_si512((*x[col].add(b)).qs.as_ptr().add(c * 64) as *const __m512i);
                let p32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu8, xv);
                acc[col] = _mm512_add_epi32(acc[col], _mm512_mullo_epi32(p32, sc_vec));
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_mins = 0i32;
            for (j, &mj) in m.iter().enumerate() {
                sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
            }
            let sum_pos = hsum_i32_512(acc[col]);
            total[col] += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
        }
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn dot_q4_k_q8_k_x4_avx512(
    w_ptr: *const u8,
    x: [*const BlockQ8_K; 4],
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q4_K_BLOCK_BYTES);
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb, *wb.add(1)]));
        let dmin_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
        let scales_arr =
            copy_arr::<K_SCALE_SIZE>(std::slice::from_raw_parts(wb.add(4), K_SCALE_SIZE));
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut acc = [_mm512_setzero_si512(); 4];
        for c in 0..4 {
            let raw = _mm256_loadu_si256(wb.add(16 + c * 32) as *const __m256i);
            let wu8 = _mm512_and_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(raw), _mm256_srli_epi16::<4>(raw)),
                mask_0f,
            );
            let sc_vec = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi16(sc[2 * c] as i16)),
                _mm256_set1_epi16(sc[2 * c + 1] as i16),
            );
            for col in 0..4 {
                let xv =
                    _mm512_loadu_si512((*x[col].add(b)).qs.as_ptr().add(c * 64) as *const __m512i);
                let p16 = _mm512_maddubs_epi16(wu8, xv);
                acc[col] = _mm512_add_epi32(acc[col], _mm512_madd_epi16(p16, sc_vec));
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_mins = 0i32;
            for (j, &mj) in m.iter().enumerate() {
                sum_mins += (mj as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
            }
            let sum_pos = hsum_i32_512(acc[col]);
            total[col] += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi độ dài slice.
        return unsafe { dot_q6_k_q8_k_x4_vnni512(w_bytes.as_ptr(), ptrs, nb) };
    }
    // SAFETY: CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { dot_q6_k_q8_k_x4_avx512(w_bytes.as_ptr(), ptrs, nb) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q6_k_q8_k_x4_vnni512(
    w_ptr: *const u8,
    x: [*const BlockQ8_K; 4],
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q6_K_BLOCK_BYTES);
        let ql = wb;
        let qh = wb.add(128);
        let sc_ptr = wb.add(192) as *const i8;
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));

        let mut acc = [_mm512_setzero_si512(); 4];
        for n_idx in 0..2 {
            let ql_64 = _mm512_loadu_si512(ql.add(n_idx * 64) as *const __m512i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q12 = _mm512_or_si512(
                _mm512_and_si512(ql_64, mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(qh_v, mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03),
                )),
            );
            let q34 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(ql_64), mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03),
                )),
            );

            let sc12 = q6_scale_quad_i32(
                *sc_ptr.add(sc_off),
                *sc_ptr.add(sc_off + 1),
                *sc_ptr.add(sc_off + 2),
                *sc_ptr.add(sc_off + 3),
            );
            let sc34 = q6_scale_quad_i32(
                *sc_ptr.add(sc_off + 4),
                *sc_ptr.add(sc_off + 5),
                *sc_ptr.add(sc_off + 6),
                *sc_ptr.add(sc_off + 7),
            );

            for col in 0..4 {
                let x_base = (*x[col].add(b)).qs.as_ptr().add(n_idx * 128);
                let p12 = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(),
                    q12,
                    _mm512_loadu_si512(x_base as *const __m512i),
                );
                let p34 = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(),
                    q34,
                    _mm512_loadu_si512(x_base.add(64) as *const __m512i),
                );
                acc[col] = _mm512_add_epi32(
                    acc[col],
                    _mm512_add_epi32(_mm512_mullo_epi32(p12, sc12), _mm512_mullo_epi32(p34, sc34)),
                );
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_bsums = 0i32;
            for sb in 0..16 {
                sum_bsums += (*sc_ptr.add(sb) as i32) * (xb.bsums[sb] as i32);
            }
            let isum = hsum_i32_512(acc[col]) - 32 * sum_bsums;
            total[col] += (isum as f32) * (d_w * xb.d);
        }
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn dot_q6_k_q8_k_x4_avx512(
    w_ptr: *const u8,
    x: [*const BlockQ8_K; 4],
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut total = [0.0f32; 4];

    for b in 0..nb {
        let wb = w_ptr.add(b * Q6_K_BLOCK_BYTES);
        let ql = wb;
        let qh = wb.add(128);
        let sc_ptr = wb.add(192) as *const i8;
        let d_w = f16_bits_to_f32_f16c(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));

        let mut acc = [_mm512_setzero_si512(); 4];
        for n_idx in 0..2 {
            let ql_64 = _mm512_loadu_si512(ql.add(n_idx * 64) as *const __m512i);
            let qh_v = _mm256_loadu_si256(qh.add(n_idx * 32) as *const __m256i);
            let sc_off = n_idx * 8;

            let q12 = _mm512_or_si512(
                _mm512_and_si512(ql_64, mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(qh_v, mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_03),
                )),
            );
            let q34 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(ql_64), mask_0f),
                _mm512_slli_epi16::<4>(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_03)),
                    _mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_03),
                )),
            );

            let sc12 = q6_scale_quad_i16(
                *sc_ptr.add(sc_off),
                *sc_ptr.add(sc_off + 1),
                *sc_ptr.add(sc_off + 2),
                *sc_ptr.add(sc_off + 3),
            );
            let sc34 = q6_scale_quad_i16(
                *sc_ptr.add(sc_off + 4),
                *sc_ptr.add(sc_off + 5),
                *sc_ptr.add(sc_off + 6),
                *sc_ptr.add(sc_off + 7),
            );

            for col in 0..4 {
                let x_base = (*x[col].add(b)).qs.as_ptr().add(n_idx * 128);
                let p12 = _mm512_madd_epi16(
                    _mm512_maddubs_epi16(q12, _mm512_loadu_si512(x_base as *const __m512i)),
                    sc12,
                );
                let p34 = _mm512_madd_epi16(
                    _mm512_maddubs_epi16(q34, _mm512_loadu_si512(x_base.add(64) as *const __m512i)),
                    sc34,
                );
                acc[col] = _mm512_add_epi32(acc[col], _mm512_add_epi32(p12, p34));
            }
        }

        for col in 0..4 {
            let xb = &*x[col].add(b);
            let mut sum_bsums = 0i32;
            for sb in 0..16 {
                sum_bsums += (*sc_ptr.add(sb) as i32) * (xb.bsums[sb] as i32);
            }
            let isum = hsum_i32_512(acc[col]) - 32 * sum_bsums;
            total[col] += (isum as f32) * (d_w * xb.d);
        }
    }
    total
}

pub fn axpy_f32(acc: &mut [f32], weight: f32, src: &[f32]) {
    let n = acc.len().min(src.len());
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_f32_avx512(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_f32_avx512(acc: *mut f32, weight: f32, src: *const f32, n: usize) {
    let vw = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm512_loadu_ps(acc.add(i));
        let s0 = _mm512_loadu_ps(src.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, s0, a0));

        let a1 = _mm512_loadu_ps(acc.add(i + 16));
        let s1 = _mm512_loadu_ps(src.add(i + 16));
        _mm512_storeu_ps(acc.add(i + 16), _mm512_fmadd_ps(vw, s1, a1));
        i += 32;
    }
    if i + 16 <= n {
        let a = _mm512_loadu_ps(acc.add(i));
        let s = _mm512_loadu_ps(src.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, s, a));
        i += 16;
    }
    while i < n {
        *acc.add(i) += weight * *src.add(i);
        i += 1;
    }
}

pub fn axpy_f16(acc: &mut [f32], weight: f32, src_bytes: &[u8]) {
    let n = acc.len().min(src_bytes.len() / 2);
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { axpy_f16_avx512(acc.as_mut_ptr(), weight, src_bytes.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma,f16c")]
unsafe fn axpy_f16_avx512(acc: *mut f32, weight: f32, src: *const u8, n: usize) {
    let vw = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= n {
        let h0 = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        let s0 = _mm512_cvtph_ps(h0);
        let a0 = _mm512_loadu_ps(acc.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, s0, a0));

        let h1 = _mm256_loadu_si256(src.add((i + 16) * 2) as *const __m256i);
        let s1 = _mm512_cvtph_ps(h1);
        let a1 = _mm512_loadu_ps(acc.add(i + 16));
        _mm512_storeu_ps(acc.add(i + 16), _mm512_fmadd_ps(vw, s1, a1));
        i += 32;
    }
    if i + 16 <= n {
        let h = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        let s = _mm512_cvtph_ps(h);
        let a = _mm512_loadu_ps(acc.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, s, a));
        i += 16;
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
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` đảm bảo đọc/ghi nằm trong biên của hai slice.
    unsafe { cvt_f16_to_f32_avx512(src_bytes.as_ptr(), dst.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,f16c")]
unsafe fn cvt_f16_to_f32_avx512(src: *const u8, dst: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 32 <= n {
        let h0 = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(h0));
        let h1 = _mm256_loadu_si256(src.add((i + 16) * 2) as *const __m256i);
        _mm512_storeu_ps(dst.add(i + 16), _mm512_cvtph_ps(h1));
        i += 32;
    }
    if i + 16 <= n {
        let h = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(h));
        i += 16;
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
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`,
    // và `n` bị chặn bởi độ dài nhỏ nhất của hai slice.
    unsafe { axpy_i8_avx512(acc.as_mut_ptr(), weight, src.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn axpy_i8_avx512(acc: *mut f32, weight: f32, src: *const i8, n: usize) {
    let vw = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            src.add(i) as *const __m128i
        )));
        let a0 = _mm512_loadu_ps(acc.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, v0, a0));

        let v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            src.add(i + 16) as *const __m128i
        )));
        let a1 = _mm512_loadu_ps(acc.add(i + 16));
        _mm512_storeu_ps(acc.add(i + 16), _mm512_fmadd_ps(vw, v1, a1));
        i += 32;
    }
    if i + 16 <= n {
        let v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            src.add(i) as *const __m128i
        )));
        let a = _mm512_loadu_ps(acc.add(i));
        _mm512_storeu_ps(acc.add(i), _mm512_fmadd_ps(vw, v, a));
        i += 16;
    }
    while i < n {
        *acc.add(i) += weight * (*src.add(i) as f32);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn hsum4_i32_512(v: [__m512i; 4]) -> __m128i {
    let reduce256 = |z: __m512i| -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(z), _mm512_extracti64x4_epi64::<1>(z))
    };
    let a = [
        reduce256(v[0]),
        reduce256(v[1]),
        reduce256(v[2]),
        reduce256(v[3]),
    ];
    let p01 = _mm256_hadd_epi32(a[0], a[1]);
    let p23 = _mm256_hadd_epi32(a[2], a[3]);
    let s = _mm256_hadd_epi32(p01, p23);
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_i32_256_local(v: [__m256i; 4]) -> __m128i {
    let p01 = _mm256_hadd_epi32(v[0], v[1]);
    let p23 = _mm256_hadd_epi32(v[2], v[3]);
    let s = _mm256_hadd_epi32(p01, p23);
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum4_f32_512(v: [__m512; 4]) -> __m128 {
    _mm_set_ps(
        hsum_f32_512(v[3]),
        hsum_f32_512(v[2]),
        hsum_f32_512(v[1]),
        hsum_f32_512(v[0]),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4k_mins4(blk: &RepackedQ4KBlock4, xb: &BlockQ8_K) -> __m128i {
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
unsafe fn q6k_bsums4(blk: &RepackedQ6KBlock4, xb: &BlockQ8_K) -> __m128i {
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
    hsum4_i32_256_local([d0, d1, d2, d3])
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_acc_4x16_512(acc: &[__m512; 4], dst: *mut f32, b: usize, t0: usize, rem: usize) {
    if rem == 16 {
        for (r, &acc_r) in acc.iter().enumerate() {
            _mm512_storeu_ps(dst.add(r * b + t0), acc_r);
        }
    } else {
        let mask = ((1u32 << rem) - 1) as __mmask16;
        for (r, &acc_r) in acc.iter().enumerate() {
            _mm512_mask_storeu_ps(dst.add(r * b + t0), mask, acc_r);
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
    // SAFETY: `KernelTable` chỉ gắn hàm này khi CPU có `avx512f/bw/vl + fma + f16c`; `n` bị chặn bởi slice.
    unsafe { gemv_4rows_f16_avx512(ptrs, x.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,fma,f16c")]
unsafe fn gemv_4rows_f16_avx512(rows: [*const u8; 4], x_ptr: *const f32, n: usize) -> [f32; 4] {
    let mut acc = [_mm512_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 16 <= n {
        if i + 48 <= n {
            for &row_ptr in &rows {
                _mm_prefetch::<_MM_HINT_T0>(row_ptr.add((i + 32) * 2) as *const i8);
            }
        }
        let vx = _mm512_loadu_ps(x_ptr.add(i));
        for r in 0..4 {
            let h = _mm256_loadu_si256(rows[r].add(i * 2) as *const __m256i);
            let vw = _mm512_cvtph_ps(h);
            acc[r] = _mm512_fmadd_ps(vw, vx, acc[r]);
        }
        i += 16;
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), hsum4_f32_512(acc));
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

pub fn gemv_4rows_q4k(blocks: &[RepackedQ4KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_q4k_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_q4k(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_q4k_vnni512(
    w_ptr: *const RepackedQ4KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let perm_c = [
        _mm512_set_epi16(
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0,
        ),
        _mm512_set_epi16(
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            2, 2, 2,
        ),
        _mm512_set_epi16(
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
            4, 4, 4,
        ),
        _mm512_set_epi16(
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6,
        ),
    ];
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        if b + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
        }
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let sc_zmm = [
            _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadl_epi64(
                blk.sc[0].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadl_epi64(
                blk.sc[1].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadl_epi64(
                blk.sc[2].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadl_epi64(
                blk.sc[3].as_ptr() as *const __m128i
            ))),
        ];
        let mut acc = [_mm512_setzero_si512(); 4];
        for (c, &perm) in perm_c.iter().enumerate() {
            let x_64 = _mm512_loadu_si512(xb.qs.as_ptr().add(c * 64) as *const __m512i);
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let raw = _mm256_loadu_si256(blk.qs[c * 4 + r].as_ptr() as *const __m256i);
                let wu8 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(raw),
                        _mm256_srli_epi16::<4>(raw),
                    ),
                    mask_0f,
                );
                let p16 = _mm512_maddubs_epi16(wu8, x_64);
                let sc_v = _mm512_permutexvar_epi16(perm, sc_zmm[r]);
                *acc_r = _mm512_add_epi32(*acc_r, _mm512_madd_epi16(p16, sc_v));
            }
        }
        let sum_pos = hsum4_i32_512(acc);
        let sum_mins = q4k_mins4(blk, xb);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_q6k_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_q6k(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_q6k_vnni512(
    w_ptr: *const RepackedQ6KBlock4,
    x_ptr: *const BlockQ8_K,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let perm_q6_0 = _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
        0, 0,
    );
    let perm_q6_1 = _mm512_set_epi16(
        7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4,
        4, 4,
    );
    let perm_q6_2 = _mm512_set_epi16(
        11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 8,
        8, 8, 8, 8, 8, 8, 8,
    );
    let perm_q6_3 = _mm512_set_epi16(
        15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 13, 13,
        13, 12, 12, 12, 12, 12, 12, 12, 12,
    );
    let mut total = _mm_setzero_ps();
    let shift32 = _mm_set1_epi32(32);
    for b in 0..nb {
        if b + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
        }
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let sc_zmm = [
            _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(
                blk.sc[0].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(
                blk.sc[1].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(
                blk.sc[2].as_ptr() as *const __m128i
            ))),
            _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(
                blk.sc[3].as_ptr() as *const __m128i
            ))),
        ];
        let mut acc = [_mm512_setzero_si512(); 4];
        for n_idx in 0..2 {
            let xp = xb.qs.as_ptr().add(n_idx * 128);
            let x0 = _mm512_loadu_si512(xp as *const __m512i);
            let x1 = _mm512_loadu_si512(xp.add(64) as *const __m512i);
            let (perm0, perm1) = if n_idx == 0 {
                (perm_q6_0, perm_q6_1)
            } else {
                (perm_q6_2, perm_q6_3)
            };
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let ql_64 = _mm512_loadu_si512(blk.ql[n_idx * 4 + r].as_ptr() as *const __m512i);
                let qh_v = _mm256_loadu_si256(blk.qh[n_idx * 4 + r].as_ptr() as *const __m256i);
                let qh_hi01 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_slli_epi16::<4>(qh_v), mask_30)),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh_v), mask_30),
                );
                let qh_hi23 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(qh_v, mask_30)),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_30),
                );
                let w0 = _mm512_or_si512(_mm512_and_si512(ql_64, mask_0f), qh_hi01);
                let w1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql_64), mask_0f),
                    qh_hi23,
                );
                let p0 = _mm512_maddubs_epi16(w0, x0);
                let p1 = _mm512_maddubs_epi16(w1, x1);
                let s0 = _mm512_permutexvar_epi16(perm0, sc_zmm[r]);
                let s1 = _mm512_permutexvar_epi16(perm1, sc_zmm[r]);
                *acc_r = _mm512_add_epi32(
                    *acc_r,
                    _mm512_add_epi32(_mm512_madd_epi16(p0, s0), _mm512_madd_epi16(p1, s1)),
                );
            }
        }
        let sum_pos = hsum4_i32_512(acc);
        let sum_bsums = q6k_bsums4(blk, xb);
        let isum = _mm_sub_epi32(sum_pos, _mm_mullo_epi32(shift32, sum_bsums));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_4rows_q8_0(blocks: &[RepackedQ8_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_q8_0_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_q8_0(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_q8_0_vnni512(
    w_ptr: *const RepackedQ8_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mask_80 = _mm512_set1_epi8(-128i8);
    let mut total = _mm_setzero_ps();
    let mut b = 0usize;
    while b + 2 <= nb {
        if b + 4 <= nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 3) as *const i8);
        }
        let b0 = &*w_ptr.add(b);
        let b1 = &*w_ptr.add(b + 1);
        let xb0 = &*x_ptr.add(b);
        let xb1 = &*x_ptr.add(b + 1);
        let xv0 = _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i);
        let xv1 = _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i);
        let xv512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xv0), xv1);
        let bias512 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mask_80, xv512);
        let mut p_lo = [_mm256_setzero_si256(); 4];
        let mut p_hi = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let w0 = _mm256_loadu_si256(b0.qs[r].as_ptr() as *const __m256i);
            let w1 = _mm256_loadu_si256(b1.qs[r].as_ptr() as *const __m256i);
            let wu = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
                mask_80,
            );
            let d = _mm512_sub_epi32(
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv512),
                bias512,
            );
            p_lo[r] = _mm512_castsi512_si256(d);
            p_hi[r] = _mm512_extracti64x4_epi64::<1>(d);
        }
        let isum0 = hsum4_i32_256_local(p_lo);
        let isum1 = hsum4_i32_256_local(p_hi);
        let d0 = _mm_mul_ps(_mm_loadu_ps(b0.d_w.as_ptr()), _mm_set1_ps(xb0.d));
        let d1 = _mm_mul_ps(_mm_loadu_ps(b1.d_w.as_ptr()), _mm_set1_ps(xb1.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum0), d0, total);
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum1), d1, total);
        b += 2;
    }
    if b < nb {
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let wv = _mm256_loadu_si256(blk.qs[r].as_ptr() as *const __m256i);
            *p_r = _mm256_dpbusd_epi32(
                _mm256_setzero_si256(),
                _mm256_sign_epi8(wv, wv),
                _mm256_sign_epi8(xv, wv),
            );
        }
        let isum = hsum4_i32_256_local(p);
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

pub fn gemv_4rows_q4_0(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_q4_0_vnni256(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_q4_0(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_q4_0_vnni256(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let mask_0f = _mm_set1_epi8(0x0F);
    let const_8 = _mm256_set1_epi8(8);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        if b + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
        }
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let bias = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), const_8, xv));
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let raw = _mm_loadu_si128(blk.qs[r].as_ptr() as *const __m128i);
            let wu8 = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f),
                _mm_and_si128(raw, mask_0f),
            );
            *p_r = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv);
        }
        let isum = _mm_sub_epi32(hsum4_i32_256_local(p), _mm_set1_epi32(bias));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_tile4_q4k_vnni512(
                tile_blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                dst_4xb.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_tile4_q4k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

#[repr(align(64))]
struct AlignedAcc512([[[f32; 16]; 4]; 4]);

#[repr(align(32))]
struct UnpackedQ4K {
    w0: [[[i32; 8]; 4]; 4],
    w1: [[[i32; 8]; 4]; 4],
}

#[repr(align(32))]
struct UnpackedQ6K([[[[i32; 8]; 4]; 4]; 2]);

#[repr(align(32))]
struct UnpackedQ8([[i32; 8]; 4]);

#[repr(align(16))]
struct UnpackedQ4 {
    w0: [[i32; 4]; 4],
    w1: [[i32; 4]; 4],
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q4k_vnni512(
    w_ptr: *const RepackedQ4KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ4K {
        w0: [[[0; 8]; 4]; 4],
        w1: [[[0; 8]; 4]; 4],
    };

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc512([[[0.0f32; 16]; 4]; 4]);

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
                        _mm256_and_si256(raw, mask_0f_256),
                    );
                    _mm256_store_si256(
                        w_buf.w1[c][r].as_mut_ptr() as *mut __m256i,
                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f_256),
                    );
                }
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

                let mut pos = [_mm512_setzero_si512(); 4];
                for c in 0..4 {
                    let mut sub0 = [_mm512_setzero_si512(); 4];
                    let mut sub1 = [_mm512_setzero_si512(); 4];
                    for k4 in 0..8 {
                        let x0 =
                            _mm512_loadu_si512(p_ptr.add((c * 16 + k4) * 16) as *const __m512i);
                        let x1 =
                            _mm512_loadu_si512(p_ptr.add((c * 16 + 8 + k4) * 16) as *const __m512i);
                        for r in 0..4 {
                            let w0 = _mm512_set1_epi32(w_buf.w0[c][r][k4]);
                            let w1 = _mm512_set1_epi32(w_buf.w1[c][r][k4]);
                            sub0[r] = _mm512_dpbusd_epi32(sub0[r], w0, x0);
                            sub1[r] = _mm512_dpbusd_epi32(sub1[r], w1, x1);
                        }
                    }
                    for r in 0..4 {
                        let sc0 = _mm512_set1_epi32(blk.sc[r][2 * c] as i32);
                        let sc1 = _mm512_set1_epi32(blk.sc[r][2 * c + 1] as i32);
                        pos[r] = _mm512_add_epi32(
                            pos[r],
                            _mm512_add_epi32(
                                _mm512_mullo_epi32(sub0[r], sc0),
                                _mm512_mullo_epi32(sub1[r], sc1),
                            ),
                        );
                    }
                }

                let mut bp = [_mm512_setzero_si512(); 8];
                for (j, bp_j) in bp.iter_mut().enumerate() {
                    let b0 = _mm512_loadu_si512(b_ptr.add((2 * j) * 16) as *const __m512i);
                    let b1 = _mm512_loadu_si512(b_ptr.add((2 * j + 1) * 16) as *const __m512i);
                    *bp_j = _mm512_add_epi32(b0, b1);
                }
                let xd = _mm512_loadu_ps(d_ptr);
                for r in 0..4 {
                    let mut sum_mins = _mm512_setzero_si512();
                    for (j, &bp_j) in bp.iter().enumerate() {
                        sum_mins = _mm512_add_epi32(
                            sum_mins,
                            _mm512_mullo_epi32(_mm512_set1_epi32(blk.mins[r][j] as i32), bp_j),
                        );
                    }
                    let term = _mm512_fmsub_ps(
                        _mm512_set1_ps(dm_arr[r * 2]),
                        _mm512_cvtepi32_ps(pos[r]),
                        _mm512_mul_ps(
                            _mm512_set1_ps(dm_arr[r * 2 + 1]),
                            _mm512_cvtepi32_ps(sum_mins),
                        ),
                    );
                    let prev = _mm512_load_ps(acc_buf.0[dp][r].as_ptr());
                    _mm512_store_ps(
                        acc_buf.0[dp][r].as_mut_ptr(),
                        _mm512_fmadd_ps(xd, term, prev),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc = [
                _mm512_load_ps(acc_buf.0[dp][0].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][1].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][2].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][3].as_ptr()),
            ];
            store_acc_4x16_512(&acc, dst, b, t0, rem);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_tile4_q6k_vnni512(
                tile_blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                dst_4xb.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_tile4_q6k(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q6k_vnni512(
    w_ptr: *const RepackedQ6KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let shift32 = _mm512_set1_epi32(32);
    let n_panels = b.div_ceil(16);
    let mut u_buf = UnpackedQ6K([[[[0i32; 8]; 4]; 4]; 2]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc512([[[0.0f32; 16]; 4]; 4]);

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

                let mut pos = [_mm512_setzero_si512(); 4];
                for n_idx in 0..2 {
                    let k4_off = n_idx * 32;
                    let sc_off = n_idx * 8;
                    for g in 0..4 {
                        for is in 0..2 {
                            let base_k4 = k4_off + g * 8 + is * 4;
                            let mut sub = [_mm512_setzero_si512(); 4];
                            for k4 in 0..4 {
                                let x_16 = _mm512_loadu_si512(
                                    p_ptr.add((base_k4 + k4) * 16) as *const __m512i
                                );
                                for (r, u_r) in u_buf.0[n_idx].iter().enumerate() {
                                    let w_bcast = _mm512_set1_epi32(u_r[g][is * 4 + k4]);
                                    sub[r] = _mm512_dpbusd_epi32(sub[r], w_bcast, x_16);
                                }
                            }
                            let sc_idx = sc_off + g * 2 + is;
                            for (r, pos_r) in pos.iter_mut().enumerate() {
                                let scv = _mm512_set1_epi32(blk.sc[r][sc_idx] as i32);
                                *pos_r = _mm512_add_epi32(*pos_r, _mm512_mullo_epi32(sub[r], scv));
                            }
                        }
                    }
                }

                let mut bs = [_mm512_setzero_si512(); 4];
                for sb in 0..16 {
                    let b_16 = _mm512_loadu_si512(b_ptr.add(sb * 16) as *const __m512i);
                    for (r, bs_r) in bs.iter_mut().enumerate() {
                        let scv = _mm512_set1_epi32(blk.sc[r][sb] as i32);
                        *bs_r = _mm512_add_epi32(*bs_r, _mm512_mullo_epi32(scv, b_16));
                    }
                }
                let xd = _mm512_loadu_ps(d_ptr);
                for r in 0..4 {
                    let isum = _mm512_sub_epi32(pos[r], _mm512_mullo_epi32(shift32, bs[r]));
                    let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd);
                    let prev = _mm512_load_ps(acc_buf.0[dp][r].as_ptr());
                    _mm512_store_ps(
                        acc_buf.0[dp][r].as_mut_ptr(),
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc = [
                _mm512_load_ps(acc_buf.0[dp][0].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][1].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][2].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][3].as_ptr()),
            ];
            store_acc_4x16_512(&acc, dst, b, t0, rem);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_tile4_q8_0_vnni512(
                tile_blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                dst_4xb.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_tile4_q8_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q8_0_vnni512(
    w_ptr: *const RepackedQ8_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let flip = _mm256_set1_epi8(-128i8);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ8([[0i32; 8]; 4]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc512([[[0.0f32; 16]; 4]; 4]);

        for blk_i in 0..nb {
            let blk = &*w_ptr.add(blk_i);
            for r in 0..4 {
                let qv = _mm256_loadu_si256(blk.qs[r].as_ptr() as *const __m256i);
                _mm256_store_si256(
                    w_buf.0[r].as_mut_ptr() as *mut __m256i,
                    _mm256_xor_si256(qv, flip),
                );
            }

            for dp in 0..p_cnt {
                let p = p0 + dp;
                let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
                let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                let b_ptr = panel_bsum.add((p * nb + blk_i) * 16);
                let mut pos = [_mm512_setzero_si512(); 4];
                for k4 in 0..8 {
                    let x_16 = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                    for (r, pos_r) in pos.iter_mut().enumerate() {
                        *pos_r =
                            _mm512_dpbusd_epi32(*pos_r, _mm512_set1_epi32(w_buf.0[r][k4]), x_16);
                    }
                }
                let bias = _mm512_slli_epi32::<7>(_mm512_loadu_si512(b_ptr as *const __m512i));
                let xd = _mm512_loadu_ps(d_ptr);
                for (r, &pos_r) in pos.iter().enumerate() {
                    let isum = _mm512_sub_epi32(pos_r, bias);
                    let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd);
                    let prev = _mm512_load_ps(acc_buf.0[dp][r].as_ptr());
                    _mm512_store_ps(
                        acc_buf.0[dp][r].as_mut_ptr(),
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc = [
                _mm512_load_ps(acc_buf.0[dp][0].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][1].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][2].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][3].as_ptr()),
            ];
            store_acc_4x16_512(&acc, dst, b, t0, rem);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_tile4_q4_0_vnni512(
                tile_blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                dst_4xb.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_tile4_q4_0(
        tile_blocks,
        panel_i32,
        panel_d,
        panel_bsum,
        nb,
        b,
        dst_4xb,
    );
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q4_0_vnni512(
    w_ptr: *const RepackedQ4_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ4 {
        w0: [[0i32; 4]; 4],
        w1: [[0i32; 4]; 4],
    };

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        let mut acc_buf = AlignedAcc512([[[0.0f32; 16]; 4]; 4]);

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
                let mut pos = [_mm512_setzero_si512(); 4];
                for k4 in 0..4 {
                    let x0 = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                    let x1 = _mm512_loadu_si512(p_ptr.add((4 + k4) * 16) as *const __m512i);
                    for (r, pos_r) in pos.iter_mut().enumerate() {
                        let w0 = _mm512_set1_epi32(w_buf.w0[r][k4]);
                        let w1 = _mm512_set1_epi32(w_buf.w1[r][k4]);
                        *pos_r = _mm512_dpbusd_epi32(*pos_r, w0, x0);
                        *pos_r = _mm512_dpbusd_epi32(*pos_r, w1, x1);
                    }
                }
                let bias = _mm512_slli_epi32::<3>(_mm512_loadu_si512(b_ptr as *const __m512i));
                let xd = _mm512_loadu_ps(d_ptr);
                for (r, &pos_r) in pos.iter().enumerate() {
                    let isum = _mm512_sub_epi32(pos_r, bias);
                    let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd);
                    let prev = _mm512_load_ps(acc_buf.0[dp][r].as_ptr());
                    _mm512_store_ps(
                        acc_buf.0[dp][r].as_mut_ptr(),
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                    );
                }
            }
        }

        for dp in 0..p_cnt {
            let p = p0 + dp;
            let t0 = p * 16;
            let rem = (b - t0).min(16);
            let acc = [
                _mm512_load_ps(acc_buf.0[dp][0].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][1].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][2].as_ptr()),
                _mm512_load_ps(acc_buf.0[dp][3].as_ptr()),
            ];
            store_acc_4x16_512(&acc, dst, b, t0, rem);
        }
        p0 += p_cnt;
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hadd_halves_i32_512(v: __m512i) -> __m256i {
    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
unsafe fn make_pair_bcast_idx(lo_lane: i32, hi_lane: i32) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_set1_epi32(lo_lane), _mm256_set1_epi32(hi_lane))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_acc_4x16_partial_512(
    acc: &[__m512; 4],
    dst: *mut f32,
    b: usize,
    t0: usize,
    rem: usize,
    r_cnt: usize,
) {
    if rem == 16 {
        for (r, &acc_r) in acc.iter().enumerate().take(r_cnt) {
            _mm512_storeu_ps(dst.add(r * b + t0), acc_r);
        }
    } else {
        let mask = ((1u32 << rem) - 1) as __mmask16;
        for (r, &acc_r) in acc.iter().enumerate().take(r_cnt) {
            _mm512_mask_storeu_ps(dst.add(r * b + t0), mask, acc_r);
        }
    }
}

pub fn gemv_8rows_q4k(blocks: &[RepackedQ4KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    if nb == 0 {
        return [0.0; 8];
    }
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c`, đã giới hạn theo `nb`.
        return unsafe { gemv_8rows_q4k_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_8rows_q4k(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_8rows_q4k_vnni512(
    blocks: *const RepackedQ4KBlock8,
    x_blocks: *const BlockQ8_K,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let pair0 = make_pair_bcast_idx(0, 1);
    let pair1 = make_pair_bcast_idx(2, 3);
    let pair2 = make_pair_bcast_idx(4, 5);
    let pair3 = make_pair_bcast_idx(6, 7);
    let pairs = [pair0, pair1, pair2, pair3];
    let idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14);
    let idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        if blk_i + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(blocks.add(blk_i + 2) as *const i8);
        }
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);

        let mut sum_pos = _mm256_setzero_si256();
        let mut sum_mins = _mm256_setzero_si256();
        for p in 0..4 {
            let bp0 = (xb.bsums[4 * p] as i32 + xb.bsums[4 * p + 1] as i32) as i16;
            let bp1 = (xb.bsums[4 * p + 2] as i32 + xb.bsums[4 * p + 3] as i32) as i16;
            let bp_pair = (((bp1 as u16 as u32) << 16) | (bp0 as u16 as u32)) as i32;
            let m0 = _mm_loadl_epi64(blk.mins[2 * p].as_ptr() as *const __m128i);
            let m1 = _mm_loadl_epi64(blk.mins[2 * p + 1].as_ptr() as *const __m128i);
            let m16 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0, m1));
            sum_mins =
                _mm256_add_epi32(sum_mins, _mm256_madd_epi16(m16, _mm256_set1_epi32(bp_pair)));
        }

        for c in 0..4 {
            let x_lo_256 = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
            let x_hi_256 = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
            let x_lo_512 = _mm512_castsi256_si512(x_lo_256);
            let x_hi_512 = _mm512_castsi256_si512(x_hi_256);
            let mut acc_lo = _mm512_setzero_si512();
            let mut acc_hi = _mm512_setzero_si512();
            for (j, &pidx) in pairs.iter().enumerate() {
                let raw = _mm512_loadu_si512(blk.qs[c][2 * j].as_ptr() as *const __m512i);
                let w_lo = _mm512_and_si512(raw, mask_0f);
                let w_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), mask_0f);
                let x0 = _mm512_permutexvar_epi32(pidx, x_lo_512);
                let x1 = _mm512_permutexvar_epi32(pidx, x_hi_512);
                acc_lo = _mm512_dpbusd_epi32(acc_lo, w_lo, x0);
                acc_hi = _mm512_dpbusd_epi32(acc_hi, w_hi, x1);
            }
            let dot0 = hadd_halves_i32_512(acc_lo);
            let dot1 = hadd_halves_i32_512(acc_hi);
            let sc0 =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.sc[2 * c].as_ptr() as *const __m128i));
            let sc1 =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.sc[2 * c + 1].as_ptr() as *const __m128i));
            sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(dot0, sc0));
            sum_pos = _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(dot1, sc1));
        }

        let dm16 = _mm512_cvtph_ps(_mm256_loadu_si256(blk.dm_f16.as_ptr() as *const __m256i));
        let d_w = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_even, dm16));
        let dmin_w = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_odd, dm16));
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c`, đã giới hạn theo `nb`.
        return unsafe { gemv_8rows_q6k_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_8rows_q6k(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_8rows_q6k_vnni512(
    blocks: *const RepackedQ6KBlock8,
    x_blocks: *const BlockQ8_K,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);
    let pair0 = make_pair_bcast_idx(0, 1);
    let pair1 = make_pair_bcast_idx(2, 3);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        if blk_i + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(blocks.add(blk_i + 2) as *const i8);
        }
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);

        let mut sum_bsums = _mm256_setzero_si256();
        for p in 0..8 {
            let bs0 = xb.bsums[2 * p];
            let bs1 = xb.bsums[2 * p + 1];
            let bs_pair = (((bs1 as u16 as u32) << 16) | (bs0 as u16 as u32)) as i32;
            let s0 = _mm_loadl_epi64(blk.sc[2 * p].as_ptr() as *const __m128i);
            let s1 = _mm_loadl_epi64(blk.sc[2 * p + 1].as_ptr() as *const __m128i);
            let sc16 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(s0, s1));
            sum_bsums = _mm256_add_epi32(
                sum_bsums,
                _mm256_madd_epi16(sc16, _mm256_set1_epi32(bs_pair)),
            );
        }

        let mut sum_pos = _mm256_setzero_si256();
        for n_idx in 0..2 {
            let x_base = xb.qs.as_ptr().add(n_idx * 128);
            let sc_off = n_idx * 8;
            for is in 0..2 {
                let mut acc0 = _mm512_setzero_si512();
                let mut acc1 = _mm512_setzero_si512();
                let mut acc2 = _mm512_setzero_si512();
                let mut acc3 = _mm512_setzero_si512();
                let xv0 = _mm512_castsi256_si512(_mm256_castsi128_si256(_mm_loadu_si128(
                    x_base.add(is * 16) as *const __m128i,
                )));
                let xv1 = _mm512_castsi256_si512(_mm256_castsi128_si256(_mm_loadu_si128(
                    x_base.add(32 + is * 16) as *const __m128i,
                )));
                let xv2 = _mm512_castsi256_si512(_mm256_castsi128_si256(_mm_loadu_si128(
                    x_base.add(64 + is * 16) as *const __m128i,
                )));
                let xv3 = _mm512_castsi256_si512(_mm256_castsi128_si256(_mm_loadu_si128(
                    x_base.add(96 + is * 16) as *const __m128i,
                )));

                for (j, &pidx) in [pair0, pair1].iter().enumerate() {
                    let k4 = is * 4 + j * 2;
                    let ql_lo = _mm512_loadu_si512(blk.ql[n_idx][0][k4].as_ptr() as *const __m512i);
                    let ql_hi = _mm512_loadu_si512(blk.ql[n_idx][1][k4].as_ptr() as *const __m512i);
                    let qh_v = _mm512_loadu_si512(blk.qh[n_idx][k4].as_ptr() as *const __m512i);

                    let u1 = _mm512_or_si512(
                        _mm512_and_si512(ql_lo, mask_0f),
                        _mm512_and_si512(_mm512_slli_epi16::<4>(qh_v), mask_30),
                    );
                    let u2 = _mm512_or_si512(
                        _mm512_and_si512(ql_hi, mask_0f),
                        _mm512_and_si512(_mm512_slli_epi16::<2>(qh_v), mask_30),
                    );
                    let u3 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql_lo), mask_0f),
                        _mm512_and_si512(qh_v, mask_30),
                    );
                    let u4 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql_hi), mask_0f),
                        _mm512_and_si512(_mm512_srli_epi16::<2>(qh_v), mask_30),
                    );

                    acc0 = _mm512_dpbusd_epi32(acc0, u1, _mm512_permutexvar_epi32(pidx, xv0));
                    acc1 = _mm512_dpbusd_epi32(acc1, u2, _mm512_permutexvar_epi32(pidx, xv1));
                    acc2 = _mm512_dpbusd_epi32(acc2, u3, _mm512_permutexvar_epi32(pidx, xv2));
                    acc3 = _mm512_dpbusd_epi32(acc3, u4, _mm512_permutexvar_epi32(pidx, xv3));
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
                sum_pos =
                    _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(hadd_halves_i32_512(acc0), s0));
                sum_pos =
                    _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(hadd_halves_i32_512(acc1), s1));
                sum_pos =
                    _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(hadd_halves_i32_512(acc2), s2));
                sum_pos =
                    _mm256_add_epi32(sum_pos, _mm256_mullo_epi32(hadd_halves_i32_512(acc3), s3));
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c`, đã giới hạn theo `nb`.
        return unsafe { gemv_8rows_q8_0_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_8rows_q8_0(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_8rows_q8_0_vnni512(
    blocks: *const RepackedQ8_0Block8,
    x_blocks: *const BlockQ8_0,
    nb: usize,
) -> [f32; 8] {
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let sign_flip = _mm512_set1_epi8(-128i8);
    let pair0 = make_pair_bcast_idx(0, 1);
    let pair1 = make_pair_bcast_idx(2, 3);
    let pair2 = make_pair_bcast_idx(4, 5);
    let pair3 = make_pair_bcast_idx(6, 7);
    let pairs = [pair0, pair1, pair2, pair3];
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        if blk_i + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(blocks.add(blk_i + 2) as *const i8);
        }
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);

        let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let sum16 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_vec), ones_16);
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum16),
            _mm256_extracti128_si256::<1>(sum16),
        );
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let x_sum = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128::<4>(s64)));
        let bias = _mm256_set1_epi32(128 * x_sum);

        let x_512 = _mm512_castsi256_si512(x_vec);
        let mut acc = _mm512_setzero_si512();
        for (j, &pidx) in pairs.iter().enumerate() {
            let w_raw = _mm512_loadu_si512(blk.qs[2 * j].as_ptr() as *const __m512i);
            let w_u8 = _mm512_xor_si512(w_raw, sign_flip);
            acc = _mm512_dpbusd_epi32(acc, w_u8, _mm512_permutexvar_epi32(pidx, x_512));
        }
        let isum = _mm256_sub_epi32(hadd_halves_i32_512(acc), bias);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c`, đã giới hạn theo `nb`.
        return unsafe { gemv_8rows_q4_0_vnni512(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_8rows_q4_0(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_8rows_q4_0_vnni512(
    blocks: *const RepackedQ4_0Block8,
    x_blocks: *const BlockQ8_0,
    nb: usize,
) -> [f32; 8] {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let pair0 = make_pair_bcast_idx(0, 1);
    let pair1 = make_pair_bcast_idx(2, 3);
    let pair2 = make_pair_bcast_idx(4, 5);
    let pair3 = make_pair_bcast_idx(6, 7);
    let mut total = _mm256_setzero_ps();

    for blk_i in 0..nb {
        if blk_i + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(blocks.add(blk_i + 2) as *const i8);
        }
        let blk = &*blocks.add(blk_i);
        let xb = &*x_blocks.add(blk_i);

        let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let sum16 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_vec), ones_16);
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum16),
            _mm256_extracti128_si256::<1>(sum16),
        );
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let x_sum = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128::<4>(s64)));
        let bias = _mm256_set1_epi32(8 * x_sum);

        let x_512 = _mm512_castsi256_si512(x_vec);
        let mut acc = _mm512_setzero_si512();
        for (j, (pl, ph)) in [(pair0, pair2), (pair1, pair3)].iter().enumerate() {
            let raw = _mm512_loadu_si512(blk.qs[2 * j].as_ptr() as *const __m512i);
            let w_lo = _mm512_and_si512(raw, mask_0f);
            let w_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), mask_0f);
            acc = _mm512_dpbusd_epi32(acc, w_lo, _mm512_permutexvar_epi32(*pl, x_512));
            acc = _mm512_dpbusd_epi32(acc, w_hi, _mm512_permutexvar_epi32(*ph, x_512));
        }
        let isum = _mm256_sub_epi32(hadd_halves_i32_512(acc), bias);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c` và đã kiểm tra đầy đủ biên slice.
        unsafe {
            gemm_tile8_q4k_vnni512(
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
        return;
    }
    crate::ops::simd::avx2::gemm_tile8_q4k(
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

#[repr(align(64))]
struct Tile8Acc([[[f32; 16]; 4]; 8]);

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile8_q4k_vnni512(
    w_ptr: *const RepackedQ4KBlock8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w0 = [[[0i32; 4]; 8]; 4];
    let mut w1 = [[[0i32; 4]; 8]; 4];
    let mut facc = Tile8Acc([[[0.0f32; 16]; 4]; 8]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        for row_acc in facc.0.iter_mut().take(valid_rows) {
            for slot in row_acc.iter_mut().take(p_cnt) {
                *slot = [0.0f32; 16];
            }
        }

        for blk_i in 0..nb {
            if blk_i + 2 < nb {
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(blk_i + 2) as *const i8);
            }
            let blk = &*w_ptr.add(blk_i);
            for r_base in [0usize, 4] {
                if r_base >= valid_rows {
                    break;
                }
                let dm = _mm256_cvtph_ps(_mm_loadu_si128(
                    blk.dm_f16[r_base].as_ptr() as *const __m128i
                ));
                let mut dm_arr = [0.0f32; 8];
                _mm256_storeu_ps(dm_arr.as_mut_ptr(), dm);

                for c in 0..4 {
                    for k4 in 0..8 {
                        let raw = _mm_loadu_si128(blk.qs[c][k4][r_base].as_ptr() as *const __m128i);
                        _mm_storeu_si128(
                            w0[c][k4].as_mut_ptr() as *mut __m128i,
                            _mm_and_si128(raw, mask_0f_128),
                        );
                        _mm_storeu_si128(
                            w1[c][k4].as_mut_ptr() as *mut __m128i,
                            _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f_128),
                        );
                    }
                }

                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

                    let mut pos = [_mm512_setzero_si512(); 4];
                    for c in 0..4 {
                        let mut sub0 = [_mm512_setzero_si512(); 4];
                        for (k4, w0_k) in w0[c].iter().enumerate() {
                            let x0 =
                                _mm512_loadu_si512(p_ptr.add((c * 16 + k4) * 16) as *const __m512i);
                            for (sub_r, &w_val) in sub0.iter_mut().zip(w0_k.iter()) {
                                *sub_r = _mm512_dpbusd_epi32(*sub_r, _mm512_set1_epi32(w_val), x0);
                            }
                        }
                        let mut sub1 = [_mm512_setzero_si512(); 4];
                        for (k4, w1_k) in w1[c].iter().enumerate() {
                            let x1 = _mm512_loadu_si512(
                                p_ptr.add((c * 16 + 8 + k4) * 16) as *const __m512i
                            );
                            for (sub_r, &w_val) in sub1.iter_mut().zip(w1_k.iter()) {
                                *sub_r = _mm512_dpbusd_epi32(*sub_r, _mm512_set1_epi32(w_val), x1);
                            }
                        }
                        for r in 0..4 {
                            let sc0 = _mm512_set1_epi32(blk.sc[2 * c][r_base + r] as i32);
                            let sc1 = _mm512_set1_epi32(blk.sc[2 * c + 1][r_base + r] as i32);
                            pos[r] = _mm512_add_epi32(
                                pos[r],
                                _mm512_add_epi32(
                                    _mm512_mullo_epi32(sub0[r], sc0),
                                    _mm512_mullo_epi32(sub1[r], sc1),
                                ),
                            );
                        }
                    }

                    let mut sum_mins = [_mm512_setzero_si512(); 4];
                    for j in 0..8 {
                        let bp = _mm512_add_epi32(
                            _mm512_loadu_si512(b_ptr.add(2 * j * 16) as *const __m512i),
                            _mm512_loadu_si512(b_ptr.add((2 * j + 1) * 16) as *const __m512i),
                        );
                        for (r, sm_r) in sum_mins.iter_mut().enumerate() {
                            let mv = _mm512_set1_epi32(blk.mins[j][r_base + r] as i32);
                            *sm_r = _mm512_add_epi32(*sm_r, _mm512_mullo_epi32(mv, bp));
                        }
                    }

                    let xd = _mm512_loadu_ps(d_ptr);
                    for r in 0..4 {
                        let term = _mm512_fmsub_ps(
                            _mm512_set1_ps(dm_arr[2 * r]),
                            _mm512_cvtepi32_ps(pos[r]),
                            _mm512_mul_ps(
                                _mm512_set1_ps(dm_arr[2 * r + 1]),
                                _mm512_cvtepi32_ps(sum_mins[r]),
                            ),
                        );
                        let prev = _mm512_load_ps(facc.0[r_base + r][dp].as_ptr());
                        _mm512_store_ps(
                            facc.0[r_base + r][dp].as_mut_ptr(),
                            _mm512_fmadd_ps(xd, term, prev),
                        );
                    }
                }
            }
        }

        for r_base in [0usize, 4] {
            if r_base >= valid_rows {
                break;
            }
            let r_cnt = (valid_rows - r_base).min(4);
            for dp in 0..p_cnt {
                let t0 = (p0 + dp) * 16;
                let rem = (b - t0).min(16);
                let regs = [
                    _mm512_load_ps(facc.0[r_base][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 1][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 2][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 3][dp].as_ptr()),
                ];
                store_acc_4x16_partial_512(&regs, dst.add(r_base * b), b, t0, rem, r_cnt);
            }
        }
        p0 += p_cnt;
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c` và đã kiểm tra đầy đủ biên slice.
        unsafe {
            gemm_tile8_q6k_vnni512(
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
        return;
    }
    crate::ops::simd::avx2::gemm_tile8_q6k(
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
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile8_q6k_vnni512(
    w_ptr: *const RepackedQ6KBlock8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let mask_30_128 = _mm_set1_epi8(0x30);
    let n_panels = b.div_ceil(16);
    let mut w_q6 = [[[[[0i32; 4]; 4]; 4]; 2]; 2];
    let mut facc = Tile8Acc([[[0.0f32; 16]; 4]; 8]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        for row_acc in facc.0.iter_mut().take(valid_rows) {
            for slot in row_acc.iter_mut().take(p_cnt) {
                *slot = [0.0f32; 16];
            }
        }

        for blk_i in 0..nb {
            if blk_i + 2 < nb {
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(blk_i + 2) as *const i8);
            }
            let blk = &*w_ptr.add(blk_i);
            for r_base in [0usize, 4] {
                if r_base >= valid_rows {
                    break;
                }
                for (n_idx, w_n) in w_q6.iter_mut().enumerate() {
                    for (is, w_is) in w_n.iter_mut().enumerate() {
                        #[allow(clippy::needless_range_loop)]
                        for dk4 in 0..4 {
                            let k4 = is * 4 + dk4;
                            let ql0 = _mm_loadu_si128(
                                blk.ql[n_idx][0][k4][r_base].as_ptr() as *const __m128i
                            );
                            let ql1 = _mm_loadu_si128(
                                blk.ql[n_idx][1][k4][r_base].as_ptr() as *const __m128i
                            );
                            let qh = _mm_loadu_si128(
                                blk.qh[n_idx][k4][r_base].as_ptr() as *const __m128i
                            );
                            let ql0_lo = _mm_and_si128(ql0, mask_0f_128);
                            let ql1_lo = _mm_and_si128(ql1, mask_0f_128);
                            let ql0_hi = _mm_and_si128(_mm_srli_epi16::<4>(ql0), mask_0f_128);
                            let ql1_hi = _mm_and_si128(_mm_srli_epi16::<4>(ql1), mask_0f_128);
                            _mm_storeu_si128(
                                w_is[0][dk4].as_mut_ptr() as *mut __m128i,
                                _mm_or_si128(
                                    ql0_lo,
                                    _mm_and_si128(_mm_slli_epi16::<4>(qh), mask_30_128),
                                ),
                            );
                            _mm_storeu_si128(
                                w_is[1][dk4].as_mut_ptr() as *mut __m128i,
                                _mm_or_si128(
                                    ql1_lo,
                                    _mm_and_si128(_mm_slli_epi16::<2>(qh), mask_30_128),
                                ),
                            );
                            _mm_storeu_si128(
                                w_is[2][dk4].as_mut_ptr() as *mut __m128i,
                                _mm_or_si128(ql0_hi, _mm_and_si128(qh, mask_30_128)),
                            );
                            _mm_storeu_si128(
                                w_is[3][dk4].as_mut_ptr() as *mut __m128i,
                                _mm_or_si128(
                                    ql1_hi,
                                    _mm_and_si128(_mm_srli_epi16::<2>(qh), mask_30_128),
                                ),
                            );
                        }
                    }
                }

                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);

                    let mut sum_pos = [_mm512_setzero_si512(); 4];
                    for (n_idx, w_n) in w_q6.iter().enumerate() {
                        let k4_off = n_idx * 32;
                        let sc_off = n_idx * 8;
                        for (is, w_is) in w_n.iter().enumerate() {
                            for (s, w_s) in w_is.iter().enumerate() {
                                let mut dot = [_mm512_setzero_si512(); 4];
                                for (dk4, w_dk) in w_s.iter().enumerate() {
                                    let k4 = is * 4 + dk4;
                                    let x_vec = _mm512_loadu_si512(
                                        p_ptr.add((k4_off + s * 8 + k4) * 16) as *const __m512i,
                                    );
                                    for (dot_r, &w_val) in dot.iter_mut().zip(w_dk.iter()) {
                                        *dot_r = _mm512_dpbusd_epi32(
                                            *dot_r,
                                            _mm512_set1_epi32(w_val),
                                            x_vec,
                                        );
                                    }
                                }
                                let sb = sc_off + is + 2 * s;
                                let bsum32 = _mm512_slli_epi32::<5>(_mm512_loadu_si512(
                                    b_ptr.add(sb * 16) as *const __m512i,
                                ));
                                for r in 0..4 {
                                    let d_sub = _mm512_sub_epi32(dot[r], bsum32);
                                    let sc = _mm512_set1_epi32(blk.sc[sb][r_base + r] as i32);
                                    sum_pos[r] =
                                        _mm512_add_epi32(sum_pos[r], _mm512_mullo_epi32(d_sub, sc));
                                }
                            }
                        }
                    }

                    let xd = _mm512_loadu_ps(d_ptr);
                    for (r, &sp_r) in sum_pos.iter().enumerate() {
                        let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r_base + r]), xd);
                        let prev = _mm512_load_ps(facc.0[r_base + r][dp].as_ptr());
                        _mm512_store_ps(
                            facc.0[r_base + r][dp].as_mut_ptr(),
                            _mm512_fmadd_ps(_mm512_cvtepi32_ps(sp_r), d_eff, prev),
                        );
                    }
                }
            }
        }

        for r_base in [0usize, 4] {
            if r_base >= valid_rows {
                break;
            }
            let r_cnt = (valid_rows - r_base).min(4);
            for dp in 0..p_cnt {
                let t0 = (p0 + dp) * 16;
                let rem = (b - t0).min(16);
                let regs = [
                    _mm512_load_ps(facc.0[r_base][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 1][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 2][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 3][dp].as_ptr()),
                ];
                store_acc_4x16_partial_512(&regs, dst.add(r_base * b), b, t0, rem, r_cnt);
            }
        }
        p0 += p_cnt;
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c` và đã kiểm tra đầy đủ biên slice.
        unsafe {
            gemm_tile8_q8_0_vnni512(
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
        return;
    }
    crate::ops::simd::avx2::gemm_tile8_q8_0(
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
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile8_q8_0_vnni512(
    w_ptr: *const RepackedQ8_0Block8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let sign_flip_128 = _mm_set1_epi8(-128i8);
    let n_panels = b.div_ceil(16);
    let mut w_u8 = [[0i32; 4]; 8];
    let mut facc = Tile8Acc([[[0.0f32; 16]; 4]; 8]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        for row_acc in facc.0.iter_mut().take(valid_rows) {
            for slot in row_acc.iter_mut().take(p_cnt) {
                *slot = [0.0f32; 16];
            }
        }

        for blk_i in 0..nb {
            if blk_i + 2 < nb {
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(blk_i + 2) as *const i8);
            }
            let blk = &*w_ptr.add(blk_i);
            for r_base in [0usize, 4] {
                if r_base >= valid_rows {
                    break;
                }
                for (k4, w_dst) in w_u8.iter_mut().enumerate() {
                    let w128 = _mm_loadu_si128(blk.qs[k4][r_base].as_ptr() as *const __m128i);
                    _mm_storeu_si128(
                        w_dst.as_mut_ptr() as *mut __m128i,
                        _mm_xor_si128(w128, sign_flip_128),
                    );
                }

                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
                    let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 16);

                    let mut pos = [_mm512_setzero_si512(); 4];
                    for (k4, w_k) in w_u8.iter().enumerate() {
                        let x = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                        for (pos_r, &w_val) in pos.iter_mut().zip(w_k.iter()) {
                            *pos_r = _mm512_dpbusd_epi32(*pos_r, _mm512_set1_epi32(w_val), x);
                        }
                    }
                    let bias = _mm512_slli_epi32::<7>(_mm512_loadu_si512(b_ptr as *const __m512i));
                    let xd = _mm512_loadu_ps(d_ptr);
                    for (r, &pos_r) in pos.iter().enumerate() {
                        let isum = _mm512_sub_epi32(pos_r, bias);
                        let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r_base + r]), xd);
                        let prev = _mm512_load_ps(facc.0[r_base + r][dp].as_ptr());
                        _mm512_store_ps(
                            facc.0[r_base + r][dp].as_mut_ptr(),
                            _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                        );
                    }
                }
            }
        }

        for r_base in [0usize, 4] {
            if r_base >= valid_rows {
                break;
            }
            let r_cnt = (valid_rows - r_base).min(4);
            for dp in 0..p_cnt {
                let t0 = (p0 + dp) * 16;
                let rem = (b - t0).min(16);
                let regs = [
                    _mm512_load_ps(facc.0[r_base][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 1][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 2][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 3][dp].as_ptr()),
                ];
                store_acc_4x16_partial_512(&regs, dst.add(r_base * b), b, t0, rem, r_cnt);
            }
        }
        p0 += p_cnt;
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU có `avx512f/bw/vl/vnni + avx2 + fma + f16c` và đã kiểm tra đầy đủ biên slice.
        unsafe {
            gemm_tile8_q4_0_vnni512(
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
        return;
    }
    crate::ops::simd::avx2::gemm_tile8_q4_0(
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
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile8_q4_0_vnni512(
    w_ptr: *const RepackedQ4_0Block8,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w0 = [[0i32; 4]; 4];
    let mut w1 = [[0i32; 4]; 4];
    let mut facc = Tile8Acc([[[0.0f32; 16]; 4]; 8]);

    let mut p0 = 0usize;
    while p0 < n_panels {
        let p_cnt = (n_panels - p0).min(4);
        for row_acc in facc.0.iter_mut().take(valid_rows) {
            for slot in row_acc.iter_mut().take(p_cnt) {
                *slot = [0.0f32; 16];
            }
        }

        for blk_i in 0..nb {
            if blk_i + 2 < nb {
                _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(blk_i + 2) as *const i8);
            }
            let blk = &*w_ptr.add(blk_i);
            for r_base in [0usize, 4] {
                if r_base >= valid_rows {
                    break;
                }
                for k4 in 0..4 {
                    let raw = _mm_loadu_si128(blk.qs[k4][r_base].as_ptr() as *const __m128i);
                    _mm_storeu_si128(
                        w0[k4].as_mut_ptr() as *mut __m128i,
                        _mm_and_si128(raw, mask_0f_128),
                    );
                    _mm_storeu_si128(
                        w1[k4].as_mut_ptr() as *mut __m128i,
                        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f_128),
                    );
                }

                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (8 * 16));
                    let d_ptr = panel_d.add((p * nb + blk_i) * 16);
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 16);

                    let mut pos = [_mm512_setzero_si512(); 4];
                    for k4 in 0..4 {
                        let x0 = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                        let x1 = _mm512_loadu_si512(p_ptr.add((4 + k4) * 16) as *const __m512i);
                        for r in 0..4 {
                            pos[r] = _mm512_dpbusd_epi32(pos[r], _mm512_set1_epi32(w0[k4][r]), x0);
                            pos[r] = _mm512_dpbusd_epi32(pos[r], _mm512_set1_epi32(w1[k4][r]), x1);
                        }
                    }
                    let bias = _mm512_slli_epi32::<3>(_mm512_loadu_si512(b_ptr as *const __m512i));
                    let xd = _mm512_loadu_ps(d_ptr);
                    for (r, &pos_r) in pos.iter().enumerate() {
                        let isum = _mm512_sub_epi32(pos_r, bias);
                        let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r_base + r]), xd);
                        let prev = _mm512_load_ps(facc.0[r_base + r][dp].as_ptr());
                        _mm512_store_ps(
                            facc.0[r_base + r][dp].as_mut_ptr(),
                            _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                        );
                    }
                }
            }
        }

        for r_base in [0usize, 4] {
            if r_base >= valid_rows {
                break;
            }
            let r_cnt = (valid_rows - r_base).min(4);
            for dp in 0..p_cnt {
                let t0 = (p0 + dp) * 16;
                let rem = (b - t0).min(16);
                let regs = [
                    _mm512_load_ps(facc.0[r_base][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 1][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 2][dp].as_ptr()),
                    _mm512_load_ps(facc.0[r_base + 3][dp].as_ptr()),
                ];
                store_acc_4x16_partial_512(&regs, dst.add(r_base * b), b, t0, rem, r_cnt);
            }
        }
        p0 += p_cnt;
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_round_clamp_127(v: __m512, id_v: __m512) -> __m512i {
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let half = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);
    let neg127 = _mm512_set1_ps(-127.0);
    let pos127 = _mm512_set1_ps(127.0);

    let scaled = _mm512_mul_ps(v, id_v);
    let ax = _mm512_and_ps(scaled, abs_mask);
    let t = _mm512_roundscale_ps::<0x0B>(ax);
    let frac = _mm512_sub_ps(ax, t);
    let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(frac, half);
    let mag = _mm512_mask_add_ps(t, up, t, one);
    let signed = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_castps_si512(mag),
        _mm512_and_si512(_mm512_castps_si512(scaled), sign_mask),
    ));
    let clamped = _mm512_min_ps(_mm512_max_ps(signed, neg127), pos127);
    _mm512_cvttps_epi32(clamped)
}

pub fn quantize_block_q8_k(src: &[f32; 256]) -> BlockQ8_K {
    // SAFETY: `ops/simd/mod.rs` chỉ gọi hàm này khi CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { quantize_block_q8_k_avx512(src) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn quantize_block_q8_k_avx512(src: &[f32; 256]) -> BlockQ8_K {
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ptr = src.as_ptr();
    let mut m0 = _mm512_setzero_ps();
    let mut m1 = _mm512_setzero_ps();
    let mut j = 0usize;
    while j < 16 {
        let v0 = _mm512_loadu_ps(ptr.add(j * 16));
        let v1 = _mm512_loadu_ps(ptr.add((j + 1) * 16));
        if (_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0) | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1))
            != 0
        {
            return crate::ops::simd::scalar::quantize_block_q8_k(src);
        }
        m0 = _mm512_max_ps(m0, _mm512_and_ps(v0, abs_mask));
        m1 = _mm512_max_ps(m1, _mm512_and_ps(v1, abs_mask));
        j += 2;
    }
    let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
    if !amax.is_finite() {
        return crate::ops::simd::scalar::quantize_block_q8_k(src);
    }
    if amax == 0.0 {
        return BlockQ8_K::default();
    }

    let d = amax / 127.0;
    let id_v = _mm512_set1_ps(1.0 / d);
    let mut qs = [0i8; 256];
    let mut bsums = [0i16; 16];
    for (j, bsum_slot) in bsums.iter_mut().enumerate() {
        let v = _mm512_loadu_ps(ptr.add(j * 16));
        let qi32 = avx512_round_clamp_127(v, id_v);
        _mm_storeu_si128(
            qs.as_mut_ptr().add(j * 16) as *mut __m128i,
            _mm512_cvtsepi32_epi8(qi32),
        );
        *bsum_slot = _mm512_reduce_add_epi32(qi32) as i16;
    }
    BlockQ8_K { qs, bsums, d }
}

pub fn quantize_block_q8_0(src: &[f32; 32]) -> BlockQ8_0 {
    // SAFETY: `ops/simd/mod.rs` chỉ gọi hàm này khi CPU có `avx512f/bw/vl + fma + f16c`.
    unsafe { quantize_block_q8_0_avx512(src) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn quantize_block_q8_0_avx512(src: &[f32; 32]) -> BlockQ8_0 {
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ptr = src.as_ptr();
    let v0 = _mm512_loadu_ps(ptr);
    let v1 = _mm512_loadu_ps(ptr.add(16));
    if (_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0) | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1))
        != 0
    {
        return crate::ops::simd::scalar::quantize_block_q8_0(src);
    }
    let amax = _mm512_reduce_max_ps(_mm512_max_ps(
        _mm512_and_ps(v0, abs_mask),
        _mm512_and_ps(v1, abs_mask),
    ));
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
    let id_v = _mm512_set1_ps(1.0 / d);
    let q0 = avx512_round_clamp_127(v0, id_v);
    let q1 = avx512_round_clamp_127(v1, id_v);
    let mut qs = [0i8; 32];
    _mm_storeu_si128(qs.as_mut_ptr() as *mut __m128i, _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128(
        qs.as_mut_ptr().add(16) as *mut __m128i,
        _mm512_cvtsepi32_epi8(q1),
    );
    BlockQ8_0 { qs, d }
}

pub fn rmsnorm_scale_slice(x: &[f32], w: &[f32], inv: f64, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    // SAFETY: `ops/simd/mod.rs` đảm bảo CPU có `avx512f/bw/vl + fma + f16c` và `n` bị chặn bởi 3 slice.
    unsafe { rmsnorm_scale_slice_avx512(x.as_ptr(), w.as_ptr(), inv, out.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn rmsnorm_scale_slice_avx512(
    x: *const f32,
    w: *const f32,
    inv: f64,
    out: *mut f32,
    n: usize,
) {
    let vinv = _mm512_set1_pd(inv);
    let mut i = 0usize;
    while i + 16 <= n {
        let n0 = _mm512_cvtpd_ps(_mm512_mul_pd(
            _mm512_cvtps_pd(_mm256_loadu_ps(x.add(i))),
            vinv,
        ));
        let n1 = _mm512_cvtpd_ps(_mm512_mul_pd(
            _mm512_cvtps_pd(_mm256_loadu_ps(x.add(i + 8))),
            vinv,
        ));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(n0, _mm256_loadu_ps(w.add(i))));
        _mm256_storeu_ps(
            out.add(i + 8),
            _mm256_mul_ps(n1, _mm256_loadu_ps(w.add(i + 8))),
        );
        i += 16;
    }
    while i + 8 <= n {
        let n0 = _mm512_cvtpd_ps(_mm512_mul_pd(
            _mm512_cvtps_pd(_mm256_loadu_ps(x.add(i))),
            vinv,
        ));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(n0, _mm256_loadu_ps(w.add(i))));
        i += 8;
    }
    while i < n {
        *out.add(i) = (*x.add(i) as f64 * inv) as f32 * *w.add(i);
        i += 1;
    }
}

pub fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    // SAFETY: `ops/simd/mod.rs` đảm bảo CPU có `avx512f/bw/vl + fma + f16c` và `n` bị chặn bởi 3 slice.
    unsafe { swiglu_slice_avx512(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp_neg_half8_avx512(g8: __m256) -> __m256 {
    let gd = _mm512_cvtps_pd(g8);
    let ud = _mm512_min_pd(
        _mm512_max_pd(
            _mm512_sub_pd(_mm512_setzero_pd(), gd),
            _mm512_set1_pd(-105.0),
        ),
        _mm512_set1_pd(105.0),
    );
    let nd =
        _mm512_roundscale_pd::<0x08>(_mm512_mul_pd(ud, _mm512_set1_pd(core::f64::consts::LOG2_E)));
    let ln2_hi_val = f64::from_bits(0x3fe6_2e42_fefa_0000);
    let ln2_lo_val = core::f64::consts::LN_2 - ln2_hi_val;
    let r = _mm512_fnmadd_pd(
        nd,
        _mm512_set1_pd(ln2_lo_val),
        _mm512_fnmadd_pd(nd, _mm512_set1_pd(ln2_hi_val), ud),
    );
    let one_d = _mm512_set1_pd(1.0);
    let mut p = _mm512_fmadd_pd(
        _mm512_set1_pd(1.0 / 362_880.0),
        r,
        _mm512_set1_pd(1.0 / 40_320.0),
    );
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5_040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, one_d);
    p = _mm512_fmadd_pd(p, r, one_d);
    let expd = _mm512_scalef_pd(p, nd);
    _mm512_cvtpd_ps(expd)
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn swiglu_slice_avx512(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    let one = _mm512_set1_ps(1.0);

    let mut i = 0usize;
    while i + 16 <= n {
        let g = _mm512_loadu_ps(gate.add(i));
        let u_val = _mm512_loadu_ps(up.add(i));
        let chk = _mm512_sub_ps(_mm512_sub_ps(g, g), _mm512_sub_ps(u_val, u_val));
        if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(chk, chk) != 0 {
            for k in 0..16 {
                let gk = *gate.add(i + k);
                *out.add(i + k) = (gk / (1.0 + (-gk).exp())) * *up.add(i + k);
            }
            i += 16;
            continue;
        }
        let exp_lo = exp_neg_half8_avx512(_mm512_castps512_ps256(g));
        let exp_hi = exp_neg_half8_avx512(_mm512_extractf32x8_ps::<1>(g));
        let exp_u = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(exp_lo), exp_hi);
        let silu_g = _mm512_div_ps(g, _mm512_add_ps(one, exp_u));
        _mm512_storeu_ps(out.add(i), _mm512_mul_ps(silu_g, u_val));
        i += 16;
    }
    while i < n {
        let gk = *gate.add(i);
        *out.add(i) = (gk / (1.0 + (-gk).exp())) * *up.add(i);
        i += 1;
    }
}

#[repr(align(64))]
struct TileGroupAcc([[[f32; 16]; 4]; 32]);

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
    if nb == 0 || b == 0 || n_tiles == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        blocks.len() >= n_tiles * nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst.len() >= n_tiles * 4 * b
    );
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + avx2 + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_mtile4_q4k_vnni512(
                blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                n_tiles,
                dst.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_mtile4_q4k(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn accum_dst_512(dst: *mut f32, is_first: bool, val: __m512, rem: usize) {
    if rem == 16 {
        if is_first {
            _mm512_storeu_ps(dst, val);
        } else {
            let prev = _mm512_loadu_ps(dst);
            _mm512_storeu_ps(dst, _mm512_add_ps(prev, val));
        }
    } else {
        let mask = ((1u32 << rem) - 1) as __mmask16;
        if is_first {
            _mm512_mask_storeu_ps(dst, mask, val);
        } else {
            let prev = _mm512_maskz_loadu_ps(mask, dst);
            _mm512_mask_storeu_ps(dst, mask, _mm512_add_ps(prev, val));
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_mtile4_q4k_vnni512(
    w_ptr: *const RepackedQ4KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: *mut f32,
) {
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let mask_ffff = _mm512_set1_epi32(0x0000_FFFF);
    let n_panels = b.div_ceil(16);
    // Transposed layout [c][k4][r] keeps innermost loop strictly register-resident (<= 19 live ZMMs).
    let mut w0_t = [[[0i32; 4]; 8]; 4];
    let mut w1_t = [[[0i32; 4]; 8]; 4];

    let mut t0 = 0usize;
    while t0 < n_tiles {
        let ct = (n_tiles - t0).min(8);
        for blk_i in 0..nb {
            let is_first = blk_i == 0;
            for dt in 0..ct {
                let tile_idx = t0 + dt;
                if blk_i + 1 < nb {
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(tile_idx * nb + blk_i + 1) as *const i8);
                }
                let blk = &*w_ptr.add(tile_idx * nb + blk_i);
                let dm = _mm256_cvtph_ps(_mm_loadu_si128(blk.dm_f16.as_ptr() as *const __m128i));
                let mut dm_arr = [0.0f32; 8];
                _mm256_storeu_ps(dm_arr.as_mut_ptr(), dm);

                for c in 0..4 {
                    for r in 0..4 {
                        let raw = _mm256_loadu_si256(blk.qs[c * 4 + r].as_ptr() as *const __m256i);
                        let mut lo = [0i32; 8];
                        let mut hi = [0i32; 8];
                        _mm256_storeu_si256(
                            lo.as_mut_ptr() as *mut __m256i,
                            _mm256_and_si256(raw, mask_0f_256),
                        );
                        _mm256_storeu_si256(
                            hi.as_mut_ptr() as *mut __m256i,
                            _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f_256),
                        );
                        for k4 in 0..8 {
                            w0_t[c][k4][r] = lo[k4];
                            w1_t[c][k4][r] = hi[k4];
                        }
                    }
                }

                let mut mins_pair = [0i32; 16];
                for r in 0..4 {
                    for k in 0..4 {
                        mins_pair[r * 4 + k] =
                            (blk.mins[r][2 * k] as i32) | ((blk.mins[r][2 * k + 1] as i32) << 16);
                    }
                }

                let row_dst = dst.add(tile_idx * 4 * b);
                let mut p = 0usize;
                while p + 2 <= n_panels {
                    let pa_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let pb_ptr = panel_i32.add(((p + 1) * nb + blk_i) * (64 * 16));
                    let mut pos_a = [_mm512_setzero_si512(); 4];
                    let mut pos_b = [_mm512_setzero_si512(); 4];

                    for c in 0..4 {
                        let mut sub_a = [_mm512_setzero_si512(); 4];
                        let mut sub_b = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let off0 = (c * 16 + k4) * 16;
                            let x0_a = _mm512_loadu_si512(pa_ptr.add(off0) as *const __m512i);
                            let x0_b = _mm512_loadu_si512(pb_ptr.add(off0) as *const __m512i);
                            for r in 0..4 {
                                let w0 = _mm512_set1_epi32(w0_t[c][k4][r]);
                                sub_a[r] = _mm512_dpbusd_epi32(sub_a[r], w0, x0_a);
                                sub_b[r] = _mm512_dpbusd_epi32(sub_b[r], w0, x0_b);
                            }
                        }
                        for r in 0..4 {
                            let sc0 = _mm512_set1_epi32(blk.sc[r][2 * c] as i32);
                            pos_a[r] =
                                _mm512_add_epi32(pos_a[r], _mm512_mullo_epi32(sub_a[r], sc0));
                            pos_b[r] =
                                _mm512_add_epi32(pos_b[r], _mm512_mullo_epi32(sub_b[r], sc0));
                        }

                        sub_a = [_mm512_setzero_si512(); 4];
                        sub_b = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let off1 = (c * 16 + 8 + k4) * 16;
                            let x1_a = _mm512_loadu_si512(pa_ptr.add(off1) as *const __m512i);
                            let x1_b = _mm512_loadu_si512(pb_ptr.add(off1) as *const __m512i);
                            for r in 0..4 {
                                let w1 = _mm512_set1_epi32(w1_t[c][k4][r]);
                                sub_a[r] = _mm512_dpbusd_epi32(sub_a[r], w1, x1_a);
                                sub_b[r] = _mm512_dpbusd_epi32(sub_b[r], w1, x1_b);
                            }
                        }
                        for r in 0..4 {
                            let sc1 = _mm512_set1_epi32(blk.sc[r][2 * c + 1] as i32);
                            pos_a[r] =
                                _mm512_add_epi32(pos_a[r], _mm512_mullo_epi32(sub_a[r], sc1));
                            pos_b[r] =
                                _mm512_add_epi32(pos_b[r], _mm512_mullo_epi32(sub_b[r], sc1));
                        }
                    }

                    let ba_ptr = panel_bsum.add((p * nb + blk_i) * 256);
                    let bb_ptr = panel_bsum.add(((p + 1) * nb + blk_i) * 256);
                    let mut sm_a = [_mm512_setzero_si512(); 4];
                    let mut sm_b = [_mm512_setzero_si512(); 4];
                    for k in 0..4 {
                        let bpa0 = _mm512_add_epi32(
                            _mm512_loadu_si512(ba_ptr.add((4 * k) * 16) as *const __m512i),
                            _mm512_loadu_si512(ba_ptr.add((4 * k + 1) * 16) as *const __m512i),
                        );
                        let bpa1 = _mm512_add_epi32(
                            _mm512_loadu_si512(ba_ptr.add((4 * k + 2) * 16) as *const __m512i),
                            _mm512_loadu_si512(ba_ptr.add((4 * k + 3) * 16) as *const __m512i),
                        );
                        let bpa = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(bpa1),
                            _mm512_and_si512(bpa0, mask_ffff),
                        );
                        let bpb0 = _mm512_add_epi32(
                            _mm512_loadu_si512(bb_ptr.add((4 * k) * 16) as *const __m512i),
                            _mm512_loadu_si512(bb_ptr.add((4 * k + 1) * 16) as *const __m512i),
                        );
                        let bpb1 = _mm512_add_epi32(
                            _mm512_loadu_si512(bb_ptr.add((4 * k + 2) * 16) as *const __m512i),
                            _mm512_loadu_si512(bb_ptr.add((4 * k + 3) * 16) as *const __m512i),
                        );
                        let bpb = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(bpb1),
                            _mm512_and_si512(bpb0, mask_ffff),
                        );
                        for r in 0..4 {
                            let mp = _mm512_set1_epi32(mins_pair[r * 4 + k]);
                            sm_a[r] = _mm512_add_epi32(sm_a[r], _mm512_madd_epi16(bpa, mp));
                            sm_b[r] = _mm512_add_epi32(sm_b[r], _mm512_madd_epi16(bpb, mp));
                        }
                    }

                    let xd_a = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    let xd_b = _mm512_loadu_ps(panel_d.add(((p + 1) * nb + blk_i) * 16));
                    let col_a = p * 16;
                    let col_b = (p + 1) * 16;
                    let rem_b = (b - col_b).min(16);
                    for r in 0..4 {
                        let dw = _mm512_set1_ps(dm_arr[r * 2]);
                        let dmw = _mm512_set1_ps(dm_arr[r * 2 + 1]);
                        let term_a = _mm512_mul_ps(
                            xd_a,
                            _mm512_fmsub_ps(
                                dw,
                                _mm512_cvtepi32_ps(pos_a[r]),
                                _mm512_mul_ps(dmw, _mm512_cvtepi32_ps(sm_a[r])),
                            ),
                        );
                        let term_b = _mm512_mul_ps(
                            xd_b,
                            _mm512_fmsub_ps(
                                dw,
                                _mm512_cvtepi32_ps(pos_b[r]),
                                _mm512_mul_ps(dmw, _mm512_cvtepi32_ps(sm_b[r])),
                            ),
                        );
                        accum_dst_512(row_dst.add(r * b + col_a), is_first, term_a, 16);
                        accum_dst_512(row_dst.add(r * b + col_b), is_first, term_b, rem_b);
                    }
                    p += 2;
                }

                if p < n_panels {
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let mut pos = [_mm512_setzero_si512(); 4];
                    for c in 0..4 {
                        let mut sub0 = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let x0 =
                                _mm512_loadu_si512(p_ptr.add((c * 16 + k4) * 16) as *const __m512i);
                            for r in 0..4 {
                                sub0[r] = _mm512_dpbusd_epi32(
                                    sub0[r],
                                    _mm512_set1_epi32(w0_t[c][k4][r]),
                                    x0,
                                );
                            }
                        }
                        for r in 0..4 {
                            let sc0 = _mm512_set1_epi32(blk.sc[r][2 * c] as i32);
                            pos[r] = _mm512_add_epi32(pos[r], _mm512_mullo_epi32(sub0[r], sc0));
                        }
                        let mut sub1 = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let x1 = _mm512_loadu_si512(
                                p_ptr.add((c * 16 + 8 + k4) * 16) as *const __m512i
                            );
                            for r in 0..4 {
                                sub1[r] = _mm512_dpbusd_epi32(
                                    sub1[r],
                                    _mm512_set1_epi32(w1_t[c][k4][r]),
                                    x1,
                                );
                            }
                        }
                        for r in 0..4 {
                            let sc1 = _mm512_set1_epi32(blk.sc[r][2 * c + 1] as i32);
                            pos[r] = _mm512_add_epi32(pos[r], _mm512_mullo_epi32(sub1[r], sc1));
                        }
                    }
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);
                    let mut sm = [_mm512_setzero_si512(); 4];
                    for k in 0..4 {
                        let bp0 = _mm512_add_epi32(
                            _mm512_loadu_si512(b_ptr.add((4 * k) * 16) as *const __m512i),
                            _mm512_loadu_si512(b_ptr.add((4 * k + 1) * 16) as *const __m512i),
                        );
                        let bp1 = _mm512_add_epi32(
                            _mm512_loadu_si512(b_ptr.add((4 * k + 2) * 16) as *const __m512i),
                            _mm512_loadu_si512(b_ptr.add((4 * k + 3) * 16) as *const __m512i),
                        );
                        let bp = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(bp1),
                            _mm512_and_si512(bp0, mask_ffff),
                        );
                        for r in 0..4 {
                            let mp = _mm512_set1_epi32(mins_pair[r * 4 + k]);
                            sm[r] = _mm512_add_epi32(sm[r], _mm512_madd_epi16(bp, mp));
                        }
                    }
                    let xd = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    let col = p * 16;
                    let rem = (b - col).min(16);
                    for r in 0..4 {
                        let term = _mm512_mul_ps(
                            xd,
                            _mm512_fmsub_ps(
                                _mm512_set1_ps(dm_arr[r * 2]),
                                _mm512_cvtepi32_ps(pos[r]),
                                _mm512_mul_ps(
                                    _mm512_set1_ps(dm_arr[r * 2 + 1]),
                                    _mm512_cvtepi32_ps(sm[r]),
                                ),
                            ),
                        );
                        accum_dst_512(row_dst.add(r * b + col), is_first, term, rem);
                    }
                }
            }
        }
        t0 += ct;
    }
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
    if nb == 0 || b == 0 || n_tiles == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        blocks.len() >= n_tiles * nb
            && panel_i32.len() >= n_panels * nb * 64 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 256
            && dst.len() >= n_tiles * 4 * b
    );
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + avx2 + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_mtile4_q6k_vnni512(
                blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                n_tiles,
                dst.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_mtile4_q6k(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_mtile4_q6k_vnni512(
    w_ptr: *const RepackedQ6KBlock4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: *mut f32,
) {
    let n_panels = b.div_ceil(16);
    let mut u_buf = UnpackedQ6K([[[[0i32; 8]; 4]; 4]; 2]);

    let mut t0 = 0usize;
    while t0 < n_tiles {
        let ct = (n_tiles - t0).min(8);
        for blk_i in 0..nb {
            let is_first = blk_i == 0;
            for dt in 0..ct {
                let tile_idx = t0 + dt;
                if blk_i + 1 < nb {
                    _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(tile_idx * nb + blk_i + 1) as *const i8);
                }
                let blk = &*w_ptr.add(tile_idx * nb + blk_i);
                for n_idx in 0..2 {
                    for r in 0..4 {
                        unpack_q6k_row_avx2(
                            &blk.ql[n_idx * 4 + r],
                            &blk.qh[n_idx * 4 + r],
                            &mut u_buf.0[n_idx][r],
                        );
                    }
                }

                let row_dst = dst.add(tile_idx * 4 * b);
                let mut p = 0usize;
                while p + 2 <= n_panels {
                    let pa_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let pb_ptr = panel_i32.add(((p + 1) * nb + blk_i) * (64 * 16));
                    let ba_ptr = panel_bsum.add((p * nb + blk_i) * 256);
                    let bb_ptr = panel_bsum.add(((p + 1) * nb + blk_i) * 256);
                    let mut sum_a = [_mm512_setzero_si512(); 4];
                    let mut sum_b = [_mm512_setzero_si512(); 4];

                    for n_idx in 0..2 {
                        let k4_off = n_idx * 32;
                        let sc_off = n_idx * 8;
                        for g in 0..4 {
                            for is in 0..2 {
                                let base_k4 = k4_off + g * 8 + is * 4;
                                let mut sub_a = [_mm512_setzero_si512(); 4];
                                let mut sub_b = [_mm512_setzero_si512(); 4];
                                for k4 in 0..4 {
                                    let xa = _mm512_loadu_si512(
                                        pa_ptr.add((base_k4 + k4) * 16) as *const __m512i
                                    );
                                    let xb = _mm512_loadu_si512(
                                        pb_ptr.add((base_k4 + k4) * 16) as *const __m512i
                                    );
                                    for r in 0..4 {
                                        let wv =
                                            _mm512_set1_epi32(u_buf.0[n_idx][r][g][is * 4 + k4]);
                                        sub_a[r] = _mm512_dpbusd_epi32(sub_a[r], wv, xa);
                                        sub_b[r] = _mm512_dpbusd_epi32(sub_b[r], wv, xb);
                                    }
                                }
                                let sb = sc_off + g * 2 + is;
                                let bsa = _mm512_slli_epi32::<5>(_mm512_loadu_si512(
                                    ba_ptr.add(sb * 16) as *const __m512i,
                                ));
                                let bsb = _mm512_slli_epi32::<5>(_mm512_loadu_si512(
                                    bb_ptr.add(sb * 16) as *const __m512i,
                                ));
                                for r in 0..4 {
                                    let scv = _mm512_set1_epi32(blk.sc[r][sb] as i32);
                                    sum_a[r] = _mm512_add_epi32(
                                        sum_a[r],
                                        _mm512_mullo_epi32(_mm512_sub_epi32(sub_a[r], bsa), scv),
                                    );
                                    sum_b[r] = _mm512_add_epi32(
                                        sum_b[r],
                                        _mm512_mullo_epi32(_mm512_sub_epi32(sub_b[r], bsb), scv),
                                    );
                                }
                            }
                        }
                    }

                    let xd_a = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    let xd_b = _mm512_loadu_ps(panel_d.add(((p + 1) * nb + blk_i) * 16));
                    let col_a = p * 16;
                    let col_b = (p + 1) * 16;
                    let rem_b = (b - col_b).min(16);
                    for r in 0..4 {
                        let dw = _mm512_set1_ps(blk.d_w[r]);
                        let term_a =
                            _mm512_mul_ps(_mm512_mul_ps(dw, xd_a), _mm512_cvtepi32_ps(sum_a[r]));
                        let term_b =
                            _mm512_mul_ps(_mm512_mul_ps(dw, xd_b), _mm512_cvtepi32_ps(sum_b[r]));
                        accum_dst_512(row_dst.add(r * b + col_a), is_first, term_a, 16);
                        accum_dst_512(row_dst.add(r * b + col_b), is_first, term_b, rem_b);
                    }
                    p += 2;
                }

                if p < n_panels {
                    let p_ptr = panel_i32.add((p * nb + blk_i) * (64 * 16));
                    let b_ptr = panel_bsum.add((p * nb + blk_i) * 256);
                    let mut sum_pos = [_mm512_setzero_si512(); 4];
                    for n_idx in 0..2 {
                        let k4_off = n_idx * 32;
                        let sc_off = n_idx * 8;
                        for g in 0..4 {
                            for is in 0..2 {
                                let base_k4 = k4_off + g * 8 + is * 4;
                                let mut sub = [_mm512_setzero_si512(); 4];
                                for k4 in 0..4 {
                                    let x_16 = _mm512_loadu_si512(
                                        p_ptr.add((base_k4 + k4) * 16) as *const __m512i
                                    );
                                    for (r, u_r) in u_buf.0[n_idx].iter().enumerate() {
                                        sub[r] = _mm512_dpbusd_epi32(
                                            sub[r],
                                            _mm512_set1_epi32(u_r[g][is * 4 + k4]),
                                            x_16,
                                        );
                                    }
                                }
                                let sb = sc_off + g * 2 + is;
                                let bs32 = _mm512_slli_epi32::<5>(_mm512_loadu_si512(
                                    b_ptr.add(sb * 16) as *const __m512i,
                                ));
                                for (r, sp_r) in sum_pos.iter_mut().enumerate() {
                                    let scv = _mm512_set1_epi32(blk.sc[r][sb] as i32);
                                    *sp_r = _mm512_add_epi32(
                                        *sp_r,
                                        _mm512_mullo_epi32(_mm512_sub_epi32(sub[r], bs32), scv),
                                    );
                                }
                            }
                        }
                    }
                    let xd = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    let col = p * 16;
                    let rem = (b - col).min(16);
                    for (r, &sp_r) in sum_pos.iter().enumerate() {
                        let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd);
                        let term = _mm512_mul_ps(d_eff, _mm512_cvtepi32_ps(sp_r));
                        accum_dst_512(row_dst.add(r * b + col), is_first, term, rem);
                    }
                }
            }
        }
        t0 += ct;
    }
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
    if nb == 0 || b == 0 || n_tiles == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        blocks.len() >= n_tiles * nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst.len() >= n_tiles * 4 * b
    );
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + avx2 + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_mtile4_q8_0_vnni512(
                blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                n_tiles,
                dst.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_mtile4_q8_0(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_mtile4_q8_0_vnni512(
    w_ptr: *const RepackedQ8_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: *mut f32,
) {
    let flip = _mm256_set1_epi8(-128i8);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ8([[0i32; 8]; 4]);
    let mut acc_buf = TileGroupAcc([[[0.0f32; 16]; 4]; 32]);

    let mut t0 = 0usize;
    while t0 < n_tiles {
        let ct = (n_tiles - t0).min(8);
        let mut p0 = 0usize;
        while p0 < n_panels {
            let p_cnt = (n_panels - p0).min(4);
            for row_acc in acc_buf.0.iter_mut().take(ct * 4) {
                for slot in row_acc.iter_mut().take(p_cnt) {
                    *slot = [0.0f32; 16];
                }
            }

            for blk_i in 0..nb {
                let mut xd_arr = [_mm512_setzero_ps(); 4];
                let mut bias_arr = [_mm512_setzero_si512(); 4];
                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    xd_arr[dp] = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    bias_arr[dp] = _mm512_slli_epi32::<7>(_mm512_loadu_si512(
                        panel_bsum.add((p * nb + blk_i) * 16) as *const __m512i,
                    ));
                }

                for dt in 0..ct {
                    let tile_idx = t0 + dt;
                    if blk_i + 2 < nb {
                        _mm_prefetch::<_MM_HINT_T0>(
                            w_ptr.add(tile_idx * nb + blk_i + 2) as *const i8
                        );
                    }
                    let blk = &*w_ptr.add(tile_idx * nb + blk_i);
                    for r in 0..4 {
                        let qv = _mm256_loadu_si256(blk.qs[r].as_ptr() as *const __m256i);
                        _mm256_store_si256(
                            w_buf.0[r].as_mut_ptr() as *mut __m256i,
                            _mm256_xor_si256(qv, flip),
                        );
                    }

                    let row_base = dt * 4;
                    let mut dp = 0usize;
                    while dp + 2 <= p_cnt {
                        let pa_ptr = panel_i32.add(((p0 + dp) * nb + blk_i) * (8 * 16));
                        let pb_ptr = panel_i32.add(((p0 + dp + 1) * nb + blk_i) * (8 * 16));
                        let mut pos_a = [_mm512_setzero_si512(); 4];
                        let mut pos_b = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let xa = _mm512_loadu_si512(pa_ptr.add(k4 * 16) as *const __m512i);
                            let xb = _mm512_loadu_si512(pb_ptr.add(k4 * 16) as *const __m512i);
                            for r in 0..4 {
                                let wv = _mm512_set1_epi32(w_buf.0[r][k4]);
                                pos_a[r] = _mm512_dpbusd_epi32(pos_a[r], wv, xa);
                                pos_b[r] = _mm512_dpbusd_epi32(pos_b[r], wv, xb);
                            }
                        }
                        for r in 0..4 {
                            let dw = _mm512_set1_ps(blk.d_w[r]);
                            let is_a = _mm512_sub_epi32(pos_a[r], bias_arr[dp]);
                            let is_b = _mm512_sub_epi32(pos_b[r], bias_arr[dp + 1]);
                            let pa = _mm512_load_ps(acc_buf.0[row_base + r][dp].as_ptr());
                            let pb = _mm512_load_ps(acc_buf.0[row_base + r][dp + 1].as_ptr());
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp].as_mut_ptr(),
                                _mm512_fmadd_ps(
                                    _mm512_cvtepi32_ps(is_a),
                                    _mm512_mul_ps(dw, xd_arr[dp]),
                                    pa,
                                ),
                            );
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp + 1].as_mut_ptr(),
                                _mm512_fmadd_ps(
                                    _mm512_cvtepi32_ps(is_b),
                                    _mm512_mul_ps(dw, xd_arr[dp + 1]),
                                    pb,
                                ),
                            );
                        }
                        dp += 2;
                    }
                    if dp < p_cnt {
                        let p_ptr = panel_i32.add(((p0 + dp) * nb + blk_i) * (8 * 16));
                        let mut pos = [_mm512_setzero_si512(); 4];
                        for k4 in 0..8 {
                            let x_16 = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                            for (r, pos_r) in pos.iter_mut().enumerate() {
                                *pos_r = _mm512_dpbusd_epi32(
                                    *pos_r,
                                    _mm512_set1_epi32(w_buf.0[r][k4]),
                                    x_16,
                                );
                            }
                        }
                        for (r, &pos_r) in pos.iter().enumerate() {
                            let isum = _mm512_sub_epi32(pos_r, bias_arr[dp]);
                            let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd_arr[dp]);
                            let prev = _mm512_load_ps(acc_buf.0[row_base + r][dp].as_ptr());
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp].as_mut_ptr(),
                                _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                            );
                        }
                    }
                }
            }

            for dt in 0..ct {
                let row_dst = dst.add((t0 + dt) * 4 * b);
                for dp in 0..p_cnt {
                    let t_col = (p0 + dp) * 16;
                    let rem = (b - t_col).min(16);
                    let acc = [
                        _mm512_load_ps(acc_buf.0[dt * 4][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 1][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 2][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 3][dp].as_ptr()),
                    ];
                    store_acc_4x16_512(&acc, row_dst, b, t_col, rem);
                }
            }
            p0 += p_cnt;
        }
        t0 += ct;
    }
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
    if nb == 0 || b == 0 || n_tiles == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    assert!(
        blocks.len() >= n_tiles * nb
            && panel_i32.len() >= n_panels * nb * 8 * 16
            && panel_d.len() >= n_panels * nb * 16
            && panel_bsum.len() >= n_panels * nb * 16
            && dst.len() >= n_tiles * 4 * b
    );
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        // SAFETY: CPU hỗ trợ `avx512f/bw/vl + avx512vnni + avx2 + fma + f16c` và đã kiểm tra biên slice.
        unsafe {
            gemm_mtile4_q4_0_vnni512(
                blocks.as_ptr(),
                panel_i32.as_ptr(),
                panel_d.as_ptr(),
                panel_bsum.as_ptr(),
                nb,
                b,
                n_tiles,
                dst.as_mut_ptr(),
            );
        }
        return;
    }
    crate::ops::simd::avx2::gemm_mtile4_q4_0(
        blocks, panel_i32, panel_d, panel_bsum, nb, b, n_tiles, dst,
    );
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_mtile4_q4_0_vnni512(
    w_ptr: *const RepackedQ4_0Block4,
    panel_i32: *const i32,
    panel_d: *const f32,
    panel_bsum: *const i32,
    nb: usize,
    b: usize,
    n_tiles: usize,
    dst: *mut f32,
) {
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let n_panels = b.div_ceil(16);
    let mut w_buf = UnpackedQ4 {
        w0: [[0i32; 4]; 4],
        w1: [[0i32; 4]; 4],
    };
    let mut acc_buf = TileGroupAcc([[[0.0f32; 16]; 4]; 32]);

    let mut t0 = 0usize;
    while t0 < n_tiles {
        let ct = (n_tiles - t0).min(8);
        let mut p0 = 0usize;
        while p0 < n_panels {
            let p_cnt = (n_panels - p0).min(4);
            for row_acc in acc_buf.0.iter_mut().take(ct * 4) {
                for slot in row_acc.iter_mut().take(p_cnt) {
                    *slot = [0.0f32; 16];
                }
            }

            for blk_i in 0..nb {
                let mut xd_arr = [_mm512_setzero_ps(); 4];
                let mut bias_arr = [_mm512_setzero_si512(); 4];
                for dp in 0..p_cnt {
                    let p = p0 + dp;
                    xd_arr[dp] = _mm512_loadu_ps(panel_d.add((p * nb + blk_i) * 16));
                    bias_arr[dp] = _mm512_slli_epi32::<3>(_mm512_loadu_si512(
                        panel_bsum.add((p * nb + blk_i) * 16) as *const __m512i,
                    ));
                }

                for dt in 0..ct {
                    let tile_idx = t0 + dt;
                    if blk_i + 2 < nb {
                        _mm_prefetch::<_MM_HINT_T0>(
                            w_ptr.add(tile_idx * nb + blk_i + 2) as *const i8
                        );
                    }
                    let blk = &*w_ptr.add(tile_idx * nb + blk_i);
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

                    let row_base = dt * 4;
                    let mut dp = 0usize;
                    while dp + 2 <= p_cnt {
                        let pa_ptr = panel_i32.add(((p0 + dp) * nb + blk_i) * (8 * 16));
                        let pb_ptr = panel_i32.add(((p0 + dp + 1) * nb + blk_i) * (8 * 16));
                        let mut pos_a = [_mm512_setzero_si512(); 4];
                        let mut pos_b = [_mm512_setzero_si512(); 4];
                        for k4 in 0..4 {
                            let x0_a = _mm512_loadu_si512(pa_ptr.add(k4 * 16) as *const __m512i);
                            let x0_b = _mm512_loadu_si512(pb_ptr.add(k4 * 16) as *const __m512i);
                            let x1_a =
                                _mm512_loadu_si512(pa_ptr.add((4 + k4) * 16) as *const __m512i);
                            let x1_b =
                                _mm512_loadu_si512(pb_ptr.add((4 + k4) * 16) as *const __m512i);
                            for r in 0..4 {
                                let w0 = _mm512_set1_epi32(w_buf.w0[r][k4]);
                                let w1 = _mm512_set1_epi32(w_buf.w1[r][k4]);
                                pos_a[r] = _mm512_dpbusd_epi32(pos_a[r], w0, x0_a);
                                pos_b[r] = _mm512_dpbusd_epi32(pos_b[r], w0, x0_b);
                                pos_a[r] = _mm512_dpbusd_epi32(pos_a[r], w1, x1_a);
                                pos_b[r] = _mm512_dpbusd_epi32(pos_b[r], w1, x1_b);
                            }
                        }
                        for r in 0..4 {
                            let dw = _mm512_set1_ps(blk.d_w[r]);
                            let is_a = _mm512_sub_epi32(pos_a[r], bias_arr[dp]);
                            let is_b = _mm512_sub_epi32(pos_b[r], bias_arr[dp + 1]);
                            let pa = _mm512_load_ps(acc_buf.0[row_base + r][dp].as_ptr());
                            let pb = _mm512_load_ps(acc_buf.0[row_base + r][dp + 1].as_ptr());
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp].as_mut_ptr(),
                                _mm512_fmadd_ps(
                                    _mm512_cvtepi32_ps(is_a),
                                    _mm512_mul_ps(dw, xd_arr[dp]),
                                    pa,
                                ),
                            );
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp + 1].as_mut_ptr(),
                                _mm512_fmadd_ps(
                                    _mm512_cvtepi32_ps(is_b),
                                    _mm512_mul_ps(dw, xd_arr[dp + 1]),
                                    pb,
                                ),
                            );
                        }
                        dp += 2;
                    }
                    if dp < p_cnt {
                        let p_ptr = panel_i32.add(((p0 + dp) * nb + blk_i) * (8 * 16));
                        let mut pos = [_mm512_setzero_si512(); 4];
                        for k4 in 0..4 {
                            let x0 = _mm512_loadu_si512(p_ptr.add(k4 * 16) as *const __m512i);
                            let x1 = _mm512_loadu_si512(p_ptr.add((4 + k4) * 16) as *const __m512i);
                            for (r, pos_r) in pos.iter_mut().enumerate() {
                                *pos_r = _mm512_dpbusd_epi32(
                                    *pos_r,
                                    _mm512_set1_epi32(w_buf.w0[r][k4]),
                                    x0,
                                );
                                *pos_r = _mm512_dpbusd_epi32(
                                    *pos_r,
                                    _mm512_set1_epi32(w_buf.w1[r][k4]),
                                    x1,
                                );
                            }
                        }
                        for (r, &pos_r) in pos.iter().enumerate() {
                            let isum = _mm512_sub_epi32(pos_r, bias_arr[dp]);
                            let d_eff = _mm512_mul_ps(_mm512_set1_ps(blk.d_w[r]), xd_arr[dp]);
                            let prev = _mm512_load_ps(acc_buf.0[row_base + r][dp].as_ptr());
                            _mm512_store_ps(
                                acc_buf.0[row_base + r][dp].as_mut_ptr(),
                                _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), d_eff, prev),
                            );
                        }
                    }
                }
            }

            for dt in 0..ct {
                let row_dst = dst.add((t0 + dt) * 4 * b);
                for dp in 0..p_cnt {
                    let t_col = (p0 + dp) * 16;
                    let rem = (b - t_col).min(16);
                    let acc = [
                        _mm512_load_ps(acc_buf.0[dt * 4][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 1][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 2][dp].as_ptr()),
                        _mm512_load_ps(acc_buf.0[dt * 4 + 3][dp].as_ptr()),
                    ];
                    store_acc_4x16_512(&acc, row_dst, b, t_col, rem);
                }
            }
            p0 += p_cnt;
        }
        t0 += ct;
    }
}

pub fn dot_q5_0_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / Q5_0_BLOCK_BYTES).min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { dot_q5_0_q8_vnni256(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::dot_q5_0_q8(w_bytes, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_q5_0_q8_vnni256(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let const_16 = _mm256_set1_epi8(16);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * Q5_0_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_bits = u16::from_le_bytes([*wb, *wb.add(1)]);
        let d_w = half::f16::from_bits(d_bits).to_f32();
        let qh = u32::from_le_bytes([*wb.add(2), *wb.add(3), *wb.add(4), *wb.add(5)]);
        let wu8 = crate::ops::simd::avx2::unpack_q5_0_u8(wb.add(6), qh);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let dot = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv));
        let bias = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), const_16, xv));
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_q5_0_vnni256(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_q5_0(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_q5_0_vnni256(
    w_ptr: *const RepackedQ5_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let const_16 = _mm256_set1_epi8(16);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        if b + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
        }
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let bias = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), const_16, xv));
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let wu8 = crate::ops::simd::avx2::unpack_q5_0_u8(blk.qs[r].as_ptr(), blk.qh[r]);
            *p_r = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv);
        }
        let isum = _mm_sub_epi32(hsum4_i32_256_local(p), _mm_set1_epi32(bias));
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

const IQ4_NL_LUT_U8: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (KVALUES_IQ4NL[i] as i16 + 128) as u8;
        i += 1;
    }
    t
};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_iq4_nl_u8_plus128(qs_ptr: *const u8, lut_u8: __m256i) -> __m256i {
    let raw = _mm_loadu_si128(qs_ptr as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let nibs = _mm256_set_m128i(
        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f),
        _mm_and_si128(raw, mask_0f),
    );
    _mm256_shuffle_epi8(lut_u8, nibs)
}

pub fn dot_iq4_nl_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = (w_bytes.len() / IQ4_NL_BLOCK_BYTES).min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { dot_iq4_nl_q8_vnni256(w_bytes.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::dot_iq4_nl_q8(w_bytes, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn dot_iq4_nl_q8_vnni256(w_ptr: *const u8, x_ptr: *const BlockQ8_0, nb: usize) -> f32 {
    let lut_u8 =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ4_NL_LUT_U8.as_ptr() as *const __m128i));
    let const_128 = _mm256_set1_epi8(128u8 as i8);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wb = w_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let xb = &*x_ptr.add(b);
        let d_w = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let wu8 = unpack_iq4_nl_u8_plus128(wb.add(2), lut_u8);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        // `_mm256_dpbusd_epi32` tích luỹ trực tiếp vào `i32` nên `241 * 127 * 4 = 122,428` không tràn.
        let dot = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv));
        let bias = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), const_128, xv));
        sum += ((dot - bias) as f32) * (d_w * xb.d);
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
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        let nb = blocks.len().min(x_blocks.len());
        // SAFETY: CPU hỗ trợ `avx512vl + avx512vnni + fma + f16c`; `nb` bị chặn bởi slice.
        return unsafe { gemv_4rows_iq4_nl_vnni256(blocks.as_ptr(), x_blocks.as_ptr(), nb) };
    }
    crate::ops::simd::avx2::gemv_4rows_iq4_nl(blocks, x_blocks)
}

#[target_feature(enable = "avx2,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_4rows_iq4_nl_vnni256(
    w_ptr: *const RepackedQ4_0Block4,
    x_ptr: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let lut_u8 =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ4_NL_LUT_U8.as_ptr() as *const __m128i));
    let const_128 = _mm256_set1_epi8(128u8 as i8);
    let mut total = _mm_setzero_ps();
    for b in 0..nb {
        if b + 2 < nb {
            _mm_prefetch::<_MM_HINT_T0>(w_ptr.add(b + 2) as *const i8);
        }
        let blk = &*w_ptr.add(b);
        let xb = &*x_ptr.add(b);
        let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let bias = hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), const_128, xv));
        let mut p = [_mm256_setzero_si256(); 4];
        for (r, p_r) in p.iter_mut().enumerate() {
            let wu8 = unpack_iq4_nl_u8_plus128(blk.qs[r].as_ptr(), lut_u8);
            *p_r = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, xv);
        }
        let isum = _mm_sub_epi32(hsum4_i32_256_local(p), _mm_set1_epi32(bias));
        let d_eff = _mm_mul_ps(_mm_loadu_ps(blk.d_w.as_ptr()), _mm_set1_ps(xb.d));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(isum), d_eff, total);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}
