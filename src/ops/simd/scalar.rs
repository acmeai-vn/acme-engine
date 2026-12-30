//! Kernel `scalar` tham chiếu chuẩn (Oracle-first, `docs/B-v1-spec.md §4.2 #3`, `B-v2-spec.md`).

use crate::model::repack::{
    RepackedQ4KBlock4, RepackedQ4KBlock8, RepackedQ4_0Block4, RepackedQ4_0Block8,
    RepackedQ5_0Block4, RepackedQ5_0Block8, RepackedQ6KBlock4, RepackedQ6KBlock8,
    RepackedQ8_0Block4, RepackedQ8_0Block8,
};
use crate::ops::kquants::{
    copy_arr, unpack_q4_k_scales, BlockQ8_K, K_SCALE_SIZE, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
};
use crate::ops::quant::{
    BlockQ8_0, IQ4_NL_BLOCK_BYTES, KVALUES_IQ4NL, Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, QK,
};

/// Tích vô hướng hai slice `f32`.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Tích vô hướng hàng `f32` dạng byte little-endian với `x: &[f32]`.
pub fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x.len() * 4);
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_bytes.chunks_exact(4).zip(x.iter()) {
        let wv = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += wv * xv;
    }
    sum
}

/// Tích vô hướng hàng `f16` dạng byte little-endian với `x: &[f32]`.
pub fn dot_f16(w_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x.len() * 2);
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_bytes.chunks_exact(2).zip(x.iter()) {
        let wv = half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
        sum += wv * xv;
    }
    sum
}

/// Tích vô hướng hàng `Q8_0` (34 byte/khối) với `x_blocks` (`BlockQ8_0`).
pub fn dot_q8_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * Q8_0_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(Q8_0_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let mut isum = 0i32;
        for i in 0..QK {
            let qw = wb[2 + i] as i8 as i32;
            let qx = xb.qs[i] as i32;
            isum += qw * qx;
        }
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

/// Tích vô hướng hàng `Q4_0` (18 byte/khối) với `x_blocks` (`BlockQ8_0`), chuẩn Phụ lục A.3.
pub fn dot_q4_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * Q4_0_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(Q4_0_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let mut isum = 0i32;
        for j in 0..16 {
            let b = wb[2 + j];
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = (b >> 4) as i32 - 8;
            isum += q0 * (xb.qs[j] as i32);
            isum += q1 * (xb.qs[j + 16] as i32);
        }
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

/// Tích vô hướng hàng `Q4_K` (144 byte/256) với `x_blocks` (`BlockQ8_K`).
pub fn dot_q4_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * Q4_K_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(Q4_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let dmin_w = half::f16::from_bits(u16::from_le_bytes([wb[2], wb[3]])).to_f32();
        let scales_arr = copy_arr::<K_SCALE_SIZE>(&wb[4..16]);
        let (sc, m) = unpack_q4_k_scales(&scales_arr);

        let mut sum_mins = 0i32;
        for (j, &mj) in m.iter().enumerate() {
            let bsum = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
            sum_mins += (mj as i32) * bsum;
        }

        let mut sum_pos = 0i32;
        for c in 0..4 {
            let q_slice = &wb[16 + c * 32..16 + (c + 1) * 32];
            let x_lo = &xb.qs[c * 64..c * 64 + 32];
            let x_hi = &xb.qs[c * 64 + 32..c * 64 + 64];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let b = q_slice[l];
                dot0 += ((b & 0x0F) as i32) * (x_lo[l] as i32);
                dot1 += ((b >> 4) as i32) * (x_hi[l] as i32);
            }
            sum_pos += (sc[2 * c] as i32) * dot0 + (sc[2 * c + 1] as i32) * dot1;
        }

        sum += xb.d * (d_w * (sum_pos as f32) - dmin_w * (sum_mins as f32));
    }
    sum
}

/// Tích vô hướng hàng `Q6_K` (210 byte/256) với `x_blocks` (`BlockQ8_K`).
pub fn dot_q6_k_q8_k(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * Q6_K_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(Q6_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        let ql = &wb[0..128];
        let qh = &wb[128..192];
        let scales = &wb[192..208];
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[208], wb[209]])).to_f32();

        let mut sum_bsums = 0i32;
        for (&sc, &bsum) in scales.iter().zip(xb.bsums.iter()) {
            sum_bsums += (sc as i8 as i32) * (bsum as i32);
        }

        let mut sum_pos = 0i32;
        for n_idx in 0..2 {
            let x_base = n_idx * 128;
            let ql_off = n_idx * 64;
            let qh_off = n_idx * 32;
            let sc_off = n_idx * 8;
            for l in 0..32 {
                let is = l / 16;
                let qh_b = qh[qh_off + l];
                let ql_lo = ql[ql_off + l];
                let ql_hi = ql[ql_off + l + 32];

                let u1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32;
                let u2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                let u3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                let u4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;

                sum_pos += (scales[sc_off + is] as i8 as i32) * u1 * (xb.qs[x_base + l] as i32);
                sum_pos +=
                    (scales[sc_off + is + 2] as i8 as i32) * u2 * (xb.qs[x_base + l + 32] as i32);
                sum_pos +=
                    (scales[sc_off + is + 4] as i8 as i32) * u3 * (xb.qs[x_base + l + 64] as i32);
                sum_pos +=
                    (scales[sc_off + is + 6] as i8 as i32) * u4 * (xb.qs[x_base + l + 96] as i32);
            }
        }

        let isum = sum_pos - 32 * sum_bsums;
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}

/// Tích vô hướng hai vector `i8` trả `i32` (dùng cho KV cache `q8`).
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as i32) * (y as i32);
    }
    sum
}

pub(crate) fn dot_x4_via<B: ?Sized>(
    w_bytes: &[u8],
    cols: [&B; 4],
    f: fn(&[u8], &B) -> f32,
) -> [f32; 4] {
    [
        f(w_bytes, cols[0]),
        f(w_bytes, cols[1]),
        f(w_bytes, cols[2]),
        f(w_bytes, cols[3]),
    ]
}

pub fn dot_f16_x4(w_bytes: &[u8], cols: [&[f32]; 4]) -> [f32; 4] {
    dot_x4_via(w_bytes, cols, dot_f16)
}

pub fn dot_q8_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    dot_x4_via(w_bytes, cols, dot_q8_q8)
}

pub fn dot_q4_q8_x4(w_bytes: &[u8], cols: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    dot_x4_via(w_bytes, cols, dot_q4_q8)
}

pub fn dot_q4_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    dot_x4_via(w_bytes, cols, dot_q4_k_q8_k)
}

pub fn dot_q6_k_q8_k_x4(w_bytes: &[u8], cols: [&[BlockQ8_K]; 4]) -> [f32; 4] {
    dot_x4_via(w_bytes, cols, dot_q6_k_q8_k)
}

/// `acc[i] += weight * src[i]`.
pub fn axpy_f32(acc: &mut [f32], weight: f32, src: &[f32]) {
    for (dst, &v) in acc.iter_mut().zip(src.iter()) {
        *dst += weight * v;
    }
}

/// `acc[i] += weight * f16(src_bytes[2*i..2*i+2])`.
pub fn axpy_f16(acc: &mut [f32], weight: f32, src_bytes: &[u8]) {
    for (dst, chunk) in acc.iter_mut().zip(src_bytes.chunks_exact(2)) {
        let v = half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
        *dst += weight * v;
    }
}

/// `acc[i] += weight * (src[i] as f32)`.
pub fn axpy_i8(acc: &mut [f32], weight: f32, src: &[i8]) {
    for (dst, &v) in acc.iter_mut().zip(src.iter()) {
        *dst += weight * (v as f32);
    }
}

/// Giải mã mảng `f16` (little-endian bytes) sang `f32`.
pub fn cvt_f16_to_f32(src_bytes: &[u8], dst: &mut [f32]) {
    let n = (src_bytes.len() / 2).min(dst.len());
    for (chunk, out) in src_bytes[..n * 2].chunks_exact(2).zip(dst[..n].iter_mut()) {
        *out = half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
    }
}

/// Tích vô hướng 4 hàng `F16` dùng chung 1 lần đọc `x`.
pub fn gemv_4rows_f16(rows: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    let n = rows
        .iter()
        .map(|r| r.len() / 2)
        .min()
        .unwrap_or(0)
        .min(x.len());
    let mut sum = [0.0f32; 4];
    for (i, &xv) in x.iter().enumerate().take(n) {
        let o = i * 2;
        for r in 0..4 {
            let bits = u16::from_le_bytes([rows[r][o], rows[r][o + 1]]);
            sum[r] += half::f16::from_bits(bits).to_f32() * xv;
        }
    }
    sum
}

/// Tích vô hướng 4 hàng `Q4_K` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_q4k(blocks: &[RepackedQ4KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        let mut bsum_pair = [0i32; 8];
        for (j, bp) in bsum_pair.iter_mut().enumerate() {
            *bp = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
        }
        let mut sum_pos = [0i32; 4];
        let mut sum_mins = [0i32; 4];
        for (r, min_acc) in sum_mins.iter_mut().enumerate() {
            for (j, &bp) in bsum_pair.iter().enumerate() {
                *min_acc += (blk.mins[r][j] as i32) * bp;
            }
        }
        for c in 0..4 {
            let x_lo = &xb.qs[c * 64..c * 64 + 32];
            let x_hi = &xb.qs[c * 64 + 32..c * 64 + 64];
            for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                let q_slice = &blk.qs[c * 4 + r];
                let mut dot0 = 0i32;
                let mut dot1 = 0i32;
                for l in 0..32 {
                    let b = q_slice[l];
                    dot0 += ((b & 0x0F) as i32) * (x_lo[l] as i32);
                    dot1 += ((b >> 4) as i32) * (x_hi[l] as i32);
                }
                *pos_acc += (blk.sc[r][2 * c] as i32) * dot0 + (blk.sc[r][2 * c + 1] as i32) * dot1;
            }
        }
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
            let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
            *dst_s += xb.d * (d_w * (sum_pos[r] as f32) - dmin_w * (sum_mins[r] as f32));
        }
    }
    sum
}

/// Tích vô hướng 4 hàng `Q6_K` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_q6k(blocks: &[RepackedQ6KBlock4], x_blocks: &[BlockQ8_K]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut sum_bsums = 0i32;
            for (&sc, &bs) in blk.sc[r].iter().zip(xb.bsums.iter()) {
                sum_bsums += (sc as i32) * (bs as i32);
            }
            let mut sum_pos = 0i32;
            for n_idx in 0..2 {
                let x_base = n_idx * 128;
                let sc_off = n_idx * 8;
                let ql = &blk.ql[n_idx * 4 + r];
                let qh = &blk.qh[n_idx * 4 + r];
                for l in 0..32 {
                    let is = l / 16;
                    let qh_b = qh[l];
                    let ql_lo = ql[l];
                    let ql_hi = ql[l + 32];
                    let u1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32;
                    let u2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                    let u3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                    let u4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;

                    sum_pos += (blk.sc[r][sc_off + is] as i32) * u1 * (xb.qs[x_base + l] as i32);
                    sum_pos +=
                        (blk.sc[r][sc_off + is + 2] as i32) * u2 * (xb.qs[x_base + l + 32] as i32);
                    sum_pos +=
                        (blk.sc[r][sc_off + is + 4] as i32) * u3 * (xb.qs[x_base + l + 64] as i32);
                    sum_pos +=
                        (blk.sc[r][sc_off + is + 6] as i32) * u4 * (xb.qs[x_base + l + 96] as i32);
                }
            }
            let isum = sum_pos - 32 * sum_bsums;
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// Tích vô hướng 4 hàng `Q8_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_q8_0(blocks: &[RepackedQ8_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut isum = 0i32;
            for l in 0..QK {
                isum += (blk.qs[r][l] as i32) * (xb.qs[l] as i32);
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// Tích vô hướng 4 hàng `Q4_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_q4_0(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        let mut x_sum = 0i32;
        for &qx in &xb.qs {
            x_sum += qx as i32;
        }
        let bias = 8 * x_sum;
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut dot = 0i32;
            for j in 0..16 {
                let b = blk.qs[r][j];
                dot += ((b & 0x0F) as i32) * (xb.qs[j] as i32)
                    + ((b >> 4) as i32) * (xb.qs[j + 16] as i32);
            }
            let isum = dot - bias;
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

#[inline]
fn panel_bytes(panel_i32: &[i32], base: usize, k4: usize, lane: usize) -> [i8; 4] {
    let w = panel_i32[base + k4 * 16 + lane].to_le_bytes();
    [w[0] as i8, w[1] as i8, w[2] as i8, w[3] as i8]
}

/// GEMM tile 4 hàng × `b` token cho `Q4_K` repacked (đọc từ panel 16-token, ghi `[4, b]` tại `dst_4xb`).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 4];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (64 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 256;
            let mut sum_pos = [[0i32; 16]; 4];
            for c in 0..4 {
                for (r, pos_r) in sum_pos.iter_mut().enumerate() {
                    let q_slice = &blk.qs[c * 4 + r];
                    let sc0 = blk.sc[r][2 * c] as i32;
                    let sc1 = blk.sc[r][2 * c + 1] as i32;
                    for (lane, pos_l) in pos_r.iter_mut().enumerate().take(rem) {
                        let mut dot0 = 0i32;
                        let mut dot1 = 0i32;
                        for k4 in 0..8 {
                            let xv0 = panel_bytes(panel_i32, p_base, c * 16 + k4, lane);
                            let xv1 = panel_bytes(panel_i32, p_base, c * 16 + 8 + k4, lane);
                            for j in 0..4 {
                                let w = q_slice[k4 * 4 + j];
                                dot0 += ((w & 0x0F) as i32) * (xv0[j] as i32);
                                dot1 += ((w >> 4) as i32) * (xv1[j] as i32);
                            }
                        }
                        *pos_l += sc0 * dot0 + sc1 * dot1;
                    }
                }
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
                let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut sum_mins = 0i32;
                    for j in 0..8 {
                        let bp = panel_bsum[b_base + 2 * j * 16 + lane]
                            + panel_bsum[b_base + (2 * j + 1) * 16 + lane];
                        sum_mins += (blk.mins[r][j] as i32) * bp;
                    }
                    let xd = panel_d[d_base + lane];
                    *dst_l += xd * (d_w * (sum_pos[r][lane] as f32) - dmin_w * (sum_mins as f32));
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            dst_4xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 4 hàng × `b` token cho `Q6_K` repacked (đọc từ panel 16-token, ghi `[4, b]` tại `dst_4xb`).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 4];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (64 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 256;
            for (r, acc_r) in acc.iter_mut().enumerate() {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut sum_bsums = 0i32;
                    for (sb, &sc) in blk.sc[r].iter().enumerate() {
                        sum_bsums += (sc as i32) * panel_bsum[b_base + sb * 16 + lane];
                    }
                    let mut sum_pos = 0i32;
                    for n_idx in 0..2 {
                        let k4_off = n_idx * 32;
                        let sc_off = n_idx * 8;
                        let ql = &blk.ql[n_idx * 4 + r];
                        let qh = &blk.qh[n_idx * 4 + r];
                        for k4 in 0..8 {
                            let x1 = panel_bytes(panel_i32, p_base, k4_off + k4, lane);
                            let x2 = panel_bytes(panel_i32, p_base, k4_off + 8 + k4, lane);
                            let x3 = panel_bytes(panel_i32, p_base, k4_off + 16 + k4, lane);
                            let x4 = panel_bytes(panel_i32, p_base, k4_off + 24 + k4, lane);
                            let is = k4 / 4;
                            for j in 0..4 {
                                let l = k4 * 4 + j;
                                let qh_b = qh[l];
                                let ql_lo = ql[l];
                                let ql_hi = ql[l + 32];
                                let u1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32;
                                let u2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                                let u3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                                let u4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;
                                sum_pos += (blk.sc[r][sc_off + is] as i32) * u1 * (x1[j] as i32);
                                sum_pos +=
                                    (blk.sc[r][sc_off + is + 2] as i32) * u2 * (x2[j] as i32);
                                sum_pos +=
                                    (blk.sc[r][sc_off + is + 4] as i32) * u3 * (x3[j] as i32);
                                sum_pos +=
                                    (blk.sc[r][sc_off + is + 6] as i32) * u4 * (x4[j] as i32);
                            }
                        }
                    }
                    let isum = sum_pos - 32 * sum_bsums;
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            dst_4xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 4 hàng × `b` token cho `Q8_0` repacked (đọc từ panel 16-token, ghi `[4, b]` tại `dst_4xb`).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 4];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (8 * 16);
            let d_base = (p * nb + blk_i) * 16;
            for (r, acc_r) in acc.iter_mut().enumerate() {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut isum = 0i32;
                    for k4 in 0..8 {
                        let xv = panel_bytes(panel_i32, p_base, k4, lane);
                        for (j, &xv_j) in xv.iter().enumerate() {
                            isum += (blk.qs[r][k4 * 4 + j] as i32) * (xv_j as i32);
                        }
                    }
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            dst_4xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 4 hàng × `b` token cho `Q4_0` repacked (đọc từ panel 16-token, ghi `[4, b]` tại `dst_4xb`).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 4];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (8 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 16;
            for (r, acc_r) in acc.iter_mut().enumerate() {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let bias = 8 * panel_bsum[b_base + lane];
                    let mut dot = 0i32;
                    for k4 in 0..4 {
                        let xv0 = panel_bytes(panel_i32, p_base, k4, lane);
                        let xv1 = panel_bytes(panel_i32, p_base, 4 + k4, lane);
                        for j in 0..4 {
                            let b = blk.qs[r][k4 * 4 + j];
                            dot += ((b & 0x0F) as i32) * (xv0[j] as i32)
                                + ((b >> 4) as i32) * (xv1[j] as i32);
                        }
                    }
                    let isum = dot - bias;
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            dst_4xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// Tích vô hướng 8 hàng `Q4_K` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_8rows_q4k(blocks: &[RepackedQ4KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        let mut bsum_pair = [0i32; 8];
        for (j, bp) in bsum_pair.iter_mut().enumerate() {
            *bp = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
        }
        let mut sum_pos = [0i32; 8];
        let mut sum_mins = [0i32; 8];
        for (r, min_acc) in sum_mins.iter_mut().enumerate() {
            for (j, &bp) in bsum_pair.iter().enumerate() {
                *min_acc += (blk.mins[j][r] as i32) * bp;
            }
        }
        for c in 0..4 {
            let x_lo = &xb.qs[c * 64..c * 64 + 32];
            let x_hi = &xb.qs[c * 64 + 32..c * 64 + 64];
            for (r, pos_acc) in sum_pos.iter_mut().enumerate() {
                let mut dot0 = 0i32;
                let mut dot1 = 0i32;
                for k4 in 0..8 {
                    for j in 0..4 {
                        let w = blk.qs[c][k4][r][j];
                        let l = k4 * 4 + j;
                        dot0 += ((w & 0x0F) as i32) * (x_lo[l] as i32);
                        dot1 += ((w >> 4) as i32) * (x_hi[l] as i32);
                    }
                }
                *pos_acc += (blk.sc[2 * c][r] as i32) * dot0 + (blk.sc[2 * c + 1][r] as i32) * dot1;
            }
        }
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
            let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
            *dst_s += xb.d * (d_w * (sum_pos[r] as f32) - dmin_w * (sum_mins[r] as f32));
        }
    }
    sum
}

/// Tích vô hướng 8 hàng `Q6_K` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_8rows_q6k(blocks: &[RepackedQ6KBlock8], x_blocks: &[BlockQ8_K]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut sum_bsums = 0i32;
            for (sb, &bs) in xb.bsums.iter().enumerate() {
                sum_bsums += (blk.sc[sb][r] as i32) * (bs as i32);
            }
            let mut sum_pos = 0i32;
            for n_idx in 0..2 {
                let x_base = n_idx * 128;
                let sc_off = n_idx * 8;
                for k4 in 0..8 {
                    let is = k4 / 4;
                    for j in 0..4 {
                        let l = k4 * 4 + j;
                        let ql_lo = blk.ql[n_idx][0][k4][r][j];
                        let ql_hi = blk.ql[n_idx][1][k4][r][j];
                        let qh_b = blk.qh[n_idx][k4][r][j];
                        let u1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32;
                        let u2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                        let u3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                        let u4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;

                        sum_pos +=
                            (blk.sc[sc_off + is][r] as i32) * u1 * (xb.qs[x_base + l] as i32);
                        sum_pos += (blk.sc[sc_off + is + 2][r] as i32)
                            * u2
                            * (xb.qs[x_base + l + 32] as i32);
                        sum_pos += (blk.sc[sc_off + is + 4][r] as i32)
                            * u3
                            * (xb.qs[x_base + l + 64] as i32);
                        sum_pos += (blk.sc[sc_off + is + 6][r] as i32)
                            * u4
                            * (xb.qs[x_base + l + 96] as i32);
                    }
                }
            }
            let isum = sum_pos - 32 * sum_bsums;
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// Tích vô hướng 8 hàng `Q8_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_8rows_q8_0(blocks: &[RepackedQ8_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut isum = 0i32;
            for k4 in 0..8 {
                for j in 0..4 {
                    isum += (blk.qs[k4][r][j] as i32) * (xb.qs[k4 * 4 + j] as i32);
                }
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// Tích vô hướng 8 hàng `Q4_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_8rows_q4_0(blocks: &[RepackedQ4_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        let mut x_sum = 0i32;
        for &qx in &xb.qs {
            x_sum += qx as i32;
        }
        let bias = 8 * x_sum;
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut dot = 0i32;
            for k4 in 0..4 {
                for j in 0..4 {
                    let b = blk.qs[k4][r][j];
                    let l = k4 * 4 + j;
                    dot += ((b & 0x0F) as i32) * (xb.qs[l] as i32)
                        + ((b >> 4) as i32) * (xb.qs[l + 16] as i32);
                }
            }
            let isum = dot - bias;
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// GEMM tile 8 hàng × `b` token cho `Q4_K` repacked (ghi `valid_rows <= 8` hàng).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 8];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (64 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 256;
            let mut sum_pos = [[0i32; 16]; 8];
            for c in 0..4 {
                for (r, pos_r) in sum_pos.iter_mut().enumerate().take(valid_rows) {
                    let sc0 = blk.sc[2 * c][r] as i32;
                    let sc1 = blk.sc[2 * c + 1][r] as i32;
                    for (lane, pos_l) in pos_r.iter_mut().enumerate().take(rem) {
                        let mut dot0 = 0i32;
                        let mut dot1 = 0i32;
                        for k4 in 0..8 {
                            let xv0 = panel_bytes(panel_i32, p_base, c * 16 + k4, lane);
                            let xv1 = panel_bytes(panel_i32, p_base, c * 16 + 8 + k4, lane);
                            for j in 0..4 {
                                let w = blk.qs[c][k4][r][j];
                                dot0 += ((w & 0x0F) as i32) * (xv0[j] as i32);
                                dot1 += ((w >> 4) as i32) * (xv1[j] as i32);
                            }
                        }
                        *pos_l += sc0 * dot0 + sc1 * dot1;
                    }
                }
            }
            for (r, acc_r) in acc.iter_mut().enumerate().take(valid_rows) {
                let d_w = half::f16::from_bits(blk.dm_f16[r][0]).to_f32();
                let dmin_w = half::f16::from_bits(blk.dm_f16[r][1]).to_f32();
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut sum_mins = 0i32;
                    for j in 0..8 {
                        let bp = panel_bsum[b_base + 2 * j * 16 + lane]
                            + panel_bsum[b_base + (2 * j + 1) * 16 + lane];
                        sum_mins += (blk.mins[j][r] as i32) * bp;
                    }
                    let xd = panel_d[d_base + lane];
                    *dst_l += xd * (d_w * (sum_pos[r][lane] as f32) - dmin_w * (sum_mins as f32));
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate().take(valid_rows) {
            dst_8xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 8 hàng × `b` token cho `Q6_K` repacked (ghi `valid_rows <= 8` hàng).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 8];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (64 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 256;
            for (r, acc_r) in acc.iter_mut().enumerate().take(valid_rows) {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut sum_bsums = 0i32;
                    for sb in 0..16 {
                        sum_bsums += (blk.sc[sb][r] as i32) * panel_bsum[b_base + sb * 16 + lane];
                    }
                    let mut sum_pos = 0i32;
                    for n_idx in 0..2 {
                        let k4_off = n_idx * 32;
                        let sc_off = n_idx * 8;
                        for k4 in 0..8 {
                            let x1 = panel_bytes(panel_i32, p_base, k4_off + k4, lane);
                            let x2 = panel_bytes(panel_i32, p_base, k4_off + 8 + k4, lane);
                            let x3 = panel_bytes(panel_i32, p_base, k4_off + 16 + k4, lane);
                            let x4 = panel_bytes(panel_i32, p_base, k4_off + 24 + k4, lane);
                            let is = k4 / 4;
                            for j in 0..4 {
                                let ql_lo = blk.ql[n_idx][0][k4][r][j];
                                let ql_hi = blk.ql[n_idx][1][k4][r][j];
                                let qh_b = blk.qh[n_idx][k4][r][j];
                                let u1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32;
                                let u2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                                let u3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                                let u4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;
                                sum_pos += (blk.sc[sc_off + is][r] as i32) * u1 * (x1[j] as i32);
                                sum_pos +=
                                    (blk.sc[sc_off + is + 2][r] as i32) * u2 * (x2[j] as i32);
                                sum_pos +=
                                    (blk.sc[sc_off + is + 4][r] as i32) * u3 * (x3[j] as i32);
                                sum_pos +=
                                    (blk.sc[sc_off + is + 6][r] as i32) * u4 * (x4[j] as i32);
                            }
                        }
                    }
                    let isum = sum_pos - 32 * sum_bsums;
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate().take(valid_rows) {
            dst_8xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 8 hàng × `b` token cho `Q8_0` repacked (ghi `valid_rows <= 8` hàng).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 8];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (8 * 16);
            let d_base = (p * nb + blk_i) * 16;
            for (r, acc_r) in acc.iter_mut().enumerate().take(valid_rows) {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let mut isum = 0i32;
                    for k4 in 0..8 {
                        let xv = panel_bytes(panel_i32, p_base, k4, lane);
                        for (j, &xv_j) in xv.iter().enumerate() {
                            isum += (blk.qs[k4][r][j] as i32) * (xv_j as i32);
                        }
                    }
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate().take(valid_rows) {
            dst_8xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// GEMM tile 8 hàng × `b` token cho `Q4_0` repacked (ghi `valid_rows <= 8` hàng).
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
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let mut acc = [[0.0f32; 16]; 8];
        for (blk_i, blk) in tile_blocks[..nb].iter().enumerate() {
            let p_base = (p * nb + blk_i) * (8 * 16);
            let d_base = (p * nb + blk_i) * 16;
            let b_base = (p * nb + blk_i) * 16;
            for (r, acc_r) in acc.iter_mut().enumerate().take(valid_rows) {
                for (lane, dst_l) in acc_r.iter_mut().enumerate().take(rem) {
                    let bias = 8 * panel_bsum[b_base + lane];
                    let mut dot = 0i32;
                    for k4 in 0..4 {
                        let xv0 = panel_bytes(panel_i32, p_base, k4, lane);
                        let xv1 = panel_bytes(panel_i32, p_base, 4 + k4, lane);
                        for j in 0..4 {
                            let b = blk.qs[k4][r][j];
                            dot += ((b & 0x0F) as i32) * (xv0[j] as i32)
                                + ((b >> 4) as i32) * (xv1[j] as i32);
                        }
                    }
                    let isum = dot - bias;
                    *dst_l += (isum as f32) * (blk.d_w[r] * panel_d[d_base + lane]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate().take(valid_rows) {
            dst_8xb[r * b + t0..r * b + t0 + rem].copy_from_slice(&acc_r[..rem]);
        }
    }
}

/// Lượng tử hoá một super-block 256 phần tử `f32` sang `BlockQ8_K` (scalar chuẩn).
#[inline]
pub fn quantize_block_q8_k(src: &[f32; 256]) -> BlockQ8_K {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut qs = [0i8; 256];
    let mut bsums = [0i16; 16];
    for (j, (chunk_src, chunk_qs)) in src
        .chunks_exact(16)
        .zip(qs.chunks_exact_mut(16))
        .enumerate()
    {
        let mut s = 0i16;
        for (q_slot, &v) in chunk_qs.iter_mut().zip(chunk_src.iter()) {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            *q_slot = q;
            s += q as i16;
        }
        bsums[j] = s;
    }
    BlockQ8_K { qs, bsums, d }
}

/// Lượng tử hoá một khối 32 phần tử `f32` sang `BlockQ8_0` (scalar chuẩn).
#[inline]
pub fn quantize_block_q8_0(src: &[f32; QK]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut qs = [0i8; QK];
    for (q, &v) in qs.iter_mut().zip(src.iter()) {
        *q = (v * id).round().clamp(-127.0, 127.0) as i8;
    }
    BlockQ8_0 { qs, d }
}

/// Nhân RMSNorm theo phần tử `(x[i] as f64 * inv) as f32 * w[i]`.
#[inline]
pub fn rmsnorm_scale_slice(x: &[f32], w: &[f32], inv: f64, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    for i in 0..n {
        out[i] = (x[i] as f64 * inv) as f32 * w[i];
    }
}

/// Tính `out[i] = silu(gate[i]) * up[i]` trên từng phần tử (scalar chuẩn).
#[inline]
pub fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = (g / (1.0 + (-g).exp())) * u;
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

/// Tích vô hướng hàng `Q5_0` (22 byte/khối) với `x_blocks` (`BlockQ8_0`).
pub fn dot_q5_0_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * Q5_0_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(Q5_0_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let qh = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
        let mut isum = 0i32;
        for j in 0..16 {
            let b = wb[6 + j];
            let q0 = ((u32::from(b & 0x0F)) | (((qh >> j) & 1) << 4)) as i32 - 16;
            let q1 = ((u32::from(b >> 4)) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
            isum += q0 * (xb.qs[j] as i32) + q1 * (xb.qs[j + 16] as i32);
        }
        sum += (isum as f32) * (d_w * xb.d);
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

/// Tích vô hướng 4 hàng `Q5_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_q5_0(blocks: &[RepackedQ5_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let qh = blk.qh[r];
            let mut isum = 0i32;
            for j in 0..16 {
                let b = blk.qs[r][j];
                let q0 = (u32::from(b & 0x0F) | (((qh >> j) & 1) << 4)) as i32 - 16;
                let q1 = (u32::from(b >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
                isum += q0 * (xb.qs[j] as i32) + q1 * (xb.qs[j + 16] as i32);
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// GEMM tile 4 hàng × `b` token cho `Q5_0` repacked.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tile4_q5_0(
    tile_blocks: &[RepackedQ5_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    let n_panels = b.div_ceil(16);
    for r in 0..4 {
        dst_4xb[r * b..(r + 1) * b].fill(0.0);
    }
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let p_i32_base = p * nb * 8 * 16;
        let p_d_base = p * nb * 16;
        let p_bs_base = p * nb * 16;
        for (blk_i, blk) in tile_blocks.iter().enumerate().take(nb) {
            let i32_off = p_i32_base + blk_i * 8 * 16;
            let d_off = p_d_base + blk_i * 16;
            let bs_off = p_bs_base + blk_i * 16;
            for r in 0..4 {
                let d_w = blk.d_w[r];
                let qh = blk.qh[r];
                let qs = &blk.qs[r];
                let row_dst = &mut dst_4xb[r * b + t0..r * b + t0 + rem];
                for (lane, dst_slot) in row_dst.iter_mut().enumerate() {
                    let mut isum = 0i32;
                    for k4 in 0..4 {
                        let x_lo = panel_bytes(panel_i32, i32_off, k4, lane);
                        let x_hi = panel_bytes(panel_i32, i32_off, k4 + 4, lane);
                        for j in 0..4 {
                            let idx = k4 * 4 + j;
                            let byte = qs[idx];
                            let w_lo = (u32::from(byte & 0x0F) | (((qh >> idx) & 1) << 4)) as i32;
                            let w_hi =
                                (u32::from(byte >> 4) | (((qh >> (idx + 16)) & 1) << 4)) as i32;
                            isum += w_lo * (x_lo[j] as i32) + w_hi * (x_hi[j] as i32);
                        }
                    }
                    let eff = isum - 16 * panel_bsum[bs_off + lane];
                    *dst_slot += (eff as f32) * (d_w * panel_d[d_off + lane]);
                }
            }
        }
    }
}

/// Tích vô hướng 8 hàng `Q5_0` repacked dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_8rows_q5_0(blocks: &[RepackedQ5_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let qh = blk.qh[r];
            let mut isum = 0i32;
            for k4 in 0..4 {
                for j in 0..4 {
                    let idx = k4 * 4 + j;
                    let b = blk.qs[k4][r][j];
                    let q0 = (u32::from(b & 0x0F) | (((qh >> idx) & 1) << 4)) as i32 - 16;
                    let q1 = (u32::from(b >> 4) | (((qh >> (idx + 16)) & 1) << 4)) as i32 - 16;
                    isum += q0 * (xb.qs[idx] as i32) + q1 * (xb.qs[idx + 16] as i32);
                }
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// GEMM tile 8 hàng × `b` token cho `Q5_0` repacked.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_q5_0(
    tile_blocks: &[RepackedQ5_0Block8],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    let vr = valid_rows.min(8);
    let n_panels = b.div_ceil(16);
    for r in 0..vr {
        dst_8xb[r * b..(r + 1) * b].fill(0.0);
    }
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let p_i32_base = p * nb * 8 * 16;
        let p_d_base = p * nb * 16;
        let p_bs_base = p * nb * 16;
        for (blk_i, blk) in tile_blocks.iter().enumerate().take(nb) {
            let i32_off = p_i32_base + blk_i * 8 * 16;
            let d_off = p_d_base + blk_i * 16;
            let bs_off = p_bs_base + blk_i * 16;
            for r in 0..vr {
                let d_w = blk.d_w[r];
                let qh = blk.qh[r];
                let row_dst = &mut dst_8xb[r * b + t0..r * b + t0 + rem];
                for (lane, dst_slot) in row_dst.iter_mut().enumerate() {
                    let mut isum = 0i32;
                    for k4 in 0..4 {
                        let x_lo = panel_bytes(panel_i32, i32_off, k4, lane);
                        let x_hi = panel_bytes(panel_i32, i32_off, k4 + 4, lane);
                        for j in 0..4 {
                            let idx = k4 * 4 + j;
                            let byte = blk.qs[k4][r][j];
                            let w_lo = (u32::from(byte & 0x0F) | (((qh >> idx) & 1) << 4)) as i32;
                            let w_hi =
                                (u32::from(byte >> 4) | (((qh >> (idx + 16)) & 1) << 4)) as i32;
                            isum += w_lo * (x_lo[j] as i32) + w_hi * (x_hi[j] as i32);
                        }
                    }
                    let eff = isum - 16 * panel_bsum[bs_off + lane];
                    *dst_slot += (eff as f32) * (d_w * panel_d[d_off + lane]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_q5_0(
    blocks: &[RepackedQ5_0Block4],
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
        gemm_tile4_q5_0,
    );
}

/// Tích vô hướng hàng `IQ4_NL` (18 byte/khối) với `x_blocks` (`BlockQ8_0`).
pub fn dot_iq4_nl_q8(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_blocks.len() * IQ4_NL_BLOCK_BYTES);
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes
        .chunks_exact(IQ4_NL_BLOCK_BYTES)
        .zip(x_blocks.iter())
    {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let mut isum = 0i32;
        for j in 0..16 {
            let b = wb[2 + j];
            let q0 = KVALUES_IQ4NL[(b & 0x0F) as usize] as i32;
            let q1 = KVALUES_IQ4NL[(b >> 4) as usize] as i32;
            isum += q0 * (xb.qs[j] as i32) + q1 * (xb.qs[j + 16] as i32);
        }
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

/// Tích vô hướng 4 hàng `IQ4_NL` repacked (`RepackedQ4_0Block4`) dùng chung 1 lần nạp `x_blocks`.
pub fn gemv_4rows_iq4_nl(blocks: &[RepackedQ4_0Block4], x_blocks: &[BlockQ8_0]) -> [f32; 4] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 4];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut isum = 0i32;
            for j in 0..16 {
                let b = blk.qs[r][j];
                let q0 = KVALUES_IQ4NL[(b & 0x0F) as usize] as i32;
                let q1 = KVALUES_IQ4NL[(b >> 4) as usize] as i32;
                isum += q0 * (xb.qs[j] as i32) + q1 * (xb.qs[j + 16] as i32);
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// GEMM tile 4 hàng × `b` token cho `IQ4_NL` repacked (`RepackedQ4_0Block4`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_tile4_iq4_nl(
    tile_blocks: &[RepackedQ4_0Block4],
    panel_i32: &[i32],
    panel_d: &[f32],
    _panel_bsum: &[i32],
    nb: usize,
    b: usize,
    dst_4xb: &mut [f32],
) {
    let n_panels = b.div_ceil(16);
    for r in 0..4 {
        dst_4xb[r * b..(r + 1) * b].fill(0.0);
    }
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let p_i32_base = p * nb * 8 * 16;
        let p_d_base = p * nb * 16;
        for (blk_i, blk) in tile_blocks.iter().enumerate().take(nb) {
            let i32_off = p_i32_base + blk_i * 8 * 16;
            let d_off = p_d_base + blk_i * 16;
            for r in 0..4 {
                let d_w = blk.d_w[r];
                let qs = &blk.qs[r];
                let row_dst = &mut dst_4xb[r * b + t0..r * b + t0 + rem];
                for (lane, dst_slot) in row_dst.iter_mut().enumerate() {
                    let mut isum = 0i32;
                    for k4 in 0..4 {
                        let x_lo = panel_bytes(panel_i32, i32_off, k4, lane);
                        let x_hi = panel_bytes(panel_i32, i32_off, k4 + 4, lane);
                        for j in 0..4 {
                            let byte = qs[k4 * 4 + j];
                            let w_lo = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
                            let w_hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                            isum += w_lo * (x_lo[j] as i32) + w_hi * (x_hi[j] as i32);
                        }
                    }
                    *dst_slot += (isum as f32) * (d_w * panel_d[d_off + lane]);
                }
            }
        }
    }
}

/// GEMM đa tile 4 hàng cho `IQ4_NL`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_mtile4_iq4_nl(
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
        gemm_tile4_iq4_nl,
    );
}

/// Tích vô hướng 8 hàng `IQ4_NL` repacked (`RepackedQ4_0Block8`).
pub fn gemv_8rows_iq4_nl(blocks: &[RepackedQ4_0Block8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let nb = blocks.len().min(x_blocks.len());
    let mut sum = [0.0f32; 8];
    for (blk, xb) in blocks[..nb].iter().zip(x_blocks[..nb].iter()) {
        for (r, dst_s) in sum.iter_mut().enumerate() {
            let mut isum = 0i32;
            for k4 in 0..4 {
                for j in 0..4 {
                    let idx = k4 * 4 + j;
                    let b = blk.qs[k4][r][j];
                    let q0 = KVALUES_IQ4NL[(b & 0x0F) as usize] as i32;
                    let q1 = KVALUES_IQ4NL[(b >> 4) as usize] as i32;
                    isum += q0 * (xb.qs[idx] as i32) + q1 * (xb.qs[idx + 16] as i32);
                }
            }
            *dst_s += (isum as f32) * (blk.d_w[r] * xb.d);
        }
    }
    sum
}

/// GEMM tile 8 hàng × `b` token cho `IQ4_NL` repacked (`RepackedQ4_0Block8`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_tile8_iq4_nl(
    tile_blocks: &[RepackedQ4_0Block8],
    panel_i32: &[i32],
    panel_d: &[f32],
    _panel_bsum: &[i32],
    nb: usize,
    b: usize,
    valid_rows: usize,
    dst_8xb: &mut [f32],
) {
    let vr = valid_rows.min(8);
    let n_panels = b.div_ceil(16);
    for r in 0..vr {
        dst_8xb[r * b..(r + 1) * b].fill(0.0);
    }
    for p in 0..n_panels {
        let t0 = p * 16;
        let rem = (b - t0).min(16);
        let p_i32_base = p * nb * 8 * 16;
        let p_d_base = p * nb * 16;
        for (blk_i, blk) in tile_blocks.iter().enumerate().take(nb) {
            let i32_off = p_i32_base + blk_i * 8 * 16;
            let d_off = p_d_base + blk_i * 16;
            for r in 0..vr {
                let d_w = blk.d_w[r];
                let row_dst = &mut dst_8xb[r * b + t0..r * b + t0 + rem];
                for (lane, dst_slot) in row_dst.iter_mut().enumerate() {
                    let mut isum = 0i32;
                    for k4 in 0..4 {
                        let x_lo = panel_bytes(panel_i32, i32_off, k4, lane);
                        let x_hi = panel_bytes(panel_i32, i32_off, k4 + 4, lane);
                        for j in 0..4 {
                            let byte = blk.qs[k4][r][j];
                            let w_lo = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
                            let w_hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                            isum += w_lo * (x_lo[j] as i32) + w_hi * (x_hi[j] as i32);
                        }
                    }
                    *dst_slot += (isum as f32) * (d_w * panel_d[d_off + lane]);
                }
            }
        }
    }
}
