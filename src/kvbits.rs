//! `KVBits` (`arXiv:2612.40502`): nén KV cache sang mã tiềm ẩn `int4` nhóm 32
//! kèm **Absorbed Latent Attention** trực tiếp trên không gian nén (0 giải nén ra `[H_kv, D]`).
//!
//! Định dạng sidecar nhị phân `MMKV` v1 (32 byte header little-endian, 0 crate ngoài):
//! - `magic`: `"MMKV"` (4 B)
//! - `version`: `1` (u32)
//! - `n_layers`, `n_kv_heads`, `head_dim`, `rank` (`rank % 32 == 0`, `32..=256`) (4 × u32)
//! - `dtype`: `1` (`F16`) (u32)
//! - `reserved`: `0` (u32)
//! - Theo sau là `n_layers` tầng, mỗi tầng gồm 4 ma trận `f16` row-major:
//!   `E_k[rank, kv_width]`, `D_k[kv_width, rank]`, `E_v[rank, kv_width]`, `D_v[kv_width, rank]`.
//!
//! Toàn bộ module thuần Rust an toàn (**0 `unsafe`**).

use std::path::Path;

use half::f16;

use crate::error::{AppError, Result};
use crate::model::ModelConfig;
use crate::ops::simd::KernelTable;

/// Magic bytes của tệp sidecar `.kvbits`.
pub const MMKV_MAGIC: [u8; 4] = *b"MMKV";
/// Phiên bản định dạng `.kvbits` hiện hành.
pub const MMKV_VERSION: u32 = 1;
/// Mã kiểu lưu trữ `F16` cho ma trận encoder/decoder trong `.kvbits`.
pub const MMKV_DTYPE_F16: u32 = 1;
/// Kích thước header nhị phân `MMKV` v1.
pub const MMKV_HEADER_BYTES: usize = 32;
/// Kích thước nhóm lượng tử hoá `int4` đối xứng.
pub const KVBITS_GROUP: usize = 32;
/// Chiều tiềm ẩn `rank` tối đa hỗ trợ trên stack.
pub const MAX_KVBITS_RANK: usize = 256;
/// Số query heads tối đa xử lý đồng thời trong 1 lượt quét KV (`1` pass duy nhất qua `k_q4`/`v_q4`).
const HEAD_CHUNK: usize = 16;

/// Trọng số chiếu `(E_k, D_k, E_v, D_v)` cho 1 tầng transformer (đã giải mã sang `f32`).
#[derive(Debug, Clone)]
pub struct KvBitsLayer {
    pub rank: usize,
    pub kv_width: usize,
    /// `[rank, kv_width]` row-major.
    pub e_k: Vec<f32>,
    /// `[kv_width, rank]` row-major (`kv_width = n_kv_heads * head_dim`).
    pub d_k: Vec<f32>,
    /// `[rank, kv_width]` row-major.
    pub e_v: Vec<f32>,
    /// `[kv_width, rank]` row-major.
    pub d_v: Vec<f32>,
}

/// Bộ trọng số `KVBits` cho toàn bộ model.
#[derive(Debug, Clone)]
pub struct KvBitsWeights {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rank: usize,
    pub layers: Vec<KvBitsLayer>,
}

impl KvBitsWeights {
    /// Số byte mã `int4` đóng gói cho 1 vector (`K` hoặc `V`) của 1 token tại 1 tầng.
    #[inline]
    pub const fn packed_bytes_per_vec(rank: usize) -> usize {
        rank / 2
    }

    /// Số scale `f16` (`u16`) cho 1 vector (`K` hoặc `V`) của 1 token tại 1 tầng.
    #[inline]
    pub const fn scales_per_vec(rank: usize) -> usize {
        rank / KVBITS_GROUP
    }

    /// Tổng byte lưu trữ `KVBits` cho 1 token trên toàn bộ `n_layers` tầng (cả K và V).
    #[inline]
    pub const fn bytes_per_token(n_layers: usize, rank: usize) -> usize {
        n_layers * 2 * (Self::packed_bytes_per_vec(rank) + Self::scales_per_vec(rank) * 2)
    }

    /// Nạp và kiểm tra nghiêm ngặt sidecar `MMKV` v1 khớp `ModelConfig`.
    pub fn load(path: &Path, cfg: &ModelConfig) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(&raw, cfg, &path.display().to_string())
    }

    /// Parse từ byte slice (hữu ích cho unit test).
    pub fn from_bytes(raw: &[u8], cfg: &ModelConfig, label: &str) -> Result<Self> {
        if raw.len() < MMKV_HEADER_BYTES {
            return Err(AppError::InvalidInput(format!(
                "{label}: tệp quá ngắn ({} B < {MMKV_HEADER_BYTES} B)",
                raw.len()
            )));
        }
        if raw[0..4] != MMKV_MAGIC {
            return Err(AppError::InvalidInput(format!(
                "{label}: magic sai (cần \"MMKV\")"
            )));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let version = read_u32(4);
        let n_layers = read_u32(8) as usize;
        let n_kv_heads = read_u32(12) as usize;
        let head_dim = read_u32(16) as usize;
        let rank = read_u32(20) as usize;
        let dtype = read_u32(24);

        if version != MMKV_VERSION {
            return Err(AppError::InvalidInput(format!(
                "{label}: version {version} không hỗ trợ (cần {MMKV_VERSION})"
            )));
        }
        if dtype != MMKV_DTYPE_F16 {
            return Err(AppError::InvalidInput(format!(
                "{label}: dtype {dtype} không hỗ trợ (cần {MMKV_DTYPE_F16} = F16)"
            )));
        }
        if n_layers != cfg.n_layers || n_kv_heads != cfg.n_kv_heads || head_dim != cfg.head_dim {
            return Err(AppError::InvalidInput(format!(
                "{label}: cấu hình không khớp model (sidecar L={n_layers} Hkv={n_kv_heads} D={head_dim}, model L={} Hkv={} D={})",
                cfg.n_layers, cfg.n_kv_heads, cfg.head_dim
            )));
        }
        if !(KVBITS_GROUP..=MAX_KVBITS_RANK).contains(&rank) || !rank.is_multiple_of(KVBITS_GROUP) {
            return Err(AppError::InvalidInput(format!(
                "{label}: rank={rank} phải là bội số của {KVBITS_GROUP} trong khoảng {KVBITS_GROUP}..={MAX_KVBITS_RANK}"
            )));
        }

        let kv_width = cfg.kv_width();
        let mat_elems = rank
            .checked_mul(kv_width)
            .ok_or_else(|| AppError::InvalidInput(format!("{label}: tràn kích thước ma trận")))?;
        let mat_bytes = mat_elems
            .checked_mul(2)
            .ok_or_else(|| AppError::InvalidInput(format!("{label}: tràn byte ma trận")))?;
        let expected_bytes = MMKV_HEADER_BYTES
            .checked_add(
                n_layers
                    .checked_mul(4)
                    .and_then(|v| v.checked_mul(mat_bytes))
                    .ok_or_else(|| {
                        AppError::InvalidInput(format!("{label}: tràn kích thước tệp"))
                    })?,
            )
            .ok_or_else(|| AppError::InvalidInput(format!("{label}: tràn kích thước tệp")))?;

        if raw.len() != expected_bytes {
            return Err(AppError::InvalidInput(format!(
                "{label}: kích thước tệp sai ({} B != {expected_bytes} B)",
                raw.len()
            )));
        }

        let decode_mat = |off: usize| -> Vec<f32> {
            raw[off..off + mat_bytes]
                .chunks_exact(2)
                .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect()
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut pos = MMKV_HEADER_BYTES;
        for _ in 0..n_layers {
            let e_k = decode_mat(pos);
            pos += mat_bytes;
            let d_k = decode_mat(pos);
            pos += mat_bytes;
            let e_v = decode_mat(pos);
            pos += mat_bytes;
            let d_v = decode_mat(pos);
            pos += mat_bytes;
            layers.push(KvBitsLayer {
                rank,
                kv_width,
                e_k,
                d_k,
                e_v,
                d_v,
            });
        }

        Ok(Self {
            n_layers,
            n_kv_heads,
            head_dim,
            rank,
            layers,
        })
    }

    /// Tổng dung lượng trọng số `f32` trên RAM.
    pub fn weights_ram_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.e_k.len() + l.d_k.len() + l.e_v.len() + l.d_v.len()) * 4)
            .sum()
    }
}

/// Lượng tử hoá vector `u` (`rank % 32 == 0`) sang `int4` đối xứng `[-7, 7]` + scale `f16`.
/// Khớp bit-for-bit với `pack_int4_g32_numpy` trong `engine/tools/kvbits/train_kvbits.py`.
#[inline]
pub fn encode_int4_g32(u: &[f32], dst_q4: &mut [u8], dst_s_f16: &mut [u16]) {
    debug_assert_eq!(u.len() % KVBITS_GROUP, 0);
    debug_assert_eq!(dst_q4.len(), u.len() / 2);
    debug_assert_eq!(dst_s_f16.len(), u.len() / KVBITS_GROUP);

    for ((grp, q_out), s_out) in u
        .chunks_exact(KVBITS_GROUP)
        .zip(dst_q4.chunks_exact_mut(16))
        .zip(dst_s_f16.iter_mut())
    {
        let mut amax = 0.0f32;
        for &v in grp {
            amax = amax.max(v.abs());
        }
        let sc_h = f16::from_f32(amax / 7.0);
        let sc = sc_h.to_f32();
        *s_out = sc_h.to_bits();
        if sc == 0.0 {
            q_out.fill(0x88); // (0 + 8) | ((0 + 8) << 4)
            continue;
        }
        let inv = 1.0 / sc;
        for j in 0..16 {
            let q0 = ((grp[j] * inv).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
            let q1 = ((grp[j + 16] * inv).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
            q_out[j] = q0 | (q1 << 4);
        }
    }
}

/// Giải mã 1 vector `int4` nhóm 32 sang `f32`.
#[inline]
pub fn decode_int4_g32(q4: &[u8], s_f16: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % KVBITS_GROUP, 0);
    debug_assert_eq!(q4.len(), dst.len() / 2);
    debug_assert_eq!(s_f16.len(), dst.len() / KVBITS_GROUP);

    for ((q_blk, &s_bits), out_g) in q4
        .chunks_exact(16)
        .zip(s_f16.iter())
        .zip(dst.chunks_exact_mut(KVBITS_GROUP))
    {
        let sc = f16::from_bits(s_bits).to_f32();
        for j in 0..16 {
            let b = q_blk[j];
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = (b >> 4) as i32 - 8;
            out_g[j] = (q0 as f32) * sc;
            out_g[j + 16] = (q1 as f32) * sc;
        }
    }
}

/// Mã hoá cặp `(k, v)` post-RoPE của 1 token thành `(k_q4, k_s_f16, v_q4, v_s_f16)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_layer_kv(
    lw: &KvBitsLayer,
    k: &[f32],
    v: &[f32],
    dst_kq4: &mut [u8],
    dst_ks: &mut [u16],
    dst_vq4: &mut [u8],
    dst_vs: &mut [u16],
    kernels: &KernelTable,
) {
    let r = lw.rank;
    let kw = lw.kv_width;
    let mut u_buf = [0.0f32; MAX_KVBITS_RANK];
    let dot = kernels.dot_f32;

    for (dst, row) in u_buf[..r].iter_mut().zip(lw.e_k.chunks_exact(kw)) {
        *dst = dot(row, k);
    }
    encode_int4_g32(&u_buf[..r], dst_kq4, dst_ks);

    for (dst, row) in u_buf[..r].iter_mut().zip(lw.e_v.chunks_exact(kw)) {
        *dst = dot(row, v);
    }
    encode_int4_g32(&u_buf[..r], dst_vq4, dst_vs);
}

/// Absorbed Latent Attention trên mã `int4` nén cho 1 bước decode (`0` cấp phát heap).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kvbits_decode(
    cfg: &ModelConfig,
    lw: &KvBitsLayer,
    k_q4_all: &[u8],
    k_s_all: &[u16],
    v_q4_all: &[u8],
    v_s_all: &[u16],
    n_kv: usize,
    q: &[f32],
    out: &mut [f32],
    kernels: &KernelTable,
) {
    out.fill(0.0);
    if n_kv == 0 {
        return;
    }
    let n_heads = cfg.n_heads;
    let n_kv_heads = cfg.n_kv_heads;
    let gqa_group = n_heads / n_kv_heads;
    let hd = cfg.head_dim;
    let r = lw.rank;
    let q_bytes = r / 2;
    let n_grp = r / KVBITS_GROUP;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let dot = kernels.dot_f32;
    let axpy = kernels.axpy_f32;

    let mut q_lat = [[0.0f32; MAX_KVBITS_RANK]; HEAD_CHUNK];
    let mut o_lat = [[0.0f32; MAX_KVBITS_RANK]; HEAD_CHUNK];
    let mut m_i = [f32::NEG_INFINITY; HEAD_CHUNK];
    let mut l_i = [0.0f32; HEAD_CHUNK];
    let mut z_buf = [0.0f32; MAX_KVBITS_RANK];

    let mut h0 = 0usize;
    while h0 < n_heads {
        let ch = (n_heads - h0).min(HEAD_CHUNK);

        // 1) Hấp thụ D_k[kv_h]^T vào từng query head: q_lat = scale * (D_k[kv_h]^T @ q)
        for ci in 0..ch {
            let qh = h0 + ci;
            let kvh = qh / gqa_group;
            let q_vec = &q[qh * hd..(qh + 1) * hd];
            let dk_base = kvh * hd * r;
            let ql = &mut q_lat[ci][..r];
            ql.fill(0.0);
            for (d_idx, &qv) in q_vec.iter().enumerate() {
                let sv = qv * scale;
                let dk_row = &lw.d_k[dk_base + d_idx * r..dk_base + (d_idx + 1) * r];
                axpy(ql, sv, dk_row);
            }
            o_lat[ci][..r].fill(0.0);
            m_i[ci] = f32::NEG_INFINITY;
            l_i[ci] = 0.0;
        }

        // 2) Quét 1 lượt duy nhất qua [0..n_kv) trực tiếp trên mã int4 nén
        for t in 0..n_kv {
            let q_off = t * q_bytes;
            let s_off = t * n_grp;
            decode_int4_g32(
                &k_q4_all[q_off..q_off + q_bytes],
                &k_s_all[s_off..s_off + n_grp],
                &mut z_buf[..r],
            );
            let mut p_arr = [0.0f32; HEAD_CHUNK];
            for ci in 0..ch {
                let score = dot(&q_lat[ci][..r], &z_buf[..r]);
                let m_prev = m_i[ci];
                let m_new = m_prev.max(score);
                let alpha = if l_i[ci] == 0.0 {
                    0.0
                } else {
                    (m_prev - m_new).exp()
                };
                let p = (score - m_new).exp();
                m_i[ci] = m_new;
                l_i[ci] = l_i[ci] * alpha + p;
                p_arr[ci] = p;
                let ol = &mut o_lat[ci][..r];
                if alpha == 0.0 {
                    ol.fill(0.0);
                } else if alpha != 1.0 {
                    for v in ol.iter_mut() {
                        *v *= alpha;
                    }
                }
            }
            decode_int4_g32(
                &v_q4_all[q_off..q_off + q_bytes],
                &v_s_all[s_off..s_off + n_grp],
                &mut z_buf[..r],
            );
            for (ci, &p) in p_arr.iter().enumerate().take(ch) {
                axpy(&mut o_lat[ci][..r], p, &z_buf[..r]);
            }
        }

        // 3) Chiếu D_v[kv_h] @ (o_lat / l_i) về head_dim (1 lần duy nhất mỗi head)
        for ci in 0..ch {
            let qh = h0 + ci;
            let kvh = qh / gqa_group;
            let dv_base = kvh * hd * r;
            let inv_l = if l_i[ci] > 0.0 { 1.0 / l_i[ci] } else { 0.0 };
            let ol = &o_lat[ci][..r];
            let oh = &mut out[qh * hd..(qh + 1) * hd];
            for (d_idx, o_dst) in oh.iter_mut().enumerate() {
                let dv_row = &lw.d_v[dv_base + d_idx * r..dv_base + (d_idx + 1) * r];
                *o_dst = dot(dv_row, ol) * inv_l;
            }
        }

        h0 += ch;
    }
}

/// Absorbed Latent Attention nhân quả cho pha prefill batch `b` token.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kvbits_prefill(
    cfg: &ModelConfig,
    lw: &KvBitsLayer,
    k_q4_all: &[u8],
    k_s_all: &[u16],
    v_q4_all: &[u8],
    v_s_all: &[u16],
    start_pos: usize,
    b: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
    kernels: &KernelTable,
) {
    let qw = cfg.q_width();
    for t in 0..b {
        flash_attention_kvbits_decode(
            cfg,
            lw,
            k_q4_all,
            k_s_all,
            v_q4_all,
            v_s_all,
            start_pos + t + 1,
            &q_batch[t * qw..(t + 1) * qw],
            &mut out_batch[t * qw..(t + 1) * qw],
            kernels,
        );
    }
}
