//! Flash-Attention CPU (online softmax theo tile `Bk = 64`), hỗ trợ KV `F32`/`F16`/`Q8`.
//!
//! Thay vì giữ mảng `scores[n_ctx]` và quét 2 vòng tách biệt (nhân `Q·K` rồi mới `softmax` rồi
//! mới đọc `V`), mỗi đầu Q chỉ cần một buffer `scores` cố định 64 phần tử trên stack và cộng dồn
//! kết quả `O` bằng thuật toán online softmax (`docs/B-v2-spec.md §8`).
//! - Decode (`flash_attention_decode`): **0 cấp phát heap**.
//! - Prefill (`flash_attention_prefill`): chia token truy vấn song song trên `ThreadPool`, giữ mặt nạ nhân quả.

use crate::error::{AppError, Result};
use crate::kv_cache::{kv_q8_group_size, quantize_head_q8, CpuPagedKvPool, KvCache, KvLayerView};
use crate::kv_paged::KV_BLOCK_SIZE;
use crate::model::ModelConfig;
use crate::ops::simd::KernelTable;
use crate::thread_pool::ThreadPool;

#[inline(always)]
fn map_kv_pos(logical_pos: usize, block_table: Option<&[u32]>) -> usize {
    match block_table {
        None => logical_pos,
        Some(bt) => {
            (bt[logical_pos / KV_BLOCK_SIZE] as usize) * KV_BLOCK_SIZE
                + (logical_pos % KV_BLOCK_SIZE)
        }
    }
}

/// Kích thước tile khoá (K/V) trên CPU.
pub const FLASH_BK: usize = 64;

const STACK_HEAD_CAP: usize = 512;
const MAX_GQA_STACK_GROUP: usize = 8;

/// Tính chung `group` đầu Q dùng chung một `kv_head` trong mỗi tile K/V để tái dùng KV trên cache.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline]
fn flash_kv_group_online(
    q_heads: &[f32],
    group: usize,
    view: &KvLayerView<'_>,
    block_table: Option<&[u32]>,
    kv_head: usize,
    n_kv: usize,
    kv_width: usize,
    n_kv_heads: usize,
    hd: usize,
    scale: f32,
    kernels: &KernelTable,
    out_heads: &mut [f32],
) {
    debug_assert!((2..=MAX_GQA_STACK_GROUP).contains(&group));
    debug_assert!(hd <= STACK_HEAD_CAP);
    out_heads.fill(0.0);
    if n_kv == 0 {
        return;
    }

    let gs = kv_q8_group_size(hd);
    let n_grp = if hd == 0 { 1 } else { hd / gs };
    let mut q_i8_stack = [[0i8; STACK_HEAD_CAP]; MAX_GQA_STACK_GROUP];
    let mut q_s_stack = [[0.0f32; STACK_HEAD_CAP / 16]; MAX_GQA_STACK_GROUP];
    if matches!(view, KvLayerView::Q8 { .. }) {
        for g_idx in 0..group {
            let qh = &q_heads[g_idx * hd..(g_idx + 1) * hd];
            for (qh_g, (iq_g, s_slot)) in qh.chunks_exact(gs).zip(
                q_i8_stack[g_idx][..hd]
                    .chunks_exact_mut(gs)
                    .zip(q_s_stack[g_idx][..n_grp].iter_mut()),
            ) {
                *s_slot = quantize_head_q8(qh_g, iq_g) * scale;
            }
        }
    }

    let dot_f32 = kernels.dot_f32;
    let dot_i8 = kernels.dot_i8_i8;
    let axpy_f32 = kernels.axpy_f32;
    let axpy_i8 = kernels.axpy_i8;
    let cvt_f16 = kernels.cvt_f16_to_f32;
    let mut kv_f32_stack = [0.0f32; STACK_HEAD_CAP];

    let mut tile_scores = [[0.0f32; FLASH_BK]; MAX_GQA_STACK_GROUP];
    let mut m_i = [f32::NEG_INFINITY; MAX_GQA_STACK_GROUP];
    let mut l_i = [0.0f32; MAX_GQA_STACK_GROUP];

    let mut t0 = 0usize;
    while t0 < n_kv {
        let len = (n_kv - t0).min(FLASH_BK);
        let mut m_tile = [f32::NEG_INFINITY; MAX_GQA_STACK_GROUP];

        match view {
            KvLayerView::F32 { k, .. } => {
                for dt in 0..len {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let k_vec = &k[off..off + hd];
                    for g_idx in 0..group {
                        let s = dot_f32(&q_heads[g_idx * hd..(g_idx + 1) * hd], k_vec) * scale;
                        tile_scores[g_idx][dt] = s;
                        if s > m_tile[g_idx] {
                            m_tile[g_idx] = s;
                        }
                    }
                }
            }
            KvLayerView::F16 { k, .. } => {
                for dt in 0..len {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = (t * kv_width + kv_head * hd) * 2;
                    let k_bytes = &k[off..off + hd * 2];
                    cvt_f16(k_bytes, &mut kv_f32_stack[..hd]);
                    let k_vec = &kv_f32_stack[..hd];
                    for g_idx in 0..group {
                        let s = dot_f32(&q_heads[g_idx * hd..(g_idx + 1) * hd], k_vec) * scale;
                        tile_scores[g_idx][dt] = s;
                        if s > m_tile[g_idx] {
                            m_tile[g_idx] = s;
                        }
                    }
                }
            }
            KvLayerView::Q8 { k_q, k_s, .. } => {
                for dt in 0..len {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let s_base = (t * n_kv_heads + kv_head) * n_grp;
                    for g in 0..n_grp {
                        let goff = g * gs;
                        let kv_slice = &k_q[off + goff..off + goff + gs];
                        let ks = k_s[s_base + g];
                        for g_idx in 0..group {
                            let isum = dot_i8(&q_i8_stack[g_idx][goff..goff + gs], kv_slice);
                            let contrib = (isum as f32) * (ks * q_s_stack[g_idx][g]);
                            if g == 0 {
                                tile_scores[g_idx][dt] = contrib;
                            } else {
                                tile_scores[g_idx][dt] += contrib;
                            }
                        }
                    }
                    for g_idx in 0..group {
                        let s = tile_scores[g_idx][dt];
                        if s > m_tile[g_idx] {
                            m_tile[g_idx] = s;
                        }
                    }
                }
            }
            KvLayerView::KvBits { .. } => {
                unreachable!("KVBits dùng kvbits::flash_attention_kvbits_decode")
            }
        }

        let mut alpha = [0.0f32; MAX_GQA_STACK_GROUP];
        let mut m_new = [f32::NEG_INFINITY; MAX_GQA_STACK_GROUP];
        let mut active = [false; MAX_GQA_STACK_GROUP];
        for g_idx in 0..group {
            let mn = m_i[g_idx].max(m_tile[g_idx]);
            if !mn.is_finite() {
                continue;
            }
            active[g_idx] = true;
            m_new[g_idx] = mn;
            let a = if l_i[g_idx] == 0.0 {
                0.0
            } else {
                (m_i[g_idx] - mn).exp()
            };
            alpha[g_idx] = a;
            let oh = &mut out_heads[g_idx * hd..(g_idx + 1) * hd];
            if a == 0.0 {
                oh.fill(0.0);
            } else if a != 1.0 {
                for o in oh.iter_mut() {
                    *o *= a;
                }
            }
        }

        let mut l_tile = [0.0f32; MAX_GQA_STACK_GROUP];
        match view {
            KvLayerView::F32 { v, .. } => {
                for dt in 0..len {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let v_vec = &v[off..off + hd];
                    for g_idx in 0..group {
                        if !active[g_idx] {
                            continue;
                        }
                        let p = (tile_scores[g_idx][dt] - m_new[g_idx]).exp();
                        l_tile[g_idx] += p;
                        axpy_f32(&mut out_heads[g_idx * hd..(g_idx + 1) * hd], p, v_vec);
                    }
                }
            }
            KvLayerView::F16 { v, .. } => {
                for dt in 0..len {
                    let mut p_g = [0.0f32; MAX_GQA_STACK_GROUP];
                    let mut any_active = false;
                    for g_idx in 0..group {
                        if active[g_idx] {
                            let p = (tile_scores[g_idx][dt] - m_new[g_idx]).exp();
                            p_g[g_idx] = p;
                            l_tile[g_idx] += p;
                            any_active = true;
                        }
                    }
                    if !any_active {
                        continue;
                    }
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = (t * kv_width + kv_head * hd) * 2;
                    let v_bytes = &v[off..off + hd * 2];
                    cvt_f16(v_bytes, &mut kv_f32_stack[..hd]);
                    let v_vec = &kv_f32_stack[..hd];
                    for g_idx in 0..group {
                        if active[g_idx] {
                            axpy_f32(
                                &mut out_heads[g_idx * hd..(g_idx + 1) * hd],
                                p_g[g_idx],
                                v_vec,
                            );
                        }
                    }
                }
            }
            KvLayerView::Q8 { v_q, v_s, .. } => {
                for dt in 0..len {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let s_base = (t * n_kv_heads + kv_head) * n_grp;
                    let mut p_g = [0.0f32; MAX_GQA_STACK_GROUP];
                    for g_idx in 0..group {
                        if active[g_idx] {
                            let p = (tile_scores[g_idx][dt] - m_new[g_idx]).exp();
                            p_g[g_idx] = p;
                            l_tile[g_idx] += p;
                        }
                    }
                    for g in 0..n_grp {
                        let goff = g * gs;
                        let vs = v_s[s_base + g];
                        let vq_slice = &v_q[off + goff..off + goff + gs];
                        for g_idx in 0..group {
                            if active[g_idx] {
                                let pv = p_g[g_idx] * vs;
                                axpy_i8(
                                    &mut out_heads[g_idx * hd + goff..g_idx * hd + goff + gs],
                                    pv,
                                    vq_slice,
                                );
                            }
                        }
                    }
                }
            }
            KvLayerView::KvBits { .. } => {
                unreachable!("KVBits dùng kvbits::flash_attention_kvbits_decode")
            }
        }

        for g_idx in 0..group {
            if active[g_idx] {
                m_i[g_idx] = m_new[g_idx];
                l_i[g_idx] = l_i[g_idx] * alpha[g_idx] + l_tile[g_idx];
            }
        }
        t0 += len;
    }

    for (g_idx, &l_val) in l_i[..group].iter().enumerate() {
        if l_val > 0.0 {
            let inv_l = 1.0 / l_val;
            for o in out_heads[g_idx * hd..(g_idx + 1) * hd].iter_mut() {
                *o *= inv_l;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn flash_head_online(
    q_head: &[f32],
    view: &KvLayerView<'_>,
    block_table: Option<&[u32]>,
    kv_head: usize,
    n_kv: usize,
    kv_width: usize,
    n_kv_heads: usize,
    hd: usize,
    scale: f32,
    kernels: &KernelTable,
    out_head: &mut [f32],
) {
    out_head.fill(0.0);
    if n_kv == 0 {
        return;
    }

    let gs = kv_q8_group_size(hd);
    let n_grp = if hd == 0 { 1 } else { hd / gs };
    let mut q_i8_stack = [0i8; STACK_HEAD_CAP];
    let mut q_i8_heap = Vec::new();
    let mut q_s_stack = [0.0f32; STACK_HEAD_CAP / 16];
    let mut q_s_heap = Vec::new();
    let (q_i8, q_scales): (&[i8], &[f32]) = match view {
        KvLayerView::Q8 { .. } => {
            let dst = if hd <= q_i8_stack.len() {
                &mut q_i8_stack[..hd]
            } else {
                q_i8_heap.resize(hd, 0);
                &mut q_i8_heap[..hd]
            };
            let scales_dst = if n_grp <= q_s_stack.len() {
                &mut q_s_stack[..n_grp]
            } else {
                q_s_heap.resize(n_grp, 0.0);
                &mut q_s_heap[..n_grp]
            };
            for (g, (qh_g, (iq_g, s_slot))) in q_head
                .chunks_exact(gs)
                .zip(dst.chunks_exact_mut(gs).zip(scales_dst.iter_mut()))
                .enumerate()
            {
                let _ = g;
                *s_slot = quantize_head_q8(qh_g, iq_g) * scale;
            }
            (&*dst, &*scales_dst)
        }
        _ => (&[], &[]),
    };

    let dot_f32 = kernels.dot_f32;
    let dot_f16 = kernels.dot_f16;
    let dot_i8 = kernels.dot_i8_i8;
    let axpy_f32 = kernels.axpy_f32;
    let axpy_f16 = kernels.axpy_f16;
    let axpy_i8 = kernels.axpy_i8;

    let mut tile_scores = [0.0f32; FLASH_BK];
    let mut m_i = f32::NEG_INFINITY;
    let mut l_i = 0.0f32;

    let mut t0 = 0usize;
    while t0 < n_kv {
        let len = (n_kv - t0).min(FLASH_BK);
        let mut m_tile = f32::NEG_INFINITY;

        match view {
            KvLayerView::F32 { k, .. } => {
                for (dt, sc) in tile_scores[..len].iter_mut().enumerate() {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let s = dot_f32(q_head, &k[off..off + hd]) * scale;
                    *sc = s;
                    if s > m_tile {
                        m_tile = s;
                    }
                }
            }
            KvLayerView::F16 { k, .. } => {
                for (dt, sc) in tile_scores[..len].iter_mut().enumerate() {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = (t * kv_width + kv_head * hd) * 2;
                    let s = dot_f16(&k[off..off + hd * 2], q_head) * scale;
                    *sc = s;
                    if s > m_tile {
                        m_tile = s;
                    }
                }
            }
            KvLayerView::Q8 { k_q, k_s, .. } => {
                for (dt, sc) in tile_scores[..len].iter_mut().enumerate() {
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let s_base = (t * n_kv_heads + kv_head) * n_grp;
                    let mut s = 0.0f32;
                    for g in 0..n_grp {
                        let goff = g * gs;
                        let isum =
                            dot_i8(&q_i8[goff..goff + gs], &k_q[off + goff..off + goff + gs]);
                        s += (isum as f32) * (k_s[s_base + g] * q_scales[g]);
                    }
                    *sc = s;
                    if s > m_tile {
                        m_tile = s;
                    }
                }
            }
            KvLayerView::KvBits { .. } => {
                unreachable!("KVBits dùng kvbits::flash_attention_kvbits_decode")
            }
        }

        let m_new = m_i.max(m_tile);
        if !m_new.is_finite() {
            t0 += len;
            continue;
        }
        let alpha = if l_i == 0.0 { 0.0 } else { (m_i - m_new).exp() };
        if alpha == 0.0 {
            out_head.fill(0.0);
        } else if alpha != 1.0 {
            for o in out_head.iter_mut() {
                *o *= alpha;
            }
        }

        let mut l_tile = 0.0f32;
        match view {
            KvLayerView::F32 { v, .. } => {
                for (dt, &sc) in tile_scores[..len].iter().enumerate() {
                    let p = (sc - m_new).exp();
                    l_tile += p;
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    axpy_f32(out_head, p, &v[off..off + hd]);
                }
            }
            KvLayerView::F16 { v, .. } => {
                for (dt, &sc) in tile_scores[..len].iter().enumerate() {
                    let p = (sc - m_new).exp();
                    l_tile += p;
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = (t * kv_width + kv_head * hd) * 2;
                    axpy_f16(out_head, p, &v[off..off + hd * 2]);
                }
            }
            KvLayerView::Q8 { v_q, v_s, .. } => {
                for (dt, &sc) in tile_scores[..len].iter().enumerate() {
                    let p = (sc - m_new).exp();
                    l_tile += p;
                    let t = map_kv_pos(t0 + dt, block_table);
                    let off = t * kv_width + kv_head * hd;
                    let s_base = (t * n_kv_heads + kv_head) * n_grp;
                    for g in 0..n_grp {
                        let goff = g * gs;
                        let pv = p * v_s[s_base + g];
                        axpy_i8(
                            &mut out_head[goff..goff + gs],
                            pv,
                            &v_q[off + goff..off + goff + gs],
                        );
                    }
                }
            }
            KvLayerView::KvBits { .. } => {
                unreachable!("KVBits dùng kvbits::flash_attention_kvbits_decode")
            }
        }

        m_i = m_new;
        l_i = l_i * alpha + l_tile;
        t0 += len;
    }

    if l_i > 0.0 {
        let inv_l = 1.0 / l_i;
        for o in out_head.iter_mut() {
            *o *= inv_l;
        }
    }
}

/// Flash-Attention cho 1 token trong pha decode (0 cấp phát heap).
pub fn flash_attention_decode(
    cfg: &ModelConfig,
    kv: &KvCache,
    layer: usize,
    n_kv: usize,
    q: &[f32],
    out: &mut [f32],
    kernels: &KernelTable,
) -> Result<()> {
    flash_attention_decode_with_pool(cfg, kv, layer, n_kv, q, out, kernels, None)
}

/// Flash-Attention decode hỗ trợ song song theo từng `q_head` trên `ThreadPool` (0 cấp phát heap, bit-exact).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_with_pool(
    cfg: &ModelConfig,
    kv: &KvCache,
    layer: usize,
    n_kv: usize,
    q: &[f32],
    out: &mut [f32],
    kernels: &KernelTable,
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let hd = cfg.head_dim;
    let qw = cfg.q_width();
    if q.len() != qw {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn.layer.{layer}.q"),
            expected: vec![qw],
            got: vec![q.len()],
        });
    }
    if out.len() != qw {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn.layer.{layer}.out"),
            expected: vec![qw],
            got: vec![out.len()],
        });
    }
    let view = kv.layer_view(layer, n_kv)?;
    let group = cfg.group_size();
    let kvw = cfg.kv_width();
    let n_kvh = cfg.n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    let use_group = (2..=MAX_GQA_STACK_GROUP).contains(&group) && hd <= STACK_HEAD_CAP;
    if use_group {
        let g_stride = group * hd;
        if let Some(p) = pool {
            if p.num_threads() > 1 && n_kvh >= 2 && n_kv >= 64 {
                p.parallel_for_mut(out, g_stride, |elem_off, out_slice| {
                    debug_assert_eq!(elem_off % g_stride, 0);
                    debug_assert_eq!(out_slice.len() % g_stride, 0);
                    let kvh_base = elem_off / g_stride;
                    for (local_kvh, out_group) in out_slice.chunks_exact_mut(g_stride).enumerate() {
                        let kv_head = kvh_base + local_kvh;
                        flash_kv_group_online(
                            &q[kv_head * g_stride..(kv_head + 1) * g_stride],
                            group,
                            &view,
                            None,
                            kv_head,
                            n_kv,
                            kvw,
                            n_kvh,
                            hd,
                            scale,
                            kernels,
                            out_group,
                        );
                    }
                });
                return Ok(());
            }
        }
        for kv_head in 0..n_kvh {
            let off_h = kv_head * g_stride;
            flash_kv_group_online(
                &q[off_h..off_h + g_stride],
                group,
                &view,
                None,
                kv_head,
                n_kv,
                kvw,
                n_kvh,
                hd,
                scale,
                kernels,
                &mut out[off_h..off_h + g_stride],
            );
        }
        return Ok(());
    }

    if let Some(p) = pool {
        if p.num_threads() > 1 && cfg.n_heads >= 4 && n_kv >= 64 {
            p.parallel_for_mut(out, hd, |elem_off, out_slice| {
                debug_assert_eq!(elem_off % hd, 0);
                debug_assert_eq!(out_slice.len() % hd, 0);
                let head_base = elem_off / hd;
                for (local_h, out_head) in out_slice.chunks_exact_mut(hd).enumerate() {
                    let head = head_base + local_h;
                    let kv_head = head / group;
                    let q_head = &q[head * hd..(head + 1) * hd];
                    flash_head_online(
                        q_head, &view, None, kv_head, n_kv, kvw, n_kvh, hd, scale, kernels,
                        out_head,
                    );
                }
            });
            return Ok(());
        }
    }

    for head in 0..cfg.n_heads {
        let kv_head = head / group;
        let q_head = &q[head * hd..(head + 1) * hd];
        let out_head = &mut out[head * hd..(head + 1) * hd];
        flash_head_online(
            q_head, &view, None, kv_head, n_kv, kvw, n_kvh, hd, scale, kernels, out_head,
        );
    }
    Ok(())
}

/// Flash-Attention cho `n_tokens` liên tiếp trong pha prefill (mặt nạ nhân quả, song song trên `ThreadPool`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_prefill(
    cfg: &ModelConfig,
    kv: &KvCache,
    layer: usize,
    start_pos: usize,
    n_tokens: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if n_tokens == 0 {
        return Ok(());
    }
    let qw = cfg.q_width();
    let need = n_tokens * qw;
    if q_batch.len() != need {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn_prefill.layer.{layer}.q"),
            expected: vec![need],
            got: vec![q_batch.len()],
        });
    }
    if out_batch.len() != need {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn_prefill.layer.{layer}.out"),
            expected: vec![need],
            got: vec![out_batch.len()],
        });
    }

    let total_kv = start_pos + n_tokens;
    let view = kv.layer_view(layer, total_kv)?;
    let hd = cfg.head_dim;
    let group = cfg.group_size();
    let kvw = cfg.kv_width();
    let n_kvh = cfg.n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    // Chia chunk theo bội số `qw` để mỗi worker xử lý trọn một dải token rời nhau.
    pool.parallel_for_mut(out_batch, qw, |elem_off, out_slice| {
        debug_assert_eq!(elem_off % qw, 0);
        debug_assert_eq!(out_slice.len() % qw, 0);
        let tok_base = elem_off / qw;
        for (local_i, (q_tok, out_tok)) in q_batch[elem_off..elem_off + out_slice.len()]
            .chunks_exact(qw)
            .zip(out_slice.chunks_exact_mut(qw))
            .enumerate()
        {
            let n_kv = start_pos + tok_base + local_i + 1;
            if (2..=MAX_GQA_STACK_GROUP).contains(&group) && hd <= STACK_HEAD_CAP {
                let g_stride = group * hd;
                for kv_head in 0..n_kvh {
                    let off_h = kv_head * g_stride;
                    flash_kv_group_online(
                        &q_tok[off_h..off_h + g_stride],
                        group,
                        &view,
                        None,
                        kv_head,
                        n_kv,
                        kvw,
                        n_kvh,
                        hd,
                        scale,
                        kernels,
                        &mut out_tok[off_h..off_h + g_stride],
                    );
                }
            } else {
                for head in 0..cfg.n_heads {
                    let kv_head = head / group;
                    let q_head = &q_tok[head * hd..(head + 1) * hd];
                    let out_head = &mut out_tok[head * hd..(head + 1) * hd];
                    flash_head_online(
                        q_head, &view, None, kv_head, n_kv, kvw, n_kvh, hd, scale, kernels,
                        out_head,
                    );
                }
            }
        }
    });

    Ok(())
}

/// Paged Flash-Attention decode over a shared `CpuPagedKvPool` (0 heap alloc, bit-exact with contiguous).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_paged(
    cfg: &ModelConfig,
    pool_kv: &CpuPagedKvPool,
    block_table: &[u32],
    layer: usize,
    n_kv: usize,
    q: &[f32],
    out: &mut [f32],
    kernels: &KernelTable,
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let hd = cfg.head_dim;
    let qw = cfg.q_width();
    if q.len() != qw || out.len() != qw {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn_paged.layer.{layer}"),
            expected: vec![qw],
            got: vec![q.len()],
        });
    }
    let need_blocks = n_kv.div_ceil(KV_BLOCK_SIZE);
    if block_table.len() < need_blocks {
        return Err(AppError::InvalidInput(format!(
            "paged block_table quá ngắn: có {}, cần {need_blocks} cho n_kv={n_kv}",
            block_table.len()
        )));
    }
    let guard = pool_kv.read_guard();
    let view = guard.full_layer_view(layer)?;
    let group = cfg.group_size();
    let kvw = cfg.kv_width();
    let n_kvh = cfg.n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    let use_group = (2..=MAX_GQA_STACK_GROUP).contains(&group) && hd <= STACK_HEAD_CAP;
    if use_group {
        let g_stride = group * hd;
        if let Some(p) = pool {
            if p.num_threads() > 1 && n_kvh >= 2 && n_kv >= 64 {
                p.parallel_for_mut(out, g_stride, |elem_off, out_slice| {
                    let kvh_base = elem_off / g_stride;
                    for (local_kvh, out_group) in out_slice.chunks_exact_mut(g_stride).enumerate() {
                        let kv_head = kvh_base + local_kvh;
                        flash_kv_group_online(
                            &q[kv_head * g_stride..(kv_head + 1) * g_stride],
                            group,
                            &view,
                            Some(block_table),
                            kv_head,
                            n_kv,
                            kvw,
                            n_kvh,
                            hd,
                            scale,
                            kernels,
                            out_group,
                        );
                    }
                });
                return Ok(());
            }
        }
        for kv_head in 0..n_kvh {
            let off_h = kv_head * g_stride;
            flash_kv_group_online(
                &q[off_h..off_h + g_stride],
                group,
                &view,
                Some(block_table),
                kv_head,
                n_kv,
                kvw,
                n_kvh,
                hd,
                scale,
                kernels,
                &mut out[off_h..off_h + g_stride],
            );
        }
        return Ok(());
    }

    if let Some(p) = pool {
        if p.num_threads() > 1 && cfg.n_heads >= 4 && n_kv >= 64 {
            p.parallel_for_mut(out, hd, |elem_off, out_slice| {
                let head_base = elem_off / hd;
                for (local_h, out_head) in out_slice.chunks_exact_mut(hd).enumerate() {
                    let head = head_base + local_h;
                    let kv_head = head / group;
                    flash_head_online(
                        &q[head * hd..(head + 1) * hd],
                        &view,
                        Some(block_table),
                        kv_head,
                        n_kv,
                        kvw,
                        n_kvh,
                        hd,
                        scale,
                        kernels,
                        out_head,
                    );
                }
            });
            return Ok(());
        }
    }

    for head in 0..cfg.n_heads {
        let kv_head = head / group;
        flash_head_online(
            &q[head * hd..(head + 1) * hd],
            &view,
            Some(block_table),
            kv_head,
            n_kv,
            kvw,
            n_kvh,
            hd,
            scale,
            kernels,
            &mut out[head * hd..(head + 1) * hd],
        );
    }
    Ok(())
}

/// Paged Flash-Attention causal prefill over a shared `CpuPagedKvPool`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_prefill_paged(
    cfg: &ModelConfig,
    pool_kv: &CpuPagedKvPool,
    block_table: &[u32],
    layer: usize,
    start_pos: usize,
    n_tokens: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if n_tokens == 0 {
        return Ok(());
    }
    let qw = cfg.q_width();
    let need = n_tokens * qw;
    if q_batch.len() != need || out_batch.len() != need {
        return Err(AppError::ShapeMismatch {
            tensor: format!("flash_attn_prefill_paged.layer.{layer}"),
            expected: vec![need],
            got: vec![q_batch.len()],
        });
    }
    let total_kv = start_pos + n_tokens;
    let need_blocks = total_kv.div_ceil(KV_BLOCK_SIZE);
    if block_table.len() < need_blocks {
        return Err(AppError::InvalidInput(format!(
            "paged block_table quá ngắn: có {}, cần {need_blocks} cho total_kv={total_kv}",
            block_table.len()
        )));
    }
    let guard = pool_kv.read_guard();
    let view = guard.full_layer_view(layer)?;
    let hd = cfg.head_dim;
    let group = cfg.group_size();
    let kvw = cfg.kv_width();
    let n_kvh = cfg.n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    pool.parallel_for_mut(out_batch, qw, |elem_off, out_slice| {
        let tok_base = elem_off / qw;
        for (local_i, (q_tok, out_tok)) in q_batch[elem_off..elem_off + out_slice.len()]
            .chunks_exact(qw)
            .zip(out_slice.chunks_exact_mut(qw))
            .enumerate()
        {
            let n_kv = start_pos + tok_base + local_i + 1;
            if (2..=MAX_GQA_STACK_GROUP).contains(&group) && hd <= STACK_HEAD_CAP {
                let g_stride = group * hd;
                for kv_head in 0..n_kvh {
                    let off_h = kv_head * g_stride;
                    flash_kv_group_online(
                        &q_tok[off_h..off_h + g_stride],
                        group,
                        &view,
                        Some(block_table),
                        kv_head,
                        n_kv,
                        kvw,
                        n_kvh,
                        hd,
                        scale,
                        kernels,
                        &mut out_tok[off_h..off_h + g_stride],
                    );
                }
            } else {
                for head in 0..cfg.n_heads {
                    let kv_head = head / group;
                    flash_head_online(
                        &q_tok[head * hd..(head + 1) * hd],
                        &view,
                        Some(block_table),
                        kv_head,
                        n_kv,
                        kvw,
                        n_kvh,
                        hd,
                        scale,
                        kernels,
                        &mut out_tok[head * hd..(head + 1) * hd],
                    );
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Metadata, Value};
    use crate::kv_cache::{KvMode, KvType};
    use crate::ops::softmax_inplace;

    fn test_cfg(head_dim: usize) -> ModelConfig {
        let mut m = Metadata::default();
        m.insert("general.architecture".into(), Value::String("t".into()));
        m.insert("t.block_count".into(), Value::U32(1));
        m.insert(
            "t.embedding_length".into(),
            Value::U32((head_dim * 4) as u32),
        );
        m.insert("t.feed_forward_length".into(), Value::U32(64));
        m.insert("t.attention.head_count".into(), Value::U32(4));
        m.insert("t.attention.head_count_kv".into(), Value::U32(2));
        m.insert("t.attention.key_length".into(), Value::U32(head_dim as u32));
        m.insert("t.vocab_size".into(), Value::U32(16));
        ModelConfig::from_metadata(&m).unwrap()
    }

    fn naive_attention(
        cfg: &ModelConfig,
        k_all: &[f32],
        v_all: &[f32],
        n_kv: usize,
        q: &[f32],
    ) -> Vec<f32> {
        let hd = cfg.head_dim;
        let kvw = cfg.kv_width();
        let group = cfg.group_size();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; cfg.q_width()];
        let mut scores = vec![0.0f32; n_kv];

        for head in 0..cfg.n_heads {
            let kv_head = head / group;
            let qh = &q[head * hd..(head + 1) * hd];
            for (t, slot) in scores.iter_mut().enumerate().take(n_kv) {
                let off = t * kvw + kv_head * hd;
                let dot: f32 = qh
                    .iter()
                    .zip(&k_all[off..off + hd])
                    .map(|(a, b)| a * b)
                    .sum();
                *slot = dot * scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut out[head * hd..(head + 1) * hd];
            for (t, &p) in scores.iter().enumerate() {
                let off = t * kvw + kv_head * hd;
                for (o, &vj) in oh.iter_mut().zip(&v_all[off..off + hd]) {
                    *o += p * vj;
                }
            }
        }
        out
    }

    #[test]
    fn test_flash_attn_matches_naive() {
        let kernels = KernelTable::auto_detect();
        let pool = ThreadPool::new(4);

        for hd in [64usize, 80, 96, 128] {
            let cfg = test_cfg(hd);
            let n_total = 200usize;
            let kvw = cfg.kv_width();
            let qw = cfg.q_width();

            let mut kv_f32 =
                KvCache::with_options(&cfg, n_total, KvType::F32, KvMode::Strict, false).unwrap();
            let mut kv_f16 =
                KvCache::with_options(&cfg, n_total, KvType::F16, KvMode::Strict, false).unwrap();
            let mut kv_q8 =
                KvCache::with_options(&cfg, n_total, KvType::Q8, KvMode::Strict, false).unwrap();

            let mut k_all = Vec::with_capacity(n_total * kvw);
            let mut v_all = Vec::with_capacity(n_total * kvw);
            for t in 0..n_total {
                for j in 0..kvw {
                    k_all.push(((t * 17 + j * 3) as f32 * 0.11).sin() * 1.3);
                    v_all.push(((t * 11 + j * 7) as f32 * 0.09).cos() * 0.9);
                }
            }
            kv_f32.append_batch(0, 0, n_total, &k_all, &v_all).unwrap();
            kv_f16.append_batch(0, 0, n_total, &k_all, &v_all).unwrap();
            kv_q8.append_batch(0, 0, n_total, &k_all, &v_all).unwrap();

            for n_kv in [1usize, 7, 64, 65, 200] {
                let q: Vec<f32> = (0..qw)
                    .map(|i| ((i + n_kv * 5) as f32 * 0.23).sin() * 1.1)
                    .collect();
                let expected = naive_attention(&cfg, &k_all, &v_all, n_kv, &q);
                let mut got_f32 = vec![0.0f32; qw];
                flash_attention_decode(&cfg, &kv_f32, 0, n_kv, &q, &mut got_f32, &kernels).unwrap();
                for (a, b) in got_f32.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "decode f32 hd={hd} n_kv={n_kv}: {a} vs {b}"
                    );
                }

                let mut got_f16 = vec![0.0f32; qw];
                flash_attention_decode(&cfg, &kv_f16, 0, n_kv, &q, &mut got_f16, &kernels).unwrap();
                for (a, b) in got_f16.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 5e-3,
                        "decode f16 hd={hd} n_kv={n_kv}: {a} vs {b}"
                    );
                }

                let mut got_q8 = vec![0.0f32; qw];
                flash_attention_decode(&cfg, &kv_q8, 0, n_kv, &q, &mut got_q8, &kernels).unwrap();
                for (a, b) in got_q8.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 0.05,
                        "decode q8 hd={hd} n_kv={n_kv}: {a} vs {b}"
                    );
                }
            }

            // Prefill nhân quả song song cho 32 token bắt đầu từ pos=40
            let start_pos = 40usize;
            let n_tok = 32usize;
            let q_batch: Vec<f32> = (0..n_tok * qw)
                .map(|i| ((i as f32) * 0.17).sin() * 0.8)
                .collect();
            let mut out_batch = vec![0.0f32; n_tok * qw];
            flash_attention_prefill(
                &cfg,
                &kv_f32,
                0,
                start_pos,
                n_tok,
                &q_batch,
                &mut out_batch,
                &kernels,
                &pool,
            )
            .unwrap();
            let mut out_f16 = vec![0.0f32; n_tok * qw];
            flash_attention_prefill(
                &cfg,
                &kv_f16,
                0,
                start_pos,
                n_tok,
                &q_batch,
                &mut out_f16,
                &kernels,
                &pool,
            )
            .unwrap();
            let mut out_q8 = vec![0.0f32; n_tok * qw];
            flash_attention_prefill(
                &cfg,
                &kv_q8,
                0,
                start_pos,
                n_tok,
                &q_batch,
                &mut out_q8,
                &kernels,
                &pool,
            )
            .unwrap();
            for qi in 0..n_tok {
                let ref_tok = naive_attention(
                    &cfg,
                    &k_all,
                    &v_all,
                    start_pos + qi + 1,
                    &q_batch[qi * qw..(qi + 1) * qw],
                );
                let s = qi * qw;
                for (i, &b) in ref_tok.iter().enumerate() {
                    assert!(
                        (out_batch[s + i] - b).abs() < 1e-5,
                        "prefill f32 hd={hd} qi={qi}: {} vs {b}",
                        out_batch[s + i]
                    );
                    assert!(
                        (out_f16[s + i] - b).abs() < 5e-3,
                        "prefill f16 hd={hd} qi={qi}: {} vs {b}",
                        out_f16[s + i]
                    );
                    assert!(
                        (out_q8[s + i] - b).abs() < 0.05,
                        "prefill q8 hd={hd} qi={qi}: {} vs {b}",
                        out_q8[s + i]
                    );
                }
            }
        }
    }
}
