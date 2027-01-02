//! Forward pass của một khối transformer (attention GQA + SwiGLU FFN).

use crate::error::AppError;
use crate::error::Result;
use crate::kv_cache::{CpuPagedKvPool, KvCache, KvType};
use crate::kv_paged::KV_BLOCK_SIZE;
use crate::kvbits::{
    encode_layer_kv, flash_attention_kvbits_decode, flash_attention_kvbits_prefill, KvBitsWeights,
    MAX_KVBITS_RANK,
};
use crate::model::repack::{RepackedLayerWeights, RepackedQkv};
use crate::model::scratch::{BatchScratch, Scratch};
use crate::model::weights::LayerWeights;
use crate::model::ModelConfig;
use crate::ops::{
    add_inplace, apply_rope_cached_with_layout, flash_attention_decode,
    flash_attention_decode_paged, flash_attention_decode_with_pool, flash_attention_prefill,
    flash_attention_prefill_paged, matmul_pair_with, matmul_qkv_with, matmul_repacked_pair_with,
    matmul_repacked_qkv_with, matmul_repacked_with, matmul_with, matvec_pair_with, matvec_qkv_with,
    matvec_repacked_pair_prequant_with, matvec_repacked_pair_with, matvec_repacked_prequant_with,
    matvec_repacked_qkv_prequant_with, matvec_repacked_qkv_with, matvec_repacked_with, matvec_with,
    rmsnorm, rmsnorm_quantize_q8_0, rmsnorm_quantize_q8_k, swiglu, swiglu_quantize_q8_0,
    swiglu_quantize_q8_k, KernelTable, MatmulScratch, QuantScratch, RopeLayout,
};
use crate::thread_pool::ThreadPool;

/// Ngữ cảnh thực thi được chia sẻ giữa các layer (kernel SIMD, thread pool, bố cục RoPE).
pub struct ExecContext<'a> {
    pub kernels: &'a KernelTable,
    pub pool: &'a ThreadPool,
    pub rope_layout: RopeLayout,
    pub kvbits: Option<&'a KvBitsWeights>,
}

/// Chạy một khối `layer` tại vị trí `pos` trên `Scratch` (không cấp phát).
#[allow(clippy::too_many_arguments)]
pub fn forward_layer(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    kv: &mut KvCache,
    layer: usize,
    pos: usize,
    s: &mut Scratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    forward_layer_traced(cfg, lw, repacked, kv, layer, pos, s, exec, None)
}

/// Giống `forward_layer`, tùy chọn chép residual `post_attn` ngay sau `x += attn_proj`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_traced(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    kv: &mut KvCache,
    layer: usize,
    pos: usize,
    s: &mut Scratch,
    exec: &ExecContext<'_>,
    post_attn_out: Option<&mut [f32]>,
) -> Result<()> {
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps;

    // ---- attention ----
    let qkv_repacked_all = repacked.and_then(|rl| match &rl.qkv {
        RepackedQkv::FusedQkv(m) => Some((m.ty.is_legacy_quant(), m.ty.is_kquant())),
        RepackedQkv::FusedQkSplitV { qk, v } => Some((
            qk.ty.is_legacy_quant() || v.ty.is_legacy_quant(),
            qk.ty.is_kquant() || v.ty.is_kquant(),
        )),
        RepackedQkv::Split {
            q: Some(rq),
            k: Some(rk),
            v: Some(rv),
        } => Some((
            rq.ty.is_legacy_quant() || rk.ty.is_legacy_quant() || rv.ty.is_legacy_quant(),
            rq.ty.is_kquant() || rk.ty.is_kquant() || rv.ty.is_kquant(),
        )),
        _ => None,
    });
    if let (Some(rl), Some((need_q8, need_q8k))) = (repacked, qkv_repacked_all) {
        let nb_q8 = if need_q8 {
            rmsnorm_quantize_q8_0(&s.x, &lw.attn_norm, eps, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if need_q8k {
            rmsnorm_quantize_q8_k(&s.x, &lw.attn_norm, eps, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_qkv_prequant_with(
            &rl.qkv,
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.fused_tmp,
            &mut s.q,
            &mut s.k,
            &mut s.v,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        rmsnorm(&s.x, &lw.attn_norm, eps, &mut s.h);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rl) = repacked {
            matvec_repacked_qkv_with(
                &rl.qkv,
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                &s.h,
                &mut qs,
                &mut s.fused_tmp,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matvec_qkv_with(
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                &s.h,
                &mut qs,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    if let (Some(qn), Some(kn)) = (&lw.attn_q_norm, &lw.attn_k_norm) {
        rmsnorm_heads(&mut s.q, hd, qn, eps, &mut s.tmp_head);
        rmsnorm_heads(&mut s.k, hd, kn, eps, &mut s.tmp_head);
    }

    apply_rope_cached_with_layout(&mut s.q, hd, &s.rope_cos, &s.rope_sin, exec.rope_layout);
    apply_rope_cached_with_layout(&mut s.k, hd, &s.rope_cos, &s.rope_sin, exec.rope_layout);

    if kv.kv_type() == KvType::KvBits {
        let kb = exec.kvbits.ok_or_else(|| {
            AppError::InvalidInput("KVBits thiếu bộ trọng số KvBitsWeights".into())
        })?;
        let kb_lw = &kb.layers[layer];
        let qb = kb_lw.rank / 2;
        let sg = kb_lw.rank / crate::kvbits::KVBITS_GROUP;
        let mut kq4 = [0u8; MAX_KVBITS_RANK / 2];
        let mut ks = [0u16; MAX_KVBITS_RANK / crate::kvbits::KVBITS_GROUP];
        let mut vq4 = [0u8; MAX_KVBITS_RANK / 2];
        let mut vs = [0u16; MAX_KVBITS_RANK / crate::kvbits::KVBITS_GROUP];
        encode_layer_kv(
            kb_lw,
            &s.k,
            &s.v,
            &mut kq4[..qb],
            &mut ks[..sg],
            &mut vq4[..qb],
            &mut vs[..sg],
            exec.kernels,
        );
        kv.append_kvbits_token(layer, pos, &kq4[..qb], &ks[..sg], &vq4[..qb], &vs[..sg])?;
        let (kq_all, ks_all, vq_all, vs_all, _r) = kv.kvbits_layer_slices(layer, pos + 1)?;
        flash_attention_kvbits_decode(
            cfg,
            kb_lw,
            kq_all,
            ks_all,
            vq_all,
            vs_all,
            pos + 1,
            &s.q,
            &mut s.attn,
            exec.kernels,
        );
    } else {
        kv.append(layer, pos, &s.k, &s.v)?;
        flash_attention_decode_with_pool(
            cfg,
            kv,
            layer,
            pos + 1,
            &s.q,
            &mut s.attn,
            exec.kernels,
            Some(exec.pool),
        )?;
    }

    {
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rm) = repacked.and_then(|r| r.attn_out.as_ref()) {
            matvec_repacked_with(rm, &s.attn, &mut qs, &mut s.proj, exec.kernels, exec.pool)?;
        } else {
            matvec_with(
                &lw.attn_out,
                &s.attn,
                &mut qs,
                &mut s.proj,
                exec.kernels,
                exec.pool,
            )?;
        }
    }
    add_inplace(&mut s.x, &s.proj);
    if let Some(dst) = post_attn_out {
        dst.copy_from_slice(&s.x);
    }

    // ---- FFN (SwiGLU) ----
    let ffn_pair_repacked = repacked.and_then(|rl| {
        if let Some(ref f) = rl.ffn_gate_up {
            Some((f.ty.is_legacy_quant(), f.ty.is_kquant()))
        } else if let (Some(ref g), Some(ref u)) = (&rl.ffn_gate, &rl.ffn_up) {
            Some((
                g.ty.is_legacy_quant() || u.ty.is_legacy_quant(),
                g.ty.is_kquant() || u.ty.is_kquant(),
            ))
        } else {
            None
        }
    });
    if let (Some(rl), Some((need_q8, need_q8k))) = (repacked, ffn_pair_repacked) {
        let nb_q8 = if need_q8 {
            rmsnorm_quantize_q8_0(&s.x, &lw.ffn_norm, eps, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if need_q8k {
            rmsnorm_quantize_q8_k(&s.x, &lw.ffn_norm, eps, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_pair_prequant_with(
            rl.ffn_gate_up.as_ref(),
            rl.ffn_gate.as_ref(),
            rl.ffn_up.as_ref(),
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.fused_tmp,
            &mut s.gate,
            &mut s.up,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        rmsnorm(&s.x, &lw.ffn_norm, eps, &mut s.h);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rl) = repacked {
            matvec_repacked_pair_with(
                rl.ffn_gate_up.as_ref(),
                rl.ffn_gate.as_ref(),
                rl.ffn_up.as_ref(),
                &lw.ffn_gate,
                &lw.ffn_up,
                &s.h,
                &mut qs,
                &mut s.fused_tmp,
                &mut s.gate,
                &mut s.up,
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matvec_pair_with(
                &lw.ffn_gate,
                &lw.ffn_up,
                &s.h,
                &mut qs,
                &mut s.gate,
                &mut s.up,
                exec.kernels,
                exec.pool,
            )?;
        }
    }
    if let Some(rm) = repacked.and_then(|r| r.ffn_down.as_ref()) {
        let nb_q8 = if rm.ty.is_legacy_quant() {
            swiglu_quantize_q8_0(&s.gate, &s.up, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if rm.ty.is_kquant() {
            swiglu_quantize_q8_k(&s.gate, &s.up, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_prequant_with(
            rm,
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.proj,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        swiglu(&s.gate, &s.up, &mut s.act);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        matvec_with(
            &lw.ffn_down,
            &s.act,
            &mut qs,
            &mut s.proj,
            exec.kernels,
            exec.pool,
        )?;
    }
    add_inplace(&mut s.x, &s.proj);
    Ok(())
}

/// RMSNorm riêng cho từng đầu (Qwen3 `q_norm`/`k_norm`), tại chỗ.
fn rmsnorm_heads(v: &mut [f32], head_dim: usize, w: &[f32], eps: f32, tmp: &mut [f32]) {
    debug_assert_eq!(w.len(), head_dim);
    debug_assert_eq!(tmp.len(), head_dim);
    for head in v.chunks_exact_mut(head_dim) {
        rmsnorm(head, w, eps, &mut tmp[..head_dim]);
        head.copy_from_slice(&tmp[..head_dim]);
    }
}

/// RMSNorm theo lô `[b, d]` song song qua `pool` khi batch lớn.
fn rmsnorm_batch(
    src: &[f32],
    dst: &mut [f32],
    w: &[f32],
    d: usize,
    b: usize,
    eps: f32,
    pool: &ThreadPool,
) {
    if b >= 16 && pool.num_threads() > 1 {
        pool.parallel_for_mut(dst, 8 * d, |elem_start, slice| {
            let t0 = elem_start / d;
            for (i, dst_tok) in slice.chunks_exact_mut(d).enumerate() {
                let t = t0 + i;
                rmsnorm(&src[t * d..(t + 1) * d], w, eps, dst_tok);
            }
        });
    } else {
        for t in 0..b {
            rmsnorm(
                &src[t * d..(t + 1) * d],
                w,
                eps,
                &mut dst[t * d..(t + 1) * d],
            );
        }
    }
}

/// Áp dụng QK-norm (nếu có) và RoPE theo lô `[b, stride]`, song song hoá khi `b >= 16`.
#[allow(clippy::too_many_arguments)]
fn norm_and_rope_batch(
    buf: &mut [f32],
    stride: usize,
    hd: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
    rope_cos: &[f32],
    rope_sin: &[f32],
    half_rope: usize,
    rope_layout: RopeLayout,
    tmp_head: &mut [f32],
    b: usize,
    pool: &ThreadPool,
) {
    if b >= 16 && hd <= 512 && pool.num_threads() > 1 {
        pool.parallel_for_mut(buf, 8 * stride, |elem_start, slice| {
            let mut local_tmp = [0.0f32; 512];
            let t0 = elem_start / stride;
            for (i, tok) in slice.chunks_exact_mut(stride).enumerate() {
                if let Some(w) = norm_w {
                    rmsnorm_heads(tok, hd, w, eps, &mut local_tmp[..hd]);
                }
                let t = t0 + i;
                let cos = &rope_cos[t * half_rope..(t + 1) * half_rope];
                let sin = &rope_sin[t * half_rope..(t + 1) * half_rope];
                apply_rope_cached_with_layout(tok, hd, cos, sin, rope_layout);
            }
        });
    } else {
        if let Some(w) = norm_w {
            rmsnorm_heads(buf, hd, w, eps, tmp_head);
        }
        for (t, tok) in buf.chunks_exact_mut(stride).enumerate() {
            let cos = &rope_cos[t * half_rope..(t + 1) * half_rope];
            let sin = &rope_sin[t * half_rope..(t + 1) * half_rope];
            apply_rope_cached_with_layout(tok, hd, cos, sin, rope_layout);
        }
    }
}

/// Chạy phần tiền xử lý QKV + QK-norm + RoPE chung cho `forward_layer_batch` và `forward_layer_decode_multi`.
fn run_batch_qkv_stage(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    b: usize,
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    let d = cfg.d_model;
    let hd = cfg.head_dim;
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();
    let half_rope = cfg.rope_dim / 2;
    let eps = cfg.rms_eps;
    let x_len = b * d;
    let q_len = b * qw;
    let kv_len = b * kvw;

    rmsnorm_batch(
        &bs.x[..x_len],
        &mut bs.h[..x_len],
        &lw.attn_norm,
        d,
        b,
        eps,
        exec.pool,
    );

    {
        let mut ms = MatmulScratch {
            q8: &mut bs.x_q8,
            q8k: &mut bs.x_q8k,
            panel_i32: &mut bs.x_panel_i32,
            panel_d: &mut bs.x_panel_d,
            panel_bsum: &mut bs.x_panel_bsum,
            tmp0: &mut bs.mm_tmp0,
            tmp1: &mut bs.mm_tmp1,
            tmp2: &mut bs.mm_tmp2,
        };
        if let Some(rl) = repacked {
            matmul_repacked_qkv_with(
                &rl.qkv,
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                b,
                d,
                &bs.h[..x_len],
                &mut ms,
                &mut bs.q[..q_len],
                &mut bs.k[..kv_len],
                &mut bs.v[..kv_len],
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matmul_qkv_with(
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                b,
                d,
                &bs.h[..x_len],
                &mut ms,
                &mut bs.q[..q_len],
                &mut bs.k[..kv_len],
                &mut bs.v[..kv_len],
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    norm_and_rope_batch(
        &mut bs.q[..q_len],
        qw,
        hd,
        lw.attn_q_norm.as_deref(),
        eps,
        &bs.rope_cos,
        &bs.rope_sin,
        half_rope,
        exec.rope_layout,
        &mut bs.tmp_head,
        b,
        exec.pool,
    );
    norm_and_rope_batch(
        &mut bs.k[..kv_len],
        kvw,
        hd,
        lw.attn_k_norm.as_deref(),
        eps,
        &bs.rope_cos,
        &bs.rope_sin,
        half_rope,
        exec.rope_layout,
        &mut bs.tmp_head,
        b,
        exec.pool,
    );
    Ok(())
}

/// Chạy phần Output-proj + residual + FFN chung cho mọi batched layer forward.
fn run_batch_post_attn_ffn(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    b: usize,
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
    post_attn_last_out: Option<&mut [f32]>,
) -> Result<()> {
    let d = cfg.d_model;
    let qw = cfg.q_width();
    let i_len = cfg.ffn_len;
    let eps = cfg.rms_eps;
    let x_len = b * d;
    let q_len = b * qw;
    let ffn_len = b * i_len;

    {
        let mut ms = MatmulScratch {
            q8: &mut bs.x_q8,
            q8k: &mut bs.x_q8k,
            panel_i32: &mut bs.x_panel_i32,
            panel_d: &mut bs.x_panel_d,
            panel_bsum: &mut bs.x_panel_bsum,
            tmp0: &mut bs.mm_tmp0,
            tmp1: &mut bs.mm_tmp1,
            tmp2: &mut bs.mm_tmp2,
        };
        if let Some(rm) = repacked.and_then(|r| r.attn_out.as_ref()) {
            matmul_repacked_with(
                rm,
                b,
                qw,
                &bs.attn[..q_len],
                &mut ms,
                &mut bs.proj[..x_len],
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matmul_with(
                &lw.attn_out,
                b,
                qw,
                &bs.attn[..q_len],
                &mut ms,
                &mut bs.proj[..x_len],
                exec.kernels,
                exec.pool,
            )?;
        }
    }
    add_inplace(&mut bs.x[..x_len], &bs.proj[..x_len]);
    if let Some(dst) = post_attn_last_out {
        dst.copy_from_slice(&bs.x[(b - 1) * d..b * d]);
    }

    rmsnorm_batch(
        &bs.x[..x_len],
        &mut bs.h[..x_len],
        &lw.ffn_norm,
        d,
        b,
        eps,
        exec.pool,
    );

    {
        let mut ms = MatmulScratch {
            q8: &mut bs.x_q8,
            q8k: &mut bs.x_q8k,
            panel_i32: &mut bs.x_panel_i32,
            panel_d: &mut bs.x_panel_d,
            panel_bsum: &mut bs.x_panel_bsum,
            tmp0: &mut bs.mm_tmp0,
            tmp1: &mut bs.mm_tmp1,
            tmp2: &mut bs.mm_tmp2,
        };
        if let Some(rl) = repacked {
            matmul_repacked_pair_with(
                rl.ffn_gate_up.as_ref(),
                rl.ffn_gate.as_ref(),
                rl.ffn_up.as_ref(),
                &lw.ffn_gate,
                &lw.ffn_up,
                b,
                d,
                &bs.h[..x_len],
                &mut ms,
                &mut bs.gate[..ffn_len],
                &mut bs.up[..ffn_len],
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matmul_pair_with(
                &lw.ffn_gate,
                &lw.ffn_up,
                b,
                d,
                &bs.h[..x_len],
                &mut ms,
                &mut bs.gate[..ffn_len],
                &mut bs.up[..ffn_len],
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    if b >= 16 && exec.pool.num_threads() > 1 {
        let gate_ref = &bs.gate[..ffn_len];
        let up_ref = &bs.up[..ffn_len];
        exec.pool
            .parallel_for_mut(&mut bs.act[..ffn_len], 4096, |start, dst| {
                swiglu(
                    &gate_ref[start..start + dst.len()],
                    &up_ref[start..start + dst.len()],
                    dst,
                );
            });
    } else {
        swiglu(
            &bs.gate[..ffn_len],
            &bs.up[..ffn_len],
            &mut bs.act[..ffn_len],
        );
    }

    {
        let mut ms = MatmulScratch {
            q8: &mut bs.x_q8,
            q8k: &mut bs.x_q8k,
            panel_i32: &mut bs.x_panel_i32,
            panel_d: &mut bs.x_panel_d,
            panel_bsum: &mut bs.x_panel_bsum,
            tmp0: &mut bs.mm_tmp0,
            tmp1: &mut bs.mm_tmp1,
            tmp2: &mut bs.mm_tmp2,
        };
        if let Some(rm) = repacked.and_then(|r| r.ffn_down.as_ref()) {
            matmul_repacked_with(
                rm,
                b,
                i_len,
                &bs.act[..ffn_len],
                &mut ms,
                &mut bs.proj[..x_len],
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matmul_with(
                &lw.ffn_down,
                b,
                i_len,
                &bs.act[..ffn_len],
                &mut ms,
                &mut bs.proj[..x_len],
                exec.kernels,
                exec.pool,
            )?;
        }
    }
    add_inplace(&mut bs.x[..x_len], &bs.proj[..x_len]);
    Ok(())
}

/// Chạy một khối `layer` cho batch `b` token từ `start_pos` trên `BatchScratch` (GEMM tiling + Flash-Attention).
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_batch(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    kv: &mut KvCache,
    layer: usize,
    start_pos: usize,
    b: usize,
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    forward_layer_batch_traced(cfg, lw, repacked, kv, layer, start_pos, b, bs, exec, None)
}

/// Giống `forward_layer_batch`, tùy chọn chép residual `post_attn` của token cuối batch.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_batch_traced(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    kv: &mut KvCache,
    layer: usize,
    start_pos: usize,
    b: usize,
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
    post_attn_last_out: Option<&mut [f32]>,
) -> Result<()> {
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();
    let q_len = b * qw;
    let kv_len = b * kvw;

    run_batch_qkv_stage(cfg, lw, repacked, b, bs, exec)?;
    if kv.kv_type() == KvType::KvBits {
        let kb = exec.kvbits.ok_or_else(|| {
            AppError::InvalidInput("KVBits thiếu bộ trọng số KvBitsWeights".into())
        })?;
        let kb_lw = &kb.layers[layer];
        let qb = kb_lw.rank / 2;
        let sg = kb_lw.rank / crate::kvbits::KVBITS_GROUP;
        let mut kq4 = [0u8; MAX_KVBITS_RANK / 2];
        let mut ks = [0u16; MAX_KVBITS_RANK / crate::kvbits::KVBITS_GROUP];
        let mut vq4 = [0u8; MAX_KVBITS_RANK / 2];
        let mut vs = [0u16; MAX_KVBITS_RANK / crate::kvbits::KVBITS_GROUP];
        for t in 0..b {
            encode_layer_kv(
                kb_lw,
                &bs.k[t * kvw..(t + 1) * kvw],
                &bs.v[t * kvw..(t + 1) * kvw],
                &mut kq4[..qb],
                &mut ks[..sg],
                &mut vq4[..qb],
                &mut vs[..sg],
                exec.kernels,
            );
            kv.append_kvbits_token(
                layer,
                start_pos + t,
                &kq4[..qb],
                &ks[..sg],
                &vq4[..qb],
                &vs[..sg],
            )?;
        }
        let (kq_all, ks_all, vq_all, vs_all, _r) = kv.kvbits_layer_slices(layer, start_pos + b)?;
        flash_attention_kvbits_prefill(
            cfg,
            kb_lw,
            kq_all,
            ks_all,
            vq_all,
            vs_all,
            start_pos,
            b,
            &bs.q[..q_len],
            &mut bs.attn[..q_len],
            exec.kernels,
        );
    } else {
        kv.append_batch(layer, start_pos, b, &bs.k[..kv_len], &bs.v[..kv_len])?;
        flash_attention_prefill(
            cfg,
            kv,
            layer,
            start_pos,
            b,
            &bs.q[..q_len],
            &mut bs.attn[..q_len],
            exec.kernels,
            exec.pool,
        )?;
    }
    run_batch_post_attn_ffn(cfg, lw, repacked, b, bs, exec, post_attn_last_out)
}

/// Gộp bước decode nhiều slot độc lập (`Continuous Batching`):
/// nhân trọng số tuyến tính dùng chung 1 lần đọc weight (`matmul`), attention/KV tính riêng từng slot.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_decode_multi(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    kvs: &mut [&mut KvCache],
    layer: usize,
    positions: &[usize],
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    let b = positions.len();
    if kvs.len() != b || b == 0 {
        return Err(AppError::InvalidInput(
            "forward_layer_decode_multi: số lượng kvs và positions không khớp".into(),
        ));
    }
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();

    run_batch_qkv_stage(cfg, lw, repacked, b, bs, exec)?;
    for s in 0..b {
        let pos = positions[s];
        kvs[s].append(
            layer,
            pos,
            &bs.k[s * kvw..(s + 1) * kvw],
            &bs.v[s * kvw..(s + 1) * kvw],
        )?;
        flash_attention_decode(
            cfg,
            kvs[s],
            layer,
            pos + 1,
            &bs.q[s * qw..(s + 1) * qw],
            &mut bs.attn[s * qw..(s + 1) * qw],
            exec.kernels,
        )?;
    }
    run_batch_post_attn_ffn(cfg, lw, repacked, b, bs, exec, None)
}

/// PagedAttention single-token forward over a shared `CpuPagedKvPool`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_paged(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    pool_kv: &CpuPagedKvPool,
    block_table: &[u32],
    layer: usize,
    pos: usize,
    s: &mut Scratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps;

    let qkv_repacked_all = repacked.and_then(|rl| match &rl.qkv {
        RepackedQkv::FusedQkv(m) => Some((m.ty.is_legacy_quant(), m.ty.is_kquant())),
        RepackedQkv::FusedQkSplitV { qk, v } => Some((
            qk.ty.is_legacy_quant() || v.ty.is_legacy_quant(),
            qk.ty.is_kquant() || v.ty.is_kquant(),
        )),
        RepackedQkv::Split {
            q: Some(rq),
            k: Some(rk),
            v: Some(rv),
        } => Some((
            rq.ty.is_legacy_quant() || rk.ty.is_legacy_quant() || rv.ty.is_legacy_quant(),
            rq.ty.is_kquant() || rk.ty.is_kquant() || rv.ty.is_kquant(),
        )),
        _ => None,
    });
    if let (Some(rl), Some((need_q8, need_q8k))) = (repacked, qkv_repacked_all) {
        let nb_q8 = if need_q8 {
            rmsnorm_quantize_q8_0(&s.x, &lw.attn_norm, eps, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if need_q8k {
            rmsnorm_quantize_q8_k(&s.x, &lw.attn_norm, eps, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_qkv_prequant_with(
            &rl.qkv,
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.fused_tmp,
            &mut s.q,
            &mut s.k,
            &mut s.v,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        rmsnorm(&s.x, &lw.attn_norm, eps, &mut s.h);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rl) = repacked {
            matvec_repacked_qkv_with(
                &rl.qkv,
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                &s.h,
                &mut qs,
                &mut s.fused_tmp,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matvec_qkv_with(
                &lw.attn_q,
                &lw.attn_k,
                &lw.attn_v,
                &s.h,
                &mut qs,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    if let (Some(qn), Some(kn)) = (&lw.attn_q_norm, &lw.attn_k_norm) {
        rmsnorm_heads(&mut s.q, hd, qn, eps, &mut s.tmp_head);
        rmsnorm_heads(&mut s.k, hd, kn, eps, &mut s.tmp_head);
    }
    apply_rope_cached_with_layout(&mut s.q, hd, &s.rope_cos, &s.rope_sin, exec.rope_layout);
    apply_rope_cached_with_layout(&mut s.k, hd, &s.rope_cos, &s.rope_sin, exec.rope_layout);

    let phys = (block_table[pos / KV_BLOCK_SIZE] as usize) * KV_BLOCK_SIZE + (pos % KV_BLOCK_SIZE);
    pool_kv.append_at_physical(layer, phys, &s.k, &s.v)?;
    flash_attention_decode_paged(
        cfg,
        pool_kv,
        block_table,
        layer,
        pos + 1,
        &s.q,
        &mut s.attn,
        exec.kernels,
        Some(exec.pool),
    )?;

    {
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rm) = repacked.and_then(|r| r.attn_out.as_ref()) {
            matvec_repacked_with(rm, &s.attn, &mut qs, &mut s.proj, exec.kernels, exec.pool)?;
        } else {
            matvec_with(
                &lw.attn_out,
                &s.attn,
                &mut qs,
                &mut s.proj,
                exec.kernels,
                exec.pool,
            )?;
        }
    }
    add_inplace(&mut s.x, &s.proj);

    // ---- FFN (SwiGLU) ----
    let ffn_pair_repacked = repacked.and_then(|rl| {
        if let Some(ref f) = rl.ffn_gate_up {
            Some((f.ty.is_legacy_quant(), f.ty.is_kquant()))
        } else if let (Some(ref g), Some(ref u)) = (&rl.ffn_gate, &rl.ffn_up) {
            Some((
                g.ty.is_legacy_quant() || u.ty.is_legacy_quant(),
                g.ty.is_kquant() || u.ty.is_kquant(),
            ))
        } else {
            None
        }
    });
    if let (Some(rl), Some((need_q8, need_q8k))) = (repacked, ffn_pair_repacked) {
        let nb_q8 = if need_q8 {
            rmsnorm_quantize_q8_0(&s.x, &lw.ffn_norm, eps, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if need_q8k {
            rmsnorm_quantize_q8_k(&s.x, &lw.ffn_norm, eps, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_pair_prequant_with(
            rl.ffn_gate_up.as_ref(),
            rl.ffn_gate.as_ref(),
            rl.ffn_up.as_ref(),
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.fused_tmp,
            &mut s.gate,
            &mut s.up,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        rmsnorm(&s.x, &lw.ffn_norm, eps, &mut s.h);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        if let Some(rl) = repacked {
            matvec_repacked_pair_with(
                rl.ffn_gate_up.as_ref(),
                rl.ffn_gate.as_ref(),
                rl.ffn_up.as_ref(),
                &lw.ffn_gate,
                &lw.ffn_up,
                &s.h,
                &mut qs,
                &mut s.fused_tmp,
                &mut s.gate,
                &mut s.up,
                exec.kernels,
                exec.pool,
            )?;
        } else {
            matvec_pair_with(
                &lw.ffn_gate,
                &lw.ffn_up,
                &s.h,
                &mut qs,
                &mut s.gate,
                &mut s.up,
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    if let Some(rm) = repacked.and_then(|r| r.ffn_down.as_ref()) {
        let nb_q8 = if rm.ty.is_legacy_quant() {
            swiglu_quantize_q8_0(&s.gate, &s.up, &mut s.x_q8)?
        } else {
            0
        };
        let nb_q8k = if rm.ty.is_kquant() {
            swiglu_quantize_q8_k(&s.gate, &s.up, &mut s.x_q8k)?
        } else {
            0
        };
        matvec_repacked_prequant_with(
            rm,
            &s.x_q8[..nb_q8],
            &s.x_q8k[..nb_q8k],
            &mut s.proj,
            exec.kernels,
            exec.pool,
        )?;
    } else {
        swiglu(&s.gate, &s.up, &mut s.act);
        let mut qs = QuantScratch {
            q8: &mut s.x_q8,
            q8k: &mut s.x_q8k,
        };
        matvec_with(
            &lw.ffn_down,
            &s.act,
            &mut qs,
            &mut s.proj,
            exec.kernels,
            exec.pool,
        )?;
    }
    add_inplace(&mut s.x, &s.proj);
    Ok(())
}

/// PagedAttention prefill over a shared `CpuPagedKvPool`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_batch_paged(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    pool_kv: &CpuPagedKvPool,
    block_table: &[u32],
    layer: usize,
    start_pos: usize,
    b: usize,
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();
    let q_len = b * qw;

    run_batch_qkv_stage(cfg, lw, repacked, b, bs, exec)?;
    for t in 0..b {
        let lpos = start_pos + t;
        let phys =
            (block_table[lpos / KV_BLOCK_SIZE] as usize) * KV_BLOCK_SIZE + (lpos % KV_BLOCK_SIZE);
        pool_kv.append_at_physical(
            layer,
            phys,
            &bs.k[t * kvw..(t + 1) * kvw],
            &bs.v[t * kvw..(t + 1) * kvw],
        )?;
    }
    flash_attention_prefill_paged(
        cfg,
        pool_kv,
        block_table,
        layer,
        start_pos,
        b,
        &bs.q[..q_len],
        &mut bs.attn[..q_len],
        exec.kernels,
        exec.pool,
    )?;
    run_batch_post_attn_ffn(cfg, lw, repacked, b, bs, exec, None)
}

/// PagedAttention multi-slot decode over a shared `CpuPagedKvPool`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_decode_multi_paged(
    cfg: &ModelConfig,
    lw: &LayerWeights<'_>,
    repacked: Option<&RepackedLayerWeights>,
    pool_kv: &CpuPagedKvPool,
    block_tables: &[&[u32]],
    layer: usize,
    positions: &[usize],
    bs: &mut BatchScratch,
    exec: &ExecContext<'_>,
) -> Result<()> {
    let b = positions.len();
    if block_tables.len() != b || b == 0 {
        return Err(AppError::InvalidInput(
            "forward_layer_decode_multi_paged: số lượng block_tables và positions không khớp"
                .into(),
        ));
    }
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();

    run_batch_qkv_stage(cfg, lw, repacked, b, bs, exec)?;
    for s in 0..b {
        let pos = positions[s];
        let bt = block_tables[s];
        let phys = (bt[pos / KV_BLOCK_SIZE] as usize) * KV_BLOCK_SIZE + (pos % KV_BLOCK_SIZE);
        pool_kv.append_at_physical(
            layer,
            phys,
            &bs.k[s * kvw..(s + 1) * kvw],
            &bs.v[s * kvw..(s + 1) * kvw],
        )?;
        flash_attention_decode_paged(
            cfg,
            pool_kv,
            bt,
            layer,
            pos + 1,
            &bs.q[s * qw..(s + 1) * qw],
            &mut bs.attn[s * qw..(s + 1) * qw],
            exec.kernels,
            None,
        )?;
    }
    run_batch_post_attn_ffn(cfg, lw, repacked, b, bs, exec, None)
}
