//! `CudaSession`: full GGUF inference session on Native NVIDIA CUDA (`sm_75+`)
//! with `dp4a` decode, `mmq_small_dp4a` verify (`B=2..9`), `cuBLASLt` Tensor Core
//! prefill (`B>=10`), XGrammar GPU masked Top-K, `NumericBridge` tracing,
//! GPU EAGLE-3 draft, and **CUDA Graphs (`cuGraphLaunch`)** for `B=1` decode.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu_backend::{
    bytes_to_f32_slice, cuda_w_f16_scratch_bytes, f32_slice_to_bytes, pack_rows_for_gpu,
    row_byte_strides, GPU_ARGMAX_MAX_WGS, GPU_TOPK_MAX, Q8_1_BLOCK_BYTES,
};
use crate::gpu_cuda::device::{
    CudaBuffer, CudaContext, CudaCublasLt, CudaGraphExec, CudaModules, CudaStream,
};
use crate::gpu_cuda::eagle::CudaEagleDraft;
use crate::gpu_cuda::kv_cache::{kv_type_code, CudaKvCache, CudaKvPool};
use crate::kv_cache::{KvCache, KvMode, KvType};
use crate::kvbits::KvBitsWeights;
use crate::model::{Model, ModelConfig};
use crate::ops::RopeLayout;

mod batched;
mod eagle;
mod kernels;
mod layer;
mod single;

pub(super) const MAX_VERIFY_BATCH: usize = 16;
pub(super) const SLOT_KV_DESC_BYTES: usize = 48;
pub(super) const PAGED_SLOT_DESC_BYTES: usize = 32;
pub(super) const FA_MAX_SPLITS: usize = 16;
const CUDA_DEFAULT_PREFILL_BATCH_CAP: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CudaPrefillMode {
    /// Default: `batch >= 10` -> pre-warmed `cuBLASLt` Tensor Cores (`2..=9` -> `mmq_small`).
    Auto,
    /// Explicit `ACME_CUDA_PREFILL_MODE=mmq`.
    MmqWmma,
    /// Explicit `ACME_CUDA_PREFILL_MODE=cublas`.
    Cublas,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LmHeadMode {
    None,
    LastToken,
    AllTokens,
}

impl CudaPrefillMode {
    fn from_env() -> Self {
        match std::env::var("ACME_CUDA_PREFILL_MODE")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("mmq") => Self::MmqWmma,
            Some("cublas") => Self::Cublas,
            _ => Self::Auto,
        }
    }
}

pub(super) struct CudaKvBitsLayerBufs {
    pub(super) e_kv: CudaBuffer,
    pub(super) d_k_t: CudaBuffer,
    pub(super) d_v_t: CudaBuffer,
}

fn upload_f16x2_vec(
    ctx: &Arc<CudaContext>,
    stream: &CudaStream,
    data: &[f32],
) -> Result<CudaBuffer> {
    let n_words = data.len().div_ceil(2).max(1);
    let mut bytes = Vec::with_capacity(n_words * 4);
    for pair in data.chunks(2) {
        let lo = half::f16::from_f32(pair[0]).to_bits() as u32;
        let hi = if pair.len() > 1 {
            half::f16::from_f32(pair[1]).to_bits() as u32
        } else {
            0u32
        };
        bytes.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
    }
    CudaBuffer::from_bytes(Arc::clone(ctx), stream, &bytes)
}

fn transpose_kvbits_dec(src: &[f32], n_kv_heads: usize, head_dim: usize, rank: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; n_kv_heads * rank * head_dim];
    for kvh in 0..n_kv_heads {
        let s_base = kvh * head_dim * rank;
        let d_base = kvh * rank * head_dim;
        for d in 0..head_dim {
            for r in 0..rank {
                dst[d_base + r * head_dim + d] = src[s_base + d * rank + r];
            }
        }
    }
    dst
}

pub(super) struct CudaMatrix {
    pub(super) buf: CudaBuffer,
    pub(super) ty: GgmlType,
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) row_bytes: usize,
}

impl CudaMatrix {
    fn upload(ctx: &Arc<CudaContext>, stream: &CudaStream, tv: &TensorView<'_>) -> Result<Self> {
        let out_dim = tv.rows();
        let in_dim = tv.row_elems();
        let (_, gpu_row) = row_byte_strides(tv.ty, in_dim)?;
        let packed = pack_rows_for_gpu(tv.ty, in_dim, tv.data, out_dim)?;
        let buf = CudaBuffer::from_bytes(Arc::clone(ctx), stream, &packed)?;
        Ok(Self {
            buf,
            ty: tv.ty,
            out_dim,
            in_dim,
            row_bytes: gpu_row,
        })
    }
}

pub(super) struct CudaLayerWeights {
    pub(super) attn_norm: CudaBuffer,
    pub(super) ffn_norm: CudaBuffer,
    pub(super) attn_q_norm: Option<CudaBuffer>,
    pub(super) attn_k_norm: Option<CudaBuffer>,
    pub(super) attn_q: CudaMatrix,
    pub(super) attn_k: CudaMatrix,
    pub(super) attn_v: CudaMatrix,
    pub(super) attn_out: CudaMatrix,
    pub(super) ffn_gate: CudaMatrix,
    pub(super) ffn_up: CudaMatrix,
    pub(super) ffn_down: CudaMatrix,
}

/// Immutable model weights, CUDA handles, and shared activation scratch buffers
/// shared across all cloned slots (`--parallel N`) via `Arc<CudaShared>`.
pub(super) struct CudaShared {
    pub(super) exec_mu: Mutex<()>,
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: CudaStream,
    pub(super) cublas: Option<CudaCublasLt>,
    pub(super) mods: CudaModules,

    pub(super) token_embd: CudaMatrix,
    pub(super) layers: Vec<CudaLayerWeights>,
    pub(super) kvbits_layers: Vec<CudaKvBitsLayerBufs>,
    pub(super) kvbits_rank: usize,
    pub(super) output_norm: Option<CudaBuffer>,
    pub(super) output: Option<CudaMatrix>,

    // Pre-allocated shared scratch buffers (zero alloc during decode)
    pub(super) rope_inv_freq: CudaBuffer,
    pub(super) x_buf: CudaBuffer,
    pub(super) h_buf: CudaBuffer,
    pub(super) q_buf: CudaBuffer,
    pub(super) k_buf: CudaBuffer,
    pub(super) v_buf: CudaBuffer,
    pub(super) attn_buf: CudaBuffer,
    pub(super) fa_split_meta: CudaBuffer,
    pub(super) fa_split_out: CudaBuffer,
    pub(super) gate_buf: CudaBuffer,
    pub(super) up_buf: CudaBuffer,
    pub(super) act_buf: CudaBuffer,
    pub(super) q8_buf: CudaBuffer,
    pub(super) x_f16_buf: Option<CudaBuffer>,
    pub(super) w_f16_scratch: Option<CudaBuffer>,
    pub(super) fused_gemm_buf: Option<CudaBuffer>,
    pub(super) logits_buf: CudaBuffer,
    pub(super) tokens_dev: CudaBuffer,
    pub(super) part_idx: CudaBuffer,
    pub(super) part_val: CudaBuffer,
    pub(super) out_idx: CudaBuffer,
    pub(super) out_val: CudaBuffer,
    pub(super) batch_argmax_buf: CudaBuffer,
    pub(super) batch_slot_meta: CudaBuffer,
    pub(super) grammar_mask_buf: CudaBuffer,
    pub(super) kv_pool: Option<CudaKvPool>,
    /// Key: `(batch, kv_type_code, with_argmax, is_paged)`.
    pub(super) batched_graphs: Mutex<HashMap<(usize, u32, bool, bool), CudaGraphExec>>,
}

pub struct CudaSession {
    pub(super) shared: Arc<CudaShared>,
    pub cfg: ModelConfig,
    pub kv: CudaKvCache,
    pub(super) rope_layout: RopeLayout,
    pub(super) prefill_mode: CudaPrefillMode,
    pub(super) splitk_enabled: bool,
    pub(super) max_batch: usize,
    pub(super) n_gpu_layers: usize,
    pub(super) has_output_head: bool,
    baseline_allocs: usize,
    pub(super) graphs_enabled: bool,
    pub(super) fp16_inter_enabled: bool,

    /// `[token_id: u32, pos: u32]` updated before `cuGraphLaunch` (per slot).
    pub(super) graph_meta_dev: CudaBuffer,
    /// Per-slot paged block table (CPU mirror + fixed-address GPU buffer + 32-byte descriptor).
    pub(super) paged_blocks: Vec<u32>,
    pub(super) paged_block_table_dev: Option<CudaBuffer>,
    pub(super) paged_slot_desc_dev: Option<CudaBuffer>,
    pub(super) tap_buf: Option<CudaBuffer>,
    pub(super) tap_max_batch: usize,
    pub(super) eagle_draft: Option<CudaEagleDraft>,

    // Cached CUDA Graphs for B=1 token decode (per slot)
    pub(super) graph_full_logits: Option<CudaGraphExec>,
    pub(super) graph_topk_nomask: Option<(usize, CudaGraphExec)>,

    // Reusable host byte scratch (zero alloc during decode)
    pub(super) host_bytes: Vec<u8>,
    pub(super) mask_bytes: Vec<u8>,
    pub(super) cand_idx_bytes: Vec<u8>,
    pub(super) cand_val_bytes: Vec<u8>,
    pub(super) batch_argmax_bytes: Vec<u8>,
    pub(super) slot_meta_bytes: Vec<u8>,
    pub(super) tok_bytes: Vec<u8>,
}

impl CudaSession {
    #[allow(clippy::too_many_arguments)]
    pub fn from_model(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        max_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
        gpu_adapter: Option<&str>,
    ) -> Result<Self> {
        Self::from_model_with_kvbits(
            model,
            n_gpu_layers,
            upload_output,
            max_ctx,
            kv_type,
            kv_mode,
            max_batch,
            rope_layout,
            gpu_adapter,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_model_with_kvbits(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        max_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
        gpu_adapter: Option<&str>,
        kvbits: Option<&KvBitsWeights>,
    ) -> Result<Self> {
        Self::from_model_inner(
            model,
            n_gpu_layers,
            upload_output,
            max_ctx,
            kv_type,
            kv_mode,
            max_batch,
            rope_layout,
            gpu_adapter,
            kvbits,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_model_paged(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        pool_tokens: usize,
        max_slot_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
        gpu_adapter: Option<&str>,
    ) -> Result<Self> {
        Self::from_model_inner(
            model,
            n_gpu_layers,
            upload_output,
            max_slot_ctx,
            kv_type,
            kv_mode,
            max_batch,
            rope_layout,
            gpu_adapter,
            None,
            Some(pool_tokens),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_model_inner(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        max_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
        gpu_adapter: Option<&str>,
        kvbits: Option<&KvBitsWeights>,
        paged_pool_tokens: Option<usize>,
    ) -> Result<Self> {
        let _ = kv_type_code(kv_type)?;
        let cfg = model.cfg.clone();
        let take_layers = n_gpu_layers.min(model.w.layers.len());
        let kvbits_rank = if kv_type == KvType::KvBits {
            let kb = kvbits.ok_or_else(|| {
                AppError::InvalidInput("KVBits trên CUDA yêu cầu nạp tệp --kvbits <path>".into())
            })?;
            if kb.layers.len() < take_layers {
                return Err(AppError::InvalidInput(
                    "KvBitsWeights không đủ số layer cho CUDA".into(),
                ));
            }
            if !cfg.head_dim.is_multiple_of(2) || !cfg.kv_width().is_multiple_of(2) {
                return Err(AppError::Gpu(
                    "KVBits trên CUDA yêu cầu head_dim và kv_width chẵn (f16x2)".into(),
                ));
            }
            if cfg.n_heads / cfg.n_kv_heads.max(1) > 8 {
                return Err(AppError::Gpu(
                    "KVBits trên CUDA hiện hỗ trợ GQA group_size <= 8".into(),
                ));
            }
            kb.rank
        } else {
            0
        };

        let prefill_mode = CudaPrefillMode::from_env();
        let splitk_enabled = std::env::var("ACME_CUDA_SPLITK")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let fp16_inter_enabled = std::env::var("ACME_CUDA_FP16_INTER")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);

        let ctx = CudaContext::open(gpu_adapter)?;
        let stream = CudaStream::new(Arc::clone(&ctx))?;
        let cublas = if prefill_mode != CudaPrefillMode::MmqWmma {
            Some(CudaCublasLt::new(Arc::clone(&ctx), &stream)?)
        } else {
            None
        };
        let mods = CudaModules::load(Arc::clone(&ctx))?;

        let eff_prefill_batch = if max_batch == crate::gpu_config::DEFAULT_GPU_PREFILL_CHUNK {
            max_ctx.clamp(max_batch, CUDA_DEFAULT_PREFILL_BATCH_CAP)
        } else {
            max_batch
        };
        let batch_cap = eff_prefill_batch.max(MAX_VERIFY_BATCH);

        let upload_f32 = |s: &[f32]| -> Result<CudaBuffer> {
            let mut b = Vec::with_capacity(s.len() * 4);
            f32_slice_to_bytes(s, &mut b);
            CudaBuffer::from_bytes(Arc::clone(&ctx), &stream, &b)
        };

        let token_embd = CudaMatrix::upload(&ctx, &stream, &model.w.token_embd)?;
        let mut layers = Vec::with_capacity(take_layers);
        for lw in model.w.layers.iter().take(take_layers) {
            let attn_q_norm = match &lw.attn_q_norm {
                Some(v) => Some(upload_f32(v)?),
                None => None,
            };
            let attn_k_norm = match &lw.attn_k_norm {
                Some(v) => Some(upload_f32(v)?),
                None => None,
            };
            layers.push(CudaLayerWeights {
                attn_norm: upload_f32(&lw.attn_norm)?,
                ffn_norm: upload_f32(&lw.ffn_norm)?,
                attn_q_norm,
                attn_k_norm,
                attn_q: CudaMatrix::upload(&ctx, &stream, &lw.attn_q)?,
                attn_k: CudaMatrix::upload(&ctx, &stream, &lw.attn_k)?,
                attn_v: CudaMatrix::upload(&ctx, &stream, &lw.attn_v)?,
                attn_out: CudaMatrix::upload(&ctx, &stream, &lw.attn_out)?,
                ffn_gate: CudaMatrix::upload(&ctx, &stream, &lw.ffn_gate)?,
                ffn_up: CudaMatrix::upload(&ctx, &stream, &lw.ffn_up)?,
                ffn_down: CudaMatrix::upload(&ctx, &stream, &lw.ffn_down)?,
            });
        }

        let mut kvbits_layers = Vec::new();
        if kv_type == KvType::KvBits {
            if let Some(kb) = kvbits {
                kvbits_layers.reserve(take_layers);
                for kb_l in kb.layers.iter().take(take_layers) {
                    let mut e_cat = Vec::with_capacity(kb_l.e_k.len() + kb_l.e_v.len());
                    e_cat.extend_from_slice(&kb_l.e_k);
                    e_cat.extend_from_slice(&kb_l.e_v);
                    let dk_t =
                        transpose_kvbits_dec(&kb_l.d_k, cfg.n_kv_heads, cfg.head_dim, kb.rank);
                    let dv_t =
                        transpose_kvbits_dec(&kb_l.d_v, cfg.n_kv_heads, cfg.head_dim, kb.rank);
                    kvbits_layers.push(CudaKvBitsLayerBufs {
                        e_kv: upload_f16x2_vec(&ctx, &stream, &e_cat)?,
                        d_k_t: upload_f16x2_vec(&ctx, &stream, &dk_t)?,
                        d_v_t: upload_f16x2_vec(&ctx, &stream, &dv_t)?,
                    });
                }
            }
        }

        let (output_norm, output) = if upload_output {
            (
                Some(upload_f32(&model.w.output_norm)?),
                Some(CudaMatrix::upload(&ctx, &stream, &model.w.output)?),
            )
        } else {
            (None, None)
        };

        let (kv, kv_pool, paged_block_table_dev, paged_slot_desc_dev) = if let Some(pool_tokens) =
            paged_pool_tokens
        {
            let pool = CudaKvPool::new(
                Arc::clone(&ctx),
                &stream,
                &cfg,
                take_layers.max(1),
                pool_tokens,
                max_ctx,
                kv_type,
            )?;
            let bt_dev =
                CudaBuffer::zeroed(Arc::clone(&ctx), &stream, pool.max_blocks_per_slot * 4)?;
            let desc_dev = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, PAGED_SLOT_DESC_BYTES)?;
            let placeholder = CudaKvCache::placeholder(
                Arc::clone(&ctx),
                &stream,
                &cfg,
                take_layers.max(1),
                max_ctx,
                kv_type,
                kv_mode,
            )?;
            (placeholder, Some(pool), Some(bt_dev), Some(desc_dev))
        } else {
            let c = CudaKvCache::new_with_kvbits(
                Arc::clone(&ctx),
                &stream,
                &cfg,
                take_layers.max(1),
                max_ctx,
                kv_type,
                kv_mode,
                kvbits_rank,
            )?;
            (c, None, None, None)
        };

        let d = cfg.d_model;
        let q_w = cfg.q_width();
        let kv_w = cfg.kv_width();
        let ffn = cfg.ffn_len;
        let max_in = d.max(q_w).max(ffn);
        let q8_bytes = batch_cap * (max_in / 32 + 1) * Q8_1_BLOCK_BYTES;
        let x_f16_bytes = batch_cap * max_in * 2;
        let logits_rows = if upload_output { MAX_VERIFY_BATCH } else { 1 };
        let mask_words = cfg.vocab.div_ceil(64).max(1);
        let split_meta_bytes = (MAX_VERIFY_BATCH * cfg.n_heads * FA_MAX_SPLITS * 2 * 4).max(64);
        let split_out_bytes =
            (MAX_VERIFY_BATCH * cfg.n_heads * FA_MAX_SPLITS * cfg.head_dim.max(kvbits_rank) * 4)
                .max(64);

        let x_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * d * 4)?;
        let h_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * d * 4)?;
        let q_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * q_w * 4)?;
        let k_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * kv_w * 4)?;
        let v_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * kv_w * 4)?;
        let attn_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * q_w * 4)?;
        let fa_split_meta = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, split_meta_bytes)?;
        let fa_split_out = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, split_out_bytes)?;
        let gate_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * ffn * 4)?;
        let up_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * ffn * 4)?;
        let act_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * ffn * 4)?;
        let q8_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, q8_bytes)?;
        let fused_out = (2 * ffn).max(q_w + 2 * kv_w);
        let w_f16_scratch_bytes = cuda_w_f16_scratch_bytes(d, q_w, kv_w, ffn);
        let (x_f16_buf, w_f16_scratch, fused_gemm_buf) = if prefill_mode != CudaPrefillMode::MmqWmma
        {
            (
                Some(CudaBuffer::zeroed(Arc::clone(&ctx), &stream, x_f16_bytes)?),
                Some(CudaBuffer::zeroed(
                    Arc::clone(&ctx),
                    &stream,
                    w_f16_scratch_bytes,
                )?),
                Some(CudaBuffer::zeroed(
                    Arc::clone(&ctx),
                    &stream,
                    batch_cap * fused_out * 4,
                )?),
            )
        } else {
            (None, None, None)
        };
        let logits_buf =
            CudaBuffer::zeroed(Arc::clone(&ctx), &stream, logits_rows * cfg.vocab * 4)?;
        let tokens_dev = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, batch_cap * 4)?;
        let graph_meta_dev = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, 8)?;
        let part_idx = CudaBuffer::zeroed(
            Arc::clone(&ctx),
            &stream,
            GPU_ARGMAX_MAX_WGS * GPU_TOPK_MAX * 4,
        )?;
        let part_val = CudaBuffer::zeroed(
            Arc::clone(&ctx),
            &stream,
            GPU_ARGMAX_MAX_WGS * GPU_TOPK_MAX * 4,
        )?;
        let out_idx = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, GPU_TOPK_MAX * 4)?;
        let out_val = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, GPU_TOPK_MAX * 4)?;
        let batch_argmax_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, MAX_VERIFY_BATCH * 4)?;
        let batch_slot_meta = CudaBuffer::zeroed(
            Arc::clone(&ctx),
            &stream,
            MAX_VERIFY_BATCH * SLOT_KV_DESC_BYTES,
        )?;
        let grammar_mask_buf = CudaBuffer::zeroed(Arc::clone(&ctx), &stream, mask_words * 8)?;

        // Pre-warm `cuBLASLt` heuristic cache & cubin loading for unique layer shapes
        // BEFORE capturing `baseline_allocs` so decode reports strictly 0 GPU allocations.
        if let (Some(ref cublas), Some(ref x_f16), Some(ref w_f16)) =
            (&cublas, &x_f16_buf, &w_f16_scratch)
        {
            if let Some(lw0) = layers.first() {
                if batch_cap >= 16 {
                    let mut shapes: Vec<(usize, usize, u64, bool)> = vec![
                        (lw0.attn_q.out_dim, lw0.attn_q.in_dim, q_buf.ptr(), false),
                        (lw0.attn_k.out_dim, lw0.attn_k.in_dim, k_buf.ptr(), false),
                        (lw0.attn_v.out_dim, lw0.attn_v.in_dim, v_buf.ptr(), false),
                        (
                            lw0.attn_out.out_dim,
                            lw0.attn_out.in_dim,
                            x_buf.ptr(),
                            false,
                        ),
                        (
                            lw0.ffn_gate.out_dim,
                            lw0.ffn_gate.in_dim,
                            gate_buf.ptr(),
                            false,
                        ),
                        (lw0.ffn_up.out_dim, lw0.ffn_up.in_dim, up_buf.ptr(), false),
                        (
                            lw0.ffn_down.out_dim,
                            lw0.ffn_down.in_dim,
                            x_buf.ptr(),
                            false,
                        ),
                    ];
                    if let Some(ref f_buf) = fused_gemm_buf {
                        let qkv_n = q_w + 2 * kv_w;
                        if d > 0 && qkv_n * d * 2 <= w_f16_scratch_bytes {
                            shapes.push((qkv_n, d, f_buf.ptr(), fp16_inter_enabled));
                        }
                        let gu_n = 2 * ffn;
                        if d > 0 && gu_n * d * 2 <= w_f16_scratch_bytes {
                            shapes.push((gu_n, d, f_buf.ptr(), fp16_inter_enabled));
                        }
                    }
                    let mut warm_ms: Vec<usize> = Vec::with_capacity(3);
                    for cand in [16usize, 512usize, batch_cap] {
                        if cand >= 16 && cand <= batch_cap && !warm_ms.contains(&cand) {
                            warm_ms.push(cand);
                        }
                    }
                    let mut seen: Vec<(usize, usize, bool)> = Vec::with_capacity(shapes.len());
                    for (n, k, out_ptr, out_f16) in shapes {
                        if seen.contains(&(n, k, out_f16)) || k == 0 || n == 0 {
                            continue;
                        }
                        seen.push((n, k, out_f16));
                        let raw_tile = (w_f16_scratch_bytes / (k * 2).max(1)).max(1);
                        let n_tile = if raw_tile >= n {
                            n
                        } else if raw_tile >= 16 {
                            raw_tile & !15
                        } else {
                            raw_tile
                        };
                        for &m_warm in &warm_ms {
                            if out_f16 {
                                cublas.gemm_f16_nt_to_f16(
                                    &stream,
                                    m_warm,
                                    n_tile,
                                    k,
                                    x_f16.ptr(),
                                    w_f16.ptr(),
                                    out_ptr,
                                    1.0,
                                    0.0,
                                )?;
                            } else if n_tile < n {
                                cublas.gemm_f16_nt_to_f32_strided(
                                    &stream,
                                    m_warm,
                                    n_tile,
                                    k,
                                    n,
                                    x_f16.ptr(),
                                    w_f16.ptr(),
                                    out_ptr,
                                    1.0,
                                    0.0,
                                )?;
                            } else {
                                cublas.gemm_f16_nt_to_f32(
                                    &stream,
                                    m_warm,
                                    n_tile,
                                    k,
                                    x_f16.ptr(),
                                    w_f16.ptr(),
                                    out_ptr,
                                    1.0,
                                    0.0,
                                )?;
                            }
                        }
                    }
                    stream.sync()?;
                    x_buf.memset_zero(&stream)?;
                    stream.sync()?;
                }
            }
        }

        let half_rope = (cfg.rope_dim / 2).max(1);
        let rope_dim_f = cfg.rope_dim.max(1) as f64;
        let ln_theta = (cfg.rope_theta as f64).ln();
        let mut rope_inv_bytes = Vec::with_capacity(half_rope * 8);
        for pair_idx in 0..half_rope {
            let inv_freq = (-((2 * pair_idx) as f64) * ln_theta / rope_dim_f).exp();
            rope_inv_bytes.extend_from_slice(&inv_freq.to_le_bytes());
        }
        let rope_inv_freq = CudaBuffer::from_bytes(Arc::clone(&ctx), &stream, &rope_inv_bytes)?;

        let graphs_enabled = std::env::var("ACME_CUDA_GRAPHS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let baseline_allocs = ctx.alloc_count();
        let shared = Arc::new(CudaShared {
            exec_mu: Mutex::new(()),
            ctx,
            stream,
            cublas,
            mods,
            token_embd,
            layers,
            kvbits_layers,
            kvbits_rank,
            output_norm,
            output,
            rope_inv_freq,
            x_buf,
            h_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            fa_split_meta,
            fa_split_out,
            gate_buf,
            up_buf,
            act_buf,
            q8_buf,
            x_f16_buf,
            w_f16_scratch,
            fused_gemm_buf,
            logits_buf,
            tokens_dev,
            part_idx,
            part_val,
            out_idx,
            out_val,
            batch_argmax_buf,
            batch_slot_meta,
            grammar_mask_buf,
            kv_pool,
            batched_graphs: Mutex::new(HashMap::new()),
        });

        Ok(Self {
            shared,
            cfg: cfg.clone(),
            kv,
            rope_layout,
            prefill_mode,
            splitk_enabled,
            max_batch: batch_cap,
            n_gpu_layers: take_layers,
            has_output_head: upload_output,
            baseline_allocs,
            graphs_enabled,
            fp16_inter_enabled,
            graph_meta_dev,
            paged_blocks: Vec::new(),
            paged_block_table_dev,
            paged_slot_desc_dev,
            tap_buf: None,
            tap_max_batch: 0,
            eagle_draft: None,
            graph_full_logits: None,
            graph_topk_nomask: None,
            host_bytes: Vec::with_capacity((cfg.vocab * 4).max(batch_cap * d * 4)),
            mask_bytes: Vec::with_capacity(mask_words * 8),
            cand_idx_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            cand_val_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            batch_argmax_bytes: vec![0u8; MAX_VERIFY_BATCH * 4],
            slot_meta_bytes: Vec::with_capacity(MAX_VERIFY_BATCH * SLOT_KV_DESC_BYTES),
            tok_bytes: Vec::with_capacity(batch_cap * 4),
        })
    }

    pub fn n_gpu_layers(&self) -> usize {
        self.n_gpu_layers
    }

    pub fn decode_gpu_allocs(&self) -> usize {
        self.shared
            .ctx
            .alloc_count()
            .saturating_sub(self.baseline_allocs)
    }

    pub fn supports_gpu_topk(&self) -> bool {
        self.has_output_head
    }

    pub fn supports_gpu_masked_topk(&self) -> bool {
        self.has_output_head
    }

    pub fn supports_gpu_embed(&self) -> bool {
        true
    }

    pub fn supports_gpu_batched_verify(&self) -> bool {
        self.has_output_head
    }

    pub fn max_verify_batch(&self) -> usize {
        MAX_VERIFY_BATCH
    }

    pub fn max_prefill_batch(&self) -> usize {
        self.max_batch
    }

    pub fn supports_gpu_feature_tap(&self) -> bool {
        self.has_output_head
    }

    pub fn supports_gpu_batch_argmax(&self) -> bool {
        self.has_output_head
    }

    pub fn supports_gpu_eagle_draft(&self) -> bool {
        self.has_output_head
    }

    pub(super) fn ensure_tap_buf(&mut self, min_batch: usize) -> Result<()> {
        let want_b = min_batch.max(MAX_VERIFY_BATCH);
        if self.tap_buf.is_some() && self.tap_max_batch >= want_b {
            return Ok(());
        }
        let bytes = 3 * want_b * self.cfg.d_model * 4;
        self.tap_buf = Some(CudaBuffer::zeroed(
            Arc::clone(&self.shared.ctx),
            &self.shared.stream,
            bytes,
        )?);
        self.tap_max_batch = want_b;
        Ok(())
    }

    pub fn download_kv_range(
        &mut self,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.kv
            .download_kv_range(&self.shared.stream, cpu_kv, start_pos, count)
    }

    pub fn upload_kv_range(
        &mut self,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.kv
            .upload_kv_range(&self.shared.stream, cpu_kv, start_pos, count)
    }

    pub fn read_hidden_range(
        &mut self,
        start_tok: usize,
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let d = self.cfg.d_model;
        let off = start_tok * d * 4;
        let len = count * d * 4;
        self.host_bytes.resize(len, 0);
        self.shared
            .x_buf
            .download_bytes(&self.shared.stream, off, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        bytes_to_f32_slice(&self.host_bytes, out)
    }

    /// Returns `true` when both sessions share the same `Arc<CudaShared>` weights and handles.
    pub fn shares_weights_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    pub fn is_paged(&self) -> bool {
        self.shared.kv_pool.is_some() && self.paged_block_table_dev.is_some()
    }

    pub fn paged_pool_blocks(&self) -> Option<usize> {
        self.shared.kv_pool.as_ref().map(|p| p.num_blocks)
    }

    pub fn kv_bytes_used(&self) -> u64 {
        if let Some(ref pool) = self.shared.kv_pool {
            pool.total_bytes
        } else {
            self.kv.total_bytes
        }
    }

    pub(super) fn encode_paged_slot_desc(&self, pos: usize, dst: &mut Vec<u8>) -> Result<()> {
        let pool = self
            .shared
            .kv_pool
            .as_ref()
            .ok_or_else(|| AppError::Gpu("CUDA session không ở chế độ paged KV".into()))?;
        let bt_dev = self
            .paged_block_table_dev
            .as_ref()
            .ok_or_else(|| AppError::Gpu("paged_block_table_dev chưa khởi tạo".into()))?;
        dst.extend_from_slice(&bt_dev.ptr().to_le_bytes());
        dst.extend_from_slice(&(pos as u32).to_le_bytes());
        dst.extend_from_slice(&(pool.num_blocks as u32).to_le_bytes());
        dst.extend_from_slice(&(pool.max_blocks_per_slot as u32).to_le_bytes());
        dst.extend_from_slice(&(pool.q8_group_size as u32).to_le_bytes());
        dst.extend_from_slice(&0u32.to_le_bytes());
        dst.extend_from_slice(&0u32.to_le_bytes());
        Ok(())
    }

    pub(super) fn upload_paged_slot_desc(&self, pos: usize) -> Result<()> {
        if !self.is_paged() {
            return Ok(());
        }
        let desc_dev = self
            .paged_slot_desc_dev
            .as_ref()
            .ok_or_else(|| AppError::Gpu("paged_slot_desc_dev chưa khởi tạo".into()))?;
        let mut buf = Vec::with_capacity(PAGED_SLOT_DESC_BYTES);
        self.encode_paged_slot_desc(pos, &mut buf)?;
        desc_dev.upload_bytes(&self.shared.stream, 0, &buf)
    }

    pub fn set_paged_block_table(&mut self, blocks: &[u32]) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pool = self
            .shared
            .kv_pool
            .as_ref()
            .ok_or_else(|| AppError::Gpu("CUDA session không ở chế độ paged KV".into()))?;
        if blocks.len() > pool.max_blocks_per_slot {
            return Err(AppError::InvalidInput(format!(
                "paged block table dài {} vượt giới hạn max_blocks_per_slot {}",
                blocks.len(),
                pool.max_blocks_per_slot
            )));
        }
        for &b in blocks {
            if (b as usize) >= pool.num_blocks {
                return Err(AppError::InvalidInput(format!(
                    "physical block id {b} vượt num_blocks {}",
                    pool.num_blocks
                )));
            }
        }
        let bt_dev = self
            .paged_block_table_dev
            .as_ref()
            .ok_or_else(|| AppError::Gpu("paged_block_table_dev chưa khởi tạo".into()))?;
        self.paged_blocks.clear();
        self.paged_blocks.extend_from_slice(blocks);
        if !blocks.is_empty() {
            let mut raw = Vec::with_capacity(blocks.len() * 4);
            for &b in blocks {
                raw.extend_from_slice(&b.to_le_bytes());
            }
            bt_dev.upload_bytes(&self.shared.stream, 0, &raw)?;
        }
        Ok(())
    }

    /// Creates an additional concurrent inference slot drawing KV blocks from the shared `CudaKvPool`.
    pub fn clone_paged_slot(&self, max_slot_ctx: usize) -> Result<Self> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pool = self.shared.kv_pool.as_ref().ok_or_else(|| {
            AppError::Gpu("clone_paged_slot yêu cầu session gốc có CudaKvPool".into())
        })?;
        let bt_dev = CudaBuffer::zeroed(
            Arc::clone(&self.shared.ctx),
            &self.shared.stream,
            pool.max_blocks_per_slot * 4,
        )?;
        let desc_dev = CudaBuffer::zeroed(
            Arc::clone(&self.shared.ctx),
            &self.shared.stream,
            PAGED_SLOT_DESC_BYTES,
        )?;
        let placeholder = CudaKvCache::placeholder(
            Arc::clone(&self.shared.ctx),
            &self.shared.stream,
            &self.cfg,
            self.n_gpu_layers.max(1),
            max_slot_ctx,
            pool.kv_type,
            self.kv.kv_mode,
        )?;
        let graph_meta_dev =
            CudaBuffer::zeroed(Arc::clone(&self.shared.ctx), &self.shared.stream, 8)?;
        let mask_words = self.cfg.vocab.div_ceil(64).max(1);
        let baseline_allocs = self.shared.ctx.alloc_count();
        let d = self.cfg.d_model;
        Ok(Self {
            shared: Arc::clone(&self.shared),
            cfg: self.cfg.clone(),
            kv: placeholder,
            rope_layout: self.rope_layout,
            prefill_mode: self.prefill_mode,
            splitk_enabled: self.splitk_enabled,
            max_batch: self.max_batch,
            n_gpu_layers: self.n_gpu_layers,
            has_output_head: self.has_output_head,
            baseline_allocs,
            graphs_enabled: self.graphs_enabled,
            fp16_inter_enabled: self.fp16_inter_enabled,
            graph_meta_dev,
            paged_blocks: Vec::new(),
            paged_block_table_dev: Some(bt_dev),
            paged_slot_desc_dev: Some(desc_dev),
            tap_buf: None,
            tap_max_batch: 0,
            eagle_draft: None,
            graph_full_logits: None,
            graph_topk_nomask: None,
            host_bytes: Vec::with_capacity((self.cfg.vocab * 4).max(self.max_batch * d * 4)),
            mask_bytes: Vec::with_capacity(mask_words * 8),
            cand_idx_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            cand_val_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            batch_argmax_bytes: vec![0u8; MAX_VERIFY_BATCH * 4],
            slot_meta_bytes: Vec::with_capacity(MAX_VERIFY_BATCH * SLOT_KV_DESC_BYTES),
            tok_bytes: Vec::with_capacity(self.max_batch * 4),
        })
    }

    /// Creates an additional concurrent inference slot sharing ALL model weights,
    /// `CUcontext`, `CUstream`, `CUmodule`s, `cuBLASLt` handle, and activation scratch
    /// buffers with `self`. Only a new per-slot `CudaKvCache` and 8-byte graph metadata
    /// buffer are allocated in VRAM (zero weight duplication across `--parallel N`).
    pub fn clone_slot(&self, max_ctx: usize, kv_type: KvType, kv_mode: KvMode) -> Result<Self> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = kv_type_code(kv_type)?;
        if kv_type == KvType::KvBits && self.shared.kvbits_layers.is_empty() {
            return Err(AppError::InvalidInput(
                "clone_slot KVBits yêu cầu session gốc đã nạp tệp --kvbits".into(),
            ));
        }
        let kvbits_rank = if kv_type == KvType::KvBits {
            self.shared.kvbits_rank
        } else {
            0
        };
        let kv = CudaKvCache::new_with_kvbits(
            Arc::clone(&self.shared.ctx),
            &self.shared.stream,
            &self.cfg,
            self.n_gpu_layers.max(1),
            max_ctx,
            kv_type,
            kv_mode,
            kvbits_rank,
        )?;
        let graph_meta_dev =
            CudaBuffer::zeroed(Arc::clone(&self.shared.ctx), &self.shared.stream, 8)?;
        let mask_words = self.cfg.vocab.div_ceil(64).max(1);
        let baseline_allocs = self.shared.ctx.alloc_count();
        let d = self.cfg.d_model;
        Ok(Self {
            shared: Arc::clone(&self.shared),
            cfg: self.cfg.clone(),
            kv,
            rope_layout: self.rope_layout,
            prefill_mode: self.prefill_mode,
            splitk_enabled: self.splitk_enabled,
            max_batch: self.max_batch,
            n_gpu_layers: self.n_gpu_layers,
            has_output_head: self.has_output_head,
            baseline_allocs,
            graphs_enabled: self.graphs_enabled,
            fp16_inter_enabled: self.fp16_inter_enabled,
            graph_meta_dev,
            paged_blocks: Vec::new(),
            paged_block_table_dev: None,
            paged_slot_desc_dev: None,
            tap_buf: None,
            tap_max_batch: 0,
            eagle_draft: None,
            graph_full_logits: None,
            graph_topk_nomask: None,
            host_bytes: Vec::with_capacity((self.cfg.vocab * 4).max(self.max_batch * d * 4)),
            mask_bytes: Vec::with_capacity(mask_words * 8),
            cand_idx_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            cand_val_bytes: vec![0u8; GPU_TOPK_MAX * 4],
            batch_argmax_bytes: vec![0u8; MAX_VERIFY_BATCH * 4],
            slot_meta_bytes: Vec::with_capacity(MAX_VERIFY_BATCH * SLOT_KV_DESC_BYTES),
            tok_bytes: Vec::with_capacity(self.max_batch * 4),
        })
    }
}
