//! `CudaSession`: full GGUF inference session on Native NVIDIA CUDA (`sm_75+`)
//! with `dp4a` decode, `mmq_small_dp4a` verify (`B=2..9`), `cuBLASLt` Tensor Core
//! prefill (`B>=10`), XGrammar GPU masked Top-K, `NumericBridge` tracing,
//! GPU EAGLE-3 draft, and **CUDA Graphs (`cuGraphLaunch`)** for `B=1` decode.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::eagle3::{Eagle3Weights, EagleGpuFeatSource, EagleGpuQuant, EagleGpuStepOut};
use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu_backend::{
    bytes_to_f32_slice, cuda_w_f16_scratch_bytes, f32_slice_to_bytes, pack_rows_for_gpu,
    row_byte_strides, u32_slice_to_bytes, GPU_ARGMAX_MAX_WGS, GPU_TOPK_MAX, Q8_1_BLOCK_BYTES,
};
use crate::gpu_cuda::device::{
    launch_kernel, CudaBuffer, CudaContext, CudaCublasLt, CudaGraphExec, CudaModules, CudaStream,
};
use crate::gpu_cuda::eagle::CudaEagleDraft;
use crate::gpu_cuda::kv_cache::{kv_type_code, CudaKvCache};
use crate::kv_cache::{KvCache, KvMode, KvType};
use crate::kvbits::KvBitsWeights;
use crate::model::{Model, ModelConfig};
use crate::ops::RopeLayout;
use crate::parity::{ForwardTrace, LayerTrace};

const MAX_VERIFY_BATCH: usize = 16;
const SLOT_KV_DESC_BYTES: usize = 48;
const FA_MAX_SPLITS: usize = 16;
const CUDA_DEFAULT_PREFILL_BATCH_CAP: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaPrefillMode {
    /// Default: `batch >= 64` -> pre-warmed `cuBLASLt` Tensor Cores, `10 <= batch < 64` -> WMMA MMQ.
    Auto,
    /// Explicit `ACME_CUDA_PREFILL_MODE=mmq`.
    MmqWmma,
    /// Explicit `ACME_CUDA_PREFILL_MODE=cublas`.
    Cublas,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LmHeadMode {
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

struct CudaKvBitsLayerBufs {
    e_kv: CudaBuffer,
    d_k_t: CudaBuffer,
    d_v_t: CudaBuffer,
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

struct CudaMatrix {
    buf: CudaBuffer,
    ty: GgmlType,
    out_dim: usize,
    in_dim: usize,
    row_bytes: usize,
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

struct CudaLayerWeights {
    attn_norm: CudaBuffer,
    ffn_norm: CudaBuffer,
    attn_q_norm: Option<CudaBuffer>,
    attn_k_norm: Option<CudaBuffer>,
    attn_q: CudaMatrix,
    attn_k: CudaMatrix,
    attn_v: CudaMatrix,
    attn_out: CudaMatrix,
    ffn_gate: CudaMatrix,
    ffn_up: CudaMatrix,
    ffn_down: CudaMatrix,
}

/// Immutable model weights, CUDA handles, and shared activation scratch buffers
/// shared across all cloned slots (`--parallel N`) via `Arc<CudaShared>`.
struct CudaShared {
    exec_mu: Mutex<()>,
    ctx: Arc<CudaContext>,
    stream: CudaStream,
    cublas: Option<CudaCublasLt>,
    mods: CudaModules,

    token_embd: CudaMatrix,
    layers: Vec<CudaLayerWeights>,
    kvbits_layers: Vec<CudaKvBitsLayerBufs>,
    kvbits_rank: usize,
    output_norm: Option<CudaBuffer>,
    output: Option<CudaMatrix>,

    // Pre-allocated shared scratch buffers (zero alloc during decode)
    rope_inv_freq: CudaBuffer,
    x_buf: CudaBuffer,
    h_buf: CudaBuffer,
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    attn_buf: CudaBuffer,
    fa_split_meta: CudaBuffer,
    fa_split_out: CudaBuffer,
    gate_buf: CudaBuffer,
    up_buf: CudaBuffer,
    act_buf: CudaBuffer,
    q8_buf: CudaBuffer,
    x_f16_buf: Option<CudaBuffer>,
    w_f16_scratch: Option<CudaBuffer>,
    fused_gemm_buf: Option<CudaBuffer>,
    logits_buf: CudaBuffer,
    tokens_dev: CudaBuffer,
    part_idx: CudaBuffer,
    part_val: CudaBuffer,
    out_idx: CudaBuffer,
    out_val: CudaBuffer,
    batch_argmax_buf: CudaBuffer,
    batch_slot_meta: CudaBuffer,
    grammar_mask_buf: CudaBuffer,
    batched_graphs: Mutex<HashMap<(usize, u32, bool), CudaGraphExec>>,
}

pub struct CudaSession {
    shared: Arc<CudaShared>,
    pub cfg: ModelConfig,
    pub kv: CudaKvCache,
    rope_layout: RopeLayout,
    prefill_mode: CudaPrefillMode,
    splitk_enabled: bool,
    max_batch: usize,
    n_gpu_layers: usize,
    has_output_head: bool,
    baseline_allocs: usize,
    graphs_enabled: bool,
    fp16_inter_enabled: bool,

    /// `[token_id: u32, pos: u32]` updated before `cuGraphLaunch` (per slot).
    graph_meta_dev: CudaBuffer,
    tap_buf: Option<CudaBuffer>,
    tap_max_batch: usize,
    eagle_draft: Option<CudaEagleDraft>,

    // Cached CUDA Graphs for B=1 token decode (per slot)
    graph_full_logits: Option<CudaGraphExec>,
    graph_topk_nomask: Option<(usize, CudaGraphExec)>,

    // Reusable host byte scratch (zero alloc during decode)
    host_bytes: Vec<u8>,
    mask_bytes: Vec<u8>,
    cand_idx_bytes: Vec<u8>,
    cand_val_bytes: Vec<u8>,
    batch_argmax_bytes: Vec<u8>,
    slot_meta_bytes: Vec<u8>,
    tok_bytes: Vec<u8>,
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

        let kv = CudaKvCache::new_with_kvbits(
            Arc::clone(&ctx),
            &stream,
            &cfg,
            take_layers.max(1),
            max_ctx,
            kv_type,
            kv_mode,
            kvbits_rank,
        )?;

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
                if batch_cap >= 64 {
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
                    let mut warm_ms: Vec<usize> = Vec::with_capacity(2);
                    for cand in [512usize, batch_cap] {
                        if cand >= 64 && cand <= batch_cap && !warm_ms.contains(&cand) {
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

    fn ensure_tap_buf(&mut self, min_batch: usize) -> Result<()> {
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

    fn launch_embed(
        &self,
        use_dev_token: bool,
        token_imm: u32,
        batch: usize,
        tokens_ptr: u64,
    ) -> Result<()> {
        let mut tbl = self.shared.token_embd.buf.ptr();
        let mut dev_t = tokens_ptr;
        let mut tok_i = token_imm;
        let mut use_d = u32::from(use_dev_token);
        let mut wty = self.shared.token_embd.ty.as_u32();
        let mut rb = self.shared.token_embd.row_bytes as u32;
        let mut d_u = self.cfg.d_model as u32;
        let mut v_u = self.cfg.vocab as u32;
        let mut b_u = batch as u32;
        let mut out_p = self.shared.x_buf.ptr();
        let mut params: [*mut c_void; 10] = [
            &mut tbl as *mut _ as *mut c_void,
            &mut dev_t as *mut _ as *mut c_void,
            &mut tok_i as *mut _ as *mut c_void,
            &mut use_d as *mut _ as *mut c_void,
            &mut wty as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut out_p as *mut _ as *mut c_void,
        ];
        let gx = (self.cfg.d_model as u32).div_ceil(256).max(1);
        // SAFETY: Args match `acme_embed_tokens`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.embed_tokens,
                (gx, batch as u32, 1),
                (256, 1, 1),
                &mut params,
                "acme_embed_tokens",
            )
        }
    }

    fn will_use_cublas(&self, batch: usize) -> bool {
        batch >= 10
            && match self.prefill_mode {
                CudaPrefillMode::MmqWmma => false,
                CudaPrefillMode::Cublas => true,
                CudaPrefillMode::Auto => batch >= 64,
            }
    }

    fn launch_rmsnorm_f32(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
    ) -> Result<()> {
        let mut x_p = x_buf.ptr();
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f32.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_f32`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_f32,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_f32",
            )
        }
    }

    fn launch_rmsnorm_f16(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f16: &CudaBuffer,
        batch: usize,
    ) -> Result<()> {
        let mut x_p = x_buf.ptr();
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f16.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_f16`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_f16,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_f16",
            )
        }
    }

    fn launch_rmsnorm_q8_1(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
        write_f32: bool,
    ) -> Result<()> {
        self.launch_rmsnorm_q8_1_ptr(x_buf.ptr(), w_buf, y_f32, batch, write_f32)
    }

    fn launch_rmsnorm_q8_1_ptr(
        &self,
        x_ptr: u64,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
        write_f32: bool,
    ) -> Result<()> {
        let mut x_p = x_ptr;
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f32.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut wf = u32::from(write_f32);
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 8] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_q8_1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_q8_1,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_q8_1",
            )
        }
    }

    fn launch_quantize_q8_1(&self, x_buf: &CudaBuffer, n_elems: usize) -> Result<()> {
        let total_blocks = (n_elems / 32) as u32;
        let mut x_p = x_buf.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut tb = total_blocks;
        let mut params: [*mut c_void; 3] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
        ];
        let gx = total_blocks.div_ceil(8).max(1);
        // SAFETY: Args match `acme_quantize_q8_1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.quantize_q8_1,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_quantize_q8_1",
            )
        }
    }

    fn launch_matvec_q4_k_multi(
        &self,
        m0: &CudaMatrix,
        y0: &CudaBuffer,
        m1: &CudaMatrix,
        y1: &CudaBuffer,
        m2: Option<(&CudaMatrix, &CudaBuffer)>,
    ) -> Result<()> {
        let mut w0_p = m0.buf.ptr();
        let mut y0_p = y0.ptr();
        let mut o0_u = m0.out_dim as u32;
        let mut w1_p = m1.buf.ptr();
        let mut y1_p = y1.ptr();
        let mut o1_u = m1.out_dim as u32;
        let (mut w2_p, mut y2_p, mut o2_u) = match m2 {
            Some((mat, buf)) => (mat.buf.ptr(), buf.ptr(), mat.out_dim as u32),
            None => (m0.buf.ptr(), y0.ptr(), 0u32),
        };
        let mut x_p = self.shared.q8_buf.ptr();
        let mut in_u = m0.in_dim as u32;
        let mut ty2_u = m2.map_or(GgmlType::Q4_K.as_u32(), |(mat, _)| mat.ty.as_u32());
        let mut params: [*mut c_void; 12] = [
            &mut w0_p as *mut _ as *mut c_void,
            &mut y0_p as *mut _ as *mut c_void,
            &mut o0_u as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut y1_p as *mut _ as *mut c_void,
            &mut o1_u as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut y2_p as *mut _ as *mut c_void,
            &mut o2_u as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut in_u as *mut _ as *mut c_void,
            &mut ty2_u as *mut _ as *mut c_void,
        ];
        let total_out = o0_u + o1_u + o2_u;
        let gx = total_out.div_ceil(8).max(1);
        // SAFETY: Args match `acme_matvec_q4_k_multi_dp4a`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.matvec_q4_k_multi,
                (gx, 1, 1),
                (128, 1, 1),
                &mut params,
                "acme_matvec_q4_k_multi_dp4a",
            )
        }
    }

    fn launch_mmq_small_q4_k_multi(
        &self,
        m0: &CudaMatrix,
        y0: &CudaBuffer,
        m1: &CudaMatrix,
        y1: &CudaBuffer,
        m2: Option<(&CudaMatrix, &CudaBuffer)>,
        batch: usize,
    ) -> Result<()> {
        let mut w0_p = m0.buf.ptr();
        let mut y0_p = y0.ptr();
        let mut o0_u = m0.out_dim as u32;
        let mut w1_p = m1.buf.ptr();
        let mut y1_p = y1.ptr();
        let mut o1_u = m1.out_dim as u32;
        let (mut w2_p, mut y2_p, mut o2_u) = match m2 {
            Some((mat, buf)) => (mat.buf.ptr(), buf.ptr(), mat.out_dim as u32),
            None => (m0.buf.ptr(), y0.ptr(), 0u32),
        };
        let mut x_p = self.shared.q8_buf.ptr();
        let mut in_u = m0.in_dim as u32;
        let mut b_u = batch as u32;
        let mut ty2_u = m2.map_or(GgmlType::Q4_K.as_u32(), |(mat, _)| mat.ty.as_u32());
        let mut params: [*mut c_void; 13] = [
            &mut w0_p as *mut _ as *mut c_void,
            &mut y0_p as *mut _ as *mut c_void,
            &mut o0_u as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut y1_p as *mut _ as *mut c_void,
            &mut o1_u as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut y2_p as *mut _ as *mut c_void,
            &mut o2_u as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut in_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut ty2_u as *mut _ as *mut c_void,
        ];
        let total_out = o0_u + o1_u + o2_u;
        let gx = total_out.div_ceil(8).max(1);
        // SAFETY: Args match `acme_mmq_small_q4_k_multi_dp4a`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.mmq_small_q4_k_multi,
                (gx, 1, 1),
                (128, 1, 1),
                &mut params,
                "acme_mmq_small_q4_k_multi_dp4a",
            )
        }
    }

    fn launch_linear(
        &self,
        mat: &CudaMatrix,
        x_f32: &CudaBuffer,
        y_out: &CudaBuffer,
        batch: usize,
        accum_y: bool,
    ) -> Result<()> {
        self.launch_linear_with_f16(mat, x_f32, y_out, batch, accum_y, false)
    }

    fn launch_linear_with_f16(
        &self,
        mat: &CudaMatrix,
        x_f32: &CudaBuffer,
        y_out: &CudaBuffer,
        batch: usize,
        accum_y: bool,
        reuse_x_f16: bool,
    ) -> Result<()> {
        if batch == 1 {
            let (f, rows_per_blk) = if mat.ty == GgmlType::Q6_K
                && mat.in_dim >= 1024
                && mat.in_dim.is_multiple_of(256)
                && mat.out_dim >= 2048
            {
                (self.shared.mods.matvec_q6_k_r4, 16u32)
            } else {
                (
                    self.shared.mods.matvec_fn(mat.ty)?,
                    CudaModules::matvec_rows_per_block(mat.ty),
                )
            };
            let mut w_p = mat.buf.ptr();
            let mut x_p = match mat.ty {
                GgmlType::F16 | GgmlType::F32 => x_f32.ptr(),
                _ => self.shared.q8_buf.ptr(),
            };
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 6] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let gx = (mat.out_dim as u32).div_ceil(rows_per_blk).max(1);
            // SAFETY: Args match `acme_matvec_*`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, 1, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_matvec",
                )
            };
        }

        if batch <= 9 {
            let f = self.shared.mods.mmq_small_fn(mat.ty)?;
            let mut w_p = mat.buf.ptr();
            let mut x_p = match mat.ty {
                GgmlType::F16 | GgmlType::F32 => x_f32.ptr(),
                _ => self.shared.q8_buf.ptr(),
            };
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut b_u = batch as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 7] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let rows_per_blk = CudaModules::mmq_small_rows_per_block(mat.ty);
            let gx = (mat.out_dim as u32).div_ceil(rows_per_blk).max(1);
            // SAFETY: Args match `acme_mmq_small_*`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, 1, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_mmq_small",
                )
            };
        }

        // Prefill `batch >= 10`: Auto routes `batch >= 64` to pre-warmed `cuBLASLt` Tensor Cores
        // and `10 <= batch < 64` to fused WMMA MMQ (`mmq`/`cublas` env vars override explicitly).
        let use_mmq = match self.prefill_mode {
            CudaPrefillMode::MmqWmma => true,
            CudaPrefillMode::Cublas => false,
            CudaPrefillMode::Auto => batch < 64,
        };
        if use_mmq {
            let f = self.shared.mods.mmq_prefill_fn(mat.ty)?;
            let mut w_p = mat.buf.ptr();
            let mut x_p = x_f32.ptr();
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut b_u = batch as u32;
            let mut rb_u = mat.row_bytes as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 8] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut rb_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let gx = (mat.out_dim as u32).div_ceil(64).max(1);
            let gy = (batch as u32).div_ceil(64).max(1);
            // SAFETY: Args match `acme_mmq_prefill_*` in `cuda/prefill_gemm.cu`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, gy, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_mmq_prefill",
                )
            };
        }

        let cublas = self
            .shared
            .cublas
            .as_ref()
            .ok_or_else(|| AppError::Gpu("cuBLASLt chưa khởi tạo".into()))?;
        let x_f16_buf = self
            .shared
            .x_f16_buf
            .as_ref()
            .ok_or_else(|| AppError::Gpu("x_f16_buf chưa khởi tạo".into()))?;
        let w_f16_scratch = self
            .shared
            .w_f16_scratch
            .as_ref()
            .ok_or_else(|| AppError::Gpu("w_f16_scratch chưa khởi tạo".into()))?;

        if !reuse_x_f16 {
            let n_x = (batch * mat.in_dim) as u32;
            let mut src_p = x_f32.ptr();
            let mut dst_p = x_f16_buf.ptr();
            let mut n_u = n_x;
            let mut params: [*mut c_void; 3] = [
                &mut src_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
            ];
            let n_threads = if n_x.is_multiple_of(4) { n_x >> 2 } else { n_x };
            let gx = n_threads.div_ceil(256).max(1);
            // SAFETY: Args match `acme_f32_to_f16`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.f32_to_f16,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "acme_f32_to_f16",
                )?;
            }
        }

        let beta = if accum_y { 1.0f32 } else { 0.0f32 };
        if let Some(dq_fn) = self.shared.mods.dequant_f16_fn(mat.ty)? {
            let raw_rows = (w_f16_scratch.bytes() / (mat.in_dim * 2).max(1)).max(1);
            let max_rows_per_tile = if raw_rows >= mat.out_dim {
                mat.out_dim
            } else if raw_rows >= 16 {
                raw_rows & !15
            } else {
                raw_rows
            };
            if max_rows_per_tile >= mat.out_dim {
                self.launch_dequant_mat_to_f16(mat, w_f16_scratch, 0)?;
                return cublas.gemm_f16_nt_to_f32(
                    &self.shared.stream,
                    batch,
                    mat.out_dim,
                    mat.in_dim,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    y_out.ptr(),
                    1.0,
                    beta,
                );
            }
            let is_kquant = matches!(mat.ty, GgmlType::Q4_K | GgmlType::Q6_K);
            let n_work = if is_kquant {
                (mat.in_dim >> 3) as u32
            } else {
                mat.in_dim as u32
            };
            let block_x = if is_kquant && (n_work <= 128 || n_work.is_multiple_of(128)) {
                128
            } else {
                256
            };
            let gx = n_work.div_ceil(block_x).max(1);
            let mut r0 = 0usize;
            while r0 < mat.out_dim {
                let n_rows = (mat.out_dim - r0).min(max_rows_per_tile);
                let mut w_p = mat.buf.ptr();
                let mut dst_p = w_f16_scratch.ptr();
                let mut in_u = mat.in_dim as u32;
                let mut r0_u = r0 as u32;
                let mut nr_u = n_rows as u32;
                let mut params: [*mut c_void; 5] = [
                    &mut w_p as *mut _ as *mut c_void,
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut in_u as *mut _ as *mut c_void,
                    &mut r0_u as *mut _ as *mut c_void,
                    &mut nr_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_dequant_f16_*`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        dq_fn,
                        (gx, n_rows as u32, 1),
                        (block_x, 1, 1),
                        &mut params,
                        "acme_dequant_f16",
                    )?;
                }
                let d_ptr = y_out.ptr() + (r0 * 4) as u64;
                cublas.gemm_f16_nt_to_f32_strided(
                    &self.shared.stream,
                    batch,
                    n_rows,
                    mat.in_dim,
                    mat.out_dim,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    d_ptr,
                    1.0,
                    beta,
                )?;
                r0 += n_rows;
            }
            Ok(())
        } else {
            cublas.gemm_f16_nt_to_f32(
                &self.shared.stream,
                batch,
                mat.out_dim,
                mat.in_dim,
                x_f16_buf.ptr(),
                mat.buf.ptr(),
                y_out.ptr(),
                1.0,
                beta,
            )
        }
    }

    fn launch_dequant_mat_to_f16(
        &self,
        mat: &CudaMatrix,
        dst_buf: &CudaBuffer,
        dst_byte_off: usize,
    ) -> Result<()> {
        if let Some(dq_fn) = self.shared.mods.dequant_f16_fn(mat.ty)? {
            let mut w_p = mat.buf.ptr();
            let mut dst_p = dst_buf.ptr() + dst_byte_off as u64;
            let mut in_u = mat.in_dim as u32;
            let mut r0_u = 0u32;
            let mut nr_u = mat.out_dim as u32;
            let mut params: [*mut c_void; 5] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut r0_u as *mut _ as *mut c_void,
                &mut nr_u as *mut _ as *mut c_void,
            ];
            let is_kquant = matches!(mat.ty, GgmlType::Q4_K | GgmlType::Q6_K);
            let n_work = if is_kquant {
                (mat.in_dim >> 3) as u32
            } else {
                mat.in_dim as u32
            };
            let block_x = if is_kquant && (n_work <= 128 || n_work.is_multiple_of(128)) {
                128
            } else {
                256
            };
            let gx = n_work.div_ceil(block_x).max(1);
            // SAFETY: Args match `acme_dequant_f16_*`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    dq_fn,
                    (gx, mat.out_dim as u32, 1),
                    (block_x, 1, 1),
                    &mut params,
                    "acme_dequant_f16",
                )
            }
        } else {
            dst_buf.copy_from_device(
                &self.shared.stream,
                dst_byte_off,
                &mat.buf,
                0,
                mat.out_dim * mat.in_dim * 2,
            )
        }
    }

    fn launch_swiglu(&self, batch: usize, need_f32: bool, need_q8: bool) -> Result<()> {
        let n_elems = batch * self.cfg.ffn_len;
        let mut g_p = self.shared.gate_buf.ptr();
        let mut u_p = self.shared.up_buf.ptr();
        let mut a_p = self.shared.act_buf.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut wf = u32::from(need_f32);
        let mut wq = u32::from(need_q8);
        let mut n_u = n_elems as u32;
        let mut params: [*mut c_void; 7] = [
            &mut g_p as *mut _ as *mut c_void,
            &mut u_p as *mut _ as *mut c_void,
            &mut a_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        let gx = (n_elems as u32).div_ceil(256).max(1);
        // SAFETY: Args match `acme_swiglu`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.swiglu,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_swiglu",
            )
        }
    }

    fn launch_swiglu_f16(&self, batch: usize, act_f16: &CudaBuffer) -> Result<()> {
        let n_elems = (batch * self.cfg.ffn_len) as u32;
        let mut g_p = self.shared.gate_buf.ptr();
        let mut u_p = self.shared.up_buf.ptr();
        let mut a_p = act_f16.ptr();
        let mut n_u = n_elems;
        let mut params: [*mut c_void; 4] = [
            &mut g_p as *mut _ as *mut c_void,
            &mut u_p as *mut _ as *mut c_void,
            &mut a_p as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        let n_threads = if n_elems.is_multiple_of(4) {
            n_elems >> 2
        } else {
            n_elems
        };
        let gx = n_threads.div_ceil(256).max(1);
        // SAFETY: Args match `acme_swiglu_f16`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.swiglu_f16,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_swiglu_f16",
            )
        }
    }

    fn launch_layer(
        &self,
        layer: usize,
        start_pos: usize,
        batch: usize,
        use_pos_dev: bool,
        tap_layers: Option<[usize; 3]>,
        mut trace_out: Option<&mut Vec<LayerTrace>>,
    ) -> Result<()> {
        let lw = &self.shared.layers[layer];
        let d = self.cfg.d_model;
        let kv_ty = kv_type_code(self.kv.kv_type)?;
        let use_cublas_prefill = self.will_use_cublas(batch);
        let q_w = self.cfg.q_width();
        let kv_w = self.cfg.kv_width();
        let ffn = self.cfg.ffn_len;
        let w_f16_scratch_bytes = self.shared.w_f16_scratch.as_ref().map_or(0, |b| b.bytes());
        let fused_qkv_ok = use_cublas_prefill
            && self.kv.kv_type != KvType::KvBits
            && self.shared.cublas.is_some()
            && self.shared.x_f16_buf.is_some()
            && self.shared.w_f16_scratch.is_some()
            && self.shared.fused_gemm_buf.is_some()
            && (q_w + 2 * kv_w) * d * 2 <= w_f16_scratch_bytes
            && lw.attn_q.in_dim == d
            && lw.attn_k.in_dim == d
            && lw.attn_v.in_dim == d
            && lw.attn_q.out_dim == q_w
            && lw.attn_k.out_dim == kv_w
            && lw.attn_v.out_dim == kv_w;

        let use_fa_f16 = use_cublas_prefill
            && self.fp16_inter_enabled
            && self.kv.kv_type != KvType::KvBits
            && matches!(self.cfg.head_dim, 64 | 128)
            && self.shared.x_f16_buf.is_some();
        let mut q_written_f16 = false;
        let mut attn_emitted_f16 = false;

        if fused_qkv_ok {
            let cublas = self.shared.cublas.as_ref().unwrap();
            let x_f16_buf = self.shared.x_f16_buf.as_ref().unwrap();
            let w_f16_scratch = self.shared.w_f16_scratch.as_ref().unwrap();
            let fused_buf = self.shared.fused_gemm_buf.as_ref().unwrap();
            self.launch_rmsnorm_f16(&self.shared.x_buf, &lw.attn_norm, x_f16_buf, batch)?;
            self.launch_dequant_mat_to_f16(&lw.attn_q, w_f16_scratch, 0)?;
            self.launch_dequant_mat_to_f16(&lw.attn_k, w_f16_scratch, q_w * d * 2)?;
            self.launch_dequant_mat_to_f16(&lw.attn_v, w_f16_scratch, (q_w + kv_w) * d * 2)?;
            if self.fp16_inter_enabled {
                cublas.gemm_f16_nt_to_f16(
                    &self.shared.stream,
                    batch,
                    q_w + 2 * kv_w,
                    d,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    fused_buf.ptr(),
                    1.0,
                    0.0,
                )?;
                let mut qkv_p = fused_buf.ptr();
                let mut q_p = self.shared.q_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut sp_u = start_pos as u32;
                let mut layer_u = layer as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut grp_u = self.kv.q8_group_size as u32;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                let mut out_q_f16 = u32::from(use_fa_f16);
                let mut params: [*mut c_void; 24] = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut q_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut rdim_u as *mut _ as *mut c_void,
                    &mut ilv_u as *mut _ as *mut c_void,
                    &mut has_qkn as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut grp_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freq_p as *mut _ as *mut c_void,
                    &mut out_q_f16 as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_qk_norm_rope_kv_append_packed_f16`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.qk_norm_rope_kv_append_packed_f16,
                        (
                            ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                .div_ceil(4)
                                .max(1),
                            batch as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append_packed_f16",
                    )?;
                }
                q_written_f16 = use_fa_f16;
            } else {
                cublas.gemm_f16_nt_to_f32(
                    &self.shared.stream,
                    batch,
                    q_w + 2 * kv_w,
                    d,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    fused_buf.ptr(),
                    1.0,
                    0.0,
                )?;
                let mut qkv_p = fused_buf.ptr();
                let mut q_p = self.shared.q_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut sp_u = start_pos as u32;
                let mut layer_u = layer as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut grp_u = self.kv.q8_group_size as u32;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                let mut params: [*mut c_void; 23] = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut q_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut rdim_u as *mut _ as *mut c_void,
                    &mut ilv_u as *mut _ as *mut c_void,
                    &mut has_qkn as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut grp_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freq_p as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_qk_norm_rope_kv_append_packed`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.qk_norm_rope_kv_append_packed,
                        (
                            ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                .div_ceil(4)
                                .max(1),
                            batch as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append_packed",
                    )?;
                }
            }
        } else {
            if use_cublas_prefill {
                let x_f16_buf = self
                    .shared
                    .x_f16_buf
                    .as_ref()
                    .ok_or_else(|| AppError::Gpu("x_f16_buf chưa khởi tạo".into()))?;
                self.launch_rmsnorm_f16(&self.shared.x_buf, &lw.attn_norm, x_f16_buf, batch)?;
                self.launch_linear_with_f16(
                    &lw.attn_q,
                    &self.shared.h_buf,
                    &self.shared.q_buf,
                    batch,
                    false,
                    true,
                )?;
                self.launch_linear_with_f16(
                    &lw.attn_k,
                    &self.shared.h_buf,
                    &self.shared.k_buf,
                    batch,
                    false,
                    true,
                )?;
                self.launch_linear_with_f16(
                    &lw.attn_v,
                    &self.shared.h_buf,
                    &self.shared.v_buf,
                    batch,
                    false,
                    true,
                )?;
            } else if batch >= 10 {
                self.launch_rmsnorm_f32(
                    &self.shared.x_buf,
                    &lw.attn_norm,
                    &self.shared.h_buf,
                    batch,
                )?;
                self.launch_linear_with_f16(
                    &lw.attn_q,
                    &self.shared.h_buf,
                    &self.shared.q_buf,
                    batch,
                    false,
                    false,
                )?;
                self.launch_linear_with_f16(
                    &lw.attn_k,
                    &self.shared.h_buf,
                    &self.shared.k_buf,
                    batch,
                    false,
                    true,
                )?;
                self.launch_linear_with_f16(
                    &lw.attn_v,
                    &self.shared.h_buf,
                    &self.shared.v_buf,
                    batch,
                    false,
                    true,
                )?;
            } else {
                let need_f32_attn = matches!(lw.attn_q.ty, GgmlType::F16 | GgmlType::F32)
                    || matches!(lw.attn_k.ty, GgmlType::F16 | GgmlType::F32)
                    || matches!(lw.attn_v.ty, GgmlType::F16 | GgmlType::F32);
                self.launch_rmsnorm_q8_1(
                    &self.shared.x_buf,
                    &lw.attn_norm,
                    &self.shared.h_buf,
                    batch,
                    need_f32_attn,
                )?;
                if batch == 1 && lw.attn_q.ty == GgmlType::Q4_K && lw.attn_k.ty == GgmlType::Q4_K {
                    if matches!(lw.attn_v.ty, GgmlType::Q4_K | GgmlType::Q6_K) {
                        self.launch_matvec_q4_k_multi(
                            &lw.attn_q,
                            &self.shared.q_buf,
                            &lw.attn_k,
                            &self.shared.k_buf,
                            Some((&lw.attn_v, &self.shared.v_buf)),
                        )?;
                    } else {
                        self.launch_matvec_q4_k_multi(
                            &lw.attn_q,
                            &self.shared.q_buf,
                            &lw.attn_k,
                            &self.shared.k_buf,
                            None,
                        )?;
                        self.launch_linear(
                            &lw.attn_v,
                            &self.shared.h_buf,
                            &self.shared.v_buf,
                            1,
                            false,
                        )?;
                    }
                } else if (2..=9).contains(&batch)
                    && lw.attn_q.ty == GgmlType::Q4_K
                    && lw.attn_k.ty == GgmlType::Q4_K
                {
                    if matches!(lw.attn_v.ty, GgmlType::Q4_K | GgmlType::Q6_K) {
                        self.launch_mmq_small_q4_k_multi(
                            &lw.attn_q,
                            &self.shared.q_buf,
                            &lw.attn_k,
                            &self.shared.k_buf,
                            Some((&lw.attn_v, &self.shared.v_buf)),
                            batch,
                        )?;
                    } else {
                        self.launch_mmq_small_q4_k_multi(
                            &lw.attn_q,
                            &self.shared.q_buf,
                            &lw.attn_k,
                            &self.shared.k_buf,
                            None,
                            batch,
                        )?;
                        self.launch_linear(
                            &lw.attn_v,
                            &self.shared.h_buf,
                            &self.shared.v_buf,
                            batch,
                            false,
                        )?;
                    }
                } else {
                    self.launch_linear_with_f16(
                        &lw.attn_q,
                        &self.shared.h_buf,
                        &self.shared.q_buf,
                        batch,
                        false,
                        false,
                    )?;
                    self.launch_linear_with_f16(
                        &lw.attn_k,
                        &self.shared.h_buf,
                        &self.shared.k_buf,
                        batch,
                        false,
                        true,
                    )?;
                    self.launch_linear_with_f16(
                        &lw.attn_v,
                        &self.shared.h_buf,
                        &self.shared.v_buf,
                        batch,
                        false,
                        true,
                    )?;
                }
            }

            // QK-norm + RoPE + KV append
            {
                let mut q_p = self.shared.q_buf.ptr();
                let mut k_p = self.shared.k_buf.ptr();
                let mut v_p = self.shared.v_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut meta_p = self.graph_meta_dev.ptr();
                let mut sp_u = start_pos as u32;
                let mut up_u = u32::from(use_pos_dev);
                let mut layer_u = layer as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut grp_u = self.kv.q8_group_size as u32;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                let mut params: [*mut c_void; 26] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut meta_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut up_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut rdim_u as *mut _ as *mut c_void,
                    &mut ilv_u as *mut _ as *mut c_void,
                    &mut has_qkn as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut grp_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freq_p as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_qk_norm_rope_kv_append`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.qk_norm_rope_kv_append,
                        (
                            ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                .div_ceil(4)
                                .max(1),
                            batch as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append",
                    )?;
                }
            }
        }

        // FlashAttention / Split-K Flash-Decoding / KVBits Absorbed Latent Attention
        let is_kvbits = self.kv.kv_type == KvType::KvBits;
        let mut attn_emitted_q8 = false;
        if is_kvbits {
            let kbl = &self.shared.kvbits_layers[layer];
            let s_words = (self.shared.kvbits_rank / 32).div_ceil(2).max(1) as u32;
            let mut k_p = self.shared.k_buf.ptr();
            let mut v_p = self.shared.v_buf.ptr();
            let mut e_p = kbl.e_kv.ptr();
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut meta_p = self.graph_meta_dev.ptr();
            let mut sp_u = start_pos as u32;
            let mut up_u = u32::from(use_pos_dev);
            let mut b_u = batch as u32;
            let mut kw_u = self.cfg.kv_width() as u32;
            let mut r_u = self.shared.kvbits_rank as u32;
            let mut layer_u = layer as u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut enc_params: [*mut c_void; 15] = [
                &mut k_p as *mut _ as *mut c_void,
                &mut v_p as *mut _ as *mut c_void,
                &mut e_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut ks_p as *mut _ as *mut c_void,
                &mut vs_p as *mut _ as *mut c_void,
                &mut meta_p as *mut _ as *mut c_void,
                &mut sp_u as *mut _ as *mut c_void,
                &mut up_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut kw_u as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_kvbits_encode` in `cuda/kvbits_cuda.cu`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.kvbits_encode,
                    (batch as u32, 2, s_words),
                    (32, 8, 1),
                    &mut enc_params,
                    "acme_kvbits_encode",
                )?;
            }
        }

        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        if is_kvbits {
            let kbl = &self.shared.kvbits_layers[layer];
            if batch == 1 {
                let mut q_p = self.shared.q_buf.ptr();
                let mut dkt_p = kbl.d_k_t.ptr();
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut sm_p = self.shared.fa_split_meta.ptr();
                let mut so_p = self.shared.fa_split_out.ptr();
                let mut meta_p = self.graph_meta_dev.ptr();
                let mut sp_u = start_pos as u32;
                let mut up_u = u32::from(use_pos_dev);
                let mut layer_u = layer as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut r_u = self.shared.kvbits_rank as u32;
                let mut sc_u = FA_MAX_SPLITS as u32;
                let mut sc = scale;
                let mut p1: [*mut c_void; 19] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut dkt_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut meta_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut up_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_kvbits_attn_decode_part`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.kvbits_attn_decode_part,
                        (self.cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, 1),
                        (32, 4, 1),
                        &mut p1,
                        "acme_kvbits_attn_decode_part",
                    )?;
                }
                let write_q8 = !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
                    && self.cfg.head_dim.is_multiple_of(32);
                attn_emitted_q8 = write_q8;
                let mut q8_p = self.shared.q8_buf.ptr();
                let mut dvt_p = kbl.d_v_t.ptr();
                let mut out_p = self.shared.attn_buf.ptr();
                let mut wq_u = u32::from(write_q8);
                let mut p2: [*mut c_void; 11] = [
                    &mut q8_p as *mut _ as *mut c_void,
                    &mut dvt_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut wq_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_kvbits_attn_decode_reduce`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.kvbits_attn_decode_reduce,
                        (self.cfg.n_heads as u32, 1, 1),
                        (32, 1, 1),
                        &mut p2,
                        "acme_kvbits_attn_decode_reduce",
                    )?;
                }
            } else {
                let mut q_p = self.shared.q_buf.ptr();
                let mut dkt_p = kbl.d_k_t.ptr();
                let mut dvt_p = kbl.d_v_t.ptr();
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut out_p = self.shared.attn_buf.ptr();
                let mut layer_u = layer as u32;
                let mut sp_u = start_pos as u32;
                let mut b_u = batch as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut r_u = self.shared.kvbits_rank as u32;
                let mut sc = scale;
                let mut params: [*mut c_void; 17] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut dkt_p as *mut _ as *mut c_void,
                    &mut dvt_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                let gx = (batch as u32).div_ceil(4).max(1);
                // SAFETY: Args match `acme_kvbits_attn_prefill`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.kvbits_attn_prefill,
                        (gx, self.cfg.n_kv_heads as u32, 1),
                        (32, 4, 1),
                        &mut params,
                        "acme_kvbits_attn_prefill",
                    )?;
                }
            }
        } else if self.splitk_enabled && batch <= 9 {
            let write_q8 = !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
                && self.cfg.head_dim.is_multiple_of(32);
            attn_emitted_q8 = write_q8;
            let q_w = self.cfg.q_width();
            let q8_row_bytes = (q_w / 32) * Q8_1_BLOCK_BYTES;
            for t in 0..batch {
                let mut q_p = self.shared.q_buf.ptr() + (t * q_w * 4) as u64;
                let mut kc_p = self.kv.k_buf.ptr();
                let mut vc_p = self.kv.v_buf.ptr();
                let mut ks_p = self.kv.k_scales.ptr();
                let mut vs_p = self.kv.v_scales.ptr();
                let mut sm_p = self.shared.fa_split_meta.ptr();
                let mut so_p = self.shared.fa_split_out.ptr();
                let mut meta_p = self.graph_meta_dev.ptr();
                let mut sp_u = (start_pos + t) as u32;
                let mut up_u = u32::from(batch == 1 && use_pos_dev);
                let mut layer_u = layer as u32;
                let mut n_ctx_u = self.kv.n_ctx as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut grp_u = self.kv.q8_group_size as u32;
                let mut sc_u = FA_MAX_SPLITS as u32;
                let mut sc = scale;
                let mut p1: [*mut c_void; 19] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut meta_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut up_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut n_ctx_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut grp_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_flash_attn_decode_splitk_part`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.flash_attn_decode_splitk_part,
                        (self.cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, 1),
                        (32, 4, 1),
                        &mut p1,
                        "acme_flash_attn_decode_splitk_part",
                    )?;
                }
                let mut out_p = self.shared.attn_buf.ptr() + (t * q_w * 4) as u64;
                let mut q8_p = self.shared.q8_buf.ptr() + (t * q8_row_bytes) as u64;
                let mut wq_u = u32::from(write_q8);
                let mut p2: [*mut c_void; 8] = [
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut q8_p as *mut _ as *mut c_void,
                    &mut wq_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_flash_attn_decode_splitk_reduce`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.flash_attn_decode_splitk_reduce,
                        ((self.cfg.n_heads as u32).div_ceil(4).max(1), 1, 1),
                        (32, 4, 1),
                        &mut p2,
                        "acme_flash_attn_decode_splitk_reduce",
                    )?;
                }
            }
        } else if batch == 1 {
            let mut q_p = self.shared.q_buf.ptr();
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut out_p = self.shared.attn_buf.ptr();
            let mut meta_p = self.graph_meta_dev.ptr();
            let mut sp_u = start_pos as u32;
            let mut up_u = u32::from(use_pos_dev);
            let mut layer_u = layer as u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut nh_u = self.cfg.n_heads as u32;
            let mut nkvh_u = self.cfg.n_kv_heads as u32;
            let mut hd_u = self.cfg.head_dim as u32;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.kv.q8_group_size as u32;
            let mut sc = scale;
            let mut params: [*mut c_void; 17] = [
                &mut q_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut ks_p as *mut _ as *mut c_void,
                &mut vs_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut meta_p as *mut _ as *mut c_void,
                &mut sp_u as *mut _ as *mut c_void,
                &mut up_u as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nkvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
                &mut kv_ty_u as *mut _ as *mut c_void,
                &mut grp_u as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_flash_attn_decode`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.flash_attn_decode,
                    (self.cfg.n_heads as u32, 1, 1),
                    (32, 1, 1),
                    &mut params,
                    "acme_flash_attn_decode",
                )?;
            }
        } else if use_fa_f16 {
            let x_f16_buf = self.shared.x_f16_buf.as_ref().unwrap();
            let mut q_p = self.shared.q_buf.ptr();
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut out_p = x_f16_buf.ptr();
            let mut layer_u = layer as u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut nh_u = self.cfg.n_heads as u32;
            let mut nkvh_u = self.cfg.n_kv_heads as u32;
            let mut hd_u = self.cfg.head_dim as u32;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.kv.q8_group_size as u32;
            let mut sp_u = start_pos as u32;
            let mut b_u = batch as u32;
            let mut sc = scale;
            let mut q_f16_u = u32::from(q_written_f16);
            let mut params: [*mut c_void; 17] = [
                &mut q_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut ks_p as *mut _ as *mut c_void,
                &mut vs_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nkvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
                &mut kv_ty_u as *mut _ as *mut c_void,
                &mut grp_u as *mut _ as *mut c_void,
                &mut sp_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut q_f16_u as *mut _ as *mut c_void,
            ];
            let gy = (batch as u32).div_ceil(32).max(1);
            // SAFETY: Args match `acme_flash_attn_prefill_f16`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.flash_attn_prefill_f16,
                    (self.cfg.n_kv_heads as u32, gy, 1),
                    (32, 4, 1),
                    &mut params,
                    "acme_flash_attn_prefill_f16",
                )?;
            }
            attn_emitted_f16 = true;
        } else {
            let mut q_p = self.shared.q_buf.ptr();
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut out_p = self.shared.attn_buf.ptr();
            let mut layer_u = layer as u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut nh_u = self.cfg.n_heads as u32;
            let mut nkvh_u = self.cfg.n_kv_heads as u32;
            let mut hd_u = self.cfg.head_dim as u32;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.kv.q8_group_size as u32;
            let mut sp_u = start_pos as u32;
            let mut b_u = batch as u32;
            let mut sc = scale;
            let mut params: [*mut c_void; 16] = [
                &mut q_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut ks_p as *mut _ as *mut c_void,
                &mut vs_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nkvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
                &mut kv_ty_u as *mut _ as *mut c_void,
                &mut grp_u as *mut _ as *mut c_void,
                &mut sp_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_flash_attn_prefill`.
            unsafe {
                let (gy, blk) = if matches!(self.cfg.head_dim, 64 | 128) {
                    ((batch as u32).div_ceil(32).max(1), (32, 4, 1))
                } else {
                    ((batch as u32).div_ceil(8).max(1), (32, 8, 1))
                };
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.flash_attn_prefill,
                    (self.cfg.n_kv_heads as u32, gy, 1),
                    blk,
                    &mut params,
                    "acme_flash_attn_prefill",
                )?;
            }
        }

        if !attn_emitted_q8
            && batch <= 9
            && !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
        {
            self.launch_quantize_q8_1(&self.shared.attn_buf, batch * self.cfg.q_width())?;
        }
        self.launch_linear_with_f16(
            &lw.attn_out,
            &self.shared.attn_buf,
            &self.shared.x_buf,
            batch,
            true,
            attn_emitted_f16,
        )?;

        let post_attn = if trace_out.is_some() {
            let mut b = vec![0u8; d * 4];
            let last_off = (batch - 1) * d * 4;
            self.shared
                .x_buf
                .download_bytes(&self.shared.stream, last_off, &mut b)?;
            self.shared.stream.sync()?;
            let mut v = vec![0.0f32; d];
            bytes_to_f32_slice(&b, &mut v)?;
            Some(v)
        } else {
            None
        };

        let fused_gu_ok = use_cublas_prefill
            && self.shared.cublas.is_some()
            && self.shared.x_f16_buf.is_some()
            && self.shared.w_f16_scratch.is_some()
            && self.shared.fused_gemm_buf.is_some()
            && 2 * ffn * d * 2 <= w_f16_scratch_bytes
            && lw.ffn_gate.in_dim == d
            && lw.ffn_up.in_dim == d
            && lw.ffn_gate.out_dim == ffn
            && lw.ffn_up.out_dim == ffn;

        if fused_gu_ok {
            let cublas = self.shared.cublas.as_ref().unwrap();
            let x_f16_buf = self.shared.x_f16_buf.as_ref().unwrap();
            let w_f16_scratch = self.shared.w_f16_scratch.as_ref().unwrap();
            let fused_buf = self.shared.fused_gemm_buf.as_ref().unwrap();
            self.launch_rmsnorm_f16(&self.shared.x_buf, &lw.ffn_norm, x_f16_buf, batch)?;
            self.launch_dequant_mat_to_f16(&lw.ffn_gate, w_f16_scratch, 0)?;
            self.launch_dequant_mat_to_f16(&lw.ffn_up, w_f16_scratch, ffn * d * 2)?;
            if self.fp16_inter_enabled {
                cublas.gemm_f16_nt_to_f16(
                    &self.shared.stream,
                    batch,
                    2 * ffn,
                    d,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    fused_buf.ptr(),
                    1.0,
                    0.0,
                )?;
                let mut gu_p = fused_buf.ptr();
                let mut a_p = x_f16_buf.ptr();
                let mut ffn_u = ffn as u32;
                let mut b_u = batch as u32;
                let mut params: [*mut c_void; 4] = [
                    &mut gu_p as *mut _ as *mut c_void,
                    &mut a_p as *mut _ as *mut c_void,
                    &mut ffn_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                let n_threads = if ffn.is_multiple_of(4) {
                    (batch * (ffn >> 2)) as u32
                } else {
                    (batch * ffn) as u32
                };
                let gx = n_threads.div_ceil(256).max(1);
                // SAFETY: Args match `acme_swiglu_packed_f16_in`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.swiglu_packed_f16_in,
                        (gx, 1, 1),
                        (256, 1, 1),
                        &mut params,
                        "acme_swiglu_packed_f16_in",
                    )?;
                }
            } else {
                cublas.gemm_f16_nt_to_f32(
                    &self.shared.stream,
                    batch,
                    2 * ffn,
                    d,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    fused_buf.ptr(),
                    1.0,
                    0.0,
                )?;
                let mut gu_p = fused_buf.ptr();
                let mut a_p = x_f16_buf.ptr();
                let mut ffn_u = ffn as u32;
                let mut b_u = batch as u32;
                let mut params: [*mut c_void; 4] = [
                    &mut gu_p as *mut _ as *mut c_void,
                    &mut a_p as *mut _ as *mut c_void,
                    &mut ffn_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                let n_threads = if ffn.is_multiple_of(4) {
                    (batch * (ffn >> 2)) as u32
                } else {
                    (batch * ffn) as u32
                };
                let gx = n_threads.div_ceil(256).max(1);
                // SAFETY: Args match `acme_swiglu_packed_f16`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.swiglu_packed_f16,
                        (gx, 1, 1),
                        (256, 1, 1),
                        &mut params,
                        "acme_swiglu_packed_f16",
                    )?;
                }
            }
            self.launch_linear_with_f16(
                &lw.ffn_down,
                &self.shared.act_buf,
                &self.shared.x_buf,
                batch,
                true,
                true,
            )?;
        } else if use_cublas_prefill {
            let x_f16_buf = self
                .shared
                .x_f16_buf
                .as_ref()
                .ok_or_else(|| AppError::Gpu("x_f16_buf chưa khởi tạo".into()))?;
            self.launch_rmsnorm_f16(&self.shared.x_buf, &lw.ffn_norm, x_f16_buf, batch)?;
            self.launch_linear_with_f16(
                &lw.ffn_gate,
                &self.shared.h_buf,
                &self.shared.gate_buf,
                batch,
                false,
                true,
            )?;
            self.launch_linear_with_f16(
                &lw.ffn_up,
                &self.shared.h_buf,
                &self.shared.up_buf,
                batch,
                false,
                true,
            )?;
            self.launch_swiglu_f16(batch, x_f16_buf)?;
            self.launch_linear_with_f16(
                &lw.ffn_down,
                &self.shared.act_buf,
                &self.shared.x_buf,
                batch,
                true,
                true,
            )?;
        } else if batch >= 10 {
            self.launch_rmsnorm_f32(&self.shared.x_buf, &lw.ffn_norm, &self.shared.h_buf, batch)?;
            self.launch_linear_with_f16(
                &lw.ffn_gate,
                &self.shared.h_buf,
                &self.shared.gate_buf,
                batch,
                false,
                false,
            )?;
            self.launch_linear_with_f16(
                &lw.ffn_up,
                &self.shared.h_buf,
                &self.shared.up_buf,
                batch,
                false,
                true,
            )?;
            self.launch_swiglu(batch, true, false)?;
            self.launch_linear(
                &lw.ffn_down,
                &self.shared.act_buf,
                &self.shared.x_buf,
                batch,
                true,
            )?;
        } else {
            let need_f32_ffn = matches!(lw.ffn_gate.ty, GgmlType::F16 | GgmlType::F32)
                || matches!(lw.ffn_up.ty, GgmlType::F16 | GgmlType::F32);
            self.launch_rmsnorm_q8_1(
                &self.shared.x_buf,
                &lw.ffn_norm,
                &self.shared.h_buf,
                batch,
                need_f32_ffn,
            )?;
            if batch == 1 && lw.ffn_gate.ty == GgmlType::Q4_K && lw.ffn_up.ty == GgmlType::Q4_K {
                self.launch_matvec_q4_k_multi(
                    &lw.ffn_gate,
                    &self.shared.gate_buf,
                    &lw.ffn_up,
                    &self.shared.up_buf,
                    None,
                )?;
            } else if (2..=9).contains(&batch)
                && lw.ffn_gate.ty == GgmlType::Q4_K
                && lw.ffn_up.ty == GgmlType::Q4_K
            {
                self.launch_mmq_small_q4_k_multi(
                    &lw.ffn_gate,
                    &self.shared.gate_buf,
                    &lw.ffn_up,
                    &self.shared.up_buf,
                    None,
                    batch,
                )?;
            } else {
                self.launch_linear_with_f16(
                    &lw.ffn_gate,
                    &self.shared.h_buf,
                    &self.shared.gate_buf,
                    batch,
                    false,
                    false,
                )?;
                self.launch_linear_with_f16(
                    &lw.ffn_up,
                    &self.shared.h_buf,
                    &self.shared.up_buf,
                    batch,
                    false,
                    true,
                )?;
            }
            let down_f32 = matches!(lw.ffn_down.ty, GgmlType::F16 | GgmlType::F32);
            let down_q8 = !down_f32;
            self.launch_swiglu(batch, down_f32, down_q8)?;
            self.launch_linear(
                &lw.ffn_down,
                &self.shared.act_buf,
                &self.shared.x_buf,
                batch,
                true,
            )?;
        }

        if let (Some(taps), Some(ref tap_buf)) = (tap_layers, &self.tap_buf) {
            for (slot, &tl) in taps.iter().enumerate() {
                if tl == layer {
                    let mut src_p = self.shared.x_buf.ptr();
                    let mut tb_p = tap_buf.ptr();
                    let mut slot_u = slot as u32;
                    let mut mb_u = self.tap_max_batch as u32;
                    let mut b_u = batch as u32;
                    let mut d_u = d as u32;
                    let mut params: [*mut c_void; 6] = [
                        &mut src_p as *mut _ as *mut c_void,
                        &mut tb_p as *mut _ as *mut c_void,
                        &mut slot_u as *mut _ as *mut c_void,
                        &mut mb_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void,
                    ];
                    let gx = ((batch * d) as u32).div_ceil(256).max(1);
                    // SAFETY: Args match `acme_copy_tap_feature`.
                    unsafe {
                        launch_kernel(
                            &self.shared.stream,
                            self.shared.mods.copy_tap_feature,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut params,
                            "acme_copy_tap_feature",
                        )?;
                    }
                }
            }
        }

        if let Some(traces) = trace_out.as_mut() {
            let mut b = vec![0u8; d * 4];
            let last_off = (batch - 1) * d * 4;
            self.shared
                .x_buf
                .download_bytes(&self.shared.stream, last_off, &mut b)?;
            self.shared.stream.sync()?;
            let mut post_ffn = vec![0.0f32; d];
            bytes_to_f32_slice(&b, &mut post_ffn)?;
            traces.push(LayerTrace {
                layer,
                post_attn: post_attn.unwrap_or_default(),
                post_ffn,
            });
        }
        Ok(())
    }

    fn launch_lm_head(&self, batch: usize, mode: LmHeadMode) -> Result<()> {
        if mode == LmHeadMode::None {
            return Ok(());
        }
        let norm = self.shared.output_norm.as_ref().ok_or_else(|| {
            AppError::Gpu("CUDA session thiếu output_norm (cần --gpu-offload all)".into())
        })?;
        let head = self.shared.output.as_ref().ok_or_else(|| {
            AppError::Gpu("CUDA session thiếu output lm_head (cần --gpu-offload all)".into())
        })?;
        if mode == LmHeadMode::LastToken || batch == 1 {
            let x_ptr = self.shared.x_buf.ptr() + ((batch - 1) * self.cfg.d_model * 4) as u64;
            let need_f32 = matches!(head.ty, GgmlType::F16 | GgmlType::F32);
            self.launch_rmsnorm_q8_1_ptr(x_ptr, norm, &self.shared.h_buf, 1, need_f32)?;
            return self.launch_linear(head, &self.shared.h_buf, &self.shared.logits_buf, 1, false);
        }
        let need_f32 = batch >= 10 || matches!(head.ty, GgmlType::F16 | GgmlType::F32);
        self.launch_rmsnorm_q8_1(
            &self.shared.x_buf,
            norm,
            &self.shared.h_buf,
            batch,
            need_f32,
        )?;
        self.launch_linear(
            head,
            &self.shared.h_buf,
            &self.shared.logits_buf,
            batch,
            false,
        )
    }

    fn launch_topk(&self, top_k: usize, use_mask: bool) -> Result<()> {
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        let vocab = self.cfg.vocab;
        let num_wgs = (vocab.div_ceil(256 * 16)).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
        let mut l_p = self.shared.logits_buf.ptr();
        let mut m_p = self.shared.grammar_mask_buf.ptr();
        let mut pi_p = self.shared.part_idx.ptr();
        let mut pv_p = self.shared.part_val.ptr();
        let mut v_u = vocab as u32;
        let mut k_u = k as u32;
        let mut um_u = u32::from(use_mask);
        let mut p1: [*mut c_void; 7] = [
            &mut l_p as *mut _ as *mut c_void,
            &mut m_p as *mut _ as *mut c_void,
            &mut pi_p as *mut _ as *mut c_void,
            &mut pv_p as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut k_u as *mut _ as *mut c_void,
            &mut um_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_argmax_topk_pass1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.argmax_topk_pass1,
                (num_wgs, 1, 1),
                (256, 1, 1),
                &mut p1,
                "acme_argmax_topk_pass1",
            )?;
        }
        let mut oi_p = self.shared.out_idx.ptr();
        let mut ov_p = self.shared.out_val.ptr();
        let mut nw_u = num_wgs;
        let mut p2: [*mut c_void; 6] = [
            &mut pi_p as *mut _ as *mut c_void,
            &mut pv_p as *mut _ as *mut c_void,
            &mut oi_p as *mut _ as *mut c_void,
            &mut ov_p as *mut _ as *mut c_void,
            &mut nw_u as *mut _ as *mut c_void,
            &mut k_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_argmax_topk_pass2`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.argmax_topk_pass2,
                (1, 1, 1),
                (256, 1, 1),
                &mut p2,
                "acme_argmax_topk_pass2",
            )
        }
    }

    fn run_forward_internal(
        &self,
        start_pos: usize,
        batch: usize,
        lm_head_mode: LmHeadMode,
        use_dev_meta: bool,
        tap_layers: Option<[usize; 3]>,
        mut trace_out: Option<&mut Vec<LayerTrace>>,
    ) -> Result<()> {
        for layer in 0..self.n_gpu_layers {
            self.launch_layer(
                layer,
                start_pos,
                batch,
                use_dev_meta,
                tap_layers,
                trace_out.as_deref_mut(),
            )?;
        }
        self.launch_lm_head(batch, lm_head_mode)?;
        Ok(())
    }

    fn update_graph_meta(&self, token: u32, pos: usize) -> Result<()> {
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&token.to_le_bytes());
        buf[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
        self.graph_meta_dev
            .upload_bytes(&self.shared.stream, 0, &buf)
    }

    pub fn shift_kv_if_full(&mut self, current_len: usize) -> Result<usize> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.kv.shift_if_full(
            &self.shared.stream,
            &self.shared.mods,
            &self.cfg,
            self.rope_layout,
            current_len,
        )
    }

    pub fn run_forward_chunk(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mode = if compute_lm_head {
            if batch <= MAX_VERIFY_BATCH {
                LmHeadMode::AllTokens
            } else {
                LmHeadMode::LastToken
            }
        } else {
            LmHeadMode::None
        };
        self.run_forward_internal(start_pos, batch, mode, false, None, None)?;
        self.kv.kv_len = self.kv.kv_len.max(start_pos + batch);
        self.shared.stream.sync()
    }

    pub fn run_forward_tokens_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        let mode = if compute_lm_head {
            if batch <= MAX_VERIFY_BATCH {
                LmHeadMode::AllTokens
            } else {
                LmHeadMode::LastToken
            }
        } else {
            LmHeadMode::None
        };
        self.run_forward_internal(start_pos, batch, mode, false, None, None)?;
        self.kv.kv_len = self.kv.kv_len.max(start_pos + batch);
        self.shared.stream.sync()
    }

    pub fn step_gpu(&mut self, embd_row: &[f32], pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(pos, 1, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn step_token_gpu(&mut self, token: u32, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.update_graph_meta(token, pos)?;
        if self.graphs_enabled {
            if self.graph_full_logits.is_none() {
                self.shared.stream.begin_capture()?;
                self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
                self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
                let exec = self.shared.stream.end_capture_instantiate()?;
                self.graph_full_logits = Some(exec);
            }
            if let Some(ref exec) = self.graph_full_logits {
                self.shared.stream.launch_graph(exec)?;
            }
        } else {
            self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
            self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
        }
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    fn read_topk_candidates(&mut self, k: usize, out_cands: &mut Vec<(u32, f32)>) -> Result<()> {
        self.shared.out_idx.download_bytes(
            &self.shared.stream,
            0,
            &mut self.cand_idx_bytes[..k * 4],
        )?;
        self.shared.out_val.download_bytes(
            &self.shared.stream,
            0,
            &mut self.cand_val_bytes[..k * 4],
        )?;
        self.shared.stream.sync()?;
        out_cands.clear();
        for i in 0..k {
            let idx = u32::from_le_bytes([
                self.cand_idx_bytes[i * 4],
                self.cand_idx_bytes[i * 4 + 1],
                self.cand_idx_bytes[i * 4 + 2],
                self.cand_idx_bytes[i * 4 + 3],
            ]);
            let val = f32::from_le_bytes([
                self.cand_val_bytes[i * 4],
                self.cand_val_bytes[i * 4 + 1],
                self.cand_val_bytes[i * 4 + 2],
                self.cand_val_bytes[i * 4 + 3],
            ]);
            out_cands.push((idx, val));
        }
        Ok(())
    }

    fn upload_mask(&mut self, mask: &[u64]) -> Result<()> {
        self.mask_bytes.clear();
        self.mask_bytes.reserve(mask.len() * 8);
        for &w in mask {
            self.mask_bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.shared
            .grammar_mask_buf
            .upload_bytes(&self.shared.stream, 0, &self.mask_bytes)
    }

    pub fn step_gpu_topk(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        if let Some(m) = mask {
            self.upload_mask(m)?;
        }
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(pos, 1, LmHeadMode::LastToken, false, None, None)?;
        self.launch_topk(k, mask.is_some())?;
        self.kv.kv_len = pos + 1;
        self.read_topk_candidates(k, out_cands)
    }

    pub fn step_token_gpu_topk(
        &mut self,
        token: u32,
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        if let Some(m) = mask {
            self.upload_mask(m)?;
        }
        self.update_graph_meta(token, pos)?;
        if self.graphs_enabled && mask.is_none() {
            let need_capture = !matches!(self.graph_topk_nomask, Some((ck, _)) if ck == k);
            if need_capture {
                self.shared.stream.begin_capture()?;
                self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
                self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
                self.launch_topk(k, false)?;
                let exec = self.shared.stream.end_capture_instantiate()?;
                self.graph_topk_nomask = Some((k, exec));
            }
            if let Some((_, ref exec)) = self.graph_topk_nomask {
                self.shared.stream.launch_graph(exec)?;
            }
        } else {
            self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
            self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
            self.launch_topk(k, mask.is_some())?;
        }
        self.kv.kv_len = pos + 1;
        self.read_topk_candidates(k, out_cands)
    }

    pub fn prefill_and_read_logits(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn prefill_tokens_and_read_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::AllTokens, false, None, None)?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn verify_embd_batch(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::AllTokens, false, None, None)?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    fn download_tap_features(&mut self, batch: usize, out_feats: &mut [f32]) -> Result<()> {
        let Some(ref tap_buf) = self.tap_buf else {
            return Ok(());
        };
        let d = self.cfg.d_model;
        let slot_stride_bytes = self.tap_max_batch * d * 4;
        let row_bytes = batch * d * 4;
        self.host_bytes.resize(row_bytes, 0);
        for slot in 0..3 {
            tap_buf.download_bytes(
                &self.shared.stream,
                slot * slot_stride_bytes,
                &mut self.host_bytes,
            )?;
            self.shared.stream.sync()?;
            bytes_to_f32_slice(
                &self.host_bytes,
                &mut out_feats[slot * batch * d..(slot + 1) * batch * d],
            )?;
        }
        Ok(())
    }

    fn launch_batch_argmax(&self, batch: usize) -> Result<()> {
        let mut l_p = self.shared.logits_buf.ptr();
        let mut o_p = self.shared.batch_argmax_buf.ptr();
        let mut v_u = self.cfg.vocab as u32;
        let mut b_u = batch as u32;
        let mut params: [*mut c_void; 4] = [
            &mut l_p as *mut _ as *mut c_void,
            &mut o_p as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_batch_argmax`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.batch_argmax,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_batch_argmax",
            )
        }
    }

    fn download_batch_argmax(&mut self, batch: usize, out_argmax: &mut [u32]) -> Result<()> {
        self.shared.batch_argmax_buf.download_bytes(
            &self.shared.stream,
            0,
            &mut self.batch_argmax_bytes[..batch * 4],
        )?;
        self.shared.stream.sync()?;
        for (i, slot) in out_argmax.iter_mut().take(batch).enumerate() {
            *slot = u32::from_le_bytes([
                self.batch_argmax_bytes[i * 4],
                self.batch_argmax_bytes[i * 4 + 1],
                self.batch_argmax_bytes[i * 4 + 2],
                self.batch_argmax_bytes[i * 4 + 3],
            ]);
        }
        Ok(())
    }

    fn run_batch_argmax(&mut self, batch: usize, out_argmax: &mut [u32]) -> Result<()> {
        self.launch_batch_argmax(batch)?;
        self.download_batch_argmax(batch, out_argmax)
    }

    pub fn verify_tokens_batch_argmax_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        self.kv.kv_len = start_pos + batch;
        self.run_batch_argmax(batch, out_argmax)?;
        if let Some(feats) = out_feats {
            self.download_tap_features(batch, feats)?;
        }
        Ok(())
    }

    pub fn verify_embd_batch_argmax_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        self.kv.kv_len = start_pos + batch;
        self.run_batch_argmax(batch, out_argmax)?;
        if let Some(feats) = out_feats {
            self.download_tap_features(batch, feats)?;
        }
        Ok(())
    }

    pub fn prefill_tokens_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            Some(tap_layers),
            None,
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn prefill_embd_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            Some(tap_layers),
            None,
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn verify_tokens_batch_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn verify_embd_batch_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn init_eagle_draft(
        &mut self,
        weights: &Eagle3Weights,
        max_ctx: usize,
        quant: EagleGpuQuant,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(self.max_batch)?;
        let draft = CudaEagleDraft::from_weights(
            &self.shared.ctx,
            &self.shared.stream,
            weights,
            &self.cfg,
            max_ctx,
            self.rope_layout,
            quant,
        )?;
        self.eagle_draft = Some(draft);
        Ok(())
    }

    pub fn eagle_draft_pos(&self) -> usize {
        self.eagle_draft.as_ref().map_or(0, |d| d.kv_pos)
    }

    pub fn eagle_draft_reset(&mut self) {
        if let Some(d) = self.eagle_draft.as_mut() {
            d.reset();
        }
    }

    pub fn eagle_draft_truncate(&mut self, new_len: usize) -> Result<()> {
        if let Some(d) = self.eagle_draft.as_mut() {
            d.truncate(new_len)?;
        }
        Ok(())
    }

    pub fn eagle_draft_needs_cpu_embed(&self) -> bool {
        false
    }

    pub fn eagle_draft_step_token(
        &mut self,
        feat: EagleGpuFeatSource<'_>,
        tok: u32,
        _embd_if_untied: Option<&[f32]>,
        out: EagleGpuStepOut<'_>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let draft = self
            .eagle_draft
            .as_mut()
            .ok_or_else(|| AppError::Gpu("CUDA EAGLE-3 draft chưa được khởi tạo".into()))?;
        draft.step_token(
            &self.shared.stream,
            &self.shared.mods,
            &self.shared.token_embd.buf,
            self.shared.token_embd.ty,
            self.shared.token_embd.row_bytes,
            self.tap_buf.as_ref(),
            self.tap_max_batch,
            feat,
            tok,
            out,
        )
    }

    pub fn trace_step_gpu(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            pos,
            1,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed: embd_row.to_vec(),
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_step_token_gpu(
        &mut self,
        token: u32,
        pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.launch_embed(false, token, 1, 0)?;
        let mut eb = vec![0u8; self.cfg.d_model * 4];
        self.shared
            .x_buf
            .download_bytes(&self.shared.stream, 0, &mut eb)?;
        self.shared.stream.sync()?;
        let mut embed = vec![0.0f32; self.cfg.d_model];
        bytes_to_f32_slice(&eb, &mut embed)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            pos,
            1,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_prefill_gpu(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let d = self.cfg.d_model;
        let batch = x_in.len() / d;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        let embed = x_in[(batch - 1) * d..batch * d].to_vec();
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_prefill_tokens_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        let d = self.cfg.d_model;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        let mut eb = vec![0u8; d * 4];
        self.shared
            .x_buf
            .download_bytes(&self.shared.stream, (batch - 1) * d * 4, &mut eb)?;
        self.shared.stream.sync()?;
        let mut embed = vec![0.0f32; d];
        bytes_to_f32_slice(&eb, &mut embed)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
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

    #[allow(clippy::too_many_arguments)]
    fn launch_batched_decode_kernels(
        sessions: &[&mut CudaSession],
        shared: &Arc<CudaShared>,
        positions: &[usize],
        kv_ty: u32,
        is_kvbits: bool,
        splitk_enabled: bool,
        ilv_flag: u32,
        n_gpu_layers: usize,
        cfg: &ModelConfig,
        with_argmax: bool,
    ) -> Result<()> {
        let b = sessions.len();
        let q_w = cfg.q_width();
        let kv_w = cfg.kv_width();
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let q8_row_bytes = (q_w / 32) * Q8_1_BLOCK_BYTES;

        sessions[0].launch_embed(true, 0, b, shared.tokens_dev.ptr())?;

        // 2) Transformer layers: batched projections + batched KV-append & Split-K attention.
        for layer in 0..n_gpu_layers {
            let lw = &shared.layers[layer];

            if b >= 10 {
                sessions[0].launch_rmsnorm_f32(&shared.x_buf, &lw.attn_norm, &shared.h_buf, b)?;
            } else {
                let need_f32_attn = matches!(lw.attn_q.ty, GgmlType::F16 | GgmlType::F32)
                    || matches!(lw.attn_k.ty, GgmlType::F16 | GgmlType::F32)
                    || matches!(lw.attn_v.ty, GgmlType::F16 | GgmlType::F32);
                sessions[0].launch_rmsnorm_q8_1(
                    &shared.x_buf,
                    &lw.attn_norm,
                    &shared.h_buf,
                    b,
                    need_f32_attn,
                )?;
            }
            if b <= 9 && lw.attn_q.ty == GgmlType::Q4_K && lw.attn_k.ty == GgmlType::Q4_K {
                if matches!(lw.attn_v.ty, GgmlType::Q4_K | GgmlType::Q6_K) {
                    sessions[0].launch_mmq_small_q4_k_multi(
                        &lw.attn_q,
                        &shared.q_buf,
                        &lw.attn_k,
                        &shared.k_buf,
                        Some((&lw.attn_v, &shared.v_buf)),
                        b,
                    )?;
                } else {
                    sessions[0].launch_mmq_small_q4_k_multi(
                        &lw.attn_q,
                        &shared.q_buf,
                        &lw.attn_k,
                        &shared.k_buf,
                        None,
                        b,
                    )?;
                    sessions[0].launch_linear(
                        &lw.attn_v,
                        &shared.h_buf,
                        &shared.v_buf,
                        b,
                        false,
                    )?;
                }
            } else {
                sessions[0].launch_linear_with_f16(
                    &lw.attn_q,
                    &shared.h_buf,
                    &shared.q_buf,
                    b,
                    false,
                    false,
                )?;
                sessions[0].launch_linear_with_f16(
                    &lw.attn_k,
                    &shared.h_buf,
                    &shared.k_buf,
                    b,
                    false,
                    true,
                )?;
                sessions[0].launch_linear_with_f16(
                    &lw.attn_v,
                    &shared.h_buf,
                    &shared.v_buf,
                    b,
                    false,
                    true,
                )?;
            }

            // Batched QK-norm + RoPE + KV-append (1 launch for all B slots).
            {
                let mut q_p = shared.q_buf.ptr();
                let mut k_p = shared.k_buf.ptr();
                let mut v_p = shared.v_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut descs_p = shared.batch_slot_meta.ptr();
                let mut layer_u = layer as u32;
                let mut nh_u = cfg.n_heads as u32;
                let mut nkvh_u = cfg.n_kv_heads as u32;
                let mut hd_u = cfg.head_dim as u32;
                let mut rdim_u = cfg.rope_dim as u32;
                let mut ilv_u = ilv_flag;
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut b_u = b as u32;
                let mut theta = cfg.rope_theta;
                let mut eps = cfg.rms_eps;
                let mut inv_freq_p = shared.rope_inv_freq.ptr();
                let mut params: [*mut c_void; 18] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut descs_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut rdim_u as *mut _ as *mut c_void,
                    &mut ilv_u as *mut _ as *mut c_void,
                    &mut has_qkn as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freq_p as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_qk_norm_rope_kv_append_batched`.
                unsafe {
                    launch_kernel(
                        &shared.stream,
                        shared.mods.qk_norm_rope_kv_append_batched,
                        (
                            ((cfg.n_heads + cfg.n_kv_heads) as u32).div_ceil(4).max(1),
                            b as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append_batched",
                    )?;
                }
            }

            if is_kvbits {
                let kbl = &shared.kvbits_layers[layer];
                let s_words = (shared.kvbits_rank / 32).div_ceil(2).max(1) as u32;
                for (slot_i, sess) in sessions.iter().enumerate() {
                    let mut k_p = shared.k_buf.ptr() + (slot_i * kv_w * 4) as u64;
                    let mut v_p = shared.v_buf.ptr() + (slot_i * kv_w * 4) as u64;
                    let mut e_p = kbl.e_kv.ptr();
                    let mut kc_p = sess.kv.k_buf.ptr();
                    let mut vc_p = sess.kv.v_buf.ptr();
                    let mut ks_p = sess.kv.k_scales.ptr();
                    let mut vs_p = sess.kv.v_scales.ptr();
                    let mut meta_p = sess.graph_meta_dev.ptr();
                    let mut sp_u = positions[slot_i] as u32;
                    let mut up_u = 0u32;
                    let mut b_u = 1u32;
                    let mut kw_u = kv_w as u32;
                    let mut r_u = shared.kvbits_rank as u32;
                    let mut layer_u = layer as u32;
                    let mut n_ctx_u = sess.kv.n_ctx as u32;
                    let mut enc_params: [*mut c_void; 15] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut e_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut ks_p as *mut _ as *mut c_void,
                        &mut vs_p as *mut _ as *mut c_void,
                        &mut meta_p as *mut _ as *mut c_void,
                        &mut sp_u as *mut _ as *mut c_void,
                        &mut up_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut kw_u as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut layer_u as *mut _ as *mut c_void,
                        &mut n_ctx_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: Args match `acme_kvbits_encode`.
                    unsafe {
                        launch_kernel(
                            &shared.stream,
                            shared.mods.kvbits_encode,
                            (1, 2, s_words),
                            (32, 8, 1),
                            &mut enc_params,
                            "acme_kvbits_encode",
                        )?;
                    }
                }
            }

            // Per-slot attention decode targeting each slot's independent KV cache.
            let write_q8 = b <= 9
                && !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
                && cfg.head_dim.is_multiple_of(32);
            let mut attn_emitted_q8 = false;
            if is_kvbits {
                let kbl = &shared.kvbits_layers[layer];
                attn_emitted_q8 = write_q8;
                for (slot_i, sess) in sessions.iter().enumerate() {
                    let mut q_p = shared.q_buf.ptr() + (slot_i * q_w * 4) as u64;
                    let mut dkt_p = kbl.d_k_t.ptr();
                    let mut kc_p = sess.kv.k_buf.ptr();
                    let mut vc_p = sess.kv.v_buf.ptr();
                    let mut ks_p = sess.kv.k_scales.ptr();
                    let mut vs_p = sess.kv.v_scales.ptr();
                    let mut sm_p = shared.fa_split_meta.ptr();
                    let mut so_p = shared.fa_split_out.ptr();
                    let mut meta_p = sess.graph_meta_dev.ptr();
                    let mut sp_u = positions[slot_i] as u32;
                    let mut up_u = 0u32;
                    let mut layer_u = layer as u32;
                    let mut n_ctx_u = sess.kv.n_ctx as u32;
                    let mut nh_u = cfg.n_heads as u32;
                    let mut nkvh_u = cfg.n_kv_heads as u32;
                    let mut hd_u = cfg.head_dim as u32;
                    let mut r_u = shared.kvbits_rank as u32;
                    let mut sc_u = FA_MAX_SPLITS as u32;
                    let mut sc = scale;
                    let mut p1: [*mut c_void; 19] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut dkt_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut ks_p as *mut _ as *mut c_void,
                        &mut vs_p as *mut _ as *mut c_void,
                        &mut sm_p as *mut _ as *mut c_void,
                        &mut so_p as *mut _ as *mut c_void,
                        &mut meta_p as *mut _ as *mut c_void,
                        &mut sp_u as *mut _ as *mut c_void,
                        &mut up_u as *mut _ as *mut c_void,
                        &mut layer_u as *mut _ as *mut c_void,
                        &mut n_ctx_u as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut nkvh_u as *mut _ as *mut c_void,
                        &mut hd_u as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut sc_u as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    // SAFETY: Args match `acme_kvbits_attn_decode_part`.
                    unsafe {
                        launch_kernel(
                            &shared.stream,
                            shared.mods.kvbits_attn_decode_part,
                            (cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, 1),
                            (32, 4, 1),
                            &mut p1,
                            "acme_kvbits_attn_decode_part",
                        )?;
                    }
                    let mut q8_p = shared.q8_buf.ptr() + (slot_i * q8_row_bytes) as u64;
                    let mut dvt_p = kbl.d_v_t.ptr();
                    let mut out_p = shared.attn_buf.ptr() + (slot_i * q_w * 4) as u64;
                    let mut wq_u = u32::from(write_q8);
                    let mut p2: [*mut c_void; 11] = [
                        &mut q8_p as *mut _ as *mut c_void,
                        &mut dvt_p as *mut _ as *mut c_void,
                        &mut sm_p as *mut _ as *mut c_void,
                        &mut so_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut nkvh_u as *mut _ as *mut c_void,
                        &mut hd_u as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut sc_u as *mut _ as *mut c_void,
                        &mut wq_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: Args match `acme_kvbits_attn_decode_reduce`.
                    unsafe {
                        launch_kernel(
                            &shared.stream,
                            shared.mods.kvbits_attn_decode_reduce,
                            (cfg.n_heads as u32, 1, 1),
                            (32, 1, 1),
                            &mut p2,
                            "acme_kvbits_attn_decode_reduce",
                        )?;
                    }
                }
            } else if splitk_enabled {
                attn_emitted_q8 = write_q8;
                let mut q_p = shared.q_buf.ptr();
                let mut descs_p = shared.batch_slot_meta.ptr();
                let mut sm_p = shared.fa_split_meta.ptr();
                let mut so_p = shared.fa_split_out.ptr();
                let mut layer_u = layer as u32;
                let mut nh_u = cfg.n_heads as u32;
                let mut nkvh_u = cfg.n_kv_heads as u32;
                let mut hd_u = cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut sc_u = FA_MAX_SPLITS as u32;
                let mut b_u = b as u32;
                let mut sc = scale;
                let mut p1: [*mut c_void; 12] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut descs_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_flash_attn_decode_splitk_part_batched`.
                unsafe {
                    launch_kernel(
                        &shared.stream,
                        shared.mods.flash_attn_decode_splitk_part_batched,
                        (cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, b as u32),
                        (32, 4, 1),
                        &mut p1,
                        "acme_flash_attn_decode_splitk_part_batched",
                    )?;
                }
                let mut out_p = shared.attn_buf.ptr();
                let mut q8_p = shared.q8_buf.ptr();
                let mut wq_u = u32::from(write_q8);
                let mut p2: [*mut c_void; 9] = [
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut q8_p as *mut _ as *mut c_void,
                    &mut wq_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_flash_attn_decode_splitk_reduce_batched`.
                unsafe {
                    launch_kernel(
                        &shared.stream,
                        shared.mods.flash_attn_decode_splitk_reduce_batched,
                        ((cfg.n_heads as u32).div_ceil(4).max(1), b as u32, 1),
                        (32, 4, 1),
                        &mut p2,
                        "acme_flash_attn_decode_splitk_reduce_batched",
                    )?;
                }
            } else {
                for (slot_i, sess) in sessions.iter().enumerate() {
                    let mut q_p = shared.q_buf.ptr() + (slot_i * q_w * 4) as u64;
                    let mut kc_p = sess.kv.k_buf.ptr();
                    let mut vc_p = sess.kv.v_buf.ptr();
                    let mut ks_p = sess.kv.k_scales.ptr();
                    let mut vs_p = sess.kv.v_scales.ptr();
                    let mut out_p = shared.attn_buf.ptr() + (slot_i * q_w * 4) as u64;
                    let mut meta_p = sess.graph_meta_dev.ptr();
                    let mut sp_u = positions[slot_i] as u32;
                    let mut up_u = 0u32;
                    let mut layer_u = layer as u32;
                    let mut n_ctx_u = sess.kv.n_ctx as u32;
                    let mut nh_u = cfg.n_heads as u32;
                    let mut nkvh_u = cfg.n_kv_heads as u32;
                    let mut hd_u = cfg.head_dim as u32;
                    let mut kv_ty_u = kv_ty;
                    let mut grp_u = sess.kv.q8_group_size as u32;
                    let mut sc = scale;
                    let mut params: [*mut c_void; 17] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut ks_p as *mut _ as *mut c_void,
                        &mut vs_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut meta_p as *mut _ as *mut c_void,
                        &mut sp_u as *mut _ as *mut c_void,
                        &mut up_u as *mut _ as *mut c_void,
                        &mut layer_u as *mut _ as *mut c_void,
                        &mut n_ctx_u as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut nkvh_u as *mut _ as *mut c_void,
                        &mut hd_u as *mut _ as *mut c_void,
                        &mut kv_ty_u as *mut _ as *mut c_void,
                        &mut grp_u as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    // SAFETY: Args match `acme_flash_attn_decode`.
                    unsafe {
                        launch_kernel(
                            &shared.stream,
                            shared.mods.flash_attn_decode,
                            (cfg.n_heads as u32, 1, 1),
                            (32, 1, 1),
                            &mut params,
                            "acme_flash_attn_decode",
                        )?;
                    }
                }
            }

            if !attn_emitted_q8
                && b <= 9
                && !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
            {
                sessions[0].launch_quantize_q8_1(&shared.attn_buf, b * q_w)?;
            }
            sessions[0].launch_linear_with_f16(
                &lw.attn_out,
                &shared.attn_buf,
                &shared.x_buf,
                b,
                true,
                false,
            )?;

            // Batched FFN: single weight read across all B tokens.
            if b >= 10 {
                sessions[0].launch_rmsnorm_f32(&shared.x_buf, &lw.ffn_norm, &shared.h_buf, b)?;
                sessions[0].launch_linear_with_f16(
                    &lw.ffn_gate,
                    &shared.h_buf,
                    &shared.gate_buf,
                    b,
                    false,
                    false,
                )?;
                sessions[0].launch_linear_with_f16(
                    &lw.ffn_up,
                    &shared.h_buf,
                    &shared.up_buf,
                    b,
                    false,
                    true,
                )?;
                sessions[0].launch_swiglu(b, true, false)?;
                sessions[0].launch_linear(&lw.ffn_down, &shared.act_buf, &shared.x_buf, b, true)?;
            } else {
                let need_f32_ffn = matches!(lw.ffn_gate.ty, GgmlType::F16 | GgmlType::F32)
                    || matches!(lw.ffn_up.ty, GgmlType::F16 | GgmlType::F32);
                sessions[0].launch_rmsnorm_q8_1(
                    &shared.x_buf,
                    &lw.ffn_norm,
                    &shared.h_buf,
                    b,
                    need_f32_ffn,
                )?;
                if lw.ffn_gate.ty == GgmlType::Q4_K && lw.ffn_up.ty == GgmlType::Q4_K {
                    sessions[0].launch_mmq_small_q4_k_multi(
                        &lw.ffn_gate,
                        &shared.gate_buf,
                        &lw.ffn_up,
                        &shared.up_buf,
                        None,
                        b,
                    )?;
                } else {
                    sessions[0].launch_linear_with_f16(
                        &lw.ffn_gate,
                        &shared.h_buf,
                        &shared.gate_buf,
                        b,
                        false,
                        false,
                    )?;
                    sessions[0].launch_linear_with_f16(
                        &lw.ffn_up,
                        &shared.h_buf,
                        &shared.up_buf,
                        b,
                        false,
                        true,
                    )?;
                }
                let down_f32 = matches!(lw.ffn_down.ty, GgmlType::F16 | GgmlType::F32);
                sessions[0].launch_swiglu(b, down_f32, !down_f32)?;
                sessions[0].launch_linear(&lw.ffn_down, &shared.act_buf, &shared.x_buf, b, true)?;
            }
        }

        // 3) Batched lm_head (+ optional GPU batched argmax) for all B tokens.
        sessions[0].launch_lm_head(b, LmHeadMode::AllTokens)?;
        if with_argmax {
            sessions[0].launch_batch_argmax(b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batched_decode_core(
        sessions: &mut [&mut CudaSession],
        shared: &Arc<CudaShared>,
        tokens: &[u32],
        positions: &[usize],
        kv_type: KvType,
        n_gpu_layers: usize,
        cfg: &ModelConfig,
        with_argmax: bool,
    ) -> Result<()> {
        let b = sessions.len();
        let kv_ty = kv_type_code(kv_type)?;
        let is_kvbits = kv_type == KvType::KvBits;
        let splitk_enabled = sessions[0].splitk_enabled;
        let ilv_flag = u32::from(sessions[0].rope_layout == RopeLayout::Interleaved);

        // Upload tokens & per-slot KV descriptors OUTSIDE CUDA Graph capture (once per step).
        u32_slice_to_bytes(tokens, &mut sessions[0].tok_bytes);
        shared
            .tokens_dev
            .upload_bytes(&shared.stream, 0, &sessions[0].tok_bytes)?;
        let mut meta = std::mem::take(&mut sessions[0].slot_meta_bytes);
        meta.clear();
        for (slot_i, sess) in sessions.iter().enumerate() {
            meta.extend_from_slice(&sess.kv.k_buf.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.v_buf.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.k_scales.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.v_scales.ptr().to_le_bytes());
            meta.extend_from_slice(&(positions[slot_i] as u32).to_le_bytes());
            meta.extend_from_slice(&(sess.kv.n_ctx as u32).to_le_bytes());
            meta.extend_from_slice(&(sess.kv.q8_group_size as u32).to_le_bytes());
            meta.extend_from_slice(&0u32.to_le_bytes());
        }
        let upload_res = shared
            .batch_slot_meta
            .upload_bytes(&shared.stream, 0, &meta);
        sessions[0].slot_meta_bytes = meta;
        upload_res?;

        let use_graph =
            sessions[0].graphs_enabled && (2..=9).contains(&b) && !is_kvbits && splitk_enabled;
        if use_graph {
            let key = (b, kv_ty, with_argmax);
            let mut graphs = shared
                .batched_graphs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let std::collections::hash_map::Entry::Vacant(e) = graphs.entry(key) {
                shared.stream.begin_capture()?;
                let cap_res = Self::launch_batched_decode_kernels(
                    sessions,
                    shared,
                    positions,
                    kv_ty,
                    is_kvbits,
                    splitk_enabled,
                    ilv_flag,
                    n_gpu_layers,
                    cfg,
                    with_argmax,
                );
                if let Err(err) = cap_res {
                    shared.stream.abort_capture();
                    return Err(err);
                }
                let exec = shared.stream.end_capture_instantiate()?;
                e.insert(exec);
            }
            if let Some(exec) = graphs.get(&key) {
                shared.stream.launch_graph(exec)?;
            }
            Ok(())
        } else {
            Self::launch_batched_decode_kernels(
                sessions,
                shared,
                positions,
                kv_ty,
                is_kvbits,
                splitk_enabled,
                ilv_flag,
                n_gpu_layers,
                cfg,
                with_argmax,
            )
        }
    }

    /// Executes a true batched GPU decode step for `B = 2..=16` cloned CUDA sessions
    /// that share the same `Arc<CudaShared>` weights: every linear projection (`Q/K/V`,
    /// `attn_out`, `gate/up/down`, `lm_head`) reads model weights **once** for all `B`
    /// tokens, while QK-norm/RoPE/KV-append and Flash-Decoding target each slot's own
    /// `CudaKvCache` and independent `positions[slot_i]`.
    ///
    /// Returns `Ok(false)` when preconditions are not met so callers can fall back to
    /// sequential `step_token_gpu`.
    pub fn batch_step_tokens_gpu(
        sessions: &mut [&mut CudaSession],
        tokens: &[u32],
        positions: &[usize],
        out_logits: &mut [&mut [f32]],
    ) -> Result<bool> {
        let b = sessions.len();
        if b != tokens.len() || b != positions.len() || b != out_logits.len() {
            return Err(AppError::InvalidInput(
                "CudaSession::batch_step_tokens_gpu: kích thước batch không khớp".into(),
            ));
        }
        if !(2..=MAX_VERIFY_BATCH).contains(&b) {
            return Ok(false);
        }
        let kv_type = sessions[0].kv.kv_type;
        let n_gpu_layers = sessions[0].n_gpu_layers;
        let cfg = sessions[0].cfg.clone();
        if !sessions[0].has_output_head || n_gpu_layers != cfg.n_layers {
            return Ok(false);
        }
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
            {
                return Ok(false);
            }
        }

        let shared = Arc::clone(&sessions[0].shared);
        let _guard = shared.exec_mu.lock().unwrap_or_else(|e| e.into_inner());
        Self::run_batched_decode_core(
            sessions,
            &shared,
            tokens,
            positions,
            kv_type,
            n_gpu_layers,
            &cfg,
            false,
        )?;

        let vocab = cfg.vocab;
        let n_bytes = b * vocab * 4;
        sessions[0].host_bytes.resize(n_bytes, 0);
        shared
            .logits_buf
            .download_bytes(&shared.stream, 0, &mut sessions[0].host_bytes)?;
        shared.stream.sync()?;

        let row_bytes = vocab * 4;
        for (slot_i, out_row) in out_logits.iter_mut().enumerate() {
            let start = slot_i * row_bytes;
            bytes_to_f32_slice(&sessions[0].host_bytes[start..start + row_bytes], out_row)?;
            sessions[slot_i].kv.kv_len = positions[slot_i] + 1;
        }
        Ok(true)
    }

    /// Greedy batched GPU decode for `B = 2..=16` cloned CUDA sessions: executes the
    /// exact same shared-weight forward pass as `batch_step_tokens_gpu`, then runs
    /// `acme_batch_argmax` on GPU and downloads **only `B × 4` bytes** instead of
    /// `B × vocab × 4` bytes of logits.
    pub fn batch_step_tokens_gpu_argmax(
        sessions: &mut [&mut CudaSession],
        tokens: &[u32],
        positions: &[usize],
        out_argmax: &mut [u32],
    ) -> Result<bool> {
        let b = sessions.len();
        if b != tokens.len() || b != positions.len() || b != out_argmax.len() {
            return Err(AppError::InvalidInput(
                "CudaSession::batch_step_tokens_gpu_argmax: kích thước batch không khớp".into(),
            ));
        }
        if !(2..=MAX_VERIFY_BATCH).contains(&b) {
            return Ok(false);
        }
        let kv_type = sessions[0].kv.kv_type;
        let n_gpu_layers = sessions[0].n_gpu_layers;
        let cfg = sessions[0].cfg.clone();
        if !sessions[0].has_output_head || n_gpu_layers != cfg.n_layers {
            return Ok(false);
        }
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
            {
                return Ok(false);
            }
        }

        let shared = Arc::clone(&sessions[0].shared);
        let _guard = shared.exec_mu.lock().unwrap_or_else(|e| e.into_inner());
        Self::run_batched_decode_core(
            sessions,
            &shared,
            tokens,
            positions,
            kv_type,
            n_gpu_layers,
            &cfg,
            true,
        )?;
        sessions[0].download_batch_argmax(b, out_argmax)?;

        for (slot_i, &pos) in positions.iter().enumerate() {
            sessions[slot_i].kv.kv_len = pos + 1;
        }
        Ok(true)
    }

    /// Pre-captures and instantiates Batched CUDA Graphs for `B = 2..=sessions.len().min(9)`
    /// (both greedy `with_argmax = true` and logits `with_argmax = false`) without executing
    /// any kernel on GPU, leaving every slot's KV cache and `kv_len == 0` untouched.
    pub fn warm_batched_graphs(sessions: &mut [&mut CudaSession]) -> Result<usize> {
        let max_b = sessions.len().min(9);
        if max_b < 2 {
            return Ok(0);
        }
        let kv_type = sessions[0].kv.kv_type;
        let n_gpu_layers = sessions[0].n_gpu_layers;
        let cfg = sessions[0].cfg.clone();
        if !sessions[0].graphs_enabled
            || !sessions[0].splitk_enabled
            || !sessions[0].has_output_head
            || n_gpu_layers != cfg.n_layers
            || kv_type == KvType::KvBits
        {
            return Ok(0);
        }
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
            {
                return Ok(0);
            }
        }
        let kv_ty = kv_type_code(kv_type)?;
        let ilv_flag = u32::from(sessions[0].rope_layout == RopeLayout::Interleaved);
        let shared = Arc::clone(&sessions[0].shared);
        let _guard = shared.exec_mu.lock().unwrap_or_else(|e| e.into_inner());

        let dummy_tokens = vec![0u32; max_b];
        let dummy_pos = vec![0usize; max_b];
        u32_slice_to_bytes(&dummy_tokens, &mut sessions[0].tok_bytes);
        shared
            .tokens_dev
            .upload_bytes(&shared.stream, 0, &sessions[0].tok_bytes)?;
        let mut meta = std::mem::take(&mut sessions[0].slot_meta_bytes);
        meta.clear();
        for (slot_i, sess) in sessions.iter().take(max_b).enumerate() {
            meta.extend_from_slice(&sess.kv.k_buf.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.v_buf.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.k_scales.ptr().to_le_bytes());
            meta.extend_from_slice(&sess.kv.v_scales.ptr().to_le_bytes());
            meta.extend_from_slice(&(dummy_pos[slot_i] as u32).to_le_bytes());
            meta.extend_from_slice(&(sess.kv.n_ctx as u32).to_le_bytes());
            meta.extend_from_slice(&(sess.kv.q8_group_size as u32).to_le_bytes());
            meta.extend_from_slice(&0u32.to_le_bytes());
        }
        let upload_res = shared
            .batch_slot_meta
            .upload_bytes(&shared.stream, 0, &meta);
        sessions[0].slot_meta_bytes = meta;
        upload_res?;

        let mut warmed = 0usize;
        let mut graphs = shared
            .batched_graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for b in 2..=max_b {
            for with_argmax in [true, false] {
                let key = (b, kv_ty, with_argmax);
                if let std::collections::hash_map::Entry::Vacant(e) = graphs.entry(key) {
                    shared.stream.begin_capture()?;
                    let cap_res = Self::launch_batched_decode_kernels(
                        &sessions[..b],
                        &shared,
                        &dummy_pos[..b],
                        kv_ty,
                        false,
                        true,
                        ilv_flag,
                        n_gpu_layers,
                        &cfg,
                        with_argmax,
                    );
                    if let Err(err) = cap_res {
                        shared.stream.abort_capture();
                        return Err(err);
                    }
                    let exec = shared.stream.end_capture_instantiate()?;
                    e.insert(exec);
                    warmed += 1;
                }
            }
        }
        Ok(warmed)
    }
}
