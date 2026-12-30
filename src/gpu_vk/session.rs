//! Phiên thực thi suy luận 1-submit 0-alloc trên Native Vulkan 1.3 (`VkSession`) (`docs/B-v7-spec.md §4.3`).

use std::sync::Arc;

use ash::vk;

use crate::eagle3::{Eagle3Weights, EagleGpuFeatSource, EagleGpuQuant, EagleGpuStepOut};
use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::{
    bytes_to_f32_slice, f32_slice_to_bytes, u32_slice_to_bytes, GPU_ARGMAX_MAX_VOCAB,
    GPU_ARGMAX_MAX_WGS, GPU_TOPK_MAX, Q8_1_BLOCK_BYTES, Q8_1_BLOCK_WORDS,
};
use crate::gpu_vk::buffer::{upload_f32_vector, VkFfnUpWeights, VkMatrix, VkModel, VkQkvWeights};
use crate::gpu_vk::device::VkContext;
use crate::gpu_vk::eagle::VkEagleDraft;
use crate::gpu_vk::kv_cache::VkKvCache;
use crate::gpu_vk::memory::{MemoryPoolKind, VkAllocatedBuffer, VkArenaAllocator};
use crate::gpu_vk::pipelines::{VkPipelines, VK_DESC_BINDINGS};
use crate::kv_cache::{KvCache, KvMode, KvType};
use crate::kvbits::KvBitsWeights;
use crate::model::{Model, ModelConfig};
use crate::ops::RopeLayout;

const F32_BYTES: usize = std::mem::size_of::<f32>();
const U32_BYTES: usize = std::mem::size_of::<u32>();
const CAND_ENTRY_BYTES: usize = 2 * std::mem::size_of::<u32>();
const FA_MAX_SPLITS: usize = 8;
const Q8_GROUP_ELEMS: usize = 32;
pub const VK_MAX_VERIFY_BATCH: usize = 16;
const VK_SMALL_DP4A_MAX_BATCH: usize = 9;

struct VkVerifyBuffers {
    max_batch: usize,
    logits_buf: VkAllocatedBuffer,
    logits_staging: Option<VkAllocatedBuffer>,
    argmax_out_buf: Option<VkAllocatedBuffer>,
    argmax_staging: Option<VkAllocatedBuffer>,
    desc_pool: vk::DescriptorPool,
    sets_output: Vec<DualMatSet>,
    sets_argmax: Vec<vk::DescriptorSet>,
}

struct VkEagleTapBuffers {
    max_batch: usize,
    last_batch: usize,
    feat_buf: VkAllocatedBuffer,
}

#[derive(Clone, Copy)]
struct DualMatSet {
    f32_set: vk::DescriptorSet,
    dp4a_set: vk::DescriptorSet,
}

enum VkQkvSets {
    FusedQkv(Vec<DualMatSet>),
    FusedQkSplitV {
        qk: Vec<DualMatSet>,
        v: Vec<DualMatSet>,
    },
    Split {
        q: Vec<DualMatSet>,
        k: Vec<DualMatSet>,
        v: Vec<DualMatSet>,
    },
}

enum VkFfnUpSets {
    Fused(Vec<DualMatSet>),
    Split {
        gate: Vec<DualMatSet>,
        up: Vec<DualMatSet>,
    },
}

struct VkKvBitsLayerBufs {
    e_kv: VkAllocatedBuffer,
    d_k_t: VkAllocatedBuffer,
    d_v_t: VkAllocatedBuffer,
}

fn upload_f16x2_vector(arena: &Arc<VkArenaAllocator>, data: &[f32]) -> Result<VkAllocatedBuffer> {
    let n_words = data.len().div_ceil(2).max(1);
    let mut bytes = Vec::with_capacity(n_words * U32_BYTES);
    for pair in data.chunks(2) {
        let lo = half::f16::from_f32(pair[0]).to_bits() as u32;
        let hi = if pair.len() > 1 {
            half::f16::from_f32(pair[1]).to_bits() as u32
        } else {
            0u32
        };
        bytes.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
    }
    arena.create_storage_from_bytes(&bytes, vk::BufferUsageFlags::TRANSFER_DST)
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

struct VkLayerSets {
    attn_norm_f32: vk::DescriptorSet,
    attn_norm_q8_1: vk::DescriptorSet,
    qkv: VkQkvSets,
    qk_norm_rope: vk::DescriptorSet,
    kv_append: vk::DescriptorSet,
    kvbits_encode: Option<vk::DescriptorSet>,
    flash_attn: vk::DescriptorSet,
    flash_attn_kvbits: Option<vk::DescriptorSet>,
    flash_attn_kvbits_reduce: Option<vk::DescriptorSet>,
    flash_attn_kvbits_prefill: Option<vk::DescriptorSet>,
    quantize_attn_out: vk::DescriptorSet,
    attn_out: Vec<DualMatSet>,
    ffn_norm_f32: vk::DescriptorSet,
    ffn_norm_q8_1: vk::DescriptorSet,
    ffn_gate_up: VkFfnUpSets,
    swiglu_f32: vk::DescriptorSet,
    swiglu_q8_1: vk::DescriptorSet,
    ffn_down: Vec<DualMatSet>,
    ffn_res: vk::DescriptorSet,
}

enum VkForwardInput<'a> {
    Embd(&'a [f32]),
    Tokens(&'a [u32]),
}

enum VkForwardCopy<'a> {
    None,
    FullLogits(&'a mut [f32]),
    BatchLogits(&'a mut [f32]),
    BatchArgmax(&'a mut [u32]),
    TopK {
        k: usize,
        mask: Option<&'a [u64]>,
        out_cands: &'a mut Vec<(u32, f32)>,
    },
}

/// Phiên thực thi suy luận 1-submit 0-alloc trên Native Vulkan 1.3.
pub struct VkSession {
    pub ctx: Arc<VkContext>,
    pub arena: Arc<VkArenaAllocator>,
    pub pipelines: VkPipelines,
    pub model: VkModel,
    pub kv: VkKvCache,

    tok_ids_buf: VkAllocatedBuffer,
    x_buf: VkAllocatedBuffer,
    h_buf: VkAllocatedBuffer,
    q8_1_buf: VkAllocatedBuffer,
    q_buf: VkAllocatedBuffer,
    k_buf: VkAllocatedBuffer,
    v_buf: VkAllocatedBuffer,
    attn_out_buf: VkAllocatedBuffer,
    attn_proj_buf: VkAllocatedBuffer,
    gate_buf: VkAllocatedBuffer,
    gate_split_buf: Option<VkAllocatedBuffer>,
    up_buf: VkAllocatedBuffer,
    ffn_out_buf: VkAllocatedBuffer,
    fa_split_meta_buf: VkAllocatedBuffer,
    fa_split_out_buf: VkAllocatedBuffer,
    logits_buf: VkAllocatedBuffer,
    cand_stage_buf: VkAllocatedBuffer,
    cand_out_buf: VkAllocatedBuffer,
    grammar_mask_buf: VkAllocatedBuffer,
    dummy_buf: VkAllocatedBuffer,

    tok_ids_staging: Option<VkAllocatedBuffer>,
    x_staging: Option<VkAllocatedBuffer>,
    logits_staging: Option<VkAllocatedBuffer>,
    cand_staging: Option<VkAllocatedBuffer>,
    grammar_mask_staging: Option<VkAllocatedBuffer>,
    hidden_staging: Option<VkAllocatedBuffer>,

    desc_pool: vk::DescriptorPool,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,

    layer_sets: Vec<VkLayerSets>,
    set_embed: Option<vk::DescriptorSet>,
    set_fa_splitk: vk::DescriptorSet,
    set_fa_splitk_reduce: vk::DescriptorSet,
    set_out_norm_f32: vk::DescriptorSet,
    set_out_norm_q8_1: vk::DescriptorSet,
    sets_output: Vec<DualMatSet>,
    set_argmax: vk::DescriptorSet,
    set_kv_shift: Option<vk::DescriptorSet>,

    staging_host_bytes: Vec<u8>,
    mask_upload_bytes: Vec<u8>,
    cfg: ModelConfig,
    max_batch: usize,
    rope_layout: RopeLayout,
    kvbits_layer_bufs: Vec<VkKvBitsLayerBufs>,
    kvbits_rank: usize,
    baseline_allocs: usize,
    verify_bufs: Option<VkVerifyBuffers>,
    eagle_tap_bufs: Option<VkEagleTapBuffers>,
    eagle_draft: Option<VkEagleDraft>,
}

impl Drop for VkSession {
    fn drop(&mut self) {
        // SAFETY: đồng bộ toàn bộ lệnh hàng đợi Vulkan trước khi huỷ fence, pool, và buffer/arena.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            if let Some(ref mut ed) = self.eagle_draft {
                ed.destroy(&self.ctx.device);
            }
            if let Some(ref vb) = self.verify_bufs {
                if vb.desc_pool != vk::DescriptorPool::null() {
                    self.ctx.device.destroy_descriptor_pool(vb.desc_pool, None);
                }
            }
            if self.fence != vk::Fence::null() {
                self.ctx.device.destroy_fence(self.fence, None);
            }
            if self.cmd_pool != vk::CommandPool::null() {
                self.ctx.device.destroy_command_pool(self.cmd_pool, None);
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                self.ctx
                    .device
                    .destroy_descriptor_pool(self.desc_pool, None);
            }
        }
    }
}

impl VkSession {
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
        adapter_filter: Option<&str>,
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
            adapter_filter,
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
        adapter_filter: Option<&str>,
        kvbits: Option<&KvBitsWeights>,
    ) -> Result<Self> {
        let cfg = &model.cfg;
        if cfg.head_dim > 256 {
            return Err(AppError::Gpu(format!(
                "VkSession hiện hỗ trợ head_dim <= 256 (nhận {})",
                cfg.head_dim
            )));
        }
        let max_batch = max_batch.max(1);
        let ctx = Arc::new(VkContext::new(adapter_filter)?);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipelines = VkPipelines::new(Arc::clone(&ctx))?;
        let vk_model = VkModel::upload(
            &arena,
            model,
            n_gpu_layers,
            upload_output,
            ctx.caps.max_storage_buffer_range,
        )?;
        let n_gpu = vk_model.layers.len().max(1);
        let kvbits_rank = kvbits.map_or(0, |k| k.rank);
        let mut kvbits_layer_bufs = Vec::new();
        if let Some(kb) = kvbits {
            if kb.layers.len() < vk_model.layers.len() {
                return Err(AppError::InvalidInput(
                    "KvBitsWeights không đủ số layer cho GPU".into(),
                ));
            }
            for kb_l in kb.layers.iter().take(vk_model.layers.len()) {
                let mut e_cat = Vec::with_capacity(kb_l.e_k.len() + kb_l.e_v.len());
                e_cat.extend_from_slice(&kb_l.e_k);
                e_cat.extend_from_slice(&kb_l.e_v);
                let dk_t = transpose_kvbits_dec(&kb_l.d_k, cfg.n_kv_heads, cfg.head_dim, kb.rank);
                let dv_t = transpose_kvbits_dec(&kb_l.d_v, cfg.n_kv_heads, cfg.head_dim, kb.rank);
                kvbits_layer_bufs.push(VkKvBitsLayerBufs {
                    e_kv: upload_f16x2_vector(&arena, &e_cat)?,
                    d_k_t: upload_f16x2_vector(&arena, &dk_t)?,
                    d_v_t: upload_f16x2_vector(&arena, &dv_t)?,
                });
            }
        }
        let kv = VkKvCache::new_with_kvbits(
            &arena,
            cfg,
            n_gpu,
            max_ctx,
            kv_type,
            kv_mode,
            max_batch,
            kvbits_rank,
        )?;

        let d = cfg.d_model;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ff = cfg.ffn_len;
        let vocab = cfg.vocab;
        let max_dim = d.max(ff).max(qw);
        let q8_blocks_per_tok = max_dim.div_ceil(Q8_GROUP_ELEMS);

        let dev_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let alloc_dev = |bytes: usize| -> Result<VkAllocatedBuffer> {
            arena.allocate_buffer(
                (bytes.max(16).div_ceil(4) * 4) as u64,
                dev_rw,
                MemoryPoolKind::DeviceLocal,
            )
        };

        let tok_ids_buf = arena.allocate_buffer(
            (max_batch * U32_BYTES).max(16) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPoolKind::UmaOrStaging,
        )?;
        let x_buf = alloc_dev(max_batch * d * F32_BYTES)?;
        let h_buf = alloc_dev(max_batch * d * F32_BYTES)?;
        let q8_1_buf = alloc_dev(max_batch * q8_blocks_per_tok * Q8_1_BLOCK_BYTES)?;
        let q_buf = alloc_dev(max_batch * (qw + 2 * kvw) * F32_BYTES)?;
        let k_buf = alloc_dev(max_batch * kvw * F32_BYTES)?;
        let v_buf = alloc_dev(max_batch * kvw * F32_BYTES)?;
        let attn_out_buf = alloc_dev(max_batch * qw * F32_BYTES)?;
        let attn_proj_buf = alloc_dev(max_batch * d * F32_BYTES)?;
        let any_fused_ffn = vk_model
            .layers
            .iter()
            .any(|l| matches!(l.ffn_gate_up, VkFfnUpWeights::Fused(_)));
        let any_split_ffn = vk_model
            .layers
            .iter()
            .any(|l| matches!(l.ffn_gate_up, VkFfnUpWeights::Split { .. }));
        let gate_buf = alloc_dev(max_batch * ff * F32_BYTES)?;
        let gate_split_buf = if any_split_ffn {
            Some(alloc_dev(max_batch * ff * F32_BYTES)?)
        } else {
            None
        };
        let up_ff_mult = if any_fused_ffn { 2 } else { 1 };
        let up_buf = alloc_dev(max_batch * (ff * up_ff_mult) * F32_BYTES)?;
        let ffn_out_buf = alloc_dev(max_batch * d * F32_BYTES)?;
        let fa_split_meta_buf = alloc_dev((cfg.n_heads * FA_MAX_SPLITS * 2 * F32_BYTES).max(64))?;
        let fa_split_out_buf = alloc_dev(
            (cfg.n_heads * FA_MAX_SPLITS * cfg.head_dim.max(kvbits_rank) * F32_BYTES).max(64),
        )?;
        let logits_buf = alloc_dev(vocab * F32_BYTES)?;
        let cand_stage_buf = alloc_dev(GPU_ARGMAX_MAX_WGS * GPU_TOPK_MAX * CAND_ENTRY_BYTES)?;
        let cand_out_buf = arena.allocate_buffer(
            (GPU_TOPK_MAX * CAND_ENTRY_BYTES) as u64,
            dev_rw,
            MemoryPoolKind::UmaOrStaging,
        )?;
        let mask_buf_bytes = (vocab.div_ceil(32) * U32_BYTES).max(16);
        let grammar_mask_buf = arena.allocate_buffer(
            mask_buf_bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPoolKind::UmaOrStaging,
        )?;
        let dummy_buf = upload_f32_vector(&arena, &[0.0; 4])?;

        let stg_usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let tok_ids_staging = if tok_ids_buf.is_host_mapped() {
            None
        } else {
            Some(arena.allocate_buffer(
                (max_batch * U32_BYTES).max(16) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };
        let x_staging = if x_buf.is_host_mapped() {
            None
        } else {
            Some(arena.allocate_buffer(
                (max_batch * d * F32_BYTES) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };
        let logits_staging = if logits_buf.is_host_cached() {
            None
        } else {
            Some(arena.allocate_buffer(
                (vocab * F32_BYTES) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };
        let cand_staging = if cand_out_buf.is_host_mapped() {
            None
        } else {
            Some(arena.allocate_buffer(
                (GPU_TOPK_MAX * CAND_ENTRY_BYTES) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };
        let grammar_mask_staging = if grammar_mask_buf.is_host_mapped() {
            None
        } else {
            Some(arena.allocate_buffer(
                mask_buf_bytes as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };
        let hidden_staging = if x_buf.is_host_cached() {
            None
        } else {
            Some(arena.allocate_buffer(
                (max_batch * d * F32_BYTES) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };

        // Đếm chính xác số `VkDescriptorSet` cần cấp phát tĩnh 1 lần duy nhất.
        let mut total_sets = 10usize;
        for lw in &vk_model.layers {
            let mat_slabs = match &lw.qkv {
                VkQkvWeights::FusedQkv(m) => m.slabs.len(),
                VkQkvWeights::FusedQkSplitV { qk, v } => qk.slabs.len() + v.slabs.len(),
                VkQkvWeights::Split { q, k, v } => q.slabs.len() + k.slabs.len() + v.slabs.len(),
            } + lw.attn_out.slabs.len()
                + match &lw.ffn_gate_up {
                    VkFfnUpWeights::Fused(m) => m.slabs.len(),
                    VkFfnUpWeights::Split { gate, up } => gate.slabs.len() + up.slabs.len(),
                }
                + lw.ffn_down.slabs.len();
            total_sets += mat_slabs * 2 + 12 + if kvbits_rank > 0 { 4 } else { 0 };
        }
        if let Some(ref o) = vk_model.output {
            total_sets += o.slabs.len() * 2;
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((total_sets * VK_DESC_BINDINGS) as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(total_sets as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: tạo `VkDescriptorPool` tĩnh đủ chứa toàn bộ descriptor sets suốt vòng đời phiên.
        let desc_pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| AppError::Gpu(format!("vkCreateDescriptorPool thất bại: {e:?}")))?;

        let cmd_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.compute_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: tạo dedicated `CommandPool` cho `VkSession`.
        let cmd_pool = match unsafe { ctx.device.create_command_pool(&cmd_pool_info, None) } {
            Ok(cp) => cp,
            Err(e) => {
                // SAFETY: dọn `desc_pool` nếu tạo `cmd_pool` lỗi.
                unsafe { ctx.device.destroy_descriptor_pool(desc_pool, None) };
                return Err(AppError::Gpu(format!(
                    "vkCreateCommandPool(session) thất bại: {e:?}"
                )));
            }
        };
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: cấp phát 1 command buffer tái sử dụng nhiều lượt mà không giải phóng bộ nhớ.
        let cmd_buf = match unsafe { ctx.device.allocate_command_buffers(&cmd_alloc) } {
            Ok(v) => v[0],
            Err(e) => {
                // SAFETY: dọn tài nguyên vừa tạo khi allocation thất bại.
                unsafe {
                    ctx.device.destroy_command_pool(cmd_pool, None);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(AppError::Gpu(format!(
                    "allocate_command_buffers thất bại: {e:?}"
                )));
            }
        };
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: tạo 1 fence tái sử dụng giữa các bước decode/prefill.
        let fence = match unsafe { ctx.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: dọn pool trước khi trả lỗi.
                unsafe {
                    ctx.device.destroy_command_pool(cmd_pool, None);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(AppError::Gpu(format!("vkCreateFence thất bại: {e:?}")));
            }
        };

        let mut sess = Self {
            ctx: Arc::clone(&ctx),
            arena: Arc::clone(&arena),
            pipelines,
            model: vk_model,
            kv,
            tok_ids_buf,
            x_buf,
            h_buf,
            q8_1_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            attn_proj_buf,
            gate_buf,
            gate_split_buf,
            up_buf,
            ffn_out_buf,
            fa_split_meta_buf,
            fa_split_out_buf,
            logits_buf,
            cand_stage_buf,
            cand_out_buf,
            grammar_mask_buf,
            dummy_buf,
            tok_ids_staging,
            x_staging,
            logits_staging,
            cand_staging,
            grammar_mask_staging,
            hidden_staging,
            desc_pool,
            cmd_pool,
            cmd_buf,
            fence,
            layer_sets: Vec::with_capacity(n_gpu),
            set_embed: None,
            set_fa_splitk: vk::DescriptorSet::null(),
            set_fa_splitk_reduce: vk::DescriptorSet::null(),
            set_out_norm_f32: vk::DescriptorSet::null(),
            set_out_norm_q8_1: vk::DescriptorSet::null(),
            sets_output: Vec::new(),
            set_argmax: vk::DescriptorSet::null(),
            set_kv_shift: None,
            staging_host_bytes: Vec::with_capacity(
                (max_batch * d * F32_BYTES).max(vocab * F32_BYTES),
            ),
            mask_upload_bytes: vec![0u8; mask_buf_bytes],
            cfg: cfg.clone(),
            max_batch,
            rope_layout,
            kvbits_layer_bufs,
            kvbits_rank,
            baseline_allocs: 0,
            verify_bufs: None,
            eagle_tap_bufs: None,
            eagle_draft: None,
        };

        // Cấp phát toàn bộ descriptor sets trước khi chốt `baseline_allocs`.
        sess.populate_descriptor_sets()?;
        sess.baseline_allocs = sess.arena.alloc_count();
        Ok(sess)
    }

    fn alloc_write_set_from_pool(
        &self,
        pool: vk::DescriptorPool,
        bufs: &[&VkAllocatedBuffer],
    ) -> Result<vk::DescriptorSet> {
        let layouts = [self.pipelines.desc_set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` được cấp dư trước và `desc_set_layout` thuộc `pipelines`.
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&info) }
            .map_err(|e| AppError::Gpu(format!("allocate_descriptor_sets thất bại: {e:?}")))?[0];
        self.pipelines
            .write_descriptor_set(set, &self.dummy_buf, bufs);
        Ok(set)
    }

    fn alloc_write_set(&self, bufs: &[&VkAllocatedBuffer]) -> Result<vk::DescriptorSet> {
        self.alloc_write_set_from_pool(self.desc_pool, bufs)
    }

    fn ensure_verify_bufs(&mut self) -> Result<usize> {
        if let Some(ref vb) = self.verify_bufs {
            return Ok(vb.max_batch);
        }
        let Some(ref omat) = self.model.output else {
            return Err(AppError::Gpu(
                "VkSession thiếu output matrix cho batched verify".into(),
            ));
        };
        let v_max = VK_MAX_VERIFY_BATCH.min(self.max_batch).max(1);
        let bytes = v_max
            .checked_mul(self.cfg.vocab)
            .and_then(|n| n.checked_mul(F32_BYTES))
            .ok_or_else(|| AppError::Gpu("tràn kích thước verify_logits_buf".into()))?;
        let dev_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let logits_buf = self.arena.allocate_buffer(
            (bytes.max(16).div_ceil(4) * 4) as u64,
            dev_rw,
            MemoryPoolKind::DeviceLocal,
        )?;
        let stg_usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let logits_staging = if logits_buf.is_host_cached() {
            None
        } else {
            Some(self.arena.allocate_buffer(
                (bytes.max(16).div_ceil(4) * 4) as u64,
                stg_usage,
                MemoryPoolKind::HostStaging,
            )?)
        };

        let row_bytes = (self.cfg.vocab * F32_BYTES) as u64;
        let min_align = self.ctx.caps.min_storage_offset_align.max(1);
        let can_batch_argmax = self.supports_gpu_topk() && row_bytes.is_multiple_of(min_align);
        let (argmax_out_buf, argmax_staging) = if can_batch_argmax {
            let a_bytes = (v_max * CAND_ENTRY_BYTES).max(16).div_ceil(4) * 4;
            let a_buf =
                self.arena
                    .allocate_buffer(a_bytes as u64, dev_rw, MemoryPoolKind::DeviceLocal)?;
            let a_stg = if a_buf.is_host_cached() {
                None
            } else {
                Some(self.arena.allocate_buffer(
                    a_bytes as u64,
                    stg_usage,
                    MemoryPoolKind::HostStaging,
                )?)
            };
            (Some(a_buf), a_stg)
        } else {
            (None, None)
        };

        let n_sets = (omat.slabs.len() * 2 + if can_batch_argmax { v_max } else { 0 }).max(2);
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((n_sets * VK_DESC_BINDINGS) as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(n_sets as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: tạo `VkDescriptorPool` riêng cho batched verify, huỷ trong `Drop`.
        let desc_pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| {
                AppError::Gpu(format!("vkCreateDescriptorPool(verify) thất bại: {e:?}"))
            })?;

        let mut sets_output = Vec::with_capacity(omat.slabs.len());
        for slab in &omat.slabs {
            let f32_set = match self
                .alloc_write_set_from_pool(desc_pool, &[&slab.buffer, &self.h_buf, &logits_buf])
            {
                Ok(s) => s,
                Err(e) => {
                    // SAFETY: dọn `desc_pool` vừa tạo nếu cấp phát descriptor set lỗi.
                    unsafe { self.ctx.device.destroy_descriptor_pool(desc_pool, None) };
                    return Err(e);
                }
            };
            let dp4a_set = match self
                .alloc_write_set_from_pool(desc_pool, &[&slab.buffer, &self.q8_1_buf, &logits_buf])
            {
                Ok(s) => s,
                Err(e) => {
                    // SAFETY: dọn `desc_pool` vừa tạo nếu cấp phát descriptor set lỗi.
                    unsafe { self.ctx.device.destroy_descriptor_pool(desc_pool, None) };
                    return Err(e);
                }
            };
            sets_output.push(DualMatSet { f32_set, dp4a_set });
        }

        let mut sets_argmax = Vec::new();
        if can_batch_argmax {
            sets_argmax.reserve(v_max);
            let layouts = [self.pipelines.desc_set_layout];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&layouts);
            for r in 0..v_max {
                let set = match unsafe { self.ctx.device.allocate_descriptor_sets(&info) } {
                    Ok(v) => v[0],
                    Err(e) => {
                        // SAFETY: dọn `desc_pool` vừa tạo nếu cấp phát descriptor set lỗi.
                        unsafe { self.ctx.device.destroy_descriptor_pool(desc_pool, None) };
                        return Err(AppError::Gpu(format!(
                            "allocate_descriptor_sets(verify argmax) thất bại: {e:?}"
                        )));
                    }
                };
                self.pipelines.write_descriptor_set_ranges(
                    set,
                    &self.dummy_buf,
                    &[
                        (&logits_buf, r as u64 * row_bytes, row_bytes),
                        (&self.cand_stage_buf, 0, vk::WHOLE_SIZE),
                        (&self.cand_out_buf, 0, vk::WHOLE_SIZE),
                        (&self.grammar_mask_buf, 0, vk::WHOLE_SIZE),
                    ],
                );
                sets_argmax.push(set);
            }
        }

        self.verify_bufs = Some(VkVerifyBuffers {
            max_batch: v_max,
            logits_buf,
            logits_staging,
            argmax_out_buf,
            argmax_staging,
            desc_pool,
            sets_output,
            sets_argmax,
        });
        Ok(v_max)
    }

    fn ensure_eagle_tap_bufs(&mut self) -> Result<(usize, vk::Buffer)> {
        if let Some(ref tb) = self.eagle_tap_bufs {
            return Ok((tb.max_batch, tb.feat_buf.handle()));
        }
        let max_b = VK_MAX_VERIFY_BATCH.min(self.max_batch).max(1);
        let bytes = 3usize
            .checked_mul(max_b)
            .and_then(|n| n.checked_mul(self.cfg.d_model))
            .and_then(|n| n.checked_mul(F32_BYTES))
            .ok_or_else(|| AppError::Gpu("tràn kích thước eagle_tap_bufs".into()))?;
        let feat_buf = self.arena.allocate_buffer(
            (bytes.max(16).div_ceil(4) * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryPoolKind::HostStaging,
        )?;
        let handle = feat_buf.handle();
        self.eagle_tap_bufs = Some(VkEagleTapBuffers {
            max_batch: max_b,
            last_batch: 0,
            feat_buf,
        });
        Ok((max_b, handle))
    }

    fn unpack_eagle_features(&mut self, batch: usize, out_feats: &mut [f32]) -> Result<()> {
        let d = self.cfg.d_model;
        let slot_floats = batch * d;
        let total_floats = 3 * slot_floats;
        let total_bytes = total_floats * F32_BYTES;
        self.staging_host_bytes.resize(total_bytes, 0);
        let tb = self
            .eagle_tap_bufs
            .as_ref()
            .ok_or_else(|| AppError::Gpu("thiếu eagle_tap_bufs sau submit".into()))?;
        tb.feat_buf
            .read_bytes_at(0, &mut self.staging_host_bytes[..total_bytes])?;
        for s in 0..3usize {
            let s_base = s * slot_floats * F32_BYTES;
            for t in 0..batch {
                let dst_off = t * 3 * d + s * d;
                let b_off = s_base + t * d * F32_BYTES;
                let b_end = b_off + d * F32_BYTES;
                bytes_to_f32_slice(
                    &self.staging_host_bytes[b_off..b_end],
                    &mut out_feats[dst_off..dst_off + d],
                )?;
            }
        }
        Ok(())
    }

    fn build_dual_mat_sets(
        &self,
        mat: &VkMatrix,
        x_f32: &VkAllocatedBuffer,
        x_q8: &VkAllocatedBuffer,
        y_buf: &VkAllocatedBuffer,
        y_dp4a: &VkAllocatedBuffer,
    ) -> Result<Vec<DualMatSet>> {
        let mut out = Vec::with_capacity(mat.slabs.len());
        for slab in &mat.slabs {
            let f32_set = self.alloc_write_set(&[&slab.buffer, x_f32, y_buf])?;
            let dp4a_set = self.alloc_write_set(&[&slab.buffer, x_q8, y_dp4a])?;
            out.push(DualMatSet { f32_set, dp4a_set });
        }
        Ok(out)
    }

    fn populate_descriptor_sets(&mut self) -> Result<()> {
        let mut layer_sets = Vec::with_capacity(self.model.layers.len());
        for (layer_idx, lw) in self.model.layers.iter().enumerate() {
            let (res_in, res_acc) = if layer_idx == 0 {
                (&self.x_buf, &self.dummy_buf)
            } else {
                (&self.ffn_out_buf, &self.x_buf)
            };
            let attn_norm_f32 =
                self.alloc_write_set(&[res_in, res_acc, &lw.attn_norm, &self.h_buf])?;
            let attn_norm_q8_1 = self.alloc_write_set(&[
                res_in,
                res_acc,
                &lw.attn_norm,
                &self.h_buf,
                &self.q8_1_buf,
            ])?;

            let (qkv, is_qkv_fused, is_v_fused) = match &lw.qkv {
                VkQkvWeights::FusedQkv(mat) => (
                    VkQkvSets::FusedQkv(self.build_dual_mat_sets(
                        mat,
                        &self.h_buf,
                        &self.q8_1_buf,
                        &self.q_buf,
                        &self.q_buf,
                    )?),
                    true,
                    true,
                ),
                VkQkvWeights::FusedQkSplitV { qk, v } => (
                    VkQkvSets::FusedQkSplitV {
                        qk: self.build_dual_mat_sets(
                            qk,
                            &self.h_buf,
                            &self.q8_1_buf,
                            &self.q_buf,
                            &self.q_buf,
                        )?,
                        v: self.build_dual_mat_sets(
                            v,
                            &self.h_buf,
                            &self.q8_1_buf,
                            &self.v_buf,
                            &self.v_buf,
                        )?,
                    },
                    true,
                    false,
                ),
                VkQkvWeights::Split { q, k, v } => (
                    VkQkvSets::Split {
                        q: self.build_dual_mat_sets(
                            q,
                            &self.h_buf,
                            &self.q8_1_buf,
                            &self.q_buf,
                            &self.q_buf,
                        )?,
                        k: self.build_dual_mat_sets(
                            k,
                            &self.h_buf,
                            &self.q8_1_buf,
                            &self.k_buf,
                            &self.k_buf,
                        )?,
                        v: self.build_dual_mat_sets(
                            v,
                            &self.h_buf,
                            &self.q8_1_buf,
                            &self.v_buf,
                            &self.v_buf,
                        )?,
                    },
                    false,
                    false,
                ),
            };

            let qn_ref = lw.q_norm.as_ref().unwrap_or(&self.dummy_buf);
            let kn_ref = lw.k_norm.as_ref().unwrap_or(&self.dummy_buf);
            let qk_norm_rope = if is_qkv_fused {
                let v_src = if is_v_fused {
                    &self.dummy_buf
                } else {
                    &self.v_buf
                };
                self.alloc_write_set(&[
                    &self.q_buf,
                    v_src,
                    qn_ref,
                    kn_ref,
                    &self.kv.k_buf,
                    &self.kv.v_buf,
                    &self.kv.k_scales,
                    &self.kv.v_scales,
                ])?
            } else {
                self.alloc_write_set(&[&self.q_buf, &self.k_buf, qn_ref, kn_ref])?
            };
            let kv_append = self.alloc_write_set(&[
                if is_qkv_fused {
                    &self.q_buf
                } else {
                    &self.k_buf
                },
                if is_v_fused { &self.q_buf } else { &self.v_buf },
                &self.kv.k_buf,
                &self.kv.v_buf,
                &self.kv.k_scales,
                &self.kv.v_scales,
            ])?;
            let flash_attn = self.alloc_write_set(&[
                &self.q_buf,
                &self.kv.k_buf,
                &self.kv.v_buf,
                &self.kv.k_scales,
                &self.kv.v_scales,
                &self.attn_out_buf,
                &self.q8_1_buf,
            ])?;
            let quantize_attn_out = self.alloc_write_set(&[&self.attn_out_buf, &self.q8_1_buf])?;
            let attn_out = self.build_dual_mat_sets(
                &lw.attn_out,
                &self.attn_out_buf,
                &self.q8_1_buf,
                &self.attn_proj_buf,
                &self.x_buf,
            )?;

            let ffn_norm_f32 = self.alloc_write_set(&[
                &self.attn_proj_buf,
                &self.x_buf,
                &lw.ffn_norm,
                &self.h_buf,
            ])?;
            let ffn_norm_q8_1 = self.alloc_write_set(&[
                &self.attn_proj_buf,
                &self.x_buf,
                &lw.ffn_norm,
                &self.h_buf,
                &self.q8_1_buf,
            ])?;

            let is_ffn_split = matches!(lw.ffn_gate_up, VkFfnUpWeights::Split { .. });
            let split_gate_in = self.gate_split_buf.as_ref().unwrap_or(&self.gate_buf);
            let ffn_gate_up = match &lw.ffn_gate_up {
                VkFfnUpWeights::Fused(mat) => VkFfnUpSets::Fused(self.build_dual_mat_sets(
                    mat,
                    &self.h_buf,
                    &self.q8_1_buf,
                    &self.up_buf,
                    &self.up_buf,
                )?),
                VkFfnUpWeights::Split { gate, up } => VkFfnUpSets::Split {
                    gate: self.build_dual_mat_sets(
                        gate,
                        &self.h_buf,
                        &self.q8_1_buf,
                        split_gate_in,
                        split_gate_in,
                    )?,
                    up: self.build_dual_mat_sets(
                        up,
                        &self.h_buf,
                        &self.q8_1_buf,
                        &self.up_buf,
                        &self.up_buf,
                    )?,
                },
            };

            let swiglu_f32 = if is_ffn_split {
                self.alloc_write_set(&[&self.gate_buf, &self.up_buf, split_gate_in])?
            } else {
                self.alloc_write_set(&[&self.gate_buf, &self.up_buf, &self.dummy_buf])?
            };
            let swiglu_q8_1 = if is_ffn_split {
                self.alloc_write_set(&[split_gate_in, &self.up_buf, &self.q8_1_buf])?
            } else {
                self.alloc_write_set(&[&self.gate_buf, &self.up_buf, &self.q8_1_buf])?
            };
            let ffn_down = self.build_dual_mat_sets(
                &lw.ffn_down,
                &self.gate_buf,
                &self.q8_1_buf,
                &self.ffn_out_buf,
                &self.x_buf,
            )?;
            let ffn_res = self.alloc_write_set(&[&self.x_buf, &self.ffn_out_buf])?;

            let (
                kvbits_encode,
                flash_attn_kvbits,
                flash_attn_kvbits_reduce,
                flash_attn_kvbits_prefill,
            ) = if self.kvbits_rank > 0 {
                let kb_b = &self.kvbits_layer_bufs[layer_idx];
                let enc = self.alloc_write_set(&[
                    &self.q_buf,
                    &self.k_buf,
                    &self.v_buf,
                    &kb_b.e_kv,
                    &self.kv.k_buf,
                    &self.kv.v_buf,
                    &self.kv.k_scales,
                    &self.kv.v_scales,
                ])?;
                let fa_dec = self.alloc_write_set(&[
                    &self.q_buf,
                    &kb_b.d_k_t,
                    &self.kv.k_buf,
                    &self.kv.v_buf,
                    &self.kv.k_scales,
                    &self.kv.v_scales,
                    &self.fa_split_meta_buf,
                    &self.fa_split_out_buf,
                ])?;
                let fa_red = self.alloc_write_set(&[
                    &self.q8_1_buf,
                    &kb_b.d_v_t,
                    &self.dummy_buf,
                    &self.dummy_buf,
                    &self.dummy_buf,
                    &self.fa_split_meta_buf,
                    &self.fa_split_out_buf,
                    &self.attn_out_buf,
                ])?;
                let fa_pre = self.alloc_write_set(&[
                    &self.q_buf,
                    &kb_b.d_k_t,
                    &kb_b.d_v_t,
                    &self.kv.k_buf,
                    &self.kv.v_buf,
                    &self.kv.k_scales,
                    &self.kv.v_scales,
                    &self.attn_out_buf,
                ])?;
                (Some(enc), Some(fa_dec), Some(fa_red), Some(fa_pre))
            } else {
                (None, None, None, None)
            };

            layer_sets.push(VkLayerSets {
                attn_norm_f32,
                attn_norm_q8_1,
                qkv,
                qk_norm_rope,
                kv_append,
                kvbits_encode,
                flash_attn,
                flash_attn_kvbits,
                flash_attn_kvbits_reduce,
                flash_attn_kvbits_prefill,
                quantize_attn_out,
                attn_out,
                ffn_norm_f32,
                ffn_norm_q8_1,
                ffn_gate_up,
                swiglu_f32,
                swiglu_q8_1,
                ffn_down,
                ffn_res,
            });
        }
        self.layer_sets = layer_sets;

        self.set_fa_splitk = self.alloc_write_set(&[
            &self.q_buf,
            &self.kv.k_buf,
            &self.kv.v_buf,
            &self.kv.k_scales,
            &self.kv.v_scales,
            &self.fa_split_meta_buf,
            &self.fa_split_out_buf,
            &self.attn_out_buf,
        ])?;
        self.set_fa_splitk_reduce = self.alloc_write_set(&[
            &self.q8_1_buf,
            &self.dummy_buf,
            &self.dummy_buf,
            &self.dummy_buf,
            &self.dummy_buf,
            &self.fa_split_meta_buf,
            &self.fa_split_out_buf,
            &self.attn_out_buf,
        ])?;

        if let (Some(ref on), Some(ref omat)) = (&self.model.output_norm, &self.model.output) {
            if self.model.token_embd_tied_to_output && omat.slabs.len() == 1 {
                self.set_embed = Some(self.alloc_write_set(&[
                    &self.tok_ids_buf,
                    &omat.slabs[0].buffer,
                    &self.x_buf,
                ])?);
            }
            self.set_out_norm_f32 =
                self.alloc_write_set(&[&self.x_buf, &self.dummy_buf, on, &self.h_buf])?;
            self.set_out_norm_q8_1 = self.alloc_write_set(&[
                &self.x_buf,
                &self.dummy_buf,
                on,
                &self.h_buf,
                &self.q8_1_buf,
            ])?;
            self.sets_output = self.build_dual_mat_sets(
                omat,
                &self.h_buf,
                &self.q8_1_buf,
                &self.logits_buf,
                &self.logits_buf,
            )?;
        }
        self.set_argmax = self.alloc_write_set(&[
            &self.logits_buf,
            &self.cand_stage_buf,
            &self.cand_out_buf,
            &self.grammar_mask_buf,
        ])?;

        if let (Some(tk), Some(tv), Some(tks), Some(tvs)) = (
            &self.kv.shift_tmp_k,
            &self.kv.shift_tmp_v,
            &self.kv.shift_tmp_ks,
            &self.kv.shift_tmp_vs,
        ) {
            self.set_kv_shift = Some(self.alloc_write_set(&[
                &self.kv.k_buf,
                &self.kv.v_buf,
                &self.kv.k_scales,
                &self.kv.v_scales,
                tk,
                tv,
                tks,
                tvs,
            ])?);
        }
        Ok(())
    }

    pub fn n_gpu_layers(&self) -> usize {
        self.model.layers.len()
    }

    pub fn decode_gpu_allocs(&self) -> usize {
        self.arena
            .alloc_count()
            .saturating_sub(self.baseline_allocs)
    }

    pub fn supports_gpu_topk(&self) -> bool {
        self.model.output.is_some() && self.cfg.vocab <= GPU_ARGMAX_MAX_VOCAB
    }

    pub fn supports_gpu_masked_topk(&self) -> bool {
        self.supports_gpu_topk()
    }

    pub fn supports_gpu_batched_verify(&self) -> bool {
        self.model.output.is_some() && self.max_batch >= 2
    }

    pub fn supports_gpu_feature_tap(&self) -> bool {
        self.model.output.is_some() && self.max_batch >= 2
    }

    pub fn supports_gpu_batch_argmax(&self) -> bool {
        if !self.supports_gpu_topk() || self.max_batch < 2 {
            return false;
        }
        let row_bytes = (self.cfg.vocab * F32_BYTES) as u64;
        let min_align = self.ctx.caps.min_storage_offset_align.max(1);
        row_bytes.is_multiple_of(min_align)
    }

    pub fn supports_gpu_eagle_draft(&self) -> bool {
        self.supports_gpu_feature_tap()
    }

    pub fn max_verify_batch(&self) -> usize {
        VK_MAX_VERIFY_BATCH.min(self.max_batch).max(1)
    }

    pub fn supports_gpu_embed(&self) -> bool {
        self.set_embed.is_some()
            && self
                .model
                .output
                .as_ref()
                .and_then(|o| Self::embed_type_code(o.ty))
                .is_some()
    }

    fn embed_type_code(ty: GgmlType) -> Option<u32> {
        match ty {
            GgmlType::F32 => Some(0),
            GgmlType::F16 => Some(1),
            GgmlType::Q8_0 => Some(2),
            GgmlType::Q4_0 => Some(3),
            GgmlType::Q5_0 => Some(6),
            GgmlType::Iq4Nl => Some(7),
            GgmlType::Q4_K => Some(4),
            GgmlType::Q6_K => Some(5),
            GgmlType::Other(_) => None,
        }
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn dispatch(
        &self,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        push: &[u32],
        groups: (u32, u32, u32),
    ) {
        // SAFETY: `self.cmd_buf` đang ở trạng thái recording và `pipeline`/`set` hợp lệ suốt phiên.
        unsafe {
            let dev = &self.ctx.device;
            dev.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.pipelines.pipeline_layout,
                0,
                &[set],
                &[],
            );
        }
        self.pipelines.push_words(self.cmd_buf, push);
        // SAFETY: phát compute dispatch hợp lệ với số workgroup `>= 1`.
        unsafe {
            self.ctx.device.cmd_dispatch(
                self.cmd_buf,
                groups.0.max(1),
                groups.1.max(1),
                groups.2.max(1),
            );
        }
    }

    fn mat_uses_coop128(&self, mat: &VkMatrix, batch: usize) -> bool {
        batch > 64
            && mat.in_dim.is_multiple_of(32)
            && !(mat.ty == GgmlType::F16 && self.kv.kv_type == KvType::F32)
            && self.pipelines.matmul_coopmat_128_pipeline(mat.ty).is_some()
            && mat.slabs.iter().all(|s| s.row_count >= 64)
    }

    fn qkv_all_coop128(&self, qkv: &VkQkvWeights, batch: usize) -> bool {
        match qkv {
            VkQkvWeights::FusedQkv(m) => self.mat_uses_coop128(m, batch),
            VkQkvWeights::FusedQkSplitV { qk, v } => {
                self.mat_uses_coop128(qk, batch) && self.mat_uses_coop128(v, batch)
            }
            VkQkvWeights::Split { q, k, v } => {
                self.mat_uses_coop128(q, batch)
                    && self.mat_uses_coop128(k, batch)
                    && self.mat_uses_coop128(v, batch)
            }
        }
    }

    fn ffn_up_all_coop128(&self, up: &VkFfnUpWeights, batch: usize) -> bool {
        match up {
            VkFfnUpWeights::Fused(m) => self.mat_uses_coop128(m, batch),
            VkFfnUpWeights::Split { gate, up } => {
                self.mat_uses_coop128(gate, batch) && self.mat_uses_coop128(up, batch)
            }
        }
    }

    fn mat_uses_small_dp4a(&self, mat: &VkMatrix, batch: usize) -> bool {
        (2..=VK_SMALL_DP4A_MAX_BATCH).contains(&batch)
            && mat.in_dim.is_multiple_of(32)
            && self.pipelines.mmq_small_pipeline(mat.ty).is_some()
    }

    fn qkv_needs_dp4a_batch(&self, qkv: &VkQkvWeights, batch: usize) -> bool {
        if batch == 1 {
            return self.qkv_needs_dp4a(qkv);
        }
        match qkv {
            VkQkvWeights::FusedQkv(m) => self.mat_uses_small_dp4a(m, batch),
            VkQkvWeights::FusedQkSplitV { qk, v } => {
                self.mat_uses_small_dp4a(qk, batch) || self.mat_uses_small_dp4a(v, batch)
            }
            VkQkvWeights::Split { q, k, v } => {
                self.mat_uses_small_dp4a(q, batch)
                    || self.mat_uses_small_dp4a(k, batch)
                    || self.mat_uses_small_dp4a(v, batch)
            }
        }
    }

    fn qkv_all_dp4a_batch(&self, qkv: &VkQkvWeights, batch: usize) -> bool {
        if batch == 1 {
            return self.qkv_all_dp4a(qkv);
        }
        match qkv {
            VkQkvWeights::FusedQkv(m) => self.mat_uses_small_dp4a(m, batch),
            VkQkvWeights::FusedQkSplitV { qk, v } => {
                self.mat_uses_small_dp4a(qk, batch) && self.mat_uses_small_dp4a(v, batch)
            }
            VkQkvWeights::Split { q, k, v } => {
                self.mat_uses_small_dp4a(q, batch)
                    && self.mat_uses_small_dp4a(k, batch)
                    && self.mat_uses_small_dp4a(v, batch)
            }
        }
    }

    fn ffn_up_needs_dp4a_batch(&self, up: &VkFfnUpWeights, batch: usize) -> bool {
        if batch == 1 {
            return self.ffn_up_needs_dp4a(up);
        }
        match up {
            VkFfnUpWeights::Fused(m) => self.mat_uses_small_dp4a(m, batch),
            VkFfnUpWeights::Split { gate, up } => {
                self.mat_uses_small_dp4a(gate, batch) || self.mat_uses_small_dp4a(up, batch)
            }
        }
    }

    fn ffn_up_all_dp4a_batch(&self, up: &VkFfnUpWeights, batch: usize) -> bool {
        if batch == 1 {
            return self.ffn_up_all_dp4a(up);
        }
        match up {
            VkFfnUpWeights::Fused(m) => self.mat_uses_small_dp4a(m, batch),
            VkFfnUpWeights::Split { gate, up } => {
                self.mat_uses_small_dp4a(gate, batch) && self.mat_uses_small_dp4a(up, batch)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mat(
        &self,
        mat: &VkMatrix,
        sets: &[DualMatSet],
        batch: usize,
        x_f32_elem_off: usize,
        x_q8_word_off: usize,
        x_is_f16: bool,
        accum_y: bool,
    ) -> Result<()> {
        if batch > 1 {
            if !x_is_f16 && self.mat_uses_small_dp4a(mat, batch) {
                if let Some(pipe_s) = self.pipelines.mmq_small_pipeline(mat.ty) {
                    let gy = (batch as u32).div_ceil(VK_SMALL_DP4A_MAX_BATCH as u32);
                    for (slab, dual) in mat.slabs.iter().zip(sets) {
                        let gx = (slab.row_count as u32).div_ceil(8);
                        self.dispatch(
                            pipe_s,
                            dual.dp4a_set,
                            &[
                                mat.in_dim as u32,
                                slab.row_count as u32,
                                slab.row_start as u32,
                                batch as u32,
                                x_q8_word_off as u32,
                                0u32,
                                mat.out_dim as u32,
                                u32::from(accum_y),
                            ],
                            (gx, gy, 1),
                        );
                    }
                    return Ok(());
                }
            }
            if x_is_f16 || self.mat_uses_coop128(mat, batch) {
                if let Some(pipe128) = self.pipelines.matmul_coopmat_128_pipeline(mat.ty) {
                    for (slab, dual) in mat.slabs.iter().zip(sets) {
                        let gx = (slab.row_count as u32).div_ceil(64);
                        let gy = (batch as u32).div_ceil(128);
                        self.dispatch(
                            pipe128,
                            dual.f32_set,
                            &[
                                mat.in_dim as u32,
                                slab.row_count as u32,
                                slab.row_start as u32,
                                batch as u32,
                                x_f32_elem_off as u32,
                                0,
                                mat.out_dim as u32,
                                u32::from(x_is_f16),
                            ],
                            (gx, gy, 1),
                        );
                    }
                    return Ok(());
                }
            }
            let prefer_coop = mat.in_dim.is_multiple_of(32)
                && !(mat.ty == GgmlType::F16 && self.kv.kv_type == KvType::F32);
            let pipe = self.pipelines.matmul_pipeline(mat.ty, prefer_coop)?;
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                let gx = (slab.row_count as u32).div_ceil(64);
                let gy = (batch as u32).div_ceil(64);
                self.dispatch(
                    pipe,
                    dual.f32_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        batch as u32,
                        x_f32_elem_off as u32,
                        0,
                        mat.out_dim as u32,
                        0,
                    ],
                    (gx, gy, 1),
                );
            }
            return Ok(());
        }

        if self.pipelines.supports_dp4a(mat.ty) {
            let pipe = self.pipelines.matvec_pipeline(mat.ty, true)?;
            let rows_per_wg = self.pipelines.matvec_rows_per_wg(mat.ty, true);
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                self.dispatch(
                    pipe,
                    dual.dp4a_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        x_q8_word_off as u32,
                        0,
                        u32::from(accum_y),
                        0,
                        0,
                    ],
                    ((slab.row_count as u32).div_ceil(rows_per_wg), 1, 1),
                );
            }
        } else if matches!(mat.ty, GgmlType::F32 | GgmlType::F16) {
            let pipe = self.pipelines.matvec_pipeline(mat.ty, false)?;
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                self.dispatch(
                    pipe,
                    dual.f32_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        x_f32_elem_off as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    ((slab.row_count as u32).div_ceil(4), 1, 1),
                );
            }
        } else {
            let pipe = self.pipelines.matmul_pipeline(mat.ty, false)?;
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                self.dispatch(
                    pipe,
                    dual.f32_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        1,
                        x_f32_elem_off as u32,
                        0,
                        mat.out_dim as u32,
                        0,
                    ],
                    ((slab.row_count as u32).div_ceil(64), 1, 1),
                );
            }
        }
        Ok(())
    }

    fn qkv_needs_dp4a(&self, qkv: &VkQkvWeights) -> bool {
        match qkv {
            VkQkvWeights::FusedQkv(m) => self.pipelines.supports_dp4a(m.ty),
            VkQkvWeights::FusedQkSplitV { qk, v } => {
                self.pipelines.supports_dp4a(qk.ty) || self.pipelines.supports_dp4a(v.ty)
            }
            VkQkvWeights::Split { q, k, v } => {
                self.pipelines.supports_dp4a(q.ty)
                    || self.pipelines.supports_dp4a(k.ty)
                    || self.pipelines.supports_dp4a(v.ty)
            }
        }
    }

    fn qkv_all_dp4a(&self, qkv: &VkQkvWeights) -> bool {
        match qkv {
            VkQkvWeights::FusedQkv(m) => self.pipelines.supports_dp4a(m.ty),
            VkQkvWeights::FusedQkSplitV { qk, v } => {
                self.pipelines.supports_dp4a(qk.ty) && self.pipelines.supports_dp4a(v.ty)
            }
            VkQkvWeights::Split { q, k, v } => {
                self.pipelines.supports_dp4a(q.ty)
                    && self.pipelines.supports_dp4a(k.ty)
                    && self.pipelines.supports_dp4a(v.ty)
            }
        }
    }

    fn ffn_up_needs_dp4a(&self, up: &VkFfnUpWeights) -> bool {
        match up {
            VkFfnUpWeights::Fused(m) => self.pipelines.supports_dp4a(m.ty),
            VkFfnUpWeights::Split { gate, up } => {
                self.pipelines.supports_dp4a(gate.ty) || self.pipelines.supports_dp4a(up.ty)
            }
        }
    }

    fn ffn_up_all_dp4a(&self, up: &VkFfnUpWeights) -> bool {
        match up {
            VkFfnUpWeights::Fused(m) => self.pipelines.supports_dp4a(m.ty),
            VkFfnUpWeights::Split { gate, up } => {
                self.pipelines.supports_dp4a(gate.ty) && self.pipelines.supports_dp4a(up.ty)
            }
        }
    }

    fn finish_and_read_staging(&mut self, bytes: usize, read_logits: bool) -> Result<()> {
        let (dev_handle, stg_handle) = if read_logits {
            (
                self.logits_buf.handle(),
                self.logits_staging.as_ref().map(VkAllocatedBuffer::handle),
            )
        } else {
            (
                self.cand_out_buf.handle(),
                self.cand_staging.as_ref().map(VkAllocatedBuffer::handle),
            )
        };
        self.pipelines.barrier_compute_to_readback(self.cmd_buf);
        if let Some(stg) = stg_handle {
            let reg = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(bytes as u64)];
            // SAFETY: copy buffer kết quả về staging HOST_CACHED khi đọc nhiều byte / GPU rời.
            unsafe {
                self.ctx
                    .device
                    .cmd_copy_buffer(self.cmd_buf, dev_handle, stg, &reg);
            }
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            // SAFETY: đồng bộ `transfer -> host` trước khi báo hiệu fence.
            unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cmd_buf, &dep) };
        }
        // SAFETY: kết thúc command buffer.
        unsafe { self.ctx.device.end_command_buffer(self.cmd_buf) }
            .map_err(|e| AppError::Gpu(format!("end_command_buffer thất bại: {e:?}")))?;
        self.submit_and_wait()?;

        self.staging_host_bytes.resize(bytes, 0);
        let src = if read_logits {
            self.logits_staging.as_ref().unwrap_or(&self.logits_buf)
        } else {
            self.cand_staging.as_ref().unwrap_or(&self.cand_out_buf)
        };
        src.read_bytes_at(0, &mut self.staging_host_bytes[..bytes])
    }

    fn finish_and_read_verify(&mut self, bytes: usize) -> Result<()> {
        let (dev_handle, stg_handle) = {
            let vb = self.verify_bufs.as_ref().ok_or_else(|| {
                AppError::Gpu("VkSession thiếu verify_bufs khi đọc BatchLogits".into())
            })?;
            (
                vb.logits_buf.handle(),
                vb.logits_staging.as_ref().map(VkAllocatedBuffer::handle),
            )
        };
        self.pipelines.barrier_compute_to_readback(self.cmd_buf);
        if let Some(stg) = stg_handle {
            let reg = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(bytes as u64)];
            // SAFETY: copy buffer logits verify về staging HOST_CACHED cho GPU rời.
            unsafe {
                self.ctx
                    .device
                    .cmd_copy_buffer(self.cmd_buf, dev_handle, stg, &reg);
            }
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            // SAFETY: đồng bộ `transfer -> host` trước khi báo hiệu fence.
            unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cmd_buf, &dep) };
        }
        // SAFETY: kết thúc command buffer.
        unsafe { self.ctx.device.end_command_buffer(self.cmd_buf) }
            .map_err(|e| AppError::Gpu(format!("end_command_buffer thất bại: {e:?}")))?;
        self.submit_and_wait()?;

        self.staging_host_bytes.resize(bytes, 0);
        let vb = self
            .verify_bufs
            .as_ref()
            .ok_or_else(|| AppError::Gpu("VkSession thiếu verify_bufs sau submit".into()))?;
        let src = vb.logits_staging.as_ref().unwrap_or(&vb.logits_buf);
        src.read_bytes_at(0, &mut self.staging_host_bytes[..bytes])
    }

    fn finish_and_read_verify_argmax(&mut self, bytes: usize) -> Result<()> {
        let (dev_handle, stg_handle) = {
            let vb = self.verify_bufs.as_ref().ok_or_else(|| {
                AppError::Gpu("VkSession thiếu verify_bufs khi đọc BatchArgmax".into())
            })?;
            let a_out = vb.argmax_out_buf.as_ref().ok_or_else(|| {
                AppError::Gpu("VkSession thiếu argmax_out_buf khi đọc BatchArgmax".into())
            })?;
            (
                a_out.handle(),
                vb.argmax_staging.as_ref().map(VkAllocatedBuffer::handle),
            )
        };
        if let Some(stg) = stg_handle {
            let mb_pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let dep_pre = vk::DependencyInfo::default().memory_barriers(&mb_pre);
            let reg = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(bytes as u64)];
            let mb_post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep_post = vk::DependencyInfo::default().memory_barriers(&mb_post);
            // SAFETY: copy argmax_out_buf sang staging HOST_CACHED cho GPU rời.
            unsafe {
                self.ctx
                    .device
                    .cmd_pipeline_barrier2(self.cmd_buf, &dep_pre);
                self.ctx
                    .device
                    .cmd_copy_buffer(self.cmd_buf, dev_handle, stg, &reg);
                self.ctx
                    .device
                    .cmd_pipeline_barrier2(self.cmd_buf, &dep_post);
            }
        } else {
            let mb_post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let dep_post = vk::DependencyInfo::default().memory_barriers(&mb_post);
            // SAFETY: sync `transfer -> host` trước khi đọc UMA argmax_out_buf.
            unsafe {
                self.ctx
                    .device
                    .cmd_pipeline_barrier2(self.cmd_buf, &dep_post);
            }
        }
        // SAFETY: kết thúc command buffer.
        unsafe { self.ctx.device.end_command_buffer(self.cmd_buf) }
            .map_err(|e| AppError::Gpu(format!("end_command_buffer thất bại: {e:?}")))?;
        self.submit_and_wait()?;

        self.staging_host_bytes.resize(bytes, 0);
        let vb = self
            .verify_bufs
            .as_ref()
            .ok_or_else(|| AppError::Gpu("VkSession thiếu verify_bufs sau submit".into()))?;
        let a_out = vb
            .argmax_out_buf
            .as_ref()
            .ok_or_else(|| AppError::Gpu("VkSession thiếu argmax_out_buf sau submit".into()))?;
        let src = vb.argmax_staging.as_ref().unwrap_or(a_out);
        src.read_bytes_at(0, &mut self.staging_host_bytes[..bytes])
    }

    fn submit_and_wait(&self) -> Result<()> {
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd_buf)];
        let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        let fences = [self.fence];
        // SAFETY: giữ `queue_lock`, reset fence, `queue_submit2` rồi chờ hoàn tất.
        unsafe {
            let _guard = self
                .ctx
                .queue_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.ctx
                .device
                .reset_fences(&fences)
                .map_err(|e| AppError::Gpu(format!("reset_fences thất bại: {e:?}")))?;
            self.ctx
                .device
                .queue_submit2(self.ctx.queue, &submits, self.fence)
                .map_err(|e| AppError::Gpu(format!("vkQueueSubmit2 thất bại: {e:?}")))?;
            self.ctx
                .device
                .wait_for_fences(&fences, true, u64::MAX)
                .map_err(|e| AppError::Gpu(format!("vkWaitForFences thất bại: {e:?}")))?;
        }
        Ok(())
    }

    fn record_trace_copy(
        &self,
        trace_buf: &VkAllocatedBuffer,
        last_tok_byte_off: u64,
        slot_idx: usize,
    ) {
        let d_bytes = (self.cfg.d_model * F32_BYTES) as u64;
        let mb_pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let dep_pre = vk::DependencyInfo::default().memory_barriers(&mb_pre);
        let reg = [vk::BufferCopy::default()
            .src_offset(last_tok_byte_off)
            .dst_offset(slot_idx as u64 * d_bytes)
            .size(d_bytes)];
        let mb_post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::HOST_READ,
            )];
        let dep_post = vk::DependencyInfo::default().memory_barriers(&mb_post);
        // SAFETY: `trace_buf` duoc cap du `(1 + 2 * n_layers) * d * 4` byte trong cung command buffer.
        unsafe {
            self.ctx
                .device
                .cmd_pipeline_barrier2(self.cmd_buf, &dep_pre);
            self.ctx.device.cmd_copy_buffer(
                self.cmd_buf,
                self.x_buf.handle(),
                trace_buf.handle(),
                &reg,
            );
            self.ctx
                .device
                .cmd_pipeline_barrier2(self.cmd_buf, &dep_post);
        }
    }

    fn record_eagle_tap_copy(
        &self,
        feat_buf: vk::Buffer,
        batch: usize,
        tap_layers: [usize; 3],
        layer_idx: usize,
    ) {
        let mut matched = false;
        for &tl in &tap_layers {
            if tl == layer_idx {
                matched = true;
                break;
            }
        }
        if !matched {
            return;
        }
        let bd_bytes = (batch * self.cfg.d_model * F32_BYTES) as u64;
        let mb_pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let dep_pre = vk::DependencyInfo::default().memory_barriers(&mb_pre);
        let mb_post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::HOST_READ,
            )];
        let dep_post = vk::DependencyInfo::default().memory_barriers(&mb_post);
        // SAFETY: `feat_buf` duoc cap du `3 * max_batch * d * 4` byte trong cung command buffer.
        unsafe {
            self.ctx
                .device
                .cmd_pipeline_barrier2(self.cmd_buf, &dep_pre);
            for (slot_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == layer_idx {
                    let reg = [vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(slot_idx as u64 * bd_bytes)
                        .size(bd_bytes)];
                    self.ctx.device.cmd_copy_buffer(
                        self.cmd_buf,
                        self.x_buf.handle(),
                        feat_buf,
                        &reg,
                    );
                }
            }
            self.ctx
                .device
                .cmd_pipeline_barrier2(self.cmd_buf, &dep_post);
        }
    }

    fn run_forward_submit(
        &mut self,
        input: VkForwardInput<'_>,
        start_pos: usize,
        compute_lm_head: bool,
        copy: VkForwardCopy<'_>,
        trace_staging: Option<&VkAllocatedBuffer>,
        eagle_tap: Option<([usize; 3], vk::Buffer)>,
    ) -> Result<()> {
        let d = self.cfg.d_model;
        let batch = match input {
            VkForwardInput::Embd(x_in) => {
                let b = x_in.len().checked_div(d).unwrap_or(0);
                if b == 0 || b > self.max_batch || x_in.len() != b * d {
                    return Err(AppError::ShapeMismatch {
                        tensor: "vk.x_in".into(),
                        expected: vec![b.clamp(1, self.max_batch) * d],
                        got: vec![x_in.len()],
                    });
                }
                b
            }
            VkForwardInput::Tokens(toks) => {
                let b = toks.len();
                if b == 0 || b > self.max_batch {
                    return Err(AppError::InvalidInput(format!(
                        "VkSession batch={b} vượt giới hạn [1..{}]",
                        self.max_batch
                    )));
                }
                b
            }
        };
        if start_pos + batch > self.kv.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: start_pos + batch,
                ctx: self.kv.n_ctx,
            });
        }

        let embed_dispatch = match input {
            VkForwardInput::Tokens(_) => Some((
                self.set_embed
                    .ok_or_else(|| AppError::Gpu("thiếu set_embed cho GPU embedding".into()))?,
                self.model
                    .output
                    .as_ref()
                    .and_then(|o| Self::embed_type_code(o.ty))
                    .ok_or_else(|| {
                        AppError::Gpu("output dtype không hỗ trợ GPU embedding".into())
                    })?,
            )),
            VkForwardInput::Embd(_) => None,
        };

        let mut x_copy_bytes = 0usize;
        let mut tok_copy_bytes = 0usize;
        match input {
            VkForwardInput::Embd(x_in) => {
                f32_slice_to_bytes(x_in, &mut self.staging_host_bytes);
                x_copy_bytes = self.staging_host_bytes.len();
                if self.x_buf.is_host_mapped() {
                    self.x_buf.write_bytes_at(0, &self.staging_host_bytes)?;
                } else if let Some(ref stg) = self.x_staging {
                    stg.write_bytes_at(0, &self.staging_host_bytes)?;
                } else {
                    return Err(AppError::Gpu("thiếu x_staging cho GPU rời".into()));
                }
            }
            VkForwardInput::Tokens(tokens) => {
                u32_slice_to_bytes(tokens, &mut self.staging_host_bytes);
                tok_copy_bytes = self.staging_host_bytes.len();
                if self.tok_ids_buf.is_host_mapped() {
                    self.tok_ids_buf
                        .write_bytes_at(0, &self.staging_host_bytes)?;
                } else if let Some(ref stg) = self.tok_ids_staging {
                    stg.write_bytes_at(0, &self.staging_host_bytes)?;
                } else {
                    return Err(AppError::Gpu("thiếu tok_ids_staging cho GPU rời".into()));
                }
            }
        }

        let mut mask_copy_bytes = 0usize;
        if let VkForwardCopy::TopK { mask: Some(m), .. } = &copy {
            let n_u32 = self.cfg.vocab.div_ceil(32);
            let n_bytes = n_u32 * U32_BYTES;
            let dst = &mut self.mask_upload_bytes[..n_bytes];
            for w_idx in 0..n_u32 {
                let word64 = m.get(w_idx >> 1).copied().unwrap_or(0);
                let word32 = if (w_idx & 1) == 0 {
                    word64 as u32
                } else {
                    (word64 >> 32) as u32
                };
                let b_off = w_idx * U32_BYTES;
                dst[b_off..b_off + U32_BYTES].copy_from_slice(&word32.to_le_bytes());
            }
            mask_copy_bytes = n_bytes;
            if self.grammar_mask_buf.is_host_mapped() {
                self.grammar_mask_buf.write_bytes_at(0, dst)?;
            } else if let Some(ref stg) = self.grammar_mask_staging {
                stg.write_bytes_at(0, dst)?;
            } else {
                return Err(AppError::Gpu(
                    "thiếu grammar_mask_staging cho GPU rời".into(),
                ));
            }
        }

        // SAFETY: `self.cmd_buf` đã hoàn tất trước khi hàm này chạy; reset để ghi lại 1-submit command buffer.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| AppError::Gpu(format!("reset_command_buffer thất bại: {e:?}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.ctx
                .device
                .begin_command_buffer(self.cmd_buf, &begin)
                .map_err(|e| AppError::Gpu(format!("begin_command_buffer thất bại: {e:?}")))?;
        }

        if mask_copy_bytes > 0 {
            if let Some(ref stg) = self.grammar_mask_staging {
                let reg = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(mask_copy_bytes as u64)];
                // SAFETY: copy grammar bitmask từ staging -> `grammar_mask_buf` trước khi pass1 đọc.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        self.cmd_buf,
                        stg.handle(),
                        self.grammar_mask_buf.handle(),
                        &reg,
                    );
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                // SAFETY: sync copy bitmask trước các dispatch tính toán.
                unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cmd_buf, &dep) };
            }
        }

        if x_copy_bytes > 0 {
            if let Some(ref stg) = self.x_staging {
                let reg = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(x_copy_bytes as u64)];
                // SAFETY: copy input đầu batch từ staging -> `x_buf`, kèm barrier tới compute read.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        self.cmd_buf,
                        stg.handle(),
                        self.x_buf.handle(),
                        &reg,
                    );
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    )];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                // SAFETY: sync copy xong trước dispatch layer 0.
                unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cmd_buf, &dep) };
            }
        } else if tok_copy_bytes > 0 {
            if let Some(ref stg) = self.tok_ids_staging {
                let reg = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(tok_copy_bytes as u64)];
                // SAFETY: copy `tok_ids` sang buffer thiết bị rồi sync tới compute shader.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        self.cmd_buf,
                        stg.handle(),
                        self.tok_ids_buf.handle(),
                        &reg,
                    );
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                // SAFETY: sync copy token ID trước `embed_tokens`.
                unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cmd_buf, &dep) };
            }
            let (set_embed, ty_code) = embed_dispatch
                .ok_or_else(|| AppError::Gpu("thiếu cấu hình GPU embedding".into()))?;
            self.dispatch(
                self.pipelines.embed_tokens,
                set_embed,
                &[batch as u32, d as u32, self.cfg.vocab as u32, ty_code],
                (batch as u32, 1, 1),
            );
            self.pipelines.barrier_compute_rw(self.cmd_buf);
        }

        let is_decode = batch == 1;
        let last_tok_byte_off = ((batch - 1) * d * F32_BYTES) as u64;
        if let Some(tb) = trace_staging {
            self.record_trace_copy(tb, last_tok_byte_off, 0);
        }
        let rope_layout_u32 = match self.rope_layout {
            RopeLayout::HalfSplit => 0u32,
            RopeLayout::Interleaved => 1u32,
        };
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ff = self.cfg.ffn_len;
        let hd = self.cfg.head_dim;
        let n_layers = self.model.layers.len();

        let mut prev_down_dp4a = false;
        for layer in 0..n_layers {
            let lw = &self.model.layers[layer];
            let ls = &self.layer_sets[layer];

            // 1) attn_norm (tầng > 0 đọc trực tiếp res_buf nếu ffn_down trước đã MUL_MAT_ADD, else cộng x += ffn_out)
            let qkv_dp4a = self.qkv_needs_dp4a_batch(&lw.qkv, batch) && d.is_multiple_of(32);
            let res_mode = if layer == 0 {
                0u32
            } else if prev_down_dp4a {
                if qkv_dp4a {
                    2u32
                } else {
                    3u32
                }
            } else {
                1u32
            };
            let mut h_qkv_f16 = false;
            if qkv_dp4a {
                let skip_f32 = if self.qkv_all_dp4a_batch(&lw.qkv, batch) {
                    4u32
                } else {
                    0u32
                };
                self.dispatch(
                    self.pipelines.rmsnorm_q8_1,
                    ls.attn_norm_q8_1,
                    &[
                        batch as u32,
                        d as u32,
                        res_mode | skip_f32,
                        self.cfg.rms_eps.to_bits(),
                        0u32,
                    ],
                    (batch as u32, 1, 1),
                );
            } else {
                h_qkv_f16 = !is_decode && self.qkv_all_coop128(&lw.qkv, batch);
                self.dispatch(
                    self.pipelines.rmsnorm,
                    ls.attn_norm_f32,
                    &[
                        batch as u32,
                        d as u32,
                        res_mode,
                        self.cfg.rms_eps.to_bits(),
                        u32::from(h_qkv_f16),
                        0u32,
                    ],
                    (batch as u32, 1, 1),
                );
            }
            self.pipelines.barrier_compute_rw(self.cmd_buf);
            if layer > 0 && !prev_down_dp4a {
                if let Some(tb) = trace_staging {
                    self.record_trace_copy(tb, last_tok_byte_off, 2 * (layer - 1) + 2);
                }
                if let Some((tap_layers, fb)) = eagle_tap {
                    self.record_eagle_tap_copy(fb, batch, tap_layers, layer - 1);
                }
            }

            // 2) Q, K, V projections
            let (qkv_stride, v_fused) = match (&lw.qkv, &ls.qkv) {
                (VkQkvWeights::FusedQkv(mat), VkQkvSets::FusedQkv(sets)) => {
                    self.dispatch_mat(mat, sets, batch, 0, 0, h_qkv_f16, false)?;
                    (qw + 2 * kvw, true)
                }
                (
                    VkQkvWeights::FusedQkSplitV { qk, v },
                    VkQkvSets::FusedQkSplitV {
                        qk: qk_sets,
                        v: v_sets,
                    },
                ) => {
                    self.dispatch_mat(qk, qk_sets, batch, 0, 0, h_qkv_f16, false)?;
                    self.dispatch_mat(v, v_sets, batch, 0, 0, h_qkv_f16, false)?;
                    (qw + kvw, false)
                }
                (
                    VkQkvWeights::Split { q, k, v },
                    VkQkvSets::Split {
                        q: q_sets,
                        k: k_sets,
                        v: v_sets,
                    },
                ) => {
                    self.dispatch_mat(q, q_sets, batch, 0, 0, h_qkv_f16, false)?;
                    self.dispatch_mat(k, k_sets, batch, 0, 0, h_qkv_f16, false)?;
                    self.dispatch_mat(v, v_sets, batch, 0, 0, h_qkv_f16, false)?;
                    (0usize, false)
                }
                _ => {
                    return Err(AppError::Gpu(
                        "VkQkvWeights và VkQkvSets không khớp trạng thái".into(),
                    ));
                }
            };
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            // 3+4+5) Fused QK-norm + RoPE (+ ghi thang KV cache khi is_qkv_fused va khong dung KVBits)
            let is_kvbits = self.kv.kv_type == KvType::KvBits;
            let is_qkv_fused = qkv_stride > 0;
            let q_stride = if is_qkv_fused { qkv_stride } else { qw };
            let k_stride = if is_qkv_fused { qkv_stride } else { kvw };
            let k_base = if is_qkv_fused { qw } else { 0 };
            let mut flags = rope_layout_u32;
            if is_qkv_fused {
                flags |= 2u32;
                if !is_kvbits {
                    flags |= 16u32;
                    if is_decode {
                        flags |= 32u32;
                    }
                    if v_fused {
                        flags |= 64u32;
                    }
                }
            }
            if lw.q_norm.is_some() {
                flags |= 4u32;
            }
            if lw.k_norm.is_some() {
                flags |= 8u32;
            }
            let rope_heads = if is_qkv_fused && !is_kvbits {
                self.cfg.n_heads + 2 * self.cfg.n_kv_heads
            } else {
                self.cfg.n_heads + self.cfg.n_kv_heads
            };
            let v_base_or_stride = if v_fused { qw + kvw } else { kvw };
            self.dispatch(
                self.pipelines.qk_norm_rope,
                ls.qk_norm_rope,
                &[
                    batch as u32,
                    self.cfg.n_heads as u32,
                    self.cfg.n_kv_heads as u32,
                    hd as u32,
                    self.cfg.rope_dim as u32,
                    q_stride as u32,
                    k_stride as u32,
                    k_base as u32,
                    flags,
                    start_pos as i32 as u32,
                    self.cfg.rms_eps.to_bits(),
                    self.cfg.rope_theta.to_bits(),
                    layer as u32,
                    self.kv.n_ctx as u32,
                    self.kv.kv_type_code(),
                    v_base_or_stride as u32,
                ],
                ((batch * rope_heads) as u32, 1, 1),
            );
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            if is_kvbits {
                let enc_set = ls
                    .kvbits_encode
                    .ok_or_else(|| AppError::Gpu("thiếu descriptor set kvbits_encode".into()))?;
                let enc_flags = u32::from(is_qkv_fused) | (u32::from(v_fused) << 1);
                let v_stride_kb = if v_fused { qkv_stride } else { kvw };
                let v_base_kb = if v_fused { qw + kvw } else { 0 };
                let enc_s_words = (self.kvbits_rank / 32).div_ceil(2).max(1) as u32;
                self.dispatch(
                    self.pipelines.kvbits_encode,
                    enc_set,
                    &[
                        batch as u32,
                        kvw as u32,
                        self.kvbits_rank as u32,
                        layer as u32,
                        self.kv.n_ctx as u32,
                        start_pos as u32,
                        k_stride as u32,
                        k_base as u32,
                        enc_flags,
                        v_stride_kb as u32,
                        v_base_kb as u32,
                        0u32,
                    ],
                    (batch as u32, 2, enc_s_words),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
            } else if !is_qkv_fused {
                self.dispatch(
                    self.pipelines.kv_append,
                    ls.kv_append,
                    &[
                        layer as u32,
                        start_pos as u32,
                        batch as u32,
                        self.kv.n_ctx as u32,
                        self.cfg.n_kv_heads as u32,
                        hd as u32,
                        self.kv.kv_type_code(),
                        0u32,
                    ],
                    ((batch * self.cfg.n_kv_heads) as u32, 1, 1),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
            }

            // 6) Flash-Attention
            let fa_q_stride = if is_qkv_fused { qkv_stride as u32 } else { 0 };
            let wo_dp4a = (is_decode && self.pipelines.supports_dp4a(lw.attn_out.ty))
                || (self.mat_uses_small_dp4a(&lw.attn_out, batch) && qw.is_multiple_of(32));
            let fa_fused_q8 = is_decode && wo_dp4a && hd.is_multiple_of(32) && hd <= 256;
            let mut wo_f16 = false;
            if is_kvbits {
                if !is_decode {
                    let fa_pre_set = ls.flash_attn_kvbits_prefill.ok_or_else(|| {
                        AppError::Gpu("thiếu descriptor set flash_attn_kvbits_prefill".into())
                    })?;
                    wo_f16 = self.mat_uses_coop128(&lw.attn_out, batch);
                    self.dispatch(
                        self.pipelines.flash_attn_kvbits_prefill,
                        fa_pre_set,
                        &[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kvbits_rank as u32,
                            attn_scale.to_bits(),
                            fa_q_stride,
                            u32::from(wo_f16),
                            0u32,
                        ],
                        ((batch as u32).div_ceil(4), self.cfg.n_kv_heads as u32, 1),
                    );
                } else {
                    let fa_set = ls.flash_attn_kvbits.ok_or_else(|| {
                        AppError::Gpu("thiếu descriptor set flash_attn_kvbits".into())
                    })?;
                    let fa_red_set = ls.flash_attn_kvbits_reduce.ok_or_else(|| {
                        AppError::Gpu("thiếu descriptor set flash_attn_kvbits_reduce".into())
                    })?;
                    let n_kv = start_pos + 1;
                    let split_count = n_kv.div_ceil(128).clamp(1, FA_MAX_SPLITS) as u32;
                    self.dispatch(
                        self.pipelines.flash_attn_kvbits_decode,
                        fa_set,
                        &[
                            layer as u32,
                            start_pos as u32,
                            1u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kvbits_rank as u32,
                            attn_scale.to_bits(),
                            fa_q_stride,
                            split_count,
                            0u32,
                        ],
                        (self.cfg.n_kv_heads as u32, split_count, 1),
                    );
                    self.pipelines.barrier_compute_rw(self.cmd_buf);
                    self.dispatch(
                        self.pipelines.flash_attn_kvbits_decode_reduce,
                        fa_red_set,
                        &[
                            layer as u32,
                            start_pos as u32,
                            1u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kvbits_rank as u32,
                            attn_scale.to_bits(),
                            fa_q_stride,
                            split_count,
                            if fa_fused_q8 { 2u32 } else { 0u32 },
                        ],
                        (self.cfg.n_heads as u32, 1, 1),
                    );
                }
            } else if !is_decode {
                // Giữ chuẩn FP32 nguyên bản khi KV ở định dạng `F32`, đồng thời tránh lỗi AMD RDNA3
                // trên `flash_attn_prefill_coopmat` khi workgroup cuối có subgroup 1 rỗng
                // (`last_wg_toks <= 16`, gồm mọi batched verify `batch <= 16` và prefill `n_tok % 32 in 1..=16`).
                let last_wg_toks = ((batch - 1) % 32) + 1;
                let prefer_coop_fa =
                    self.kv.kv_type != KvType::F32 && batch >= 17 && last_wg_toks > 16;
                let fa_pipe = self
                    .pipelines
                    .flash_attn_prefill_pipeline(hd, prefer_coop_fa)?;
                let use_coop_grid = fa_pipe != self.pipelines.flash_attn_prefill;
                wo_f16 = use_coop_grid && self.mat_uses_coop128(&lw.attn_out, batch);
                let (gx, gy) = if use_coop_grid {
                    ((batch as u32).div_ceil(32), self.cfg.n_heads as u32)
                } else {
                    ((batch * self.cfg.n_heads) as u32, 1u32)
                };
                self.dispatch(
                    fa_pipe,
                    ls.flash_attn,
                    &[
                        layer as u32,
                        start_pos as u32,
                        batch as u32,
                        self.kv.n_ctx as u32,
                        self.cfg.n_heads as u32,
                        self.cfg.n_kv_heads as u32,
                        hd as u32,
                        self.kv.kv_type_code(),
                        attn_scale.to_bits(),
                        fa_q_stride,
                        u32::from(wo_f16),
                        0,
                    ],
                    (gx, gy, 1),
                );
            } else {
                let n_kv = start_pos + 1;
                if n_kv >= 128 && (hd & 3) == 0 && hd <= 256 {
                    let split_count = n_kv.div_ceil(128).clamp(2, FA_MAX_SPLITS) as u32;
                    let group_sz = self.cfg.n_heads / self.cfg.n_kv_heads.max(1);
                    let use_gqa_group = self.ctx.caps.supports_wave32
                        && self.ctx.caps.has_subgroup_arithmetic
                        && hd <= 128
                        && group_sz <= 8;
                    let part_gx = if use_gqa_group {
                        self.cfg.n_kv_heads as u32
                    } else {
                        self.cfg.n_heads as u32
                    };
                    self.dispatch(
                        self.pipelines.flash_attn_splitk_part,
                        self.set_fa_splitk,
                        &[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kv.kv_type_code(),
                            attn_scale.to_bits(),
                            fa_q_stride,
                            split_count,
                            u32::from(use_gqa_group),
                        ],
                        (part_gx, split_count, 1),
                    );
                    self.pipelines.barrier_compute_rw(self.cmd_buf);
                    self.dispatch(
                        self.pipelines.flash_attn_splitk_reduce,
                        self.set_fa_splitk_reduce,
                        &[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kv.kv_type_code(),
                            attn_scale.to_bits(),
                            fa_q_stride,
                            split_count,
                            if fa_fused_q8 { 2u32 } else { 0u32 },
                        ],
                        (self.cfg.n_heads as u32, 1, 1),
                    );
                } else {
                    self.dispatch(
                        self.pipelines.flash_attn_decode,
                        ls.flash_attn,
                        &[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kv.kv_type_code(),
                            attn_scale.to_bits(),
                            fa_q_stride,
                            0,
                            if fa_fused_q8 { 2u32 } else { 0u32 },
                        ],
                        (self.cfg.n_heads as u32, 1, 1),
                    );
                }
            }
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            // 7) Attention out projection (Wo)
            if wo_dp4a && !fa_fused_q8 {
                let n_blk = ((batch * qw) / 32) as u32;
                self.dispatch(
                    self.pipelines.quantize_q8_1,
                    ls.quantize_attn_out,
                    &[n_blk, 0, 0, 0],
                    (n_blk.div_ceil(8), 1, 1),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
            }
            self.dispatch_mat(&lw.attn_out, &ls.attn_out, batch, 0, 0, wo_f16, wo_dp4a)?;
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            // 8) Fused x += attn_proj (hoặc đọc thẳng res_buf nếu wo_dp4a đã MUL_MAT_ADD); h = rmsnorm(x, ffn_norm)
            let ffn_dp4a =
                self.ffn_up_needs_dp4a_batch(&lw.ffn_gate_up, batch) && d.is_multiple_of(32);
            let mut h_ffn_f16 = false;
            if ffn_dp4a {
                let skip_f32 = if self.ffn_up_all_dp4a_batch(&lw.ffn_gate_up, batch) {
                    4u32
                } else {
                    0u32
                };
                let ffn_res_mode = if wo_dp4a { 2u32 } else { 1u32 };
                self.dispatch(
                    self.pipelines.rmsnorm_q8_1,
                    ls.ffn_norm_q8_1,
                    &[
                        batch as u32,
                        d as u32,
                        ffn_res_mode | skip_f32,
                        self.cfg.rms_eps.to_bits(),
                        0u32,
                    ],
                    (batch as u32, 1, 1),
                );
            } else {
                h_ffn_f16 = !is_decode && self.ffn_up_all_coop128(&lw.ffn_gate_up, batch);
                let ffn_res_mode = if wo_dp4a { 3u32 } else { 1u32 };
                self.dispatch(
                    self.pipelines.rmsnorm,
                    ls.ffn_norm_f32,
                    &[
                        batch as u32,
                        d as u32,
                        ffn_res_mode,
                        self.cfg.rms_eps.to_bits(),
                        u32::from(h_ffn_f16),
                        0u32,
                    ],
                    (batch as u32, 1, 1),
                );
            }
            self.pipelines.barrier_compute_rw(self.cmd_buf);
            if let Some(tb) = trace_staging {
                self.record_trace_copy(tb, last_tok_byte_off, 2 * layer + 1);
            }

            // 9) FFN Gate+Up -> SwiGLU -> Down
            let sw_fused_stride = match (&lw.ffn_gate_up, &ls.ffn_gate_up) {
                (VkFfnUpWeights::Fused(mat), VkFfnUpSets::Fused(sets)) => {
                    self.dispatch_mat(mat, sets, batch, 0, 0, h_ffn_f16, false)?;
                    ff as u32
                }
                (
                    VkFfnUpWeights::Split { gate, up },
                    VkFfnUpSets::Split {
                        gate: g_sets,
                        up: u_sets,
                    },
                ) => {
                    self.dispatch_mat(gate, g_sets, batch, 0, 0, h_ffn_f16, false)?;
                    self.dispatch_mat(up, u_sets, batch, 0, 0, h_ffn_f16, false)?;
                    0u32
                }
                _ => {
                    return Err(AppError::Gpu(
                        "VkFfnUpWeights và VkFfnUpSets không khớp trạng thái".into(),
                    ));
                }
            };
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            let sw_len = (batch * ff) as u32;
            let down_dp4a = (is_decode && self.pipelines.supports_dp4a(lw.ffn_down.ty))
                || (self.mat_uses_small_dp4a(&lw.ffn_down, batch) && ff.is_multiple_of(32));
            let gate_f16 = !is_decode && self.mat_uses_coop128(&lw.ffn_down, batch);
            if down_dp4a {
                let n_blk = sw_len >> 5;
                self.dispatch(
                    self.pipelines.swiglu_q8_1,
                    ls.swiglu_q8_1,
                    &[sw_len, sw_fused_stride, 0, 0],
                    (n_blk.div_ceil(8), 1, 1),
                );
            } else if gate_f16 {
                self.dispatch(
                    self.pipelines.swiglu,
                    ls.swiglu_f32,
                    &[sw_len, sw_fused_stride, 1, 0],
                    ((sw_len >> 1).div_ceil(256), 1, 1),
                );
            } else {
                self.dispatch(
                    self.pipelines.swiglu,
                    ls.swiglu_f32,
                    &[sw_len, sw_fused_stride, 0, 0],
                    (sw_len.div_ceil(256), 1, 1),
                );
            }
            self.pipelines.barrier_compute_rw(self.cmd_buf);

            self.dispatch_mat(&lw.ffn_down, &ls.ffn_down, batch, 0, 0, gate_f16, down_dp4a)?;
            self.pipelines.barrier_compute_rw(self.cmd_buf);
            if down_dp4a {
                if let Some(tb) = trace_staging {
                    self.record_trace_copy(tb, last_tok_byte_off, 2 * layer + 2);
                }
                if let Some((tap_layers, fb)) = eagle_tap {
                    self.record_eagle_tap_copy(fb, batch, tap_layers, layer);
                }
            }

            prev_down_dp4a = down_dp4a;
            // 10) Chi cong add_inplace tai tang GPU cuoi khi ffn_down khong dung MUL_MAT_ADD.
            if layer + 1 == n_layers && !down_dp4a {
                let add_len = (batch * d) as u32;
                self.dispatch(
                    self.pipelines.add_inplace,
                    ls.ffn_res,
                    &[add_len, 0, 0, 0],
                    (add_len.div_ceil(256), 1, 1),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
                if let Some(tb) = trace_staging {
                    self.record_trace_copy(tb, last_tok_byte_off, 2 * layer + 2);
                }
                if let Some((tap_layers, fb)) = eagle_tap {
                    self.record_eagle_tap_copy(fb, batch, tap_layers, layer);
                }
            }
        }

        if compute_lm_head {
            if let Some(ref omat) = self.model.output {
                if matches!(
                    copy,
                    VkForwardCopy::BatchLogits(_) | VkForwardCopy::BatchArgmax(_)
                ) && batch > 1
                {
                    let vb = self.verify_bufs.as_ref().ok_or_else(|| {
                        AppError::Gpu("VkSession thiếu verify_bufs cho BatchLogits".into())
                    })?;
                    if batch > vb.max_batch {
                        return Err(AppError::InvalidInput(format!(
                            "BatchLogits batch={batch} vượt giới hạn verify ({})",
                            vb.max_batch
                        )));
                    }
                    let use_small_out =
                        self.mat_uses_small_dp4a(omat, batch) && d.is_multiple_of(32);
                    let omat_f16 = !use_small_out && self.mat_uses_coop128(omat, batch);
                    if use_small_out {
                        self.dispatch(
                            self.pipelines.rmsnorm_q8_1,
                            self.set_out_norm_q8_1,
                            &[
                                batch as u32,
                                d as u32,
                                4u32,
                                self.cfg.rms_eps.to_bits(),
                                0u32,
                            ],
                            (batch as u32, 1, 1),
                        );
                    } else {
                        self.dispatch(
                            self.pipelines.rmsnorm,
                            self.set_out_norm_f32,
                            &[
                                batch as u32,
                                d as u32,
                                0u32,
                                self.cfg.rms_eps.to_bits(),
                                u32::from(omat_f16),
                                0u32,
                            ],
                            (batch as u32, 1, 1),
                        );
                    }
                    self.pipelines.barrier_compute_rw(self.cmd_buf);
                    self.dispatch_mat(omat, &vb.sets_output, batch, 0, 0, omat_f16, false)?;
                } else {
                    let last_f32_off = (batch - 1) * d;
                    let q8_row_words = d.div_ceil(Q8_GROUP_ELEMS) * Q8_1_BLOCK_WORDS;
                    let last_q8_off = (batch - 1) * q8_row_words;
                    if self.pipelines.supports_dp4a(omat.ty) {
                        self.dispatch(
                            self.pipelines.rmsnorm_q8_1,
                            self.set_out_norm_q8_1,
                            &[
                                batch as u32,
                                d as u32,
                                4u32,
                                self.cfg.rms_eps.to_bits(),
                                (batch - 1) as u32,
                            ],
                            (1, 1, 1),
                        );
                    } else {
                        self.dispatch(
                            self.pipelines.rmsnorm,
                            self.set_out_norm_f32,
                            &[
                                batch as u32,
                                d as u32,
                                0u32,
                                self.cfg.rms_eps.to_bits(),
                                0u32,
                                (batch - 1) as u32,
                            ],
                            (1, 1, 1),
                        );
                    }
                    self.pipelines.barrier_compute_rw(self.cmd_buf);
                    self.dispatch_mat(
                        omat,
                        &self.sets_output,
                        1,
                        last_f32_off,
                        last_q8_off,
                        false,
                        false,
                    )?;
                }
            }
        }

        if let VkForwardCopy::TopK { k, mask, .. } = &copy {
            self.pipelines.barrier_compute_rw(self.cmd_buf);
            let vocab = self.cfg.vocab;
            let k_u32 = (*k).clamp(1, GPU_TOPK_MAX) as u32;
            let n_wg = vocab.div_ceil(256).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
            let use_mask = u32::from(mask.is_some());
            self.dispatch(
                self.pipelines.argmax_topk_pass1,
                self.set_argmax,
                &[vocab as u32, k_u32, n_wg, use_mask],
                (n_wg, 1, 1),
            );
            self.pipelines.barrier_compute_rw(self.cmd_buf);
            self.dispatch(
                self.pipelines.argmax_topk_pass2,
                self.set_argmax,
                &[vocab as u32, k_u32, n_wg, 1],
                (1, 1, 1),
            );
        } else if matches!(copy, VkForwardCopy::BatchArgmax(_)) && batch > 1 {
            let vb = self.verify_bufs.as_ref().ok_or_else(|| {
                AppError::Gpu("VkSession thiếu verify_bufs cho BatchArgmax".into())
            })?;
            let a_out = vb.argmax_out_buf.as_ref().ok_or_else(|| {
                AppError::Gpu("VkSession thiếu argmax_out_buf cho BatchArgmax".into())
            })?;
            if batch > vb.sets_argmax.len() {
                return Err(AppError::InvalidInput(format!(
                    "BatchArgmax batch={batch} vượt giới hạn sets_argmax ({})",
                    vb.sets_argmax.len()
                )));
            }
            let vocab = self.cfg.vocab;
            let n_wg = vocab.div_ceil(256).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
            for r in 0..batch {
                self.pipelines.barrier_compute_rw(self.cmd_buf);
                let set = vb.sets_argmax[r];
                self.dispatch(
                    self.pipelines.argmax_topk_pass1,
                    set,
                    &[vocab as u32, 1u32, n_wg, 0u32],
                    (n_wg, 1, 1),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
                self.dispatch(
                    self.pipelines.argmax_topk_pass2,
                    set,
                    &[vocab as u32, 1u32, n_wg, 1u32],
                    (1, 1, 1),
                );
                let mb_c2t = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let dep_c2t = vk::DependencyInfo::default().memory_barriers(&mb_c2t);
                let reg = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset((r * CAND_ENTRY_BYTES) as u64)
                    .size(CAND_ENTRY_BYTES as u64)];
                // SAFETY: `cand_out_buf` -> `argmax_out_buf[r*8..]` hợp lệ trong command buffer.
                unsafe {
                    self.ctx
                        .device
                        .cmd_pipeline_barrier2(self.cmd_buf, &dep_c2t);
                    self.ctx.device.cmd_copy_buffer(
                        self.cmd_buf,
                        self.cand_out_buf.handle(),
                        a_out.handle(),
                        &reg,
                    );
                }
                if r + 1 < batch {
                    let mb_t2c = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(
                            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                        )
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        )];
                    let dep_t2c = vk::DependencyInfo::default().memory_barriers(&mb_t2c);
                    // SAFETY: đồng bộ trước khi hàng kế tiếp ghi đè `cand_out_buf`.
                    unsafe {
                        self.ctx
                            .device
                            .cmd_pipeline_barrier2(self.cmd_buf, &dep_t2c);
                    }
                }
            }
        }

        if eagle_tap.is_some() {
            if let Some(ref mut tb) = self.eagle_tap_bufs {
                tb.last_batch = batch;
            }
        }

        match copy {
            VkForwardCopy::None => {
                self.pipelines.barrier_compute_to_readback(self.cmd_buf);
                // SAFETY: kết thúc ghi command buffer.
                unsafe { self.ctx.device.end_command_buffer(self.cmd_buf) }
                    .map_err(|e| AppError::Gpu(format!("end_command_buffer thất bại: {e:?}")))?;
                self.submit_and_wait()
            }
            VkForwardCopy::FullLogits(out_logits) => {
                let bytes = std::mem::size_of_val(out_logits);
                self.finish_and_read_staging(bytes, true)?;
                bytes_to_f32_slice(&self.staging_host_bytes[..bytes], out_logits)
            }
            VkForwardCopy::BatchLogits(out_logits) => {
                let bytes = std::mem::size_of_val(out_logits);
                self.finish_and_read_verify(bytes)?;
                bytes_to_f32_slice(&self.staging_host_bytes[..bytes], out_logits)
            }
            VkForwardCopy::BatchArgmax(out_toks) => {
                let bytes = out_toks.len() * CAND_ENTRY_BYTES;
                self.finish_and_read_verify_argmax(bytes)?;
                for (slot, ch) in out_toks
                    .iter_mut()
                    .zip(self.staging_host_bytes[..bytes].chunks_exact(CAND_ENTRY_BYTES))
                {
                    let tok_id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    *slot = if tok_id == u32::MAX { 0 } else { tok_id };
                }
                Ok(())
            }
            VkForwardCopy::TopK { k, out_cands, .. } => {
                let k = k.clamp(1, GPU_TOPK_MAX);
                let bytes = k * CAND_ENTRY_BYTES;
                self.finish_and_read_staging(bytes, false)?;
                let mut written = 0usize;
                for ch in self.staging_host_bytes[..bytes]
                    .chunks_exact(CAND_ENTRY_BYTES)
                    .take(out_cands.len())
                {
                    let tok_id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if tok_id == u32::MAX {
                        break;
                    }
                    let val = f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
                    out_cands[written] = (tok_id, val);
                    written += 1;
                }
                if written == 0 {
                    out_cands[0] = (0, 0.0);
                    written = 1;
                }
                out_cands.resize(written, (0, 0.0));
                Ok(())
            }
        }
    }

    pub fn shift_kv_if_full(&mut self, current_len: usize) -> Result<usize> {
        let sink_tokens = match self.kv.kv_mode {
            KvMode::Strict => return Ok(0),
            KvMode::Shift { sink_tokens } => sink_tokens,
        };
        if current_len < self.kv.n_ctx {
            return Ok(0);
        }
        let set_shift = self.set_kv_shift.ok_or_else(|| {
            AppError::Gpu("thiếu descriptor set kv_shift_rope dù đang bật KvMode::Shift".into())
        })?;
        let avail = self.kv.n_ctx.saturating_sub(sink_tokens);
        if avail < 2 {
            return Ok(0);
        }
        let stride = (avail / 4).max(1);
        let moved = self.kv.n_ctx.saturating_sub(sink_tokens + stride);
        if moved == 0 {
            return Ok(stride);
        }
        let rope_layout_u32 = match self.rope_layout {
            RopeLayout::HalfSplit => 0u32,
            RopeLayout::Interleaved => 1u32,
        };

        // SAFETY: reset & begin lại `self.cmd_buf` cho chuỗi shift KV.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| AppError::Gpu(format!("reset cmd_buf(shift) thất bại: {e:?}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.ctx
                .device
                .begin_command_buffer(self.cmd_buf, &begin)
                .map_err(|e| AppError::Gpu(format!("begin cmd_buf(shift) thất bại: {e:?}")))?;
        }

        for layer in 0..self.model.layers.len() {
            for phase in [0u32, 1u32] {
                self.dispatch(
                    self.pipelines.kv_shift_rope,
                    set_shift,
                    &[
                        layer as u32,
                        self.kv.n_ctx as u32,
                        self.cfg.n_kv_heads as u32,
                        self.cfg.head_dim as u32,
                        self.cfg.rope_dim as u32,
                        sink_tokens as u32,
                        stride as u32,
                        moved as u32,
                        self.kv.kv_type_code(),
                        rope_layout_u32,
                        phase,
                        self.cfg.rope_theta.to_bits(),
                    ],
                    ((moved * self.cfg.n_kv_heads) as u32, 1, 1),
                );
                self.pipelines.barrier_compute_rw(self.cmd_buf);
            }
        }
        self.pipelines.barrier_compute_to_readback(self.cmd_buf);
        // SAFETY: kết thúc recording trước submit.
        unsafe { self.ctx.device.end_command_buffer(self.cmd_buf) }
            .map_err(|e| AppError::Gpu(format!("end cmd_buf(shift) thất bại: {e:?}")))?;
        self.submit_and_wait()?;
        Ok(stride)
    }

    pub fn step_gpu(&mut self, embd_row: &[f32], pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(
            VkForwardInput::Embd(embd_row),
            pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            None,
        )
    }

    pub fn step_token_gpu(&mut self, token: u32, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(
            VkForwardInput::Tokens(&[token]),
            pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            None,
        )
    }

    pub fn step_gpu_topk(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        if !self.supports_gpu_topk() {
            return Err(AppError::Gpu(
                "VkSession không hỗ trợ step_gpu_topk cho cấu hình model này".into(),
            ));
        }
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        out_cands.clear();
        out_cands.resize(k, (0, 0.0));
        self.run_forward_submit(
            VkForwardInput::Embd(embd_row),
            pos,
            true,
            VkForwardCopy::TopK { k, mask, out_cands },
            None,
            None,
        )
    }

    pub fn step_token_gpu_topk(
        &mut self,
        token: u32,
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        if !self.supports_gpu_topk() {
            return Err(AppError::Gpu(
                "VkSession không hỗ trợ step_token_gpu_topk cho cấu hình model này".into(),
            ));
        }
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        out_cands.clear();
        out_cands.resize(k, (0, 0.0));
        self.run_forward_submit(
            VkForwardInput::Tokens(&[token]),
            pos,
            true,
            VkForwardCopy::TopK { k, mask, out_cands },
            None,
            None,
        )
    }

    pub fn prefill_and_read_logits(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _ = batch;
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(
            VkForwardInput::Embd(x_in),
            start_pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            None,
        )
    }

    pub fn prefill_tokens_and_read_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(
            VkForwardInput::Tokens(tokens),
            start_pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            None,
        )
    }

    /// Kiểm chứng theo lô nhiều token trong 1 lượt `vkQueueSubmit2` (`Speculative verify`).
    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let batch = tokens.len();
        let v = self.cfg.vocab;
        if batch == 0 {
            return Err(AppError::InvalidInput(
                "verify_tokens_batch cần ít nhất 1 token".into(),
            ));
        }
        let want = batch
            .checked_mul(v)
            .ok_or_else(|| AppError::InvalidInput("tràn kích thước verify_tokens_batch".into()))?;
        if out_logits.len() != want {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.verify_logits".into(),
                expected: vec![want],
                got: vec![out_logits.len()],
            });
        }
        if batch == 1 {
            return self.step_token_gpu(tokens[0], start_pos, out_logits);
        }
        let v_max = self.ensure_verify_bufs()?;
        if batch > v_max {
            return Err(AppError::InvalidInput(format!(
                "verify_tokens_batch batch={batch} vượt giới hạn ({v_max})"
            )));
        }
        self.run_forward_submit(
            VkForwardInput::Tokens(tokens),
            start_pos,
            true,
            VkForwardCopy::BatchLogits(out_logits),
            None,
            None,
        )
    }

    /// Kiểm chứng theo lô bằng embedding đầu vào trong 1 lượt `vkQueueSubmit2`.
    pub fn verify_embd_batch(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let v = self.cfg.vocab;
        if batch == 0 {
            return Err(AppError::InvalidInput(
                "verify_embd_batch cần ít nhất 1 token".into(),
            ));
        }
        let want = batch
            .checked_mul(v)
            .ok_or_else(|| AppError::InvalidInput("tràn kích thước verify_embd_batch".into()))?;
        if out_logits.len() != want {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.verify_logits".into(),
                expected: vec![want],
                got: vec![out_logits.len()],
            });
        }
        if batch == 1 {
            return self.step_gpu(x_in, start_pos, out_logits);
        }
        let v_max = self.ensure_verify_bufs()?;
        if batch > v_max {
            return Err(AppError::InvalidInput(format!(
                "verify_embd_batch batch={batch} vượt giới hạn ({v_max})"
            )));
        }
        self.run_forward_submit(
            VkForwardInput::Embd(x_in),
            start_pos,
            true,
            VkForwardCopy::BatchLogits(out_logits),
            None,
            None,
        )
    }

    pub fn run_forward_chunk(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        let _ = batch;
        self.run_forward_submit(
            VkForwardInput::Embd(x_in),
            start_pos,
            compute_lm_head,
            VkForwardCopy::None,
            None,
            None,
        )
    }

    pub fn run_forward_tokens_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        self.run_forward_submit(
            VkForwardInput::Tokens(tokens),
            start_pos,
            compute_lm_head,
            VkForwardCopy::None,
            None,
            None,
        )
    }

    pub fn prefill_tokens_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let batch = tokens.len();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab;
        if batch == 0 || out_logits.len() != v || out_feats.len() != batch * 3 * d {
            return Err(AppError::InvalidInput(
                "kích thước buffer prefill_tokens_with_features không hợp lệ".into(),
            ));
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "prefill_tokens_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        self.run_forward_submit(
            VkForwardInput::Tokens(tokens),
            start_pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            Some((tap_layers, fb)),
        )?;
        self.unpack_eagle_features(batch, out_feats)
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
        let d = self.cfg.d_model;
        let v = self.cfg.vocab;
        if batch == 0 || out_logits.len() != v || out_feats.len() != batch * 3 * d {
            return Err(AppError::InvalidInput(
                "kích thước buffer prefill_embd_with_features không hợp lệ".into(),
            ));
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "prefill_embd_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        self.run_forward_submit(
            VkForwardInput::Embd(x_in),
            start_pos,
            true,
            VkForwardCopy::FullLogits(out_logits),
            None,
            Some((tap_layers, fb)),
        )?;
        self.unpack_eagle_features(batch, out_feats)
    }

    pub fn verify_tokens_batch_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let batch = tokens.len();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab;
        if batch == 0 || out_logits.len() != batch * v || out_feats.len() != batch * 3 * d {
            return Err(AppError::InvalidInput(
                "kích thước buffer verify_tokens_batch_with_features không hợp lệ".into(),
            ));
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "verify_tokens_batch_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        if batch == 1 {
            self.run_forward_submit(
                VkForwardInput::Tokens(tokens),
                start_pos,
                true,
                VkForwardCopy::FullLogits(out_logits),
                None,
                Some((tap_layers, fb)),
            )?;
        } else {
            let v_max = self.ensure_verify_bufs()?;
            if batch > v_max {
                return Err(AppError::InvalidInput(format!(
                    "verify_tokens_batch_with_features batch={batch} vượt giới hạn ({v_max})"
                )));
            }
            self.run_forward_submit(
                VkForwardInput::Tokens(tokens),
                start_pos,
                true,
                VkForwardCopy::BatchLogits(out_logits),
                None,
                Some((tap_layers, fb)),
            )?;
        }
        self.unpack_eagle_features(batch, out_feats)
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
        let d = self.cfg.d_model;
        let v = self.cfg.vocab;
        if batch == 0 || out_logits.len() != batch * v || out_feats.len() != batch * 3 * d {
            return Err(AppError::InvalidInput(
                "kích thước buffer verify_embd_batch_with_features không hợp lệ".into(),
            ));
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "verify_embd_batch_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        if batch == 1 {
            self.run_forward_submit(
                VkForwardInput::Embd(x_in),
                start_pos,
                true,
                VkForwardCopy::FullLogits(out_logits),
                None,
                Some((tap_layers, fb)),
            )?;
        } else {
            let v_max = self.ensure_verify_bufs()?;
            if batch > v_max {
                return Err(AppError::InvalidInput(format!(
                    "verify_embd_batch_with_features batch={batch} vượt giới hạn ({v_max})"
                )));
            }
            self.run_forward_submit(
                VkForwardInput::Embd(x_in),
                start_pos,
                true,
                VkForwardCopy::BatchLogits(out_logits),
                None,
                Some((tap_layers, fb)),
            )?;
        }
        self.unpack_eagle_features(batch, out_feats)
    }

    /// Kiểm chứng theo lô trên GPU kèm rút gọn argmax trực tiếp trên GPU (chỉ đọc về `batch * 8` B).
    pub fn verify_tokens_batch_argmax_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        let batch = tokens.len();
        let d = self.cfg.d_model;
        if batch == 0 || out_argmax.len() != batch {
            return Err(AppError::InvalidInput(
                "kích thước buffer verify_tokens_batch_argmax_with_features không hợp lệ".into(),
            ));
        }
        if let Some(ref f) = out_feats {
            if f.len() != batch * 3 * d {
                return Err(AppError::InvalidInput(
                    "out_feats trong verify_tokens_batch_argmax_with_features sai kích thước"
                        .into(),
                ));
            }
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "verify_tokens_batch_argmax_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        if batch == 1 {
            let mut cands = Vec::with_capacity(1);
            cands.push((0u32, 0.0f32));
            self.run_forward_submit(
                VkForwardInput::Tokens(tokens),
                start_pos,
                true,
                VkForwardCopy::TopK {
                    k: 1,
                    mask: None,
                    out_cands: &mut cands,
                },
                None,
                Some((tap_layers, fb)),
            )?;
            out_argmax[0] = cands[0].0;
        } else {
            let v_max = self.ensure_verify_bufs()?;
            if batch > v_max {
                return Err(AppError::InvalidInput(format!(
                    "verify_tokens_batch_argmax_with_features batch={batch} vượt giới hạn ({v_max})"
                )));
            }
            self.run_forward_submit(
                VkForwardInput::Tokens(tokens),
                start_pos,
                true,
                VkForwardCopy::BatchArgmax(out_argmax),
                None,
                Some((tap_layers, fb)),
            )?;
        }
        if let Some(f) = out_feats {
            self.unpack_eagle_features(batch, f)?;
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
        let d = self.cfg.d_model;
        if batch == 0 || out_argmax.len() != batch || x_in.len() != batch * d {
            return Err(AppError::InvalidInput(
                "kích thước buffer verify_embd_batch_argmax_with_features không hợp lệ".into(),
            ));
        }
        if let Some(ref f) = out_feats {
            if f.len() != batch * 3 * d {
                return Err(AppError::InvalidInput(
                    "out_feats trong verify_embd_batch_argmax_with_features sai kích thước".into(),
                ));
            }
        }
        let (max_b, fb) = self.ensure_eagle_tap_bufs()?;
        if batch > max_b {
            return Err(AppError::InvalidInput(format!(
                "verify_embd_batch_argmax_with_features batch={batch} vượt giới hạn ({max_b})"
            )));
        }
        if batch == 1 {
            let mut cands = vec![(0u32, 0.0f32)];
            self.run_forward_submit(
                VkForwardInput::Embd(x_in),
                start_pos,
                true,
                VkForwardCopy::TopK {
                    k: 1,
                    mask: None,
                    out_cands: &mut cands,
                },
                None,
                Some((tap_layers, fb)),
            )?;
            out_argmax[0] = cands[0].0;
        } else {
            let v_max = self.ensure_verify_bufs()?;
            if batch > v_max {
                return Err(AppError::InvalidInput(format!(
                    "verify_embd_batch_argmax_with_features batch={batch} vượt giới hạn ({v_max})"
                )));
            }
            self.run_forward_submit(
                VkForwardInput::Embd(x_in),
                start_pos,
                true,
                VkForwardCopy::BatchArgmax(out_argmax),
                None,
                Some((tap_layers, fb)),
            )?;
        }
        if let Some(f) = out_feats {
            self.unpack_eagle_features(batch, f)?;
        }
        Ok(())
    }

    /// Khởi tạo bộ nháp 1 tầng EAGLE-3 trên VRAM Vulkan (tái sử dụng nếu cùng cấu hình).
    pub fn init_eagle_draft(
        &mut self,
        weights: &Eagle3Weights,
        max_ctx: usize,
        quant: EagleGpuQuant,
    ) -> Result<()> {
        if let Some(ref mut old) = self.eagle_draft {
            // SAFETY: đảm bảo command queue idle trước khi huỷ pool của draft cũ.
            unsafe {
                let _ = self.ctx.device.device_wait_idle();
            }
            old.destroy(&self.ctx.device);
            self.eagle_draft = None;
        }
        let target_embed = if self.model.token_embd_tied_to_output {
            self.model.output.as_ref().and_then(|omat| {
                if omat.slabs.len() == 1 {
                    Self::embed_type_code(omat.ty).map(|c| (&omat.slabs[0].buffer, c))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let draft = VkEagleDraft::new(
            &self.ctx,
            &self.arena,
            &self.pipelines,
            weights,
            &self.cfg,
            max_ctx,
            quant,
            target_embed,
        )?;
        self.eagle_draft = Some(draft);
        Ok(())
    }

    pub fn eagle_draft_pos(&self) -> usize {
        self.eagle_draft.as_ref().map_or(0, VkEagleDraft::pos)
    }

    pub fn eagle_draft_reset(&mut self) {
        if let Some(ref mut d) = self.eagle_draft {
            d.reset();
        }
    }

    pub fn eagle_draft_truncate(&mut self, new_len: usize) -> Result<()> {
        let d = self
            .eagle_draft
            .as_mut()
            .ok_or_else(|| AppError::Gpu("VkEagleDraft chưa được khởi tạo".into()))?;
        d.truncate(new_len)
    }

    pub fn eagle_draft_needs_cpu_embed(&self) -> bool {
        if !self.model.token_embd_tied_to_output {
            return true;
        }
        match self.model.output.as_ref() {
            Some(omat) => omat.slabs.len() != 1 || Self::embed_type_code(omat.ty).is_none(),
            None => true,
        }
    }

    pub fn eagle_draft_step_token(
        &mut self,
        feat: EagleGpuFeatSource<'_>,
        tok: u32,
        embd_if_untied: Option<&[f32]>,
        out: EagleGpuStepOut<'_>,
    ) -> Result<()> {
        let tap = self
            .eagle_tap_bufs
            .as_ref()
            .map(|tb| (tb.feat_buf.handle(), tb.last_batch));
        let d = self
            .eagle_draft
            .as_mut()
            .ok_or_else(|| AppError::Gpu("VkEagleDraft chưa được khởi tạo".into()))?;
        d.step_token(
            &self.ctx,
            &self.pipelines,
            self.cmd_buf,
            self.fence,
            self.rope_layout,
            feat,
            tap,
            tok,
            embd_if_untied,
            out,
        )
    }

    fn run_traced(
        &mut self,
        input: VkForwardInput<'_>,
        start_pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        let d = self.cfg.d_model;
        let n_layers = self.model.layers.len();
        let slots = 1 + 2 * n_layers;
        let trace_bytes = slots * d * F32_BYTES;
        let trace_buf = self.arena.allocate_buffer(
            trace_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPoolKind::HostStaging,
        )?;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.run_forward_submit(
            input,
            start_pos,
            true,
            VkForwardCopy::FullLogits(&mut logits),
            Some(&trace_buf),
            None,
        )?;
        let mut host_bytes = vec![0u8; trace_bytes];
        trace_buf.read_bytes_at(0, &mut host_bytes)?;
        let mut floats = vec![0.0f32; slots * d];
        bytes_to_f32_slice(&host_bytes, &mut floats)?;
        drop(trace_buf);

        let embed = floats[..d].to_vec();
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let pa_off = (2 * l + 1) * d;
            let pf_off = (2 * l + 2) * d;
            layers.push(crate::parity::LayerTrace {
                layer: l,
                post_attn: floats[pa_off..pa_off + d].to_vec(),
                post_ffn: floats[pf_off..pf_off + d].to_vec(),
            });
        }
        Ok(crate::parity::ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_step_gpu(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        self.run_traced(VkForwardInput::Embd(embd_row), pos, backend_label)
    }

    pub fn trace_step_token_gpu(
        &mut self,
        token: u32,
        pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        self.run_traced(VkForwardInput::Tokens(&[token]), pos, backend_label)
    }

    pub fn trace_prefill_gpu(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        self.run_traced(VkForwardInput::Embd(x_in), start_pos, backend_label)
    }

    pub fn trace_prefill_tokens_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        self.run_traced(VkForwardInput::Tokens(tokens), start_pos, backend_label)
    }

    pub fn download_kv_range(
        &mut self,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if self.model.layers.is_empty() {
            return Ok(());
        }
        self.kv
            .download_range_to_cpu(&self.ctx, cpu_kv, start_pos, count)
    }

    pub fn upload_kv_range(
        &mut self,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if self.model.layers.is_empty() {
            return Ok(());
        }
        self.kv
            .upload_range_from_cpu(&self.ctx, cpu_kv, start_pos, count)
    }

    pub fn read_hidden_range(
        &mut self,
        start_tok: usize,
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let d = self.cfg.d_model;
        if out.len() != count * d {
            return Err(AppError::ShapeMismatch {
                tensor: "vk.read_hidden".into(),
                expected: vec![count * d],
                got: vec![out.len()],
            });
        }
        if count == 0 {
            return Ok(());
        }
        let byte_off = start_tok * d * F32_BYTES;
        let bytes = count * d * F32_BYTES;
        self.staging_host_bytes.resize(bytes, 0);
        if self.x_buf.is_host_cached() {
            self.x_buf
                .read_bytes_at(byte_off, &mut self.staging_host_bytes[..bytes])?;
        } else if let Some(ref stg) = self.hidden_staging {
            self.ctx.submit_one_shot(|dev, cmd| {
                let reg = [vk::BufferCopy::default()
                    .src_offset(byte_off as u64)
                    .dst_offset(0)
                    .size(bytes as u64)];
                // SAFETY: copy hidden slice sang staging cho GPU rời.
                unsafe {
                    dev.cmd_copy_buffer(cmd, self.x_buf.handle(), stg.handle(), &reg);
                }
            })?;
            stg.read_bytes_at(0, &mut self.staging_host_bytes[..bytes])?;
        } else {
            return Err(AppError::Gpu("thiếu hidden_staging cho GPU rời".into()));
        }
        bytes_to_f32_slice(&self.staging_host_bytes[..bytes], out)
    }
}
