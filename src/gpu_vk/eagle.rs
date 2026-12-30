//! Đường chạy GPU Native Vulkan cho bộ nháp 1 tầng EAGLE-3 (`VkEagleDraft`, 0 sửa `.spv`).
//!
//! Tái sử dụng 100% compute shader SPIR-V có sẵn (`embed_tokens`, `rmsnorm`, `rmsnorm_q8_1`,
//! `quantize_q8_1`, `matvec_*_dp4a`, `rope`, `kv_append`, `flash_attn_decode`, `swiglu_q8_1`,
//! `add_inplace`, `argmax_topk_pass1/2`).

use std::sync::Arc;

use ash::vk;

use crate::eagle3::{
    Eagle3Weights, EagleGpuFeatSource, EagleGpuQuant, EagleGpuStepOut, EagleMatrix,
};
use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu_backend::{
    bytes_to_f32_slice, f32_slice_to_bytes, u32_slice_to_bytes, GPU_ARGMAX_MAX_VOCAB,
    GPU_ARGMAX_MAX_WGS, Q8_1_BLOCK_BYTES,
};
use crate::gpu_vk::buffer::{upload_f32_vector, VkMatrix};
use crate::gpu_vk::device::VkContext;
use crate::gpu_vk::kv_cache::VkKvCache;
use crate::gpu_vk::memory::{MemoryPoolKind, VkAllocatedBuffer, VkArenaAllocator};
use crate::gpu_vk::pipelines::{VkPipelines, VK_DESC_BINDINGS};
use crate::kv_cache::{KvMode, KvType};
use crate::model::ModelConfig;
use crate::ops::RopeLayout;

const F32_BYTES: usize = std::mem::size_of::<f32>();
const U32_BYTES: usize = std::mem::size_of::<u32>();
const CAND_ENTRY_BYTES: usize = 2 * std::mem::size_of::<u32>();

#[derive(Clone, Copy)]
struct DualMatSet {
    f32_set: vk::DescriptorSet,
    dp4a_set: vk::DescriptorSet,
}

enum DraftQkvWeights {
    Fused(VkMatrix),
    Split {
        q: VkMatrix,
        k: VkMatrix,
        v: VkMatrix,
    },
}

enum DraftQkvSets {
    Fused(Vec<DualMatSet>),
    Split {
        q: Vec<DualMatSet>,
        k: Vec<DualMatSet>,
        v: Vec<DualMatSet>,
    },
}

/// Phiên thực thi 1 tầng nháp EAGLE-3 trên VRAM Vulkan (`0` sửa shader).
#[allow(dead_code)]
pub struct VkEagleDraft {
    pub draft_cfg: ModelConfig,
    pub d_model: usize,
    pub draft_ffn_len: usize,
    pub draft_vocab: usize,
    pub target_vocab: usize,
    pub quant: EagleGpuQuant,
    pub vram_bytes: u64,
    pos: usize,

    // Trọng số GPU
    fc_fuse: VkMatrix,
    norm_emb: VkAllocatedBuffer,
    norm_feat: VkAllocatedBuffer,
    ffn_norm: VkAllocatedBuffer,
    out_norm: VkAllocatedBuffer,
    qkv: DraftQkvWeights,
    attn_out: VkMatrix,
    gate_up: VkMatrix,
    ffn_down: VkMatrix,
    lm_head: VkMatrix,
    kv: VkKvCache,

    // Buffer trung gian (scratch)
    tok_id_buf: VkAllocatedBuffer,
    fuse_in_buf: VkAllocatedBuffer,
    cur_feat_buf: VkAllocatedBuffer,
    concat_in_buf: VkAllocatedBuffer,
    concat_f32_buf: VkAllocatedBuffer,
    x_buf: VkAllocatedBuffer,
    h_buf: VkAllocatedBuffer,
    q8_buf: VkAllocatedBuffer,
    qkv_buf: VkAllocatedBuffer,
    q_split_buf: Option<VkAllocatedBuffer>,
    k_split_buf: Option<VkAllocatedBuffer>,
    v_split_buf: Option<VkAllocatedBuffer>,
    attn_out_buf: VkAllocatedBuffer,
    attn_proj_buf: VkAllocatedBuffer,
    gate_up_buf: VkAllocatedBuffer,
    ffn_act_buf: VkAllocatedBuffer,
    ffn_out_buf: VkAllocatedBuffer,
    logits_buf: VkAllocatedBuffer,
    cand_stage_buf: VkAllocatedBuffer,
    cand_out_buf: VkAllocatedBuffer,
    dummy_buf: VkAllocatedBuffer,

    // Staging cho GPU rời (nếu không UMA/ReBAR)
    tok_id_staging: Option<VkAllocatedBuffer>,
    fuse_in_staging: Option<VkAllocatedBuffer>,
    emb_in_staging: Option<VkAllocatedBuffer>,
    logits_staging: Option<VkAllocatedBuffer>,
    cand_staging: Option<VkAllocatedBuffer>,

    // Descriptor pool & sets riêng (huỷ rõ ràng qua `destroy()` sau `device_wait_idle`)
    desc_pool: vk::DescriptorPool,
    set_embed: Option<vk::DescriptorSet>,
    target_embed_ty_code: Option<u32>,
    set_quant_fuse: vk::DescriptorSet,
    sets_fc_fuse: Vec<DualMatSet>,
    set_norm_emb_f32: vk::DescriptorSet,
    set_norm_emb_q8: vk::DescriptorSet,
    set_norm_feat_f32: vk::DescriptorSet,
    set_norm_feat_q8: vk::DescriptorSet,
    sets_qkv: DraftQkvSets,
    set_rope_q: vk::DescriptorSet,
    set_rope_k: vk::DescriptorSet,
    set_kv_append: vk::DescriptorSet,
    set_fa_decode: vk::DescriptorSet,
    set_quant_attn_out: vk::DescriptorSet,
    sets_attn_out: Vec<DualMatSet>,
    set_attn_res: vk::DescriptorSet,
    set_ffn_norm_f32: vk::DescriptorSet,
    set_ffn_norm_q8: vk::DescriptorSet,
    sets_gate_up: Vec<DualMatSet>,
    set_swiglu_f32: vk::DescriptorSet,
    set_swiglu_q8: vk::DescriptorSet,
    sets_ffn_down: Vec<DualMatSet>,
    set_ffn_res: vk::DescriptorSet,
    set_out_norm_f32: vk::DescriptorSet,
    set_out_norm_q8: vk::DescriptorSet,
    sets_lm_head: Vec<DualMatSet>,
    set_argmax: vk::DescriptorSet,

    host_bytes: Vec<u8>,
}

fn upload_eagle_matrix(
    arena: &Arc<VkArenaAllocator>,
    mat: &EagleMatrix,
    quant: EagleGpuQuant,
    max_range: usize,
) -> Result<VkMatrix> {
    let (bytes, ty) = mat.to_quant_bytes(quant)?;
    let dims = mat.dims();
    let view = TensorView::with_name(&bytes, &dims, ty, mat.name());
    VkMatrix::upload(arena, &view, max_range)
}

fn upload_eagle_fused(
    arena: &Arc<VkArenaAllocator>,
    label: &str,
    mats: &[&EagleMatrix],
    quant: EagleGpuQuant,
    max_range: usize,
) -> Result<VkMatrix> {
    let mut payloads: Vec<(Vec<u8>, GgmlType, [usize; 2], &'static str)> =
        Vec::with_capacity(mats.len());
    for m in mats {
        let (bytes, ty) = m.to_quant_bytes(quant)?;
        payloads.push((bytes, ty, m.dims(), m.name()));
    }
    let views: Vec<TensorView<'_>> = payloads
        .iter()
        .map(|(b, ty, dims, name)| TensorView::with_name(b, dims, *ty, name))
        .collect();
    let refs: Vec<&TensorView<'_>> = views.iter().collect();
    VkMatrix::upload_fused(arena, label, &refs, max_range)
}

fn align_bytes(n: usize) -> u64 {
    (n.max(16).div_ceil(4) * 4) as u64
}

fn alloc_rw_dev(arena: &Arc<VkArenaAllocator>, bytes: usize) -> Result<VkAllocatedBuffer> {
    arena.allocate_buffer(
        align_bytes(bytes),
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryPoolKind::DeviceLocal,
    )
}

fn alloc_staging(arena: &Arc<VkArenaAllocator>, bytes: usize) -> Result<VkAllocatedBuffer> {
    arena.allocate_buffer(
        align_bytes(bytes),
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryPoolKind::HostStaging,
    )
}

fn alloc_write_set(
    dev: &ash::Device,
    pipelines: &VkPipelines,
    pool: vk::DescriptorPool,
    dummy: &VkAllocatedBuffer,
    bufs: &[&VkAllocatedBuffer],
) -> Result<vk::DescriptorSet> {
    let layouts = [pipelines.desc_set_layout];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: `pool` được cấp dư trước và `desc_set_layout` thuộc `pipelines`.
    let set = unsafe { dev.allocate_descriptor_sets(&info) }
        .map_err(|e| AppError::Gpu(format!("eagle allocate_descriptor_sets thất bại: {e:?}")))?[0];
    pipelines.write_descriptor_set(set, dummy, bufs);
    Ok(set)
}

#[allow(clippy::too_many_arguments)]
fn build_dual_sets(
    dev: &ash::Device,
    pipelines: &VkPipelines,
    pool: vk::DescriptorPool,
    dummy: &VkAllocatedBuffer,
    mat: &VkMatrix,
    x_f32: &VkAllocatedBuffer,
    x_q8: &VkAllocatedBuffer,
    y_f32: &VkAllocatedBuffer,
    y_dp4a: &VkAllocatedBuffer,
) -> Result<Vec<DualMatSet>> {
    let mut out = Vec::with_capacity(mat.slabs.len());
    for slab in &mat.slabs {
        let f32_set = alloc_write_set(dev, pipelines, pool, dummy, &[&slab.buffer, x_f32, y_f32])?;
        let dp4a_set = alloc_write_set(dev, pipelines, pool, dummy, &[&slab.buffer, x_q8, y_dp4a])?;
        out.push(DualMatSet { f32_set, dp4a_set });
    }
    Ok(out)
}

impl VkEagleDraft {
    /// Upload toàn bộ trọng số EAGLE-3 1 tầng + cấp KV cache & descriptor sets trên `arena`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &Arc<VkContext>,
        arena: &Arc<VkArenaAllocator>,
        pipelines: &VkPipelines,
        weights: &Eagle3Weights,
        target_cfg: &ModelConfig,
        max_ctx: usize,
        quant: EagleGpuQuant,
        target_embed_buf: Option<(&VkAllocatedBuffer, u32)>,
    ) -> Result<Self> {
        let draft_cfg = weights.draft_layer_cfg(target_cfg);
        let d = weights.d_model;
        let qw = draft_cfg.q_width();
        let kvw = draft_cfg.kv_width();
        let ff = weights.draft_ffn_len;
        let dv = weights.draft_vocab;
        let qkv_stride = qw + 2 * kvw;
        let max_range = ctx.caps.max_storage_buffer_range.min(usize::MAX as u64) as usize;

        let fc_fuse = upload_eagle_matrix(arena, &weights.fc_fuse, quant, max_range)?;
        let norm_emb = upload_f32_vector(arena, &weights.norm_emb)?;
        let norm_feat = upload_f32_vector(arena, &weights.norm_feat)?;
        let ffn_norm = upload_f32_vector(arena, &weights.ffn_norm)?;
        let out_norm = upload_f32_vector(arena, &weights.out_norm)?;

        let qkv_can_fuse = qkv_stride <= 65535
            && weights.attn_q.dims()[1] == weights.attn_k.dims()[1]
            && weights.attn_k.dims()[1] == weights.attn_v.dims()[1];
        let qkv = if qkv_can_fuse {
            DraftQkvWeights::Fused(upload_eagle_fused(
                arena,
                "eagle3.qkv",
                &[&weights.attn_q, &weights.attn_k, &weights.attn_v],
                quant,
                max_range,
            )?)
        } else {
            DraftQkvWeights::Split {
                q: upload_eagle_matrix(arena, &weights.attn_q, quant, max_range)?,
                k: upload_eagle_matrix(arena, &weights.attn_k, quant, max_range)?,
                v: upload_eagle_matrix(arena, &weights.attn_v, quant, max_range)?,
            }
        };
        let attn_out = upload_eagle_matrix(arena, &weights.attn_out, quant, max_range)?;
        let gate_up = upload_eagle_fused(
            arena,
            "eagle3.gate_up",
            &[&weights.ffn_gate, &weights.ffn_up],
            quant,
            max_range,
        )?;
        let ffn_down = upload_eagle_matrix(arena, &weights.ffn_down, quant, max_range)?;
        let lm_head = upload_eagle_matrix(arena, &weights.lm_head, quant, max_range)?;

        let kv_ty = if kvw.is_multiple_of(2) {
            KvType::F16
        } else {
            KvType::F32
        };
        let kv = VkKvCache::new(
            arena,
            &draft_cfg,
            1,
            max_ctx.max(1),
            kv_ty,
            KvMode::Strict,
            1,
        )?;

        let mut vram_bytes = fc_fuse.total_bytes
            + attn_out.total_bytes
            + gate_up.total_bytes
            + ffn_down.total_bytes
            + lm_head.total_bytes
            + kv.total_bytes
            + ((d * 4 * F32_BYTES) as u64);
        vram_bytes += match &qkv {
            DraftQkvWeights::Fused(m) => m.total_bytes,
            DraftQkvWeights::Split { q, k, v } => q.total_bytes + k.total_bytes + v.total_bytes,
        };

        let max_q8_in = (3 * d).max(qw).max(ff);
        let q8_bytes = max_q8_in.div_ceil(32) * Q8_1_BLOCK_BYTES;

        let tok_id_buf = alloc_rw_dev(arena, 16)?;
        let fuse_in_buf = alloc_rw_dev(arena, 3 * d * F32_BYTES)?;
        let cur_feat_buf = alloc_rw_dev(arena, d * F32_BYTES)?;
        let concat_in_buf = alloc_rw_dev(arena, 2 * d * F32_BYTES)?;
        let concat_f32_buf = alloc_rw_dev(arena, 2 * d * F32_BYTES)?;
        let x_buf = alloc_rw_dev(arena, d * F32_BYTES)?;
        let h_buf = alloc_rw_dev(arena, d * F32_BYTES)?;
        let q8_buf = alloc_rw_dev(arena, q8_bytes)?;
        let qkv_buf = alloc_rw_dev(arena, qkv_stride * F32_BYTES)?;
        let (q_split_buf, k_split_buf, v_split_buf) = match &qkv {
            DraftQkvWeights::Fused(_) => (None, None, None),
            DraftQkvWeights::Split { .. } => (
                Some(alloc_rw_dev(arena, qw * F32_BYTES)?),
                Some(alloc_rw_dev(arena, kvw * F32_BYTES)?),
                Some(alloc_rw_dev(arena, kvw * F32_BYTES)?),
            ),
        };
        let attn_out_buf = alloc_rw_dev(arena, qw * F32_BYTES)?;
        let attn_proj_buf = alloc_rw_dev(arena, d * F32_BYTES)?;
        let gate_up_buf = alloc_rw_dev(arena, 2 * ff * F32_BYTES)?;
        let ffn_act_buf = alloc_rw_dev(arena, ff * F32_BYTES)?;
        let ffn_out_buf = alloc_rw_dev(arena, d * F32_BYTES)?;
        let logits_buf = alloc_rw_dev(arena, dv * F32_BYTES)?;
        let cand_stage_buf = alloc_rw_dev(arena, GPU_ARGMAX_MAX_WGS * CAND_ENTRY_BYTES)?;
        let cand_out_buf = alloc_rw_dev(arena, 16)?;
        let dummy_buf = alloc_rw_dev(arena, 16)?;

        let tok_id_staging = if tok_id_buf.is_host_mapped() {
            None
        } else {
            Some(alloc_staging(arena, 16)?)
        };
        let fuse_in_staging = if fuse_in_buf.is_host_mapped() {
            None
        } else {
            Some(alloc_staging(arena, 3 * d * F32_BYTES)?)
        };
        let emb_in_staging = if concat_in_buf.is_host_mapped() {
            None
        } else {
            Some(alloc_staging(arena, d * F32_BYTES)?)
        };
        let logits_staging = if logits_buf.is_host_cached() {
            None
        } else {
            Some(alloc_staging(arena, dv * F32_BYTES)?)
        };
        let cand_staging = if cand_out_buf.is_host_cached() {
            None
        } else {
            Some(alloc_staging(arena, 16)?)
        };

        let qkv_slabs = match &qkv {
            DraftQkvWeights::Fused(m) => m.slabs.len(),
            DraftQkvWeights::Split { q, k, v } => q.slabs.len() + k.slabs.len() + v.slabs.len(),
        };
        let dual_count = fc_fuse.slabs.len()
            + qkv_slabs
            + attn_out.slabs.len()
            + gate_up.slabs.len()
            + ffn_down.slabs.len()
            + lm_head.slabs.len();
        let total_sets = (dual_count * 2 + 24).max(32);
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((total_sets * VK_DESC_BINDINGS) as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(total_sets as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: `desc_pool` được huỷ trong `VkEagleDraft::destroy` sau `device_wait_idle()`.
        let desc_pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| AppError::Gpu(format!("eagle create_descriptor_pool thất bại: {e:?}")))?;

        let init_res = (|| -> Result<Self> {
            let dev = &ctx.device;
            let (set_embed, target_embed_ty_code) = match target_embed_buf {
                Some((t_buf, code)) => (
                    Some(alloc_write_set(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        &[&tok_id_buf, t_buf, &concat_in_buf],
                    )?),
                    Some(code),
                ),
                None => (None, None),
            };
            let set_quant_fuse = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&fuse_in_buf, &q8_buf],
            )?;
            let sets_fc_fuse = build_dual_sets(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &fc_fuse,
                &fuse_in_buf,
                &q8_buf,
                &cur_feat_buf,
                &cur_feat_buf,
            )?;
            let set_norm_emb_f32 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&concat_in_buf, &dummy_buf, &norm_emb, &concat_f32_buf],
            )?;
            let set_norm_emb_q8 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[
                    &concat_in_buf,
                    &dummy_buf,
                    &norm_emb,
                    &concat_f32_buf,
                    &q8_buf,
                ],
            )?;
            let set_norm_feat_f32 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&concat_in_buf, &dummy_buf, &norm_feat, &concat_f32_buf],
            )?;
            let set_norm_feat_q8 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[
                    &concat_in_buf,
                    &dummy_buf,
                    &norm_feat,
                    &concat_f32_buf,
                    &q8_buf,
                ],
            )?;

            let (sets_qkv, set_rope_q, set_rope_k, set_kv_append, set_fa_decode) = match &qkv {
                DraftQkvWeights::Fused(m) => {
                    let sq = build_dual_sets(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        m,
                        &concat_f32_buf,
                        &q8_buf,
                        &qkv_buf,
                        &qkv_buf,
                    )?;
                    let rq = alloc_write_set(dev, pipelines, desc_pool, &dummy_buf, &[&qkv_buf])?;
                    let rk = rq;
                    let kva = alloc_write_set(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        &[
                            &qkv_buf,
                            &qkv_buf,
                            &kv.k_buf,
                            &kv.v_buf,
                            &kv.k_scales,
                            &kv.v_scales,
                        ],
                    )?;
                    let fa = alloc_write_set(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        &[
                            &qkv_buf,
                            &kv.k_buf,
                            &kv.v_buf,
                            &kv.k_scales,
                            &kv.v_scales,
                            &attn_out_buf,
                            &q8_buf,
                        ],
                    )?;
                    (DraftQkvSets::Fused(sq), rq, rk, kva, fa)
                }
                DraftQkvWeights::Split { q, k, v } => {
                    let qb = q_split_buf.as_ref().unwrap();
                    let kb = k_split_buf.as_ref().unwrap();
                    let vb = v_split_buf.as_ref().unwrap();
                    let sq = build_dual_sets(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        q,
                        &concat_f32_buf,
                        &q8_buf,
                        qb,
                        qb,
                    )?;
                    let sk = build_dual_sets(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        k,
                        &concat_f32_buf,
                        &q8_buf,
                        kb,
                        kb,
                    )?;
                    let sv = build_dual_sets(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        v,
                        &concat_f32_buf,
                        &q8_buf,
                        vb,
                        vb,
                    )?;
                    let rq = alloc_write_set(dev, pipelines, desc_pool, &dummy_buf, &[qb])?;
                    let rk = alloc_write_set(dev, pipelines, desc_pool, &dummy_buf, &[kb])?;
                    let kva = alloc_write_set(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        &[kb, vb, &kv.k_buf, &kv.v_buf, &kv.k_scales, &kv.v_scales],
                    )?;
                    let fa = alloc_write_set(
                        dev,
                        pipelines,
                        desc_pool,
                        &dummy_buf,
                        &[
                            qb,
                            &kv.k_buf,
                            &kv.v_buf,
                            &kv.k_scales,
                            &kv.v_scales,
                            &attn_out_buf,
                            &q8_buf,
                        ],
                    )?;
                    (
                        DraftQkvSets::Split {
                            q: sq,
                            k: sk,
                            v: sv,
                        },
                        rq,
                        rk,
                        kva,
                        fa,
                    )
                }
            };

            let set_quant_attn_out = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&attn_out_buf, &q8_buf],
            )?;
            let sets_attn_out = build_dual_sets(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &attn_out,
                &attn_out_buf,
                &q8_buf,
                &attn_proj_buf,
                &x_buf,
            )?;
            let set_attn_res = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&x_buf, &attn_proj_buf],
            )?;
            let set_ffn_norm_f32 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&attn_proj_buf, &x_buf, &ffn_norm, &h_buf],
            )?;
            let set_ffn_norm_q8 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&attn_proj_buf, &x_buf, &ffn_norm, &h_buf, &q8_buf],
            )?;
            let sets_gate_up = build_dual_sets(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &gate_up,
                &h_buf,
                &q8_buf,
                &gate_up_buf,
                &gate_up_buf,
            )?;
            let set_swiglu_f32 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&ffn_act_buf, &gate_up_buf, &dummy_buf],
            )?;
            let set_swiglu_q8 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&ffn_act_buf, &gate_up_buf, &q8_buf],
            )?;
            let sets_ffn_down = build_dual_sets(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &ffn_down,
                &ffn_act_buf,
                &q8_buf,
                &ffn_out_buf,
                &x_buf,
            )?;
            let set_ffn_res = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&x_buf, &ffn_out_buf],
            )?;
            let set_out_norm_f32 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&ffn_out_buf, &x_buf, &out_norm, &h_buf],
            )?;
            let set_out_norm_q8 = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&ffn_out_buf, &x_buf, &out_norm, &h_buf, &q8_buf],
            )?;
            let sets_lm_head = build_dual_sets(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &lm_head,
                &h_buf,
                &q8_buf,
                &logits_buf,
                &logits_buf,
            )?;
            let set_argmax = alloc_write_set(
                dev,
                pipelines,
                desc_pool,
                &dummy_buf,
                &[&logits_buf, &cand_stage_buf, &cand_out_buf, &dummy_buf],
            )?;

            Ok(Self {
                draft_cfg,
                d_model: d,
                draft_ffn_len: ff,
                draft_vocab: dv,
                target_vocab: target_cfg.vocab,
                quant,
                vram_bytes,
                pos: 0,
                fc_fuse,
                norm_emb,
                norm_feat,
                ffn_norm,
                out_norm,
                qkv,
                attn_out,
                gate_up,
                ffn_down,
                lm_head,
                kv,
                tok_id_buf,
                fuse_in_buf,
                cur_feat_buf,
                concat_in_buf,
                concat_f32_buf,
                x_buf,
                h_buf,
                q8_buf,
                qkv_buf,
                q_split_buf,
                k_split_buf,
                v_split_buf,
                attn_out_buf,
                attn_proj_buf,
                gate_up_buf,
                ffn_act_buf,
                ffn_out_buf,
                logits_buf,
                cand_stage_buf,
                cand_out_buf,
                dummy_buf,
                tok_id_staging,
                fuse_in_staging,
                emb_in_staging,
                logits_staging,
                cand_staging,
                desc_pool,
                set_embed,
                target_embed_ty_code,
                set_quant_fuse,
                sets_fc_fuse,
                set_norm_emb_f32,
                set_norm_emb_q8,
                set_norm_feat_f32,
                set_norm_feat_q8,
                sets_qkv,
                set_rope_q,
                set_rope_k,
                set_kv_append,
                set_fa_decode,
                set_quant_attn_out,
                sets_attn_out,
                set_attn_res,
                set_ffn_norm_f32,
                set_ffn_norm_q8,
                sets_gate_up,
                set_swiglu_f32,
                set_swiglu_q8,
                sets_ffn_down,
                set_ffn_res,
                set_out_norm_f32,
                set_out_norm_q8,
                sets_lm_head,
                set_argmax,
                host_bytes: Vec::with_capacity((dv * F32_BYTES).max(3 * d * F32_BYTES)),
            })
        })();

        match init_res {
            Ok(s) => Ok(s),
            Err(e) => {
                // SAFETY: chưa có lệnh nào dùng `desc_pool`.
                unsafe { ctx.device.destroy_descriptor_pool(desc_pool, None) };
                Err(e)
            }
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        let _ = self.kv.truncate(0);
        self.pos = 0;
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.pos {
            return Err(AppError::KvPosMismatch {
                expected: self.pos,
                got: new_len,
            });
        }
        self.kv.truncate(new_len)?;
        self.pos = new_len;
        Ok(())
    }

    /// Huỷ `desc_pool` (bắt buộc gọi sau `device_wait_idle()`).
    pub fn destroy(&mut self, dev: &ash::Device) {
        if self.desc_pool != vk::DescriptorPool::null() {
            // SAFETY: `VkSession::drop` đã gọi `device_wait_idle()`.
            unsafe {
                dev.destroy_descriptor_pool(self.desc_pool, None);
            }
            self.desc_pool = vk::DescriptorPool::null();
        }
    }

    fn dispatch(
        dev: &ash::Device,
        pipelines: &VkPipelines,
        cmd: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        push: &[u32],
        groups: (u32, u32, u32),
    ) {
        // SAFETY: `cmd` đang recording, `pipeline` và `set` hợp lệ.
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.pipeline_layout,
                0,
                &[set],
                &[],
            );
        }
        pipelines.push_words(cmd, push);
        // SAFETY: phát dispatch compute hợp lệ.
        unsafe {
            dev.cmd_dispatch(cmd, groups.0.max(1), groups.1.max(1), groups.2.max(1));
        }
    }

    fn dispatch_matvec(
        dev: &ash::Device,
        pipelines: &VkPipelines,
        cmd: vk::CommandBuffer,
        mat: &VkMatrix,
        sets: &[DualMatSet],
        accum_y: bool,
    ) -> Result<()> {
        if pipelines.supports_dp4a(mat.ty) {
            let pipe = pipelines.matvec_pipeline(mat.ty, true)?;
            let rows_per_wg = pipelines.matvec_rows_per_wg(mat.ty, true);
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipe,
                    dual.dp4a_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        0,
                        0,
                        u32::from(accum_y),
                        0,
                        0,
                    ],
                    ((slab.row_count as u32).div_ceil(rows_per_wg), 1, 1),
                );
            }
        } else if matches!(mat.ty, GgmlType::F32 | GgmlType::F16) {
            let pipe = pipelines.matvec_pipeline(mat.ty, false)?;
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipe,
                    dual.f32_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                    ((slab.row_count as u32).div_ceil(4), 1, 1),
                );
            }
        } else {
            let pipe = pipelines.matmul_pipeline(mat.ty, false)?;
            for (slab, dual) in mat.slabs.iter().zip(sets) {
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipe,
                    dual.f32_set,
                    &[
                        mat.in_dim as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        1,
                        0,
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

    fn qkv_all_dp4a(&self, pipelines: &VkPipelines) -> bool {
        match &self.qkv {
            DraftQkvWeights::Fused(m) => pipelines.supports_dp4a(m.ty),
            DraftQkvWeights::Split { q, k, v } => {
                pipelines.supports_dp4a(q.ty)
                    && pipelines.supports_dp4a(k.ty)
                    && pipelines.supports_dp4a(v.ty)
            }
        }
    }

    fn qkv_any_dp4a(&self, pipelines: &VkPipelines) -> bool {
        match &self.qkv {
            DraftQkvWeights::Fused(m) => pipelines.supports_dp4a(m.ty),
            DraftQkvWeights::Split { q, k, v } => {
                pipelines.supports_dp4a(q.ty)
                    || pipelines.supports_dp4a(k.ty)
                    || pipelines.supports_dp4a(v.ty)
            }
        }
    }

    /// Chạy trọn vẹn 1 bước nháp EAGLE-3 trong 1 `vkQueueSubmit2` (0 cấp phát).
    #[allow(clippy::too_many_arguments)]
    pub fn step_token(
        &mut self,
        ctx: &Arc<VkContext>,
        pipelines: &VkPipelines,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        rope_layout: RopeLayout,
        feat_src: EagleGpuFeatSource<'_>,
        target_tap_buf: Option<(vk::Buffer, usize)>,
        tok: u32,
        embd_if_untied: Option<&[f32]>,
        out: EagleGpuStepOut<'_>,
    ) -> Result<()> {
        if self.pos >= self.kv.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: self.pos + 1,
                ctx: self.kv.n_ctx,
            });
        }
        let d = self.d_model;
        let qw = self.draft_cfg.q_width();
        let kvw = self.draft_cfg.kv_width();
        let ff = self.draft_ffn_len;
        let hd = self.draft_cfg.head_dim;
        let qkv_stride = qw + 2 * kvw;
        let eps_bits = self.draft_cfg.rms_eps.to_bits();
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let rope_layout_u32 = match rope_layout {
            RopeLayout::HalfSplit => 0u32,
            RopeLayout::Interleaved => 1u32,
        };
        let dev = &ctx.device;

        // Chuẩn bị upload nhỏ trước khi ghi command buffer.
        let use_gpu_embed = self.set_embed.is_some() && self.target_embed_ty_code.is_some();
        let mut copy_tok_staging = false;
        let mut copy_emb_staging = false;
        if use_gpu_embed {
            u32_slice_to_bytes(&[tok], &mut self.host_bytes);
            if self.tok_id_buf.is_host_mapped() {
                self.tok_id_buf
                    .write_bytes_at(0, &self.host_bytes[..U32_BYTES])?;
            } else if let Some(ref stg) = self.tok_id_staging {
                stg.write_bytes_at(0, &self.host_bytes[..U32_BYTES])?;
                copy_tok_staging = true;
            }
        } else {
            let emb = embd_if_untied.ok_or_else(|| {
                AppError::Gpu("VkEagleDraft thiếu embedding CPU khi model không tied".into())
            })?;
            if emb.len() != d {
                return Err(AppError::ShapeMismatch {
                    tensor: "eagle_gpu.emb".into(),
                    expected: vec![d],
                    got: vec![emb.len()],
                });
            }
            f32_slice_to_bytes(emb, &mut self.host_bytes);
            if self.concat_in_buf.is_host_mapped() {
                self.concat_in_buf
                    .write_bytes_at(0, &self.host_bytes[..d * F32_BYTES])?;
            } else if let Some(ref stg) = self.emb_in_staging {
                stg.write_bytes_at(0, &self.host_bytes[..d * F32_BYTES])?;
                copy_emb_staging = true;
            }
        }

        let mut copy_fuse_staging = false;
        if let EagleGpuFeatSource::CpuFeat3d(f3d) = feat_src {
            if f3d.len() != 3 * d {
                return Err(AppError::ShapeMismatch {
                    tensor: "eagle_gpu.feat_3d".into(),
                    expected: vec![3 * d],
                    got: vec![f3d.len()],
                });
            }
            f32_slice_to_bytes(f3d, &mut self.host_bytes);
            let bytes = 3 * d * F32_BYTES;
            if self.fuse_in_buf.is_host_mapped() {
                self.fuse_in_buf
                    .write_bytes_at(0, &self.host_bytes[..bytes])?;
            } else if let Some(ref stg) = self.fuse_in_staging {
                stg.write_bytes_at(0, &self.host_bytes[..bytes])?;
                copy_fuse_staging = true;
            }
        }

        // SAFETY: reset & begin command buffer 1-submit.
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| AppError::Gpu(format!("eagle reset_cmd thất bại: {e:?}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cmd, &begin)
                .map_err(|e| AppError::Gpu(format!("eagle begin_cmd thất bại: {e:?}")))?;
        }

        let mut did_transfer_pre = false;
        if copy_tok_staging {
            if let Some(ref stg) = self.tok_id_staging {
                let reg = [vk::BufferCopy::default().size(U32_BYTES as u64)];
                // SAFETY: copy token id sang DeviceLocal.
                unsafe {
                    dev.cmd_copy_buffer(cmd, stg.handle(), self.tok_id_buf.handle(), &reg);
                }
                did_transfer_pre = true;
            }
        }
        if copy_emb_staging {
            if let Some(ref stg) = self.emb_in_staging {
                let reg = [vk::BufferCopy::default().size((d * F32_BYTES) as u64)];
                // SAFETY: copy embedding sang `concat_in_buf[0..d]`.
                unsafe {
                    dev.cmd_copy_buffer(cmd, stg.handle(), self.concat_in_buf.handle(), &reg);
                }
                did_transfer_pre = true;
            }
        }
        if copy_fuse_staging {
            if let Some(ref stg) = self.fuse_in_staging {
                let reg = [vk::BufferCopy::default().size((3 * d * F32_BYTES) as u64)];
                // SAFETY: copy feat 3*d sang `fuse_in_buf`.
                unsafe {
                    dev.cmd_copy_buffer(cmd, stg.handle(), self.fuse_in_buf.handle(), &reg);
                }
                did_transfer_pre = true;
            }
        }

        // Copy feature tap trực tiếp trên VRAM nếu nguồn là `TapSlot`.
        let needs_fuse = matches!(
            feat_src,
            EagleGpuFeatSource::TapSlot(_) | EagleGpuFeatSource::CpuFeat3d(_)
        );
        if let EagleGpuFeatSource::TapSlot(slot_idx) = feat_src {
            let (tap_buf, tap_batch) = target_tap_buf.ok_or_else(|| {
                AppError::Gpu("VkEagleDraft thiếu target eagle_tap_buf cho TapSlot".into())
            })?;
            if slot_idx >= tap_batch {
                return Err(AppError::InvalidInput(format!(
                    "eagle TapSlot({slot_idx}) vượt tap_batch={tap_batch}"
                )));
            }
            let d_bytes = (d * F32_BYTES) as u64;
            let regs = [
                vk::BufferCopy::default()
                    .src_offset(slot_idx as u64 * d_bytes)
                    .dst_offset(0)
                    .size(d_bytes),
                vk::BufferCopy::default()
                    .src_offset((tap_batch + slot_idx) as u64 * d_bytes)
                    .dst_offset(d_bytes)
                    .size(d_bytes),
                vk::BufferCopy::default()
                    .src_offset((2 * tap_batch + slot_idx) as u64 * d_bytes)
                    .dst_offset(2 * d_bytes)
                    .size(d_bytes),
            ];
            // SAFETY: `tap_buf` giữ đủ `3 * tap_batch * d * 4` byte từ lượt forward gần nhất của target.
            unsafe {
                dev.cmd_copy_buffer(cmd, tap_buf, self.fuse_in_buf.handle(), &regs);
            }
            did_transfer_pre = true;
        }

        if did_transfer_pre {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            // SAFETY: sync copy đầu bước trước dispatch compute.
            unsafe { dev.cmd_pipeline_barrier2(cmd, &dep) };
        }

        // 1) Nếu cần `fc_fuse`: lượng tử `fuse_in_buf` -> `q8_buf` (nếu dp4a) rồi nhân vào `cur_feat_buf`.
        if needs_fuse {
            if pipelines.supports_dp4a(self.fc_fuse.ty) {
                let n_blk = (3 * d / 32) as u32;
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipelines.quantize_q8_1,
                    self.set_quant_fuse,
                    &[n_blk, 0, 0, 0],
                    (n_blk.div_ceil(8), 1, 1),
                );
                pipelines.barrier_compute_rw(cmd);
            }
            Self::dispatch_matvec(
                dev,
                pipelines,
                cmd,
                &self.fc_fuse,
                &self.sets_fc_fuse,
                false,
            )?;
            pipelines.barrier_compute_rw(cmd);
        }

        // 2) Copy `prev_feat` vào cả `x_buf` (residual) và `concat_in_buf[d..2*d]`.
        let d_bytes = (d * F32_BYTES) as u64;
        let mb_c2t = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let mb_t2c = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        // SAFETY: copy feature vào `x_buf` và nửa sau `concat_in_buf`.
        unsafe {
            match feat_src {
                EagleGpuFeatSource::PrevHidden => {
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb_c2t);
                    dev.cmd_pipeline_barrier2(cmd, &dep);
                    let r = [vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(d_bytes)
                        .size(d_bytes)];
                    dev.cmd_copy_buffer(cmd, self.x_buf.handle(), self.concat_in_buf.handle(), &r);
                }
                EagleGpuFeatSource::CurFeat
                | EagleGpuFeatSource::TapSlot(_)
                | EagleGpuFeatSource::CpuFeat3d(_) => {
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb_c2t);
                    dev.cmd_pipeline_barrier2(cmd, &dep);
                    let r_x = [vk::BufferCopy::default().size(d_bytes)];
                    let r_c = [vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(d_bytes)
                        .size(d_bytes)];
                    dev.cmd_copy_buffer(cmd, self.cur_feat_buf.handle(), self.x_buf.handle(), &r_x);
                    dev.cmd_copy_buffer(
                        cmd,
                        self.cur_feat_buf.handle(),
                        self.concat_in_buf.handle(),
                        &r_c,
                    );
                }
            }
            let dep = vk::DependencyInfo::default().memory_barriers(&mb_t2c);
            dev.cmd_pipeline_barrier2(cmd, &dep);
        }

        // 3) GPU embedding lookup (nếu model tied) -> `concat_in_buf[0..d]`.
        if let (Some(set_emb), Some(ty_code)) = (self.set_embed, self.target_embed_ty_code) {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.embed_tokens,
                set_emb,
                &[1u32, d as u32, self.target_vocab as u32, ty_code],
                (1, 1, 1),
            );
            pipelines.barrier_compute_rw(cmd);
        }

        // 4) Dual RMSNorm: `norm_emb(concat_in[0..d])` + `norm_feat(concat_in[d..2*d])`.
        let qkv_any_dp4a = self.qkv_any_dp4a(pipelines);
        let qkv_all_dp4a = self.qkv_all_dp4a(pipelines);
        if qkv_any_dp4a {
            let skip_f32 = if qkv_all_dp4a { 4u32 } else { 0u32 };
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm_q8_1,
                self.set_norm_emb_q8,
                &[1u32, d as u32, skip_f32, eps_bits, 0u32],
                (1, 1, 1),
            );
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm_q8_1,
                self.set_norm_feat_q8,
                &[2u32, d as u32, skip_f32, eps_bits, 1u32],
                (1, 1, 1),
            );
        } else {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm,
                self.set_norm_emb_f32,
                &[1u32, d as u32, 0u32, eps_bits, 0u32, 0u32],
                (1, 1, 1),
            );
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm,
                self.set_norm_feat_f32,
                &[2u32, d as u32, 0u32, eps_bits, 0u32, 1u32],
                (1, 1, 1),
            );
        }
        pipelines.barrier_compute_rw(cmd);

        // 5) QKV projection.
        let is_qkv_fused = matches!(&self.qkv, DraftQkvWeights::Fused(_));
        match (&self.qkv, &self.sets_qkv) {
            (DraftQkvWeights::Fused(m), DraftQkvSets::Fused(s)) => {
                Self::dispatch_matvec(dev, pipelines, cmd, m, s, false)?;
            }
            (
                DraftQkvWeights::Split { q, k, v },
                DraftQkvSets::Split {
                    q: sq,
                    k: sk,
                    v: sv,
                },
            ) => {
                Self::dispatch_matvec(dev, pipelines, cmd, q, sq, false)?;
                Self::dispatch_matvec(dev, pipelines, cmd, k, sk, false)?;
                Self::dispatch_matvec(dev, pipelines, cmd, v, sv, false)?;
            }
            _ => unreachable!(),
        }
        pipelines.barrier_compute_rw(cmd);

        // 6) RoPE Q & K + KV append.
        let rope_q_stride = if is_qkv_fused { qkv_stride } else { qw };
        let rope_k_stride = if is_qkv_fused { qkv_stride } else { kvw };
        let rope_k_off = if is_qkv_fused { qw } else { 0 };
        Self::dispatch(
            dev,
            pipelines,
            cmd,
            pipelines.rope,
            self.set_rope_q,
            &[
                1u32,
                self.draft_cfg.n_heads as u32,
                hd as u32,
                self.draft_cfg.rope_dim as u32,
                rope_q_stride as u32,
                0u32,
                rope_layout_u32,
                self.pos as u32,
                self.draft_cfg.rope_theta.to_bits(),
            ],
            (self.draft_cfg.n_heads as u32, 1, 1),
        );
        Self::dispatch(
            dev,
            pipelines,
            cmd,
            pipelines.rope,
            self.set_rope_k,
            &[
                1u32,
                self.draft_cfg.n_kv_heads as u32,
                hd as u32,
                self.draft_cfg.rope_dim as u32,
                rope_k_stride as u32,
                rope_k_off as u32,
                rope_layout_u32,
                self.pos as u32,
                self.draft_cfg.rope_theta.to_bits(),
            ],
            (self.draft_cfg.n_kv_heads as u32, 1, 1),
        );
        pipelines.barrier_compute_rw(cmd);

        let kv_ty_flag = if is_qkv_fused {
            self.kv.kv_type_code() | 4u32
        } else {
            self.kv.kv_type_code()
        };
        let kv_pad = if is_qkv_fused {
            (qkv_stride as u32 & 0xFFFF) | ((qw as u32) << 16)
        } else {
            0u32
        };
        Self::dispatch(
            dev,
            pipelines,
            cmd,
            pipelines.kv_append,
            self.set_kv_append,
            &[
                0u32,
                self.pos as u32,
                1u32,
                self.kv.n_ctx as u32,
                self.draft_cfg.n_kv_heads as u32,
                hd as u32,
                kv_ty_flag,
                kv_pad,
            ],
            (self.draft_cfg.n_kv_heads as u32, 1, 1),
        );
        pipelines.barrier_compute_rw(cmd);

        // 7) Flash-Attention Decode + Attention Out (MUL_MAT_ADD nếu dp4a).
        let wo_dp4a = pipelines.supports_dp4a(self.attn_out.ty);
        let fa_fused_q8 = wo_dp4a && hd.is_multiple_of(32) && hd <= 256;
        Self::dispatch(
            dev,
            pipelines,
            cmd,
            pipelines.flash_attn_decode,
            self.set_fa_decode,
            &[
                0u32,
                self.pos as u32,
                1u32,
                self.kv.n_ctx as u32,
                self.draft_cfg.n_heads as u32,
                self.draft_cfg.n_kv_heads as u32,
                hd as u32,
                self.kv.kv_type_code(),
                attn_scale.to_bits(),
                if is_qkv_fused {
                    qkv_stride as u32
                } else {
                    0u32
                },
                0u32,
                if fa_fused_q8 { 2u32 } else { 0u32 },
            ],
            (self.draft_cfg.n_heads as u32, 1, 1),
        );
        pipelines.barrier_compute_rw(cmd);

        if wo_dp4a && !fa_fused_q8 {
            let n_blk = (qw / 32) as u32;
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.quantize_q8_1,
                self.set_quant_attn_out,
                &[n_blk, 0, 0, 0],
                (n_blk.div_ceil(8), 1, 1),
            );
            pipelines.barrier_compute_rw(cmd);
        }
        Self::dispatch_matvec(
            dev,
            pipelines,
            cmd,
            &self.attn_out,
            &self.sets_attn_out,
            wo_dp4a,
        )?;
        pipelines.barrier_compute_rw(cmd);
        if !wo_dp4a {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.add_inplace,
                self.set_attn_res,
                &[d as u32, 0, 0, 0],
                ((d as u32).div_ceil(256), 1, 1),
            );
            pipelines.barrier_compute_rw(cmd);
        }

        // 8) FFN norm -> Gate+Up -> SwiGLU -> Down (MUL_MAT_ADD nếu dp4a).
        let ffn_dp4a = pipelines.supports_dp4a(self.gate_up.ty);
        if ffn_dp4a {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm_q8_1,
                self.set_ffn_norm_q8,
                &[1u32, d as u32, 6u32, eps_bits, 0u32],
                (1, 1, 1),
            );
        } else {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.rmsnorm,
                self.set_ffn_norm_f32,
                &[1u32, d as u32, 3u32, eps_bits, 0u32, 0u32],
                (1, 1, 1),
            );
        }
        pipelines.barrier_compute_rw(cmd);

        Self::dispatch_matvec(
            dev,
            pipelines,
            cmd,
            &self.gate_up,
            &self.sets_gate_up,
            false,
        )?;
        pipelines.barrier_compute_rw(cmd);

        let down_dp4a = pipelines.supports_dp4a(self.ffn_down.ty) && ff.is_multiple_of(32);
        if down_dp4a {
            let n_blk = (ff / 32) as u32;
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.swiglu_q8_1,
                self.set_swiglu_q8,
                &[ff as u32, ff as u32, 0u32, 0u32],
                (n_blk.div_ceil(8), 1, 1),
            );
        } else {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.swiglu,
                self.set_swiglu_f32,
                &[ff as u32, ff as u32, 0u32, 0u32],
                ((ff as u32).div_ceil(256), 1, 1),
            );
        }
        pipelines.barrier_compute_rw(cmd);

        Self::dispatch_matvec(
            dev,
            pipelines,
            cmd,
            &self.ffn_down,
            &self.sets_ffn_down,
            down_dp4a,
        )?;
        pipelines.barrier_compute_rw(cmd);
        if !down_dp4a {
            Self::dispatch(
                dev,
                pipelines,
                cmd,
                pipelines.add_inplace,
                self.set_ffn_res,
                &[d as u32, 0, 0, 0],
                ((d as u32).div_ceil(256), 1, 1),
            );
            pipelines.barrier_compute_rw(cmd);
        }

        // 9) Optional `out_norm` + `lm_head` + `argmax_topk(top_k=1)`.
        match out {
            EagleGpuStepOut::None => {
                pipelines.barrier_compute_to_readback(cmd);
                // SAFETY: kết thúc recording trước khi submit.
                unsafe { dev.end_command_buffer(cmd) }
                    .map_err(|e| AppError::Gpu(format!("eagle end_cmd thất bại: {e:?}")))?;
                submit_wait(ctx, cmd, fence)?;
            }
            EagleGpuStepOut::Argmax(out_idx) => {
                if self.draft_vocab > GPU_ARGMAX_MAX_VOCAB {
                    return Err(AppError::Gpu(format!(
                        "draft_vocab={} vượt giới hạn GPU argmax ({GPU_ARGMAX_MAX_VOCAB})",
                        self.draft_vocab
                    )));
                }
                let head_dp4a = pipelines.supports_dp4a(self.lm_head.ty);
                if head_dp4a {
                    Self::dispatch(
                        dev,
                        pipelines,
                        cmd,
                        pipelines.rmsnorm_q8_1,
                        self.set_out_norm_q8,
                        &[1u32, d as u32, 6u32, eps_bits, 0u32],
                        (1, 1, 1),
                    );
                } else {
                    Self::dispatch(
                        dev,
                        pipelines,
                        cmd,
                        pipelines.rmsnorm,
                        self.set_out_norm_f32,
                        &[1u32, d as u32, 3u32, eps_bits, 0u32, 0u32],
                        (1, 1, 1),
                    );
                }
                pipelines.barrier_compute_rw(cmd);
                Self::dispatch_matvec(
                    dev,
                    pipelines,
                    cmd,
                    &self.lm_head,
                    &self.sets_lm_head,
                    false,
                )?;
                pipelines.barrier_compute_rw(cmd);

                let n_wg = self.draft_vocab.div_ceil(256).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipelines.argmax_topk_pass1,
                    self.set_argmax,
                    &[self.draft_vocab as u32, 1u32, n_wg, 0u32],
                    (n_wg, 1, 1),
                );
                pipelines.barrier_compute_rw(cmd);
                Self::dispatch(
                    dev,
                    pipelines,
                    cmd,
                    pipelines.argmax_topk_pass2,
                    self.set_argmax,
                    &[self.draft_vocab as u32, 1u32, n_wg, 1u32],
                    (1, 1, 1),
                );
                pipelines.barrier_compute_to_readback(cmd);
                if let Some(ref stg) = self.cand_staging {
                    let reg = [vk::BufferCopy::default().size(CAND_ENTRY_BYTES as u64)];
                    // SAFETY: copy 8 byte argmax về staging.
                    unsafe {
                        dev.cmd_copy_buffer(cmd, self.cand_out_buf.handle(), stg.handle(), &reg);
                    }
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                    // SAFETY: sync transfer -> host.
                    unsafe { dev.cmd_pipeline_barrier2(cmd, &dep) };
                }
                // SAFETY: kết thúc recording trước submit.
                unsafe { dev.end_command_buffer(cmd) }
                    .map_err(|e| AppError::Gpu(format!("eagle end_cmd thất bại: {e:?}")))?;
                submit_wait(ctx, cmd, fence)?;
                let mut raw = [0u8; CAND_ENTRY_BYTES];
                let src = self.cand_staging.as_ref().unwrap_or(&self.cand_out_buf);
                src.read_bytes_at(0, &mut raw)?;
                let idx = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                *out_idx = if idx == u32::MAX { 0 } else { idx };
            }
            EagleGpuStepOut::FullLogits(out_logits) => {
                if out_logits.len() != self.draft_vocab {
                    return Err(AppError::ShapeMismatch {
                        tensor: "eagle_gpu.logits".into(),
                        expected: vec![self.draft_vocab],
                        got: vec![out_logits.len()],
                    });
                }
                let head_dp4a = pipelines.supports_dp4a(self.lm_head.ty);
                if head_dp4a {
                    Self::dispatch(
                        dev,
                        pipelines,
                        cmd,
                        pipelines.rmsnorm_q8_1,
                        self.set_out_norm_q8,
                        &[1u32, d as u32, 6u32, eps_bits, 0u32],
                        (1, 1, 1),
                    );
                } else {
                    Self::dispatch(
                        dev,
                        pipelines,
                        cmd,
                        pipelines.rmsnorm,
                        self.set_out_norm_f32,
                        &[1u32, d as u32, 3u32, eps_bits, 0u32, 0u32],
                        (1, 1, 1),
                    );
                }
                pipelines.barrier_compute_rw(cmd);
                Self::dispatch_matvec(
                    dev,
                    pipelines,
                    cmd,
                    &self.lm_head,
                    &self.sets_lm_head,
                    false,
                )?;
                pipelines.barrier_compute_to_readback(cmd);
                let bytes = self.draft_vocab * F32_BYTES;
                if let Some(ref stg) = self.logits_staging {
                    let reg = [vk::BufferCopy::default().size(bytes as u64)];
                    // SAFETY: copy full draft logits về staging.
                    unsafe {
                        dev.cmd_copy_buffer(cmd, self.logits_buf.handle(), stg.handle(), &reg);
                    }
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                    // SAFETY: sync transfer -> host.
                    unsafe { dev.cmd_pipeline_barrier2(cmd, &dep) };
                }
                // SAFETY: kết thúc recording trước submit.
                unsafe { dev.end_command_buffer(cmd) }
                    .map_err(|e| AppError::Gpu(format!("eagle end_cmd thất bại: {e:?}")))?;
                submit_wait(ctx, cmd, fence)?;
                self.host_bytes.resize(bytes, 0);
                let src = self.logits_staging.as_ref().unwrap_or(&self.logits_buf);
                src.read_bytes_at(0, &mut self.host_bytes[..bytes])?;
                bytes_to_f32_slice(&self.host_bytes[..bytes], out_logits)?;
            }
        }

        self.pos += 1;
        Ok(())
    }
}

fn submit_wait(ctx: &VkContext, cmd: vk::CommandBuffer, fence: vk::Fence) -> Result<()> {
    let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
    let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
    let fences = [fence];
    // SAFETY: giữ `queue_lock`, reset fence, `queue_submit2` rồi chờ hoàn tất.
    unsafe {
        let _guard = ctx.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        ctx.device
            .reset_fences(&fences)
            .map_err(|e| AppError::Gpu(format!("eagle reset_fences thất bại: {e:?}")))?;
        ctx.device
            .queue_submit2(ctx.queue, &submits, fence)
            .map_err(|e| AppError::Gpu(format!("eagle queue_submit2 thất bại: {e:?}")))?;
        ctx.device
            .wait_for_fences(&fences, true, u64::MAX)
            .map_err(|e| AppError::Gpu(format!("eagle wait_for_fences thất bại: {e:?}")))?;
    }
    Ok(())
}
