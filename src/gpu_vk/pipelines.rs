//! Quản lý `VkDescriptorSetLayout`, `VkPipelineLayout`, các `VkPipeline` SPIR-V nhúng sẵn
//! và helper điều phối compute (`docs/B-v7-spec.md §4.1–4.5`).

use std::sync::Arc;

use ash::vk;

use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_vk::device::{VkCaps, VkContext};
use crate::gpu_vk::memory::VkAllocatedBuffer;

/// Số binding storage buffer cố định trong unified `VkDescriptorSetLayout`.
pub const VK_DESC_BINDINGS: usize = 8;

/// Kích thước Push Constant thống nhất cho toàn bộ compute shader Vulkan (64 B = 16 × u32).
pub const VK_PUSH_CONSTANT_BYTES: u32 = 64;

const SPV_EMBED_TOKENS: &[u8] = include_bytes!("shaders/spv/embed_tokens.spv");
const SPV_RMSNORM: &[u8] = include_bytes!("shaders/spv/rmsnorm.spv");
const SPV_RMSNORM_Q8_1: &[u8] = include_bytes!("shaders/spv/rmsnorm_q8_1.spv");
const SPV_QUANTIZE_Q8_1: &[u8] = include_bytes!("shaders/spv/quantize_q8_1.spv");
const SPV_SWIGLU: &[u8] = include_bytes!("shaders/spv/swiglu.spv");
const SPV_SWIGLU_Q8_1: &[u8] = include_bytes!("shaders/spv/swiglu_q8_1.spv");
const SPV_ADD_INPLACE: &[u8] = include_bytes!("shaders/spv/add_inplace.spv");
const SPV_QK_NORM_ROPE: &[u8] = include_bytes!("shaders/spv/qk_norm_rope.spv");
const SPV_ROPE: &[u8] = include_bytes!("shaders/spv/rope.spv");
const SPV_KV_APPEND: &[u8] = include_bytes!("shaders/spv/kv_append.spv");
const SPV_KV_SHIFT_ROPE: &[u8] = include_bytes!("shaders/spv/kv_shift_rope.spv");
const SPV_ARGMAX_TOPK_P1: &[u8] = include_bytes!("shaders/spv/argmax_topk_pass1.spv");
const SPV_ARGMAX_TOPK_P2: &[u8] = include_bytes!("shaders/spv/argmax_topk_pass2.spv");
const SPV_MATMUL_F32: &[u8] = include_bytes!("shaders/spv/matmul_f32.spv");
const SPV_MATMUL_F16_F16: &[u8] = include_bytes!("shaders/spv/matmul_f16_f16.spv");
const SPV_MATMUL_Q8_0_F16: &[u8] = include_bytes!("shaders/spv/matmul_q8_0_f16.spv");
const SPV_MATMUL_Q4_0_F16: &[u8] = include_bytes!("shaders/spv/matmul_q4_0_f16.spv");
const SPV_MATMUL_Q5_0_F16: &[u8] = include_bytes!("shaders/spv/matmul_q5_0_f16.spv");
const SPV_MATMUL_IQ4_NL_F16: &[u8] = include_bytes!("shaders/spv/matmul_iq4_nl_f16.spv");
const SPV_MATMUL_Q4_K_F16: &[u8] = include_bytes!("shaders/spv/matmul_q4_k_f16.spv");
const SPV_MATMUL_Q6_K_F16: &[u8] = include_bytes!("shaders/spv/matmul_q6_k_f16.spv");
const SPV_MATMUL_F16_COOP: &[u8] = include_bytes!("shaders/spv/matmul_f16_coopmat.spv");
const SPV_MATMUL_Q8_0_COOP: &[u8] = include_bytes!("shaders/spv/matmul_q8_0_coopmat.spv");
const SPV_MATMUL_Q4_0_COOP: &[u8] = include_bytes!("shaders/spv/matmul_q4_0_coopmat.spv");
const SPV_MATMUL_Q5_0_COOP: &[u8] = include_bytes!("shaders/spv/matmul_q5_0_coopmat.spv");
const SPV_MATMUL_IQ4_NL_COOP: &[u8] = include_bytes!("shaders/spv/matmul_iq4_nl_coopmat.spv");
const SPV_MATMUL_Q4_K_COOP: &[u8] = include_bytes!("shaders/spv/matmul_q4_k_coopmat.spv");
const SPV_MATMUL_Q6_K_COOP: &[u8] = include_bytes!("shaders/spv/matmul_q6_k_coopmat.spv");
const SPV_MATMUL_F16_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_f16_coopmat_128.spv");
const SPV_MATMUL_Q8_0_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_q8_0_coopmat_128.spv");
const SPV_MATMUL_Q4_0_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_q4_0_coopmat_128.spv");
const SPV_MATMUL_Q5_0_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_q5_0_coopmat_128.spv");
const SPV_MATMUL_IQ4_NL_COOP128: &[u8] =
    include_bytes!("shaders/spv/matmul_iq4_nl_coopmat_128.spv");
const SPV_MATMUL_Q4_K_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_q4_k_coopmat_128.spv");
const SPV_MATMUL_Q6_K_COOP128: &[u8] = include_bytes!("shaders/spv/matmul_q6_k_coopmat_128.spv");
const SPV_MATVEC_F32: &[u8] = include_bytes!("shaders/spv/matvec_f32.spv");
const SPV_MATVEC_F16: &[u8] = include_bytes!("shaders/spv/matvec_f16.spv");
const SPV_MATVEC_Q8_0_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_q8_0_dp4a.spv");
const SPV_MATVEC_Q4_0_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_q4_0_dp4a.spv");
const SPV_MATVEC_Q5_0_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_q5_0_dp4a.spv");
const SPV_MATVEC_IQ4_NL_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_iq4_nl_dp4a.spv");
const SPV_MATVEC_Q4_K_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_q4_k_dp4a.spv");
const SPV_MATVEC_Q6_K_DP4A: &[u8] = include_bytes!("shaders/spv/matvec_q6_k_dp4a.spv");
const SPV_MMQ_SMALL_Q8_0_DP4A: &[u8] = include_bytes!("shaders/spv/mmq_small_q8_0_dp4a.spv");
const SPV_MMQ_SMALL_Q4_0_DP4A: &[u8] = include_bytes!("shaders/spv/mmq_small_q4_0_dp4a.spv");
const SPV_MMQ_SMALL_Q4_K_DP4A: &[u8] = include_bytes!("shaders/spv/mmq_small_q4_k_dp4a.spv");
const SPV_MMQ_SMALL_Q6_K_DP4A: &[u8] = include_bytes!("shaders/spv/mmq_small_q6_k_dp4a.spv");
const SPV_FA_PREFILL: &[u8] = include_bytes!("shaders/spv/flash_attn_prefill.spv");
const SPV_FA_PREFILL_COOP: &[u8] = include_bytes!("shaders/spv/flash_attn_prefill_coopmat.spv");
const SPV_FA_DECODE: &[u8] = include_bytes!("shaders/spv/flash_attn_decode.spv");
const SPV_FA_SPLITK_PART: &[u8] = include_bytes!("shaders/spv/flash_attn_decode_splitk_part.spv");
const SPV_FA_SPLITK_REDUCE: &[u8] =
    include_bytes!("shaders/spv/flash_attn_decode_splitk_reduce.spv");
const SPV_KVBITS_ENCODE: &[u8] = include_bytes!("shaders/spv/kvbits_encode.spv");
const SPV_FA_KVBITS_DECODE: &[u8] = include_bytes!("shaders/spv/flash_attn_kvbits_decode.spv");
const SPV_FA_KVBITS_DECODE_REDUCE: &[u8] =
    include_bytes!("shaders/spv/flash_attn_kvbits_decode_reduce.spv");
const SPV_FA_KVBITS_PREFILL: &[u8] = include_bytes!("shaders/spv/flash_attn_kvbits_prefill.spv");

/// Toàn bộ `VkPipeline` đã biên dịch từ SPIR-V và `VkPipelineLayout` dùng chung.
pub struct VkPipelines {
    ctx: Arc<VkContext>,
    pub desc_set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub embed_tokens: vk::Pipeline,
    pub rmsnorm: vk::Pipeline,
    pub rmsnorm_q8_1: vk::Pipeline,
    pub quantize_q8_1: vk::Pipeline,
    pub swiglu: vk::Pipeline,
    pub swiglu_q8_1: vk::Pipeline,
    pub add_inplace: vk::Pipeline,
    pub qk_norm_rope: vk::Pipeline,
    pub rope: vk::Pipeline,
    pub kv_append: vk::Pipeline,
    pub kv_shift_rope: vk::Pipeline,
    pub argmax_topk_pass1: vk::Pipeline,
    pub argmax_topk_pass2: vk::Pipeline,
    pub matmul_f32: vk::Pipeline,
    pub matmul_f16_f16: vk::Pipeline,
    pub matmul_q8_0_f16: vk::Pipeline,
    pub matmul_q4_0_f16: vk::Pipeline,
    pub matmul_q5_0_f16: vk::Pipeline,
    pub matmul_iq4_nl_f16: vk::Pipeline,
    pub matmul_q4_k_f16: vk::Pipeline,
    pub matmul_q6_k_f16: vk::Pipeline,
    pub matmul_f16_coopmat: Option<vk::Pipeline>,
    pub matmul_q8_0_coopmat: Option<vk::Pipeline>,
    pub matmul_q4_0_coopmat: Option<vk::Pipeline>,
    pub matmul_q5_0_coopmat: Option<vk::Pipeline>,
    pub matmul_iq4_nl_coopmat: Option<vk::Pipeline>,
    pub matmul_q4_k_coopmat: Option<vk::Pipeline>,
    pub matmul_q6_k_coopmat: Option<vk::Pipeline>,
    pub matmul_f16_coopmat_128: Option<vk::Pipeline>,
    pub matmul_q8_0_coopmat_128: Option<vk::Pipeline>,
    pub matmul_q4_0_coopmat_128: Option<vk::Pipeline>,
    pub matmul_q5_0_coopmat_128: Option<vk::Pipeline>,
    pub matmul_iq4_nl_coopmat_128: Option<vk::Pipeline>,
    pub matmul_q4_k_coopmat_128: Option<vk::Pipeline>,
    pub matmul_q6_k_coopmat_128: Option<vk::Pipeline>,
    pub matvec_f32: vk::Pipeline,
    pub matvec_f16: vk::Pipeline,
    pub matvec_q8_0_dp4a: Option<vk::Pipeline>,
    pub matvec_q4_0_dp4a: Option<vk::Pipeline>,
    pub matvec_q5_0_dp4a: Option<vk::Pipeline>,
    pub matvec_iq4_nl_dp4a: Option<vk::Pipeline>,
    pub matvec_q4_k_dp4a: Option<vk::Pipeline>,
    pub matvec_q6_k_dp4a: Option<vk::Pipeline>,
    pub mmq_small_q8_0_dp4a: Option<vk::Pipeline>,
    pub mmq_small_q4_0_dp4a: Option<vk::Pipeline>,
    pub mmq_small_q4_k_dp4a: Option<vk::Pipeline>,
    pub mmq_small_q6_k_dp4a: Option<vk::Pipeline>,
    pub flash_attn_prefill: vk::Pipeline,
    pub flash_attn_prefill_coopmat: Option<vk::Pipeline>,
    pub flash_attn_decode: vk::Pipeline,
    pub flash_attn_splitk_part: vk::Pipeline,
    pub flash_attn_splitk_reduce: vk::Pipeline,
    pub kvbits_encode: vk::Pipeline,
    pub flash_attn_kvbits_decode: vk::Pipeline,
    pub flash_attn_kvbits_decode_reduce: vk::Pipeline,
    pub flash_attn_kvbits_prefill: vk::Pipeline,
}

impl std::fmt::Debug for VkPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkPipelines")
            .field("desc_set_layout", &self.desc_set_layout)
            .field("pipeline_layout", &self.pipeline_layout)
            .finish()
    }
}

impl Drop for VkPipelines {
    fn drop(&mut self) {
        // SAFETY: `VkSession` / caller bảo đảm thiết bị idle trước khi drop `VkPipelines`.
        unsafe {
            let dev = &self.ctx.device;
            for p in [
                self.embed_tokens,
                self.rmsnorm,
                self.rmsnorm_q8_1,
                self.quantize_q8_1,
                self.swiglu,
                self.swiglu_q8_1,
                self.add_inplace,
                self.qk_norm_rope,
                self.rope,
                self.kv_append,
                self.kv_shift_rope,
                self.argmax_topk_pass1,
                self.argmax_topk_pass2,
                self.matmul_f32,
                self.matmul_f16_f16,
                self.matmul_q8_0_f16,
                self.matmul_q4_0_f16,
                self.matmul_q5_0_f16,
                self.matmul_iq4_nl_f16,
                self.matmul_q4_k_f16,
                self.matmul_q6_k_f16,
                self.matmul_f16_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_q8_0_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_q4_0_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_q5_0_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_iq4_nl_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_q4_k_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_q6_k_coopmat.unwrap_or(vk::Pipeline::null()),
                self.matmul_f16_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matmul_q8_0_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matmul_q4_0_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matmul_q5_0_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matmul_iq4_nl_coopmat_128
                    .unwrap_or(vk::Pipeline::null()),
                self.matmul_q4_k_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matmul_q6_k_coopmat_128.unwrap_or(vk::Pipeline::null()),
                self.matvec_f32,
                self.matvec_f16,
                self.matvec_q8_0_dp4a.unwrap_or(vk::Pipeline::null()),
                self.matvec_q4_0_dp4a.unwrap_or(vk::Pipeline::null()),
                self.matvec_q5_0_dp4a.unwrap_or(vk::Pipeline::null()),
                self.matvec_iq4_nl_dp4a.unwrap_or(vk::Pipeline::null()),
                self.matvec_q4_k_dp4a.unwrap_or(vk::Pipeline::null()),
                self.matvec_q6_k_dp4a.unwrap_or(vk::Pipeline::null()),
                self.mmq_small_q8_0_dp4a.unwrap_or(vk::Pipeline::null()),
                self.mmq_small_q4_0_dp4a.unwrap_or(vk::Pipeline::null()),
                self.mmq_small_q4_k_dp4a.unwrap_or(vk::Pipeline::null()),
                self.mmq_small_q6_k_dp4a.unwrap_or(vk::Pipeline::null()),
                self.flash_attn_prefill,
                self.flash_attn_prefill_coopmat
                    .unwrap_or(vk::Pipeline::null()),
                self.flash_attn_decode,
                self.flash_attn_splitk_part,
                self.flash_attn_splitk_reduce,
                self.kvbits_encode,
                self.flash_attn_kvbits_decode,
                self.flash_attn_kvbits_decode_reduce,
                self.flash_attn_kvbits_prefill,
            ] {
                if p != vk::Pipeline::null() {
                    dev.destroy_pipeline(p, None);
                }
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                dev.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.desc_set_layout != vk::DescriptorSetLayout::null() {
                dev.destroy_descriptor_set_layout(self.desc_set_layout, None);
            }
        }
    }
}

fn spv_bytes_to_words(spv: &[u8]) -> Result<Vec<u32>> {
    if spv.is_empty() || !spv.len().is_multiple_of(4) {
        return Err(AppError::Gpu(format!(
            "SPIR-V nhúng có độ dài không hợp lệ: {} byte",
            spv.len()
        )));
    }
    Ok(spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn create_compute_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    spv_bytes: &[u8],
    req_wave32: bool,
    caps: &VkCaps,
    label: &str,
) -> Result<vk::Pipeline> {
    let words = spv_bytes_to_words(spv_bytes)?;
    let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` là SPIR-V 32-bit hợp lệ đã xác thực qua `spirv-val`.
    let module = unsafe { dev.create_shader_module(&mod_info, None) }
        .map_err(|e| AppError::Gpu(format!("vkCreateShaderModule({label}) thất bại: {e:?}")))?;

    struct ModGuard<'a>(&'a ash::Device, vk::ShaderModule);
    impl Drop for ModGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: `ShaderModule` luôn được huỷ sau `create_compute_pipelines`.
            unsafe { self.0.destroy_shader_module(self.1, None) };
        }
    }
    let _guard = ModGuard(dev, module);

    let entry = c"main";
    let mut sg_req =
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);

    let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    if req_wave32 && caps.has_subgroup_size_control && caps.supports_wave32 {
        if caps.has_compute_full_subgroups {
            stage_info =
                stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        stage_info = stage_info.push_next(&mut sg_req);
    }

    let pipe_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(layout)];
    // SAFETY: `module`, `stage_info` (kèm `sg_req` trên stack) và `layout` sống tới hết lệnh gọi.
    let pipes =
        unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None) }
            .map_err(|(_, e)| {
                AppError::Gpu(format!("vkCreateComputePipelines({label}) thất bại: {e:?}"))
            })?;
    Ok(pipes[0])
}

impl VkPipelines {
    pub fn new(ctx: Arc<VkContext>) -> Result<Self> {
        let dev = &ctx.device;
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..VK_DESC_BINDINGS as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: tạo unified `DescriptorSetLayout` 8 storage binding.
        let desc_set_layout = unsafe { dev.create_descriptor_set_layout(&set_layout_info, None) }
            .map_err(|e| {
            AppError::Gpu(format!("create_descriptor_set_layout thất bại: {e:?}"))
        })?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(VK_PUSH_CONSTANT_BYTES)];
        let set_layouts = [desc_set_layout];
        let pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        // SAFETY: `desc_set_layout` và `push_range` hợp lệ trên stack.
        let pipeline_layout = match unsafe { dev.create_pipeline_layout(&pipe_layout_info, None) } {
            Ok(pl) => pl,
            Err(e) => {
                // SAFETY: dọn `desc_set_layout` nếu tạo layout thất bại.
                unsafe { dev.destroy_descriptor_set_layout(desc_set_layout, None) };
                return Err(AppError::Gpu(format!(
                    "create_pipeline_layout thất bại: {e:?}"
                )));
            }
        };

        let mut out = Self {
            ctx: Arc::clone(&ctx),
            desc_set_layout,
            pipeline_layout,
            embed_tokens: vk::Pipeline::null(),
            rmsnorm: vk::Pipeline::null(),
            rmsnorm_q8_1: vk::Pipeline::null(),
            quantize_q8_1: vk::Pipeline::null(),
            swiglu: vk::Pipeline::null(),
            swiglu_q8_1: vk::Pipeline::null(),
            add_inplace: vk::Pipeline::null(),
            qk_norm_rope: vk::Pipeline::null(),
            rope: vk::Pipeline::null(),
            kv_append: vk::Pipeline::null(),
            kv_shift_rope: vk::Pipeline::null(),
            argmax_topk_pass1: vk::Pipeline::null(),
            argmax_topk_pass2: vk::Pipeline::null(),
            matmul_f32: vk::Pipeline::null(),
            matmul_f16_f16: vk::Pipeline::null(),
            matmul_q8_0_f16: vk::Pipeline::null(),
            matmul_q4_0_f16: vk::Pipeline::null(),
            matmul_q5_0_f16: vk::Pipeline::null(),
            matmul_iq4_nl_f16: vk::Pipeline::null(),
            matmul_q4_k_f16: vk::Pipeline::null(),
            matmul_q6_k_f16: vk::Pipeline::null(),
            matmul_f16_coopmat: None,
            matmul_q8_0_coopmat: None,
            matmul_q4_0_coopmat: None,
            matmul_q5_0_coopmat: None,
            matmul_iq4_nl_coopmat: None,
            matmul_q4_k_coopmat: None,
            matmul_q6_k_coopmat: None,
            matmul_f16_coopmat_128: None,
            matmul_q8_0_coopmat_128: None,
            matmul_q4_0_coopmat_128: None,
            matmul_q5_0_coopmat_128: None,
            matmul_iq4_nl_coopmat_128: None,
            matmul_q4_k_coopmat_128: None,
            matmul_q6_k_coopmat_128: None,
            matvec_f32: vk::Pipeline::null(),
            matvec_f16: vk::Pipeline::null(),
            matvec_q8_0_dp4a: None,
            matvec_q4_0_dp4a: None,
            matvec_q5_0_dp4a: None,
            matvec_iq4_nl_dp4a: None,
            matvec_q4_k_dp4a: None,
            matvec_q6_k_dp4a: None,
            mmq_small_q8_0_dp4a: None,
            mmq_small_q4_0_dp4a: None,
            mmq_small_q4_k_dp4a: None,
            mmq_small_q6_k_dp4a: None,
            flash_attn_prefill: vk::Pipeline::null(),
            flash_attn_prefill_coopmat: None,
            flash_attn_decode: vk::Pipeline::null(),
            flash_attn_splitk_part: vk::Pipeline::null(),
            flash_attn_splitk_reduce: vk::Pipeline::null(),
            kvbits_encode: vk::Pipeline::null(),
            flash_attn_kvbits_decode: vk::Pipeline::null(),
            flash_attn_kvbits_decode_reduce: vk::Pipeline::null(),
            flash_attn_kvbits_prefill: vk::Pipeline::null(),
        };

        let caps = &ctx.caps;
        let want_w32 = caps.supports_wave32 && caps.has_subgroup_arithmetic;
        out.embed_tokens = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_EMBED_TOKENS,
            false,
            caps,
            "embed_tokens",
        )?;
        out.rmsnorm =
            create_compute_pipeline(dev, pipeline_layout, SPV_RMSNORM, want_w32, caps, "rmsnorm")?;
        out.rmsnorm_q8_1 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_RMSNORM_Q8_1,
            want_w32,
            caps,
            "rmsnorm_q8_1",
        )?;
        out.quantize_q8_1 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_QUANTIZE_Q8_1,
            want_w32,
            caps,
            "quantize_q8_1",
        )?;
        out.swiglu =
            create_compute_pipeline(dev, pipeline_layout, SPV_SWIGLU, false, caps, "swiglu")?;
        out.swiglu_q8_1 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_SWIGLU_Q8_1,
            want_w32,
            caps,
            "swiglu_q8_1",
        )?;
        out.add_inplace = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_ADD_INPLACE,
            false,
            caps,
            "add_inplace",
        )?;
        out.qk_norm_rope = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_QK_NORM_ROPE,
            want_w32,
            caps,
            "qk_norm_rope",
        )?;
        out.rope = create_compute_pipeline(dev, pipeline_layout, SPV_ROPE, false, caps, "rope")?;
        out.kv_append = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_KV_APPEND,
            false,
            caps,
            "kv_append",
        )?;
        out.kv_shift_rope = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_KV_SHIFT_ROPE,
            false,
            caps,
            "kv_shift_rope",
        )?;
        out.argmax_topk_pass1 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_ARGMAX_TOPK_P1,
            want_w32,
            caps,
            "argmax_topk_pass1",
        )?;
        out.argmax_topk_pass2 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_ARGMAX_TOPK_P2,
            false,
            caps,
            "argmax_topk_pass2",
        )?;
        out.matmul_f32 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_F32,
            false,
            caps,
            "matmul_f32",
        )?;
        out.matmul_f16_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_F16_F16,
            false,
            caps,
            "matmul_f16_f16",
        )?;
        out.matmul_q8_0_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_Q8_0_F16,
            false,
            caps,
            "matmul_q8_0_f16",
        )?;
        out.matmul_q4_0_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_Q4_0_F16,
            false,
            caps,
            "matmul_q4_0_f16",
        )?;
        out.matmul_q5_0_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_Q5_0_F16,
            false,
            caps,
            "matmul_q5_0_f16",
        )?;
        out.matmul_iq4_nl_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_IQ4_NL_F16,
            false,
            caps,
            "matmul_iq4_nl_f16",
        )?;
        out.matmul_q4_k_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_Q4_K_F16,
            false,
            caps,
            "matmul_q4_k_f16",
        )?;
        out.matmul_q6_k_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATMUL_Q6_K_F16,
            false,
            caps,
            "matmul_q6_k_f16",
        )?;

        if caps.coopmat_16x16x16_f16_f32 && caps.has_f16_int8 && caps.supports_wave32 {
            out.matmul_f16_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_F16_COOP,
                true,
                caps,
                "matmul_f16_coopmat",
            )?);
            out.matmul_q8_0_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q8_0_COOP,
                true,
                caps,
                "matmul_q8_0_coopmat",
            )?);
            out.matmul_q4_0_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q4_0_COOP,
                true,
                caps,
                "matmul_q4_0_coopmat",
            )?);
            out.matmul_q5_0_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q5_0_COOP,
                true,
                caps,
                "matmul_q5_0_coopmat",
            )?);
            out.matmul_iq4_nl_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_IQ4_NL_COOP,
                true,
                caps,
                "matmul_iq4_nl_coopmat",
            )?);
            out.matmul_q4_k_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q4_K_COOP,
                true,
                caps,
                "matmul_q4_k_coopmat",
            )?);
            out.matmul_q6_k_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q6_K_COOP,
                true,
                caps,
                "matmul_q6_k_coopmat",
            )?);
            out.matmul_f16_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_F16_COOP128,
                true,
                caps,
                "matmul_f16_coopmat_128",
            )?);
            out.matmul_q8_0_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q8_0_COOP128,
                true,
                caps,
                "matmul_q8_0_coopmat_128",
            )?);
            out.matmul_q4_0_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q4_0_COOP128,
                true,
                caps,
                "matmul_q4_0_coopmat_128",
            )?);
            out.matmul_q5_0_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q5_0_COOP128,
                true,
                caps,
                "matmul_q5_0_coopmat_128",
            )?);
            out.matmul_iq4_nl_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_IQ4_NL_COOP128,
                true,
                caps,
                "matmul_iq4_nl_coopmat_128",
            )?);
            out.matmul_q4_k_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q4_K_COOP128,
                true,
                caps,
                "matmul_q4_k_coopmat_128",
            )?);
            out.matmul_q6_k_coopmat_128 = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATMUL_Q6_K_COOP128,
                true,
                caps,
                "matmul_q6_k_coopmat_128",
            )?);
        }

        out.matvec_f32 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATVEC_F32,
            false,
            caps,
            "matvec_f32",
        )?;
        out.matvec_f16 = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_MATVEC_F16,
            false,
            caps,
            "matvec_f16",
        )?;
        if caps.has_dp4a_signed
            && caps.has_dp4a_mixed
            && caps.has_subgroup_arithmetic
            && (caps.supports_wave32 || caps.subgroup_size == 32)
        {
            out.matvec_q8_0_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_Q8_0_DP4A,
                want_w32,
                caps,
                "matvec_q8_0_dp4a",
            )?);
            out.matvec_q4_0_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_Q4_0_DP4A,
                want_w32,
                caps,
                "matvec_q4_0_dp4a",
            )?);
            out.matvec_q5_0_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_Q5_0_DP4A,
                want_w32,
                caps,
                "matvec_q5_0_dp4a",
            )?);
            out.matvec_iq4_nl_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_IQ4_NL_DP4A,
                want_w32,
                caps,
                "matvec_iq4_nl_dp4a",
            )?);
            out.matvec_q4_k_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_Q4_K_DP4A,
                want_w32,
                caps,
                "matvec_q4_k_dp4a",
            )?);
            out.matvec_q6_k_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MATVEC_Q6_K_DP4A,
                want_w32,
                caps,
                "matvec_q6_k_dp4a",
            )?);
            out.mmq_small_q8_0_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MMQ_SMALL_Q8_0_DP4A,
                want_w32,
                caps,
                "mmq_small_q8_0_dp4a",
            )?);
            out.mmq_small_q4_0_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MMQ_SMALL_Q4_0_DP4A,
                want_w32,
                caps,
                "mmq_small_q4_0_dp4a",
            )?);
            out.mmq_small_q4_k_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MMQ_SMALL_Q4_K_DP4A,
                want_w32,
                caps,
                "mmq_small_q4_k_dp4a",
            )?);
            out.mmq_small_q6_k_dp4a = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_MMQ_SMALL_Q6_K_DP4A,
                want_w32,
                caps,
                "mmq_small_q6_k_dp4a",
            )?);
        }

        out.flash_attn_prefill = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_PREFILL,
            false,
            caps,
            "flash_attn_prefill",
        )?;
        if caps.coopmat_16x16x16_f16_f32 && caps.has_f16_int8 && caps.supports_wave32 {
            out.flash_attn_prefill_coopmat = Some(create_compute_pipeline(
                dev,
                pipeline_layout,
                SPV_FA_PREFILL_COOP,
                true,
                caps,
                "flash_attn_prefill_coopmat",
            )?);
        }
        out.flash_attn_decode = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_DECODE,
            false,
            caps,
            "flash_attn_decode",
        )?;
        out.flash_attn_splitk_part = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_SPLITK_PART,
            want_w32,
            caps,
            "flash_attn_decode_splitk_part",
        )?;
        out.flash_attn_splitk_reduce = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_SPLITK_REDUCE,
            want_w32,
            caps,
            "flash_attn_decode_splitk_reduce",
        )?;
        out.kvbits_encode = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_KVBITS_ENCODE,
            want_w32,
            caps,
            "kvbits_encode",
        )?;
        out.flash_attn_kvbits_decode = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_KVBITS_DECODE,
            want_w32,
            caps,
            "flash_attn_kvbits_decode",
        )?;
        out.flash_attn_kvbits_decode_reduce = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_KVBITS_DECODE_REDUCE,
            want_w32,
            caps,
            "flash_attn_kvbits_decode_reduce",
        )?;
        out.flash_attn_kvbits_prefill = create_compute_pipeline(
            dev,
            pipeline_layout,
            SPV_FA_KVBITS_PREFILL,
            want_w32,
            caps,
            "flash_attn_kvbits_prefill",
        )?;
        Ok(out)
    }

    pub fn flash_attn_prefill_pipeline(
        &self,
        head_dim: usize,
        prefer_coopmat: bool,
    ) -> Result<vk::Pipeline> {
        if prefer_coopmat && head_dim <= 128 && head_dim.is_multiple_of(16) {
            if let Some(p) = self.flash_attn_prefill_coopmat {
                return Ok(p);
            }
        }
        Ok(self.flash_attn_prefill)
    }

    pub fn supports_dp4a(&self, ty: GgmlType) -> bool {
        match ty {
            GgmlType::Q8_0 => self.matvec_q8_0_dp4a.is_some(),
            GgmlType::Q4_0 => self.matvec_q4_0_dp4a.is_some(),
            GgmlType::Q5_0 => self.matvec_q5_0_dp4a.is_some(),
            GgmlType::Iq4Nl => self.matvec_iq4_nl_dp4a.is_some(),
            GgmlType::Q4_K => self.matvec_q4_k_dp4a.is_some(),
            GgmlType::Q6_K => self.matvec_q6_k_dp4a.is_some(),
            _ => false,
        }
    }

    pub fn mmq_small_pipeline(&self, ty: GgmlType) -> Option<vk::Pipeline> {
        match ty {
            GgmlType::Q8_0 => self.mmq_small_q8_0_dp4a,
            GgmlType::Q4_0 => self.mmq_small_q4_0_dp4a,
            GgmlType::Q4_K => self.mmq_small_q4_k_dp4a,
            GgmlType::Q6_K => self.mmq_small_q6_k_dp4a,
            _ => None,
        }
    }

    pub fn matvec_rows_per_wg(&self, ty: GgmlType, prefer_dp4a: bool) -> u32 {
        if prefer_dp4a && self.supports_dp4a(ty) {
            16
        } else {
            4
        }
    }

    pub fn matmul_coopmat_128_pipeline(&self, ty: GgmlType) -> Option<vk::Pipeline> {
        match ty {
            GgmlType::F16 => self.matmul_f16_coopmat_128,
            GgmlType::Q8_0 => self.matmul_q8_0_coopmat_128,
            GgmlType::Q4_0 => self.matmul_q4_0_coopmat_128,
            GgmlType::Q5_0 => self.matmul_q5_0_coopmat_128,
            GgmlType::Iq4Nl => self.matmul_iq4_nl_coopmat_128,
            GgmlType::Q4_K => self.matmul_q4_k_coopmat_128,
            GgmlType::Q6_K => self.matmul_q6_k_coopmat_128,
            _ => None,
        }
    }

    pub fn matvec_pipeline(&self, ty: GgmlType, prefer_dp4a: bool) -> Result<vk::Pipeline> {
        if prefer_dp4a {
            match ty {
                GgmlType::Q8_0 => {
                    if let Some(p) = self.matvec_q8_0_dp4a {
                        return Ok(p);
                    }
                }
                GgmlType::Q4_0 => {
                    if let Some(p) = self.matvec_q4_0_dp4a {
                        return Ok(p);
                    }
                }
                GgmlType::Q5_0 => {
                    if let Some(p) = self.matvec_q5_0_dp4a {
                        return Ok(p);
                    }
                }
                GgmlType::Iq4Nl => {
                    if let Some(p) = self.matvec_iq4_nl_dp4a {
                        return Ok(p);
                    }
                }
                GgmlType::Q4_K => {
                    if let Some(p) = self.matvec_q4_k_dp4a {
                        return Ok(p);
                    }
                }
                GgmlType::Q6_K => {
                    if let Some(p) = self.matvec_q6_k_dp4a {
                        return Ok(p);
                    }
                }
                _ => {}
            }
        }
        match ty {
            GgmlType::F32 => Ok(self.matvec_f32),
            GgmlType::F16 => Ok(self.matvec_f16),
            _ => self.matmul_pipeline(ty, false),
        }
    }

    pub fn matmul_pipeline(&self, ty: GgmlType, prefer_coopmat: bool) -> Result<vk::Pipeline> {
        if prefer_coopmat {
            match ty {
                GgmlType::F16 => {
                    if let Some(p) = self.matmul_f16_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Q8_0 => {
                    if let Some(p) = self.matmul_q8_0_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Q4_0 => {
                    if let Some(p) = self.matmul_q4_0_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Q5_0 => {
                    if let Some(p) = self.matmul_q5_0_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Iq4Nl => {
                    if let Some(p) = self.matmul_iq4_nl_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Q4_K => {
                    if let Some(p) = self.matmul_q4_k_coopmat {
                        return Ok(p);
                    }
                }
                GgmlType::Q6_K => {
                    if let Some(p) = self.matmul_q6_k_coopmat {
                        return Ok(p);
                    }
                }
                _ => {}
            }
        }
        match ty {
            GgmlType::F32 => Ok(self.matmul_f32),
            GgmlType::F16 => Ok(self.matmul_f16_f16),
            GgmlType::Q8_0 => Ok(self.matmul_q8_0_f16),
            GgmlType::Q4_0 => Ok(self.matmul_q4_0_f16),
            GgmlType::Q5_0 => Ok(self.matmul_q5_0_f16),
            GgmlType::Iq4Nl => Ok(self.matmul_iq4_nl_f16),
            GgmlType::Q4_K => Ok(self.matmul_q4_k_f16),
            GgmlType::Q6_K => Ok(self.matmul_q6_k_f16),
            GgmlType::Other(code) => Err(AppError::UnsupportedTensorType(code)),
        }
    }

    /// Ghi toàn bộ `VK_DESC_BINDINGS` (8) storage buffer vào 1 `VkDescriptorSet` (slot trống trỏ `dummy`).
    pub fn write_descriptor_set(
        &self,
        set: vk::DescriptorSet,
        dummy: &VkAllocatedBuffer,
        bufs: &[&VkAllocatedBuffer],
    ) {
        let mut infos = [vk::DescriptorBufferInfo::default(); VK_DESC_BINDINGS];
        for (idx, info) in infos.iter_mut().enumerate() {
            let b = bufs.get(idx).copied().unwrap_or(dummy);
            *info = vk::DescriptorBufferInfo::default()
                .buffer(b.handle())
                .offset(0)
                .range(vk::WHOLE_SIZE);
        }
        let writes: [vk::WriteDescriptorSet<'_>; VK_DESC_BINDINGS] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]))
        });
        // SAFETY: `set`, `infos` và các `VkBuffer` đều hợp lệ tới hết lời gọi.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Ghi `VK_DESC_BINDINGS` (8) storage buffer kèm `(offset, range)` vào 1 `VkDescriptorSet` (slot trống trỏ `dummy`).
    pub fn write_descriptor_set_ranges(
        &self,
        set: vk::DescriptorSet,
        dummy: &VkAllocatedBuffer,
        entries: &[(&VkAllocatedBuffer, u64, u64)],
    ) {
        let mut infos = [vk::DescriptorBufferInfo::default(); VK_DESC_BINDINGS];
        for (idx, info) in infos.iter_mut().enumerate() {
            let (b, offset, range) =
                entries
                    .get(idx)
                    .copied()
                    .unwrap_or((dummy, 0, vk::WHOLE_SIZE));
            *info = vk::DescriptorBufferInfo::default()
                .buffer(b.handle())
                .offset(offset)
                .range(range);
        }
        let writes: [vk::WriteDescriptorSet<'_>; VK_DESC_BINDINGS] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]))
        });
        // SAFETY: `set`, `infos` và các `VkBuffer` đều hợp lệ tới hết lời gọi.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Đẩy mảng `&[u32]` (`<= 16` phần tử = 64 byte) làm Push Constant cho compute shader.
    pub fn push_words(&self, cmd: vk::CommandBuffer, words: &[u32]) {
        debug_assert!(words.len() * 4 <= VK_PUSH_CONSTANT_BYTES as usize);
        let mut bytes = [0u8; VK_PUSH_CONSTANT_BYTES as usize];
        let count = words.len().min(VK_PUSH_CONSTANT_BYTES as usize / 4);
        for (i, &w) in words[..count].iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        // SAFETY: `cmd` đang recording, `pipeline_layout` có push constant range `[0..64)`.
        unsafe {
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &bytes[..count * 4],
            );
        }
    }

    /// Chèn `vkCmdPipelineBarrier2` đồng bộ ghi → đọc/ghi giữa các compute dispatch phụ thuộc.
    pub fn barrier_compute_rw(&self, cmd: vk::CommandBuffer) {
        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
        // SAFETY: `cmd` đang ở trạng thái recording và thiết bị đã bật `synchronization2`.
        unsafe { self.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    /// Chèn barrier ghi compute → host/transfer read cuối command buffer trước khi bật fence.
    pub fn barrier_compute_to_readback(&self, cmd: vk::CommandBuffer) {
        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::TRANSFER_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
        // SAFETY: `cmd` đang recording và đồng bộ bằng fence trước khi CPU đọc.
        unsafe { self.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    /// Chạy một compute dispatch đơn lẻ đồng bộ qua `transfer_pool` (hữu ích cho kiểm thử kernel lẻ).
    pub fn dispatch_once(
        &self,
        pipeline: vk::Pipeline,
        dummy: &VkAllocatedBuffer,
        bufs: &[&VkAllocatedBuffer],
        push_words: &[u32],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(VK_DESC_BINDINGS as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: tạo pool tạm cho một lượt dispatch kiểm thử.
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| AppError::Gpu(format!("create temp descriptor pool failed: {e:?}")))?;
        struct PoolGuard<'a>(&'a ash::Device, vk::DescriptorPool);
        impl Drop for PoolGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: mọi lệnh dùng descriptor set đã chờ fence xong trong `submit_one_shot`.
                unsafe { self.0.destroy_descriptor_pool(self.1, None) };
            }
        }
        let _guard = PoolGuard(&self.ctx.device, pool);

        let layouts = [self.desc_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` vừa tạo đủ 1 set x 8 binding.
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| AppError::Gpu(format!("alloc temp descriptor set failed: {e:?}")))?[0];
        self.write_descriptor_set(set, dummy, bufs);

        self.ctx.submit_one_shot(|dev, cmd| {
            // SAFETY: `pipeline`, `set`, và `groups` đều hợp lệ trên thiết bị.
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
            }
            self.push_words(cmd, push_words);
            // SAFETY: phát lệnh compute rồi đồng bộ memory barrier tới host/transfer read.
            unsafe {
                dev.cmd_dispatch(cmd, groups.0.max(1), groups.1.max(1), groups.2.max(1));
            }
            self.barrier_compute_to_readback(cmd);
        })
    }

    /// Chạy lặp `warmup_iters` + `measure_iters` compute dispatch trên cùng descriptor set để đo độ trễ trung bình (µs).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_repeated_us(
        &self,
        pipeline: vk::Pipeline,
        dummy: &VkAllocatedBuffer,
        bufs: &[&VkAllocatedBuffer],
        push_words: &[u32],
        groups: (u32, u32, u32),
        warmup_iters: usize,
        measure_iters: usize,
    ) -> Result<f64> {
        let warmup = warmup_iters.max(1);
        let iters = measure_iters.max(1);
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(VK_DESC_BINDINGS as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: tạo descriptor pool tạm dùng suốt hàm, huỷ qua `PoolGuard` sau khi fence hoàn tất.
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| AppError::Gpu(format!("create temp descriptor pool failed: {e:?}")))?;
        struct PoolGuard<'a>(&'a ash::Device, vk::DescriptorPool);
        impl Drop for PoolGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: mọi `submit_one_shot` đã chờ fence hoàn tất trước khi guard rơi.
                unsafe { self.0.destroy_descriptor_pool(self.1, None) };
            }
        }
        let _guard = PoolGuard(&self.ctx.device, pool);

        let layouts = [self.desc_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` vừa tạo đủ 1 set x 8 binding.
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| AppError::Gpu(format!("alloc temp descriptor set failed: {e:?}")))?[0];
        self.write_descriptor_set(set, dummy, bufs);

        let run_batch = |count: usize| -> Result<()> {
            self.ctx.submit_one_shot(|dev, cmd| {
                // SAFETY: `pipeline`, `set`, và `groups` đều hợp lệ trên thiết bị.
                unsafe {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipeline_layout,
                        0,
                        &[set],
                        &[],
                    );
                }
                self.push_words(cmd, push_words);
                for k in 0..count {
                    if k > 0 {
                        self.barrier_compute_rw(cmd);
                    }
                    // SAFETY: phát lặp dispatch compute với memory barrier giữa các lượt.
                    unsafe {
                        dev.cmd_dispatch(cmd, groups.0.max(1), groups.1.max(1), groups.2.max(1));
                    }
                }
                self.barrier_compute_to_readback(cmd);
            })
        };

        run_batch(warmup)?;
        let t0 = std::time::Instant::now();
        run_batch(iters)?;
        Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
    }
}
