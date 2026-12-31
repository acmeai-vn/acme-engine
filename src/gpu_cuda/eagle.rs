//! GPU-resident 1-layer EAGLE-3 sidecar draft (`LlamaForCausalLMEagle3` / `MMEG` v1) on CUDA.

use std::ffi::c_void;
use std::sync::Arc;

use crate::eagle3::{
    Eagle3Config, Eagle3Weights, EagleGpuFeatSource, EagleGpuQuant, EagleGpuStepOut, EagleMatrix,
};
use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::{
    bytes_to_f32_slice, f32_slice_to_bytes, pack_rows_for_gpu, Q8_1_BLOCK_BYTES,
};
use crate::gpu_cuda::device::{launch_kernel, CudaBuffer, CudaContext, CudaModules, CudaStream};
use crate::gpu_cuda::kv_cache::{kv_type_code, CudaKvCache};
use crate::kv_cache::{KvMode, KvType};
use crate::model::ModelConfig;
use crate::ops::RopeLayout;

pub struct CudaEagleMatrix {
    pub buf: CudaBuffer,
    pub ty: GgmlType,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl CudaEagleMatrix {
    fn upload(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        src: &EagleMatrix,
        quant: EagleGpuQuant,
    ) -> Result<Self> {
        let [out_dim, in_dim] = src.dims();
        let (packed_cpu, ty) = src.to_quant_bytes(quant)?;
        let gpu_bytes = pack_rows_for_gpu(ty, in_dim, &packed_cpu, out_dim)?;
        let buf = CudaBuffer::from_bytes(Arc::clone(ctx), stream, &gpu_bytes)?;
        Ok(Self {
            buf,
            ty,
            out_dim,
            in_dim,
        })
    }
}

pub struct CudaEagleDraft {
    pub cfg: Eagle3Config,
    pub d_model: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub draft_ffn: usize,
    pub draft_vocab: usize,
    pub target_vocab: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub rope_layout: RopeLayout,
    pub kv_pos: usize,

    fc_fuse: CudaEagleMatrix,
    norm_emb: CudaBuffer,
    norm_feat: CudaBuffer,
    attn_q: CudaEagleMatrix,
    attn_k: CudaEagleMatrix,
    attn_v: CudaEagleMatrix,
    attn_out: CudaEagleMatrix,
    ffn_norm: CudaBuffer,
    ffn_gate: CudaEagleMatrix,
    ffn_up: CudaEagleMatrix,
    ffn_down: CudaEagleMatrix,
    out_norm: CudaBuffer,
    lm_head: CudaEagleMatrix,

    kv: CudaKvCache,
    feat3d_buf: CudaBuffer,
    cur_feat_buf: CudaBuffer,
    emb_buf: CudaBuffer,
    cat2d_buf: CudaBuffer,
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    attn_buf: CudaBuffer,
    proj_buf: CudaBuffer,
    h_buf: CudaBuffer,
    gate_buf: CudaBuffer,
    up_buf: CudaBuffer,
    act_buf: CudaBuffer,
    q8_buf: CudaBuffer,
    logits_buf: CudaBuffer,
    part_idx: CudaBuffer,
    part_val: CudaBuffer,
    out_idx: CudaBuffer,
    out_val: CudaBuffer,
    tmp_bytes: Vec<u8>,
}

impl CudaEagleDraft {
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        weights: &Eagle3Weights,
        target_cfg: &ModelConfig,
        max_ctx: usize,
        rope_layout: RopeLayout,
        quant: EagleGpuQuant,
    ) -> Result<Self> {
        let d = weights.d_model;
        let q_w = weights.n_heads * weights.head_dim;
        let kv_w = weights.n_kv_heads * weights.head_dim;
        let ffn = weights.draft_ffn_len;
        let max_q8_in = (3 * d).max(2 * d).max(q_w).max(ffn);
        let max_q8_bytes = (max_q8_in / 32 + 1) * Q8_1_BLOCK_BYTES;

        let upload_f32 = |s: &[f32]| -> Result<CudaBuffer> {
            let mut b = Vec::with_capacity(s.len() * 4);
            f32_slice_to_bytes(s, &mut b);
            CudaBuffer::from_bytes(Arc::clone(ctx), stream, &b)
        };

        let mut kv_cfg = target_cfg.clone();
        kv_cfg.n_layers = 1;
        kv_cfg.n_heads = weights.n_heads;
        kv_cfg.n_kv_heads = weights.n_kv_heads;
        kv_cfg.head_dim = weights.head_dim;
        kv_cfg.d_model = d;
        kv_cfg.n_ctx = max_ctx;

        let kv = CudaKvCache::new(
            Arc::clone(ctx),
            stream,
            &kv_cfg,
            1,
            max_ctx,
            KvType::F16,
            KvMode::Strict,
        )?;

        Ok(Self {
            cfg: Eagle3Config::default(),
            d_model: d,
            q_width: q_w,
            kv_width: kv_w,
            draft_ffn: ffn,
            draft_vocab: weights.draft_vocab,
            target_vocab: weights.target_vocab,
            n_heads: weights.n_heads,
            n_kv_heads: weights.n_kv_heads,
            head_dim: weights.head_dim,
            rope_dim: target_cfg.rope_dim.min(weights.head_dim),
            rope_theta: target_cfg.rope_theta,
            eps: target_cfg.rms_eps,
            rope_layout,
            kv_pos: 0,

            fc_fuse: CudaEagleMatrix::upload(ctx, stream, &weights.fc_fuse, quant)?,
            norm_emb: upload_f32(&weights.norm_emb)?,
            norm_feat: upload_f32(&weights.norm_feat)?,
            attn_q: CudaEagleMatrix::upload(ctx, stream, &weights.attn_q, quant)?,
            attn_k: CudaEagleMatrix::upload(ctx, stream, &weights.attn_k, quant)?,
            attn_v: CudaEagleMatrix::upload(ctx, stream, &weights.attn_v, quant)?,
            attn_out: CudaEagleMatrix::upload(ctx, stream, &weights.attn_out, quant)?,
            ffn_norm: upload_f32(&weights.ffn_norm)?,
            ffn_gate: CudaEagleMatrix::upload(ctx, stream, &weights.ffn_gate, quant)?,
            ffn_up: CudaEagleMatrix::upload(ctx, stream, &weights.ffn_up, quant)?,
            ffn_down: CudaEagleMatrix::upload(ctx, stream, &weights.ffn_down, quant)?,
            out_norm: upload_f32(&weights.out_norm)?,
            lm_head: CudaEagleMatrix::upload(ctx, stream, &weights.lm_head, quant)?,

            kv,
            feat3d_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, 3 * d * 4)?,
            cur_feat_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, d * 4)?,
            emb_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, d * 4)?,
            cat2d_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, 2 * d * 4)?,
            q_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, q_w * 4)?,
            k_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, kv_w * 4)?,
            v_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, kv_w * 4)?,
            attn_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, q_w * 4)?,
            proj_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, d * 4)?,
            h_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, d * 4)?,
            gate_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, ffn * 4)?,
            up_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, ffn * 4)?,
            act_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, ffn * 4)?,
            q8_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, max_q8_bytes)?,
            logits_buf: CudaBuffer::zeroed(Arc::clone(ctx), stream, weights.draft_vocab * 4)?,
            part_idx: CudaBuffer::zeroed(Arc::clone(ctx), stream, 128 * 4)?,
            part_val: CudaBuffer::zeroed(Arc::clone(ctx), stream, 128 * 4)?,
            out_idx: CudaBuffer::zeroed(Arc::clone(ctx), stream, 16)?,
            out_val: CudaBuffer::zeroed(Arc::clone(ctx), stream, 16)?,
            tmp_bytes: Vec::with_capacity(weights.draft_vocab * 4),
        })
    }

    pub fn reset(&mut self) {
        self.kv_pos = 0;
        self.kv.kv_len = 0;
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        self.kv.truncate(new_len)?;
        self.kv_pos = new_len;
        Ok(())
    }

    fn quant_q8(
        stream: &CudaStream,
        mods: &CudaModules,
        x_buf: &CudaBuffer,
        q8_buf: &CudaBuffer,
        n_elems: usize,
    ) -> Result<()> {
        let mut x_ptr = x_buf.ptr();
        let mut q8_ptr = q8_buf.ptr();
        let mut total_blocks = (n_elems / 32) as u32;
        let mut params: [*mut c_void; 3] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut q8_ptr as *mut _ as *mut c_void,
            &mut total_blocks as *mut _ as *mut c_void,
        ];
        let grid_x = total_blocks.div_ceil(8).max(1);
        // SAFETY: Args match `acme_quantize_q8_1`.
        unsafe {
            launch_kernel(
                stream,
                mods.quantize_q8_1,
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
                "eagle_quant_q8_1",
            )
        }
    }

    fn matvec_mat(
        stream: &CudaStream,
        mods: &CudaModules,
        mat: &CudaEagleMatrix,
        x_f32: &CudaBuffer,
        q8_buf: &CudaBuffer,
        y_buf: &CudaBuffer,
        accum_y: bool,
    ) -> Result<()> {
        let f = mods.matvec_fn(mat.ty)?;
        let mut w_ptr = mat.buf.ptr();
        let mut x_ptr = match mat.ty {
            GgmlType::F16 | GgmlType::F32 => x_f32.ptr(),
            _ => q8_buf.ptr(),
        };
        let mut y_ptr = y_buf.ptr();
        let mut in_dim = mat.in_dim as u32;
        let mut out_dim = mat.out_dim as u32;
        let mut acc_u = u32::from(accum_y);
        let mut params: [*mut c_void; 6] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut in_dim as *mut _ as *mut c_void,
            &mut out_dim as *mut _ as *mut c_void,
            &mut acc_u as *mut _ as *mut c_void,
        ];
        let grid_x = (mat.out_dim as u32)
            .div_ceil(CudaModules::matvec_rows_per_block(mat.ty))
            .max(1);
        // SAFETY: Args match `acme_matvec_*`.
        unsafe {
            launch_kernel(
                stream,
                f,
                (grid_x, 1, 1),
                (128, 1, 1),
                &mut params,
                "eagle_matvec",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_token(
        &mut self,
        stream: &CudaStream,
        mods: &CudaModules,
        target_embed_buf: &CudaBuffer,
        target_embed_ty: GgmlType,
        target_embed_row_bytes: usize,
        target_tap_buf: Option<&CudaBuffer>,
        target_tap_max_batch: usize,
        feat: EagleGpuFeatSource<'_>,
        tok: u32,
        out: EagleGpuStepOut<'_>,
    ) -> Result<()> {
        let d = self.d_model;
        if self.kv_pos >= self.kv.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: self.kv_pos,
                ctx: self.kv.n_ctx,
            });
        }

        // 1. Prepare `cur_feat_buf`
        match feat {
            EagleGpuFeatSource::PrevHidden | EagleGpuFeatSource::CurFeat => {}
            EagleGpuFeatSource::TapSlot(slot) => {
                let tap = target_tap_buf.ok_or_else(|| {
                    AppError::Gpu("CUDA EAGLE-3 TapSlot thiếu target_tap_buf".into())
                })?;
                let mut t_ptr = tap.ptr();
                let mut f3_ptr = self.feat3d_buf.ptr();
                let mut slot_u = slot as u32;
                let mut mb_u = target_tap_max_batch as u32;
                let mut d_u = d as u32;
                let mut params: [*mut c_void; 5] = [
                    &mut t_ptr as *mut _ as *mut c_void,
                    &mut f3_ptr as *mut _ as *mut c_void,
                    &mut slot_u as *mut _ as *mut c_void,
                    &mut mb_u as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void,
                ];
                let gx = ((3 * d) as u32).div_ceil(256).max(1);
                // SAFETY: Args match `acme_eagle_gather_tap3`.
                unsafe {
                    launch_kernel(
                        stream,
                        mods.eagle_gather_tap3,
                        (gx, 1, 1),
                        (256, 1, 1),
                        &mut params,
                        "eagle_gather_tap3",
                    )?;
                }
                Self::quant_q8(stream, mods, &self.feat3d_buf, &self.q8_buf, 3 * d)?;
                Self::matvec_mat(
                    stream,
                    mods,
                    &self.fc_fuse,
                    &self.feat3d_buf,
                    &self.q8_buf,
                    &self.cur_feat_buf,
                    false,
                )?;
            }
            EagleGpuFeatSource::CpuFeat3d(slice) => {
                if slice.len() != 3 * d {
                    return Err(AppError::ShapeMismatch {
                        tensor: "eagle3.cpu_feat3d".into(),
                        expected: vec![3 * d],
                        got: vec![slice.len()],
                    });
                }
                f32_slice_to_bytes(slice, &mut self.tmp_bytes);
                self.feat3d_buf.upload_bytes(stream, 0, &self.tmp_bytes)?;
                Self::quant_q8(stream, mods, &self.feat3d_buf, &self.q8_buf, 3 * d)?;
                Self::matvec_mat(
                    stream,
                    mods,
                    &self.fc_fuse,
                    &self.feat3d_buf,
                    &self.q8_buf,
                    &self.cur_feat_buf,
                    false,
                )?;
            }
        }

        // 2. Embed token from target tied embedding table on VRAM
        {
            let mut tbl = target_embed_buf.ptr();
            let mut dev_tok = 0u64;
            let mut tok_imm = tok;
            let mut use_dev = 0u32;
            let mut wty = target_embed_ty.as_u32();
            let mut rb = target_embed_row_bytes as u32;
            let mut d_u = d as u32;
            let mut v_u = self.target_vocab as u32;
            let mut b_u = 1u32;
            let mut out_ptr = self.emb_buf.ptr();
            let mut params: [*mut c_void; 10] = [
                &mut tbl as *mut _ as *mut c_void,
                &mut dev_tok as *mut _ as *mut c_void,
                &mut tok_imm as *mut _ as *mut c_void,
                &mut use_dev as *mut _ as *mut c_void,
                &mut wty as *mut _ as *mut c_void,
                &mut rb as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void,
                &mut v_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
            ];
            let gx = (d as u32).div_ceil(256).max(1);
            // SAFETY: Args match `acme_embed_tokens`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.embed_tokens,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "eagle_embed",
                )?;
            }
        }

        // 3. Concat [norm_emb(emb) || norm_feat(cur_feat)] -> cat2d_buf (2 * d)
        {
            let mut emb_p = self.emb_buf.ptr();
            let mut feat_p = self.cur_feat_buf.ptr();
            let mut ne_p = self.norm_emb.ptr();
            let mut nf_p = self.norm_feat.ptr();
            let mut out_p = self.cat2d_buf.ptr();
            let mut d_u = d as u32;
            let mut eps = self.eps;
            let mut params: [*mut c_void; 7] = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut feat_p as *mut _ as *mut c_void,
                &mut ne_p as *mut _ as *mut c_void,
                &mut nf_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_eagle_concat_norm`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.eagle_concat_norm,
                    (2, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "eagle_concat_norm",
                )?;
            }
        }
        Self::quant_q8(stream, mods, &self.cat2d_buf, &self.q8_buf, 2 * d)?;
        Self::matvec_mat(
            stream,
            mods,
            &self.attn_q,
            &self.cat2d_buf,
            &self.q8_buf,
            &self.q_buf,
            false,
        )?;
        Self::matvec_mat(
            stream,
            mods,
            &self.attn_k,
            &self.cat2d_buf,
            &self.q8_buf,
            &self.k_buf,
            false,
        )?;
        Self::matvec_mat(
            stream,
            mods,
            &self.attn_v,
            &self.cat2d_buf,
            &self.q8_buf,
            &self.v_buf,
            false,
        )?;

        // 4. RoPE + KV append + Flash-Decoding
        let pos = self.kv_pos;
        let kv_ty = kv_type_code(self.kv.kv_type)?;
        {
            let mut q_p = self.q_buf.ptr();
            let mut k_p = self.k_buf.ptr();
            let mut v_p = self.v_buf.ptr();
            let mut qn_p = 0u64;
            let mut kn_p = 0u64;
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut meta_p = 0u64;
            let mut pos_u = pos as u32;
            let mut use_meta = 0u32;
            let mut layer_u = 0u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut nh_u = self.n_heads as u32;
            let mut nkvh_u = self.n_kv_heads as u32;
            let mut hd_u = self.head_dim as u32;
            let mut rdim_u = self.rope_dim as u32;
            let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
            let mut has_qkn = 0u32;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.kv.q8_group_size as u32;
            let mut batch_u = 1u32;
            let mut theta = self.rope_theta;
            let mut eps = self.eps;
            let mut inv_freq_p = 0u64;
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
                &mut pos_u as *mut _ as *mut c_void,
                &mut use_meta as *mut _ as *mut c_void,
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
                &mut batch_u as *mut _ as *mut c_void,
                &mut theta as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut inv_freq_p as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_qk_norm_rope_kv_append`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.qk_norm_rope_kv_append,
                    ((self.n_heads + self.n_kv_heads) as u32, 1, 1),
                    (32, 1, 1),
                    &mut params,
                    "eagle_rope_kv",
                )?;
            }
        }
        {
            let mut q_p = self.q_buf.ptr();
            let mut kc_p = self.kv.k_buf.ptr();
            let mut vc_p = self.kv.v_buf.ptr();
            let mut ks_p = self.kv.k_scales.ptr();
            let mut vs_p = self.kv.v_scales.ptr();
            let mut out_p = self.attn_buf.ptr();
            let mut meta_p = 0u64;
            let mut pos_u = pos as u32;
            let mut use_meta = 0u32;
            let mut layer_u = 0u32;
            let mut n_ctx_u = self.kv.n_ctx as u32;
            let mut nh_u = self.n_heads as u32;
            let mut nkvh_u = self.n_kv_heads as u32;
            let mut hd_u = self.head_dim as u32;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.kv.q8_group_size as u32;
            let mut scale = 1.0f32 / (self.head_dim as f32).sqrt();
            let mut params: [*mut c_void; 17] = [
                &mut q_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut ks_p as *mut _ as *mut c_void,
                &mut vs_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut meta_p as *mut _ as *mut c_void,
                &mut pos_u as *mut _ as *mut c_void,
                &mut use_meta as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nkvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
                &mut kv_ty_u as *mut _ as *mut c_void,
                &mut grp_u as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
            ];
            // SAFETY: Args match `acme_flash_attn_decode`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.flash_attn_decode,
                    (self.n_heads as u32, 1, 1),
                    (32, 1, 1),
                    &mut params,
                    "eagle_flash_attn",
                )?;
            }
        }

        // 5. O projection + residual into `cur_feat_buf`
        Self::quant_q8(stream, mods, &self.attn_buf, &self.q8_buf, self.q_width)?;
        Self::matvec_mat(
            stream,
            mods,
            &self.attn_out,
            &self.attn_buf,
            &self.q8_buf,
            &self.proj_buf,
            false,
        )?;
        {
            let mut y_p = self.cur_feat_buf.ptr();
            let mut x_p = self.proj_buf.ptr();
            let mut n_u = d as u32;
            let mut params: [*mut c_void; 3] = [
                &mut y_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
            ];
            let gx = (d as u32).div_ceil(256).max(1);
            // SAFETY: Args match `acme_add_inplace`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.add_inplace,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "eagle_add1",
                )?;
            }
        }

        // 6. FFN RMSNorm + SwiGLU + Down + residual
        {
            let mut x_p = self.cur_feat_buf.ptr();
            let mut w_p = self.ffn_norm.ptr();
            let mut y_p = self.h_buf.ptr();
            let mut q8_p = self.q8_buf.ptr();
            let mut d_u = d as u32;
            let mut b_u = 1u32;
            let mut wf = 1u32;
            let mut eps = self.eps;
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
                    stream,
                    mods.rmsnorm_q8_1,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "eagle_ffn_norm",
                )?;
            }
        }
        Self::matvec_mat(
            stream,
            mods,
            &self.ffn_gate,
            &self.h_buf,
            &self.q8_buf,
            &self.gate_buf,
            false,
        )?;
        Self::matvec_mat(
            stream,
            mods,
            &self.ffn_up,
            &self.h_buf,
            &self.q8_buf,
            &self.up_buf,
            false,
        )?;
        {
            let mut g_p = self.gate_buf.ptr();
            let mut u_p = self.up_buf.ptr();
            let mut a_p = self.act_buf.ptr();
            let mut q8_p = self.q8_buf.ptr();
            let mut wf = 1u32;
            let mut wq = 1u32;
            let mut n_u = self.draft_ffn as u32;
            let mut params: [*mut c_void; 7] = [
                &mut g_p as *mut _ as *mut c_void,
                &mut u_p as *mut _ as *mut c_void,
                &mut a_p as *mut _ as *mut c_void,
                &mut q8_p as *mut _ as *mut c_void,
                &mut wf as *mut _ as *mut c_void,
                &mut wq as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
            ];
            let gx = (self.draft_ffn as u32).div_ceil(256).max(1);
            // SAFETY: Args match `acme_swiglu`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.swiglu,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "eagle_swiglu",
                )?;
            }
        }
        Self::matvec_mat(
            stream,
            mods,
            &self.ffn_down,
            &self.act_buf,
            &self.q8_buf,
            &self.cur_feat_buf,
            true,
        )?;

        self.kv_pos = pos + 1;
        self.kv.kv_len = self.kv_pos;

        // 7. Output norm + lm_head (optional)
        match out {
            EagleGpuStepOut::None => Ok(()),
            EagleGpuStepOut::Argmax(idx_out) => {
                self.run_head(stream, mods)?;
                let mut l_p = self.logits_buf.ptr();
                let mut m_p = 0u64;
                let mut pi_p = self.part_idx.ptr();
                let mut pv_p = self.part_val.ptr();
                let mut v_u = self.draft_vocab as u32;
                let mut k_u = 1u32;
                let mut um_u = 0u32;
                let num_wgs = ((self.draft_vocab as u32).div_ceil(256 * 16)).clamp(1, 128);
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
                        stream,
                        mods.argmax_topk_pass1,
                        (num_wgs, 1, 1),
                        (256, 1, 1),
                        &mut p1,
                        "eagle_argmax_p1",
                    )?;
                }
                let mut oi_p = self.out_idx.ptr();
                let mut ov_p = self.out_val.ptr();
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
                        stream,
                        mods.argmax_topk_pass2,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut p2,
                        "eagle_argmax_p2",
                    )?;
                }
                let mut idx_bytes = [0u8; 4];
                self.out_idx.download_bytes(stream, 0, &mut idx_bytes)?;
                stream.sync()?;
                *idx_out = u32::from_le_bytes(idx_bytes);
                Ok(())
            }
            EagleGpuStepOut::FullLogits(dst) => {
                self.run_head(stream, mods)?;
                self.tmp_bytes.resize(self.draft_vocab * 4, 0);
                self.logits_buf
                    .download_bytes(stream, 0, &mut self.tmp_bytes)?;
                stream.sync()?;
                bytes_to_f32_slice(&self.tmp_bytes, dst)
            }
        }
    }

    fn run_head(&self, stream: &CudaStream, mods: &CudaModules) -> Result<()> {
        let mut x_p = self.cur_feat_buf.ptr();
        let mut w_p = self.out_norm.ptr();
        let mut y_p = self.h_buf.ptr();
        let mut q8_p = self.q8_buf.ptr();
        let mut d_u = self.d_model as u32;
        let mut b_u = 1u32;
        let mut wf = 1u32;
        let mut eps = self.eps;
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
                stream,
                mods.rmsnorm_q8_1,
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
                "eagle_out_norm",
            )?;
        }
        Self::matvec_mat(
            stream,
            mods,
            &self.lm_head,
            &self.h_buf,
            &self.q8_buf,
            &self.logits_buf,
            false,
        )
    }
}
