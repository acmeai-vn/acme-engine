//! Single Transformer layer CUDA dispatch (prefill, verify, decode).

use std::ffi::c_void;

use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::{bytes_to_f32_slice, Q8_1_BLOCK_BYTES};
use crate::gpu_cuda::device::{launch_kernel, CudaBuffer};
use crate::gpu_cuda::kv_cache::kv_type_code;
use crate::kv_cache::KvType;
use crate::ops::RopeLayout;
use crate::parity::LayerTrace;

use super::{CudaSession, FA_MAX_SPLITS};

impl CudaSession {
    pub(super) fn launch_layer(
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
        let is_paged = self.is_paged();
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
                let mut sp_u = start_pos as u32;
                let mut layer_u = layer as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                let mut out_q_f16 = u32::from(use_fa_f16);
                if is_paged {
                    let pool = self.shared.kv_pool.as_ref().unwrap();
                    let bt_dev = self.paged_block_table_dev.as_ref().unwrap();
                    let mut kc_p = pool.k_buf.ptr();
                    let mut vc_p = pool.v_buf.ptr();
                    let mut ks_p = pool.k_scales.ptr();
                    let mut vs_p = pool.v_scales.ptr();
                    let mut bt_p = bt_dev.ptr();
                    let mut pt_u = pool.pool_tokens as u32;
                    let mut grp_u = pool.q8_group_size as u32;
                    let mut params: [*mut c_void; 25] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut qn_p as *mut _ as *mut c_void,
                        &mut kn_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut ks_p as *mut _ as *mut c_void,
                        &mut vs_p as *mut _ as *mut c_void,
                        &mut bt_p as *mut _ as *mut c_void,
                        &mut sp_u as *mut _ as *mut c_void,
                        &mut layer_u as *mut _ as *mut c_void,
                        &mut pt_u as *mut _ as *mut c_void,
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
                    // SAFETY: Args match `acme_qk_norm_rope_kv_append_packed_f16_paged`.
                    unsafe {
                        launch_kernel(
                            &self.shared.stream,
                            self.shared.mods.qk_norm_rope_kv_append_packed_f16_paged,
                            (
                                ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                    .div_ceil(4)
                                    .max(1),
                                batch as u32,
                                1,
                            ),
                            (32, 4, 1),
                            &mut params,
                            "acme_qk_norm_rope_kv_append_packed_f16_paged",
                        )?;
                    }
                } else {
                    let mut kc_p = self.kv.k_buf.ptr();
                    let mut vc_p = self.kv.v_buf.ptr();
                    let mut ks_p = self.kv.k_scales.ptr();
                    let mut vs_p = self.kv.v_scales.ptr();
                    let mut n_ctx_u = self.kv.n_ctx as u32;
                    let mut grp_u = self.kv.q8_group_size as u32;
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
                let mut sp_u = start_pos as u32;
                let mut layer_u = layer as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                if is_paged {
                    let pool = self.shared.kv_pool.as_ref().unwrap();
                    let bt_dev = self.paged_block_table_dev.as_ref().unwrap();
                    let mut kc_p = pool.k_buf.ptr();
                    let mut vc_p = pool.v_buf.ptr();
                    let mut ks_p = pool.k_scales.ptr();
                    let mut vs_p = pool.v_scales.ptr();
                    let mut bt_p = bt_dev.ptr();
                    let mut pt_u = pool.pool_tokens as u32;
                    let mut grp_u = pool.q8_group_size as u32;
                    let mut params: [*mut c_void; 24] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut qn_p as *mut _ as *mut c_void,
                        &mut kn_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut ks_p as *mut _ as *mut c_void,
                        &mut vs_p as *mut _ as *mut c_void,
                        &mut bt_p as *mut _ as *mut c_void,
                        &mut sp_u as *mut _ as *mut c_void,
                        &mut layer_u as *mut _ as *mut c_void,
                        &mut pt_u as *mut _ as *mut c_void,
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
                    // SAFETY: Args match `acme_qk_norm_rope_kv_append_packed_paged`.
                    unsafe {
                        launch_kernel(
                            &self.shared.stream,
                            self.shared.mods.qk_norm_rope_kv_append_packed_paged,
                            (
                                ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                    .div_ceil(4)
                                    .max(1),
                                batch as u32,
                                1,
                            ),
                            (32, 4, 1),
                            &mut params,
                            "acme_qk_norm_rope_kv_append_packed_paged",
                        )?;
                    }
                } else {
                    let mut kc_p = self.kv.k_buf.ptr();
                    let mut vc_p = self.kv.v_buf.ptr();
                    let mut ks_p = self.kv.k_scales.ptr();
                    let mut vs_p = self.kv.v_scales.ptr();
                    let mut n_ctx_u = self.kv.n_ctx as u32;
                    let mut grp_u = self.kv.q8_group_size as u32;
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
            if is_paged {
                let pool = self.shared.kv_pool.as_ref().unwrap();
                let bt_dev = self.paged_block_table_dev.as_ref().unwrap();
                let mut q_p = self.shared.q_buf.ptr();
                let mut k_p = self.shared.k_buf.ptr();
                let mut v_p = self.shared.v_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut bt_p = bt_dev.ptr();
                let mut meta_p = self.graph_meta_dev.ptr();
                let mut sp_u = start_pos as u32;
                let mut up_u = u32::from(use_pos_dev);
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut rdim_u = self.cfg.rope_dim as u32;
                let mut ilv_u = u32::from(self.rope_layout == RopeLayout::Interleaved);
                let mut has_qkn = u32::from(lw.attn_q_norm.is_some() && lw.attn_k_norm.is_some());
                let mut kv_ty_u = kv_ty;
                let mut grp_u = pool.q8_group_size as u32;
                let mut b_u = batch as u32;
                let mut theta = self.cfg.rope_theta;
                let mut eps = self.cfg.rms_eps;
                let mut inv_freq_p = self.shared.rope_inv_freq.ptr();
                let mut params: [*mut c_void; 27] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut bt_p as *mut _ as *mut c_void,
                    &mut meta_p as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut up_u as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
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
                // SAFETY: Args match `acme_qk_norm_rope_kv_append_paged`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.qk_norm_rope_kv_append_paged,
                        (
                            ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32)
                                .div_ceil(4)
                                .max(1),
                            batch as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append_paged",
                    )?;
                }
            } else {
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
        if is_paged {
            let pool = self.shared.kv_pool.as_ref().unwrap();
            if batch == 1 {
                let write_q8 = !matches!(lw.attn_out.ty, GgmlType::F16 | GgmlType::F32)
                    && self.cfg.head_dim.is_multiple_of(32);
                attn_emitted_q8 = write_q8;
                let desc_dev = self.paged_slot_desc_dev.as_ref().unwrap();
                let mut q_p = self.shared.q_buf.ptr();
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut descs_p = desc_dev.ptr();
                let mut sm_p = self.shared.fa_split_meta.ptr();
                let mut so_p = self.shared.fa_split_out.ptr();
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut sc_u = FA_MAX_SPLITS as u32;
                let mut b_u = 1u32;
                let mut sc = scale;
                let mut p1: [*mut c_void; 17] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut descs_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut so_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut sc_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_flash_attn_decode_splitk_part_paged_batched`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.flash_attn_decode_splitk_part_paged_batched,
                        (self.cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, 1),
                        (32, 4, 1),
                        &mut p1,
                        "acme_flash_attn_decode_splitk_part_paged_batched",
                    )?;
                }
                let mut out_p = self.shared.attn_buf.ptr();
                let mut q8_p = self.shared.q8_buf.ptr();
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
            } else if use_fa_f16 {
                let bt_dev = self.paged_block_table_dev.as_ref().unwrap();
                let x_f16_buf = self.shared.x_f16_buf.as_ref().unwrap();
                let mut q_p = self.shared.q_buf.ptr();
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut bt_p = bt_dev.ptr();
                let mut out_p = x_f16_buf.ptr();
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut grp_u = pool.q8_group_size as u32;
                let mut sp_u = start_pos as u32;
                let mut b_u = batch as u32;
                let mut sc = scale;
                let mut q_f16_u = u32::from(q_written_f16);
                let mut params: [*mut c_void; 18] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut bt_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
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
                // SAFETY: Args match `acme_flash_attn_prefill_paged_f16`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.flash_attn_prefill_paged_f16,
                        (self.cfg.n_kv_heads as u32, gy, 1),
                        (32, 4, 1),
                        &mut params,
                        "acme_flash_attn_prefill_paged_f16",
                    )?;
                }
                attn_emitted_f16 = true;
            } else {
                let bt_dev = self.paged_block_table_dev.as_ref().unwrap();
                let mut q_p = self.shared.q_buf.ptr();
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut bt_p = bt_dev.ptr();
                let mut out_p = self.shared.attn_buf.ptr();
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
                let mut nh_u = self.cfg.n_heads as u32;
                let mut nkvh_u = self.cfg.n_kv_heads as u32;
                let mut hd_u = self.cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut grp_u = pool.q8_group_size as u32;
                let mut sp_u = start_pos as u32;
                let mut b_u = batch as u32;
                let mut sc = scale;
                let mut params: [*mut c_void; 17] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut bt_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut nkvh_u as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut kv_ty_u as *mut _ as *mut c_void,
                    &mut grp_u as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                let (gy, blk) = if matches!(self.cfg.head_dim, 64 | 128) {
                    ((batch as u32).div_ceil(32).max(1), (32, 4, 1))
                } else {
                    ((batch as u32).div_ceil(8).max(1), (32, 8, 1))
                };
                // SAFETY: Args match `acme_flash_attn_prefill_paged`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        self.shared.mods.flash_attn_prefill_paged,
                        (self.cfg.n_kv_heads as u32, gy, 1),
                        blk,
                        &mut params,
                        "acme_flash_attn_prefill_paged",
                    )?;
                }
            }
        } else if is_kvbits {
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
}
