//! Multi-slot batched CUDA decode and Batched CUDA Graph pre-warming (B=2..16).

use std::ffi::c_void;
use std::sync::Arc;

use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::{bytes_to_f32_slice, u32_slice_to_bytes, Q8_1_BLOCK_BYTES};
use crate::gpu_cuda::device::{launch_kernel, CudaBuffer};
use crate::gpu_cuda::kv_cache::kv_type_code;
use crate::kv_cache::KvType;
use crate::model::ModelConfig;
use crate::ops::RopeLayout;

use super::{CudaSession, CudaShared, LmHeadMode, FA_MAX_SPLITS, MAX_VERIFY_BATCH};

impl CudaSession {
    #[allow(clippy::too_many_arguments)]
    fn launch_batched_decode_kernels(
        sessions: &[&mut CudaSession],
        shared: &Arc<CudaShared>,
        positions: &[usize],
        kv_ty: u32,
        is_kvbits: bool,
        is_paged: bool,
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
            if is_paged {
                let pool = shared.kv_pool.as_ref().unwrap();
                let mut q_p = shared.q_buf.ptr();
                let mut k_p = shared.k_buf.ptr();
                let mut v_p = shared.v_buf.ptr();
                let mut qn_p = lw.attn_q_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kn_p = lw.attn_k_norm.as_ref().map_or(0, CudaBuffer::ptr);
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut descs_p = shared.batch_slot_meta.ptr();
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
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
                let mut params: [*mut c_void; 23] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut qn_p as *mut _ as *mut c_void,
                    &mut kn_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut ks_p as *mut _ as *mut c_void,
                    &mut vs_p as *mut _ as *mut c_void,
                    &mut descs_p as *mut _ as *mut c_void,
                    &mut layer_u as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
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
                // SAFETY: Args match `acme_qk_norm_rope_kv_append_paged_batched`.
                unsafe {
                    launch_kernel(
                        &shared.stream,
                        shared.mods.qk_norm_rope_kv_append_paged_batched,
                        (
                            ((cfg.n_heads + cfg.n_kv_heads) as u32).div_ceil(4).max(1),
                            b as u32,
                            1,
                        ),
                        (32, 4, 1),
                        &mut params,
                        "acme_qk_norm_rope_kv_append_paged_batched",
                    )?;
                }
            } else {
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
            if is_paged {
                let pool = shared.kv_pool.as_ref().unwrap();
                attn_emitted_q8 = write_q8;
                let mut q_p = shared.q_buf.ptr();
                let mut kc_p = pool.k_buf.ptr();
                let mut vc_p = pool.v_buf.ptr();
                let mut ks_p = pool.k_scales.ptr();
                let mut vs_p = pool.v_scales.ptr();
                let mut descs_p = shared.batch_slot_meta.ptr();
                let mut sm_p = shared.fa_split_meta.ptr();
                let mut so_p = shared.fa_split_out.ptr();
                let mut layer_u = layer as u32;
                let mut pt_u = pool.pool_tokens as u32;
                let mut nh_u = cfg.n_heads as u32;
                let mut nkvh_u = cfg.n_kv_heads as u32;
                let mut hd_u = cfg.head_dim as u32;
                let mut kv_ty_u = kv_ty;
                let mut sc_u = FA_MAX_SPLITS as u32;
                let mut b_u = b as u32;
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
                        &shared.stream,
                        shared.mods.flash_attn_decode_splitk_part_paged_batched,
                        (cfg.n_kv_heads as u32, FA_MAX_SPLITS as u32, b as u32),
                        (32, 4, 1),
                        &mut p1,
                        "acme_flash_attn_decode_splitk_part_paged_batched",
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
            } else if is_kvbits {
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
        let is_paged = sessions[0].is_paged();
        let splitk_enabled = sessions[0].splitk_enabled;
        let ilv_flag = u32::from(sessions[0].rope_layout == RopeLayout::Interleaved);

        // Upload tokens & per-slot KV descriptors OUTSIDE CUDA Graph capture (once per step).
        u32_slice_to_bytes(tokens, &mut sessions[0].tok_bytes);
        shared
            .tokens_dev
            .upload_bytes(&shared.stream, 0, &sessions[0].tok_bytes)?;
        let mut meta = std::mem::take(&mut sessions[0].slot_meta_bytes);
        meta.clear();
        if is_paged {
            for (slot_i, sess) in sessions.iter().enumerate() {
                sess.encode_paged_slot_desc(positions[slot_i], &mut meta)?;
            }
        } else {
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
        }
        let upload_res = shared
            .batch_slot_meta
            .upload_bytes(&shared.stream, 0, &meta);
        sessions[0].slot_meta_bytes = meta;
        upload_res?;

        let use_graph =
            sessions[0].graphs_enabled && (2..=9).contains(&b) && !is_kvbits && splitk_enabled;
        if use_graph {
            let key = (b, kv_ty, with_argmax, is_paged);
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
                    is_paged,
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
                is_paged,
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
        let is_paged0 = sessions[0].is_paged();
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
                || s.is_paged() != is_paged0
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
        let is_paged0 = sessions[0].is_paged();
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
                || s.is_paged() != is_paged0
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
        let is_paged = sessions[0].is_paged();
        for s in sessions.iter().skip(1) {
            if !Arc::ptr_eq(&s.shared, &sessions[0].shared)
                || !s.has_output_head
                || s.n_gpu_layers != n_gpu_layers
                || s.kv.kv_type != kv_type
                || s.is_paged() != is_paged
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
        if is_paged {
            for (slot_i, sess) in sessions.iter().take(max_b).enumerate() {
                sess.encode_paged_slot_desc(dummy_pos[slot_i], &mut meta)?;
            }
        } else {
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
                let key = (b, kv_ty, with_argmax, is_paged);
                if let std::collections::hash_map::Entry::Vacant(e) = graphs.entry(key) {
                    shared.stream.begin_capture()?;
                    let cap_res = Self::launch_batched_decode_kernels(
                        &sessions[..b],
                        &shared,
                        &dummy_pos[..b],
                        kv_ty,
                        false,
                        is_paged,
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
