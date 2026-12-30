//! Kiểm thử đối chiếu Engine v7 Native Vulkan (`gpu-vulkan`) với CPU (`docs/B-v7-spec.md §6.2`).

use std::path::PathBuf;
use std::process::Command;

#[test]
fn test_vulkan_build_keeps_zero_proc_macros() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    for extra in [&[][..], &["--features", "gpu-vulkan"][..]] {
        let mut cmd = Command::new("cargo");
        cmd.arg("tree")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--edges")
            .arg("normal,build,dev");
        cmd.args(extra);
        let out = cmd.output().expect("chạy `cargo tree` thất bại");
        assert!(
            out.status.success(),
            "`cargo tree {:?}` thất bại: {}",
            extra,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.contains("(proc-macro)"),
            "phát hiện proc-macro ngoài ý muốn trong `{:?}`:\n{stdout}",
            extra
        );
    }
}

#[cfg(feature = "gpu-vulkan")]
mod vk_tests {
    use acme_engine::gguf::{GgufFile, TensorView};
    use acme_engine::gpu_backend::{bytes_to_f32_slice, f32_slice_to_bytes, u32_slice_to_bytes};
    use acme_engine::gpu_config::GpuBackend;
    use acme_engine::gpu_vk::buffer::VkMatrix;
    use acme_engine::gpu_vk::memory::{MemoryPoolKind, VkAllocatedBuffer};
    use acme_engine::gpu_vk::{
        enumerate_adapters, VkArenaAllocator, VkContext, VkKvCache, VkPipelines,
    };
    use acme_engine::ops::{
        flash_attention_decode, flash_attention_prefill, matvec_with, quantize_row_iq4_nl,
        quantize_row_q4_0, quantize_row_q4_k, quantize_row_q5_0, quantize_row_q6_k,
        quantize_row_q8_0_disk, rmsnorm, BlockQ8_0, BlockQ8_K, KernelTable, QuantScratch,
        RopeLayout, IQ4_NL_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
        Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K,
    };
    use acme_engine::testkit::write_selftest_gguf;
    use acme_engine::{
        DeviceMode, GgmlType, GpuOffload, KvCache, KvMode, KvType, Model, ModelConfig, Sampler,
        SamplerConfig, Session, SessionOptions, ThreadPool,
    };
    use ash::vk;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn require_vulkan() -> bool {
        std::env::var("MM_REQUIRE_VULKAN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    fn init_vk_or_skip() -> Option<VkContext> {
        match VkContext::new(None) {
            Ok(ctx) => Some(ctx),
            Err(err) => {
                if require_vulkan() {
                    panic!("MM_REQUIRE_VULKAN=1 nhưng không mở được VkContext: {err}");
                }
                eprintln!("[skip vk_parity] không mở được thiết bị Vulkan: {err}");
                None
            }
        }
    }

    #[test]
    fn test_vk_device_discovery_and_capabilities() {
        let adapters = enumerate_adapters();
        if adapters.is_empty() {
            if require_vulkan() {
                panic!("MM_REQUIRE_VULKAN=1 nhưng không tìm thấy adapter Vulkan 1.3 nào");
            }
            eprintln!("[skip vk_parity] không tìm thấy adapter Vulkan 1.3 nào");
            return;
        }
        let Some(ctx) = init_vk_or_skip() else {
            return;
        };
        assert!(
            ctx.info.api_version_str.starts_with("1.3")
                || ctx.info.api_version_str.starts_with("1.4"),
            "cần Vulkan >= 1.3, thực tế {}",
            ctx.info.api_version_str
        );
        assert!(
            ctx.caps.max_shared_mem_bytes >= 32 * 1024,
            "maxComputeSharedMemorySize quá nhỏ: {}",
            ctx.caps.max_shared_mem_bytes
        );
        assert!(
            ctx.caps.max_push_constant_size >= 64,
            "maxPushConstantsSize quá nhỏ: {}",
            ctx.caps.max_push_constant_size
        );
        if require_vulkan() {
            assert!(
                ctx.caps.has_f16_int8,
                "thiếu shaderFloat16/Int8 trên adapter"
            );
            assert!(
                ctx.caps.has_dp4a_signed && ctx.caps.has_dp4a_mixed,
                "thiếu SPV_KHR_integer_dot_product (dp4a)"
            );
            assert!(
                ctx.caps.has_coopmat && ctx.caps.coopmat_16x16x16_f16_f32,
                "thiếu VK_KHR_cooperative_matrix 16x16x16 f16->f32"
            );
            assert!(ctx.caps.is_uma_or_rebar, "kỳ vọng UMA hoặc ReBAR trên iGPU");
        }
    }

    fn encode_test_matrix(ty: GgmlType, out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<usize>) {
        let mut raw = Vec::new();
        let mut row_buf = vec![0.0f32; in_dim];
        for r in 0..out_dim {
            for (c, slot) in row_buf.iter_mut().enumerate() {
                let x = ((r * 131 + c * 17) as f32) * 0.013;
                *slot = ((x.sin() * 0.45) + ((x * 0.37).cos() * 0.25)) * 0.08;
            }
            match ty {
                GgmlType::F32 => {
                    for &v in &row_buf {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for &v in &row_buf {
                        raw.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    let mut b = vec![0u8; (in_dim / QK) * Q8_0_BLOCK_BYTES];
                    quantize_row_q8_0_disk(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                GgmlType::Q4_0 => {
                    let mut b = vec![0u8; (in_dim / QK) * Q4_0_BLOCK_BYTES];
                    quantize_row_q4_0(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                GgmlType::Q5_0 => {
                    let mut b = vec![0u8; (in_dim / QK) * Q5_0_BLOCK_BYTES];
                    quantize_row_q5_0(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                GgmlType::Iq4Nl => {
                    let mut b = vec![0u8; (in_dim / QK) * IQ4_NL_BLOCK_BYTES];
                    quantize_row_iq4_nl(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                GgmlType::Q4_K => {
                    let mut b = vec![0u8; (in_dim / QK_K) * Q4_K_BLOCK_BYTES];
                    quantize_row_q4_k(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                GgmlType::Q6_K => {
                    let mut b = vec![0u8; (in_dim / QK_K) * Q6_K_BLOCK_BYTES];
                    quantize_row_q6_k(&row_buf, &mut b).unwrap();
                    raw.extend_from_slice(&b);
                }
                other => panic!("unsupported {other:?}"),
            }
        }
        (raw, vec![out_dim, in_dim])
    }

    fn vk_upload_f32(arena: &Arc<VkArenaAllocator>, data: &[f32]) -> VkAllocatedBuffer {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(data));
        f32_slice_to_bytes(data, &mut bytes);
        arena
            .create_storage_from_bytes(&bytes, vk::BufferUsageFlags::TRANSFER_SRC)
            .unwrap()
    }

    fn vk_alloc_f32_zero(arena: &Arc<VkArenaAllocator>, len: usize) -> VkAllocatedBuffer {
        let bytes = vec![0u8; (len.max(4) * 4).div_ceil(4) * 4];
        arena
            .create_storage_from_bytes(&bytes, vk::BufferUsageFlags::TRANSFER_SRC)
            .unwrap()
    }

    fn vk_read_f32(
        ctx: &VkContext,
        arena: &Arc<VkArenaAllocator>,
        buf: &VkAllocatedBuffer,
        len: usize,
    ) -> Vec<f32> {
        let byte_len = len * 4;
        let mut bytes = vec![0u8; byte_len];
        if buf.is_host_mapped() {
            buf.read_bytes_at(0, &mut bytes).unwrap();
        } else {
            let stg = arena
                .allocate_buffer(
                    byte_len as u64,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    MemoryPoolKind::HostStaging,
                )
                .unwrap();
            ctx.submit_one_shot(|dev, cmd| {
                let reg = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(byte_len as u64)];
                // SAFETY: `buf` đã sync bằng barrier+fence trước khi gọi `vk_read_f32`.
                unsafe { dev.cmd_copy_buffer(cmd, buf.handle(), stg.handle(), &reg) };
            })
            .unwrap();
            stg.read_bytes_at(0, &mut bytes).unwrap();
        }
        let mut out = vec![0.0f32; len];
        bytes_to_f32_slice(&bytes, &mut out).unwrap();
        out
    }

    fn cpu_matmul_ref(
        view: &TensorView<'_>,
        x: &[f32],
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Vec<f32> {
        let kernels = KernelTable::scalar();
        let pool = ThreadPool::new(1);
        let mut out = vec![0.0f32; batch * out_dim];
        let mut q8_buf = vec![BlockQ8_0::default(); in_dim / QK];
        let mut q8k_buf = vec![BlockQ8_K::default(); in_dim.div_ceil(QK_K)];
        let mut qs = QuantScratch {
            q8: &mut q8_buf,
            q8k: &mut q8k_buf,
        };
        for m in 0..batch {
            matvec_with(
                view,
                &x[m * in_dim..(m + 1) * in_dim],
                &mut qs,
                &mut out[m * out_dim..(m + 1) * out_dim],
                &kernels,
                &pool,
            )
            .unwrap();
        }
        out
    }

    #[test]
    fn test_vk_coopmat_and_f16_gemm_parity() {
        let Some(ctx_raw) = init_vk_or_skip() else {
            return;
        };
        let ctx = Arc::new(ctx_raw);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipes = VkPipelines::new(Arc::clone(&ctx)).unwrap();
        let dummy = vk_alloc_f32_zero(&arena, 4);

        let dtypes = [
            (GgmlType::F32, 2e-3f32),
            (GgmlType::F16, 1e-2f32),
            (GgmlType::Q8_0, 1e-2f32),
            (GgmlType::Q4_0, 1e-2f32),
            (GgmlType::Q5_0, 1e-2f32),
            (GgmlType::Iq4Nl, 1e-2f32),
            (GgmlType::Q4_K, 1e-2f32),
            (GgmlType::Q6_K, 1e-2f32),
        ];
        let shapes = [
            (37usize, 256usize, 5usize),
            (37, 256, 17),
            (128, 256, 33),
            (64, 512, 64),
        ];

        for &(ty, tol) in &dtypes {
            for &(out_dim, in_dim, batch) in &shapes {
                let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
                let view = TensorView::with_name(&raw, &dims, ty, "gemm.test");
                let vk_mat = VkMatrix::upload(&arena, &view, 1024 * 1024).unwrap();
                let x: Vec<f32> = (0..batch * in_dim)
                    .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.025)
                    .collect();
                let cpu_out = cpu_matmul_ref(&view, &x, batch, out_dim, in_dim);
                let b_x = vk_upload_f32(&arena, &x);

                let mut modes = vec![false];
                if ty != GgmlType::F32 && ctx.caps.coopmat_16x16x16_f16_f32 {
                    modes.push(true);
                }
                for use_coopmat in modes {
                    let pipe = pipes.matmul_pipeline(ty, use_coopmat).unwrap();
                    let b_y = vk_alloc_f32_zero(&arena, batch * out_dim);
                    for slab in &vk_mat.slabs {
                        let gx = (slab.row_count as u32).div_ceil(64);
                        let gy = (batch as u32).div_ceil(64);
                        pipes
                            .dispatch_once(
                                pipe,
                                &dummy,
                                &[&slab.buffer, &b_x, &b_y],
                                &[
                                    in_dim as u32,
                                    slab.row_count as u32,
                                    slab.row_start as u32,
                                    batch as u32,
                                    0,
                                    0,
                                    out_dim as u32,
                                    0,
                                ],
                                (gx, gy, 1),
                            )
                            .unwrap();
                    }
                    let gpu_out = vk_read_f32(&ctx, &arena, &b_y, batch * out_dim);
                    let max_err = gpu_out
                        .iter()
                        .zip(&cpu_out)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= tol,
                        "GEMM {ty:?} coopmat={use_coopmat} shape=({batch}x{out_dim}x{in_dim}) max_err={max_err} > {tol}"
                    );
                    assert!(
                        cosine_sim(&gpu_out, &cpu_out) > 0.9995,
                        "GEMM {ty:?} coopmat={use_coopmat} cos={:.6}",
                        cosine_sim(&gpu_out, &cpu_out)
                    );
                }
            }
        }
    }

    #[test]
    fn test_vk_dp4a_gemv_q8_1_matches_cpu() {
        let Some(ctx_raw) = init_vk_or_skip() else {
            return;
        };
        let ctx = Arc::new(ctx_raw);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipes = VkPipelines::new(Arc::clone(&ctx)).unwrap();
        let dummy = vk_alloc_f32_zero(&arena, 4);

        let cases = [
            (
                GgmlType::F32,
                37usize,
                512usize,
                1024 * 1024,
                false,
                1e-3f32,
            ),
            (GgmlType::F16, 41, 512, 1024 * 1024, false, 1e-2),
            (GgmlType::Q8_0, 37, 96, 1024 * 1024, false, 1e-2),
            (GgmlType::Q8_0, 37, 256, 1024 * 1024, false, 1e-2),
            (GgmlType::Q4_0, 45, 96, 1024 * 1024, false, 1e-2),
            (GgmlType::Q4_0, 45, 512, 1024 * 1024, false, 1e-2),
            (GgmlType::Q5_0, 45, 96, 1024 * 1024, false, 1e-2),
            (GgmlType::Q5_0, 45, 512, 1024 * 1024, false, 1e-2),
            (GgmlType::Iq4Nl, 45, 96, 1024 * 1024, false, 1e-2),
            (GgmlType::Iq4Nl, 45, 512, 1024 * 1024, false, 1e-2),
            (GgmlType::Q4_K, 37, 1024, 1440, false, 1e-2),
            (GgmlType::Q4_K, 37, 1024, 1440, true, 2.0f32),
            (GgmlType::Q6_K, 41, 512, 1024 * 1024, false, 1e-2),
        ];

        let mut failed_msgs = Vec::new();
        for (ty, out_dim, in_dim, max_range, with_outlier, tol) in cases {
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "gemv.test");
            let vk_mat = VkMatrix::upload(&arena, &view, max_range).unwrap();
            let mut x: Vec<f32> = (0..in_dim)
                .map(|i| ((i as f32) * 0.083).sin() * 1.15)
                .collect();
            if with_outlier {
                x[17] = 3490.0;
                x[293] = -2810.0;
            }
            let cpu_out = cpu_matmul_ref(&view, &x, 1, out_dim, in_dim);
            let b_x = vk_upload_f32(&arena, &x);

            let uses_q8_1 = matches!(
                ty,
                GgmlType::Q8_0
                    | GgmlType::Q4_0
                    | GgmlType::Q5_0
                    | GgmlType::Iq4Nl
                    | GgmlType::Q4_K
                    | GgmlType::Q6_K
            ) && ctx.caps.has_dp4a_signed
                && ctx.caps.has_dp4a_mixed;

            let b_in = if uses_q8_1 {
                let n_blk = (in_dim / 32) as u32;
                let q8_bytes = (n_blk as usize) * 40;
                let stg = vec![0u8; q8_bytes];
                let q8_buf = arena
                    .create_storage_from_bytes(&stg, vk::BufferUsageFlags::TRANSFER_SRC)
                    .unwrap();
                pipes
                    .dispatch_once(
                        pipes.quantize_q8_1,
                        &dummy,
                        &[&b_x, &q8_buf],
                        &[n_blk, 0, 0, 0],
                        (n_blk.div_ceil(8), 1, 1),
                    )
                    .unwrap();
                q8_buf
            } else {
                b_x
            };

            let pipe = pipes.matvec_pipeline(ty, uses_q8_1).unwrap();
            let rows_per_wg = pipes.matvec_rows_per_wg(ty, uses_q8_1);
            let b_y = vk_alloc_f32_zero(&arena, out_dim);
            for slab in &vk_mat.slabs {
                pipes
                    .dispatch_once(
                        pipe,
                        &dummy,
                        &[&slab.buffer, &b_in, &b_y],
                        &[
                            in_dim as u32,
                            slab.row_count as u32,
                            slab.row_start as u32,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        ((slab.row_count as u32).div_ceil(rows_per_wg), 1, 1),
                    )
                    .unwrap();
            }
            let gpu_out = vk_read_f32(&ctx, &arena, &b_y, out_dim);
            if with_outlier {
                // Khi có outlier `~3500`, CPU `BlockQ8_K` (nhóm 256) mất chính xác trên phần tử lân cận,
                // còn GPU `Q8_1` (nhóm 32) bám sát kết quả giải nén `f32` gốc; kiểm tra hữu hạn + cosine >= 0.9999.
                let mut exact_ref = vec![0.0f32; out_dim];
                let mut row_f32 = vec![0.0f32; in_dim];
                for (r, slot) in exact_ref.iter_mut().enumerate() {
                    view.row_into(r, &mut row_f32).unwrap();
                    *slot = row_f32.iter().zip(&x).map(|(w, v)| w * v).sum();
                }
                assert!(
                    gpu_out.iter().all(|v| v.is_finite()),
                    "NaN/Inf trên outlier dp4a"
                );
                let max_err = gpu_out
                    .iter()
                    .zip(&exact_ref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let dot: f64 = gpu_out
                    .iter()
                    .zip(&exact_ref)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let na: f64 = gpu_out
                    .iter()
                    .map(|&a| (a as f64) * (a as f64))
                    .sum::<f64>()
                    .sqrt();
                let nb: f64 = exact_ref
                    .iter()
                    .map(|&b| (b as f64) * (b as f64))
                    .sum::<f64>()
                    .sqrt();
                let cos = dot / (na * nb + 1e-12);
                if max_err > tol || cos < 0.9999 {
                    failed_msgs.push(format!(
                        "GEMV {ty:?} outlier max_err_exact={max_err} > {tol} hoặc cos={cos:.6}"
                    ));
                }
            } else {
                let cos = cosine_sim(&gpu_out, &cpu_out);
                let max_err = gpu_out
                    .iter()
                    .zip(&cpu_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if max_err > tol || cos <= 0.999 {
                    failed_msgs.push(format!(
                        "GEMV {ty:?} dp4a={uses_q8_1} outlier=false ({out_dim}x{in_dim}) max_err={max_err} > {tol} hoặc cos={cos:.6}"
                    ));
                }
            }
        }
        assert!(failed_msgs.is_empty(), "{failed_msgs:?}");

        // Kiểm tra fused `rmsnorm_q8_1` + `matvec_q4_k_dp4a` vs CPU `rmsnorm` + `matvec_with`.
        let dim = 256usize;
        let out_dim = 32usize;
        let (raw, dims) = encode_test_matrix(GgmlType::Q4_K, out_dim, dim);
        let view = TensorView::with_name(&raw, &dims, GgmlType::Q4_K, "gemv.rms");
        let vk_mat = VkMatrix::upload(&arena, &view, 1024 * 1024).unwrap();
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.11).cos() * 2.5).collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 0.8 + ((i as f32) * 0.03).sin() * 0.2)
            .collect();
        let mut norm_cpu = vec![0.0f32; dim];
        rmsnorm(&x, &w, 1e-6, &mut norm_cpu);
        let cpu_out = cpu_matmul_ref(&view, &norm_cpu, 1, out_dim, dim);

        let b_x = vk_upload_f32(&arena, &x);
        let b_res = vk_alloc_f32_zero(&arena, dim);
        let b_w = vk_upload_f32(&arena, &w);
        let b_norm = vk_alloc_f32_zero(&arena, dim);
        let b_q8 = vk_alloc_f32_zero(&arena, (dim / 32) * 10);
        pipes
            .dispatch_once(
                pipes.rmsnorm_q8_1,
                &dummy,
                &[&b_x, &b_res, &b_w, &b_norm, &b_q8],
                &[1, dim as u32, 0, 1e-6f32.to_bits(), 0],
                (1, 1, 1),
            )
            .unwrap();
        let b_y = vk_alloc_f32_zero(&arena, out_dim);
        let pipe = pipes.matvec_pipeline(GgmlType::Q4_K, true).unwrap();
        let rows_per_wg = pipes.matvec_rows_per_wg(GgmlType::Q4_K, true);
        pipes
            .dispatch_once(
                pipe,
                &dummy,
                &[&vk_mat.slabs[0].buffer, &b_q8, &b_y],
                &[dim as u32, out_dim as u32, 0, 0, 0, 0, 0, 0],
                ((out_dim as u32).div_ceil(rows_per_wg), 1, 1),
            )
            .unwrap();
        let gpu_out = vk_read_f32(&ctx, &arena, &b_y, out_dim);
        let max_err = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-2, "rmsnorm_q8_1+dp4a max_err={max_err}");
    }

    #[test]
    fn test_vk_flash_attn_prefill_and_decode_parity() {
        let Some(ctx_raw) = init_vk_or_skip() else {
            return;
        };
        let ctx = Arc::new(ctx_raw);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipes = VkPipelines::new(Arc::clone(&ctx)).unwrap();
        let dummy = vk_alloc_f32_zero(&arena, 4);

        let n_heads = 16usize;
        let n_kv_heads = 8usize;
        let n_ctx = 320usize;
        let prefill_toks = 24usize;
        let total_kv = 260usize;
        let kernels = KernelTable::auto_detect();
        let pool = ThreadPool::new(2);

        for head_dim in [48usize, 128usize] {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let cfg = ModelConfig {
                arch: "qwen3".into(),
                n_layers: 1,
                d_model: n_heads * head_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                ffn_len: 256,
                vocab: 64,
                n_ctx,
                rms_eps: 1e-6,
                rope_theta: 10000.0,
                rope_dim: head_dim,
                has_qk_norm: false,
                tie_embeddings: false,
            };
            let q_width = cfg.q_width();
            let kv_width = cfg.kv_width();

            for (kv_ty, tol_prefill, tol_decode) in [
                (KvType::F32, 2e-3f32, 2e-3f32),
                (KvType::F16, 1.5e-2, 1.5e-2),
                (KvType::Q8, 6e-2, 6e-2),
            ] {
                let mut cpu_kv =
                    KvCache::with_options(&cfg, n_ctx, kv_ty, KvMode::Strict, false).unwrap();
                let mut vk_kv =
                    VkKvCache::new(&arena, &cfg, 1, n_ctx, kv_ty, KvMode::Strict, 64).unwrap();

                let k_all: Vec<f32> = (0..total_kv * kv_width)
                    .map(|i| (((i * 37) as f32) * 0.031).sin() * 0.9)
                    .collect();
                let v_all: Vec<f32> = (0..total_kv * kv_width)
                    .map(|i| (((i * 53) as f32) * 0.027).cos() * 0.9)
                    .collect();
                cpu_kv.append_batch(0, 0, total_kv, &k_all, &v_all).unwrap();
                vk_kv
                    .upload_range_from_cpu(&ctx, &cpu_kv, 0, total_kv)
                    .unwrap();

                let q_pre: Vec<f32> = (0..prefill_toks * q_width)
                    .map(|i| (((i * 19 + 3) as f32) * 0.043).sin() * 0.85)
                    .collect();
                let mut cpu_pre = vec![0.0f32; prefill_toks * q_width];
                flash_attention_prefill(
                    &cfg,
                    &cpu_kv,
                    0,
                    0,
                    prefill_toks,
                    &q_pre,
                    &mut cpu_pre,
                    &kernels,
                    &pool,
                )
                .unwrap();
                let b_q_pre = vk_upload_f32(&arena, &q_pre);
                let mut prefill_modes = vec![(false, (prefill_toks * n_heads) as u32, 1u32)];
                if ctx.caps.coopmat_16x16x16_f16_f32
                    && head_dim <= 128
                    && head_dim.is_multiple_of(16)
                {
                    prefill_modes.push((true, (prefill_toks as u32).div_ceil(32), n_heads as u32));
                }
                for (use_coop, gx, gy) in prefill_modes {
                    let pipe = pipes
                        .flash_attn_prefill_pipeline(head_dim, use_coop)
                        .unwrap();
                    let b_out = vk_alloc_f32_zero(&arena, prefill_toks * q_width);
                    pipes
                        .dispatch_once(
                            pipe,
                            &dummy,
                            &[
                                &b_q_pre,
                                &vk_kv.k_buf,
                                &vk_kv.v_buf,
                                &vk_kv.k_scales,
                                &vk_kv.v_scales,
                                &b_out,
                            ],
                            &[
                                0,
                                0,
                                prefill_toks as u32,
                                n_ctx as u32,
                                n_heads as u32,
                                n_kv_heads as u32,
                                head_dim as u32,
                                vk_kv.kv_type_code(),
                                scale.to_bits(),
                                0,
                                0,
                                0,
                            ],
                            (gx, gy, 1),
                        )
                        .unwrap();
                    let gpu_out = vk_read_f32(&ctx, &arena, &b_out, prefill_toks * q_width);
                    let max_err = gpu_out
                        .iter()
                        .zip(&cpu_pre)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= tol_prefill,
                        "FlashAttn prefill hd={head_dim} {kv_ty:?} coopmat={use_coop} max_err={max_err} > {tol_prefill}"
                    );
                    assert!(
                        cosine_sim(&gpu_out, &cpu_pre) > 0.9999,
                        "FlashAttn prefill hd={head_dim} {kv_ty:?} cos={:.6}",
                        cosine_sim(&gpu_out, &cpu_pre)
                    );
                }

                let pos = total_kv - 1;
                let q_dec: Vec<f32> = (0..q_width)
                    .map(|i| (((i * 23 + 5) as f32) * 0.051).cos() * 0.9)
                    .collect();
                let mut cpu_dec = vec![0.0f32; q_width];
                flash_attention_decode(&cfg, &cpu_kv, 0, total_kv, &q_dec, &mut cpu_dec, &kernels)
                    .unwrap();
                let b_q_dec = vk_upload_f32(&arena, &q_dec);
                let b_out_dec = vk_alloc_f32_zero(&arena, q_width);
                pipes
                    .dispatch_once(
                        pipes.flash_attn_decode,
                        &dummy,
                        &[
                            &b_q_dec,
                            &vk_kv.k_buf,
                            &vk_kv.v_buf,
                            &vk_kv.k_scales,
                            &vk_kv.v_scales,
                            &b_out_dec,
                        ],
                        &[
                            0,
                            pos as u32,
                            1,
                            n_ctx as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                            vk_kv.kv_type_code(),
                            scale.to_bits(),
                            0,
                            0,
                            0,
                        ],
                        (n_heads as u32, 1, 1),
                    )
                    .unwrap();
                let gpu_dec = vk_read_f32(&ctx, &arena, &b_out_dec, q_width);
                let max_err_dec = gpu_dec
                    .iter()
                    .zip(&cpu_dec)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_dec <= tol_decode,
                    "FlashAttn decode hd={head_dim} {kv_ty:?} max_err={max_err_dec} > {tol_decode}"
                );
                assert!(cosine_sim(&gpu_dec, &cpu_dec) > 0.9999);

                let split_count = 5u32;
                let b_meta = vk_alloc_f32_zero(&arena, n_heads * 8 * 2);
                let b_split = vk_alloc_f32_zero(&arena, n_heads * 8 * head_dim);
                let b_out_sk = vk_alloc_f32_zero(&arena, q_width);
                let sk_push = [
                    0,
                    pos as u32,
                    1,
                    n_ctx as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    vk_kv.kv_type_code(),
                    scale.to_bits(),
                    0,
                    split_count,
                    0,
                ];
                pipes
                    .dispatch_once(
                        pipes.flash_attn_splitk_part,
                        &dummy,
                        &[
                            &b_q_dec,
                            &vk_kv.k_buf,
                            &vk_kv.v_buf,
                            &vk_kv.k_scales,
                            &vk_kv.v_scales,
                            &b_meta,
                            &b_split,
                            &b_out_sk,
                        ],
                        &sk_push,
                        (n_heads as u32, split_count, 1),
                    )
                    .unwrap();
                pipes
                    .dispatch_once(
                        pipes.flash_attn_splitk_reduce,
                        &dummy,
                        &[
                            &b_q_dec,
                            &vk_kv.k_buf,
                            &vk_kv.v_buf,
                            &vk_kv.k_scales,
                            &vk_kv.v_scales,
                            &b_meta,
                            &b_split,
                            &b_out_sk,
                        ],
                        &sk_push,
                        (n_heads as u32, 1, 1),
                    )
                    .unwrap();
                let gpu_sk = vk_read_f32(&ctx, &arena, &b_out_sk, q_width);
                let max_err_sk = gpu_sk
                    .iter()
                    .zip(&cpu_dec)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_sk <= tol_decode,
                    "FlashAttn split-K hd={head_dim} {kv_ty:?} max_err={max_err_sk} > {tol_decode}"
                );
                assert!(cosine_sim(&gpu_sk, &cpu_dec) > 0.9999);
                vk_kv.truncate(prefill_toks).unwrap();
            }
        }

        // Kiểm tra parity `KvMode::Shift` + `truncate` end-to-end so với CPU.
        let tmp_shift =
            std::env::temp_dir().join(format!("mm_v7_kv_shift_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp_shift).unwrap();
        let g = GgufFile::open(&tmp_shift).unwrap();
        let m = Model::load(&g).unwrap();
        let shift_opts = |dev: DeviceMode| SessionOptions {
            device: dev,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 4,
            kv_type: KvType::F32,
            kv_mode: KvMode::Shift { sink_tokens: 4 },
            ..Default::default()
        };
        let mut cpu_s = Session::with_options(&m, 16, shift_opts(DeviceMode::Cpu)).unwrap();
        let mut vk_s = Session::with_options(&m, 16, shift_opts(DeviceMode::Gpu)).unwrap();
        let init_toks: Vec<u32> = (1..=10u32).collect();
        cpu_s.prefill(&init_toks).unwrap();
        vk_s.prefill(&init_toks).unwrap();
        for tok in 11..=20u32 {
            cpu_s.step(tok).unwrap();
            vk_s.step(tok).unwrap();
        }
        assert!(vk_s.shift_count() > 0 && vk_s.shift_count() == cpu_s.shift_count());
        let cut = vk_s.pos() - 2;
        cpu_s.truncate(cut).unwrap();
        vk_s.truncate(cut).unwrap();
        let cpu_after = cpu_s.step(21).unwrap().to_vec();
        let vk_after = vk_s.step(21).unwrap().to_vec();
        let max_shift_err = vk_after
            .iter()
            .zip(&cpu_after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_shift_err < 1e-4 && cosine_sim(&vk_after, &cpu_after) > 0.99999,
            "KvMode::Shift + truncate parity lệch: max_err={max_shift_err}"
        );
        let _ = std::fs::remove_file(&tmp_shift);
    }

    #[test]
    fn test_vk_full_forward_qwen3_and_minimind3() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("models");
        let specs = [
            (
                "minimind-3-f32.gguf",
                KvType::F32,
                16usize,
                16usize,
                0.9999f64,
                1.0f64,
            ),
            (
                "parta-78m-f16.gguf",
                KvType::F32,
                16usize,
                16usize,
                0.9999f64,
                1.0f64,
            ),
            (
                "qwen3-0.6b-f16.gguf",
                KvType::F32,
                16usize,
                16usize,
                0.9999f64,
                1.0f64,
            ),
            (
                "minimind-3-q4_k_m.gguf",
                KvType::F16,
                16usize,
                16usize,
                0.999f64,
                0.93f64,
            ),
            (
                "parta-78m-q4_k_m.gguf",
                KvType::F16,
                16usize,
                16usize,
                0.999f64,
                0.0f64,
            ),
            // `qwen3-0.6b-f16.gguf` ở trên siết `>= 0.9999` & `1.0`; bản Q4_K_M lệch nhẹ giữa CPU `Q8_K` 256 phần tử và Vulkan `f16` coopmat.
            (
                "qwen3-0.6b-q4_k_m.gguf",
                KvType::F16,
                32usize,
                16usize,
                0.9975f64,
                0.93f64,
            ),
        ];

        for (file, kv_type, prompt_len, dec_steps, min_cos, min_match) in specs {
            let path = models_dir.join(file);
            if !path.exists() {
                if require_vulkan() {
                    panic!("MM_REQUIRE_VULKAN=1 nhưng thiếu model benchmark {path:?}");
                }
                eprintln!("[skip] thiếu {path:?}");
                continue;
            }
            let gguf = GgufFile::open(&path).unwrap();
            let model = Model::load(&gguf).unwrap();
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|i| ((i * 17 + 11) % (model.cfg.vocab.saturating_sub(4).max(1))) as u32 + 1)
                .collect();

            let mut cpu_sess = Session::with_options(
                &model,
                256,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type,
                    ..Default::default()
                },
            )
            .unwrap();
            let cpu_pre = cpu_sess.prefill(&prompt).unwrap().to_vec();
            let mut cpu_toks = Vec::new();
            let mut cpu_step_logits = Vec::new();
            if min_match == 0.0 {
                for step_i in 0..dec_steps {
                    let tok =
                        ((step_i as u32) % (model.cfg.vocab.saturating_sub(2) as u32).max(1)) + 1;
                    cpu_step_logits.push(cpu_sess.step(tok).unwrap().to_vec());
                }
            } else {
                let mut next_tok = argmax_idx(&cpu_pre);
                for _ in 0..dec_steps {
                    cpu_toks.push(next_tok);
                    let l = cpu_sess.step(next_tok).unwrap();
                    next_tok = argmax_idx(l);
                }
            }

            for offload in [GpuOffload::Prefill, GpuOffload::All] {
                let mut vk_sess = Session::with_options(
                    &model,
                    256,
                    SessionOptions {
                        device: DeviceMode::Gpu,
                        gpu_backend: GpuBackend::Vulkan,
                        gpu_offload: offload,
                        gpu_min_prompt: 4,
                        gpu_prefill_chunk: 64,
                        kv_type,
                        rope_layout: RopeLayout::HalfSplit,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(vk_sess.backend_label().contains("vulkan"));
                let vk_pre = vk_sess.prefill(&prompt).unwrap().to_vec();
                assert!(
                    vk_pre.iter().all(|v| v.is_finite()),
                    "{file} {offload:?} NaN logits"
                );
                let cos = cosine_sim(&cpu_pre, &vk_pre);
                assert!(
                    cos >= min_cos,
                    "{file} {offload:?} prefill cosine quá thấp: {cos:.6} < {min_cos}"
                );

                let mut g = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
                if min_match == 0.0 {
                    for (step_i, cpu_l) in cpu_step_logits.iter().enumerate() {
                        let tok = ((step_i as u32)
                            % (model.cfg.vocab.saturating_sub(2) as u32).max(1))
                            + 1;
                        let vk_l = vk_sess.step(tok).unwrap();
                        assert!(
                            vk_l.iter().all(|v| v.is_finite()),
                            "{file} {offload:?} step {step_i} NaN logits"
                        );
                        let step_cos = cosine_sim(cpu_l, vk_l);
                        assert!(
                            step_cos >= min_cos,
                            "{file} {offload:?} teacher-forced step {step_i} cos={step_cos:.6} < {min_cos}"
                        );
                    }
                    let sampled = vk_sess.step_sample(1, &mut g, &[], None, false).unwrap();
                    assert!((sampled as usize) < model.cfg.vocab);
                } else {
                    let mut vk_toks = Vec::with_capacity(dec_steps);
                    let mut cur = argmax_idx(&vk_pre);
                    for _ in 0..dec_steps {
                        vk_toks.push(cur);
                        cur = vk_sess.step_sample(cur, &mut g, &[], None, false).unwrap();
                    }
                    let matches = cpu_toks
                        .iter()
                        .zip(&vk_toks)
                        .filter(|(a, b)| a == b)
                        .count();
                    let ratio = (matches as f64) / (dec_steps as f64);
                    assert!(
                        ratio >= min_match,
                        "{file} {offload:?}: cpu={cpu_toks:?} vk={vk_toks:?} ratio={ratio:.3} < {min_match}"
                    );
                }
            }
        }
    }

    fn argmax_idx(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn test_vk_full_decode_zero_alloc() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("mm_v7_zalloc_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let model = Model::load(&gguf).unwrap();

        let mut sess = Session::with_options(
            &model,
            16,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                kv_type: KvType::Q8,
                kv_mode: KvMode::Shift { sink_tokens: 4 },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(sess.is_full_gpu());
        assert_eq!(sess.backend_label(), "vulkan");
        sess.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();

        for i in 0..32u32 {
            let logits = sess.step((i % 100) + 1).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
        }
        assert_eq!(
            sess.gpu_decode_allocs(),
            0,
            "Full-GPU decode phải có 0 alloc"
        );
        assert!(
            sess.shift_count() > 0,
            "KvMode::Shift phải quay vòng sau 38 token"
        );

        let mut topk40 = Sampler::new(
            model.cfg.vocab,
            SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                seed: 42,
            },
        );
        let tok = sess.step_sample(7, &mut topk40, &[], None, false).unwrap();
        assert!((tok as usize) < model.cfg.vocab);
        assert_eq!(sess.gpu_decode_allocs(), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_chunked_prefill_1024_no_tdr() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let qwen_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("models")
            .join("qwen3-0.6b-q4_k_m.gguf");
        let tmp_selftest =
            std::env::temp_dir().join(format!("mm_v7_chunk_{}.gguf", std::process::id()));
        let (path, n_tok, chunk, n_ctx, clean_tmp) = if qwen_path.exists() {
            (qwen_path, 1024usize, 256usize, 1280usize, false)
        } else {
            write_selftest_gguf(&tmp_selftest).unwrap();
            (tmp_selftest.clone(), 384usize, 128usize, 512usize, true)
        };

        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();
        let prompt: Vec<u32> = (0..n_tok)
            .map(|i| ((i * 29 + 5) % (model.cfg.vocab.saturating_sub(2).max(1))) as u32 + 1)
            .collect();

        // Đối chiếu Hybrid chunked với Full-GPU Vulkan (hoặc CPU trên selftest nhỏ).
        let mut ref_sess = Session::with_options(
            &model,
            n_ctx,
            SessionOptions {
                device: if clean_tmp {
                    DeviceMode::Cpu
                } else {
                    DeviceMode::Gpu
                },
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                gpu_prefill_chunk: n_tok.min(512),
                kv_type: KvType::F16,
                ..Default::default()
            },
        )
        .unwrap();
        let ref_logits = ref_sess.prefill(&prompt).unwrap().to_vec();

        let mut vk_sess = Session::with_options(
            &model,
            n_ctx,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::Prefill,
                gpu_min_prompt: 4,
                gpu_prefill_chunk: chunk,
                kv_type: KvType::F16,
                ..Default::default()
            },
        )
        .unwrap();
        let vk_logits = vk_sess.prefill(&prompt).unwrap().to_vec();
        assert!(
            vk_logits.iter().all(|v| v.is_finite()),
            "NaN/Inf trên {n_tok}-tok prefill"
        );
        assert!(
            cosine_sim(&ref_logits, &vk_logits) >= 0.998,
            "{n_tok}-tok chunked prefill cosine={:.6}",
            cosine_sim(&ref_logits, &vk_logits)
        );
        assert_eq!(argmax_idx(&ref_logits), argmax_idx(&vk_logits));
        if clean_tmp {
            let _ = std::fs::remove_file(&tmp_selftest);
        }
    }

    #[test]
    fn test_vk_v71_coopmat128_embed_and_gqa_splitk_q8() {
        let Some(ctx_raw) = init_vk_or_skip() else {
            return;
        };
        let ctx = Arc::new(ctx_raw);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipes = VkPipelines::new(Arc::clone(&ctx)).unwrap();
        let dummy = vk_alloc_f32_zero(&arena, 4);

        // 1) Kiem chung `embed_tokens` tren tat ca 6 kieu du lieu (ke ca Q8_0/Q4_0 le block).
        let embed_cases = [
            (GgmlType::F32, 0u32, 96usize, 1e-5f32),
            (GgmlType::F16, 1, 96, 2e-3),
            (GgmlType::Q8_0, 2, 96, 1e-4),
            (GgmlType::Q4_0, 3, 96, 1e-4),
            (GgmlType::Q4_K, 4, 256, 1e-4),
            (GgmlType::Q6_K, 5, 256, 1e-4),
        ];
        let vocab = 12usize;
        let tok_ids = [0u32, 3, 7, 11, 2];
        let mut tok_bytes = Vec::new();
        u32_slice_to_bytes(&tok_ids, &mut tok_bytes);
        let b_toks = arena
            .create_storage_from_bytes(&tok_bytes, vk::BufferUsageFlags::TRANSFER_SRC)
            .unwrap();
        for (ty, ty_code, dim, tol) in embed_cases {
            let (raw, dims) = encode_test_matrix(ty, vocab, dim);
            let view = TensorView::with_name(&raw, &dims, ty, "embd.test");
            let vk_mat = VkMatrix::upload(&arena, &view, 1024 * 1024).unwrap();
            let b_out = vk_alloc_f32_zero(&arena, tok_ids.len() * dim);
            pipes
                .dispatch_once(
                    pipes.embed_tokens,
                    &dummy,
                    &[&b_toks, &vk_mat.slabs[0].buffer, &b_out],
                    &[tok_ids.len() as u32, dim as u32, vocab as u32, ty_code],
                    (tok_ids.len() as u32, 1, 1),
                )
                .unwrap();
            let gpu_embd = vk_read_f32(&ctx, &arena, &b_out, tok_ids.len() * dim);
            let mut cpu_row = vec![0.0f32; dim];
            for (ti, &tok) in tok_ids.iter().enumerate() {
                view.row_into(tok as usize, &mut cpu_row).unwrap();
                let sl = &gpu_embd[ti * dim..(ti + 1) * dim];
                let max_err = sl
                    .iter()
                    .zip(&cpu_row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= tol,
                    "embed_tokens {ty:?} tok={tok} max_err={max_err} > {tol}"
                );
            }
        }

        // 2) Kiem chung 5 shader `matmul_*_coopmat_128` voi cả x_is_f16=0 va x_is_f16=1 (batch=131, out=165).
        if ctx.caps.coopmat_16x16x16_f16_f32 && ctx.caps.has_f16_int8 && ctx.caps.supports_wave32 {
            let batch = 131usize;
            let out_dim = 165usize;
            let in_dim = 256usize;
            let x: Vec<f32> = (0..batch * in_dim)
                .map(|i| (((i * 19 + 3) % 89) as f32 - 44.0) * 0.022)
                .collect();
            let b_x_f32 = vk_upload_f32(&arena, &x);
            let x_f16_u32: Vec<u32> = x
                .chunks_exact(2)
                .map(|p| {
                    let lo = half::f16::from_f32(p[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(p[1]).to_bits() as u32;
                    lo | (hi << 16)
                })
                .collect();
            let mut x_f16_bytes = Vec::new();
            u32_slice_to_bytes(&x_f16_u32, &mut x_f16_bytes);
            let b_x_f16 = arena
                .create_storage_from_bytes(&x_f16_bytes, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap();

            for ty in [
                GgmlType::F16,
                GgmlType::Q8_0,
                GgmlType::Q4_0,
                GgmlType::Q4_K,
                GgmlType::Q6_K,
            ] {
                let Some(pipe128) = pipes.matmul_coopmat_128_pipeline(ty) else {
                    continue;
                };
                let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
                let view = TensorView::with_name(&raw, &dims, ty, "gemm128.test");
                let vk_mat = VkMatrix::upload(&arena, &view, 4 * 1024 * 1024).unwrap();
                let cpu_out = cpu_matmul_ref(&view, &x, batch, out_dim, in_dim);
                for (x_is_f16, x_buf) in [(0u32, &b_x_f32), (1u32, &b_x_f16)] {
                    let b_y = vk_alloc_f32_zero(&arena, batch * out_dim);
                    pipes
                        .dispatch_once(
                            pipe128,
                            &dummy,
                            &[&vk_mat.slabs[0].buffer, x_buf, &b_y],
                            &[
                                in_dim as u32,
                                out_dim as u32,
                                0,
                                batch as u32,
                                0,
                                0,
                                out_dim as u32,
                                x_is_f16,
                            ],
                            (
                                (out_dim as u32).div_ceil(64),
                                (batch as u32).div_ceil(128),
                                1,
                            ),
                        )
                        .unwrap();
                    let gpu_out = vk_read_f32(&ctx, &arena, &b_y, batch * out_dim);
                    let cos = cosine_sim(&gpu_out, &cpu_out);
                    assert!(
                        cos > 0.9995,
                        "coopmat_128 {ty:?} x_is_f16={x_is_f16} cos={cos:.6}"
                    );
                }
            }
        }

        // 3) Kiem chung GQA Split-K Flash-Decoding (pad2=1) + xuat Q8_1 (pad2=2) -> matvec_q4_k_dp4a.
        let n_heads = 16usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let n_ctx = 300usize;
        let total_kv = 260usize;
        let cfg = ModelConfig {
            arch: "qwen3".into(),
            n_layers: 1,
            d_model: n_heads * head_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_len: 256,
            vocab: 64,
            n_ctx,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: head_dim,
            has_qk_norm: false,
            tie_embeddings: false,
        };
        let q_width = cfg.q_width();
        let kv_width = cfg.kv_width();
        let mut cpu_kv =
            KvCache::with_options(&cfg, n_ctx, KvType::Q8, KvMode::Strict, false).unwrap();
        let vk_kv = VkKvCache::new(&arena, &cfg, 1, n_ctx, KvType::Q8, KvMode::Strict, 64).unwrap();
        let k_all: Vec<f32> = (0..total_kv * kv_width)
            .map(|i| (((i * 31) as f32) * 0.023).sin() * 0.8)
            .collect();
        let v_all: Vec<f32> = (0..total_kv * kv_width)
            .map(|i| (((i * 41) as f32) * 0.019).cos() * 0.8)
            .collect();
        cpu_kv.append_batch(0, 0, total_kv, &k_all, &v_all).unwrap();
        vk_kv
            .upload_range_from_cpu(&ctx, &cpu_kv, 0, total_kv)
            .unwrap();
        let q_dec: Vec<f32> = (0..q_width)
            .map(|i| (((i * 17 + 9) as f32) * 0.037).sin() * 0.9)
            .collect();
        let mut cpu_dec = vec![0.0f32; q_width];
        let kernels = KernelTable::auto_detect();
        flash_attention_decode(&cfg, &cpu_kv, 0, total_kv, &q_dec, &mut cpu_dec, &kernels).unwrap();

        let b_q_dec = vk_upload_f32(&arena, &q_dec);
        let b_meta = vk_alloc_f32_zero(&arena, n_heads * 8 * 2);
        let b_split = vk_alloc_f32_zero(&arena, n_heads * 8 * head_dim);
        let b_out_dummy = vk_alloc_f32_zero(&arena, q_width);
        let b_q8 = vk_alloc_f32_zero(&arena, (q_width / 32) * 10);
        let split_count = 4u32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        pipes
            .dispatch_once(
                pipes.flash_attn_splitk_part,
                &dummy,
                &[
                    &b_q_dec,
                    &vk_kv.k_buf,
                    &vk_kv.v_buf,
                    &vk_kv.k_scales,
                    &vk_kv.v_scales,
                    &b_meta,
                    &b_split,
                    &b_out_dummy,
                ],
                &[
                    0,
                    (total_kv - 1) as u32,
                    1,
                    n_ctx as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    vk_kv.kv_type_code(),
                    scale.to_bits(),
                    0,
                    split_count,
                    1u32,
                ],
                (n_kv_heads as u32, split_count, 1),
            )
            .unwrap();
        pipes
            .dispatch_once(
                pipes.flash_attn_splitk_reduce,
                &dummy,
                &[
                    &b_q8,
                    &dummy,
                    &dummy,
                    &dummy,
                    &dummy,
                    &b_meta,
                    &b_split,
                    &b_out_dummy,
                ],
                &[
                    0,
                    (total_kv - 1) as u32,
                    1,
                    n_ctx as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    vk_kv.kv_type_code(),
                    scale.to_bits(),
                    0,
                    split_count,
                    2u32,
                ],
                (n_heads as u32, 1, 1),
            )
            .unwrap();
        let (w_raw, w_dims) = encode_test_matrix(GgmlType::Q4_K, 64, q_width);
        let w_view = TensorView::with_name(&w_raw, &w_dims, GgmlType::Q4_K, "wo.gqa");
        let vk_w = VkMatrix::upload(&arena, &w_view, 1024 * 1024).unwrap();
        let cpu_wo = cpu_matmul_ref(&w_view, &cpu_dec, 1, 64, q_width);
        let b_wo = vk_alloc_f32_zero(&arena, 64);
        let dp4a_pipe = pipes.matvec_pipeline(GgmlType::Q4_K, true).unwrap();
        pipes
            .dispatch_once(
                dp4a_pipe,
                &dummy,
                &[&vk_w.slabs[0].buffer, &b_q8, &b_wo],
                &[q_width as u32, 64, 0, 0, 0, 0, 0, 0],
                (
                    64u32.div_ceil(pipes.matvec_rows_per_wg(GgmlType::Q4_K, true)),
                    1,
                    1,
                ),
            )
            .unwrap();
        let gpu_wo = vk_read_f32(&ctx, &arena, &b_wo, 64);
        let cos_wo = cosine_sim(&gpu_wo, &cpu_wo);
        assert!(
            cos_wo > 0.999,
            "GQA split-k Q8_1 -> dp4a Wo cos={cos_wo:.6}"
        );

        // 4) Kiem chung `swiglu.comp` da workgroup (64 WGs, batch=128, ff=256) cho Split va Fused, f32 & f16x2.
        let sw_batch = 128usize;
        let sw_ff = 256usize;
        let sw_len = sw_batch * sw_ff;
        let gate_in_vec: Vec<f32> = (0..sw_len)
            .map(|i| ((i as f32) * 0.017).sin() * 2.5)
            .collect();
        let up_in_vec: Vec<f32> = (0..sw_len)
            .map(|i| ((i as f32) * 0.023).cos() * 1.8)
            .collect();
        let mut fused_in_vec = Vec::with_capacity(sw_len * 2);
        for tok in 0..sw_batch {
            let off = tok * sw_ff;
            fused_in_vec.extend_from_slice(&gate_in_vec[off..off + sw_ff]);
            fused_in_vec.extend_from_slice(&up_in_vec[off..off + sw_ff]);
        }
        let cpu_sw: Vec<f32> = gate_in_vec
            .iter()
            .zip(&up_in_vec)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let b_gate_in = vk_upload_f32(&arena, &gate_in_vec);
        let b_up_split = vk_upload_f32(&arena, &up_in_vec);
        let b_up_fused = vk_upload_f32(&arena, &fused_in_vec);
        for (label, fused_stride, b_up, b_gin) in [
            ("split", 0u32, &b_up_split, &b_gate_in),
            ("fused", sw_ff as u32, &b_up_fused, &dummy),
        ] {
            for (pad0, tol) in [(1u32, 2e-2f32), (0u32, 1e-4f32)] {
                let b_gate_out = vk_alloc_f32_zero(&arena, sw_len);
                let gx = if pad0 != 0 {
                    ((sw_len as u32) >> 1).div_ceil(256)
                } else {
                    (sw_len as u32).div_ceil(256)
                };
                pipes
                    .dispatch_once(
                        pipes.swiglu,
                        &dummy,
                        &[&b_gate_out, b_up, b_gin],
                        &[sw_len as u32, fused_stride, pad0, 0],
                        (gx, 1, 1),
                    )
                    .unwrap();
                let max_err = if pad0 != 0 {
                    let packed = vk_read_f32(&ctx, &arena, &b_gate_out, sw_len / 2);
                    packed
                        .iter()
                        .enumerate()
                        .map(|(i2, &v)| {
                            let w = v.to_bits();
                            let y0 = half::f16::from_bits((w & 0xFFFF) as u16).to_f32();
                            let y1 = half::f16::from_bits((w >> 16) as u16).to_f32();
                            (y0 - cpu_sw[i2 * 2])
                                .abs()
                                .max((y1 - cpu_sw[i2 * 2 + 1]).abs())
                        })
                        .fold(0.0f32, f32::max)
                } else {
                    let out = vk_read_f32(&ctx, &arena, &b_gate_out, sw_len);
                    out.iter()
                        .zip(&cpu_sw)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                };
                assert!(
                    max_err <= tol,
                    "swiglu {label} pad0={pad0} max_err={max_err} > {tol}"
                );
            }
        }
    }

    #[test]
    fn test_vk_masked_topk_parity() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("mm_v83_mask_topk_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&gf).unwrap();
        let vocab = m.cfg.vocab;
        let mask_words = vocab.div_ceil(64);

        let make_opts = |dev: DeviceMode| SessionOptions {
            device: dev,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 4,
            kv_type: KvType::F32,
            ..Default::default()
        };
        let mut cpu_s = Session::with_options(&m, 64, make_opts(DeviceMode::Cpu)).unwrap();
        let mut vk_s = Session::with_options(&m, 64, make_opts(DeviceMode::Gpu)).unwrap();

        let prompt = [1u32, 2, 3, 4];
        let cpu_logits0 = cpu_s.prefill(&prompt).unwrap().to_vec();
        let _ = vk_s.prefill(&prompt).unwrap();
        let base_allocs = vk_s.gpu_decode_allocs();

        // Tìm argmax hiện tại để tạo mask bắt buộc loại bỏ argmax.
        let mut argmax_id = 0usize;
        let mut argmax_val = f32::NEG_INFINITY;
        for (i, &v) in cpu_logits0.iter().enumerate() {
            if v > argmax_val {
                argmax_val = v;
                argmax_id = i;
            }
        }

        // Case A: Greedy (top_k=1, Wave32 fast path) với mask 1 token duy nhất và mask dày loại argmax.
        let mut mask_single = vec![0u64; mask_words];
        let forced = (argmax_id + 7) % vocab;
        mask_single[forced >> 6] |= 1u64 << (forced & 63);

        let mut mask_dense = vec![u64::MAX; mask_words];
        mask_dense[argmax_id >> 6] &= !(1u64 << (argmax_id & 63));
        // Clear bits past vocab
        let rem = vocab & 63;
        if rem != 0 {
            mask_dense[mask_words - 1] &= (1u64 << rem) - 1;
        }

        let mut mask_sparse = vec![0u64; mask_words];
        for i in (0..vocab).step_by((vocab / 9).max(1)).take(9) {
            mask_sparse[i >> 6] |= 1u64 << (i & 63);
        }

        let mut g_cpu = Sampler::new(vocab, SamplerConfig::greedy());
        let mut g_vk = Sampler::new(vocab, SamplerConfig::greedy());

        let t_cpu_1 = cpu_s
            .step_sample(5, &mut g_cpu, &[], Some(&mask_single), false)
            .unwrap();
        let t_vk_1 = vk_s
            .step_sample(5, &mut g_vk, &[], Some(&mask_single), false)
            .unwrap();
        assert_eq!(t_vk_1, forced as u32, "single mask must pick forced token");
        assert_eq!(t_vk_1, t_cpu_1, "greedy single-token mask parity");

        let t_cpu_2 = cpu_s
            .step_sample(t_cpu_1, &mut g_cpu, &[], Some(&mask_dense), false)
            .unwrap();
        let t_vk_2 = vk_s
            .step_sample(t_vk_1, &mut g_vk, &[], Some(&mask_dense), false)
            .unwrap();
        assert_eq!(t_vk_2, t_cpu_2, "greedy dense mask parity");

        // Case B: Stochastic (top_k=16, general path, fixed seed) với mask thưa < 16 token & mask dày.
        let s_cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 16,
            seed: 42,
            ..Default::default()
        };
        let mut s_cpu = Sampler::new(vocab, s_cfg.clone());
        let mut s_vk = Sampler::new(vocab, s_cfg);

        let t_cpu_3 = cpu_s
            .step_sample(t_cpu_2, &mut s_cpu, &[], Some(&mask_sparse), false)
            .unwrap();
        let t_vk_3 = vk_s
            .step_sample(t_vk_2, &mut s_vk, &[], Some(&mask_sparse), false)
            .unwrap();
        assert_eq!(t_vk_3, t_cpu_3, "top_k=16 sparse mask parity");

        let t_cpu_4 = cpu_s
            .step_sample(t_cpu_3, &mut s_cpu, &[], Some(&mask_dense), false)
            .unwrap();
        let t_vk_4 = vk_s
            .step_sample(t_vk_3, &mut s_vk, &[], Some(&mask_dense), false)
            .unwrap();
        assert_eq!(t_vk_4, t_cpu_4, "top_k=16 dense mask parity");

        assert_eq!(
            vk_s.gpu_decode_allocs(),
            base_allocs,
            "masked GPU top-k must perform 0 GPU allocations during decode"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_batched_verify_matches_sequential() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("mm_v90_vk_verify_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&gf).unwrap();

        let prompt: Vec<u32> = (1..=18).collect();
        let verify_toks = [19u32, 20, 21, 22, 23];
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
            let make_opts = || SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                kv_type,
                ..Default::default()
            };
            let mut seq_s = Session::with_options(&m, 64, make_opts()).unwrap();
            let mut bat_s = Session::with_options(&m, 64, make_opts()).unwrap();
            let _ = seq_s.prefill(&prompt).unwrap();
            let _ = bat_s.prefill(&prompt).unwrap();

            let seq_logits = seq_s.forward_all(&verify_toks).unwrap();
            let bat_logits = bat_s.forward_all_batched(&verify_toks).unwrap();
            assert_eq!(seq_logits.len(), bat_logits.len());
            assert_eq!(seq_s.pos(), bat_s.pos());

            for (row, (sr, br)) in seq_logits.iter().zip(&bat_logits).enumerate() {
                let cos = cosine_sim(sr, br);
                assert!(
                    1.0 - cos < 1e-3,
                    "batched verify kv={kv_type:?} row={row} 1-cos={:.3e} >= 1e-3",
                    1.0 - cos
                );
                assert_eq!(
                    argmax(sr),
                    argmax(br),
                    "batched verify kv={kv_type:?} row={row} top1 mismatch"
                );
            }

            // Verify truncate after batched verify restores KV cache accurately.
            let keep_len = prompt.len() + 2;
            seq_s.truncate(keep_len).unwrap();
            bat_s.truncate(keep_len).unwrap();
            let s_next = seq_s.step(42).unwrap().to_vec();
            let b_next = bat_s.step(42).unwrap().to_vec();
            let cos_after = cosine_sim(&s_next, &b_next);
            assert!(
                1.0 - cos_after < 1e-3,
                "post-truncate kv={kv_type:?} step 1-cos={:.3e} >= 1e-3",
                1.0 - cos_after
            );
            let sa = argmax(&s_next);
            let ba = argmax(&b_next);
            let tie_gap = (s_next[sa] - s_next[ba]).abs();
            assert!(
                sa == ba || tie_gap < 1e-4,
                "post-truncate kv={kv_type:?} top1 mismatch {sa} vs {ba} (1-cos={:.3e}, tie_gap={tie_gap:.3e})",
                1.0 - cos_after
            );
        }

        // Regression test cho loi AMD RDNA3 `flash_attn_prefill_coopmat` tai n_prompt=48 kv=q8.
        let mm_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/minimind-3-q4_k_m.gguf");
        if mm_path.exists() {
            let mm_gf = GgufFile::open(&mm_path).unwrap();
            let mm = Model::load(&mm_gf).unwrap();
            let p48: Vec<u32> = (0..48)
                .map(|i| (((i * 13 + 3) % mm.cfg.vocab.max(1)) as u32).max(1))
                .collect();
            let mut cpu_s = Session::with_options(
                &mm,
                64,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type: KvType::Q8,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut vk_s = Session::with_options(
                &mm,
                64,
                SessionOptions {
                    device: DeviceMode::Gpu,
                    gpu_backend: GpuBackend::Vulkan,
                    gpu_offload: GpuOffload::All,
                    gpu_min_prompt: 1,
                    gpu_prefill_chunk: 48,
                    kv_type: KvType::Q8,
                    ..Default::default()
                },
            )
            .unwrap();
            let c_log = cpu_s.prefill(&p48).unwrap().to_vec();
            let v_log = vk_s.prefill(&p48).unwrap().to_vec();
            let cos48 = cosine_sim(&c_log, &v_log);
            assert!(
                1.0 - cos48 < 5e-2,
                "MiniMind-3 n=48 kv=q8 regression: 1-cos={:.3e}",
                1.0 - cos48
            );
            assert_eq!(
                argmax(&c_log),
                argmax(&v_log),
                "MiniMind-3 n=48 kv=q8 top1 mismatch"
            );
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_eagle_feature_tap_matches_cpu() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("mm_v91_vk_etap_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&gf).unwrap();
        let d = m.cfg.d_model;
        let tap = [0usize, m.cfg.n_layers - 1, m.cfg.n_layers - 1];
        let prompt = [1u32, 2, 3, 4, 5, 6];
        let verify_toks = [7u32, 8, 9, 10, 11];

        for kv_type in [KvType::F32, KvType::Q8] {
            let mut cpu_s = Session::with_options(
                &m,
                64,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut vk_s = Session::with_options(
                &m,
                64,
                SessionOptions {
                    device: DeviceMode::Gpu,
                    gpu_backend: GpuBackend::Vulkan,
                    gpu_offload: GpuOffload::All,
                    gpu_min_prompt: 1,
                    kv_type,
                    ..Default::default()
                },
            )
            .unwrap();
            let (_, c_f0) = cpu_s.prefill_with_features(&prompt, tap).unwrap();
            let (_, v_f0) = vk_s.prefill_with_features(&prompt, tap).unwrap();
            assert_eq!(c_f0.len(), v_f0.len());
            for (t, (cf, vf)) in c_f0.iter().zip(&v_f0).enumerate() {
                for s in 0..3 {
                    let cos = cosine_sim(&cf[s * d..(s + 1) * d], &vf[s * d..(s + 1) * d]);
                    assert!(
                        1.0 - cos < 5e-3,
                        "selftest prefill feat kv={kv_type:?} tok={t} slot={s} 1-cos={:.3e}",
                        1.0 - cos
                    );
                }
            }

            let (c_log, c_f1) = cpu_s
                .forward_all_batched_with_features(&verify_toks, tap)
                .unwrap();
            let (v_log, v_f1) = vk_s
                .forward_all_batched_with_features(&verify_toks, tap)
                .unwrap();
            assert_eq!(c_log.len(), v_log.len());
            for (t, (cf, vf)) in c_f1.iter().zip(&v_f1).enumerate() {
                for s in 0..3 {
                    let cos = cosine_sim(&cf[s * d..(s + 1) * d], &vf[s * d..(s + 1) * d]);
                    assert!(
                        1.0 - cos < 5e-3,
                        "selftest verify feat kv={kv_type:?} tok={t} slot={s} 1-cos={:.3e}",
                        1.0 - cos
                    );
                }
            }
        }

        // Also test on real MiniMind-3 Q4_K_M if present (`tap = [1, 4, 6]`).
        let mm_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/minimind-3-q4_k_m.gguf");
        if mm_path.exists() {
            let mm_gf = GgufFile::open(&mm_path).unwrap();
            let mm = Model::load(&mm_gf).unwrap();
            let dm = mm.cfg.d_model;
            let tap_mm = [1usize, 4, 6];
            let p_mm = [1u32, 2, 3, 4, 5, 6];
            let v_mm = [7u32, 8, 9, 10, 11];
            for kv_type in [KvType::F32, KvType::Q8] {
                let mut cpu_s = Session::with_options(
                    &mm,
                    64,
                    SessionOptions {
                        device: DeviceMode::Cpu,
                        kv_type,
                        ..Default::default()
                    },
                )
                .unwrap();
                let mut vk_s = Session::with_options(
                    &mm,
                    64,
                    SessionOptions {
                        device: DeviceMode::Gpu,
                        gpu_backend: GpuBackend::Vulkan,
                        gpu_offload: GpuOffload::All,
                        gpu_min_prompt: 1,
                        kv_type,
                        ..Default::default()
                    },
                )
                .unwrap();
                let _ = cpu_s.prefill_with_features(&p_mm, tap_mm).unwrap();
                let _ = vk_s.prefill_with_features(&p_mm, tap_mm).unwrap();
                let (_, c_fv) = cpu_s
                    .forward_all_batched_with_features(&v_mm, tap_mm)
                    .unwrap();
                let (_, v_fv) = vk_s
                    .forward_all_batched_with_features(&v_mm, tap_mm)
                    .unwrap();
                for (t, (cf, vf)) in c_fv.iter().zip(&v_fv).enumerate() {
                    for s in 0..3 {
                        let cos = cosine_sim(&cf[s * dm..(s + 1) * dm], &vf[s * dm..(s + 1) * dm]);
                        assert!(
                            1.0 - cos < 5e-3,
                            "MiniMind-3 verify feat kv={kv_type:?} tok={t} slot={s} 1-cos={:.3e}",
                            1.0 - cos
                        );
                    }
                }
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_verify_batch_argmax_matches_full_logits() {
        if init_vk_or_skip().is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("mm_v92_varg_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&gf).unwrap();
        let tap = [
            0usize,
            (m.cfg.n_layers / 2).min(m.cfg.n_layers - 1),
            m.cfg.n_layers - 1,
        ];
        let prompt = [1u32, 2, 3, 4];
        let verify = [5u32, 6, 7, 8, 9, 10];

        let opts = || SessionOptions {
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            kv_type: KvType::F32,
            ..Default::default()
        };
        let mut s_full = Session::with_options(&m, 64, opts()).unwrap();
        let mut s_arg = Session::with_options(&m, 64, opts()).unwrap();
        assert!(
            s_arg.supports_gpu_batch_argmax(),
            "selftest phải hỗ trợ GPU batch argmax"
        );

        let _ = s_full.prefill_with_features(&prompt, tap).unwrap();
        let _ = s_arg.prefill_with_features(&prompt, tap).unwrap();
        let (full_logits, _) = s_full
            .forward_all_batched_with_features(&verify, tap)
            .unwrap();
        let (got_arg, _) = s_arg
            .forward_all_batched_argmax_with_features(&verify, tap, false)
            .unwrap();
        assert_eq!(got_arg.len(), full_logits.len());
        for (i, row) in full_logits.iter().enumerate() {
            let want = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap();
            assert_eq!(got_arg[i], want, "selftest batch argmax row {i} lệch");
        }

        let mm_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/minimind-3-q4_k_m.gguf");
        if mm_path.exists() {
            let mm_gf = GgufFile::open(&mm_path).unwrap();
            let mm = Model::load(&mm_gf).unwrap();
            let tap_mm = [1usize, 4, 6];
            let p_mm = [1u32, 2, 3, 4, 5, 6];
            let v_mm = [7u32, 8, 9, 10, 11];
            let opts_mm = || SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type: KvType::Q8,
                ..Default::default()
            };
            let mut m_full = Session::with_options(&mm, 64, opts_mm()).unwrap();
            let mut m_arg = Session::with_options(&mm, 64, opts_mm()).unwrap();
            if m_arg.supports_gpu_batch_argmax() {
                let _ = m_full.prefill_with_features(&p_mm, tap_mm).unwrap();
                let _ = m_arg.prefill_with_features(&p_mm, tap_mm).unwrap();
                let (fl, _) = m_full
                    .forward_all_batched_with_features(&v_mm, tap_mm)
                    .unwrap();
                let (ga, _) = m_arg
                    .forward_all_batched_argmax_with_features(&v_mm, tap_mm, false)
                    .unwrap();
                for (i, row) in fl.iter().enumerate() {
                    let want = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(idx, _)| idx as u32)
                        .unwrap();
                    assert_eq!(ga[i], want, "MiniMind-3 batch argmax row {i} lệch");
                }
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_eagle3_gpu_draft_matches_cpu_and_lossless() {
        if init_vk_or_skip().is_none() {
            return;
        }
        use acme_engine::tokenizer::Bpe;
        use acme_engine::{
            Eagle3Config, Eagle3Runner, Eagle3State, Eagle3Weights, EagleGpuFeatSource,
            EagleGpuQuant, EagleGpuStepOut, Sampler, SamplerConfig,
        };

        let tmp = std::env::temp_dir().join(format!("mm_v92_e3gpu_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&gf).unwrap();
        let bpe = Bpe::from_gguf(&gf).unwrap();
        let w = Eagle3Weights::synthetic_for_test(&m.cfg, m.cfg.vocab.min(128), 32).unwrap();

        // 1) So sánh parity logits Q8_0 giữa VkEagleDraft (GPU) và Eagle3State (CPU).
        let mut cpu_d = Eagle3State::new(&w, &m.cfg, 64, Some(1));
        let mut gpu_s = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type: KvType::F32,
                ..Default::default()
            },
        )
        .unwrap();
        gpu_s
            .init_gpu_eagle_draft(&w, 64, EagleGpuQuant::Q8_0)
            .unwrap();
        let d = w.d_model;
        let feat3d: Vec<f32> = (0..3 * d)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let mut fused = vec![0.0f32; d];
        cpu_d.fuse_features(&w, &feat3d, &mut fused).unwrap();
        cpu_d
            .step(&w, &m, &fused, 7, gpu_s.rope_layout(), true)
            .unwrap();
        let mut gpu_logits = vec![0.0f32; w.draft_vocab];
        gpu_s
            .gpu_eagle_draft_step(
                EagleGpuFeatSource::CpuFeat3d(&feat3d),
                7,
                EagleGpuStepOut::FullLogits(&mut gpu_logits),
            )
            .unwrap();
        let cos0 = cosine_sim(&cpu_d.logits_draft, &gpu_logits);
        assert!(
            cos0 > 0.999,
            "VkEagleDraft Q8_0 step 0 cosine quá thấp: {cos0:.6}"
        );
        // Step 1: kiểm chứng PrevHidden trên GPU khớp CPU.
        let prev_cpu = cpu_d.hidden_state().to_vec();
        cpu_d
            .step(&w, &m, &prev_cpu, 11, gpu_s.rope_layout(), true)
            .unwrap();
        let mut gpu_logits1 = vec![0.0f32; w.draft_vocab];
        gpu_s
            .gpu_eagle_draft_step(
                EagleGpuFeatSource::PrevHidden,
                11,
                EagleGpuStepOut::FullLogits(&mut gpu_logits1),
            )
            .unwrap();
        let cos1 = cosine_sim(&cpu_d.logits_draft, &gpu_logits1);
        assert!(
            cos1 > 0.999,
            "VkEagleDraft Q8_0 step 1 (PrevHidden) cosine quá thấp: {cos1:.6}"
        );
        let mut gpu_arg = 0u32;
        let prev_cpu2 = cpu_d.hidden_state().to_vec();
        cpu_d
            .step(&w, &m, &prev_cpu2, 13, gpu_s.rope_layout(), true)
            .unwrap();
        let cpu_arg = cpu_d
            .logits_draft
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        gpu_s
            .gpu_eagle_draft_step(
                EagleGpuFeatSource::PrevHidden,
                13,
                EagleGpuStepOut::Argmax(&mut gpu_arg),
            )
            .unwrap();
        assert_eq!(gpu_arg, cpu_arg, "VkEagleDraft GPU Argmax lệch CPU");

        // 2) End-to-end greedy lossless trên Vulkan (`Q4_0` default + GPU batch argmax + adaptive).
        let prompt = [10u32, 20, 30, 40, 50];
        let max_new = 32usize;
        let stop_ids = bpe.stop_token_ids();
        let opts = || SessionOptions {
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            kv_type: KvType::F32,
            ..Default::default()
        };
        let mut standalone = Session::with_options(&m, 128, opts()).unwrap();
        let mut s_sampler = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut logits = standalone.prefill(&prompt).unwrap().to_vec();
        let mut expected = Vec::new();
        let mut recent = prompt.to_vec();
        for _ in 0..max_new {
            let tok = s_sampler.sample(&logits, &recent);
            expected.push(tok);
            recent.push(tok);
            if stop_ids.contains(&tok) {
                break;
            }
            logits = standalone.step(tok).unwrap().to_vec();
        }
        for adaptive in [false, true] {
            let mut target = Session::with_options(&m, 128, opts()).unwrap();
            let mut sd = Sampler::new(w.draft_vocab, SamplerConfig::greedy());
            let mut st = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
            let mut runner = Eagle3Runner::new(
                Eagle3Config {
                    k_draft: 4,
                    adaptive,
                },
                stop_ids.clone(),
                m.cfg.vocab,
                w.draft_vocab,
            )
            .unwrap();
            let got = runner
                .generate(
                    &mut target,
                    &w,
                    &bpe,
                    &prompt,
                    max_new,
                    &mut sd,
                    &mut st,
                    None,
                )
                .unwrap();
            assert_eq!(
                got.len(),
                expected.len(),
                "Vulkan EAGLE-3 GPU len mismatch adaptive={adaptive}"
            );
            // Xác minh từng vị trí lệch (nếu có giữa matmul batched vs matvec dp4a) chỉ là tie FP16 cực nhỏ.
            for (pos_i, (&g_tok, &e_tok)) in got.iter().zip(&expected).enumerate() {
                if g_tok != e_tok {
                    let mut chk = Session::with_options(&m, 128, opts()).unwrap();
                    let mut seq = prompt.to_vec();
                    seq.extend_from_slice(&expected[..pos_i]);
                    let mut lg = chk.prefill(&seq).unwrap().to_vec();
                    if lg[g_tok as usize].is_finite() && lg[e_tok as usize].is_finite() {
                        let gap = (lg[e_tok as usize] - lg[g_tok as usize]).abs();
                        assert!(
                            gap < 5e-3,
                            "Vulkan EAGLE-3 GPU greedy adaptive={adaptive} pos={pos_i}: got={g_tok} ({:.6}) vs exp={e_tok} ({:.6}) gap={gap:.6}",
                            lg[g_tok as usize],
                            lg[e_tok as usize]
                        );
                        lg.clear();
                    }
                }
            }
            assert!(runner.stats.drafted > 0);
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vk_mmq_small_dp4a_matches_cpu() {
        let Some(ctx_raw) = init_vk_or_skip() else {
            return;
        };
        let ctx = Arc::new(ctx_raw);
        let arena = VkArenaAllocator::new(Arc::clone(&ctx));
        let pipes = VkPipelines::new(Arc::clone(&ctx)).unwrap();
        if pipes.mmq_small_pipeline(GgmlType::Q4_K).is_none() {
            return;
        }
        let dummy = vk_alloc_f32_zero(&arena, 4);
        let in_dim = 512usize;
        let out_dim = 135usize; // cố ý không chia hết cho 8 để kiểm biên row0 + 1 < out_dim
        let max_range = 1024 * 1024;

        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
        ] {
            let pipe = pipes
                .mmq_small_pipeline(ty)
                .expect("mmq_small pipeline phải tồn tại khi dp4a bật");
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "mmq_small.test");
            let vk_mat = VkMatrix::upload(&arena, &view, max_range).unwrap();

            for batch in [2usize, 5, 9, 12] {
                let x: Vec<f32> = (0..batch * in_dim)
                    .map(|i| ((i as f32) * 0.047).sin() * 1.1)
                    .collect();
                let cpu_out = cpu_matmul_ref(&view, &x, batch, out_dim, in_dim);
                let b_x = vk_upload_f32(&arena, &x);
                let n_blk = (batch * in_dim / 32) as u32;
                let q8_buf = arena
                    .create_storage_from_bytes(
                        &vec![0u8; (n_blk as usize) * 40],
                        vk::BufferUsageFlags::TRANSFER_SRC,
                    )
                    .unwrap();
                pipes
                    .dispatch_once(
                        pipes.quantize_q8_1,
                        &dummy,
                        &[&b_x, &q8_buf],
                        &[n_blk, 0, 0, 0],
                        (n_blk.div_ceil(8), 1, 1),
                    )
                    .unwrap();

                for accum_y in [false, true] {
                    let seed: Vec<f32> = if accum_y {
                        (0..batch * out_dim)
                            .map(|i| ((i as f32) * 0.13).cos() * 0.5)
                            .collect()
                    } else {
                        vec![0.0f32; batch * out_dim]
                    };
                    let b_y = vk_upload_f32(&arena, &seed);
                    let gy = (batch as u32).div_ceil(9);
                    for slab in &vk_mat.slabs {
                        let gx = (slab.row_count as u32).div_ceil(8);
                        pipes
                            .dispatch_once(
                                pipe,
                                &dummy,
                                &[&slab.buffer, &q8_buf, &b_y],
                                &[
                                    in_dim as u32,
                                    slab.row_count as u32,
                                    slab.row_start as u32,
                                    batch as u32,
                                    0u32,
                                    0u32,
                                    out_dim as u32,
                                    u32::from(accum_y),
                                ],
                                (gx, gy, 1),
                            )
                            .unwrap();
                    }
                    let got = vk_read_f32(&ctx, &arena, &b_y, batch * out_dim);
                    let want: Vec<f32> = cpu_out.iter().zip(&seed).map(|(a, s)| a + s).collect();
                    let cos = cosine_sim(&got, &want);
                    let max_err = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        cos > 0.999 && max_err < 0.15,
                        "mmq_small {ty:?} batch={batch} accum={accum_y}: cos={cos:.6}, max_err={max_err:.6}"
                    );
                }
            }
        }
    }
}
