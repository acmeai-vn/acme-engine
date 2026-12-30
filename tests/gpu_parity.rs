//! Bộ kiểm thử đối chiếu parity & hiệu năng GPU `wgpu` (`docs/B-v3-spec.md §10.1`).

#[test]
fn test_cpu_default_build_has_zero_proc_macros() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let toml =
        std::fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("read engine/Cargo.toml");
    assert!(
        toml.contains("default = []"),
        "default feature phải rỗng để tắt gpu-wgpu mặc định"
    );

    // Đọc phần [dependencies] trước [dev-dependencies] / [features]
    let deps_section = toml
        .split("[dependencies]")
        .nth(1)
        .and_then(|s| s.split("\n[").next())
        .expect("tìm thấy [dependencies] trong Cargo.toml");
    for line in deps_section.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let name = trimmed.split('=').next().unwrap_or("").trim();
        let is_default_allowed = matches!(name, "memmap2" | "half");
        if !is_default_allowed {
            assert!(
                trimmed.contains("optional = true"),
                "dependency mặc định không được phép ngoài memmap2/half: `{trimmed}`"
            );
        }
    }

    let lock =
        std::fs::read_to_string(manifest_dir.join("Cargo.lock")).expect("read engine/Cargo.lock");
    for pkg_name in ["memmap2", "half", "cfg-if"] {
        let block = lock
            .split("[[package]]")
            .find(|b| b.contains(&format!("name = \"{pkg_name}\"")))
            .unwrap_or_else(|| panic!("thiếu package {pkg_name} trong Cargo.lock"));
        if let Some(deps_idx) = block.find("dependencies = [") {
            let deps_tail = &block[deps_idx..];
            let end = deps_tail.find(']').unwrap_or(deps_tail.len());
            let deps_list = &deps_tail[..end];
            for banned in ["proc-macro2", "syn", "quote", "pollster-macro"] {
                assert!(
                    !deps_list.contains(banned),
                    "package mặc định {pkg_name} không được kéo {banned}: {deps_list}"
                );
            }
        }
    }
}

#[cfg(feature = "gpu-wgpu")]
mod gpu_tests {
    use acme_engine::gguf::{GgufFile, TensorView};
    use acme_engine::gpu::{
        bytes_to_f32_slice, enumerate_adapters, f32_slice_to_bytes, pack_rows_for_gpu,
        row_byte_strides, u32_slice_to_bytes, upload_f32_vector, GpuContext, GpuKvCache, GpuMatrix,
        GpuPipelines,
    };
    use acme_engine::ops::{
        apply_rope_cached_with_layout, fill_rope_tables, fill_rope_tables_signed,
        flash_attention_decode, flash_attention_prefill, matvec_with, quantize_row_iq4_nl,
        quantize_row_q4_0, quantize_row_q4_k, quantize_row_q5_0, quantize_row_q6_k,
        quantize_row_q8_0_disk, rmsnorm, swiglu, BlockQ8_0, BlockQ8_K, KernelTable, QuantScratch,
        RopeLayout, IQ4_NL_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
        Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K,
    };
    use acme_engine::testkit::{write_bench78m_gguf, write_selftest_gguf};
    use acme_engine::{
        quantize_gguf, AppError, DeviceMode, GgmlType, GpuOffload, KvCache, KvMode, KvType, Model,
        ModelConfig, QuantType, QuantizeOptions, Sampler, SamplerConfig, Session, SessionOptions,
        ThreadPool,
    };

    fn require_gpu_ctx() -> Option<GpuContext> {
        let require = std::env::var("MM_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        match GpuContext::new(None) {
            Ok(ctx) => Some(ctx),
            Err(err) => {
                if require {
                    panic!("MM_REQUIRE_GPU=1 nhưng không mở được GPU adapter: {err}");
                }
                eprintln!("bỏ qua test GPU vì không có adapter: {err}");
                None
            }
        }
    }

    #[test]
    fn test_gpu_device_discovery_and_fallback() {
        let adapters = enumerate_adapters();
        if let Some(ctx) = require_gpu_ctx() {
            assert!(
                !adapters.is_empty(),
                "phải có ít nhất 1 adapter khi GpuContext::new Ok"
            );
            eprintln!(
                "adapter đang dùng: #{} {} ({}, {}, max_binding={} MB, subgroups={})",
                ctx.info.index,
                ctx.info.name,
                ctx.info.backend,
                ctx.info.device_type,
                ctx.info.max_binding_size / (1024 * 1024),
                ctx.info.has_subgroups
            );
            ctx.poll_wait().expect("poll_wait sạch lỗi");
        }

        let bad = GpuContext::new(Some("__nonexistent_gpu_adapter_xyz__"));
        match bad {
            Err(AppError::Gpu(msg)) => {
                assert_eq!(AppError::Gpu(msg.clone()).exit_code(), 7);
                assert!(msg.contains("--gpu-adapter"), "{msg}");
            }
            Ok(_) => panic!("adapter không tồn tại không thể Ok"),
            Err(other) => panic!("mong AppError::Gpu, nhận {other:?}"),
        }
    }

    #[test]
    fn test_gpu_quant_packing_4byte_alignment() {
        // Kiểm tra quy tắc đệm căn lề 4 byte cho WGSL array<u32>.
        assert_eq!(row_byte_strides(GgmlType::F32, 256).unwrap(), (1024, 1024));
        assert_eq!(row_byte_strides(GgmlType::F16, 256).unwrap(), (512, 512));
        assert_eq!(row_byte_strides(GgmlType::Q4_K, 256).unwrap(), (144, 144));
        assert_eq!(row_byte_strides(GgmlType::Q8_0, 64).unwrap(), (68, 72));
        assert_eq!(row_byte_strides(GgmlType::Q4_0, 64).unwrap(), (36, 40));
        assert_eq!(row_byte_strides(GgmlType::Q6_K, 512).unwrap(), (420, 424));

        // Kiểm tra Q8_0 (34 -> 36 B): giữ nguyên 34 B + 2 byte pad 0 ở cuối khối.
        let mut raw_q8 = vec![0u8; 2 * 34];
        for (i, b) in raw_q8.iter_mut().enumerate() {
            *b = ((i * 7 + 3) % 251) as u8;
        }
        let packed_q8 = pack_rows_for_gpu(GgmlType::Q8_0, 64, &raw_q8, 1).unwrap();
        assert_eq!(packed_q8.len(), 72);
        assert_eq!(&packed_q8[0..34], &raw_q8[0..34]);
        assert_eq!(&packed_q8[34..36], &[0, 0]);
        assert_eq!(&packed_q8[36..70], &raw_q8[34..68]);
        assert_eq!(&packed_q8[70..72], &[0, 0]);

        // Kiểm tra Q4_K (144 B): zero-repack, giữ nguyên byte.
        let raw_q4k: Vec<u8> = (0..144).map(|i| (i * 11 % 256) as u8).collect();
        let packed_q4k = pack_rows_for_gpu(GgmlType::Q4_K, 256, &raw_q4k, 1).unwrap();
        assert_eq!(packed_q4k, raw_q4k);

        // Kiểm tra Q6_K (210 -> 212 B): nối 2 byte pad 0 cuối khối.
        let raw_q6k: Vec<u8> = (0..210).map(|i| (i * 13 % 256) as u8).collect();
        let packed_q6k = pack_rows_for_gpu(GgmlType::Q6_K, 256, &raw_q6k, 1).unwrap();
        assert_eq!(packed_q6k.len(), 212);
        assert_eq!(&packed_q6k[0..210], &raw_q6k[..]);
        assert_eq!(&packed_q6k[210..212], &[0, 0]);
    }

    #[test]
    fn test_gpu_slab_split_for_large_tensor() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let dims = [10usize, 256usize];
        let raw = vec![0x3Cu8; 10 * 144];
        let view = TensorView::with_name(&raw, &dims, GgmlType::Q4_K, "test.slab");
        // Trần binding đủ cho tối đa 3 hàng (3 * 144 = 432 B) → phải cắt thành 3+3+3+1 = 4 slab.
        let mat = GpuMatrix::upload_with_limit(&ctx, "test.slab", &view, 432).unwrap();
        assert_eq!(mat.slabs.len(), 4);
        assert_eq!(mat.slabs[0].row_start, 0);
        assert_eq!(mat.slabs[0].row_count, 3);
        assert_eq!(mat.slabs[3].row_start, 9);
        assert_eq!(mat.slabs[3].row_count, 1);
    }

    fn gpu_uniform_buf(ctx: &GpuContext, words: &[u32]) -> wgpu::Buffer {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        u32_slice_to_bytes(words, &mut bytes);
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-uniform"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&buf, 0, &bytes);
        buf
    }

    fn gpu_rw_f32_buf(ctx: &GpuContext, vals: &[f32]) -> wgpu::Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        f32_slice_to_bytes(vals, &mut bytes);
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-rw-f32"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&buf, 0, &bytes);
        buf
    }

    fn gpu_read_f32_vec(ctx: &GpuContext, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
        let size = (count * 4) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        ctx.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.poll_wait().unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range();
        let mut out = vec![0.0f32; count];
        bytes_to_f32_slice(&mapped, &mut out).unwrap();
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn test_gpu_norm_rope_swiglu_match_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();

        // 1. RMSNorm (rows=3, dim=640)
        let rows = 3usize;
        let dim = 640usize;
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 0.8 + ((i as f32) * 0.05).cos() * 0.3)
            .collect();
        let mut ref_norm = vec![0.0f32; rows * dim];
        for r in 0..rows {
            rmsnorm(
                &x[r * dim..(r + 1) * dim],
                &w,
                1e-6,
                &mut ref_norm[r * dim..(r + 1) * dim],
            );
        }
        let u_norm = gpu_uniform_buf(&ctx, &[rows as u32, dim as u32, 0u32, 1e-6f32.to_bits()]);
        let b_x = upload_f32_vector(&ctx, "x", &x);
        let b_res = gpu_rw_f32_buf(&ctx, &[0.0; 4]);
        let b_w = upload_f32_vector(&ctx, "w", &w);
        let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0; rows * dim]);
        let bg_norm = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.bgl_rmsnorm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_norm.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_res.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_out.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes.rmsnorm);
            pass.set_bind_group(0, &bg_norm, &[0]);
            pass.dispatch_workgroups(rows as u32, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let got_norm = gpu_read_f32_vec(&ctx, &b_out, rows * dim);
        for (i, (a, b)) in got_norm.iter().zip(&ref_norm).enumerate() {
            assert!((a - b).abs() < 1e-5, "rmsnorm[{i}]: {a} vs {b}");
        }

        // 1b. RMSNorm mode=1 (fused residual + norm) và mode=2 (in-place QK-norm)
        let res_init: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.07).cos() * 0.9)
            .collect();
        let mut ref_res = res_init.clone();
        let mut ref_fused = vec![0.0f32; rows * dim];
        for r in 0..rows {
            for c in 0..dim {
                ref_res[r * dim + c] += x[r * dim + c];
            }
            rmsnorm(
                &ref_res[r * dim..(r + 1) * dim],
                &w,
                1e-6,
                &mut ref_fused[r * dim..(r + 1) * dim],
            );
        }
        let u_norm_fused =
            gpu_uniform_buf(&ctx, &[rows as u32, dim as u32, 1u32, 1e-6f32.to_bits()]);
        let b_res_fused = gpu_rw_f32_buf(&ctx, &res_init);
        let b_out_fused = gpu_rw_f32_buf(&ctx, &vec![0.0; rows * dim]);
        let bg_norm_fused = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.bgl_rmsnorm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_norm_fused.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_res_fused.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_out_fused.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes.rmsnorm);
            pass.set_bind_group(0, &bg_norm_fused, &[0]);
            pass.dispatch_workgroups(rows as u32, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let got_res = gpu_read_f32_vec(&ctx, &b_res_fused, rows * dim);
        let got_fused = gpu_read_f32_vec(&ctx, &b_out_fused, rows * dim);
        for (i, ((a, b), (ra, rb))) in got_fused
            .iter()
            .zip(&ref_fused)
            .zip(got_res.iter().zip(&ref_res))
            .enumerate()
        {
            assert!(
                (ra - rb).abs() < 1e-5,
                "rmsnorm residual[{i}]: {ra} vs {rb}"
            );
            assert!((a - b).abs() < 1e-5, "rmsnorm fused[{i}]: {a} vs {b}");
        }

        let qk_heads = 12usize;
        let qk_hd = 128usize;
        let qk_init: Vec<f32> = (0..qk_heads * qk_hd)
            .map(|i| ((i as f32) * 0.11).sin() * 1.3)
            .collect();
        let qk_w: Vec<f32> = (0..qk_hd)
            .map(|i| 0.9 + ((i as f32) * 0.04).cos() * 0.2)
            .collect();
        let mut ref_qk = qk_init.clone();
        for h in 0..qk_heads {
            let sl = &mut ref_qk[h * qk_hd..(h + 1) * qk_hd];
            let copy = sl.to_vec();
            rmsnorm(&copy, &qk_w, 1e-6, sl);
        }
        let u_qknorm = gpu_uniform_buf(
            &ctx,
            &[qk_heads as u32, qk_hd as u32, 2u32, 1e-6f32.to_bits()],
        );
        let b_qk = gpu_rw_f32_buf(&ctx, &qk_init);
        let b_qk_w = upload_f32_vector(&ctx, "qk_w", &qk_w);
        let b_dummy_r = upload_f32_vector(&ctx, "dummy_r", &[0.0; 4]);
        let bg_qknorm = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.bgl_rmsnorm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_qknorm.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_dummy_r.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_res.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_qk_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_qk.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes.rmsnorm);
            pass.set_bind_group(0, &bg_qknorm, &[0]);
            pass.dispatch_workgroups(qk_heads as u32, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let got_qk = gpu_read_f32_vec(&ctx, &b_qk, qk_heads * qk_hd);
        for (i, (a, b)) in got_qk.iter().zip(&ref_qk).enumerate() {
            assert!((a - b).abs() < 1e-5, "qknorm[{i}]: {a} vs {b}");
        }

        // 2. RoPE (HalfSplit & Interleaved, start_pos=17 và delta âm -5)
        let n_tok = 4usize;
        let n_heads = 8usize;
        let hd = 80usize;
        let rope_dim = 80usize;
        let theta = 1_000_000.0f32;
        let q_init: Vec<f32> = (0..n_tok * n_heads * hd)
            .map(|i| ((i as f32) * 0.19).cos() * 1.2)
            .collect();
        for &start_pos_i32 in &[17i32, -5i32] {
            for (layout, layout_u32) in [
                (RopeLayout::HalfSplit, 0u32),
                (RopeLayout::Interleaved, 1u32),
            ] {
                let mut ref_q = q_init.clone();
                let mut cos = vec![0.0f32; rope_dim / 2];
                let mut sin = vec![0.0f32; rope_dim / 2];
                for t in 0..n_tok {
                    if start_pos_i32 >= 0 {
                        fill_rope_tables(
                            start_pos_i32 as usize + t,
                            rope_dim,
                            theta,
                            &mut cos,
                            &mut sin,
                        );
                    } else {
                        fill_rope_tables_signed(
                            (start_pos_i32 + t as i32) as isize,
                            rope_dim,
                            theta,
                            &mut cos,
                            &mut sin,
                        );
                    }
                    apply_rope_cached_with_layout(
                        &mut ref_q[t * n_heads * hd..(t + 1) * n_heads * hd],
                        hd,
                        &cos,
                        &sin,
                        layout,
                    );
                }
                let u_rope = gpu_uniform_buf(
                    &ctx,
                    &[
                        n_tok as u32,
                        n_heads as u32,
                        hd as u32,
                        rope_dim as u32,
                        (n_heads * hd) as u32,
                        start_pos_i32 as u32,
                        layout_u32,
                        theta.to_bits(),
                    ],
                );
                let b_q = gpu_rw_f32_buf(&ctx, &q_init);
                let bg_rope = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_rope,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_rope.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_q.as_entire_binding(),
                        },
                    ],
                });
                let total = (n_tok * n_heads * (rope_dim / 2)) as u32;
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipes.rope);
                    pass.set_bind_group(0, &bg_rope, &[0]);
                    pass.dispatch_workgroups(total.div_ceil(64), 1, 1);
                }
                ctx.queue.submit(Some(enc.finish()));
                let got_q = gpu_read_f32_vec(&ctx, &b_q, q_init.len());
                for (i, (a, b)) in got_q.iter().zip(&ref_q).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "rope pos={start_pos_i32} {layout:?}[{i}]: {a} vs {b}"
                    );
                }
            }
        }

        // 3. SwiGLU + add_inplace
        let len = 512usize;
        let gate_init: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.21).sin() * 2.0).collect();
        let up: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.11).cos() * 1.5).collect();
        let mut ref_gate = vec![0.0f32; len];
        swiglu(&gate_init, &up, &mut ref_gate);

        let u_len = gpu_uniform_buf(&ctx, &[len as u32, 0, 0, 0]);
        let b_gate = gpu_rw_f32_buf(&ctx, &gate_init);
        let b_up = upload_f32_vector(&ctx, "up", &up);
        let bg_swiglu = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.bgl_binary_rw_r,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_len.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_gate.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_up.as_entire_binding(),
                },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes.swiglu);
            pass.set_bind_group(0, &bg_swiglu, &[0]);
            pass.dispatch_workgroups((len as u32).div_ceil(256), 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let got_gate = gpu_read_f32_vec(&ctx, &b_gate, len);
        for (i, (a, b)) in got_gate.iter().zip(&ref_gate).enumerate() {
            assert!((a - b).abs() < 1e-5, "swiglu[{i}]: {a} vs {b}");
        }

        let mut ref_add = ref_gate.clone();
        for (dst, s) in ref_add.iter_mut().zip(&up) {
            *dst += *s;
        }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes.add_inplace);
            pass.set_bind_group(0, &bg_swiglu, &[0]);
            pass.dispatch_workgroups((len as u32).div_ceil(256), 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let got_add = gpu_read_f32_vec(&ctx, &b_gate, len);
        for (i, (a, b)) in got_add.iter().zip(&ref_add).enumerate() {
            assert!((a - b).abs() < 1e-5, "add_inplace[{i}]: {a} vs {b}");
        }
    }

    fn encode_test_matrix(ty: GgmlType, out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<usize>) {
        let mut raw = Vec::new();
        let mut row_buf = vec![0.0f32; in_dim];
        for r in 0..out_dim {
            for (c, slot) in row_buf.iter_mut().enumerate() {
                let v = ((r * 31 + c * 17) as f32 * 0.037).sin() * 1.4
                    + ((r + c) as f32 * 0.019).cos() * 0.3;
                *slot = v;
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

    #[test]
    fn test_gpu_matvec_all_dtypes_match_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        let kernels = KernelTable::scalar();
        let pool = ThreadPool::new(1);

        // Kiểm tra cả 6 định dạng trên kích thước chuẩn (512, 1024) và non-256 fallback (640).
        let cases = [
            (GgmlType::F32, 37usize, 640usize, None),
            (GgmlType::F16, 41, 640, None),
            (GgmlType::Q8_0, 45, 640, None),
            (GgmlType::Q4_0, 45, 640, None),
            (GgmlType::Q5_0, 45, 640, None),
            (GgmlType::Iq4Nl, 45, 640, None),
            (GgmlType::Q4_K, 48, 1024, None),
            (GgmlType::Q6_K, 39, 512, None),
            // Kiểm tra thêm ma trận cắt nhiều slab bằng limit nhỏ (1440 B = tối đa 5 hàng/slab với in_dim=512 Q4_K)
            (GgmlType::Q4_K, 17, 512, Some(1440usize)),
        ];

        for (ty, out_dim, in_dim, limit) in cases {
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "test.mat");
            let gmat = match limit {
                Some(lim) => GpuMatrix::upload_with_limit(&ctx, "test.mat", &view, lim).unwrap(),
                None => GpuMatrix::upload(&ctx, "test.mat", &view).unwrap(),
            };
            if limit.is_some() {
                assert!(gmat.slabs.len() >= 3);
            }

            let x: Vec<f32> = (0..in_dim)
                .map(|i| ((i as f32) * 0.091).cos() * 1.1)
                .collect();
            let mut cpu_out = vec![0.0f32; out_dim];
            let mut q8_buf = vec![BlockQ8_0::default(); in_dim / QK];
            let mut q8k_buf = vec![BlockQ8_K::default(); in_dim.div_ceil(QK_K)];
            let mut qs = QuantScratch {
                q8: &mut q8_buf,
                q8k: &mut q8k_buf,
            };
            matvec_with(&view, &x, &mut qs, &mut cpu_out, &kernels, &pool).unwrap();

            let b_x = upload_f32_vector(&ctx, "x", &x);
            let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; out_dim]);
            let pipe = pipes.matvec_pipeline(ty).unwrap();

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let mut uniforms = Vec::new();
            let mut bgs = Vec::new();
            for slab in &gmat.slabs {
                let u = gpu_uniform_buf(
                    &ctx,
                    &[
                        slab.row_count as u32,
                        out_dim as u32,
                        in_dim as u32,
                        1u32,
                        slab.row_start as u32,
                        0u32,
                        0u32,
                        0u32,
                    ],
                );
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_mat,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: slab.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b_out.as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(u);
                bgs.push((slab.row_count as u32, bg));
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                for (rows_in_slab, bg) in &bgs {
                    pass.set_bind_group(0, bg, &[0]);
                    pass.dispatch_workgroups(*rows_in_slab, 1, 1);
                }
            }
            ctx.queue.submit(Some(enc.finish()));
            let gpu_out = gpu_read_f32_vec(&ctx, &b_out, out_dim);

            // Đối chiếu chính xác với dequantize + f32 dot (kiểm chứng giải nén bit trên GPU 100%).
            let mut exact_ref = vec![0.0f32; out_dim];
            let mut row_f32 = vec![0.0f32; in_dim];
            for (r, slot) in exact_ref.iter_mut().enumerate() {
                view.row_into(r, &mut row_f32).unwrap();
                *slot = row_f32.iter().zip(&x).map(|(w, v)| w * v).sum();
            }
            let max_exact = gpu_out
                .iter()
                .zip(&exact_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_exact < 1e-3,
                "matvec {ty:?} ({out_dim}x{in_dim}) lệch dequant f32 ref: max_abs={max_exact}"
            );

            let max_abs = gpu_out
                .iter()
                .zip(&cpu_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // F32/F16 giữ sai số rất nhỏ; K-quants & Q4/Q8 khác đôi chút ở lượng tử hoá kích hoạt động của CPU (f32 trên GPU vs i8/BlockQ8_K trên CPU).
            let cos = {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&a, &b) in gpu_out.iter().zip(&cpu_out) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                dot / (na.sqrt() * nb.sqrt())
            };
            eprintln!(
            "matvec {ty:?} ({out_dim}x{in_dim}, limit={limit:?}): max_abs={max_abs:.6}, max_exact={max_exact:.6}, cos={cos:.6}"
        );
            assert!(cos > 0.998, "matvec {ty:?} cos quá thấp: {cos}");
        }
    }

    #[test]
    fn test_gpu_matmul_tiled_matches_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();

        for (ty, out_dim, in_dim, limit) in [
            (GgmlType::F32, 71usize, 640usize, None),
            (GgmlType::F16, 71, 640, None),
            (GgmlType::Q8_0, 71, 640, None),
            (GgmlType::Q4_0, 71, 640, None),
            (GgmlType::Q5_0, 71, 640, None),
            (GgmlType::Iq4Nl, 71, 640, None),
            (GgmlType::Q4_K, 71, 512, Some(144usize * 20)), // ép cắt 4 slab: 20+20+20+11 hàng
            (GgmlType::Q6_K, 71, 512, None),
        ] {
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "test.matmul");
            let gmat = match limit {
                Some(l) => GpuMatrix::upload_with_limit(&ctx, "test.matmul", &view, l).unwrap(),
                None => GpuMatrix::upload(&ctx, "test.matmul", &view).unwrap(),
            };
            let mut deq_rows = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                view.row_into(r, &mut deq_rows[r * in_dim..(r + 1) * in_dim])
                    .unwrap();
            }
            let pipe = pipes.matmul_pipeline(ty).unwrap();

            for &batch in &[1usize, 5, 32, 65, 256] {
                let x_batch: Vec<f32> = (0..batch * in_dim)
                    .map(|i| ((i as f32) * 0.053).sin() * 0.9)
                    .collect();
                let b_x = upload_f32_vector(&ctx, "xb", &x_batch);
                let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; batch * out_dim]);

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let mut bgs = Vec::new();
                let mut uniforms = Vec::new();
                for slab in &gmat.slabs {
                    let u = gpu_uniform_buf(
                        &ctx,
                        &[
                            slab.row_count as u32,
                            out_dim as u32,
                            in_dim as u32,
                            batch as u32,
                            slab.row_start as u32,
                            0u32,
                            0u32,
                            0u32,
                        ],
                    );
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipes.bgl_mat,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: slab.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: b_x.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: b_out.as_entire_binding(),
                            },
                        ],
                    });
                    let gx = (slab.row_count as u32).div_ceil(64);
                    let gy = (batch as u32).div_ceil(GpuPipelines::matmul_tile_n(ty));
                    uniforms.push(u);
                    bgs.push((gx, gy, bg));
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    for (gx, gy, bg) in &bgs {
                        pass.set_bind_group(0, bg, &[0]);
                        pass.dispatch_workgroups(*gx, *gy, 1);
                    }
                }
                ctx.queue.submit(Some(enc.finish()));
                let gpu_out = gpu_read_f32_vec(&ctx, &b_out, batch * out_dim);

                let mut max_err = 0.0f32;
                for c in 0..batch {
                    let xc = &x_batch[c * in_dim..(c + 1) * in_dim];
                    for r in 0..out_dim {
                        let ref_val: f32 = deq_rows[r * in_dim..(r + 1) * in_dim]
                            .iter()
                            .zip(xc)
                            .map(|(w, x)| w * x)
                            .sum();
                        let err = (gpu_out[c * out_dim + r] - ref_val).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
                assert!(
                    max_err < 1e-3,
                    "matmul {ty:?} B={batch} ({out_dim}x{in_dim}) max_err={max_err}"
                );
            }
            eprintln!("matmul {ty:?} ({out_dim}x{in_dim}) B=1..256: PASS (<1e-3)");
        }
    }

    fn synth_attn_cfg(n_layers: usize, n_ctx: usize, head_dim: usize) -> ModelConfig {
        let n_heads = 8usize;
        let n_kv_heads = 4usize;
        ModelConfig {
            arch: "qwen3".into(),
            n_layers,
            d_model: n_heads * head_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_len: n_heads * head_dim * 2,
            vocab: 256,
            n_ctx,
            rope_theta: 1_000_000.0,
            rope_dim: head_dim,
            rms_eps: 1e-6,
            has_qk_norm: false,
            tie_embeddings: true,
        }
    }

    #[test]
    fn test_gpu_flash_attn_prefill_and_decode_match_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        let kernels = KernelTable::auto_detect();
        let pool = ThreadPool::new(4);

        for &hd in &[64usize, 80, 96, 128] {
            let n_ctx = 160usize;
            let cfg = synth_attn_cfg(2, n_ctx, hd);
            let kvw = cfg.kv_width();
            let qw = cfg.q_width();
            let n_hist = 75usize;
            let n_tok = 19usize;
            let start_pos = n_hist - n_tok; // 56 .. 75

            let k_all: Vec<f32> = (0..n_hist * kvw)
                .map(|i| ((i as f32) * 0.071).sin() * 1.1)
                .collect();
            let v_all: Vec<f32> = (0..n_hist * kvw)
                .map(|i| ((i as f32) * 0.053).cos() * 0.9)
                .collect();
            let q_batch: Vec<f32> = (0..n_tok * qw)
                .map(|i| ((i as f32) * 0.113).sin() * 0.8)
                .collect();

            for kv_ty in [KvType::F32, KvType::F16, KvType::Q8] {
                let mut cpu_kv =
                    KvCache::with_options(&cfg, n_ctx, kv_ty, KvMode::Strict, false).unwrap();
                cpu_kv.append_batch(0, 0, n_hist, &k_all, &v_all).unwrap();

                let gpu_kv =
                    GpuKvCache::new(&ctx, &cfg, 2, n_ctx, kv_ty, KvMode::Strict, 64).unwrap();
                let b_k_in = upload_f32_vector(&ctx, "k_in", &k_all);
                let b_v_in = upload_f32_vector(&ctx, "v_in", &v_all);
                let u_app = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        0u32,
                        n_hist as u32,
                        n_ctx as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        0u32,
                    ],
                );
                let bg_app = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_kv_append,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_app.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_k_in.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_v_in.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                    ],
                });

                // 1) Prefill causal trên lớp 0
                let b_q = upload_f32_vector(&ctx, "q", &q_batch);
                let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; n_tok * qw]);
                let scale = 1.0f32 / (hd as f32).sqrt();
                let u_att = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        start_pos as u32,
                        n_tok as u32,
                        n_ctx as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        scale.to_bits(),
                        0u32,
                        0u32,
                        0u32,
                    ],
                );
                let bg_att = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_flash_attn,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_att.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_q.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: b_out.as_entire_binding(),
                        },
                    ],
                });
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipes.kv_append);
                    pass.set_bind_group(0, &bg_app, &[0]);
                    pass.dispatch_workgroups((n_hist * cfg.n_kv_heads) as u32, 1, 1);

                    pass.set_pipeline(&pipes.flash_attn_prefill);
                    pass.set_bind_group(0, &bg_att, &[0]);
                    pass.dispatch_workgroups((n_tok * cfg.n_heads) as u32, 1, 1);
                }
                ctx.queue.submit(Some(enc.finish()));
                let gpu_prefill_out = gpu_read_f32_vec(&ctx, &b_out, n_tok * qw);

                let mut cpu_prefill_out = vec![0.0f32; n_tok * qw];
                flash_attention_prefill(
                    &cfg,
                    &cpu_kv,
                    0,
                    start_pos,
                    n_tok,
                    &q_batch,
                    &mut cpu_prefill_out,
                    &kernels,
                    &pool,
                )
                .unwrap();
                let tol = match kv_ty {
                    KvType::F32 => 1e-4,
                    KvType::F16 => 2e-3,
                    KvType::Q8 => 0.03,
                    KvType::KvBits => unreachable!("wgpu chưa hỗ trợ KVBits"),
                };
                let max_p = gpu_prefill_out
                    .iter()
                    .zip(&cpu_prefill_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_p < tol,
                    "flash_attn_prefill {kv_ty:?} hd={hd} max_abs={max_p} >= {tol}"
                );

                // 2) Decode tại pos = n_hist - 1
                let q_dec = &q_batch[..qw];
                let b_qd = upload_f32_vector(&ctx, "qd", q_dec);
                let b_od = gpu_rw_f32_buf(&ctx, &vec![0.0f32; qw]);
                let u_dec = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        (n_hist - 1) as u32,
                        1u32,
                        n_ctx as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        scale.to_bits(),
                        0u32,
                        0u32,
                        0u32,
                    ],
                );
                let bg_dec = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_flash_attn,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_dec.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_qd.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: b_od.as_entire_binding(),
                        },
                    ],
                });
                let mut enc2 = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc2.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipes.flash_attn_decode);
                    pass.set_bind_group(0, &bg_dec, &[0]);
                    pass.dispatch_workgroups(cfg.n_heads as u32, 1, 1);
                }
                ctx.queue.submit(Some(enc2.finish()));
                let gpu_dec_out = gpu_read_f32_vec(&ctx, &b_od, qw);
                let mut cpu_dec_out = vec![0.0f32; qw];
                flash_attention_decode(&cfg, &cpu_kv, 0, n_hist, q_dec, &mut cpu_dec_out, &kernels)
                    .unwrap();
                let max_d = gpu_dec_out
                    .iter()
                    .zip(&cpu_dec_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_d < tol,
                    "flash_attn_decode {kv_ty:?} hd={hd} max_abs={max_d} >= {tol}"
                );
            }
            eprintln!("flash_attn prefill+decode hd={hd} (F32/F16/Q8): PASS");
        }
    }

    #[test]
    fn test_gpu_kv_sync_and_shift_parity() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        let n_ctx = 32usize;
        let sink = 4usize;
        let hd = 80usize;
        let cfg = synth_attn_cfg(2, n_ctx, hd);
        let kvw = cfg.kv_width();

        for kv_ty in [KvType::F32, KvType::F16, KvType::Q8] {
            let mut cpu_kv = KvCache::with_options(
                &cfg,
                n_ctx,
                kv_ty,
                KvMode::Shift { sink_tokens: sink },
                false,
            )
            .unwrap();
            let gpu_kv = GpuKvCache::new(
                &ctx,
                &cfg,
                2,
                n_ctx,
                kv_ty,
                KvMode::Shift { sink_tokens: sink },
                16,
            )
            .unwrap();

            let k_data: Vec<f32> = (0..n_ctx * kvw)
                .map(|i| ((i as f32) * 0.13).sin() * 1.2)
                .collect();
            let v_data: Vec<f32> = (0..n_ctx * kvw)
                .map(|i| ((i as f32) * 0.07).cos() * 0.9)
                .collect();
            for layer in 0..2 {
                cpu_kv
                    .append_batch(layer, 0, n_ctx, &k_data, &v_data)
                    .unwrap();
            }
            gpu_kv
                .upload_range_from_cpu(&ctx, &cpu_kv, 0, n_ctx)
                .unwrap();

            // Kiểm tra download_range_to_cpu trùng 100% với cpu_kv ban đầu.
            let mut roundtrip_cpu = KvCache::with_options(
                &cfg,
                n_ctx,
                kv_ty,
                KvMode::Shift { sink_tokens: sink },
                false,
            )
            .unwrap();
            gpu_kv
                .download_range_to_cpu(&ctx, &mut roundtrip_cpu, 0, n_ctx)
                .unwrap();
            for layer in 0..2 {
                let mut probe_gpu_read = vec![0.0f32; cfg.n_heads * hd];
                let mut probe_cpu = vec![0.0f32; cfg.n_heads * hd];
                let q: Vec<f32> = (0..cfg.q_width())
                    .map(|i| ((i as f32) * 0.1).sin())
                    .collect();
                flash_attention_decode(
                    &cfg,
                    &cpu_kv,
                    layer,
                    n_ctx,
                    &q,
                    &mut probe_cpu,
                    &KernelTable::scalar(),
                )
                .unwrap();
                flash_attention_decode(
                    &cfg,
                    &roundtrip_cpu,
                    layer,
                    n_ctx,
                    &q,
                    &mut probe_gpu_read,
                    &KernelTable::scalar(),
                )
                .unwrap();
                for (a, b) in probe_gpu_read.iter().zip(&probe_cpu) {
                    assert!((a - b).abs() < 1e-6, "sync roundtrip mismatch {kv_ty:?}");
                }
            }

            // So khớp KvMode::Shift trên GPU và CPU (lưu ý Q8 CPU tái lượng tử hoá sau xoay, nên giữ ngưỡng rất chặt với F32/F16 và chặt hợp lý với Q8).
            let stride = cpu_kv
                .shift_if_full(cfg.rope_dim, cfg.rope_theta, RopeLayout::HalfSplit)
                .unwrap();
            let moved = n_ctx - (sink + stride);
            let tmp_k = gpu_kv.shift_tmp_k.as_ref().unwrap();
            let tmp_v = gpu_kv.shift_tmp_v.as_ref().unwrap();
            let tmp_ks = gpu_kv.shift_tmp_ks.as_ref().unwrap();
            let tmp_vs = gpu_kv.shift_tmp_vs.as_ref().unwrap();

            for layer in 0..2usize {
                for phase in [0u32, 1u32] {
                    let u = gpu_uniform_buf(
                        &ctx,
                        &[
                            layer as u32,
                            n_ctx as u32,
                            cfg.n_kv_heads as u32,
                            hd as u32,
                            cfg.rope_dim as u32,
                            sink as u32,
                            stride as u32,
                            moved as u32,
                            gpu_kv.kv_type_code(),
                            0u32, // HalfSplit
                            phase,
                            cfg.rope_theta.to_bits(),
                        ],
                    );
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipes.bgl_kv_shift,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: gpu_kv.k_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: gpu_kv.v_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: gpu_kv.k_scales.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: gpu_kv.v_scales.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: tmp_k.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: tmp_v.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: tmp_ks.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: tmp_vs.as_entire_binding(),
                            },
                        ],
                    });
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipes.kv_shift_rope);
                        pass.set_bind_group(0, &bg, &[0]);
                        pass.dispatch_workgroups((moved * cfg.n_kv_heads) as u32, 1, 1);
                    }
                    ctx.queue.submit(Some(enc.finish()));
                }
            }

            let new_len = n_ctx - stride;
            let mut gpu_shifted_cpu = KvCache::with_options(
                &cfg,
                n_ctx,
                kv_ty,
                KvMode::Shift { sink_tokens: sink },
                false,
            )
            .unwrap();
            gpu_kv
                .download_range_to_cpu(&ctx, &mut gpu_shifted_cpu, 0, new_len)
                .unwrap();

            let q: Vec<f32> = (0..cfg.q_width())
                .map(|i| ((i as f32) * 0.19).cos())
                .collect();
            for layer in 0..2 {
                let mut out_cpu = vec![0.0f32; cfg.q_width()];
                let mut out_gpu = vec![0.0f32; cfg.q_width()];
                flash_attention_decode(
                    &cfg,
                    &cpu_kv,
                    layer,
                    new_len,
                    &q,
                    &mut out_cpu,
                    &KernelTable::scalar(),
                )
                .unwrap();
                flash_attention_decode(
                    &cfg,
                    &gpu_shifted_cpu,
                    layer,
                    new_len,
                    &q,
                    &mut out_gpu,
                    &KernelTable::scalar(),
                )
                .unwrap();
                let max_diff = out_cpu
                    .iter()
                    .zip(&out_gpu)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = match kv_ty {
                    KvType::F32 => 1e-4,
                    KvType::F16 => 2e-3,
                    KvType::Q8 => 0.02,
                    KvType::KvBits => unreachable!("wgpu chưa hỗ trợ KVBits"),
                };
                assert!(
                    max_diff < tol,
                    "kv_shift_rope {kv_ty:?} layer={layer} max_diff={max_diff} >= {tol}"
                );
            }
            eprintln!("kv_sync & kv_shift_rope {kv_ty:?}: PASS");
        }
    }

    fn cos_f32(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn test_gpu_full_forward_parity_78m_and_qwen3() {
        if require_gpu_ctx().is_none() {
            return;
        }

        // 1) Selftest tổng hợp ở F16 và Q4_K_M trên Hybrid (prefill + multi-turn), Full-GPU và Layers(1)
        let f16_path =
            std::env::temp_dir().join(format!("mm_v3_e2e_{}_f16.gguf", std::process::id()));
        let q4km_path =
            std::env::temp_dir().join(format!("mm_v3_e2e_{}_q4km.gguf", std::process::id()));
        write_selftest_gguf(&f16_path).unwrap();
        quantize_gguf(&QuantizeOptions {
            in_path: f16_path.clone(),
            out_path: q4km_path.clone(),
            target: QuantType::Q4_K_M,
            embed_type: None,
            plan_path: None,
            verify: false,
        })
        .unwrap();

        for (label, path, is_f16) in [
            ("selftest-f16", &f16_path, true),
            ("selftest-q4_k_m", &q4km_path, false),
        ] {
            let g = GgufFile::open(path).unwrap();
            let m = Model::load(&g).unwrap();
            let prompt: Vec<u32> = (1..25u32).map(|x| x % (m.cfg.vocab as u32)).collect();
            let turn2: Vec<u32> = (3..11u32).map(|x| x % (m.cfg.vocab as u32)).collect();

            let mut cpu_sess = Session::with_options(
                &m,
                64,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let cpu_l1 = cpu_sess.prefill(&prompt).unwrap().to_vec();
            let cpu_step = cpu_sess.step(5).unwrap().to_vec();
            let cpu_l2 = cpu_sess.prefill(&turn2).unwrap().to_vec();

            for (mode_name, offload) in [
                ("hybrid", GpuOffload::Prefill),
                ("full", GpuOffload::All),
                ("layers:1", GpuOffload::Layers(1)),
            ] {
                let mut gpu_sess = Session::with_options(
                    &m,
                    64,
                    SessionOptions {
                        device: DeviceMode::Gpu,
                        gpu_offload: offload,
                        gpu_min_prompt: 4,
                        gpu_prefill_chunk: 16,
                        kv_type: KvType::F32,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(gpu_sess.is_gpu_active());

                let gl1 = gpu_sess.prefill(&prompt).unwrap().to_vec();
                let gstep = gpu_sess.step(5).unwrap().to_vec();
                let gl2 = gpu_sess.prefill(&turn2).unwrap().to_vec();

                for (phase, ga, ca) in [
                    ("p1", &gl1, &cpu_l1),
                    ("step", &gstep, &cpu_step),
                    ("p2", &gl2, &cpu_l2),
                ] {
                    let cos = cos_f32(ga, ca);
                    let max_abs = ga
                        .iter()
                        .zip(ca)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let cos_min = if is_f16 { 0.9999 } else { 0.999 };
                    assert!(
                        cos > cos_min,
                        "{label} {mode_name} {phase}: cos={cos} <= {cos_min}"
                    );
                    if is_f16 {
                        assert!(
                            max_abs < 1e-2,
                            "{label} {mode_name} {phase}: max_abs={max_abs}"
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&f16_path);
        let _ = std::fs::remove_file(&q4km_path);

        // 2) Qwen3-0.6B F16 & Q4_K_M (nếu đã tải trong ../models)
        let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap();
        let qwen_f16_path = root_dir.join("models/qwen3-0.6b-f16.gguf");
        let ids: Vec<u32> = (10..74u32).collect();
        let f16_ref = if qwen_f16_path.exists() {
            let gf = GgufFile::open(&qwen_f16_path).unwrap();
            let mf = Model::load(&gf).unwrap();
            let mut cpu_f16 = Session::with_options(
                &mf,
                128,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let cpu_l = cpu_f16.prefill(&ids).unwrap().to_vec();

            let mut gpu_f16 = Session::with_options(
                &mf,
                128,
                SessionOptions {
                    device: DeviceMode::Gpu,
                    gpu_offload: GpuOffload::Prefill,
                    gpu_min_prompt: 64,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let gpu_l = gpu_f16.prefill(&ids).unwrap().to_vec();
            let cos = cos_f32(&gpu_l, &cpu_l);
            let max_abs = gpu_l
                .iter()
                .zip(&cpu_l)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!("qwen3-0.6b f16 Hybrid vs CPU prefill: cos={cos:.6}, max_abs={max_abs:.6}");
            assert!(cos > 0.9999, "Qwen3 F16 Hybrid cos={cos}");

            let mut full_f16 = Session::with_options(
                &mf,
                128,
                SessionOptions {
                    device: DeviceMode::Gpu,
                    gpu_offload: GpuOffload::All,
                    gpu_min_prompt: 64,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let full_p = full_f16.prefill(&ids).unwrap().to_vec();
            let cos_full_p = cos_f32(&full_p, &cpu_l);
            assert!(
                cos_full_p > 0.9999,
                "Qwen3 F16 Full-GPU prefill cos={cos_full_p}"
            );
            for tok in [100u32, 200u32] {
                let ca = cpu_f16.step(tok).unwrap().to_vec();
                let ga = full_f16.step(tok).unwrap().to_vec();
                let c_dec = cos_f32(&ga, &ca);
                assert!(
                    c_dec > 0.9999,
                    "Qwen3 F16 Full-GPU decode tok={tok} cos={c_dec}"
                );
            }
            eprintln!("qwen3-0.6b f16 Full-GPU prefill+decode (vocab=151936 2D matvec): cos={cos_full_p:.6} PASS");
            Some(cpu_l)
        } else {
            None
        };

        let qwen_path = root_dir.join("models/qwen3-0.6b-q4_k_m.gguf");
        if qwen_path.exists() {
            let g = GgufFile::open(&qwen_path).unwrap();
            let m = Model::load(&g).unwrap();

            let mut cpu_sess = Session::with_options(
                &m,
                128,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let cpu_l = cpu_sess.prefill(&ids).unwrap().to_vec();

            let mut hyb_sess = Session::with_options(
                &m,
                128,
                SessionOptions {
                    device: DeviceMode::Gpu,
                    gpu_offload: GpuOffload::Prefill,
                    gpu_min_prompt: 64,
                    kv_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            let hyb_l = hyb_sess.prefill(&ids).unwrap().to_vec();
            let cos_cpu = cos_f32(&hyb_l, &cpu_l);
            if let Some(ref f16_l) = f16_ref {
                let cos_hyb_f16 = cos_f32(&hyb_l, f16_l);
                let cos_cpu_f16 = cos_f32(&cpu_l, f16_l);
                eprintln!(
                "qwen3-0.6b q4_k_m: Hybrid_vs_CPU={cos_cpu:.6} | Hybrid_vs_F16={cos_hyb_f16:.6} vs CPU_vs_F16={cos_cpu_f16:.6}"
            );
            } else {
                eprintln!("qwen3-0.6b q4_k_m Hybrid vs CPU prefill cos={cos_cpu:.6}");
            }
            assert!(cos_cpu > 0.998, "Qwen3 Hybrid cos={cos_cpu}");
        }
    }

    #[test]
    fn test_gpu_chunked_prefill_1024_no_tdr() {
        if require_gpu_ctx().is_none() {
            return;
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap();
        let p78 = root.join("models/parta-78m-q4_k_m.gguf");
        let tmp = std::env::temp_dir().join(format!("mm_v3_1024_{}.gguf", std::process::id()));
        let path = if p78.exists() {
            p78
        } else {
            write_selftest_gguf(&tmp).unwrap();
            tmp.clone()
        };

        let g = GgufFile::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let ctx = m.cfg.n_ctx.min(1280);
        if ctx < 1030 {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        let tokens = vec![1u32; 1024];
        let mut sess = Session::with_options(
            &m,
            ctx,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_offload: GpuOffload::Prefill,
                gpu_min_prompt: 64,
                gpu_prefill_chunk: 256,
                kv_type: KvType::Q8,
                ..Default::default()
            },
        )
        .unwrap();
        let logits = sess.prefill(&tokens).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gpu_full_decode_zero_buffer_alloc() {
        if require_gpu_ctx().is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("mm_v3_zalloc_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let g = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&g).unwrap();

        let mut sess = Session::with_options(
            &m,
            16,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                kv_type: KvType::Q8,
                kv_mode: KvMode::Shift { sink_tokens: 4 },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(sess.is_full_gpu());
        sess.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        for i in 0..24u32 {
            let logits = sess.step((i % 100) + 1).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
        }
        assert_eq!(sess.gpu_decode_allocs(), 0);
        assert!(sess.shift_count() > 0);

        let mut greedy = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut topk40 = Sampler::new(
            m.cfg.vocab,
            SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                seed: 42,
            },
        );
        let tok_g = sess.step_sample(7, &mut greedy, &[], None, false).unwrap();
        assert!((tok_g as usize) < m.cfg.vocab);
        let tok_k = sess
            .step_sample(tok_g, &mut topk40, &[], None, false)
            .unwrap();
        assert!((tok_k as usize) < m.cfg.vocab);
        assert_eq!(sess.gpu_decode_allocs(), 0);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gpu_subgroup_matvec_matches_smem_and_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        let raw_max_sg = ctx.device.limits().max_subgroup_size;
        if ctx.info.has_subgroups && (raw_max_sg == 0 || raw_max_sg <= 128) {
            assert!(
                pipes.has_subgroup_matvec,
                "adapter supports subgroups (max_sg={raw_max_sg}) but has_subgroup_matvec=false"
            );
        }
        let kernels = KernelTable::auto_detect();
        let pool = ThreadPool::new(2);

        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
        ] {
            let out_dim = 37usize;
            let in_dim = 512usize;
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "subg");
            let gmat = GpuMatrix::upload(&ctx, "subg", &view).unwrap();
            let x: Vec<f32> = (0..in_dim)
                .map(|i| ((i as f32) * 0.083).sin() * 1.1)
                .collect();

            let mut cpu_out = vec![0.0f32; out_dim];
            let mut q8_buf = vec![BlockQ8_0::default(); in_dim / QK];
            let mut q8k_buf = vec![BlockQ8_K::default(); in_dim.div_ceil(QK_K)];
            let mut qs = QuantScratch {
                q8: &mut q8_buf,
                q8k: &mut q8k_buf,
            };
            matvec_with(&view, &x, &mut qs, &mut cpu_out, &kernels, &pool).unwrap();

            let b_x = upload_f32_vector(&ctx, "x", &x);
            let run_variant = |pipe: &wgpu::ComputePipeline, use_subg: bool| -> Vec<f32> {
                let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; out_dim]);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let slab = &gmat.slabs[0];
                let u = gpu_uniform_buf(
                    &ctx,
                    &[
                        slab.row_count as u32,
                        out_dim as u32,
                        in_dim as u32,
                        1u32,
                        slab.row_start as u32,
                        0,
                        0,
                        0,
                    ],
                );
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_mat,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: slab.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b_out.as_entire_binding(),
                        },
                    ],
                });
                let (gx, gy) = if use_subg {
                    pipes.matvec_dispatch_grid(slab.row_count as u32)
                } else {
                    (slab.row_count as u32, 1)
                };
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[0]);
                    pass.dispatch_workgroups(gx, gy, 1);
                }
                ctx.queue.submit(Some(enc.finish()));
                let _ = ctx.device.poll(wgpu::Maintain::Wait);
                gpu_read_f32_vec(&ctx, &b_out, out_dim)
            };

            let out_smem = run_variant(pipes.matvec_smem_pipeline(ty).unwrap(), false);
            let out_subg = run_variant(pipes.matvec_pipeline(ty).unwrap(), true);
            let diff_smem_subg = out_smem
                .iter()
                .zip(out_subg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let cos_cpu = cos_f32(&cpu_out, &out_subg);
            assert!(
                diff_smem_subg < 1e-4,
                "{ty:?}: subgroup vs smem diff = {diff_smem_subg}"
            );
            assert!(cos_cpu > 0.999, "{ty:?}: subgroup vs CPU cos = {cos_cpu}");
        }
    }

    #[test]
    fn test_gpu_argmax_topk_matches_cpu_sampler() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        let vocab = 2048usize;
        let mut logits: Vec<f32> = (0..vocab)
            .map(|i| (((i * 97) % 503) as f32 - 250.0) * 0.02)
            .collect();
        // Cài tie ở hai đỉnh bằng nhau: 123 và 999 -> tie-break chọn ID nhỏ hơn (123).
        logits[123] = 9.5;
        logits[999] = 9.5;
        logits[42] = f32::NAN;

        let dispatch_topk = |k: usize| -> Vec<(u32, f32)> {
            let b_logits = upload_f32_vector(&ctx, "logits", &logits);
            let n_wg = vocab.div_ceil(256);
            let b_stage = gpu_rw_f32_buf(&ctx, &vec![0.0f32; n_wg * k * 2]);
            let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; k * 2]);
            let u = gpu_uniform_buf(&ctx, &[vocab as u32, k as u32, n_wg as u32, 0]);
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipes.bgl_argmax,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b_logits.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_stage.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_out.as_entire_binding(),
                    },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipes.argmax_pass1);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(n_wg as u32, 1, 1);
                pass.set_pipeline(&pipes.argmax_pass2);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.queue.submit(Some(enc.finish()));
            let _ = ctx.device.poll(wgpu::Maintain::Wait);
            let raw = gpu_read_f32_vec(&ctx, &b_out, k * 2);
            raw.chunks_exact(2)
                .map(|p| (p[0].to_bits(), p[1]))
                .collect()
        };

        let top1 = dispatch_topk(1);
        let mut cpu_g = Sampler::new(vocab, SamplerConfig::greedy());
        assert_eq!(top1[0].0, 123);
        assert_eq!(top1[0].0, cpu_g.sample(&logits, &[]));

        let top40 = dispatch_topk(40);
        let cfg40 = SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 2026,
        };
        let mut s_gpu = Sampler::new(vocab, cfg40.clone());
        let mut s_cpu = Sampler::new(vocab, cfg40);
        assert_eq!(
            s_gpu.sample_top_candidates(&top40),
            s_cpu.sample(&logits, &[])
        );
    }

    #[test]
    fn test_gpu_fused_qkv_gateup_and_q8g_parity() {
        if require_gpu_ctx().is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("mm_v5_gpu_fused_{}.gguf", std::process::id()));
        write_bench78m_gguf(&tmp).unwrap();
        let g = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&g).unwrap();

        let mut sess_gpu = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                kv_type: KvType::Q8,
                ..Default::default()
            },
        )
        .unwrap();
        let mut sess_cpu = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                threads: Some(4),
                kv_type: KvType::Q8,
                ..Default::default()
            },
        )
        .unwrap();

        let l_gpu = sess_gpu.prefill(&[1, 2, 3, 4, 5, 6]).unwrap().to_vec();
        let l_cpu = sess_cpu.prefill(&[1, 2, 3, 4, 5, 6]).unwrap().to_vec();
        assert!(cos_f32(&l_gpu, &l_cpu) > 0.9999);

        let mut s_gpu = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut s_cpu = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut tok = s_cpu.sample(&l_cpu, &[]);
        assert_eq!(s_gpu.sample(&l_gpu, &[]), tok);

        for _ in 0..8 {
            let g_tok = sess_gpu
                .step_sample(tok, &mut s_gpu, &[], None, false)
                .unwrap();
            let c_l = sess_cpu.step(tok).unwrap();
            let c_tok = s_cpu.sample(c_l, &[]);
            assert_eq!(g_tok, c_tok);
            tok = c_tok;
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gpu_vec4_tiled_gemm_tail_shapes_match_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();

        for (ty, out_dim, in_dim) in [
            (GgmlType::Q4_K, 37usize, 512usize),
            (GgmlType::Q6_K, 37usize, 512usize),
            (GgmlType::Q8_0, 128usize, 64usize),
            (GgmlType::Q4_0, 37usize, 256usize),
        ] {
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "test.sg_gemm");
            let gmat = GpuMatrix::upload(&ctx, "test.sg_gemm", &view).unwrap();
            let mut deq_rows = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                view.row_into(r, &mut deq_rows[r * in_dim..(r + 1) * in_dim])
                    .unwrap();
            }

            for &batch in &[5usize, 17, 33, 64] {
                let x_batch: Vec<f32> = (0..batch * in_dim)
                    .map(|i| ((i as f32) * 0.047).cos() * 0.85)
                    .collect();
                let b_x = upload_f32_vector(&ctx, "xb", &x_batch);
                let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; batch * out_dim]);

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let mut uniforms = Vec::new();
                let mut dispatches = Vec::new();
                for slab in &gmat.slabs {
                    let u = gpu_uniform_buf(
                        &ctx,
                        &[
                            slab.row_count as u32,
                            out_dim as u32,
                            in_dim as u32,
                            batch as u32,
                            slab.row_start as u32,
                            0u32,
                            0u32,
                            0u32,
                        ],
                    );
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipes.bgl_mat,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: slab.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: b_x.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: b_out.as_entire_binding(),
                            },
                        ],
                    });
                    let (pipe, gx, gy) = pipes
                        .matmul_dispatch(ty, slab.row_count as u32, batch as u32)
                        .unwrap();
                    uniforms.push(u);
                    dispatches.push((pipe, gx, gy, bg));
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (pipe, gx, gy, bg) in &dispatches {
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, bg, &[0]);
                        pass.dispatch_workgroups(*gx, *gy, 1);
                    }
                }
                ctx.queue.submit(Some(enc.finish()));
                let gpu_out = gpu_read_f32_vec(&ctx, &b_out, batch * out_dim);

                let mut max_abs = 0.0f32;
                for tok in 0..batch {
                    let xv = &x_batch[tok * in_dim..(tok + 1) * in_dim];
                    for r in 0..out_dim {
                        let ref_v: f32 = deq_rows[r * in_dim..(r + 1) * in_dim]
                            .iter()
                            .zip(xv)
                            .map(|(w, x)| w * x)
                            .sum();
                        let got_v = gpu_out[tok * out_dim + r];
                        max_abs = max_abs.max((got_v - ref_v).abs());
                    }
                }
                assert!(
                    max_abs < 1e-2,
                    "subgroup matmul {ty:?} out={out_dim} in={in_dim} b={batch}: max_abs={max_abs}"
                );
            }
        }
    }

    #[test]
    fn test_gpu_flash_attn_splitk_matches_1pass_all_lengths() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();
        if !pipes.has_splitk_flash {
            eprintln!("bỏ qua test_gpu_flash_attn_splitk vì adapter không hỗ trợ Split-K");
            return;
        }
        let pass_part = pipes.flash_attn_splitk_part.as_ref().unwrap();
        let pass_reduce = pipes.flash_attn_splitk_reduce.as_ref().unwrap();
        let kernels = KernelTable::auto_detect();

        let n_ctx = 600usize;
        let hd = 64usize;
        let cfg = synth_attn_cfg(1, n_ctx, hd);
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let scale = 1.0f32 / (hd as f32).sqrt();

        let max_hist = 513usize;
        let k_all: Vec<f32> = (0..max_hist * kvw)
            .map(|i| ((i as f32) * 0.067).sin() * 1.1)
            .collect();
        let v_all: Vec<f32> = (0..max_hist * kvw)
            .map(|i| ((i as f32) * 0.049).cos() * 0.9)
            .collect();
        let q_dec: Vec<f32> = (0..qw).map(|i| ((i as f32) * 0.123).sin() * 0.8).collect();

        let split_meta = gpu_rw_f32_buf(&ctx, &vec![0.0f32; cfg.n_heads * 8 * 2]);
        let split_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; cfg.n_heads * 8 * hd]);

        for kv_ty in [KvType::F32, KvType::F16, KvType::Q8] {
            let tol = match kv_ty {
                KvType::F32 => 1e-4,
                KvType::F16 => 2e-3,
                KvType::Q8 => 0.035,
                KvType::KvBits => unreachable!("wgpu chưa hỗ trợ KVBits"),
            };
            let mut cpu_kv =
                KvCache::with_options(&cfg, n_ctx, kv_ty, KvMode::Strict, false).unwrap();
            let gpu_kv = GpuKvCache::new(&ctx, &cfg, 1, n_ctx, kv_ty, KvMode::Strict, 64).unwrap();

            let mut appended = 0usize;
            for &n_kv in &[1usize, 31, 32, 127, 128, 129, 257, 513] {
                let delta = n_kv - appended;
                let k_slice = &k_all[appended * kvw..n_kv * kvw];
                let v_slice = &v_all[appended * kvw..n_kv * kvw];
                cpu_kv
                    .append_batch(0, appended, delta, k_slice, v_slice)
                    .unwrap();

                let b_ki = upload_f32_vector(&ctx, "sk_ki", k_slice);
                let b_vi = upload_f32_vector(&ctx, "sk_vi", v_slice);
                let u_app = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        appended as u32,
                        delta as u32,
                        n_ctx as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        0u32,
                    ],
                );
                let bg_app = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_kv_append,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_app.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_ki.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_vi.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                    ],
                });

                let split_count = if n_kv >= 128 {
                    n_kv.div_ceil(64).clamp(2, 8) as u32
                } else {
                    4u32
                };
                let b_qd = upload_f32_vector(&ctx, "sk_qd", &q_dec);
                let b_od = gpu_rw_f32_buf(&ctx, &vec![0.0f32; qw]);
                let b_od_1pass = gpu_rw_f32_buf(&ctx, &vec![0.0f32; qw]);
                let u_sk = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        (n_kv - 1) as u32,
                        1u32,
                        n_ctx as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        scale.to_bits(),
                        0u32,
                        split_count,
                        0u32,
                    ],
                );
                let u_1pass = gpu_uniform_buf(
                    &ctx,
                    &[
                        0u32,
                        (n_kv - 1) as u32,
                        1u32,
                        n_ctx as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        hd as u32,
                        gpu_kv.kv_type_code(),
                        scale.to_bits(),
                        0u32,
                        0u32,
                        0u32,
                    ],
                );
                let bg_sk = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_flash_attn_splitk,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_sk.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_qd.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: split_meta.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: split_out.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: b_od.as_entire_binding(),
                        },
                    ],
                });
                let bg_1pass = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.bgl_flash_attn,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_1pass.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_qd.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu_kv.k_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu_kv.v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu_kv.k_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu_kv.v_scales.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: b_od_1pass.as_entire_binding(),
                        },
                    ],
                });

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipes.kv_append);
                    pass.set_bind_group(0, &bg_app, &[0]);
                    pass.dispatch_workgroups((delta * cfg.n_kv_heads) as u32, 1, 1);

                    pass.set_pipeline(pass_part);
                    pass.set_bind_group(0, &bg_sk, &[0]);
                    pass.dispatch_workgroups(cfg.n_heads as u32, split_count, 1);

                    pass.set_pipeline(pass_reduce);
                    pass.set_bind_group(0, &bg_sk, &[0]);
                    pass.dispatch_workgroups(cfg.n_heads as u32, 1, 1);

                    pass.set_pipeline(&pipes.flash_attn_decode);
                    pass.set_bind_group(0, &bg_1pass, &[0]);
                    pass.dispatch_workgroups(cfg.n_heads as u32, 1, 1);
                }
                ctx.queue.submit(Some(enc.finish()));

                let gpu_out = gpu_read_f32_vec(&ctx, &b_od, qw);
                let gpu_1pass_out = gpu_read_f32_vec(&ctx, &b_od_1pass, qw);
                let max_1p = gpu_out
                    .iter()
                    .zip(&gpu_1pass_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol_1p = if matches!(kv_ty, KvType::F16) {
                    5e-4
                } else {
                    1e-4
                };
                assert!(
                    max_1p < tol_1p,
                    "split-k vs gpu 1-pass {kv_ty:?} n_kv={n_kv} splits={split_count}: max_abs={max_1p} >= {tol_1p}"
                );
                let mut cpu_out = vec![0.0f32; qw];
                flash_attention_decode(&cfg, &cpu_kv, 0, n_kv, &q_dec, &mut cpu_out, &kernels)
                    .unwrap();
                let max_d = gpu_out
                    .iter()
                    .zip(&cpu_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_d < tol,
                    "split-k {kv_ty:?} n_kv={n_kv} splits={split_count}: max_abs={max_d} >= {tol}"
                );
                appended = n_kv;
            }
        }

        // Kiểm tra full Session vượt ngưỡng n_kv >= 130 không cấp phát thêm buffer nào.
        let tmp = std::env::temp_dir().join(format!("mm_v6_splitk_{}.gguf", std::process::id()));
        write_selftest_gguf(&tmp).unwrap();
        let g = GgufFile::open(&tmp).unwrap();
        let m = Model::load(&g).unwrap();
        let mut gpu_sess = Session::with_options(
            &m,
            256,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 4,
                kv_type: KvType::F16,
                ..Default::default()
            },
        )
        .unwrap();
        let mut cpu_sess = Session::with_options(
            &m,
            256,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type: KvType::F16,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(gpu_sess.is_full_gpu());
        let prompt: Vec<u32> = (1..=128).map(|t| (t % 200) + 1).collect();
        gpu_sess.prefill(&prompt).unwrap();
        cpu_sess.prefill(&prompt).unwrap();
        for step_idx in 0..8u32 {
            let tok = (step_idx % 50) + 1;
            let gl = gpu_sess.step(tok).unwrap().to_vec();
            let cl = cpu_sess.step(tok).unwrap().to_vec();
            assert!(gl.iter().all(|v| v.is_finite()));
            let max_l = gl
                .iter()
                .zip(cl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_l < 0.08,
                "split-k session step {step_idx} n_kv={}: logit diff={max_l}",
                129 + step_idx
            );
        }
        assert_eq!(gpu_sess.gpu_decode_allocs(), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gpu_qk_norm_rope_matches_cpu() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();

        let n_tok = 3usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = 64usize;
        let rope_dim = 48usize;
        let qw = n_heads * hd;
        let kvw = n_kv_heads * hd;
        let start_pos = 17i32;
        let theta = 1_000_000.0f32;
        let eps = 1e-6f32;

        let qn_w: Vec<f32> = (0..hd)
            .map(|i| 0.8 + ((i as f32) * 0.07).sin() * 0.25)
            .collect();
        let kn_w: Vec<f32> = (0..hd)
            .map(|i| 0.9 + ((i as f32) * 0.09).cos() * 0.2)
            .collect();
        let b_qnw = upload_f32_vector(&ctx, "qnw", &qn_w);
        let b_knw = upload_f32_vector(&ctx, "knw", &kn_w);
        let b_dummy_rw = gpu_rw_f32_buf(&ctx, &[0.0f32; 4]);

        for &do_norm in &[false, true] {
            for (layout, layout_u32) in [
                (RopeLayout::HalfSplit, 0u32),
                (RopeLayout::Interleaved, 1u32),
            ] {
                for &k_in_q in &[false, true] {
                    let q_stride = if k_in_q { qw + 2 * kvw } else { qw };
                    let k_stride = if k_in_q { q_stride } else { kvw };
                    let k_base = if k_in_q { qw } else { 0 };

                    let mut ref_q = vec![0.0f32; n_tok * qw];
                    let mut ref_k = vec![0.0f32; n_tok * kvw];
                    let mut qkv_init = vec![0.0f32; n_tok * q_stride];
                    let mut k_only_init = vec![0.0f32; n_tok * kvw];

                    for t in 0..n_tok {
                        for i in 0..qw {
                            let val = ((t * 97 + i) as f32 * 0.073).sin() * 1.3;
                            ref_q[t * qw + i] = val;
                            qkv_init[t * q_stride + i] = val;
                        }
                        for i in 0..kvw {
                            let val = ((t * 53 + i) as f32 * 0.061).cos() * 1.1;
                            ref_k[t * kvw + i] = val;
                            if k_in_q {
                                qkv_init[t * q_stride + qw + i] = val;
                            } else {
                                k_only_init[t * kvw + i] = val;
                            }
                        }

                        if do_norm {
                            for h in 0..n_heads {
                                let src = ref_q[t * qw + h * hd..t * qw + (h + 1) * hd].to_vec();
                                rmsnorm(
                                    &src,
                                    &qn_w,
                                    eps,
                                    &mut ref_q[t * qw + h * hd..t * qw + (h + 1) * hd],
                                );
                            }
                            for h in 0..n_kv_heads {
                                let src = ref_k[t * kvw + h * hd..t * kvw + (h + 1) * hd].to_vec();
                                rmsnorm(
                                    &src,
                                    &kn_w,
                                    eps,
                                    &mut ref_k[t * kvw + h * hd..t * kvw + (h + 1) * hd],
                                );
                            }
                        }

                        let mut cos = vec![0.0f32; rope_dim / 2];
                        let mut sin = vec![0.0f32; rope_dim / 2];
                        fill_rope_tables(
                            start_pos as usize + t,
                            rope_dim,
                            theta,
                            &mut cos,
                            &mut sin,
                        );
                        apply_rope_cached_with_layout(
                            &mut ref_q[t * qw..(t + 1) * qw],
                            hd,
                            &cos,
                            &sin,
                            layout,
                        );
                        apply_rope_cached_with_layout(
                            &mut ref_k[t * kvw..(t + 1) * kvw],
                            hd,
                            &cos,
                            &sin,
                            layout,
                        );
                    }

                    let b_q = gpu_rw_f32_buf(&ctx, &qkv_init);
                    let b_k = gpu_rw_f32_buf(&ctx, &k_only_init);
                    let mut flags = layout_u32;
                    if k_in_q {
                        flags |= 2u32;
                    }
                    if do_norm {
                        flags |= 4u32 | 8u32;
                    }
                    let u = gpu_uniform_buf(
                        &ctx,
                        &[
                            n_tok as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            hd as u32,
                            rope_dim as u32,
                            q_stride as u32,
                            k_stride as u32,
                            k_base as u32,
                            flags,
                            start_pos as u32,
                            eps.to_bits(),
                            theta.to_bits(),
                        ],
                    );
                    let k_bind = if k_in_q { &b_dummy_rw } else { &b_k };
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipes.bgl_qk_norm_rope,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: b_q.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: k_bind.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: b_qnw.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: b_knw.as_entire_binding(),
                            },
                        ],
                    });
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipes.qk_norm_rope);
                        pass.set_bind_group(0, &bg, &[0]);
                        pass.dispatch_workgroups((n_tok * (n_heads + n_kv_heads)) as u32, 1, 1);
                    }
                    ctx.queue.submit(Some(enc.finish()));

                    let got_q_all = gpu_read_f32_vec(&ctx, &b_q, n_tok * q_stride);
                    let got_k_all = if k_in_q {
                        Vec::new()
                    } else {
                        gpu_read_f32_vec(&ctx, &b_k, n_tok * kvw)
                    };
                    for t in 0..n_tok {
                        let got_qt = &got_q_all[t * q_stride..t * q_stride + qw];
                        let max_q = got_qt
                            .iter()
                            .zip(&ref_q[t * qw..(t + 1) * qw])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_q < 2e-5,
                            "qk_norm_rope Q norm={do_norm} {layout:?} fused={k_in_q} t={t}: max={max_q}"
                        );

                        let got_kt = if k_in_q {
                            &got_q_all[t * q_stride + qw..t * q_stride + qw + kvw]
                        } else {
                            &got_k_all[t * kvw..(t + 1) * kvw]
                        };
                        let max_k = got_kt
                            .iter()
                            .zip(&ref_k[t * kvw..(t + 1) * kvw])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_k < 2e-5,
                            "qk_norm_rope K norm={do_norm} {layout:?} fused={k_in_q} t={t}: max={max_k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_gpu_matvec_unaligned_x_offset_fallback() {
        let Some(ctx) = require_gpu_ctx() else {
            return;
        };
        let pipes = GpuPipelines::new(&ctx).unwrap();

        let cases = [
            (GgmlType::F32, 19usize, 259usize, 0usize),
            (GgmlType::F16, 19usize, 258usize, 0usize),
            (GgmlType::Q8_0, 19usize, 256usize, 2usize),
            (GgmlType::Q4_K, 19usize, 256usize, 3usize),
        ];

        for (ty, out_dim, in_dim, x_offset) in cases {
            let (raw, dims) = encode_test_matrix(ty, out_dim, in_dim);
            let view = TensorView::with_name(&raw, &dims, ty, "test.unaligned");
            let gmat = GpuMatrix::upload(&ctx, "test.unaligned", &view).unwrap();
            let slab = &gmat.slabs[0];

            let x_full: Vec<f32> = (0..(x_offset + in_dim + 7))
                .map(|i| ((i as f32) * 0.091).sin() * 1.1)
                .collect();
            let x_slice = &x_full[x_offset..x_offset + in_dim];

            let mut cpu_out = vec![0.0f32; out_dim];
            let mut ref_row = vec![0.0f32; in_dim];
            for (r, dst) in cpu_out.iter_mut().enumerate() {
                view.row_into(r, &mut ref_row).unwrap();
                *dst = ref_row.iter().zip(x_slice).map(|(w, x)| w * x).sum();
            }

            let vec4_ok = (in_dim & 3) == 0 && (x_offset & 3) == 0;
            assert!(
                !vec4_ok,
                "case {ty:?} in_dim={in_dim} x_offset={x_offset} phải rơi vào nhánh fallback"
            );
            let pipe = pipes.matvec_pipeline_for(ty, vec4_ok).unwrap();
            let (gx, gy) = pipes.matvec_dispatch_grid_for(slab.row_count as u32, vec4_ok);
            assert_eq!((gx, gy), (slab.row_count as u32, 1));

            let b_x = upload_f32_vector(&ctx, "x_unaligned", &x_full);
            let b_out = gpu_rw_f32_buf(&ctx, &vec![0.0f32; out_dim]);
            let u = gpu_uniform_buf(
                &ctx,
                &[
                    slab.row_count as u32,
                    out_dim as u32,
                    in_dim as u32,
                    1u32,
                    slab.row_start as u32,
                    x_offset as u32,
                    0u32,
                    0u32,
                ],
            );
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipes.bgl_mat,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: slab.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_x.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_out.as_entire_binding(),
                    },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            ctx.queue.submit(Some(enc.finish()));
            let gpu_out = gpu_read_f32_vec(&ctx, &b_out, out_dim);
            let max_abs = gpu_out
                .iter()
                .zip(&cpu_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-3,
                "unaligned fallback {ty:?} in_dim={in_dim} x_off={x_offset}: max_abs={max_abs}"
            );
        }
    }
}
