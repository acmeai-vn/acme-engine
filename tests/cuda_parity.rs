//! Tests for Native CUDA (`gpu-cuda`, `sm_75+`) build spec, backend dispatch,
//! zero-proc-macro guarantee, and hardware parity when an NVIDIA GPU is present.

use acme_engine::cuda_build_spec::{
    parse_nvcc_list_gpu_code, resolve_cuda_arch_flags, EXPECTED_KERNEL_STEMS, MIN_SUPPORTED_SM,
};
use acme_engine::gpu_backend::{
    check_backend_compile_support, cuda_w_f16_scratch_bytes, row_major_gemm_to_col_major,
    row_major_gemm_to_col_major_strided, CUDA_W_F16_SCRATCH_MAX_BYTES,
    CUDA_W_F16_SCRATCH_MIN_BYTES,
};
use acme_engine::{DeviceMode, GpuBackend};

#[test]
fn cuda_build_spec_contract() {
    assert_eq!(MIN_SUPPORTED_SM, 75);
    assert_eq!(
        EXPECTED_KERNEL_STEMS,
        [
            "mmq_dp4a",
            "prefill_gemm",
            "flash_attn",
            "ops",
            "eagle_cuda",
            "kvbits_cuda",
        ]
    );

    let parsed = parse_nvcc_list_gpu_code("compute_75\nsm_75\nsm_89\nsm_90a\nsm_120\n");
    assert_eq!(parsed, vec![75, 89, 120]);

    let flags = resolve_cuda_arch_flags(Some("89,75"), None, None).unwrap();
    assert_eq!(
        flags,
        vec![
            "-gencode",
            "arch=compute_75,code=sm_75",
            "-gencode",
            "arch=compute_89,code=[sm_89,compute_89]",
        ]
    );
    assert!(resolve_cuda_arch_flags(Some("70"), None, None).is_err());
}

#[test]
fn cuda_backend_config_and_gemm_mapping() {
    assert_eq!(GpuBackend::parse("cuda"), Some(GpuBackend::Cuda));
    assert_eq!(GpuBackend::parse("CU"), Some(GpuBackend::Cuda));
    assert_eq!(GpuBackend::Cuda.name(), "cuda");

    let map = row_major_gemm_to_col_major(128, 3072, 1024);
    assert_eq!(map.cm_m, 3072);
    assert_eq!(map.cm_n, 128);
    assert_eq!(map.cm_k, 1024);
    assert_eq!(map.cm_ld, 3072);

    let smap = row_major_gemm_to_col_major_strided(512, 4096, 2560, 9728);
    assert_eq!(smap.cm_m, 4096);
    assert_eq!(smap.cm_n, 512);
    assert_eq!(smap.cm_k, 2560);
    assert_eq!(smap.cm_ld, 9728);

    // Qwen3-0.6B stays at 32 MiB floor
    assert_eq!(
        cuda_w_f16_scratch_bytes(1024, 2048, 1024, 3072),
        CUDA_W_F16_SCRATCH_MIN_BYTES
    );
    // Qwen3-4B allocates 95 MiB so fused Gate+Up fits in a single cuBLASLt call
    assert_eq!(
        cuda_w_f16_scratch_bytes(2560, 4096, 1024, 9728),
        2 * 9728 * 2560 * 2
    );
    // 14B+ clamps to 128 MiB ceiling and uses strided 1-GEMM-per-tile path
    assert_eq!(
        cuda_w_f16_scratch_bytes(5120, 5120, 1024, 13824),
        CUDA_W_F16_SCRATCH_MAX_BYTES
    );

    let res = check_backend_compile_support(DeviceMode::Gpu, GpuBackend::Cuda);
    if cfg!(feature = "gpu-cuda") {
        assert!(res.is_ok());
    } else {
        assert!(res.is_err());
    }
}

#[test]
fn cuda_feature_keeps_zero_proc_macros() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("read Cargo.toml");
    assert!(
        manifest.contains("gpu-cuda = []"),
        "gpu-cuda must remain a zero-dependency Cargo feature"
    );
}

#[test]
fn shared_slot_cpu_fallback_and_batched_decode() {
    use acme_engine::gguf::GgufFile;
    use acme_engine::model::BatchScratch;
    use acme_engine::testkit::write_selftest_gguf;
    use acme_engine::{batched_decode_step, Model, Session, SessionOptions, ThreadPool};

    let path =
        std::env::temp_dir().join(format!("acme_shared_slot_cpu_{}.gguf", std::process::id()));
    write_selftest_gguf(&path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let model = Model::load(&gguf).unwrap();

    let prompts: [&[u32]; 4] = [
        &[1, 2, 3],
        &[4, 5, 6, 7, 8, 9, 10],
        &[2, 4, 6, 8, 10],
        &[3, 6, 9, 12],
    ];
    let opts = SessionOptions {
        device: DeviceMode::Cpu,
        ..Default::default()
    };

    let s0 = Session::with_options(&model, 64, opts.clone()).unwrap();
    let s1 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
    let s2 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
    let s3 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
    let mut batched = [s0, s1, s2, s3];
    let mut refs: Vec<Session<'_, '_>> = (0..4)
        .map(|_| Session::with_options(&model, 64, opts.clone()).unwrap())
        .collect();

    for i in 0..4 {
        let _ = batched[i].prefill(prompts[i]).unwrap();
        let _ = refs[i].prefill(prompts[i]).unwrap();
    }

    let mut bs = BatchScratch::new(&model.cfg, 4);
    let pool = ThreadPool::new(2);
    for round in 0..4u32 {
        let step_toks = [1 + round, 3 + round, 5 + round, 7 + round];
        let mut s_refs: Vec<&mut Session<'_, '_>> = batched.iter_mut().collect();
        batched_decode_step(&model, &mut s_refs, &step_toks, &mut bs, &pool).unwrap();
        for i in 0..4 {
            let exp = refs[i].step(step_toks[i]).unwrap();
            let got = batched[i].logits();
            for (v, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "round={round} slot={i} vocab={v}: {a} vs {b}"
                );
            }
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[cfg(feature = "gpu-cuda")]
mod cuda_hw_tests {
    use std::path::PathBuf;

    use acme_engine::gguf::GgufFile;
    use acme_engine::gpu_cuda::enumerate_adapters;
    use acme_engine::parity::{run_parity_check, ParityConfig};
    use acme_engine::testkit::write_selftest_gguf;
    use acme_engine::{
        DeviceMode, GpuBackend, GpuOffload, KvMode, KvType, Model, Session, SessionOptions,
    };

    fn require_cuda() -> bool {
        std::env::var("MM_REQUIRE_CUDA").as_deref() == Ok("1")
    }

    fn has_supported_cuda() -> bool {
        let adapters = enumerate_adapters();
        let ok = adapters.iter().any(|a| a.is_supported());
        if !ok && require_cuda() {
            panic!("MM_REQUIRE_CUDA=1 nhưng không tìm thấy GPU CUDA sm_75+");
        }
        ok
    }

    fn temp_selftest_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("acme_cuda_{tag}_{}.gguf", std::process::id()))
    }

    #[test]
    fn test_cuda_forward_decode_shift_and_zero_alloc() {
        if !has_supported_cuda() {
            return;
        }
        let path = temp_selftest_path("parity");
        write_selftest_gguf(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();

        for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
            let ref_opts = SessionOptions {
                device: DeviceMode::Cpu,
                kv_type: KvType::F32,
                ..Default::default()
            };
            let cand_opts = SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type,
                ..Default::default()
            };
            let rep = run_parity_check(
                &model,
                &ParityConfig {
                    prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                    decode_steps: 4,
                    ctx: 64,
                    cos_tol: 0.99,
                    abs_tol: 1.0,
                    ref_opts,
                    cand_opts,
                    kvbits: None,
                },
            )
            .unwrap();
            assert!(rep.passed, "CUDA parity failed for kv={kv_type:?}: {rep:?}");
        }

        // Verify zero GPU allocations during decode & CUDA Graphs replay
        let mut sess = Session::with_options(
            &model,
            64,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type: KvType::F16,
                kv_mode: KvMode::Shift { sink_tokens: 4 },
                ..Default::default()
            },
        )
        .unwrap();
        let _ = sess.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        let before = sess.gpu_decode_allocs();
        for tok in [7u32, 8, 9, 10] {
            let _ = sess.step(tok).unwrap();
        }
        assert_eq!(
            sess.gpu_decode_allocs(),
            before,
            "CUDA decode must perform 0 GPU allocs"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_cuda_kvbits_parity_and_zero_alloc() {
        use std::sync::Arc;

        use acme_engine::kvbits::{KvBitsLayer, KvBitsWeights};

        if !has_supported_cuda() {
            return;
        }
        let path = temp_selftest_path("kvbits");
        write_selftest_gguf(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();
        let cfg = &model.cfg;
        let rank = 32usize;
        let kw = cfg.kv_width();

        // Deterministic low-rank projection matrices (orthonormal-ish scaled sin/cos).
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let mut e_k = vec![0.0f32; rank * kw];
            let mut d_k = vec![0.0f32; kw * rank];
            let mut e_v = vec![0.0f32; rank * kw];
            let mut d_v = vec![0.0f32; kw * rank];
            for r in 0..rank {
                for c in 0..kw {
                    let s = ((l * 131 + r * 37 + c * 17) as f32 * 0.13).sin() * 0.25;
                    let t = ((l * 97 + r * 29 + c * 11) as f32 * 0.17).cos() * 0.25;
                    e_k[r * kw + c] = s;
                    d_k[c * rank + r] = s;
                    e_v[r * kw + c] = t;
                    d_v[c * rank + r] = t;
                }
            }
            layers.push(KvBitsLayer {
                rank,
                kv_width: kw,
                e_k,
                d_k,
                e_v,
                d_v,
            });
        }
        let kb = Arc::new(KvBitsWeights {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rank,
            layers,
        });

        let ref_opts = SessionOptions {
            device: DeviceMode::Cpu,
            kv_type: KvType::KvBits,
            kvbits: Some(Arc::clone(&kb)),
            ..Default::default()
        };
        let cand_opts = SessionOptions {
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Cuda,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            kv_type: KvType::KvBits,
            kvbits: Some(Arc::clone(&kb)),
            ..Default::default()
        };
        let rep = run_parity_check(
            &model,
            &ParityConfig {
                prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                decode_steps: 4,
                ctx: 64,
                cos_tol: 0.98,
                abs_tol: 1.5,
                ref_opts,
                cand_opts: cand_opts.clone(),
                kvbits: Some(Arc::clone(&kb)),
            },
        )
        .unwrap();
        assert!(rep.passed, "CUDA KVBits parity failed: {rep:?}");

        let mut sess = Session::with_options(&model, 64, cand_opts).unwrap();
        let _ = sess.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        let before = sess.gpu_decode_allocs();
        for tok in [7u32, 8, 9, 10] {
            let _ = sess.step(tok).unwrap();
        }
        assert_eq!(
            sess.gpu_decode_allocs(),
            before,
            "CUDA KVBits decode must perform 0 GPU allocs"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_cuda_hd128_q4km_wmma_fa2_and_swar_parity() {
        use acme_engine::quantize::{quantize_gguf, QuantType, QuantizeOptions};
        use acme_engine::testkit::Builder;
        use acme_engine::tokenizer::bytes::byte_to_char;

        if !has_supported_cuda() {
            return;
        }

        let d = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = 128usize;
        let q_w = n_heads * hd;
        let kv_w = n_kv_heads * hd;
        let ffn = 512usize;
        let vocab = 258usize;
        let n_layers = 2usize;

        let mut tokens: Vec<String> = (0..256u32)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        tokens.push("ch".into());
        tokens.push("<|im_end|>".into());
        let mut types = vec![1i32; 256];
        types.push(1);
        types.push(3);

        let ones = |_: usize| -> f32 { 1.0 };
        let mat_fn = |cols: usize, seed: usize| {
            move |k: usize| -> f32 {
                let r = k / cols;
                let c = k % cols;
                let x = ((r * 131 + c * 17 + seed * 37) as f32) * 0.013;
                ((x.sin() * 0.55) + ((x * 0.37).cos() * 0.35) + (((r ^ c) & 7) as f32 - 3.5) * 0.03)
                    * 0.08
            }
        };

        let mut b = Builder::new()
            .kv_str("general.architecture", "minimind")
            .kv_str("general.name", "cuda-hd128-q4km-test")
            .kv_u32("minimind.block_count", n_layers as u32)
            .kv_u32("minimind.embedding_length", d as u32)
            .kv_u32("minimind.feed_forward_length", ffn as u32)
            .kv_u32("minimind.attention.head_count", n_heads as u32)
            .kv_u32("minimind.attention.head_count_kv", n_kv_heads as u32)
            .kv_u32("minimind.attention.key_length", hd as u32)
            .kv_u32("minimind.attention.value_length", hd as u32)
            .kv_f32("minimind.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("minimind.rope.freq_base", 1e6)
            .kv_u32("minimind.rope.dimension_count", hd as u32)
            .kv_u32("minimind.context_length", 128)
            .kv_u32("minimind.vocab_size", vocab as u32)
            .kv_bool("minimind.attention.qk_norm", true)
            .kv_bool("minimind.tie_word_embeddings", true)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_strs("tokenizer.ggml.tokens", tokens)
            .kv_strs("tokenizer.ggml.merges", vec!["c h".to_string()])
            .kv_i32s("tokenizer.ggml.token_type", types)
            .kv_u32("tokenizer.ggml.bos_token_id", 0)
            .kv_u32("tokenizer.ggml.eos_token_id", 257)
            .kv_str("tokenizer.chat_template", "chatml")
            .f32_tensor("token_embd.weight", vec![vocab, d], mat_fn(d, 1))
            .f32_tensor("output_norm.weight", vec![d], ones);

        for l in 0..n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let s = (l + 1) * 100;
            b = b
                .f32_tensor(&p("attn_norm.weight"), vec![d], ones)
                .f32_tensor(&p("attn_q.weight"), vec![q_w, d], mat_fn(d, s + 1))
                .f32_tensor(&p("attn_k.weight"), vec![kv_w, d], mat_fn(d, s + 2))
                .f32_tensor(&p("attn_v.weight"), vec![kv_w, d], mat_fn(d, s + 3))
                .f32_tensor(&p("attn_output.weight"), vec![d, q_w], mat_fn(q_w, s + 4))
                .f32_tensor(&p("attn_q_norm.weight"), vec![hd], ones)
                .f32_tensor(&p("attn_k_norm.weight"), vec![hd], ones)
                .f32_tensor(&p("ffn_norm.weight"), vec![d], ones)
                .f32_tensor(&p("ffn_gate.weight"), vec![ffn, d], mat_fn(d, s + 5))
                .f32_tensor(&p("ffn_up.weight"), vec![ffn, d], mat_fn(d, s + 6))
                .f32_tensor(&p("ffn_down.weight"), vec![d, ffn], mat_fn(ffn, s + 7));
        }

        let f32_path = temp_selftest_path("hd128_f32");
        let q4km_path = temp_selftest_path("hd128_q4km");
        std::fs::write(&f32_path, b.build(32)).unwrap();
        quantize_gguf(&QuantizeOptions {
            in_path: f32_path.clone(),
            out_path: q4km_path.clone(),
            target: QuantType::Q4_K_M,
            embed_type: None,
            plan_path: None,
            verify: false,
        })
        .unwrap();

        let gguf = GgufFile::open(&q4km_path).unwrap();
        let model = Model::load(&gguf).unwrap();

        let p68: Vec<u32> = (1..=68u32).map(|i| (i % 250) + 1).collect();
        let p20: Vec<u32> = (1..=20u32).map(|i| (i % 250) + 1).collect();

        for kv_type in [KvType::F16, KvType::Q8] {
            for (prompt, steps) in [(&p68, 4usize), (&p20, 2usize)] {
                let rep = run_parity_check(
                    &model,
                    &ParityConfig {
                        prompt_tokens: prompt.clone(),
                        decode_steps: steps,
                        ctx: 128,
                        cos_tol: 1e-2,
                        abs_tol: 0.5,
                        ref_opts: SessionOptions {
                            device: DeviceMode::Cpu,
                            kv_type,
                            ..Default::default()
                        },
                        cand_opts: SessionOptions {
                            device: DeviceMode::Gpu,
                            gpu_backend: GpuBackend::Cuda,
                            gpu_offload: GpuOffload::All,
                            gpu_min_prompt: 1,
                            kv_type,
                            ..Default::default()
                        },
                        kvbits: None,
                    },
                )
                .unwrap();
                assert!(
                    rep.passed,
                    "CUDA hd=128 Q4_K_M parity failed (kv={kv_type:?}, pp={}): {rep:?}",
                    prompt.len()
                );
                for ph in &rep.phases {
                    assert!(
                        ph.logits_metrics.top5_overlap >= 4,
                        "CUDA hd=128 Q4_K_M logits top5_overlap={} < 4 (kv={kv_type:?}, pp={}, phase={})",
                        ph.logits_metrics.top5_overlap,
                        prompt.len(),
                        ph.phase
                    );
                    assert!(
                        ph.logits_metrics.kl_div < 1e-2,
                        "CUDA hd=128 Q4_K_M logits kl_div={} >= 1e-2 (kv={kv_type:?}, pp={}, phase={})",
                        ph.logits_metrics.kl_div,
                        prompt.len(),
                        ph.phase
                    );
                }
            }
        }

        // Verify vectorized mmq_small_q4_k_dp4a (uint4), mmq_small_q6_k_dp4a (SWAR),
        // and batched GPU argmax on real hd=128 Q4_K_M weights (4 cloned slots, mismatched prompts).
        {
            use acme_engine::model::BatchScratch;
            use acme_engine::{batched_decode_step, batched_decode_step_argmax, ThreadPool};

            let prompts: [&[u32]; 4] = [
                &[1, 2, 3],
                &[4, 5, 6, 7, 8, 9, 10],
                &[2, 4, 6, 8, 10],
                &[3, 6, 9, 12],
            ];
            let opts = SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type: KvType::Q8,
                ..Default::default()
            };
            let s0 = Session::with_options(&model, 128, opts.clone()).unwrap();
            let s1 = Session::with_shared_slot(&s0, &model, 128, opts.clone()).unwrap();
            let s2 = Session::with_shared_slot(&s0, &model, 128, opts.clone()).unwrap();
            let s3 = Session::with_shared_slot(&s0, &model, 128, opts.clone()).unwrap();
            let mut batched = [s0, s1, s2, s3];
            let mut refs: Vec<Session<'_, '_>> = (0..4)
                .map(|_| Session::with_options(&model, 128, opts.clone()).unwrap())
                .collect();
            for i in 0..4 {
                let _ = batched[i].prefill(prompts[i]).unwrap();
                let _ = refs[i].prefill(prompts[i]).unwrap();
            }
            let allocs_before = batched[0].gpu_decode_allocs();
            let mut bs = BatchScratch::new(&model.cfg, 4);
            let pool = ThreadPool::new(2);
            for round in 0..4u32 {
                let step_toks = [1 + round, 3 + round, 5 + round, 7 + round];
                let mut s_refs: Vec<&mut Session<'_, '_>> = batched.iter_mut().collect();
                batched_decode_step(&model, &mut s_refs, &step_toks, &mut bs, &pool).unwrap();
                for i in 0..4 {
                    let exp = refs[i].step(step_toks[i]).unwrap();
                    let got = batched[i].logits();
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    let mut top_a = (0usize, f32::NEG_INFINITY);
                    let mut top_b = (0usize, f32::NEG_INFINITY);
                    for (v, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                        dot += (a as f64) * (b as f64);
                        na += (a as f64) * (a as f64);
                        nb += (b as f64) * (b as f64);
                        if a > top_a.1 {
                            top_a = (v, a);
                        }
                        if b > top_b.1 {
                            top_b = (v, b);
                        }
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    assert!(
                        cos >= 0.999 && top_a.0 == top_b.0,
                        "Q4_K_M mmq_small parity failed round={round} slot={i}: cos={cos:.6} top1={} vs {}",
                        top_a.0,
                        top_b.0
                    );
                }
            }
            for round in 0..4u32 {
                let step_toks = [2 + round, 4 + round, 6 + round, 8 + round];
                let mut got_argmax = [0u32; 4];
                let mut s_refs: Vec<&mut Session<'_, '_>> = batched.iter_mut().collect();
                let ran =
                    batched_decode_step_argmax(&model, &mut s_refs, &step_toks, &mut got_argmax)
                        .unwrap();
                assert!(ran, "Q4_K_M batched_decode_step_argmax should run on CUDA");
                for i in 0..4 {
                    let exp = refs[i].step(step_toks[i]).unwrap();
                    let mut exp_top = (0usize, f32::NEG_INFINITY);
                    for (v, &val) in exp.iter().enumerate() {
                        if val > exp_top.1 {
                            exp_top = (v, val);
                        }
                    }
                    assert_eq!(
                        got_argmax[i], exp_top.0 as u32,
                        "Q4_K_M batched argmax mismatch round={round} slot={i}"
                    );
                }
            }
            assert_eq!(
                batched[0].gpu_decode_allocs(),
                allocs_before,
                "Q4_K_M CUDA batched decode + argmax must perform 0 GPU allocs"
            );

            // Also verify single-slot B=4 prefill/verify path (exercises launch_layer mmq_small_q4_k_multi_dp4a).
            let mut v_gpu = Session::with_options(&model, 128, opts).unwrap();
            let mut v_cpu = Session::with_options(
                &model,
                128,
                SessionOptions {
                    device: DeviceMode::Cpu,
                    kv_type: KvType::Q8,
                    ..Default::default()
                },
            )
            .unwrap();
            let _ = v_gpu.prefill(&[1, 2, 3, 4]).unwrap();
            let _ = v_cpu.prefill(&[1, 2, 3, 4]).unwrap();
            let draft = [5u32, 6, 7, 8];
            let got = v_gpu.prefill(&draft).unwrap();
            let mut exp_last = &mut [0.0f32][..];
            for &tok in &draft {
                exp_last = v_cpu.step(tok).unwrap();
            }
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut top_a = (0usize, f32::NEG_INFINITY);
            let mut top_b = (0usize, f32::NEG_INFINITY);
            for (v, (&a, &b)) in got.iter().zip(exp_last.iter()).enumerate() {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
                if a > top_a.1 {
                    top_a = (v, a);
                }
                if b > top_b.1 {
                    top_b = (v, b);
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(
                cos >= 0.99 && top_a.0 == top_b.0,
                "Q4_K_M single-slot B=4 prefill parity failed: cos={cos:.6} top1={} vs {}",
                top_a.0,
                top_b.0
            );
        }

        let _ = std::fs::remove_file(&f32_path);
        let _ = std::fs::remove_file(&q4km_path);
    }

    #[test]
    fn test_cuda_batched_decode_multi_slot_parity() {
        use acme_engine::model::BatchScratch;
        use acme_engine::{batched_decode_step, batched_decode_step_argmax, ThreadPool};

        if !has_supported_cuda() {
            return;
        }
        let path = temp_selftest_path("multi_slot_batch");
        write_selftest_gguf(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();

        let prompts: [&[u32]; 4] = [
            &[1, 2, 3],
            &[4, 5, 6, 7, 8, 9, 10],
            &[2, 4, 6, 8, 10],
            &[3, 6, 9, 12],
        ];

        for kv_type in [KvType::Q8, KvType::F16] {
            let opts = SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type,
                ..Default::default()
            };

            let s0 = Session::with_options(&model, 64, opts.clone()).unwrap();
            let s1 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
            let s2 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
            let s3 = Session::with_shared_slot(&s0, &model, 64, opts.clone()).unwrap();
            // Cloning 3 extra slots must NOT re-upload model weights (only KV cache + 8B graph meta each).
            let clone_allocs = s0.gpu_decode_allocs();
            assert!(
                clone_allocs <= 24,
                "expected shared-weight cloning for 3 slots <= 24 GPU allocs, got {clone_allocs}"
            );

            let mut batched = [s0, s1, s2, s3];
            let mut refs: Vec<Session<'_, '_>> = (0..4)
                .map(|_| Session::with_options(&model, 64, opts.clone()).unwrap())
                .collect();

            for i in 0..4 {
                let _ = batched[i].prefill(prompts[i]).unwrap();
                let _ = refs[i].prefill(prompts[i]).unwrap();
            }

            let allocs_before = batched[0].gpu_decode_allocs();
            let mut bs = BatchScratch::new(&model.cfg, 4);
            let pool = ThreadPool::new(2);
            for round in 0..4u32 {
                let step_toks = [1 + round, 3 + round, 5 + round, 7 + round];
                let mut s_refs: Vec<&mut Session<'_, '_>> = batched.iter_mut().collect();
                batched_decode_step(&model, &mut s_refs, &step_toks, &mut bs, &pool).unwrap();
                for i in 0..4 {
                    let exp = refs[i].step(step_toks[i]).unwrap();
                    let got = batched[i].logits();
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    let mut max_abs = 0.0f32;
                    let mut top_a = (0usize, f32::NEG_INFINITY);
                    let mut top_b = (0usize, f32::NEG_INFINITY);
                    for (v, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                        dot += (a as f64) * (b as f64);
                        na += (a as f64) * (a as f64);
                        nb += (b as f64) * (b as f64);
                        let diff = (a - b).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                        if a > top_a.1 {
                            top_a = (v, a);
                        }
                        if b > top_b.1 {
                            top_b = (v, b);
                        }
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    assert!(
                        cos >= 0.999 && max_abs <= 5e-2 && top_a.0 == top_b.0,
                        "kv={kv_type:?} round={round} slot={i}: cos={cos:.6} max_abs={max_abs:.4} top1={} vs {}",
                        top_a.0,
                        top_b.0
                    );
                }
            }
            // Also verify greedy GPU batched argmax (B×4 B DtoH fast path) matches single-slot step.
            for round in 0..4u32 {
                let step_toks = [2 + round, 4 + round, 6 + round, 8 + round];
                let mut got_argmax = [0u32; 4];
                let mut s_refs: Vec<&mut Session<'_, '_>> = batched.iter_mut().collect();
                let ran =
                    batched_decode_step_argmax(&model, &mut s_refs, &step_toks, &mut got_argmax)
                        .unwrap();
                assert!(ran, "CUDA batched_decode_step_argmax should return true");
                for i in 0..4 {
                    let exp = refs[i].step(step_toks[i]).unwrap();
                    let mut exp_top = (0usize, f32::NEG_INFINITY);
                    for (v, &val) in exp.iter().enumerate() {
                        if val > exp_top.1 {
                            exp_top = (v, val);
                        }
                    }
                    assert_eq!(
                        got_argmax[i], exp_top.0 as u32,
                        "kv={kv_type:?} argmax round={round} slot={i}"
                    );
                }
            }
            assert_eq!(
                batched[0].gpu_decode_allocs(),
                allocs_before,
                "CUDA batched decode must perform 0 GPU allocs (kv={kv_type:?})"
            );
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_cuda_paged_attention_parity_and_batched_graphs() {
        use acme_engine::model::BatchScratch;
        use acme_engine::{batched_decode_step, warm_batched_cuda_graphs, ThreadPool};

        if !has_supported_cuda() {
            return;
        }
        let path = temp_selftest_path("paged_attn_parity");
        write_selftest_gguf(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();

        let prompt0: Vec<u32> = (1..=36).map(|i| (i % 100) + 1).collect();
        let prompt1: Vec<u32> = (1..=24).map(|i| ((i * 3) % 100) + 1).collect();
        // Shuffled non-contiguous physical blocks for 2 slots in an 8-block pool (128 tokens).
        let bt0: [u32; 3] = [5, 2, 7];
        let bt1: [u32; 2] = [4, 0];

        for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
            let opts = SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type,
                ..Default::default()
            };

            let mut p0 = Session::with_paged_pool(&model, 128, 96, opts.clone()).unwrap();
            let mut p1 = Session::with_shared_paged_slot(&p0, &model, 96, opts.clone()).unwrap();
            let mut p2 = Session::with_shared_paged_slot(&p0, &model, 96, opts.clone()).unwrap();
            assert!(p0.is_paged_kv() && p1.is_paged_kv() && p2.is_paged_kv());
            assert_eq!(p0.paged_pool_blocks(), Some(8));
            p0.set_paged_block_table(&bt0).unwrap();
            p1.set_paged_block_table(&bt1).unwrap();
            p2.set_paged_block_table(&[6]).unwrap();

            let mut r0 = Session::with_options(&model, 96, opts.clone()).unwrap();
            let mut r1 = Session::with_options(&model, 96, opts.clone()).unwrap();
            let mut r2 = Session::with_options(&model, 96, opts.clone()).unwrap();

            // Fresh 1-token paged prefill before any step() (ensures paged_slot_desc_dev is uploaded).
            let exp_p2 = r2.prefill(&[42]).unwrap().to_vec();
            let got_p2 = p2.prefill(&[42]).unwrap().to_vec();
            let max_p2 = exp_p2
                .iter()
                .zip(got_p2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_p2 <= 5e-2,
                "kv={kv_type:?} fresh 1-tok paged prefill p2 max_abs={max_p2:.4}"
            );

            // Warm Batched CUDA Graphs for paged mode.
            {
                let mut s_refs = [&mut p0, &mut p1];
                let _ = warm_batched_cuda_graphs(&mut s_refs).unwrap();
            }

            let exp_p0 = r0.prefill(&prompt0).unwrap().to_vec();
            let got_p0 = p0.prefill(&prompt0).unwrap().to_vec();
            let exp_p1 = r1.prefill(&prompt1).unwrap().to_vec();
            let got_p1 = p1.prefill(&prompt1).unwrap().to_vec();

            for (label, got, exp) in [("p0", &got_p0, &exp_p0), ("p1", &got_p1, &exp_p1)] {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut max_abs = 0.0f32;
                for (&a, &b) in got.iter().zip(exp.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                    max_abs = max_abs.max((a - b).abs());
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                assert!(
                    cos >= 0.999 && max_abs <= 5e-2,
                    "kv={kv_type:?} prefill {label}: cos={cos:.6} max_abs={max_abs:.4}"
                );
            }

            // 1-token continuation prefill at multi-block pos=36 (chunked tail batch==1).
            let exp_p0_tail = r0.prefill(&[19]).unwrap().to_vec();
            let got_p0_tail = p0.prefill(&[19]).unwrap().to_vec();
            let max_tail = exp_p0_tail
                .iter()
                .zip(got_p0_tail.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_tail <= 5e-2,
                "kv={kv_type:?} 1-tok continuation prefill p0 max_abs={max_tail:.4}"
            );

            // Single-slot paged decode check.
            let exp_s = r0.step(17).unwrap().to_vec();
            let got_s = p0.step(17).unwrap().to_vec();
            let max_s = exp_s
                .iter()
                .zip(got_s.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_s <= 5e-2,
                "kv={kv_type:?} single decode max_abs={max_s}"
            );

            // B=2 batched paged decode (with Batched CUDA Graphs).
            let mut bs = BatchScratch::new(&model.cfg, 2);
            let pool = ThreadPool::new(2);
            for round in 0..4u32 {
                let toks = [10 + round, 20 + round];
                let mut s_refs = [&mut p0, &mut p1];
                batched_decode_step(&model, &mut s_refs, &toks, &mut bs, &pool).unwrap();
                let exp0 = r0.step(toks[0]).unwrap();
                let exp1 = r1.step(toks[1]).unwrap();
                for (slot, (got, exp)) in [(p0.logits(), exp0), (p1.logits(), exp1)]
                    .into_iter()
                    .enumerate()
                {
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    let mut max_abs = 0.0f32;
                    for (&a, &b) in got.iter().zip(exp.iter()) {
                        dot += (a as f64) * (b as f64);
                        na += (a as f64) * (a as f64);
                        nb += (b as f64) * (b as f64);
                        max_abs = max_abs.max((a - b).abs());
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    assert!(
                        cos >= 0.999 && max_abs <= 5e-2,
                        "kv={kv_type:?} round={round} slot={slot}: cos={cos:.6} max_abs={max_abs:.4}"
                    );
                }
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_cuda_paged_attention_wmma_hd128_odd_batch_parity() {
        use acme_engine::model::BatchScratch;
        use acme_engine::testkit::write_selftest_gguf_sized;
        use acme_engine::{batched_decode_step, warm_batched_cuda_graphs, ThreadPool};

        if !has_supported_cuda() {
            return;
        }
        let path = temp_selftest_path("paged_attn_wmma_hd128");
        write_selftest_gguf_sized(&path, 1, 256, 256, 2, 1, 512).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let model = Model::load(&gguf).unwrap();
        assert_eq!(model.cfg.head_dim, 128);

        // Odd prompt length (35) specifically guards against conditional `__shfl_sync` warp deadlocks.
        let prompt0: Vec<u32> = (1..=35).map(|i| (i % 100) + 1).collect();
        let prompt1: Vec<u32> = (1..=24).map(|i| ((i * 3) % 100) + 1).collect();
        let bt0: [u32; 3] = [5, 2, 7];
        let bt1: [u32; 2] = [4, 0];

        for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
            let opts = SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Cuda,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                kv_type,
                ..Default::default()
            };

            let mut p0 = Session::with_paged_pool(&model, 128, 96, opts.clone()).unwrap();
            let mut p1 = Session::with_shared_paged_slot(&p0, &model, 96, opts.clone()).unwrap();
            let mut p2 = Session::with_shared_paged_slot(&p0, &model, 96, opts.clone()).unwrap();
            p0.set_paged_block_table(&bt0).unwrap();
            p1.set_paged_block_table(&bt1).unwrap();
            p2.set_paged_block_table(&[6]).unwrap();

            let mut r0 = Session::with_options(&model, 96, opts.clone()).unwrap();
            let mut r1 = Session::with_options(&model, 96, opts.clone()).unwrap();
            let mut r2 = Session::with_options(&model, 96, opts.clone()).unwrap();

            // Fresh 1-token paged prefill before any step().
            let exp_p2 = r2.prefill(&[42]).unwrap().to_vec();
            let got_p2 = p2.prefill(&[42]).unwrap().to_vec();
            let max_p2 = exp_p2
                .iter()
                .zip(got_p2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_p2 <= 5e-2,
                "hd=128 kv={kv_type:?} fresh 1-tok prefill p2 max_abs={max_p2:.4}"
            );

            {
                let mut s_refs = [&mut p0, &mut p1];
                let _ = warm_batched_cuda_graphs(&mut s_refs).unwrap();
            }

            let exp_p0 = r0.prefill(&prompt0).unwrap().to_vec();
            let got_p0 = p0.prefill(&prompt0).unwrap().to_vec();
            let exp_p1 = r1.prefill(&prompt1).unwrap().to_vec();
            let got_p1 = p1.prefill(&prompt1).unwrap().to_vec();

            for (label, got, exp) in [("p0_odd35", &got_p0, &exp_p0), ("p1_24", &got_p1, &exp_p1)] {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut max_abs = 0.0f32;
                for (&a, &b) in got.iter().zip(exp.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                    max_abs = max_abs.max((a - b).abs());
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                assert!(
                    cos >= 0.999 && max_abs <= 5e-2,
                    "hd=128 kv={kv_type:?} prefill {label}: cos={cos:.6} max_abs={max_abs:.4}"
                );
            }

            // 1-token continuation at multi-block pos=35 (chunked tail batch==1).
            let exp_tail = r0.prefill(&[19]).unwrap().to_vec();
            let got_tail = p0.prefill(&[19]).unwrap().to_vec();
            let max_tail = exp_tail
                .iter()
                .zip(got_tail.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_tail <= 5e-2,
                "hd=128 kv={kv_type:?} 1-tok continuation max_abs={max_tail:.4}"
            );

            // Single-slot decode.
            let exp_s = r0.step(17).unwrap().to_vec();
            let got_s = p0.step(17).unwrap().to_vec();
            let max_s = exp_s
                .iter()
                .zip(got_s.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_s <= 5e-2,
                "hd=128 kv={kv_type:?} single decode max_abs={max_s:.4}"
            );

            // B=2 batched paged decode with Batched CUDA Graphs.
            let mut bs = BatchScratch::new(&model.cfg, 2);
            let pool = ThreadPool::new(2);
            for round in 0..4u32 {
                let toks = [10 + round, 20 + round];
                let mut s_refs = [&mut p0, &mut p1];
                batched_decode_step(&model, &mut s_refs, &toks, &mut bs, &pool).unwrap();
                let exp0 = r0.step(toks[0]).unwrap();
                let exp1 = r1.step(toks[1]).unwrap();
                for (slot, (got, exp)) in [(p0.logits(), exp0), (p1.logits(), exp1)]
                    .into_iter()
                    .enumerate()
                {
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    let mut max_abs = 0.0f32;
                    for (&a, &b) in got.iter().zip(exp.iter()) {
                        dot += (a as f64) * (b as f64);
                        na += (a as f64) * (a as f64);
                        nb += (b as f64) * (b as f64);
                        max_abs = max_abs.max((a - b).abs());
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    assert!(
                        cos >= 0.999 && max_abs <= 5e-2,
                        "hd=128 kv={kv_type:?} round={round} slot={slot}: cos={cos:.6} max_abs={max_abs:.4}"
                    );
                }
            }
        }

        let _ = std::fs::remove_file(&path);
    }
}
