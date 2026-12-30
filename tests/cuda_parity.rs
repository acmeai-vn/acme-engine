//! Tests for Native CUDA (`gpu-cuda`, `sm_75+`) build spec, backend dispatch,
//! zero-proc-macro guarantee, and hardware parity when an NVIDIA GPU is present.

use acme_engine::cuda_build_spec::{
    parse_nvcc_list_gpu_code, resolve_cuda_arch_flags, EXPECTED_KERNEL_STEMS, MIN_SUPPORTED_SM,
};
use acme_engine::gpu_backend::{check_backend_compile_support, row_major_gemm_to_col_major};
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
}
