//! Kiểm thử NumericBridge Per-Layer Cross-Backend Parity & Auto-Bisect (`arXiv:2612.41334`).

use acme_engine::gguf::GgufFile;
use acme_engine::json::parse_json;
use acme_engine::kv_cache::KvType;
use acme_engine::ops::KernelKind;
use acme_engine::parity::{
    compare_traces, run_parity_check, DivergenceCategory, ForwardTrace, LayerTrace, ParityConfig,
};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::{DeviceMode, Model, SessionOptions};

fn make_clean_trace(backend: &str) -> ForwardTrace {
    ForwardTrace {
        embed: vec![1.0, -0.5, 0.25, 0.75],
        layers: vec![
            LayerTrace {
                layer: 0,
                post_attn: vec![0.2, 0.4, -0.6, 0.8],
                post_ffn: vec![1.2, -0.4, 0.3, -0.9],
            },
            LayerTrace {
                layer: 1,
                post_attn: vec![0.5, -0.5, 1.0, -1.0],
                post_ffn: vec![-0.3, 0.7, 0.9, -0.2],
            },
            LayerTrace {
                layer: 2,
                post_attn: vec![0.8, 0.1, -0.4, 0.6],
                post_ffn: vec![1.0, 2.0, -1.0, -2.0],
            },
        ],
        logits: vec![1.5, -0.5, 2.2, 0.1, -1.0, 0.4],
        backend_label: backend.to_string(),
    }
}

#[test]
fn test_auto_bisect_pinpoints_fault_categories() {
    let base = make_clean_trace("cpu-scalar");

    // 1) Layout/indexing bug ở L1.post_attn (đảo vị trí -> cosine tụt thấp)
    let mut layout_bug = base.clone();
    layout_bug.layers[1].post_attn = vec![-1.0, 1.0, -0.5, 0.5];
    let r_layout = compare_traces("prefill", &base, &layout_bug, 1e-3, 5e-2);
    assert!(!r_layout.passed);
    assert_eq!(
        r_layout.first_divergent_stage.as_deref(),
        Some("L1.post_attn")
    );
    assert_eq!(
        r_layout.first_divergent_category,
        DivergenceCategory::LayoutOrIndexing
    );

    // 2) Scale/norm mismatch ở L2.post_ffn (nhân 1.25 -> cosine == 1.0, rel_l2 == 0.25)
    let mut scale_bug = base.clone();
    for v in &mut scale_bug.layers[2].post_ffn {
        *v *= 1.25;
    }
    let r_scale = compare_traces("decode_step_0", &base, &scale_bug, 1e-3, 5e-2);
    assert!(!r_scale.passed);
    assert_eq!(
        r_scale.first_divergent_stage.as_deref(),
        Some("L2.post_ffn")
    );
    assert_eq!(
        r_scale.first_divergent_category,
        DivergenceCategory::NormOrScaleMismatch
    );

    // 3) NaN/Inf ở L0.post_ffn
    let mut nan_bug = base.clone();
    nan_bug.layers[0].post_ffn[2] = f32::NAN;
    let r_nan = compare_traces("prefill", &base, &nan_bug, 1e-3, 5e-2);
    assert!(!r_nan.passed);
    assert_eq!(r_nan.first_divergent_stage.as_deref(), Some("L0.post_ffn"));
    assert_eq!(r_nan.first_divergent_category, DivergenceCategory::NanOrInf);

    // 4) Quant/rounding drift nhỏ vượt abs_tol ở L0.post_attn
    let mut drift_bug = base.clone();
    drift_bug.layers[0].post_attn[0] += 0.08;
    let r_drift = compare_traces("prefill", &base, &drift_bug, 1e-3, 5e-2);
    assert!(!r_drift.passed);
    assert_eq!(
        r_drift.first_divergent_stage.as_deref(),
        Some("L0.post_attn")
    );
    assert_eq!(
        r_drift.first_divergent_category,
        DivergenceCategory::QuantOrRoundingDrift
    );

    // 5) JSON roundtrip qua parser tự viết của repo
    let report = acme_engine::parity::ParityReport {
        model_summary: "synthetic".into(),
        ref_backend: "cpu-scalar".into(),
        cand_backend: "vulkan".into(),
        kv_type: "f32".into(),
        cos_tol: 1e-3,
        abs_tol: 5e-2,
        passed: false,
        phases: vec![r_layout, r_scale, r_nan, r_drift],
    };
    let raw = report.to_json_string();
    let parsed = parse_json(&raw).expect("JSON parity report phải hợp lệ");
    assert_eq!(parsed.get_str("ref_backend"), Some("cpu-scalar"));
    assert_eq!(
        parsed
            .get("phases")
            .and_then(|v| v.as_array())
            .map(|a| a.len()),
        Some(4)
    );
}

#[test]
fn test_cpu_scalar_vs_simd_per_layer_parity() {
    let tmp = std::env::temp_dir().join(format!("mm_v84_parity_cpu_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let model = Model::load(&gf).unwrap();

    let report = run_parity_check(
        &model,
        &ParityConfig {
            ctx: 64,
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            decode_steps: 2,
            cos_tol: 1e-5,
            abs_tol: 1e-3,
            ref_opts: SessionOptions {
                threads: Some(1),
                kernel: KernelKind::Scalar,
                kv_type: KvType::F32,
                no_repack: true,
                device: DeviceMode::Cpu,
                ..Default::default()
            },
            cand_opts: SessionOptions {
                threads: Some(4),
                kernel: KernelKind::Auto,
                kv_type: KvType::F32,
                device: DeviceMode::Cpu,
                ..Default::default()
            },
            kvbits: None,
        },
    )
    .unwrap();

    let _ = std::fs::remove_file(&tmp);
    assert!(
        report.passed,
        "CPU scalar vs SIMD lệch:\n{}",
        report.format_table()
    );
    for ph in &report.phases {
        assert!(ph.logits_metrics.top1_match, "top1 mismatch ở {}", ph.phase);
    }
}

#[cfg(feature = "gpu-vulkan")]
#[test]
fn test_vk_per_layer_parity_selftest_and_real_models() {
    use acme_engine::gpu_config::{GpuBackend, GpuOffload};
    use std::path::PathBuf;

    let require_vk = std::env::var("MM_REQUIRE_VULKAN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if acme_engine::gpu_vk::VkContext::new(None).is_err() {
        if require_vk {
            panic!("MM_REQUIRE_VULKAN=1 nhưng không mở được thiết bị Vulkan");
        }
        eprintln!("[skip parity_bridge] không có Vulkan 1.3");
        return;
    }

    // 1) Selftest F32: kiểm tra từng slot (embed, L*.post_attn, L*.post_ffn, logits)
    let tmp = std::env::temp_dir().join(format!("mm_v84_parity_vk_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let model = Model::load(&gf).unwrap();
    let rep = run_parity_check(
        &model,
        &ParityConfig {
            ctx: 64,
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            decode_steps: 2,
            cos_tol: 1e-4,
            abs_tol: 5e-3,
            ref_opts: SessionOptions {
                threads: Some(1),
                kernel: KernelKind::Scalar,
                kv_type: KvType::F32,
                no_repack: true,
                device: DeviceMode::Cpu,
                ..Default::default()
            },
            cand_opts: SessionOptions {
                kv_type: KvType::F32,
                device: DeviceMode::Gpu,
                gpu_backend: GpuBackend::Vulkan,
                gpu_offload: GpuOffload::All,
                gpu_min_prompt: 1,
                ..Default::default()
            },
            kvbits: None,
        },
    )
    .unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        rep.passed,
        "Vulkan selftest F32 lệch:\n{}",
        rep.format_table()
    );

    // 2) Model thật nếu có trong ../models/
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("models");
    for (name, kv_ty, cos_tol, abs_tol, logits_abs_tol, kl_tol) in [
        (
            "minimind-3-q4_k_m.gguf",
            KvType::F16,
            1e-2,
            1.5f32,
            1.5f32,
            0.05f64,
        ),
        (
            "minimind-3-q4_k_m.gguf",
            KvType::Q8,
            1e-2,
            1.5f32,
            1.5f32,
            0.05f64,
        ),
        // Qwen3-0.6B có kênh outlier biên độ lớn ở residual L21..L27 trước output_norm;
        // riêng kv=q8 (Q8_G G=32) trên L0 còn khuếch đại nhiễu lượng tử tới 1-cos ~1.5e-2 ngay trên CPU.
        (
            "qwen3-0.6b-q4_k_m.gguf",
            KvType::F16,
            1e-2,
            12.0f32,
            2.5f32,
            0.05f64,
        ),
        (
            "qwen3-0.6b-q4_k_m.gguf",
            KvType::Q8,
            8e-2,
            18.0f32,
            5.0f32,
            0.25f64,
        ),
    ] {
        let p = models_dir.join(name);
        if !p.exists() {
            continue;
        }
        let g = GgufFile::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let r = run_parity_check(
            &m,
            &ParityConfig {
                ctx: 64,
                prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                decode_steps: 2,
                cos_tol,
                abs_tol,
                ref_opts: SessionOptions {
                    threads: Some(4),
                    kernel: KernelKind::Auto,
                    kv_type: kv_ty,
                    device: DeviceMode::Cpu,
                    ..Default::default()
                },
                cand_opts: SessionOptions {
                    kv_type: kv_ty,
                    device: DeviceMode::Gpu,
                    gpu_backend: GpuBackend::Vulkan,
                    gpu_offload: GpuOffload::All,
                    gpu_min_prompt: 1,
                    ..Default::default()
                },
                kvbits: None,
            },
        )
        .unwrap();
        let mut worst_1mcos = 0.0f64;
        let mut worst_abs = 0.0f32;
        let mut worst_stage = String::new();
        for ph in &r.phases {
            for sd in &ph.stages {
                let omc = (1.0 - sd.metrics.cosine_sim).max(0.0);
                if omc > worst_1mcos {
                    worst_1mcos = omc;
                    worst_abs = sd.metrics.max_abs_err;
                    worst_stage = format!("{}/{}", ph.phase, sd.stage);
                }
            }
        }
        let pre_lm = &r.phases[0].logits_metrics;
        eprintln!(
            "[PARITY] {name} kv={} | worst={worst_stage} 1-cos={worst_1mcos:.2e} max_abs={worst_abs:.3e} | prefill top1={} top5={}/5 kl={:.3e} | {}",
            kv_ty.name(),
            pre_lm.top1_match,
            pre_lm.top5_overlap,
            pre_lm.kl_div,
            if r.passed { "PASS" } else { "FAIL" }
        );
        assert!(
            r.passed,
            "parity lệch trên {name} kv={}:\n{}",
            kv_ty.name(),
            r.format_table()
        );
        for ph in &r.phases {
            let logits_stage = ph.stages.last().unwrap();
            assert!(
                logits_stage.metrics.max_abs_err <= logits_abs_tol,
                "{name} kv={} {} logits max_abs={} > {logits_abs_tol}",
                kv_ty.name(),
                ph.phase,
                logits_stage.metrics.max_abs_err
            );
            assert!(
                ph.logits_metrics.top5_overlap >= 3,
                "{name} kv={} {} top5_overlap={} < 3",
                kv_ty.name(),
                ph.phase,
                ph.logits_metrics.top5_overlap
            );
            assert!(
                ph.logits_metrics.kl_div <= kl_tol,
                "{name} kv={} {} kl_div={} > {kl_tol}",
                kv_ty.name(),
                ph.phase,
                ph.logits_metrics.kl_div
            );
        }
    }
}
