//! Kiểm thử tích hợp Pha 1 ILP Quantization (`docs/B-ilp-quant-spec.md`).

use std::path::PathBuf;

use acme_engine::gguf::GgmlType;
use acme_engine::gpu_config::{DeviceMode, GpuBackend};
use acme_engine::json::parse_json;
use acme_engine::model::repack::RepackWidth;
use acme_engine::ops::KernelKind;
use acme_engine::profile_kernels::{
    cpu_repack_bytes, disk_bytes, profile_kernels, vk_vram_bytes, ProfileKernelsConfig,
};
use acme_engine::quantize::{load_quant_plan, quantize_gguf, QuantType, QuantizeOptions};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::{GgufFile, Model, Session, SessionOptions};

fn temp_file(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mm_ilp_{tag}_{}.{ext}", std::process::id()))
}

#[test]
fn test_load_quant_plan_wrapped_flat_and_errors() {
    let p_wrapped = temp_file("wrapped", "json");
    std::fs::write(
        &p_wrapped,
        r#"{"schema_version":1,"metadata":{"note":"ok"},"tensors":{"blk.0.attn_q.weight":"q6_k","blk.0.attn_v.weight":"Q8_0"}}"#,
    )
    .unwrap();
    let m1 = load_quant_plan(&p_wrapped).unwrap();
    assert_eq!(m1.get("blk.0.attn_q.weight"), Some(&GgmlType::Q6_K));
    assert_eq!(m1.get("blk.0.attn_v.weight"), Some(&GgmlType::Q8_0));
    std::fs::remove_file(&p_wrapped).ok();

    let p_flat = temp_file("flat", "json");
    std::fs::write(
        &p_flat,
        r#"{"blk.0.ffn_down.weight":"q4_0","token_embd.weight":"f16"}"#,
    )
    .unwrap();
    let m2 = load_quant_plan(&p_flat).unwrap();
    assert_eq!(m2.get("blk.0.ffn_down.weight"), Some(&GgmlType::Q4_0));
    assert_eq!(m2.get("token_embd.weight"), Some(&GgmlType::F16));
    std::fs::remove_file(&p_flat).ok();

    let p_bad = temp_file("bad", "json");
    std::fs::write(&p_bad, r#"{"blk.0.attn_q.weight":"iq9_z"}"#).unwrap();
    assert!(load_quant_plan(&p_bad).is_err());
    std::fs::remove_file(&p_bad).ok();

    let p_empty = temp_file("empty", "json");
    std::fs::write(&p_empty, r#"{"schema_version":1,"tensors":{}}"#).unwrap();
    assert!(load_quant_plan(&p_empty).is_err());
    std::fs::remove_file(&p_empty).ok();
}

#[test]
fn test_quantize_with_plan_and_forward_pass() {
    let src = temp_file("src", "gguf");
    let dst = temp_file("dst", "gguf");
    let plan = temp_file("plan", "json");
    write_selftest_gguf(&src).unwrap();

    // selftest dùng d_model=32 (% 256 != 0), nên kế hoạch q6_k/q4_k phải fallback về q8_0/q4_0.
    std::fs::write(
        &plan,
        r#"{
  "schema_version": 1,
  "tensors": {
    "token_embd.weight": "q8_0",
    "blk.0.attn_norm.weight": "q4_0",
    "blk.0.attn_q.weight": "q8_0",
    "blk.0.attn_k.weight": "q8_0",
    "blk.0.attn_v.weight": "q8_0",
    "blk.0.attn_output.weight": "q6_k",
    "blk.0.ffn_gate.weight": "q4_k",
    "blk.0.ffn_up.weight": "q4_k",
    "blk.0.ffn_down.weight": "q4_0",
    "does.not.exist": "q6_k"
  }
}"#,
    )
    .unwrap();

    let stats = quantize_gguf(&QuantizeOptions {
        in_path: src.clone(),
        out_path: dst.clone(),
        target: QuantType::Q4_K_M,
        embed_type: None,
        plan_path: Some(plan.clone()),
        verify: true,
    })
    .unwrap();
    assert!(stats.verify.is_some());
    assert!(
        stats.fallback_tensors >= 3,
        "phải fallback các tensor q6_k/q4_k khi d_model=32"
    );
    assert!(
        stats
            .warnings
            .iter()
            .any(|w| w.contains("attn_norm") && w.contains("f32")),
        "phải cảnh báo norm giữ ở f32: {:?}",
        stats.warnings
    );
    assert!(
        stats.warnings.iter().any(|w| w.contains("does.not.exist")),
        "phải cảnh báo tensor lạ trong plan: {:?}",
        stats.warnings
    );

    let g = GgufFile::open(&dst).unwrap();
    assert_eq!(
        g.tensor("blk.0.attn_norm.weight").unwrap().ty,
        GgmlType::F32
    );
    assert_eq!(g.tensor("token_embd.weight").unwrap().ty, GgmlType::Q8_0);
    assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().ty, GgmlType::Q8_0);
    assert_eq!(
        g.tensor("blk.0.attn_output.weight").unwrap().ty,
        GgmlType::Q8_0
    );
    assert_eq!(
        g.tensor("blk.0.ffn_gate.weight").unwrap().ty,
        GgmlType::Q4_0
    );
    assert_eq!(
        g.tensor("blk.0.ffn_down.weight").unwrap().ty,
        GgmlType::Q4_0
    );

    let model = Model::load(&g).unwrap();
    let mut sess = Session::with_options(
        &model,
        32,
        SessionOptions {
            threads: Some(2),
            ..SessionOptions::default()
        },
    )
    .unwrap();
    let logits = sess.step(1).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));

    std::fs::remove_file(&src).ok();
    std::fs::remove_file(&dst).ok();
    std::fs::remove_file(&plan).ok();
}

#[test]
fn test_storage_metrics_and_profile_kernels_cpu() {
    // Kiểm chứng Q4_0 tăng từ 4.50 bpe (disk) lên 5.00 bpe (CPU repack W4) và 4.50 bpe (Vulkan group8).
    let (rows, cols) = (256usize, 256usize);
    assert_eq!(disk_bytes(GgmlType::Q4_0, rows, cols), Some(256 * 8 * 18));
    assert_eq!(
        cpu_repack_bytes(GgmlType::Q4_0, rows, cols, RepackWidth::W4),
        Some(64 * 8 * 80)
    );
    assert_eq!(vk_vram_bytes(GgmlType::Q4_0, rows, cols), Some(256 * 144));
    assert_eq!(vk_vram_bytes(GgmlType::Q8_0, rows, cols), Some(256 * 272));

    let src = temp_file("prof_cpu", "gguf");
    write_selftest_gguf(&src).unwrap();
    let report = profile_kernels(&ProfileKernelsConfig {
        model_path: src.clone(),
        device: DeviceMode::Cpu,
        gpu_backend: GpuBackend::Auto,
        gpu_adapter: None,
        threads: Some(2),
        kernel: KernelKind::Auto,
        repack_width: RepackWidth::W4,
        iters: 4,
        warmup: 2,
        include_f16: None,
    })
    .unwrap();
    assert_eq!(report.backend, "cpu");
    assert!(report.include_f16);
    assert!(report.groups.contains_key("qkv_fused"));
    assert!(report.groups.contains_key("ffn_gate_up_fused"));
    assert!(report.groups.contains_key("lm_head"));
    for g in report.groups.values() {
        for m in g.formats.values() {
            assert!(m.latency_us > 0.0 && m.latency_us.is_finite());
            assert!(m.disk_bytes > 0 && m.cpu_repack_bytes > 0 && m.vk_vram_bytes > 0);
        }
    }
    let json = report.to_json_string();
    let parsed = parse_json(&json).unwrap();
    assert_eq!(parsed.get_usize("schema_version"), Some(1));
    assert!(parsed.get("groups").and_then(|v| v.as_object()).is_some());
    assert!(parsed.get("tensors").and_then(|v| v.as_array()).is_some());

    std::fs::remove_file(&src).ok();
}

#[cfg(feature = "gpu-vulkan")]
#[test]
fn test_profile_kernels_vulkan_excludes_f16_by_default() {
    use acme_engine::gpu_vk::buffer::vk_row_byte_strides;
    use acme_engine::gpu_vk::VkContext;

    let req = std::env::var("MM_REQUIRE_VULKAN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if VkContext::new(None).is_err() {
        if req {
            panic!("MM_REQUIRE_VULKAN=1 nhưng không mở được VkContext");
        }
        return;
    }

    let src = temp_file("prof_vk", "gguf");
    write_selftest_gguf(&src).unwrap();
    let report = profile_kernels(&ProfileKernelsConfig {
        model_path: src.clone(),
        device: DeviceMode::Gpu,
        gpu_backend: GpuBackend::Vulkan,
        gpu_adapter: None,
        threads: Some(2),
        kernel: KernelKind::Auto,
        repack_width: RepackWidth::W4,
        iters: 4,
        warmup: 2,
        include_f16: None,
    })
    .unwrap();
    assert_eq!(report.backend, "vulkan");
    assert!(!report.include_f16);
    for g in report.groups.values() {
        assert!(!g.formats.contains_key("f16"));
        for (fname, m) in &g.formats {
            assert!(m.latency_us > 0.0 && m.latency_us.is_finite());
            let ty = acme_engine::quantize::parse_ggml_type_name(fname).unwrap();
            let (_, expected_row) = vk_row_byte_strides(ty, g.cols).unwrap();
            assert_eq!(m.vk_vram_bytes, (expected_row * g.rows) as u64);
        }
    }
    for t in &report.tensors {
        assert!(!t.eligible.iter().any(|f| f == "f16"));
    }

    std::fs::remove_file(&src).ok();
}

#[test]
fn test_q5_0_and_iq4_nl_plan_storage_and_ppl_cli() {
    // Kiểm chứng layout bộ nhớ Q5_0 (5.50 bpe disk, 6.00 bpe W4 repack, 5.50 bpe Vulkan group8)
    // và IQ4_NL (4.50 bpe disk, 5.00 bpe W4 repack, 4.50 bpe Vulkan group8).
    let (rows, cols) = (256usize, 256usize);
    assert_eq!(disk_bytes(GgmlType::Q5_0, rows, cols), Some(256 * 8 * 22));
    assert_eq!(
        cpu_repack_bytes(GgmlType::Q5_0, rows, cols, RepackWidth::W4),
        Some(64 * 8 * 96)
    );
    assert_eq!(vk_vram_bytes(GgmlType::Q5_0, rows, cols), Some(256 * 176));
    assert_eq!(disk_bytes(GgmlType::Iq4Nl, rows, cols), Some(256 * 8 * 18));
    assert_eq!(
        cpu_repack_bytes(GgmlType::Iq4Nl, rows, cols, RepackWidth::W4),
        Some(64 * 8 * 80)
    );
    assert_eq!(vk_vram_bytes(GgmlType::Iq4Nl, rows, cols), Some(256 * 144));

    let src = temp_file("p2_src", "gguf");
    let dst = temp_file("p2_dst", "gguf");
    let plan = temp_file("p2_plan", "json");
    let ppl_json = temp_file("p2_ppl", "json");
    write_selftest_gguf(&src).unwrap();

    std::fs::write(
        &plan,
        r#"{
  "schema_version": 1,
  "tensors": {
    "token_embd.weight": "q5_0",
    "blk.0.attn_q.weight": "q5_0",
    "blk.0.attn_k.weight": "q5_0",
    "blk.0.attn_v.weight": "q5_0",
    "blk.0.attn_output.weight": "iq4_nl",
    "blk.0.ffn_gate.weight": "iq4_nl",
    "blk.0.ffn_up.weight": "iq4_nl",
    "blk.0.ffn_down.weight": "q5_0"
  }
}"#,
    )
    .unwrap();

    let stats = quantize_gguf(&QuantizeOptions {
        in_path: src.clone(),
        out_path: dst.clone(),
        target: QuantType::Q4_K_M,
        embed_type: None,
        plan_path: Some(plan.clone()),
        verify: true,
    })
    .unwrap();
    assert!(stats.verify.is_some());

    let g = GgufFile::open(&dst).unwrap();
    assert_eq!(g.tensor("token_embd.weight").unwrap().ty, GgmlType::Q5_0);
    assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().ty, GgmlType::Q5_0);
    assert_eq!(
        g.tensor("blk.0.attn_output.weight").unwrap().ty,
        GgmlType::Iq4Nl
    );
    assert_eq!(
        g.tensor("blk.0.ffn_gate.weight").unwrap().ty,
        GgmlType::Iq4Nl
    );

    let exe = env!("CARGO_BIN_EXE_acme-engine");
    let out = std::process::Command::new(exe)
        .args([
            "ppl",
            "--model",
            dst.to_str().unwrap(),
            "--text",
            "hello world from phase 2 ilp quantization test",
            "--max-tokens",
            "16",
            "--threads",
            "2",
            "--json-out",
            ppl_json.to_str().unwrap(),
        ])
        .output()
        .expect("chạy `engine ppl` thất bại");
    assert!(
        out.status.success(),
        "`engine ppl` thất bại: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw_json = std::fs::read_to_string(&ppl_json).unwrap();
    let parsed = parse_json(&raw_json).unwrap();
    let ppl = parsed.get("ppl").and_then(|v| v.as_f64()).unwrap();
    assert!(ppl.is_finite() && ppl > 0.0, "ppl không hợp lệ: {ppl}");

    for p in [&src, &dst, &plan, &ppl_json] {
        std::fs::remove_file(p).ok();
    }
}
