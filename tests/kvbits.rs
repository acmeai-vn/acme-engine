//! Kiểm thử tích hợp cho `KVBits` (`MMKV` v1):
//! 1. Dung lượng `KvCache::bytes()` nén đúng công thức (`2.016 B/token` trên `Qwen3-0.6B r=64`).
//! 2. Parity CPU `prefill` vs `decode` từng token.
//! 3. Parity CPU vs Native Vulkan trên model `selftest` (với `#[cfg(feature = "gpu-vulkan")]`).
//! 4. Từ chối sạch sidecar hỏng (magic sai, rank sai, thiếu `--kvbits`).

use std::path::PathBuf;

use acme_engine::gguf::GgufFile;
use acme_engine::kv_cache::{KvCache, KvMode, KvType};
use acme_engine::kvbits::{KvBitsWeights, MMKV_DTYPE_F16, MMKV_MAGIC, MMKV_VERSION};
use acme_engine::model::{Model, Session, SessionOptions};
use acme_engine::testkit::Builder;
use half::f16;

fn make_selftest_kvbits_model(path: &PathBuf) {
    // Model 2 layer, d=64, H=2, Hkv=2, D=32 (kv_width=64, chia hết cho 32)
    let d = 64usize;
    let h = 2usize;
    let hkv = 2usize;
    let hd = 32usize;
    let ff = 128usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let ttypes: Vec<i32> = vec![1; vocab];

    let mut b = Builder::new()
        .kv_str("general.architecture", "llama")
        .kv_str("general.name", "kvbits_test")
        .kv_u32("llama.block_count", n_layers as u32)
        .kv_u32("llama.context_length", 128)
        .kv_u32("llama.embedding_length", d as u32)
        .kv_u32("llama.feed_forward_length", ff as u32)
        .kv_u32("llama.attention.head_count", h as u32)
        .kv_u32("llama.attention.head_count_kv", hkv as u32)
        .kv_u32("llama.attention.key_length", hd as u32)
        .kv_u32("llama.rope.dimension_count", hd as u32)
        .kv_f32("llama.rope.freq_base", 10000.0)
        .kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .kv_u32("llama.vocab_size", vocab as u32)
        .kv_strs("tokenizer.ggml.tokens", tokens)
        .kv_i32s("tokenizer.ggml.token_type", ttypes)
        .kv_u32("tokenizer.ggml.bos_token_id", 0)
        .kv_u32("tokenizer.ggml.eos_token_id", 1)
        .f32_tensor("token_embd.weight", vec![vocab, d], |i| {
            ((i as f32) * 0.13).sin() * 0.25
        })
        .f32_tensor("output_norm.weight", vec![d], |_| 1.0)
        .f32_tensor("output.weight", vec![vocab, d], |i| {
            ((i as f32) * 0.07).cos() * 0.2
        });

    for l in 0..n_layers {
        let s = (l + 1) as f32 * 0.05;
        b = b
            .f32_tensor(&format!("blk.{l}.attn_norm.weight"), vec![d], |_| 1.0)
            .f32_tensor(&format!("blk.{l}.attn_q.weight"), vec![h * hd, d], |i| {
                ((i as f32) * 0.11 + s).sin() * 0.15
            })
            .f32_tensor(&format!("blk.{l}.attn_k.weight"), vec![hkv * hd, d], |i| {
                ((i as f32) * 0.17 + s).cos() * 0.15
            })
            .f32_tensor(&format!("blk.{l}.attn_v.weight"), vec![hkv * hd, d], |i| {
                ((i as f32) * 0.23 + s).sin() * 0.15
            })
            .f32_tensor(
                &format!("blk.{l}.attn_output.weight"),
                vec![d, h * hd],
                |i| ((i as f32) * 0.19 + s).cos() * 0.12,
            )
            .f32_tensor(&format!("blk.{l}.ffn_norm.weight"), vec![d], |_| 1.0)
            .f32_tensor(&format!("blk.{l}.ffn_gate.weight"), vec![ff, d], |i| {
                ((i as f32) * 0.09 + s).sin() * 0.1
            })
            .f32_tensor(&format!("blk.{l}.ffn_up.weight"), vec![ff, d], |i| {
                ((i as f32) * 0.13 + s).cos() * 0.1
            })
            .f32_tensor(&format!("blk.{l}.ffn_down.weight"), vec![d, ff], |i| {
                ((i as f32) * 0.15 + s).sin() * 0.08
            });
    }
    std::fs::write(path, b.build(32)).unwrap();
}

fn make_mmkv_bytes(n_layers: u32, n_kv_heads: u32, head_dim: u32, rank: u32) -> Vec<u8> {
    let kv_width = (n_kv_heads * head_dim) as usize;
    let r = rank as usize;
    let mut out = Vec::new();
    out.extend_from_slice(&MMKV_MAGIC);
    for v in [
        MMKV_VERSION,
        n_layers,
        n_kv_heads,
        head_dim,
        rank,
        MMKV_DTYPE_F16,
        0u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let scale = 1.0f32 / (kv_width as f32).sqrt();
    for l in 0..n_layers {
        let seed = (l + 1) as f32 * 0.37;
        // E_k, D_k, E_v, D_v
        for m in 0..4usize {
            let phase = seed + (m as f32) * 0.71;
            let n_elems = r * kv_width;
            for i in 0..n_elems {
                let val = ((i as f32) * 0.29 + phase).sin() * scale;
                out.extend_from_slice(&f16::from_f32(val).to_bits().to_le_bytes());
            }
        }
    }
    out
}

#[test]
fn test_kvbits_memory_compression_and_validation() {
    // Qwen3-0.6B: L=28, Hkv=8, D=128 -> F16 KV = 114,688 B/token; KVBits r=64 = 2,016 B/token (< 2 KB, 56.9x)
    assert_eq!(KvBitsWeights::bytes_per_token(28, 64), 2016);
    assert_eq!(KvBitsWeights::bytes_per_token(28, 128), 4032);

    let dir = std::env::temp_dir();
    let gguf = dir.join(format!("mmq_kvb_val_{}.gguf", std::process::id()));
    make_selftest_kvbits_model(&gguf);
    let file = GgufFile::open(&gguf).unwrap();
    let model = Model::load(&file).unwrap();

    // Reject missing sidecar when KvType::KvBits requested directly
    assert!(KvCache::with_options(&model.cfg, 64, KvType::KvBits, KvMode::Strict, false).is_err());

    // Reject shift mode with KVBits
    assert!(
        KvCache::with_kvbits(&model.cfg, 64, 32, KvMode::Shift { sink_tokens: 4 }, false).is_err()
    );

    // Reject bad magic
    let mut bad = make_mmkv_bytes(2, 2, 32, 32);
    bad[0] = b'X';
    assert!(KvBitsWeights::from_bytes(&bad, &model.cfg, "bad_magic").is_err());

    // Reject wrong rank
    let bad_rank = make_mmkv_bytes(2, 2, 32, 48);
    assert!(KvBitsWeights::from_bytes(&bad_rank, &model.cfg, "bad_rank").is_err());

    // Reject wrong layer count
    let bad_layers = make_mmkv_bytes(3, 2, 32, 32);
    assert!(KvBitsWeights::from_bytes(&bad_layers, &model.cfg, "bad_layers").is_err());

    // Verify compression ratio on selftest model (F16: 2*2*64*2 = 512 B/tok vs KVBits r=32: 2*2*(16+2) = 72 B/tok)
    let kv_f16 = KvCache::with_options(&model.cfg, 64, KvType::F16, KvMode::Strict, false).unwrap();
    let kv_kb = KvCache::with_kvbits(&model.cfg, 64, 32, KvMode::Strict, false).unwrap();
    assert!(kv_kb.bytes() * 7 < kv_f16.bytes());

    std::fs::remove_file(&gguf).ok();
}

#[test]
fn test_kvbits_cpu_prefill_matches_decode() {
    let dir = std::env::temp_dir();
    let gguf = dir.join(format!("mmq_kvb_cpu_{}.gguf", std::process::id()));
    let mmkv = dir.join(format!("mmq_kvb_cpu_{}.kvbits", std::process::id()));
    make_selftest_kvbits_model(&gguf);
    std::fs::write(&mmkv, make_mmkv_bytes(2, 2, 32, 32)).unwrap();

    let file = GgufFile::open(&gguf).unwrap();
    let model = Model::load(&file).unwrap();
    let toks: Vec<u32> = (0..18).map(|i| (i * 5) % 32).collect();

    let mut s_step = Session::with_options(
        &model,
        64,
        SessionOptions {
            kvbits_path: Some(mmkv.clone()),
            prefill_batch: 1,
            device: acme_engine::DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut exp = Vec::new();
    for &t in &toks {
        exp = s_step.step(t).unwrap().to_vec();
    }

    let mut s_batch = Session::with_options(
        &model,
        64,
        SessionOptions {
            kvbits_path: Some(mmkv.clone()),
            prefill_batch: 32,
            device: acme_engine::DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let got = s_batch.prefill(&toks).unwrap().to_vec();
    let max_diff = got
        .iter()
        .zip(&exp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "KVBits CPU prefill vs decode mismatch: max_diff={max_diff}"
    );

    // Follow-up decode token
    let n_step = s_step.step(7).unwrap().to_vec();
    let n_batch = s_batch.step(7).unwrap().to_vec();
    let max_diff2 = n_batch
        .iter()
        .zip(&n_step)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff2 < 1e-4,
        "KVBits CPU follow-up step mismatch: max_diff={max_diff2}"
    );

    std::fs::remove_file(&gguf).ok();
    std::fs::remove_file(&mmkv).ok();
}

#[cfg(feature = "gpu-vulkan")]
#[test]
fn test_kvbits_vulkan_matches_cpu() {
    let dir = std::env::temp_dir();
    let gguf = dir.join(format!("mmq_kvb_vk_{}.gguf", std::process::id()));
    let mmkv = dir.join(format!("mmq_kvb_vk_{}.kvbits", std::process::id()));
    make_selftest_kvbits_model(&gguf);
    std::fs::write(&mmkv, make_mmkv_bytes(2, 2, 32, 32)).unwrap();

    let file = GgufFile::open(&gguf).unwrap();
    let model = Model::load(&file).unwrap();
    let toks: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 32).collect();

    let mut s_cpu = Session::with_options(
        &model,
        64,
        SessionOptions {
            kvbits_path: Some(mmkv.clone()),
            device: acme_engine::DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let exp_p = s_cpu.prefill(&toks).unwrap().to_vec();
    let exp_d = s_cpu.step(5).unwrap().to_vec();

    let mut s_vk = Session::with_options(
        &model,
        64,
        SessionOptions {
            kvbits_path: Some(mmkv.clone()),
            device: acme_engine::DeviceMode::Gpu,
            gpu_backend: acme_engine::GpuBackend::Vulkan,
            gpu_offload: acme_engine::GpuOffload::All,
            ..Default::default()
        },
    )
    .unwrap();
    let got_p = s_vk.prefill(&toks).unwrap().to_vec();
    let got_d = s_vk.step(5).unwrap().to_vec();

    let diff_p = got_p
        .iter()
        .zip(&exp_p)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_d = got_d
        .iter()
        .zip(&exp_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_p < 5e-2,
        "KVBits Vulkan vs CPU prefill mismatch: max_diff={diff_p}"
    );
    assert!(
        diff_d < 5e-2,
        "KVBits Vulkan vs CPU decode mismatch: max_diff={diff_d}"
    );

    std::fs::remove_file(&gguf).ok();
    std::fs::remove_file(&mmkv).ok();
}
