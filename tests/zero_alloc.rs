//! Kiểm chứng bất biến: vòng lặp decode (`Session::step` + `Sampler::sample`)
//! thực hiện **0 cấp phát heap** kể cả khi bật đa luồng, K-quants (`Q4_K`/`Q6_K`),
//! KV cache `Q8`, và `KvMode::Shift` vượt ngưỡng `n_ctx` (`docs/B-v1-spec.md §11.3`, `B-v2-spec.md §11.1 #9`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use acme_engine::gguf::{GgmlType, GgufFile};
use acme_engine::kv_cache::{KvMode, KvType};
use acme_engine::model::repack::RepackWidth;
use acme_engine::ops::kquants::{
    quantize_row_q4_k, quantize_row_q6_k, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
};
use acme_engine::ops::quant::{
    quantize_row_q4_0, quantize_row_q8_0_disk, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK,
};
use acme_engine::testkit::{
    Builder, SELFTEST_D_MODEL, SELFTEST_FFN, SELFTEST_HEADS, SELFTEST_KV_HEADS, SELFTEST_LAYERS,
};
use acme_engine::tokenizer::bytes::byte_to_char;
use acme_engine::{Model, Sampler, SamplerConfig, Session, SessionOptions};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Mọi lời gọi đều uỷ quyền nguyên trạng tới `std::alloc::System` và chỉ đếm bằng atomic.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Ủy quyền trực tiếp cho `System` allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Ủy quyền trực tiếp cho `System` allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Ủy quyền trực tiếp cho `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn encode_matrix(rows: usize, cols: usize, ty: GgmlType) -> Vec<u8> {
    let small = |k: usize| -> f32 { ((k as f32) * 0.017).sin() / 10.0 };
    let mut src = vec![0.0f32; rows * cols];
    for (idx, slot) in src.iter_mut().enumerate() {
        *slot = small(idx);
    }
    match ty {
        GgmlType::Q4_0 => {
            let rb = (cols / QK) * Q4_0_BLOCK_BYTES;
            let mut dst = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q4_0(
                    &src[r * cols..(r + 1) * cols],
                    &mut dst[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            dst
        }
        GgmlType::Q8_0 => {
            let rb = (cols / QK) * Q8_0_BLOCK_BYTES;
            let mut dst = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q8_0_disk(
                    &src[r * cols..(r + 1) * cols],
                    &mut dst[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            dst
        }
        GgmlType::Q4_K => {
            let rb = (cols / QK_K) * Q4_K_BLOCK_BYTES;
            let mut dst = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q4_k(
                    &src[r * cols..(r + 1) * cols],
                    &mut dst[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            dst
        }
        GgmlType::Q6_K => {
            let rb = (cols / QK_K) * Q6_K_BLOCK_BYTES;
            let mut dst = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q6_k(
                    &src[r * cols..(r + 1) * cols],
                    &mut dst[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            dst
        }
        _ => unreachable!("encode_matrix chỉ dùng cho quant"),
    }
}

fn build_quant_model(ty: GgmlType, dim: usize, ffn: usize, ctx: usize) -> Vec<u8> {
    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| byte_to_char(b as u8).to_string())
        .collect();
    tokens.push("ch".into());
    tokens.push("<|im_end|>".into());

    let heads = if dim >= 256 { 4 } else { SELFTEST_HEADS };
    let kv_heads = if dim >= 256 { 2 } else { SELFTEST_KV_HEADS };
    let hd = dim / heads;
    let q = heads * hd;
    let kv = kv_heads * hd;
    let v = tokens.len();
    let layers = if dim >= 256 { 2 } else { SELFTEST_LAYERS };

    let small = |k: usize| -> f32 { ((k as f32) * 0.017).sin() / 10.0 };
    let ones = |_: usize| -> f32 { 1.0 };
    let ty_code = ty.as_u32();

    let mut b = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", layers as u32)
        .kv_u32("minimind.embedding_length", dim as u32)
        .kv_u32("minimind.feed_forward_length", ffn as u32)
        .kv_u32("minimind.attention.head_count", heads as u32)
        .kv_u32("minimind.attention.head_count_kv", kv_heads as u32)
        .kv_u32("minimind.attention.key_length", hd as u32)
        .kv_u32("minimind.attention.value_length", hd as u32)
        .kv_f32("minimind.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("minimind.rope.freq_base", 1e6)
        .kv_u32("minimind.rope.dimension_count", hd as u32)
        .kv_u32("minimind.context_length", ctx as u32)
        .kv_u32("minimind.vocab_size", v as u32)
        .kv_bool("minimind.attention.qk_norm", true)
        .kv_bool("minimind.tie_word_embeddings", true)
        .f16_tensor("token_embd.weight", vec![v, dim], small)
        .f32_tensor("output_norm.weight", vec![dim], ones);

    for layer in 0..layers {
        let p = |s: &str| format!("blk.{layer}.{s}");
        b = b
            .f32_tensor(&p("attn_norm.weight"), vec![dim], ones)
            .raw_tensor(
                &p("attn_q.weight"),
                vec![q, dim],
                ty_code,
                encode_matrix(q, dim, ty),
            )
            .raw_tensor(
                &p("attn_k.weight"),
                vec![kv, dim],
                ty_code,
                encode_matrix(kv, dim, ty),
            )
            .raw_tensor(
                &p("attn_v.weight"),
                vec![kv, dim],
                ty_code,
                encode_matrix(kv, dim, ty),
            )
            .raw_tensor(
                &p("attn_output.weight"),
                vec![dim, q],
                ty_code,
                encode_matrix(dim, q, ty),
            )
            .f32_tensor(&p("attn_q_norm.weight"), vec![hd], ones)
            .f32_tensor(&p("attn_k_norm.weight"), vec![hd], ones)
            .f32_tensor(&p("ffn_norm.weight"), vec![dim], ones)
            .raw_tensor(
                &p("ffn_gate.weight"),
                vec![ffn, dim],
                ty_code,
                encode_matrix(ffn, dim, ty),
            )
            .raw_tensor(
                &p("ffn_up.weight"),
                vec![ffn, dim],
                ty_code,
                encode_matrix(ffn, dim, ty),
            )
            .raw_tensor(
                &p("ffn_down.weight"),
                vec![dim, ffn],
                ty_code,
                encode_matrix(dim, ffn, ty),
            );
    }
    b.build(32)
}

#[test]
fn decode_hot_loop_makes_zero_heap_allocations() {
    let cases = [
        (
            "q8_0_strict",
            build_quant_model(GgmlType::Q8_0, SELFTEST_D_MODEL, SELFTEST_FFN, 128),
            32usize,
            KvType::F32,
            KvMode::Strict,
            8usize,
        ),
        (
            "q4_0_strict",
            build_quant_model(GgmlType::Q4_0, SELFTEST_D_MODEL, SELFTEST_FFN, 128),
            32usize,
            KvType::F32,
            KvMode::Strict,
            8usize,
        ),
        (
            "q4_k_kv_q8_shift",
            build_quant_model(GgmlType::Q4_K, 256, 256, 128),
            68usize,
            KvType::Q8,
            KvMode::Shift { sink_tokens: 4 },
            80usize,
        ),
        (
            "q6_k_kv_q8_shift",
            build_quant_model(GgmlType::Q6_K, 256, 256, 64),
            12usize,
            KvType::Q8,
            KvMode::Shift { sink_tokens: 4 },
            20usize,
        ),
    ];

    for (label, bytes, ctx, kv_type, kv_mode, n_steps) in cases {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "mmq_zero_alloc_{label}_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&p, &bytes).unwrap();
        let g = GgufFile::open(&p).unwrap();
        for width in [RepackWidth::W4, RepackWidth::W8] {
            let model = Model::load_with_repack(&g, Some(width)).unwrap();

            let mut session = Session::with_options(
                &model,
                ctx,
                SessionOptions {
                    threads: Some(4),
                    kv_type,
                    kv_mode,
                    repack_width: width,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut sampler = Sampler::new(model.cfg.vocab, SamplerConfig::default());

            let logits = session.prefill(&[1, 2, 3]).unwrap();
            let mut next = sampler.sample(logits, &[]);
            let recent = [1u32, 2, 3];

            ALLOC_COUNT.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);
            for _ in 0..n_steps {
                let logits = session.step(next).unwrap();
                next = sampler.sample(logits, &recent);
            }
            TRACKING.store(false, Ordering::SeqCst);

            let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
            assert_eq!(
                allocs, 0,
                "{label} ({width:?}): hot loop phát sinh {allocs} lần cấp phát heap"
            );
        }
        std::fs::remove_file(&p).ok();
    }
}
