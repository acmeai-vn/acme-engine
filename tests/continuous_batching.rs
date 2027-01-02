//! Kiểm thử Continuous Batching, `batched_decode_step`, Prefix Caching và thu hồi slot (`docs/B-v4-spec.md §11.1`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use acme_engine::gguf::GgufFile;
use acme_engine::kv_cache::KvType;
use acme_engine::model::BatchScratch;
use acme_engine::server::scheduler::{
    common_prefix_len, GenerationRequest, RequestGrammar, SchedulerConfig, SchedulerHandle,
    StreamEvent,
};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::{
    batched_decode_step, DeviceMode, Model, SamplerConfig, Session, SessionOptions,
    SpeculativeConfig, ThreadPool,
};

#[test]
fn batched_decode_step_matches_sequential_step() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_cb_step_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();

    for kv_type in [KvType::F32, KvType::Q8] {
        let mut s_ref_a = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut s_ref_b = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        s_ref_a.prefill(&[1, 2, 3]).unwrap();
        s_ref_b.prefill(&[10, 20, 30, 40]).unwrap();
        let ra = s_ref_a.step(7).unwrap().to_vec();
        let rb = s_ref_b.step(9).unwrap().to_vec();

        let mut sa = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut sb = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        sa.prefill(&[1, 2, 3]).unwrap();
        sb.prefill(&[10, 20, 30, 40]).unwrap();

        let mut bs = BatchScratch::new(&m.cfg, 4);
        let pool = ThreadPool::new(1);
        let mut refs = [&mut sa, &mut sb];
        batched_decode_step(&m, &mut refs, &[7, 9], &mut bs, &pool).unwrap();

        let err_a = sa
            .logits()
            .iter()
            .zip(&ra)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let err_b = sb
            .logits()
            .iter()
            .zip(&rb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err_a < 1e-4, "{kv_type:?} slot A err={err_a}");
        assert!(err_b < 1e-4, "{kv_type:?} slot B err={err_b}");
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn scheduler_runs_4_concurrent_slots_reuses_prefix_and_handles_cancel() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_cb_sched_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();

    assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2, 9]), 2);

    let sched = SchedulerHandle::start(SchedulerConfig {
        model_path: tmp.clone(),
        model_name: "selftest".into(),
        draft_model_path: None,
        draft_ngram: None,
        eagle3_path: None,
        draft_cfg: SpeculativeConfig::default(),
        parallel: 2,
        total_ctx: 256,
        prefill_chunk: 8,
        max_queue: 16,
        kv_paged: false,
        session_opts: SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    })
    .unwrap();

    // 1) 4 request dài ngắn khác nhau trên 2 slot (ngắn xong trước nhường slot)
    let mut rxs = Vec::new();
    for (idx, len) in [4usize, 14, 6, 10].iter().enumerate() {
        let (tx, rx) = mpsc::channel();
        sched
            .submit(GenerationRequest {
                prompt_text: None,
                prompt_tokens: Some(vec![1, 2, 3, 4, 5, 6, (idx + 10) as u32]),
                max_tokens: *len,
                sampler: SamplerConfig::greedy(),
                stop_sequences: Vec::new(),
                grammar: RequestGrammar::None,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                event_tx: tx,
            })
            .unwrap();
        rxs.push((*len, rx));
    }

    for (max_len, rx) in rxs {
        let mut got_done = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Delta(_) => {}
                StreamEvent::Done {
                    completion_tokens, ..
                } => {
                    assert!(completion_tokens <= max_len);
                    got_done = true;
                    break;
                }
                StreamEvent::Timeout => panic!("unexpected scheduler timeout"),
                StreamEvent::Error(e) => panic!("scheduler error: {e}"),
            }
        }
        assert!(got_done);
    }

    // 2) Prefix Caching: request mới chung tiền tố [1,2,3,4,5,6] -> prefilled_tokens < prompt_len
    let (tx_p, rx_p) = mpsc::channel();
    let shared_prompt = vec![1u32, 2, 3, 4, 5, 6, 10, 42, 43];
    sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(shared_prompt.clone()),
            max_tokens: 4,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx_p,
        })
        .unwrap();

    let mut cached_prefill = None;
    while let Ok(ev) = rx_p.recv() {
        if let StreamEvent::Done {
            prefilled_tokens, ..
        } = ev
        {
            cached_prefill = Some(prefilled_tokens);
            break;
        }
    }
    let prefilled = cached_prefill.expect("Done event");
    assert!(
        prefilled < shared_prompt.len(),
        "Prefix cache phải giảm prefilled_tokens: got {prefilled} vs prompt_len={}",
        shared_prompt.len()
    );
    assert!(
        sched
            .metrics
            .prefix_cache_hits_total
            .load(Ordering::Relaxed)
            >= 1
    );

    // 3) Huỷ request giữa chừng -> slot phải rảnh hoàn toàn (không rò rỉ)
    let (tx_c, rx_c) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(vec![1, 2, 3, 4]),
            max_tokens: 48,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::clone(&cancel),
            deadline: None,
            event_tx: tx_c,
        })
        .unwrap();
    let _ = rx_c.recv();
    cancel.store(true, Ordering::Relaxed);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(sched.metrics.slots_busy.load(Ordering::Relaxed), 0);

    sched.shutdown();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn continuous_batching_throughput_on_parta_78m_if_present() {
    use acme_engine::tokenizer::Bpe;
    use std::time::Instant;

    let path = if std::path::Path::new("../models/parta-78m-q4_k_m.gguf").exists() {
        std::path::PathBuf::from("../models/parta-78m-q4_k_m.gguf")
    } else if std::path::Path::new("models/parta-78m-q4_k_m.gguf").exists() {
        std::path::PathBuf::from("models/parta-78m-q4_k_m.gguf")
    } else {
        eprintln!("[SKIP] Không tìm thấy parta-78m-q4_k_m.gguf để đo Continuous Batching");
        return;
    };

    let gf = GgufFile::open(&path).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();

    let opts = SessionOptions {
        threads: Some(4),
        kv_type: KvType::Q8,
        device: DeviceMode::Cpu,
        ..Default::default()
    };

    // 1) Đo 1-slot baseline (48 tokens)
    let sched1 = SchedulerHandle::start(SchedulerConfig {
        model_path: path.clone(),
        model_name: "parta-78m".into(),
        draft_model_path: None,
        draft_ngram: None,
        eagle3_path: None,
        draft_cfg: SpeculativeConfig::default(),
        parallel: 1,
        total_ctx: 512,
        prefill_chunk: 128,
        max_queue: 16,
        kv_paged: true,
        session_opts: opts.clone(),
    })
    .unwrap();

    let base_prompt =
        bpe.encode("Bạn là trợ lý nấu ăn thông minh. Hãy gợi ý món ăn đơn giản buổi tối.");
    let (tx1, rx1) = mpsc::channel();
    let t_s1 = Instant::now();
    sched1
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(base_prompt.clone()),
            max_tokens: 48,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx1,
        })
        .unwrap();
    let mut toks_1 = 0usize;
    while let Ok(ev) = rx1.recv() {
        if let StreamEvent::Done {
            completion_tokens, ..
        } = ev
        {
            toks_1 = completion_tokens;
            break;
        }
    }
    let dt_1 = t_s1.elapsed().as_secs_f64();
    let tps_1 = toks_1 as f64 / dt_1.max(1e-6);
    sched1.shutdown();

    // 2) Đo 4-slot concurrent (4 requests * 48 tokens với prompt khác nhau)
    let sched4 = SchedulerHandle::start(SchedulerConfig {
        model_path: path,
        model_name: "parta-78m".into(),
        draft_model_path: None,
        draft_ngram: None,
        eagle3_path: None,
        draft_cfg: SpeculativeConfig::default(),
        parallel: 4,
        total_ctx: 2048,
        prefill_chunk: 128,
        max_queue: 32,
        kv_paged: true,
        session_opts: opts,
    })
    .unwrap();

    let prompts = [
        bpe.encode("Gợi ý công thức nấu đậu hũ sốt cà chua nhanh gọn."),
        bpe.encode("Cách làm trứng chiên hành lá thơm ngon cho bữa sáng."),
        bpe.encode("Hướng dẫn nấu canh bí đỏ thịt bằm thanh mát."),
        bpe.encode("Bí quyết xào rau muống tỏi giòn xanh không bị thâm."),
    ];
    let t_s4 = Instant::now();
    let mut rxs = Vec::with_capacity(4);
    for p in &prompts {
        let (tx, rx) = mpsc::channel();
        sched4
            .submit(GenerationRequest {
                prompt_text: None,
                prompt_tokens: Some(p.clone()),
                max_tokens: 48,
                sampler: SamplerConfig::greedy(),
                stop_sequences: Vec::new(),
                grammar: RequestGrammar::None,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                event_tx: tx,
            })
            .unwrap();
        rxs.push(rx);
    }
    let mut toks_4 = 0usize;
    for rx in rxs {
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Delta(_) => {}
                StreamEvent::Done {
                    completion_tokens, ..
                } => {
                    toks_4 += completion_tokens;
                    break;
                }
                StreamEvent::Timeout => panic!("sched4 unexpected timeout"),
                StreamEvent::Error(e) => panic!("sched4 error: {e}"),
            }
        }
    }
    let dt_4 = t_s4.elapsed().as_secs_f64();
    let tps_4 = toks_4 as f64 / dt_4.max(1e-6);

    // 3) Đo Prefix Caching Turn-1 vs Turn-2 (~140 tokens system + history)
    let mut long_prefix = bpe.encode(
        "Bạn là trợ lý đầu bếp gia đình Việt Nam chuyên nghiệp, luôn trả lời ngắn gọn, \
         rõ ràng nguyên liệu định lượng bằng gram và từng bước nấu ăn an toàn vệ sinh.",
    );
    long_prefix.truncate(160);
    let mut turn1_toks = long_prefix.clone();
    turn1_toks.extend(bpe.encode(" Gợi ý món tối nay với đậu hũ và cà chua?"));

    let run_turn = |prompt_toks: Vec<u32>| -> (f64, usize, usize) {
        let (tx, rx) = mpsc::channel();
        let t0 = Instant::now();
        let mut ttft_ms = None;
        sched4
            .submit(GenerationRequest {
                prompt_text: None,
                prompt_tokens: Some(prompt_toks),
                max_tokens: 16,
                sampler: SamplerConfig::greedy(),
                stop_sequences: Vec::new(),
                grammar: RequestGrammar::None,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                event_tx: tx,
            })
            .unwrap();
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Delta(_) => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    prefilled_tokens,
                    ..
                } => {
                    let ttft = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1e3);
                    return (ttft, prompt_tokens, prefilled_tokens);
                }
                StreamEvent::Timeout => panic!("prefix turn unexpected timeout"),
                StreamEvent::Error(e) => panic!("prefix turn error: {e}"),
            }
        }
        panic!("missing Done event");
    };

    let (ttft1_ms, p1_len, pre1) = run_turn(turn1_toks.clone());
    let mut turn2_toks = turn1_toks;
    turn2_toks.extend(bpe.encode(" Có cần thêm hành lá và tiêu xay không?"));
    let (ttft2_ms, p2_len, pre2) = run_turn(turn2_toks);

    eprintln!(
        "[BENCH] Parta-78M Q4_K_M Continuous Batching (4T CPU): 1-slot={tps_1:.1} tok/s ({toks_1}t/{dt_1:.3}s) vs 4-slot={tps_4:.1} tok/s ({toks_4}t/{dt_4:.3}s, ratio={:.2}x)",
        tps_4 / tps_1.max(1e-6)
    );
    eprintln!(
        "[BENCH] Parta-78M Prefix Cache: Turn1 TTFT={ttft1_ms:.1}ms (prefilled {pre1}/{p1_len}), Turn2 TTFT={ttft2_ms:.1}ms (prefilled {pre2}/{p2_len})"
    );

    assert!(
        pre2 < p2_len,
        "Turn 2 phải hit prefix cache: pre2={pre2}, p2={p2_len}"
    );
    assert!(
        sched4
            .metrics
            .prefix_cache_hits_total
            .load(Ordering::Relaxed)
            >= 1
    );

    sched4.shutdown();
}
