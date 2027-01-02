//! Scheduler Continuous Batching + Prefix Caching cho slot pool cố định (`docs/B-v4-spec.md §8`).

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::eagle3::{Eagle3Config, Eagle3Runner, Eagle3SessionState, Eagle3Weights};
use crate::error::{AppError, Result};
use crate::gguf::GgufFile;
use crate::gpu_config::{DeviceMode, GpuOffload};
use crate::grammar::{compile_json_object, CompiledGrammar, Grammar, GrammarMatcher, VocabTrie};
use crate::kv_cache::{KvMode, KvType};
use crate::kv_paged::{
    compute_block_hashes, hash_kv_block, KvBlockAllocator, SlotBlockTable, KV_BLOCK_SIZE,
};
use crate::model::{
    batched_decode_step, batched_decode_step_argmax, BatchScratch, Model, Session, SessionOptions,
};
use crate::sampler::{Sampler, SamplerConfig};
use crate::server::metrics::ServerMetrics;
use crate::server::sse::StopStreamBuffer;
use crate::server::tools::{compile_tool_grammar_spec, ToolChoice, ToolDef};
use crate::speculative::{
    check_vocab_compatibility, PromptLookupConfig, PromptLookupRunner, PromptLookupSessionState,
    SpeculativeConfig, SpeculativeRunner, SpeculativeSessionState, MAX_DRAFT_TOKENS, MAX_NGRAM_N,
    MIN_NGRAM_N,
};
use crate::thread_pool::ThreadPool;
use crate::tokenizer::{Bpe, Template};

pub const DEFAULT_PARALLEL_SLOTS: usize = 4;
pub const MAX_PARALLEL_SLOTS: usize = 16;
pub const DEFAULT_SERVER_CTX: usize = 8192;
pub const DEFAULT_PREFILL_CHUNK: usize = 512;
pub const DEFAULT_MAX_QUEUE: usize = 32;
const GRAMMAR_CACHE_CAP: usize = 64;

/// Bộ đệm giới hạn lưu `CompiledGrammar` theo chính `Grammar` để tái sử dụng XGrammar mask cache.
struct GrammarCache {
    cap: usize,
    entries: HashMap<Grammar, Arc<CompiledGrammar>>,
    order: VecDeque<Grammar>,
    json_object: Grammar,
}

impl GrammarCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
            json_object: compile_json_object(),
        }
    }

    fn get_or_compile(
        &mut self,
        grammar: Grammar,
        trie: &VocabTrie,
    ) -> Result<Arc<CompiledGrammar>> {
        if let Some(cached) = self.entries.get(&grammar) {
            return Ok(Arc::clone(cached));
        }
        let compiled = Arc::new(CompiledGrammar::compile(grammar.clone(), trie)?);
        if self.entries.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(grammar.clone());
        self.entries.insert(grammar, Arc::clone(&compiled));
        Ok(compiled)
    }

    fn json_object_compiled(&mut self, trie: &VocabTrie) -> Result<Arc<CompiledGrammar>> {
        let g = self.json_object.clone();
        self.get_or_compile(g, trie)
    }
}

/// Thông tin model đang phục vụ.
#[derive(Debug, Clone)]
pub struct ModelSummary {
    pub model_name: String,
    pub device_label: String,
    pub vocab_size: usize,
    pub model_ctx: usize,
    pub slot_ctx: usize,
    pub clamped_from_slot_ctx: Option<usize>,
    pub parallel: usize,
    pub detected_template: Template,
    pub paged_kv: bool,
    pub kv_blocks_total: usize,
}

/// Ngữ pháp đính kèm mỗi request (đã biên dịch trước ở HTTP handler để trả 400 sớm).
#[derive(Debug, Clone)]
pub enum RequestGrammar {
    None,
    JsonObject,
    Compiled(Grammar),
    Tools {
        tools: Vec<ToolDef>,
        choice: ToolChoice,
    },
}

/// Yêu cầu suy luận gửi vào scheduler.
pub struct GenerationRequest {
    pub prompt_text: Option<String>,
    pub prompt_tokens: Option<Vec<u32>>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_sequences: Vec<String>,
    pub grammar: RequestGrammar,
    pub cancel_flag: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
    pub event_tx: mpsc::Sender<StreamEvent>,
}

/// Sự kiện streaming trả về cho kết nối HTTP/SSE hoặc batch test.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        prefilled_tokens: usize,
        raw_text: String,
    },
    Timeout,
    Error(String),
}

/// Cấu hình scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub model_path: PathBuf,
    pub model_name: String,
    pub draft_model_path: Option<PathBuf>,
    pub draft_ngram: Option<usize>,
    pub eagle3_path: Option<PathBuf>,
    pub draft_cfg: SpeculativeConfig,
    pub parallel: usize,
    pub total_ctx: usize,
    pub prefill_chunk: usize,
    pub max_queue: usize,
    pub kv_paged: bool,
    pub session_opts: SessionOptions,
}

impl SchedulerConfig {
    pub fn validated(&self) -> Result<()> {
        if self.parallel == 0 || self.parallel > MAX_PARALLEL_SLOTS {
            return Err(AppError::Server(format!(
                "--parallel phải trong 1..={MAX_PARALLEL_SLOTS}, nhận {}",
                self.parallel
            )));
        }
        if self.prefill_chunk == 0 {
            return Err(AppError::Server("--prefill-chunk phải >= 1".into()));
        }
        if self.max_queue == 0 {
            return Err(AppError::Server("--max-queue phải >= 1".into()));
        }
        let spec_modes = usize::from(self.draft_model_path.is_some())
            + usize::from(self.draft_ngram.is_some())
            + usize::from(self.eagle3_path.is_some());
        if spec_modes > 1 {
            return Err(AppError::Server(
                "chỉ được dùng 1 trong 3: --draft-model, --draft-ngram hoặc --eagle3".into(),
            ));
        }
        if let Some(n) = self.draft_ngram {
            if !(MIN_NGRAM_N..=MAX_NGRAM_N).contains(&n) {
                return Err(AppError::Server(format!(
                    "--draft-ngram phải trong {MIN_NGRAM_N}..={MAX_NGRAM_N}, nhận {n}"
                )));
            }
        }
        let slot_ctx = self.total_ctx / self.parallel;
        if slot_ctx < 32 {
            return Err(AppError::Server(format!(
                "ngữ cảnh mỗi slot ({slot_ctx}) quá nhỏ (cần --ctx-size / --parallel >= 32)"
            )));
        }
        Ok(())
    }
}

enum WorkerCmd {
    Submit(Box<GenerationRequest>, Instant),
    Shutdown,
}

/// Handle điều khiển scheduler an toàn giữa nhiều luồng HTTP.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<WorkerCmd>,
    pub metrics: Arc<ServerMetrics>,
    pub summary: ModelSummary,
    max_queue: usize,
    pending_queue: Arc<AtomicU64>,
    join: Arc<std::sync::Mutex<Option<JoinHandle<()>>>>,
}

impl SchedulerHandle {
    pub fn start(cfg: SchedulerConfig) -> Result<Self> {
        cfg.validated()?;
        let metrics = Arc::new(ServerMetrics::default());
        metrics
            .slots_total
            .store(cfg.parallel as u64, Ordering::Relaxed);
        let max_queue = cfg.max_queue;
        let pending_queue = Arc::new(AtomicU64::new(0));
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<ModelSummary>>();

        let metrics_bg = Arc::clone(&metrics);
        let pq_bg = Arc::clone(&pending_queue);

        let handle = thread::Builder::new()
            .name("acme-scheduler".into())
            .spawn(move || {
                run_worker(cfg, cmd_rx, init_tx, metrics_bg, pq_bg);
            })
            .map_err(|e| AppError::Server(format!("không tạo được luồng scheduler: {e}")))?;

        let summary = init_rx
            .recv()
            .map_err(|e| AppError::Server(format!("scheduler chết lúc khởi động: {e}")))??;

        Ok(Self {
            tx: cmd_tx,
            metrics,
            summary,
            max_queue,
            pending_queue,
            join: Arc::new(std::sync::Mutex::new(Some(handle))),
        })
    }

    pub fn submit(&self, req: GenerationRequest) -> Result<()> {
        let cur = self.pending_queue.fetch_add(1, Ordering::SeqCst) as usize;
        if cur >= self.max_queue {
            self.pending_queue.fetch_sub(1, Ordering::SeqCst);
            self.metrics
                .queue_rejected_total
                .fetch_add(1, Ordering::Relaxed);
            return Err(AppError::Server("queue_full".into()));
        }
        self.metrics
            .queue_depth
            .store((cur + 1) as u64, Ordering::Relaxed);
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if self
            .tx
            .send(WorkerCmd::Submit(Box::new(req), Instant::now()))
            .is_err()
        {
            self.pending_queue.fetch_sub(1, Ordering::SeqCst);
            return Err(AppError::Server("scheduler đã dừng".into()));
        }
        Ok(())
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(WorkerCmd::Shutdown);
        if let Ok(mut guard) = self.join.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for SchedulerHandle {
    fn drop(&mut self) {
        if Arc::strong_count(&self.join) == 1 {
            self.shutdown();
        }
    }
}

/// Độ dài tiền tố chung dài nhất giữa hai dãy token (Prefix Caching).
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

enum SlotSpecState {
    DraftModel {
        state: SpeculativeSessionState,
        draft_sampler: Sampler,
    },
    PromptLookup {
        state: PromptLookupSessionState,
    },
    Eagle3 {
        state: Eagle3SessionState,
        draft_sampler: Sampler,
    },
}

struct ActiveTask {
    prompt_tokens: Vec<u32>,
    orig_prompt_len: usize,
    prefill_pos: usize,
    prefilled_new_tokens: usize,
    max_tokens: usize,
    generated: Vec<u32>,
    sampler: Sampler,
    matcher: Option<GrammarMatcher>,
    stop_buf: StopStreamBuffer,
    raw_text: String,
    cancel_flag: Arc<AtomicBool>,
    deadline: Option<Instant>,
    event_tx: mpsc::Sender<StreamEvent>,
    started_at: Instant,
    first_tok_recorded: bool,
    last_tok_at: Option<Instant>,
    last_logits: Vec<f32>,
    last_argmax_tok: Option<u32>,
    pending_input_tok: Option<u32>,
    spec_state: Option<SlotSpecState>,
}

enum SlotPhase {
    Idle,
    Prefilling,
    Decoding,
}

struct Slot<'g, 'm> {
    session: Session<'g, 'm>,
    draft_session: Option<Session<'g, 'm>>,
    cached_tokens: Vec<u32>,
    block_table: SlotBlockTable,
    phase: SlotPhase,
    last_idle_tick: u64,
    active: Option<ActiveTask>,
}

struct PreemptedTask {
    resume_tokens: Vec<u32>,
    orig_prompt_len: usize,
    prefilled_new_tokens: usize,
    max_tokens: usize,
    generated: Vec<u32>,
    sampler: Sampler,
    matcher: Option<GrammarMatcher>,
    stop_buf: StopStreamBuffer,
    raw_text: String,
    cancel_flag: Arc<AtomicBool>,
    deadline: Option<Instant>,
    event_tx: mpsc::Sender<StreamEvent>,
    started_at: Instant,
    first_tok_recorded: bool,
    last_tok_at: Option<Instant>,
}

#[inline]
fn sync_kv_metrics(alloc: Option<&KvBlockAllocator>, metrics: &ServerMetrics) {
    if let Some(a) = alloc {
        metrics
            .kv_blocks_used
            .store(a.used_blocks() as u64, Ordering::Relaxed);
        metrics
            .kv_blocks_cached_prefix
            .store(a.cached_prefix_blocks() as u64, Ordering::Relaxed);
    }
}

#[inline]
fn release_slot_blocks(
    slot: &mut Slot<'_, '_>,
    kv_alloc: &mut Option<KvBlockAllocator>,
    tick: u64,
) {
    if let Some(ref mut alloc) = kv_alloc {
        if !slot.block_table.blocks.is_empty() {
            alloc.release_blocks(&slot.block_table.blocks, tick);
            slot.block_table.clear();
            let _ = slot.session.set_paged_block_table(&[]);
        }
    }
}

#[inline]
fn task_token_at(task: &ActiveTask, pos: usize) -> Option<u32> {
    if pos < task.prompt_tokens.len() {
        task.prompt_tokens.get(pos).copied()
    } else {
        task.generated.get(pos - task.prompt_tokens.len()).copied()
    }
}

fn seal_completed_blocks(
    block_table: &mut SlotBlockTable,
    task: &ActiveTask,
    kv_len: usize,
    alloc: &mut KvBlockAllocator,
) {
    let full_blocks = (kv_len / KV_BLOCK_SIZE).min(block_table.blocks.len());
    if block_table.sealed_blocks >= full_blocks {
        return;
    }
    let mut parent = block_table.last_sealed_hash;
    let mut chunk = [0u32; KV_BLOCK_SIZE];
    for blk_idx in block_table.sealed_blocks..full_blocks {
        let base = blk_idx * KV_BLOCK_SIZE;
        let mut complete = true;
        for (i, dst) in chunk.iter_mut().enumerate() {
            if let Some(t) = task_token_at(task, base + i) {
                *dst = t;
            } else {
                complete = false;
                break;
            }
        }
        if !complete {
            break;
        }
        let h = hash_kv_block(parent, &chunk);
        alloc.seal_block(block_table.blocks[blk_idx], h);
        parent = Some(h);
        block_table.sealed_blocks = blk_idx + 1;
        block_table.last_sealed_hash = parent;
    }
}

fn run_worker(
    cfg: SchedulerConfig,
    cmd_rx: mpsc::Receiver<WorkerCmd>,
    init_tx: mpsc::Sender<Result<ModelSummary>>,
    metrics: Arc<ServerMetrics>,
    pending_queue: Arc<AtomicU64>,
) {
    let target_file = match GgufFile::open(&cfg.model_path) {
        Ok(f) => f,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let repack_width = (!cfg.session_opts.no_repack
        && !(cfg.session_opts.device == DeviceMode::Gpu
            && cfg.session_opts.gpu_offload == GpuOffload::All))
        .then_some(cfg.session_opts.repack_width);
    let target_model = match Model::load_with_repack(&target_file, repack_width) {
        Ok(m) => m,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let bpe = match Bpe::from_gguf(&target_file) {
        Ok(b) => b,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let trie = VocabTrie::from_bpe(&bpe);
    let mut grammar_cache = GrammarCache::new(GRAMMAR_CACHE_CAP);
    let stop_ids = bpe.stop_token_ids();

    let draft_file = match &cfg.draft_model_path {
        Some(p) => match GgufFile::open(p) {
            Ok(f) => Some(f),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        },
        None => None,
    };
    let draft_model = match &draft_file {
        Some(f) => match Model::load_with_repack(f, repack_width) {
            Ok(m) => match Bpe::from_gguf(f) {
                Ok(dbpe) => {
                    if let Err(e) = check_vocab_compatibility(&dbpe, &bpe) {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                    Some(m)
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            },
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        },
        None => None,
    };

    let speculative_mode =
        draft_model.is_some() || cfg.draft_ngram.is_some() || cfg.eagle3_path.is_some();
    let want_paged = cfg.kv_paged
        && !speculative_mode
        && cfg.session_opts.kv_type != KvType::KvBits
        && cfg.session_opts.kv_mode == KvMode::Strict;
    let raw_slot_ctx = if want_paged && cfg.parallel > 1 {
        cfg.total_ctx
    } else {
        (cfg.total_ctx / cfg.parallel).max(1)
    };
    let (slot_ctx, clamped_from_slot_ctx) = if raw_slot_ctx > target_model.cfg.n_ctx {
        (target_model.cfg.n_ctx, Some(raw_slot_ctx))
    } else {
        (raw_slot_ctx, None)
    };
    let pool_tokens = cfg.total_ctx.max(KV_BLOCK_SIZE);

    let mut slots: Vec<Slot<'_, '_>> = Vec::with_capacity(cfg.parallel);
    for slot_idx in 0..cfg.parallel {
        let sess_res = if want_paged {
            if slot_idx == 0 {
                Session::with_paged_pool(
                    &target_model,
                    pool_tokens,
                    slot_ctx,
                    cfg.session_opts.clone(),
                )
            } else {
                Session::with_shared_paged_slot(
                    &slots[0].session,
                    &target_model,
                    slot_ctx,
                    cfg.session_opts.clone(),
                )
            }
        } else if slot_idx == 0 {
            Session::with_options(&target_model, slot_ctx, cfg.session_opts.clone())
        } else {
            Session::with_shared_slot(
                &slots[0].session,
                &target_model,
                slot_ctx,
                cfg.session_opts.clone(),
            )
        };
        let draft_session = match &draft_model {
            Some(dm) => {
                let d_res = if slot_idx == 0 {
                    Session::with_options(dm, slot_ctx, cfg.session_opts.clone())
                } else {
                    Session::with_shared_slot(
                        slots[0].draft_session.as_ref().expect("slot 0 draft"),
                        dm,
                        slot_ctx,
                        cfg.session_opts.clone(),
                    )
                };
                match d_res {
                    Ok(ds) => Some(ds),
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                }
            }
            None => None,
        };
        match sess_res {
            Ok(session) => slots.push(Slot {
                session,
                draft_session,
                cached_tokens: Vec::with_capacity(slot_ctx),
                block_table: SlotBlockTable::new(),
                phase: SlotPhase::Idle,
                last_idle_tick: 0,
                active: None,
            }),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        }
    }

    let mut kv_alloc: Option<KvBlockAllocator> = slots[0]
        .session
        .paged_pool_blocks()
        .map(KvBlockAllocator::new);
    let kv_blocks_total = kv_alloc.as_ref().map_or(0, |a| a.total_blocks());
    metrics
        .kv_blocks_total
        .store(kv_blocks_total as u64, Ordering::Relaxed);
    sync_kv_metrics(kv_alloc.as_ref(), &metrics);

    if slots.len() >= 2 && slots[0].session.is_full_gpu() {
        let mut s_refs: Vec<&mut Session<'_, '_>> =
            slots.iter_mut().map(|s| &mut s.session).collect();
        let _ = crate::model::warm_batched_cuda_graphs(&mut s_refs);
    }

    let mut spec_runner = if draft_model.is_some() {
        match SpeculativeRunner::new(cfg.draft_cfg, stop_ids.clone(), target_model.cfg.vocab) {
            Ok(r) => Some(r),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        }
    } else {
        None
    };
    let mut prompt_lookup_runner = if let Some(n) = cfg.draft_ngram {
        let pl_cfg = PromptLookupConfig {
            max_ngram: n,
            min_ngram: n.min(3),
            k_draft: cfg.draft_cfg.k_draft,
            adaptive: cfg.draft_cfg.adaptive,
        };
        match PromptLookupRunner::new(pl_cfg, stop_ids.clone(), target_model.cfg.vocab) {
            Ok(r) => Some(r),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        }
    } else {
        None
    };
    let eagle3_weights = match &cfg.eagle3_path {
        Some(p) => match Eagle3Weights::load(p, &target_model.cfg) {
            Ok(w) => Some(w),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        },
        None => None,
    };
    let mut eagle3_runner = match &eagle3_weights {
        Some(w) => match Eagle3Runner::new(
            Eagle3Config {
                k_draft: cfg.draft_cfg.k_draft,
                adaptive: cfg.draft_cfg.adaptive,
            },
            stop_ids.clone(),
            target_model.cfg.vocab,
            w.draft_vocab,
        ) {
            Ok(r) => Some(r),
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        },
        None => None,
    };

    let summary = ModelSummary {
        model_name: cfg.model_name.clone(),
        device_label: slots[0].session.backend_label(),
        vocab_size: target_model.cfg.vocab,
        model_ctx: target_model.cfg.n_ctx,
        slot_ctx,
        clamped_from_slot_ctx,
        parallel: cfg.parallel,
        detected_template: bpe.detected_template(),
        paged_kv: kv_alloc.is_some(),
        kv_blocks_total,
    };
    let _ = init_tx.send(Ok(summary));

    let mut batch_scratch = BatchScratch::new(&target_model.cfg, cfg.parallel.max(4));
    let batch_pool = ThreadPool::new(
        cfg.session_opts
            .threads
            .unwrap_or_else(crate::default_threads),
    );
    let mut waiting: std::collections::VecDeque<(GenerationRequest, Instant)> =
        std::collections::VecDeque::new();
    let mut preempted: VecDeque<PreemptedTask> = VecDeque::new();
    let mut round_out: Vec<u32> = Vec::with_capacity(MAX_DRAFT_TOKENS + 1);
    let mut tick: u64 = 0;

    loop {
        tick = tick.wrapping_add(1);
        let any_busy = slots.iter().any(|s| !matches!(s.phase, SlotPhase::Idle));

        if !any_busy && waiting.is_empty() && preempted.is_empty() {
            match cmd_rx.recv() {
                Ok(WorkerCmd::Submit(req, enq_at)) => {
                    waiting.push_back((*req, enq_at));
                }
                Ok(WorkerCmd::Shutdown) | Err(_) => {
                    pending_queue.store(waiting.len() as u64, Ordering::Relaxed);
                    metrics
                        .queue_depth
                        .store(waiting.len() as u64, Ordering::Relaxed);
                    break;
                }
            }
        } else {
            loop {
                match cmd_rx.try_recv() {
                    Ok(WorkerCmd::Submit(req, enq_at)) => {
                        waiting.push_back((*req, enq_at));
                    }
                    Ok(WorkerCmd::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => return,
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }

        // 1) Kiểm tra huỷ kết nối và quá hạn inference trên các slot đang chạy
        let now_tick = Instant::now();
        for slot in &mut slots {
            let mut release = false;
            if let Some(ref task) = slot.active {
                if task.cancel_flag.load(Ordering::Relaxed) {
                    release = true;
                } else if task.deadline.is_some_and(|d| now_tick >= d) {
                    metrics
                        .requests_timed_out_total
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = task.event_tx.send(StreamEvent::Timeout);
                    release = true;
                }
            }
            if release {
                release_slot_blocks(slot, &mut kv_alloc, tick);
                slot.phase = SlotPhase::Idle;
                slot.last_idle_tick = tick;
                slot.active = None;
            }
        }

        // 2) Nhận request từ hàng đợi preempted trước, sau đó đến hàng đợi chờ
        let speculative_mode =
            spec_runner.is_some() || prompt_lookup_runner.is_some() || eagle3_runner.is_some();
        while let Some(pt) = preempted.front() {
            if pt.cancel_flag.load(Ordering::Relaxed) {
                let _ = preempted.pop_front();
                continue;
            }
            if pt.deadline.is_some_and(|d| Instant::now() >= d) {
                if let Some(expired) = preempted.pop_front() {
                    metrics
                        .requests_timed_out_total
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = expired.event_tx.send(StreamEvent::Timeout);
                }
                continue;
            }
            let Some(idle_idx) = slots
                .iter()
                .position(|s| matches!(s.phase, SlotPhase::Idle))
            else {
                break;
            };
            let Some(ref mut alloc) = kv_alloc else {
                break;
            };
            let hashes = compute_block_hashes(&pt.resume_tokens);
            let max_prefix_blocks = pt.resume_tokens.len().saturating_sub(1) / KV_BLOCK_SIZE;
            let mut matched = alloc.match_prefix(&hashes);
            if matched.len() > max_prefix_blocks {
                matched.truncate(max_prefix_blocks);
            }
            let total_blocks_needed = pt.resume_tokens.len().div_ceil(KV_BLOCK_SIZE);
            let new_needed = total_blocks_needed.saturating_sub(matched.len());
            if total_blocks_needed > alloc.total_blocks() {
                if let Some(too_big) = preempted.pop_front() {
                    let _ = too_big.event_tx.send(StreamEvent::Error(format!(
                        "sequence ({} token / {total_blocks_needed} blocks) vượt dung lượng KV pool ({} blocks)",
                        too_big.resume_tokens.len(),
                        alloc.total_blocks()
                    )));
                }
                continue;
            }
            if !alloc.can_admit(&matched, new_needed) {
                break;
            }
            let Some(pt) = preempted.pop_front() else {
                break;
            };
            let last_sealed_hash = if !matched.is_empty() {
                Some(hashes[matched.len() - 1])
            } else {
                None
            };
            alloc.pin_blocks(&matched);
            let Some(new_blocks) = alloc.alloc_blocks(new_needed, tick) else {
                alloc.release_blocks(&matched, tick);
                preempted.push_front(pt);
                break;
            };
            let keep = matched.len() * KV_BLOCK_SIZE;
            let slot = &mut slots[idle_idx];
            slot.block_table.clear();
            slot.block_table.blocks.extend_from_slice(&matched);
            slot.block_table.blocks.extend_from_slice(&new_blocks);
            slot.block_table.sealed_blocks = matched.len();
            slot.block_table.last_sealed_hash = last_sealed_hash;
            slot.session.reset();
            if let Err(e) = slot
                .session
                .set_paged_block_table(&slot.block_table.blocks)
                .and_then(|()| slot.session.set_paged_pos(keep))
            {
                release_slot_blocks(slot, &mut kv_alloc, tick);
                let _ = pt.event_tx.send(StreamEvent::Error(e.to_string()));
                continue;
            }
            slot.phase = SlotPhase::Prefilling;
            slot.active = Some(ActiveTask {
                prompt_tokens: pt.resume_tokens,
                orig_prompt_len: pt.orig_prompt_len,
                prefill_pos: keep,
                prefilled_new_tokens: pt.prefilled_new_tokens,
                max_tokens: pt.max_tokens,
                generated: pt.generated,
                sampler: pt.sampler,
                matcher: pt.matcher,
                stop_buf: pt.stop_buf,
                raw_text: pt.raw_text,
                cancel_flag: pt.cancel_flag,
                deadline: pt.deadline,
                event_tx: pt.event_tx,
                started_at: pt.started_at,
                first_tok_recorded: pt.first_tok_recorded,
                last_tok_at: pt.last_tok_at,
                last_logits: Vec::new(),
                last_argmax_tok: None,
                pending_input_tok: None,
                spec_state: None,
            });
        }
        while waiting.front().is_some() {
            if waiting
                .front()
                .is_some_and(|(req, _)| req.cancel_flag.load(Ordering::Relaxed))
            {
                let _ = waiting.pop_front();
                pending_queue.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            if waiting
                .front()
                .is_some_and(|(req, _)| req.deadline.is_some_and(|d| Instant::now() >= d))
            {
                if let Some((expired, _)) = waiting.pop_front() {
                    pending_queue.fetch_sub(1, Ordering::Relaxed);
                    metrics
                        .requests_timed_out_total
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = expired.event_tx.send(StreamEvent::Timeout);
                }
                continue;
            }
            if !slots.iter().any(|s| matches!(s.phase, SlotPhase::Idle)) {
                break;
            }
            if !preempted.is_empty() {
                break;
            }
            let Some((req, enqueued_at)) = waiting.pop_front() else {
                break;
            };
            pending_queue.fetch_sub(1, Ordering::Relaxed);
            if let Some(deferred) = admit_request(
                req,
                enqueued_at,
                &mut slots,
                &mut kv_alloc,
                &bpe,
                &trie,
                &mut grammar_cache,
                &target_model,
                slot_ctx,
                &metrics,
                speculative_mode,
                tick,
            ) {
                waiting.push_front(deferred);
                pending_queue.fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
        metrics
            .queue_depth
            .store(pending_queue.load(Ordering::Relaxed), Ordering::Relaxed);

        // 3) Prefill tối đa 1 chunk cho 1 slot đang Prefilling (tránh làm nghẽn decode)
        if let Some(p_idx) = slots
            .iter()
            .position(|s| matches!(s.phase, SlotPhase::Prefilling))
        {
            let slot = &mut slots[p_idx];
            if let Some(ref mut task) = slot.active {
                if task.prefill_pos < task.prompt_tokens.len() {
                    let end = (task.prefill_pos + cfg.prefill_chunk).min(task.prompt_tokens.len());
                    let chunk = &task.prompt_tokens[task.prefill_pos..end];
                    match slot.session.prefill(chunk) {
                        Ok(logits) => {
                            task.prefill_pos = end;
                            task.prefilled_new_tokens += chunk.len();
                            metrics
                                .prefill_tokens_total
                                .fetch_add(chunk.len() as u64, Ordering::Relaxed);

                            if task.prefill_pos == task.prompt_tokens.len() {
                                task.last_logits.clear();
                                task.last_logits.extend_from_slice(logits);
                                task.last_argmax_tok = None;
                                slot.phase = SlotPhase::Decoding;
                            }
                            if slot.session.shift_count() > 0 {
                                slot.cached_tokens.clear();
                            } else {
                                slot.cached_tokens.extend_from_slice(chunk);
                            }
                            if let Some(ref mut alloc) = kv_alloc {
                                seal_completed_blocks(
                                    &mut slot.block_table,
                                    task,
                                    slot.session.pos(),
                                    alloc,
                                );
                            }
                        }
                        Err(e) => {
                            let _ = task.event_tx.send(StreamEvent::Error(e.to_string()));
                            release_slot_blocks(slot, &mut kv_alloc, tick);
                            slot.phase = SlotPhase::Idle;
                            slot.last_idle_tick = tick;
                            slot.active = None;
                        }
                    }
                }
            }
        }

        // 4) Chế độ Speculative (`--draft-model` / `--draft-ngram` / `--eagle3`):
        //    mỗi tick chạy tối đa 1 vòng draft-verify cho từng slot đang Decoding để
        //    stream token ngay lập tức, xen kẽ slot không chặn, và huỷ sớm khi client ngắt.
        if speculative_mode {
            for slot in &mut slots {
                if !matches!(slot.phase, SlotPhase::Decoding) {
                    continue;
                }
                let Some(mut task) = slot.active.take() else {
                    continue;
                };
                if task.cancel_flag.load(Ordering::Relaxed) {
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }
                if task.max_tokens == 0 {
                    let _ = task.event_tx.send(StreamEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: task.prompt_tokens.len(),
                        completion_tokens: 0,
                        prefilled_tokens: 0,
                        raw_text: String::new(),
                    });
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }

                round_out.clear();
                let mut err_msg: Option<String> = None;
                let mut runner_done = false;

                if task.spec_state.is_none() {
                    slot.session.reset();
                    slot.cached_tokens.clear();
                    if let (Some(dsess), Some(_runner)) =
                        (slot.draft_session.as_mut(), spec_runner.as_ref())
                    {
                        dsess.reset();
                        match SpeculativeRunner::start_session(
                            dsess,
                            &mut slot.session,
                            &task.prompt_tokens,
                        ) {
                            Ok(state) => {
                                let prefilled = task.prompt_tokens.len().saturating_sub(1);
                                task.prefilled_new_tokens = prefilled;
                                metrics
                                    .prefill_tokens_total
                                    .fetch_add(prefilled as u64, Ordering::Relaxed);
                                let draft_sampler = Sampler::new(
                                    target_model.cfg.vocab,
                                    task.sampler.config().clone(),
                                );
                                task.spec_state = Some(SlotSpecState::DraftModel {
                                    state,
                                    draft_sampler,
                                });
                            }
                            Err(e) => err_msg = Some(e.to_string()),
                        }
                    } else if prompt_lookup_runner.is_some() {
                        match PromptLookupRunner::start_session(
                            &mut slot.session,
                            &task.prompt_tokens,
                        ) {
                            Ok(state) => {
                                let prefilled = task.prompt_tokens.len().saturating_sub(1);
                                task.prefilled_new_tokens = prefilled;
                                metrics
                                    .prefill_tokens_total
                                    .fetch_add(prefilled as u64, Ordering::Relaxed);
                                task.spec_state = Some(SlotSpecState::PromptLookup { state });
                            }
                            Err(e) => err_msg = Some(e.to_string()),
                        }
                    } else if let (Some(e3w), Some(runner)) =
                        (eagle3_weights.as_ref(), eagle3_runner.as_mut())
                    {
                        let g_opt = task.matcher.as_mut().map(|g| (g, &trie));
                        match runner.start_session(
                            &mut slot.session,
                            e3w,
                            &bpe,
                            &task.prompt_tokens,
                            task.max_tokens,
                            &mut task.sampler,
                            g_opt,
                            &mut round_out,
                        ) {
                            Ok(state) => {
                                let prefilled = task.prompt_tokens.len();
                                task.prefilled_new_tokens = prefilled;
                                metrics
                                    .prefill_tokens_total
                                    .fetch_add(prefilled as u64, Ordering::Relaxed);
                                runner_done = state.done;
                                let draft_sampler =
                                    Sampler::new(e3w.draft_vocab, task.sampler.config().clone());
                                task.spec_state = Some(SlotSpecState::Eagle3 {
                                    state,
                                    draft_sampler,
                                });
                            }
                            Err(e) => err_msg = Some(e.to_string()),
                        }
                    }
                } else {
                    match task.spec_state.as_mut() {
                        Some(SlotSpecState::DraftModel {
                            state,
                            draft_sampler,
                        }) => {
                            if let (Some(dsess), Some(runner)) =
                                (slot.draft_session.as_mut(), spec_runner.as_mut())
                            {
                                let prev_drafted = runner.stats.drafted;
                                let prev_accepted = runner.stats.accepted;
                                let g_opt = task.matcher.as_mut().map(|g| (g, &trie));
                                match runner.step_round(
                                    state,
                                    dsess,
                                    &mut slot.session,
                                    &bpe,
                                    task.max_tokens,
                                    draft_sampler,
                                    &mut task.sampler,
                                    g_opt,
                                    &mut round_out,
                                ) {
                                    Ok(done) => {
                                        runner_done = done;
                                        metrics.speculative_drafted_total.fetch_add(
                                            (runner.stats.drafted - prev_drafted) as u64,
                                            Ordering::Relaxed,
                                        );
                                        metrics.speculative_accepted_total.fetch_add(
                                            (runner.stats.accepted - prev_accepted) as u64,
                                            Ordering::Relaxed,
                                        );
                                    }
                                    Err(e) => err_msg = Some(e.to_string()),
                                }
                            }
                        }
                        Some(SlotSpecState::PromptLookup { state }) => {
                            if let Some(runner) = prompt_lookup_runner.as_mut() {
                                let prev_drafted = runner.stats.drafted;
                                let prev_accepted = runner.stats.accepted;
                                let g_opt = task.matcher.as_mut().map(|g| (g, &trie));
                                match runner.step_round(
                                    state,
                                    &mut slot.session,
                                    &bpe,
                                    task.max_tokens,
                                    &mut task.sampler,
                                    g_opt,
                                    &mut round_out,
                                ) {
                                    Ok(done) => {
                                        runner_done = done;
                                        metrics.speculative_drafted_total.fetch_add(
                                            (runner.stats.drafted - prev_drafted) as u64,
                                            Ordering::Relaxed,
                                        );
                                        metrics.speculative_accepted_total.fetch_add(
                                            (runner.stats.accepted - prev_accepted) as u64,
                                            Ordering::Relaxed,
                                        );
                                    }
                                    Err(e) => err_msg = Some(e.to_string()),
                                }
                            }
                        }
                        Some(SlotSpecState::Eagle3 {
                            state,
                            draft_sampler,
                        }) => {
                            if let (Some(e3w), Some(runner)) =
                                (eagle3_weights.as_ref(), eagle3_runner.as_mut())
                            {
                                let prev_drafted = runner.stats.drafted;
                                let prev_accepted = runner.stats.accepted;
                                let g_opt = task.matcher.as_mut().map(|g| (g, &trie));
                                match runner.step_round(
                                    state,
                                    &mut slot.session,
                                    e3w,
                                    &bpe,
                                    task.max_tokens,
                                    draft_sampler,
                                    &mut task.sampler,
                                    g_opt,
                                    &mut round_out,
                                ) {
                                    Ok(done) => {
                                        runner_done = done;
                                        metrics.speculative_drafted_total.fetch_add(
                                            (runner.stats.drafted - prev_drafted) as u64,
                                            Ordering::Relaxed,
                                        );
                                        metrics.speculative_accepted_total.fetch_add(
                                            (runner.stats.accepted - prev_accepted) as u64,
                                            Ordering::Relaxed,
                                        );
                                    }
                                    Err(e) => err_msg = Some(e.to_string()),
                                }
                            }
                        }
                        None => {}
                    }
                }

                if let Some(msg) = err_msg {
                    let _ = task.event_tx.send(StreamEvent::Error(msg));
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }

                let finished = emit_speculative_tokens(
                    slot,
                    &mut task,
                    &round_out,
                    runner_done,
                    &bpe,
                    &stop_ids,
                    &metrics,
                );
                if finished {
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                } else {
                    slot.active = Some(task);
                }
            }
        }

        // 5) Lấy mẫu token tiếp theo từ `last_logits` cho mọi slot đang `Decoding` (chế độ thường)
        let mut step_indices: Vec<usize> = Vec::new();
        let mut step_tokens: Vec<u32> = Vec::new();

        if !speculative_mode {
            for (idx, slot) in slots.iter_mut().enumerate() {
                if !matches!(slot.phase, SlotPhase::Decoding) {
                    continue;
                }
                let Some(mut task) = slot.active.take() else {
                    continue;
                };
                if task.cancel_flag.load(Ordering::Relaxed) {
                    release_slot_blocks(slot, &mut kv_alloc, tick);
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }
                if task.max_tokens == 0 {
                    let _ = task.event_tx.send(StreamEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: task.orig_prompt_len,
                        completion_tokens: 0,
                        prefilled_tokens: task.prefilled_new_tokens,
                        raw_text: String::new(),
                    });
                    release_slot_blocks(slot, &mut kv_alloc, tick);
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }

                let sample_res = if task.matcher.is_none() && task.sampler.is_greedy() {
                    if let Some(tok) = task.last_argmax_tok.take() {
                        Ok(tok)
                    } else {
                        task.sampler
                            .sample_with_mask(&task.last_logits, &task.generated, None)
                    }
                } else {
                    task.last_argmax_tok = None;
                    match task.matcher.as_mut() {
                        Some(gm) => match gm.compute_mask(&trie) {
                            Ok(mask) => task.sampler.sample_with_mask(
                                &task.last_logits,
                                &task.generated,
                                mask,
                            ),
                            Err(e) => Err(e),
                        },
                        None => {
                            task.sampler
                                .sample_with_mask(&task.last_logits, &task.generated, None)
                        }
                    }
                };

                let tok = match sample_res {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = task.event_tx.send(StreamEvent::Error(e.to_string()));
                        release_slot_blocks(slot, &mut kv_alloc, tick);
                        slot.phase = SlotPhase::Idle;
                        slot.last_idle_tick = tick;
                        continue;
                    }
                };

                if let Some(gm) = task.matcher.as_mut() {
                    if let Err(e) = gm.advance_token(&bpe, tok) {
                        let _ = task.event_tx.send(StreamEvent::Error(e.to_string()));
                        release_slot_blocks(slot, &mut kv_alloc, tick);
                        slot.phase = SlotPhase::Idle;
                        slot.last_idle_tick = tick;
                        continue;
                    }
                }

                let now = Instant::now();
                if !task.first_tok_recorded {
                    task.first_tok_recorded = true;
                    metrics
                        .ttft_ms
                        .observe(now.duration_since(task.started_at).as_millis() as u64);
                } else if let Some(prev) = task.last_tok_at {
                    metrics
                        .tpot_ms
                        .observe(now.duration_since(prev).as_millis() as u64);
                }
                task.last_tok_at = Some(now);

                let mut finish_reason: Option<&'static str> = None;
                if stop_ids.contains(&tok) {
                    let tail = task.stop_buf.finish(&bpe);
                    if !tail.is_empty() {
                        task.raw_text.push_str(&tail);
                        let _ = task.event_tx.send(StreamEvent::Delta(tail));
                    }
                    finish_reason = Some("stop");
                } else {
                    task.generated.push(tok);
                    metrics.decode_tokens_total.fetch_add(1, Ordering::Relaxed);
                    let (delta, hit_stop) = task.stop_buf.push_token(&bpe, tok);
                    if !delta.is_empty() {
                        task.raw_text.push_str(&delta);
                        let _ = task.event_tx.send(StreamEvent::Delta(delta));
                    }
                    if hit_stop {
                        finish_reason = Some("stop");
                    } else if task.generated.len() >= task.max_tokens
                        || (slot.session.pos() >= slot_ctx
                            && matches!(slot.session.kv_mode(), KvMode::Strict))
                    {
                        let tail = task.stop_buf.finish(&bpe);
                        if !tail.is_empty() {
                            task.raw_text.push_str(&tail);
                            let _ = task.event_tx.send(StreamEvent::Delta(tail));
                        }
                        finish_reason = Some("length");
                    }
                }

                if let Some(reason) = finish_reason {
                    let _ = task.event_tx.send(StreamEvent::Done {
                        finish_reason: reason,
                        prompt_tokens: task.orig_prompt_len,
                        completion_tokens: task.generated.len(),
                        prefilled_tokens: task.prefilled_new_tokens,
                        raw_text: task.raw_text,
                    });
                    release_slot_blocks(slot, &mut kv_alloc, tick);
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    continue;
                }

                task.pending_input_tok = Some(tok);
                slot.active = Some(task);
                step_indices.push(idx);
                step_tokens.push(tok);
            }
        }

        // 5b) PagedAttention: cấp thêm block khi decode vượt ranh giới 16 token,
        //     và tự động preempt slot mới nhất nếu pool đầy (không mất/lặp token đã stream).
        if !step_indices.is_empty() && kv_alloc.is_some() {
            let mut k_idx = 0usize;
            while k_idx < step_indices.len() {
                let s_idx = step_indices[k_idx];
                let need_blk = {
                    let slot = &slots[s_idx];
                    slot.session.pos() / KV_BLOCK_SIZE >= slot.block_table.blocks.len()
                };
                if !need_blk {
                    k_idx += 1;
                    continue;
                }
                let mut got = kv_alloc.as_mut().unwrap().alloc_one(tick);
                while got.is_none() {
                    // Tìm victim active mới nhất (khác s_idx) còn giữ block để preempt
                    let victim = slots
                        .iter()
                        .enumerate()
                        .filter(|(vi, s)| {
                            *vi != s_idx
                                && !matches!(s.phase, SlotPhase::Idle)
                                && !s.block_table.blocks.is_empty()
                        })
                        .max_by_key(|(_, s)| {
                            let is_prefill = u8::from(matches!(s.phase, SlotPhase::Prefilling));
                            let started =
                                s.active.as_ref().map_or(Instant::now(), |t| t.started_at);
                            (is_prefill, started)
                        })
                        .map(|(vi, _)| vi);
                    let Some(v_idx) = victim else {
                        break;
                    };
                    let v_slot = &mut slots[v_idx];
                    if let Some(mut vt) = v_slot.active.take() {
                        let mut resume_tokens = vt.prompt_tokens;
                        resume_tokens.extend_from_slice(&vt.generated);
                        vt.last_logits.clear();
                        preempted.push_front(PreemptedTask {
                            resume_tokens,
                            orig_prompt_len: vt.orig_prompt_len,
                            prefilled_new_tokens: vt.prefilled_new_tokens,
                            max_tokens: vt.max_tokens,
                            generated: vt.generated,
                            sampler: vt.sampler,
                            matcher: vt.matcher,
                            stop_buf: vt.stop_buf,
                            raw_text: vt.raw_text,
                            cancel_flag: vt.cancel_flag,
                            deadline: vt.deadline,
                            event_tx: vt.event_tx,
                            started_at: vt.started_at,
                            first_tok_recorded: vt.first_tok_recorded,
                            last_tok_at: vt.last_tok_at,
                        });
                    }
                    release_slot_blocks(v_slot, &mut kv_alloc, tick);
                    v_slot.phase = SlotPhase::Idle;
                    v_slot.last_idle_tick = tick;
                    metrics.kv_preemptions_total.fetch_add(1, Ordering::Relaxed);
                    if let Some(rem_pos) = step_indices.iter().position(|&x| x == v_idx) {
                        step_indices.remove(rem_pos);
                        step_tokens.remove(rem_pos);
                        if rem_pos < k_idx {
                            k_idx -= 1;
                        }
                    }
                    got = kv_alloc.as_mut().unwrap().alloc_one(tick);
                }
                if let Some(phys) = got {
                    let slot = &mut slots[s_idx];
                    slot.block_table.blocks.push(phys);
                    if let Err(e) = slot.session.set_paged_block_table(&slot.block_table.blocks) {
                        if let Some(task) = slot.active.take() {
                            let _ = task.event_tx.send(StreamEvent::Error(e.to_string()));
                        }
                        release_slot_blocks(slot, &mut kv_alloc, tick);
                        slot.phase = SlotPhase::Idle;
                        slot.last_idle_tick = tick;
                        step_indices.remove(k_idx);
                        step_tokens.remove(k_idx);
                        continue;
                    }
                    k_idx += 1;
                } else {
                    let slot = &mut slots[s_idx];
                    if let Some(task) = slot.active.take() {
                        let _ = task.event_tx.send(StreamEvent::Error(
                            "KV block pool cạn kiệt (không còn slot để preempt)".into(),
                        ));
                    }
                    release_slot_blocks(slot, &mut kv_alloc, tick);
                    slot.phase = SlotPhase::Idle;
                    slot.last_idle_tick = tick;
                    step_indices.remove(k_idx);
                    step_tokens.remove(k_idx);
                }
            }
        }

        // 6) Gộp lô `batched_decode_step` (ưu tiên GPU Argmax fast path khi mọi slot greedy & không grammar)
        if !step_indices.is_empty() {
            let all_greedy_unmasked = step_indices.iter().all(|&s_idx| {
                slots[s_idx]
                    .active
                    .as_ref()
                    .is_some_and(|t| t.matcher.is_none() && t.sampler.is_greedy())
            });

            let mut handled_argmax = false;
            if all_greedy_unmasked
                && step_indices.len() == 1
                && slots[step_indices[0]].session.is_full_gpu()
            {
                let s_idx = step_indices[0];
                let tok = step_tokens[0];
                let slot = &mut slots[s_idx];
                if let Some(mut task) = slot.active.take() {
                    match slot.session.step_sample(
                        tok,
                        &mut task.sampler,
                        &task.generated,
                        None,
                        false,
                    ) {
                        Ok(next_tok) => {
                            if slot.session.shift_count() > 0 {
                                slot.cached_tokens.clear();
                            } else if slot.cached_tokens.len() < slot_ctx {
                                slot.cached_tokens.push(tok);
                            }
                            task.last_argmax_tok = Some(next_tok);
                            task.pending_input_tok = None;
                            if let Some(ref mut alloc) = kv_alloc {
                                seal_completed_blocks(
                                    &mut slot.block_table,
                                    &task,
                                    slot.session.pos(),
                                    alloc,
                                );
                            }
                            slot.active = Some(task);
                        }
                        Err(e) => {
                            let _ = task.event_tx.send(StreamEvent::Error(e.to_string()));
                            release_slot_blocks(slot, &mut kv_alloc, tick);
                            slot.phase = SlotPhase::Idle;
                            slot.last_idle_tick = tick;
                        }
                    }
                    handled_argmax = true;
                }
            } else if all_greedy_unmasked && step_indices.len() >= 2 {
                let mut session_refs: Vec<&mut Session<'_, '_>> =
                    Vec::with_capacity(step_indices.len());
                let mut idx_pos = 0usize;
                for (s_idx, slot) in slots.iter_mut().enumerate() {
                    if idx_pos < step_indices.len() && step_indices[idx_pos] == s_idx {
                        session_refs.push(&mut slot.session);
                        idx_pos += 1;
                    }
                }
                let mut argmax_out = vec![0u32; step_indices.len()];
                match batched_decode_step_argmax(
                    &target_model,
                    &mut session_refs,
                    &step_tokens,
                    &mut argmax_out,
                ) {
                    Ok(true) => {
                        drop(session_refs);
                        for (k_i, &s_idx) in step_indices.iter().enumerate() {
                            let slot = &mut slots[s_idx];
                            let tok = step_tokens[k_i];
                            if slot.session.shift_count() > 0 {
                                slot.cached_tokens.clear();
                            } else if slot.cached_tokens.len() < slot_ctx {
                                slot.cached_tokens.push(tok);
                            }
                            if let Some(ref mut task) = slot.active {
                                task.last_argmax_tok = Some(argmax_out[k_i]);
                                task.pending_input_tok = None;
                                if let Some(ref mut alloc) = kv_alloc {
                                    seal_completed_blocks(
                                        &mut slot.block_table,
                                        task,
                                        slot.session.pos(),
                                        alloc,
                                    );
                                }
                            }
                        }
                        handled_argmax = true;
                    }
                    Ok(false) => {
                        drop(session_refs);
                    }
                    Err(e) => {
                        drop(session_refs);
                        let msg = e.to_string();
                        for &s_idx in &step_indices {
                            let slot = &mut slots[s_idx];
                            if let Some(task) = slot.active.take() {
                                let _ = task.event_tx.send(StreamEvent::Error(msg.clone()));
                            }
                            release_slot_blocks(slot, &mut kv_alloc, tick);
                            slot.phase = SlotPhase::Idle;
                            slot.last_idle_tick = tick;
                        }
                        handled_argmax = true;
                    }
                }
            }

            if !handled_argmax {
                let mut session_refs: Vec<&mut Session<'_, '_>> =
                    Vec::with_capacity(step_indices.len());
                let mut idx_pos = 0usize;
                for (s_idx, slot) in slots.iter_mut().enumerate() {
                    if idx_pos < step_indices.len() && step_indices[idx_pos] == s_idx {
                        session_refs.push(&mut slot.session);
                        idx_pos += 1;
                    }
                }

                match batched_decode_step(
                    &target_model,
                    &mut session_refs,
                    &step_tokens,
                    &mut batch_scratch,
                    &batch_pool,
                ) {
                    Ok(()) => {
                        drop(session_refs);
                        for (k_i, &s_idx) in step_indices.iter().enumerate() {
                            let slot = &mut slots[s_idx];
                            let tok = step_tokens[k_i];
                            if slot.session.shift_count() > 0 {
                                slot.cached_tokens.clear();
                            } else if slot.cached_tokens.len() < slot_ctx {
                                slot.cached_tokens.push(tok);
                            }
                            if let Some(ref mut task) = slot.active {
                                task.last_logits.clear();
                                task.last_logits.extend_from_slice(slot.session.logits());
                                task.last_argmax_tok = None;
                                task.pending_input_tok = None;
                                if let Some(ref mut alloc) = kv_alloc {
                                    seal_completed_blocks(
                                        &mut slot.block_table,
                                        task,
                                        slot.session.pos(),
                                        alloc,
                                    );
                                }
                            }
                        }
                    }
                    Err(e) => {
                        drop(session_refs);
                        let msg = e.to_string();
                        for &s_idx in &step_indices {
                            let slot = &mut slots[s_idx];
                            if let Some(task) = slot.active.take() {
                                let _ = task.event_tx.send(StreamEvent::Error(msg.clone()));
                            }
                            release_slot_blocks(slot, &mut kv_alloc, tick);
                            slot.phase = SlotPhase::Idle;
                            slot.last_idle_tick = tick;
                        }
                    }
                }
            }
        }

        let busy_now = slots
            .iter()
            .filter(|s| !matches!(s.phase, SlotPhase::Idle))
            .count() as u64;
        metrics.slots_busy.store(busy_now, Ordering::Relaxed);
        metrics.requests_active.store(busy_now, Ordering::Relaxed);
        sync_kv_metrics(kv_alloc.as_ref(), &metrics);
    }
}

/// Phát từng token vừa sinh trong 1 vòng speculative, ghi nhận TTFT/TPOT thật và dừng sớm khi huỷ/ngắt kết nối.
/// Trả về `true` khi slot đã hoàn tất (hoặc bị huỷ) và sẵn sàng về `Idle`.
fn emit_speculative_tokens(
    slot: &mut Slot<'_, '_>,
    task: &mut ActiveTask,
    round_tokens: &[u32],
    runner_done: bool,
    bpe: &Bpe,
    stop_ids: &[u32],
    metrics: &ServerMetrics,
) -> bool {
    if task.cancel_flag.load(Ordering::Relaxed) {
        return true;
    }

    if !round_tokens.is_empty() {
        let now = Instant::now();
        if !task.first_tok_recorded {
            task.first_tok_recorded = true;
            metrics
                .ttft_ms
                .observe(now.duration_since(task.started_at).as_millis() as u64);
        } else if let Some(prev) = task.last_tok_at {
            let per_tok = now.duration_since(prev).as_millis() as u64 / round_tokens.len() as u64;
            metrics.tpot_ms.observe(per_tok);
        }
        task.last_tok_at = Some(now);
    }

    let mut finish_reason: Option<&'static str> = None;
    let mut needs_tail_flush = false;

    for &tok in round_tokens {
        if task.cancel_flag.load(Ordering::Relaxed) {
            return true;
        }
        if stop_ids.contains(&tok) {
            finish_reason = Some("stop");
            needs_tail_flush = true;
            break;
        }
        let (delta, hit_stop) = task.stop_buf.push_token(bpe, tok);
        if !delta.is_empty() {
            task.raw_text.push_str(&delta);
            if task.event_tx.send(StreamEvent::Delta(delta)).is_err() {
                return true;
            }
        }
        task.generated.push(tok);
        metrics.decode_tokens_total.fetch_add(1, Ordering::Relaxed);
        if hit_stop {
            finish_reason = Some("stop");
            break;
        }
        if task.generated.len() >= task.max_tokens {
            finish_reason = Some("length");
            needs_tail_flush = true;
            break;
        }
    }

    if finish_reason.is_none() && runner_done {
        finish_reason = Some("length");
        needs_tail_flush = true;
    }

    let Some(reason) = finish_reason else {
        return false;
    };

    if needs_tail_flush {
        let tail = task.stop_buf.finish(bpe);
        if !tail.is_empty() {
            task.raw_text.push_str(&tail);
            if task.event_tx.send(StreamEvent::Delta(tail)).is_err() {
                return true;
            }
        }
    }

    if slot.session.shift_count() > 0 {
        slot.cached_tokens.clear();
    } else {
        slot.cached_tokens.clear();
        slot.cached_tokens.extend_from_slice(&task.prompt_tokens);
        slot.cached_tokens.extend_from_slice(&task.generated);
    }

    let _ = task.event_tx.send(StreamEvent::Done {
        finish_reason: reason,
        prompt_tokens: task.prompt_tokens.len(),
        completion_tokens: task.generated.len(),
        prefilled_tokens: task.prefilled_new_tokens,
        raw_text: std::mem::take(&mut task.raw_text),
    });
    true
}

#[allow(clippy::too_many_arguments)]
fn admit_request(
    req: GenerationRequest,
    enqueued_at: Instant,
    slots: &mut [Slot<'_, '_>],
    kv_alloc: &mut Option<KvBlockAllocator>,
    bpe: &Bpe,
    trie: &VocabTrie,
    grammar_cache: &mut GrammarCache,
    model: &Model<'_>,
    slot_ctx: usize,
    metrics: &ServerMetrics,
    speculative_mode: bool,
    tick: u64,
) -> Option<(GenerationRequest, Instant)> {
    let prompt_tokens = match req.prompt_tokens {
        Some(ref t) => t.clone(),
        None => {
            let txt = req.prompt_text.as_deref().unwrap_or("");
            bpe.encode(txt)
        }
    };
    if prompt_tokens.is_empty() {
        let _ = req
            .event_tx
            .send(StreamEvent::Error("prompt không được rỗng".into()));
        return None;
    }
    if prompt_tokens.len() > slot_ctx {
        let _ = req.event_tx.send(StreamEvent::Error(format!(
            "prompt ({} token) vượt quá ngưỡng mỗi slot ({slot_ctx})",
            prompt_tokens.len()
        )));
        return None;
    }

    // PagedAttention admission: kiểm tra prefix chung cross-slot & dung lượng pool trước khi nhận
    let paged_plan = if let Some(ref alloc) = kv_alloc {
        let hashes = compute_block_hashes(&prompt_tokens);
        let max_prefix_blocks = prompt_tokens.len().saturating_sub(1) / KV_BLOCK_SIZE;
        let mut matched = alloc.match_prefix(&hashes);
        if matched.len() > max_prefix_blocks {
            matched.truncate(max_prefix_blocks);
        }
        let total_blocks_needed = prompt_tokens.len().div_ceil(KV_BLOCK_SIZE);
        let new_needed = total_blocks_needed.saturating_sub(matched.len());
        if total_blocks_needed > alloc.total_blocks() {
            let _ = req.event_tx.send(StreamEvent::Error(format!(
                "prompt ({} token / {total_blocks_needed} blocks) vượt dung lượng KV pool ({} blocks)",
                prompt_tokens.len(),
                alloc.total_blocks()
            )));
            return None;
        }
        if !alloc.can_admit(&matched, new_needed) {
            return Some((req, enqueued_at));
        }
        let last_hash = if !matched.is_empty() {
            Some(hashes[matched.len() - 1])
        } else {
            None
        };
        Some((matched, new_needed, last_hash))
    } else {
        None
    };

    metrics
        .queue_wait_ms
        .observe(enqueued_at.elapsed().as_millis() as u64);

    let matcher = match &req.grammar {
        RequestGrammar::None => None,
        RequestGrammar::JsonObject => {
            match grammar_cache
                .json_object_compiled(trie)
                .and_then(|c| GrammarMatcher::from_compiled(c, trie))
            {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
                    return None;
                }
            }
        }
        RequestGrammar::Compiled(g) => {
            match grammar_cache
                .get_or_compile(g.clone(), trie)
                .and_then(|c| GrammarMatcher::from_compiled(c, trie))
            {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
                    return None;
                }
            }
        }
        RequestGrammar::Tools { tools, choice } => match compile_tool_grammar_spec(tools, choice) {
            Ok(None) => None,
            Ok(Some((g, trigger))) => {
                let res = grammar_cache
                    .get_or_compile(g, trie)
                    .and_then(|c| match trigger {
                        Some(bytes) => GrammarMatcher::from_compiled_triggered(c, bytes, trie),
                        None => GrammarMatcher::from_compiled(c, trie),
                    });
                match res {
                    Ok(m) => Some(m),
                    Err(e) => {
                        let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
                        return None;
                    }
                }
            }
            Err(e) => {
                let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
                return None;
            }
        },
    };

    // Tìm slot Idle (khi không paged: ưu tiên slot có common_prefix_len lớn nhất)
    let mut best_slot = 0usize;
    let mut best_prefix = 0usize;
    let mut best_tick = u64::MAX;
    let mut found = false;

    for (i, s) in slots.iter().enumerate() {
        if !matches!(s.phase, SlotPhase::Idle) {
            continue;
        }
        let p = if paged_plan.is_some() || s.session.shift_count() > 0 || speculative_mode {
            0
        } else {
            common_prefix_len(&s.cached_tokens, &prompt_tokens)
        };
        if !found || p > best_prefix || (p == best_prefix && s.last_idle_tick < best_tick) {
            best_slot = i;
            best_prefix = p;
            best_tick = s.last_idle_tick;
            found = true;
        }
    }
    if !found {
        return Some((req, enqueued_at));
    }

    let slot = &mut slots[best_slot];
    let (keep, initial_phase) = if let Some((matched, new_needed, last_hash)) = paged_plan {
        let alloc = kv_alloc.as_mut().expect("kv_alloc checked");
        alloc.pin_blocks(&matched);
        let Some(new_blocks) = alloc.alloc_blocks(new_needed, tick) else {
            alloc.release_blocks(&matched, tick);
            return Some((req, enqueued_at));
        };
        let keep = matched.len() * KV_BLOCK_SIZE;
        slot.block_table.clear();
        slot.block_table.blocks.extend_from_slice(&matched);
        slot.block_table.blocks.extend_from_slice(&new_blocks);
        slot.block_table.sealed_blocks = matched.len();
        slot.block_table.last_sealed_hash = last_hash;
        slot.session.reset();
        if let Err(e) = slot
            .session
            .set_paged_block_table(&slot.block_table.blocks)
            .and_then(|()| slot.session.set_paged_pos(keep))
        {
            release_slot_blocks(slot, kv_alloc, tick);
            let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
            return None;
        }
        slot.cached_tokens.clear();
        slot.cached_tokens.extend_from_slice(&prompt_tokens[..keep]);
        if keep > 0 {
            metrics
                .prefix_cache_hits_total
                .fetch_add(1, Ordering::Relaxed);
            metrics
                .prefix_cached_tokens_total
                .fetch_add(keep as u64, Ordering::Relaxed);
        }
        (keep, SlotPhase::Prefilling)
    } else if speculative_mode {
        slot.session.reset();
        slot.cached_tokens.clear();
        (0, SlotPhase::Decoding)
    } else {
        if slot.session.shift_count() > 0 {
            slot.session.reset();
            slot.cached_tokens.clear();
        }
        let keep = best_prefix
            .min(slot.session.pos())
            .min(prompt_tokens.len().saturating_sub(1));

        if let Err(e) = slot.session.truncate(keep) {
            let _ = req.event_tx.send(StreamEvent::Error(e.to_string()));
            return None;
        }
        slot.cached_tokens.truncate(keep);
        if keep > 0 {
            metrics
                .prefix_cache_hits_total
                .fetch_add(1, Ordering::Relaxed);
            metrics
                .prefix_cached_tokens_total
                .fetch_add(keep as u64, Ordering::Relaxed);
        }
        (keep, SlotPhase::Prefilling)
    };

    let orig_prompt_len = prompt_tokens.len();
    slot.phase = initial_phase;
    slot.active = Some(ActiveTask {
        prompt_tokens,
        orig_prompt_len,
        prefill_pos: keep,
        prefilled_new_tokens: 0,
        max_tokens: req.max_tokens,
        generated: Vec::with_capacity(req.max_tokens.min(slot_ctx)),
        sampler: Sampler::new(model.cfg.vocab, req.sampler),
        matcher,
        stop_buf: StopStreamBuffer::new(req.stop_sequences),
        raw_text: String::new(),
        cancel_flag: req.cancel_flag,
        deadline: req.deadline,
        event_tx: req.event_tx,
        started_at: Instant::now(),
        first_tok_recorded: false,
        last_tok_at: None,
        last_logits: Vec::new(),
        last_argmax_tok: None,
        pending_input_tok: None,
        spec_state: None,
    });
    None
}
