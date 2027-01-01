//! CLI & HTTP Server of ACME Engine (`acme-engine`).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use acme_engine::bench::{
    append_csv, run_bench_multi, write_bench_json, BenchConfig, BenchResult, DEFAULT_BENCH_GEN,
    DEFAULT_BENCH_PROMPT, DEFAULT_CTX_CAP,
};
use acme_engine::eagle3::{Eagle3Config, Eagle3Runner, Eagle3Weights};
use acme_engine::gguf::GgufFile;
use acme_engine::gpu_config::{
    DeviceMode, GpuBackend, GpuOffload, DEFAULT_GPU_MIN_PROMPT, DEFAULT_GPU_PREFILL_CHUNK,
    MAX_GPU_PREFILL_CHUNK,
};
use acme_engine::grammar::{
    compile_json_schema, parse_gbnf, CompiledGrammar, Grammar, GrammarMatcher, VocabTrie,
};
use acme_engine::json::{parse_json, JsonValue};
use acme_engine::kv_cache::{KvMode, KvType, DEFAULT_SINK_TOKENS};
use acme_engine::model::{repack::RepackWidth, Model, ModelConfig};
use acme_engine::ops::{KernelKind, RopeLayout, DEFAULT_PREFILL_BATCH, MAX_PREFILL_BATCH};
use acme_engine::profile_kernels::{profile_kernels, ProfileKernelsConfig};
use acme_engine::quantize::{quantize_gguf, EmbedType, QuantType, QuantizeOptions};
use acme_engine::server::http::{
    DEFAULT_HOST, DEFAULT_HTTP_WORKERS, DEFAULT_KEEP_ALIVE_MAX_REQUESTS,
    DEFAULT_KEEP_ALIVE_TIMEOUT_MS, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_CONNECTIONS, DEFAULT_PORT,
    DEFAULT_READ_TIMEOUT_MS, DEFAULT_WRITE_TIMEOUT_MS,
};
use acme_engine::server::routes::DEFAULT_REQUEST_TIMEOUT_MS;
use acme_engine::server::scheduler::{
    DEFAULT_MAX_QUEUE, DEFAULT_PARALLEL_SLOTS, DEFAULT_PREFILL_CHUNK, DEFAULT_SERVER_CTX,
};
use acme_engine::server::{start_server, ServerConfig};
use acme_engine::speculative::{
    check_vocab_compatibility, PromptLookupConfig, PromptLookupRunner, SpeculativeConfig,
    SpeculativeRunner, DEFAULT_DRAFT_TOKENS, MAX_DRAFT_TOKENS, MAX_NGRAM_N, MIN_NGRAM_N,
};
use acme_engine::tokenizer::{render, Bpe, Message, RenderOptions, Template};
use acme_engine::{AppError, Result, Sampler, SamplerConfig, Session, SessionOptions, VERSION};

const DEFAULT_MAX_NEW_TOKENS: usize = 256;
const DEFAULT_CHAT_RESERVE: usize = 512;
const DEFAULT_TEMP: f32 = 0.8;
const DEFAULT_TOP_K: usize = 40;
const DEFAULT_TOP_P: f32 = 0.9;
const DEFAULT_REPEAT_PENALTY: f32 = 1.05;
const DEFAULT_REPEAT_LAST_N: usize = 64;
const DEFAULT_SEED: u64 = 42;

const USAGE: &str = "\
acme-engine — CLI & OpenAI HTTP/SSE server for ACME Engine (Rust + Vulkan 1.3 GGUF)

CÁCH DÙNG:
    acme-engine <lệnh> [tuỳ chọn]

LỆNH:
    serve     --model <path.gguf>              chạy HTTP/1.1 + SSE OpenAI server
    chat      --model <path.gguf>              trò chuyện tương tác (REPL)
    generate  --model <path.gguf> --prompt ... sinh văn bản
    inspect   --model <path.gguf>              xem metadata, tensor, ước lượng RAM
    bench     --model <path.gguf>              đo tốc độ prefill / decode
    ppl       --model <path.gguf> --text ...   đo Perplexity (PPL) thật trên chuỗi đánh giá
    parity    --model <path.gguf>              đối chiếu số học từng tầng chéo backend (NumericBridge)
    profile-kernels --model <path.gguf>        đo vi mô kernel decode xuất JSON cho ILP
    quantize  --in <src.gguf> --out <dst.gguf> [--type <q8_0|q4_0|q4_k|q4_k_m|q6_k|q5_0|iq4_nl>] [--plan <plan.json>]
                                               lượng tử hoá GGUF F32/F16 → hỗn hợp theo kế hoạch hoặc kiểu cố định
    selftest  [--out <path.gguf>]              sinh file GGUF tổng hợp để tự kiểm tra
    version                                    in phiên bản

TUỲ CHỌN:
    --model <path>           đường dẫn file .gguf
    --in <path>              file GGUF nguồn (lệnh quantize)
    --out <path>             đường dẫn đầu ra (quantize, selftest)
    --type <t>               q8_0 | q4_0 | q5_0 | iq4_nl | q4_k | q4_k_m | q6_k (lệnh quantize)
    --embed-type <t>         embedding/output: f16 | q8_0 | q4_0 | q5_0 | iq4_nl | q6_k
    --plan <path.json>       kế hoạch lượng tử hoá ILP từng tensor (lệnh quantize)
    --iters <n>              số lượt lặp đo micro-benchmark (lệnh profile-kernels, mặc định 80)
    --include-f16            đưa f16 vào tập ứng viên profile-kernels trên Vulkan
    --text <str>             văn bản đầu vào cho lệnh ppl
    --text-file <path>       đường dẫn tệp UTF-8 đầu vào cho lệnh ppl
    --json-out <path>        ghi kết quả ppl/parity/bench ra tệp JSON (không BOM)
    --ref <scalar|cpu>       backend chuẩn cho lệnh parity (mặc định scalar)
    --cand <cpu|cuda|vulkan|wgpu> backend ứng viên cho lệnh parity (mặc định vulkan nếu có)
    --ref-kv-type <t>        kiểu KV cho backend chuẩn parity (f32|f16|q8|kvbits; mặc định: theo --kv-type nếu --ref cpu)
    --cos-tol <f>            ngưỡng 1 - cosine cho lệnh parity (mặc định 1e-3)
    --abs-tol <f>            ngưỡng max_abs cho lệnh parity (mặc định 5e-2)
    --verify                 kiểm tra lại file sau khi lượng tử hoá
    --prompt <text>          prompt đầu vào
    --system <text>          prompt hệ thống (mặc định rỗng)
    --template <t>           chatml | chatml-think | none (mặc định chatml)
    --max-new-tokens <n>     số token tối đa sinh ra (mặc định 256; alias: --max-tokens)
    --temperature <f>        nhiệt độ (mặc định 0.8; 0 = greedy)
    --top-k <n>              top-k (mặc định 40; 0 = tắt)
    --top-p <f>              top-p nucleus (mặc định 0.9)
    --repeat-penalty <f>     phạt lặp (mặc định 1.05)
    --seed <n>               hạt giống RNG (mặc định 42)
    --ctx-size <n>           kích thước ngữ cảnh (mặc định: min(model, 2048))
    --kv-type <t>            f32 | f16 | q8 | kvbits (mặc định f32)
    --kvbits <path.kvbits>   tệp sidecar MMKV v1 nén KVBits int4 (~2 KB/token ở r=64)
    --kv-mode <m>            strict | shift (mặc định strict)
    --sink-tokens <n>        số token sink giữ đầu khi shift (mặc định 4)
    --prefill-batch <n>      batch prefill 1..=512 (mặc định 256)
    --threads <auto|n>       số luồng tính matvec/matmul (mặc định auto theo nhân vật lý)
    --kernel <k>             auto | scalar | avx2 | avx512 | neon (mặc định auto)
    --pin-threads            ghim luồng tính lên CPU riêng (best-effort)
    --large-pages            gợi ý dùng huge pages cho KV cache (best-effort)
    --device <d>             auto | cpu | gpu (mặc định auto — Hybrid mặc định khi có GPU)
    --gpu-backend <b>        auto | cuda | vulkan | wgpu (mặc định auto)
    --gpu-offload <m>        prefill | all | layers:<n> (mặc định prefill = Hybrid)
    --gpu-min-prompt <n>     số token tối thiểu để auto prefill lên GPU (mặc định 64)
    --gpu-prefill-chunk <n>  chunk prefill GPU 1..=512 chống TDR (mặc định 512)
    --gpu-adapter <pat>      chọn GPU adapter theo index hoặc tên (mặc định tự chọn)
    --gpu                    hiển thị GPU adapter & ước lượng VRAM (lệnh inspect)
    --no-prefetch            bỏ qua mmap prefetch lúc mở file
    --no-repack              tắt repack trọng số CPU (mặc định bật)
    --repack-width <4|8>     chiều rộng tile repack CPU: 4 | 8 | auto (mặc định auto = 4)
    --llamacpp-layout        dùng RoPE interleaved (2i, 2i+1) — chỉ áp dụng cho RoPE;
                             model đã hoán vị Wq/Wk kiểu llama.cpp vẫn có thể không khớp
    --stream / --no-stream   in từng token hay chờ xong (mặc định bật --stream)
    --logits-out <path>      ghi logits thô f32 little-endian ra file
    --tokens <n>             số token decode cho bench (mặc định 128; alias: --n-gen)
    --n-prompt <n>           số token prompt cho bench (mặc định 512)
    --runs <n>               số lượt lặp đo bench thống kê mean ± std & P50/P95/P99 (mặc định 1)
    --warmup <n>             số lượt warmup trước khi đo bench (mặc định tự động: 1 GPU / 0 CPU)
    --csv <path>             ghi thêm 1 dòng kết quả bench vào file CSV
    --json-schema <path>     ràng buộc đầu ra theo file JSON Schema (generate/chat)
    --grammar <path>         ràng buộc đầu ra theo file ngữ pháp GBNF
    --draft-model <path>     mô hình nháp cho Speculative Decoding (generate/bench/serve)
    --draft-ngram <2..=6>    Prompt Lookup N-gram Speculative (0 model nháp, generate/bench/serve)
    --eagle3 <path.eagle3>   sidecar EAGLE-3 1 tầng MMEG v1 (generate/bench/serve)
    --draft-tokens <n>       số token nháp tối đa mỗi lượt 1..=8 (mặc định 4)
    --draft-adaptive         tự động điều chỉnh K theo tỷ lệ chấp nhận
    --host <ip>              địa chỉ lắng nghe serve (mặc định 127.0.0.1)
    --port <n>               cổng HTTP serve (mặc định 8080)
    --parallel <n>           số slot Continuous Batching 1..=16 (mặc định 4)
    --prefill-chunk <n>      số token prefill mỗi tick serve (mặc định 128)
    --max-queue <n>          hàng đợi tối đa serve (mặc định 32; vượt trả 503)
    --max-body-bytes <n>     giới hạn body JSON request (mặc định 4194304 = 4 MiB)
    --read-timeout-ms <n>    timeout đọc socket serve (mặc định 10000 ms)
    --write-timeout-ms <n>   timeout ghi socket/SSE serve (mặc định 30000 ms)
    --max-connections <n>    giới hạn kết nối HTTP đồng thời (mặc định 64; vượt trả 503)
    --http-workers <n>       số luồng worker HTTP cố định (mặc định 0 = auto 4..=64)
    --keep-alive-timeout-ms <n>  thời gian giữ kết nối HTTP/1.1 Keep-Alive (mặc định 5000 ms; 0 = tắt)
    --keep-alive-max-requests <n>  số request tối đa mỗi kết nối Keep-Alive (mặc định 100)
    --request-timeout-ms <n> giới hạn thời gian suy luận mỗi request (mặc định 0 = không giới hạn; quá hạn trả 504)
    --log-json               xuất log sự kiện NDJSON có cấu trúc ra stderr
    --api-key <secret>       bật xác thực Authorization: Bearer trên /v1/*
    --cors-origin <orig>     header Access-Control-Allow-Origin cho CORS
    --metrics                mở endpoint GET /metrics (Prometheus)
    --guardrail <path.json>  nạp tệp quy tắc kiểm soát an toàn đầu ra
    --profile <p>            selftest | 78m (cho lệnh selftest, mặc định selftest)
    --verbose                log metadata và thời gian từng giai đoạn
    -h, --help               trợ giúp
";

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("lỗi: {e}");
            ExitCode::from(e.exit_code() as u8)
        }
    }
}

fn run() -> Result<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("engine v{VERSION}");
        print!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }

    let (cmd, rest) = args.split_first().expect("args không rỗng");
    let opts = Options::parse(rest)?;

    match cmd.as_str() {
        "version" | "--version" | "-V" => {
            println!("acme-engine {VERSION}");
            Ok(ExitCode::SUCCESS)
        }
        "inspect" => cmd_inspect(&opts),
        "selftest" => cmd_selftest(&opts),
        "quantize" => cmd_quantize(&opts),
        "generate" => cmd_generate(&opts),
        "chat" => cmd_chat(&opts),
        "bench" => cmd_bench(&opts),
        "ppl" => cmd_ppl(&opts),
        "parity" => cmd_parity(&opts),
        "profile-kernels" => cmd_profile_kernels(&opts),
        "serve" => cmd_serve(&opts),
        other => Err(AppError::Cli(format!(
            "lệnh không tồn tại: `{other}` (dùng --help)"
        ))),
    }
}

/// Tuỳ chọn dòng lệnh tối giản, không dùng `clap` để giữ 0 proc-macro.
#[derive(Debug)]
struct Options {
    model: Option<String>,
    in_path: Option<String>,
    out: Option<String>,
    quant_type: Option<QuantType>,
    embed_type: Option<EmbedType>,
    plan_path: Option<String>,
    profile_iters: Option<usize>,
    include_f16: bool,
    text: Option<String>,
    text_file: Option<String>,
    json_out: Option<String>,
    parity_ref: Option<String>,
    parity_cand: Option<String>,
    ref_kv_type: Option<KvType>,
    cos_tol: Option<f64>,
    abs_tol: Option<f32>,
    verify: bool,
    prompt: Option<String>,
    system: Option<String>,
    template: Template,
    max_new_tokens: Option<usize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
    ctx_size: Option<usize>,
    kv_type: KvType,
    kvbits_path: Option<String>,
    kv_shift: bool,
    sink_tokens: usize,
    prefill_batch: usize,
    threads: Option<usize>,
    kernel: KernelKind,
    pin_threads: bool,
    large_pages: bool,
    device: DeviceMode,
    gpu_backend: GpuBackend,
    gpu_offload: GpuOffload,
    gpu_min_prompt: usize,
    gpu_prefill_chunk: usize,
    gpu_adapter: Option<String>,
    inspect_gpu: bool,
    no_prefetch: bool,
    no_repack: bool,
    repack_width: RepackWidth,
    llamacpp_layout: bool,
    csv: Option<String>,
    stream: bool,
    logits_out: Option<String>,
    n_prompt: Option<usize>,
    n_gen: Option<usize>,
    runs: usize,
    warmup: Option<usize>,
    profile: Option<String>,
    verbose: bool,
    json_schema: Option<String>,
    grammar: Option<String>,
    draft_model: Option<String>,
    draft_ngram: Option<usize>,
    eagle3: Option<String>,
    draft_tokens: usize,
    draft_adaptive: bool,
    host: String,
    port: u16,
    parallel: usize,
    prefill_chunk: usize,
    max_queue: usize,
    max_body_bytes: usize,
    read_timeout_ms: u64,
    write_timeout_ms: u64,
    max_connections: usize,
    http_workers: usize,
    keep_alive_timeout_ms: u64,
    keep_alive_max_requests: usize,
    request_timeout_ms: u64,
    log_json: bool,
    api_key: Option<String>,
    cors_origin: Option<String>,
    metrics: bool,
    guardrail: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model: None,
            in_path: None,
            out: None,
            quant_type: None,
            embed_type: None,
            plan_path: None,
            profile_iters: None,
            include_f16: false,
            text: None,
            text_file: None,
            json_out: None,
            parity_ref: None,
            parity_cand: None,
            ref_kv_type: None,
            cos_tol: None,
            abs_tol: None,
            verify: false,
            prompt: None,
            system: None,
            template: Template::ChatMl,
            max_new_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repeat_penalty: None,
            seed: None,
            ctx_size: None,
            kv_type: KvType::F32,
            kvbits_path: None,
            kv_shift: false,
            sink_tokens: DEFAULT_SINK_TOKENS,
            prefill_batch: DEFAULT_PREFILL_BATCH,
            threads: None,
            kernel: KernelKind::Auto,
            pin_threads: false,
            large_pages: false,
            device: DeviceMode::Auto,
            gpu_backend: GpuBackend::Auto,
            gpu_offload: GpuOffload::Prefill,
            gpu_min_prompt: DEFAULT_GPU_MIN_PROMPT,
            gpu_prefill_chunk: DEFAULT_GPU_PREFILL_CHUNK,
            gpu_adapter: None,
            inspect_gpu: false,
            no_prefetch: false,
            no_repack: false,
            repack_width: RepackWidth::Auto,
            llamacpp_layout: false,
            csv: None,
            stream: true,
            logits_out: None,
            n_prompt: None,
            n_gen: None,
            runs: 1,
            warmup: None,
            profile: None,
            verbose: false,
            json_schema: None,
            grammar: None,
            draft_model: None,
            draft_ngram: None,
            eagle3: None,
            draft_tokens: DEFAULT_DRAFT_TOKENS,
            draft_adaptive: false,
            host: DEFAULT_HOST.into(),
            port: DEFAULT_PORT,
            parallel: DEFAULT_PARALLEL_SLOTS,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            max_queue: DEFAULT_MAX_QUEUE,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
            write_timeout_ms: DEFAULT_WRITE_TIMEOUT_MS,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            http_workers: DEFAULT_HTTP_WORKERS,
            keep_alive_timeout_ms: DEFAULT_KEEP_ALIVE_TIMEOUT_MS,
            keep_alive_max_requests: DEFAULT_KEEP_ALIVE_MAX_REQUESTS,
            request_timeout_ms: DEFAULT_REQUEST_TIMEOUT_MS,
            log_json: false,
            api_key: None,
            cors_origin: None,
            metrics: false,
            guardrail: None,
        }
    }
}

impl Options {
    fn parse(args: &[String]) -> Result<Self> {
        let mut out = Options::default();
        let mut i = 0;
        while i < args.len() {
            let raw = args[i].as_str();
            let (flag, inline_val) = match raw.split_once('=') {
                Some((k, v)) if k.starts_with("--") => (k, Some(v)),
                _ => (raw, None),
            };

            let take_val = |i: &mut usize| -> Result<String> {
                if let Some(v) = inline_val {
                    *i += 1;
                    Ok(v.to_string())
                } else {
                    let v = next_str(args, *i, flag)?;
                    *i += 2;
                    Ok(v)
                }
            };

            match flag {
                "--verbose" | "-v" => {
                    require_no_inline(flag, inline_val)?;
                    out.verbose = true;
                    i += 1;
                }
                "--stream" => {
                    require_no_inline(flag, inline_val)?;
                    out.stream = true;
                    i += 1;
                }
                "--no-stream" => {
                    require_no_inline(flag, inline_val)?;
                    out.stream = false;
                    i += 1;
                }
                "--verify" => {
                    require_no_inline(flag, inline_val)?;
                    out.verify = true;
                    i += 1;
                }
                "--no-prefetch" => {
                    require_no_inline(flag, inline_val)?;
                    out.no_prefetch = true;
                    i += 1;
                }
                "--no-repack" => {
                    require_no_inline(flag, inline_val)?;
                    out.no_repack = true;
                    i += 1;
                }
                "--repack-width" => {
                    let s = take_val(&mut i)?;
                    out.repack_width = RepackWidth::parse(&s)?;
                }
                "--llamacpp-layout" => {
                    require_no_inline(flag, inline_val)?;
                    out.llamacpp_layout = true;
                    i += 1;
                }
                "--pin-threads" => {
                    require_no_inline(flag, inline_val)?;
                    out.pin_threads = true;
                    i += 1;
                }
                "--large-pages" => {
                    require_no_inline(flag, inline_val)?;
                    out.large_pages = true;
                    i += 1;
                }
                "--gpu" => {
                    require_no_inline(flag, inline_val)?;
                    out.inspect_gpu = true;
                    i += 1;
                }
                "--device" => {
                    let v = take_val(&mut i)?;
                    out.device = DeviceMode::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--device `{v}` không hợp lệ (chọn: auto | cpu | gpu)"
                        ))
                    })?;
                }
                "--gpu-backend" => {
                    let v = take_val(&mut i)?;
                    out.gpu_backend = GpuBackend::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--gpu-backend `{v}` không hợp lệ (chọn: auto | cuda | vulkan | wgpu)"
                        ))
                    })?;
                }
                "--gpu-offload" => {
                    let v = take_val(&mut i)?;
                    out.gpu_offload = GpuOffload::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--gpu-offload `{v}` không hợp lệ (chọn: prefill | all | layers:<n>)"
                        ))
                    })?;
                }
                "--gpu-min-prompt" => {
                    let v = take_val(&mut i)?;
                    out.gpu_min_prompt = parse_usize(flag, &v)?;
                }
                "--gpu-prefill-chunk" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if n == 0 || n > MAX_GPU_PREFILL_CHUNK {
                        return Err(AppError::Cli(format!(
                            "--gpu-prefill-chunk phải nằm trong 1..={MAX_GPU_PREFILL_CHUNK} (nhận {n})"
                        )));
                    }
                    out.gpu_prefill_chunk = n;
                }
                "--gpu-adapter" => out.gpu_adapter = Some(take_val(&mut i)?),
                "--model" | "-m" => out.model = Some(take_val(&mut i)?),
                "--in" | "-i" => out.in_path = Some(take_val(&mut i)?),
                "--out" | "-o" => out.out = Some(take_val(&mut i)?),
                "--csv" => out.csv = Some(take_val(&mut i)?),
                "--type" => {
                    let v = take_val(&mut i)?;
                    out.quant_type = Some(QuantType::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--type `{v}` không hợp lệ (chọn: q8_0 | q4_0 | q5_0 | iq4_nl | q4_k | q4_k_m | q6_k)"
                        ))
                    })?);
                }
                "--embed-type" => {
                    let v = take_val(&mut i)?;
                    out.embed_type = Some(EmbedType::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--embed-type `{v}` không hợp lệ (chọn: f16 | q8_0 | q4_0 | q5_0 | iq4_nl | q6_k)"
                        ))
                    })?);
                }
                "--plan" => out.plan_path = Some(take_val(&mut i)?),
                "--iters" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if n == 0 {
                        return Err(AppError::Cli("--iters phải >= 1".into()));
                    }
                    out.profile_iters = Some(n);
                }
                "--include-f16" => {
                    require_no_inline(flag, inline_val)?;
                    out.include_f16 = true;
                    i += 1;
                }
                "--text" => out.text = Some(take_val(&mut i)?),
                "--text-file" => out.text_file = Some(take_val(&mut i)?),
                "--json-out" => out.json_out = Some(take_val(&mut i)?),
                "--ref" => out.parity_ref = Some(take_val(&mut i)?),
                "--cand" => out.parity_cand = Some(take_val(&mut i)?),
                "--ref-kv-type" => {
                    let v = take_val(&mut i)?;
                    out.ref_kv_type = Some(KvType::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--ref-kv-type `{v}` không hợp lệ (chọn: f32 | f16 | q8 | kvbits)"
                        ))
                    })?);
                }
                "--cos-tol" => {
                    let v = take_val(&mut i)?;
                    let x: f64 = v
                        .parse()
                        .map_err(|_| AppError::Cli(format!("--cos-tol cần số thực, nhận `{v}`")))?;
                    out.cos_tol = Some(x);
                }
                "--abs-tol" => {
                    let v = take_val(&mut i)?;
                    out.abs_tol = Some(parse_f32(flag, &v)?);
                }
                "--kernel" => {
                    let v = take_val(&mut i)?;
                    out.kernel = KernelKind::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--kernel `{v}` không hợp lệ (chọn: auto | scalar | avx2 | avx512 | neon)"
                        ))
                    })?;
                }
                "--kv-type" => {
                    let v = take_val(&mut i)?;
                    out.kv_type = KvType::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--kv-type `{v}` không hợp lệ (chọn: f32 | f16 | q8 | kvbits)"
                        ))
                    })?;
                }
                "--kvbits" => {
                    out.kvbits_path = Some(take_val(&mut i)?);
                    out.kv_type = KvType::KvBits;
                }
                "--kv-mode" => {
                    let v = take_val(&mut i)?;
                    match v.trim().to_ascii_lowercase().as_str() {
                        "strict" => out.kv_shift = false,
                        "shift" => out.kv_shift = true,
                        _ => {
                            return Err(AppError::Cli(format!(
                                "--kv-mode `{v}` không hợp lệ (chọn: strict | shift)"
                            )));
                        }
                    }
                }
                "--sink-tokens" => {
                    let v = take_val(&mut i)?;
                    out.sink_tokens = parse_usize(flag, &v)?;
                }
                "--prefill-batch" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if n == 0 || n > MAX_PREFILL_BATCH {
                        return Err(AppError::Cli(format!(
                            "--prefill-batch phải nằm trong 1..={MAX_PREFILL_BATCH} (nhận {n})"
                        )));
                    }
                    out.prefill_batch = n;
                }
                "--prompt" | "-p" => out.prompt = Some(take_val(&mut i)?),
                "--system" => out.system = Some(take_val(&mut i)?),
                "--logits-out" => out.logits_out = Some(take_val(&mut i)?),
                "--template" => {
                    let v = take_val(&mut i)?;
                    out.template = Template::parse(&v).ok_or_else(|| {
                        AppError::Cli(format!(
                            "--template `{v}` không hợp lệ (chọn: chatml | chatml-think | none)"
                        ))
                    })?;
                }
                "--max-new-tokens" | "--max-tokens" | "-n" => {
                    let v = take_val(&mut i)?;
                    out.max_new_tokens = Some(parse_usize(flag, &v)?);
                }
                "--temperature" => {
                    let v = take_val(&mut i)?;
                    out.temperature = Some(parse_f32(flag, &v)?);
                }
                "--top-k" => {
                    let v = take_val(&mut i)?;
                    out.top_k = Some(parse_usize(flag, &v)?);
                }
                "--top-p" => {
                    let v = take_val(&mut i)?;
                    out.top_p = Some(parse_f32(flag, &v)?);
                }
                "--repeat-penalty" => {
                    let v = take_val(&mut i)?;
                    out.repeat_penalty = Some(parse_f32(flag, &v)?);
                }
                "--seed" => {
                    let v = take_val(&mut i)?;
                    out.seed = Some(parse_u64(flag, &v)?);
                }
                "--ctx-size" => {
                    let v = take_val(&mut i)?;
                    out.ctx_size = Some(parse_usize(flag, &v)?);
                }
                "--threads" => {
                    let v = take_val(&mut i)?;
                    if v.eq_ignore_ascii_case("auto") {
                        out.threads = None;
                    } else {
                        let n = parse_usize(flag, &v)?;
                        if n == 0 {
                            return Err(AppError::Cli("--threads phải >= 1".into()));
                        }
                        out.threads = Some(n);
                    }
                }
                "--n-prompt" => {
                    let v = take_val(&mut i)?;
                    out.n_prompt = Some(parse_usize(flag, &v)?);
                }
                "--tokens" | "--n-gen" => {
                    let v = take_val(&mut i)?;
                    out.n_gen = Some(parse_usize(flag, &v)?);
                }
                "--runs" => {
                    let v = take_val(&mut i)?;
                    let r = parse_usize(flag, &v)?;
                    if r == 0 {
                        return Err(AppError::Cli("--runs phải >= 1".into()));
                    }
                    out.runs = r;
                }
                "--warmup" => {
                    let v = take_val(&mut i)?;
                    out.warmup = Some(parse_usize(flag, &v)?);
                }
                "--profile" => out.profile = Some(take_val(&mut i)?),
                "--json-schema" => out.json_schema = Some(take_val(&mut i)?),
                "--grammar" => out.grammar = Some(take_val(&mut i)?),
                "--draft-model" => out.draft_model = Some(take_val(&mut i)?),
                "--eagle3" => out.eagle3 = Some(take_val(&mut i)?),
                "--draft-ngram" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if !(MIN_NGRAM_N..=MAX_NGRAM_N).contains(&n) {
                        return Err(AppError::Cli(format!(
                            "--draft-ngram phải trong {MIN_NGRAM_N}..={MAX_NGRAM_N} (nhận {n})"
                        )));
                    }
                    out.draft_ngram = Some(n);
                }
                "--draft-tokens" => {
                    let v = take_val(&mut i)?;
                    let k = parse_usize(flag, &v)?;
                    if k == 0 || k > MAX_DRAFT_TOKENS {
                        return Err(AppError::Cli(format!(
                            "--draft-tokens phải trong 1..={MAX_DRAFT_TOKENS} (nhận {k})"
                        )));
                    }
                    out.draft_tokens = k;
                }
                "--draft-adaptive" => {
                    require_no_inline(flag, inline_val)?;
                    out.draft_adaptive = true;
                    i += 1;
                }
                "--host" => out.host = take_val(&mut i)?,
                "--port" => {
                    let v = take_val(&mut i)?;
                    let p = parse_usize(flag, &v)?;
                    out.port = u16::try_from(p)
                        .map_err(|_| AppError::Cli(format!("--port `{p}` vượt quá u16")))?;
                }
                "--parallel" => {
                    let v = take_val(&mut i)?;
                    out.parallel = parse_usize(flag, &v)?;
                }
                "--prefill-chunk" => {
                    let v = take_val(&mut i)?;
                    out.prefill_chunk = parse_usize(flag, &v)?;
                }
                "--max-queue" => {
                    let v = take_val(&mut i)?;
                    out.max_queue = parse_usize(flag, &v)?;
                }
                "--max-body-bytes" => {
                    let v = take_val(&mut i)?;
                    out.max_body_bytes = parse_usize(flag, &v)?;
                }
                "--read-timeout-ms" => {
                    let v = take_val(&mut i)?;
                    out.read_timeout_ms = parse_u64(flag, &v)?;
                }
                "--write-timeout-ms" => {
                    let v = take_val(&mut i)?;
                    let ms = parse_u64(flag, &v)?;
                    if ms < 100 {
                        return Err(AppError::Cli("--write-timeout-ms phải >= 100".into()));
                    }
                    out.write_timeout_ms = ms;
                }
                "--max-connections" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if n == 0 {
                        return Err(AppError::Cli("--max-connections phải >= 1".into()));
                    }
                    out.max_connections = n;
                }
                "--http-workers" => {
                    let v = take_val(&mut i)?;
                    out.http_workers = parse_usize(flag, &v)?;
                }
                "--keep-alive-timeout-ms" => {
                    let v = take_val(&mut i)?;
                    out.keep_alive_timeout_ms = parse_u64(flag, &v)?;
                }
                "--keep-alive-max-requests" => {
                    let v = take_val(&mut i)?;
                    let n = parse_usize(flag, &v)?;
                    if n == 0 {
                        return Err(AppError::Cli("--keep-alive-max-requests phải >= 1".into()));
                    }
                    out.keep_alive_max_requests = n;
                }
                "--request-timeout-ms" => {
                    let v = take_val(&mut i)?;
                    out.request_timeout_ms = parse_u64(flag, &v)?;
                }
                "--log-json" => {
                    require_no_inline(flag, inline_val)?;
                    out.log_json = true;
                    i += 1;
                }
                "--api-key" => out.api_key = Some(take_val(&mut i)?),
                "--cors-origin" => out.cors_origin = Some(take_val(&mut i)?),
                "--metrics" => {
                    require_no_inline(flag, inline_val)?;
                    out.metrics = true;
                    i += 1;
                }
                "--guardrail" => out.guardrail = Some(take_val(&mut i)?),
                other => {
                    return Err(AppError::Cli(format!("tuỳ chọn không nhận ra: `{other}`")));
                }
            }
        }
        Ok(out)
    }

    fn require_model(&self) -> Result<&str> {
        self.model
            .as_deref()
            .ok_or_else(|| AppError::Cli("thiếu --model <đường dẫn .gguf>".into()))
    }

    fn sampler(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature.unwrap_or(DEFAULT_TEMP),
            top_k: self.top_k.unwrap_or(DEFAULT_TOP_K),
            top_p: self.top_p.unwrap_or(DEFAULT_TOP_P),
            repeat_penalty: self.repeat_penalty.unwrap_or(DEFAULT_REPEAT_PENALTY),
            repeat_last_n: DEFAULT_REPEAT_LAST_N,
            seed: self.seed.unwrap_or(DEFAULT_SEED),
        }
    }

    fn kv_mode(&self) -> KvMode {
        if self.kv_shift {
            KvMode::Shift {
                sink_tokens: self.sink_tokens,
            }
        } else {
            KvMode::Strict
        }
    }

    fn session_options(&self) -> SessionOptions {
        SessionOptions {
            threads: self.threads,
            kernel: self.kernel,
            rope_layout: if self.llamacpp_layout {
                RopeLayout::Interleaved
            } else {
                RopeLayout::HalfSplit
            },
            kv_type: self.kv_type,
            kv_mode: self.kv_mode(),
            prefill_batch: self.prefill_batch,
            pin_threads: self.pin_threads,
            large_pages: self.large_pages,
            device: self.device,
            gpu_backend: self.gpu_backend,
            gpu_offload: self.gpu_offload,
            gpu_min_prompt: self.gpu_min_prompt,
            gpu_prefill_chunk: self.gpu_prefill_chunk,
            gpu_adapter: self.gpu_adapter.clone(),
            no_repack: self.no_repack,
            repack_width: self.repack_width,
            kvbits_path: self.kvbits_path.as_deref().map(PathBuf::from),
            kvbits: None,
        }
    }

    fn want_repack_width(&self) -> Option<RepackWidth> {
        if self.no_repack || (self.device == DeviceMode::Gpu && self.gpu_offload == GpuOffload::All)
        {
            None
        } else {
            Some(self.repack_width)
        }
    }
}

fn require_no_inline(flag: &str, inline: Option<&str>) -> Result<()> {
    if inline.is_some() {
        return Err(AppError::Cli(format!("{flag} không nhận giá trị")));
    }
    Ok(())
}

fn next_str(args: &[String], i: usize, flag: &str) -> Result<String> {
    args.get(i + 1)
        .cloned()
        .ok_or_else(|| AppError::Cli(format!("{flag} cần một giá trị")))
}
fn parse_usize(flag: &str, v: &str) -> Result<usize> {
    v.parse()
        .map_err(|_| AppError::Cli(format!("{flag} cần số nguyên không âm, nhận `{v}`")))
}
fn parse_u64(flag: &str, v: &str) -> Result<u64> {
    v.parse()
        .map_err(|_| AppError::Cli(format!("{flag} cần số nguyên không âm, nhận `{v}`")))
}
fn parse_f32(flag: &str, v: &str) -> Result<f32> {
    v.parse()
        .map_err(|_| AppError::Cli(format!("{flag} cần số thực, nhận `{v}`")))
}

fn cmd_selftest(opts: &Options) -> Result<ExitCode> {
    let profile = opts.profile.as_deref().unwrap_or("selftest");
    let out = opts.out.clone().unwrap_or_else(|| {
        if profile.eq_ignore_ascii_case("78m") {
            "parta-78m.gguf".to_string()
        } else {
            "selftest.gguf".to_string()
        }
    });

    let bytes = match profile.to_ascii_lowercase().as_str() {
        "selftest" => acme_engine::testkit::write_selftest_gguf(&out)?,
        "78m" => acme_engine::testkit::write_bench78m_gguf(&out)?,
        other => {
            return Err(AppError::Cli(format!(
                "--profile `{other}` không hợp lệ (chọn: selftest | 78m)"
            )));
        }
    };
    println!("đã ghi {out} ({} byte)", human_count(bytes as u64));
    println!("chạy tiếp: engine inspect --model {out}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_ppl(opts: &Options) -> Result<ExitCode> {
    let model_path = opts.require_model()?;
    let text = match (opts.text.as_deref(), opts.text_file.as_deref()) {
        (Some(t), _) => t.to_string(),
        (None, Some(path)) => std::fs::read_to_string(path).map_err(|source| AppError::Io {
            path: path.to_string(),
            source,
        })?,
        (None, None) => {
            return Err(AppError::Cli("lệnh ppl cần --text hoặc --text-file".into()));
        }
    };
    let (model, bpe, load_ms) = load_model(
        model_path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;
    let max_tokens = opts.max_new_tokens.unwrap_or(256).max(2);
    let mut ids = bpe.encode(&text);
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 2 {
        return Err(AppError::InvalidInput(
            "văn bản ppl cần tối thiểu 2 token sau mã hoá".into(),
        ));
    }
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, ids.len())?;
    let mut sess = Session::with_options(&model, ctx, opts.session_options())?;
    let mut total_nll = 0.0f64;
    let steps = ids.len() - 1;
    for pos in 0..steps {
        let logits = sess.step(ids[pos])?;
        let next = ids[pos + 1] as usize;
        if next >= logits.len() {
            return Err(AppError::Tokenizer(format!(
                "token id {next} vượt vocab {}",
                logits.len()
            )));
        }
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
        let log_prob = ((logits[next] as f64) - max_v) - sum_exp.ln();
        total_nll -= log_prob;
    }
    let mean_nll = total_nll / steps as f64;
    let ppl = mean_nll.exp();
    println!("model      : {model_path}");
    println!(
        "ppl        : {ppl:.4} (nll={mean_nll:.5}, tokens={}/{}, backend={}, load={load_ms:.1} ms)",
        ids.len(),
        steps,
        sess.backend_label()
    );
    if let Some(out_path) = opts.json_out.as_deref() {
        let json = JsonValue::object([
            ("model", JsonValue::String(model_path.to_string())),
            ("tokens", JsonValue::Number(ids.len() as f64)),
            ("scored_steps", JsonValue::Number(steps as f64)),
            ("nll", JsonValue::Number(mean_nll)),
            ("ppl", JsonValue::Number(ppl)),
            (
                "backend",
                JsonValue::String(sess.backend_label().to_string()),
            ),
        ])
        .to_json_string();
        std::fs::write(out_path, json.as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_parity(opts: &Options) -> Result<ExitCode> {
    use acme_engine::kvbits::KvBitsWeights;
    use acme_engine::parity::{run_parity_check, ParityConfig};

    let model_path = opts.require_model()?;
    let (model, bpe, load_ms) = load_model(
        model_path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let ref_kind = opts
        .parity_ref
        .as_deref()
        .unwrap_or("scalar")
        .trim()
        .to_ascii_lowercase();
    let cand_default = if cfg!(feature = "gpu-cuda") {
        "cuda"
    } else if cfg!(feature = "gpu-vulkan") {
        "vulkan"
    } else {
        "cpu"
    };
    let cand_kind = opts
        .parity_cand
        .as_deref()
        .unwrap_or(cand_default)
        .trim()
        .to_ascii_lowercase();

    let n_prompt = opts.n_prompt.unwrap_or(16).max(1);
    let decode_steps = opts.n_gen.unwrap_or(4);
    let prompt_tokens: Vec<u32> = if let Some(ref txt) = opts.prompt {
        let mut t = bpe.encode(txt);
        if t.is_empty() {
            t.push(1.min(model.cfg.vocab.saturating_sub(1) as u32));
        }
        t
    } else {
        (0..n_prompt)
            .map(|i| {
                (((i * 13 + 3) % model.cfg.vocab.max(1)) as u32)
                    .max(1 % model.cfg.vocab.max(1) as u32)
            })
            .collect()
    };

    let ctx = pick_ctx(
        &model.cfg,
        opts.ctx_size,
        prompt_tokens.len() + decode_steps + 4,
    )?;
    let kvbits = if opts.kv_type == KvType::KvBits {
        let kb_path = opts.kvbits_path.as_deref().ok_or_else(|| {
            AppError::Cli("parity với --kv-type kvbits cần kèm --kvbits <path.kvbits>".into())
        })?;
        Some(Arc::new(KvBitsWeights::load(
            Path::new(kb_path),
            &model.cfg,
        )?))
    } else {
        None
    };

    let rope_layout = if opts.llamacpp_layout {
        RopeLayout::Interleaved
    } else {
        RopeLayout::HalfSplit
    };

    let ref_kv_type = opts.ref_kv_type.unwrap_or_else(|| {
        if ref_kind == "cpu" {
            opts.kv_type
        } else {
            KvType::F32
        }
    });
    let ref_opts = match ref_kind.as_str() {
        "scalar" => SessionOptions {
            threads: Some(1),
            kernel: KernelKind::Scalar,
            kv_type: KvType::F32,
            no_repack: true,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "cpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: ref_kv_type,
            no_repack: opts.no_repack,
            repack_width: opts.repack_width,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        other => {
            return Err(AppError::Cli(format!(
                "--ref `{other}` không hợp lệ (chọn: scalar | cpu)"
            )));
        }
    };

    let cand_opts = match cand_kind.as_str() {
        "cpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            repack_width: opts.repack_width,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "cuda" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Cuda,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "vulkan" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "wgpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Wgpu,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        other => {
            return Err(AppError::Cli(format!(
                "--cand `{other}` không hợp lệ (chọn: cpu | cuda | vulkan | wgpu)"
            )));
        }
    };

    let report = run_parity_check(
        &model,
        &ParityConfig {
            ctx,
            prompt_tokens,
            decode_steps,
            cos_tol: opts.cos_tol.unwrap_or(1e-3),
            abs_tol: opts.abs_tol.unwrap_or(5e-2),
            ref_opts,
            cand_opts,
            kvbits,
        },
    )?;

    println!("model      : {model_path} (load={load_ms:.1} ms)");
    print!("{}", report.format_table());

    if let Some(out_path) = opts.json_out.as_deref() {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        std::fs::write(p, report.to_json_string().as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
    }

    if report.passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_profile_kernels(opts: &Options) -> Result<ExitCode> {
    let model_path = opts.require_model()?;
    let report = profile_kernels(&ProfileKernelsConfig {
        model_path: PathBuf::from(model_path),
        device: opts.device,
        gpu_backend: opts.gpu_backend,
        gpu_adapter: opts.gpu_adapter.clone(),
        threads: opts.threads,
        kernel: opts.kernel,
        repack_width: opts.repack_width,
        iters: opts.profile_iters.unwrap_or(80),
        warmup: 12,
        include_f16: if opts.include_f16 { Some(true) } else { None },
    })?;
    let json_text = report.to_json_string();
    if let Some(out_path) = opts.out.as_deref() {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        std::fs::write(p, json_text.as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
        println!(
            "profile     : {} ({}, {} nhóm, {} tensor, include_f16={}) -> {out_path}",
            report.model,
            report.backend,
            report.groups.len(),
            report.tensors.len(),
            report.include_f16
        );
        for (gname, g) in &report.groups {
            let summary = g
                .formats
                .iter()
                .map(|(f, m)| format!("{f}={:.1}us", m.latency_us))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  {gname:<18} ({}x{}): {summary}", g.rows, g.cols);
        }
    } else {
        println!("{json_text}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_quantize(opts: &Options) -> Result<ExitCode> {
    let in_path = opts
        .in_path
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --in <src.gguf>".into()))?;
    let out_path = opts
        .out
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --out <dst.gguf>".into()))?;
    let plan_path = opts.plan_path.as_deref().map(PathBuf::from);
    let target = match opts.quant_type {
        Some(t) => t,
        None if plan_path.is_some() => QuantType::Q4_K_M,
        None => {
            return Err(AppError::Cli(
                "thiếu --type <q8_0|q4_0|q5_0|iq4_nl|q4_k|q4_k_m|q6_k> (hoặc --plan <plan.json>)"
                    .into(),
            ));
        }
    };

    let stats = quantize_gguf(&QuantizeOptions {
        in_path: PathBuf::from(in_path),
        out_path: PathBuf::from(out_path),
        target,
        embed_type: opts.embed_type,
        plan_path: plan_path.clone(),
        verify: opts.verify,
    })?;

    for w in &stats.warnings {
        eprintln!("cảnh báo: {w}");
    }
    let ratio = if stats.dst_bytes > 0 {
        stats.src_bytes as f64 / stats.dst_bytes as f64
    } else {
        0.0
    };
    println!(
        "quantize    : {} -> {} ({:.2}x)",
        human_bytes(stats.src_bytes),
        human_bytes(stats.dst_bytes),
        ratio
    );
    let dist = stats
        .dtype_counts
        .iter()
        .map(|(k, c)| format!("{k}={c}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mode_label = if let Some(ref p) = plan_path {
        format!("plan({})", p.display())
    } else {
        target.name().to_string()
    };
    println!(
        "tensor      : {}/{} lượng tử hoá sang {} (fallback={}; [{dist}])",
        stats.quantized_tensors, stats.total_tensors, mode_label, stats.fallback_tensors,
    );
    println!("thời gian   : {:.1} ms", stats.elapsed_ms);
    if let Some(ref v) = stats.verify {
        println!(
            "verify      : OK ({} tensor, mean_cos={:.6}, worst={} cos={:.6}, max_mean_abs={:.6})",
            v.checked_tensors, v.mean_cosine, v.worst_tensor, v.worst_cosine, v.max_abs_mean
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect(opts: &Options) -> Result<ExitCode> {
    if opts.inspect_gpu && opts.model.is_none() {
        print_gpu_adapters(None);
        return Ok(ExitCode::SUCCESS);
    }
    let path = opts.require_model()?;
    let g = GgufFile::open_with_options(path, !opts.no_prefetch)?;

    println!("== FILE ==");
    println!("đường dẫn   : {}", g.path().display());
    println!("kích thước  : {}", human_bytes(g.file_len() as u64));
    println!("phiên bản   : GGUF v{}", g.version());
    println!("canh lề     : {}", g.alignment());
    println!("dữ liệu từ  : {} byte", g.data_start());
    println!(
        "tensor      : {} ({} kiểu chưa hỗ trợ tính toán)",
        g.tensors().len(),
        g.unsupported_tensor_count()
    );
    println!(
        "tổng dữ liệu: {} / {} phần tử",
        human_bytes(g.total_tensor_bytes()),
        g.total_elements()
    );

    println!();
    println!("== METADATA ({}) ==", g.metadata().len());
    for (k, v) in g.metadata().iter() {
        println!("{k} = {v}");
    }

    println!();
    println!("== KIẾN TRÚC ==");
    match ModelConfig::from_metadata(g.metadata()) {
        Ok(cfg) => {
            println!("{}", cfg.summary());
            println!("nhóm GQA    : {} đầu q / 1 đầu kv", cfg.group_size());
            println!(
                "chiều        : q {} · kv {} · ffn {}",
                cfg.q_width(),
                cfg.kv_width(),
                cfg.ffn_len
            );
            println!("tham số ước : {}", human_count(cfg.est_params()));
            print_ram_estimate(&cfg);
        }
        Err(e) => {
            println!("(không dựng được cấu hình: {e})");
        }
    }

    println!();
    println!("== TENSOR ==");
    println!(
        "{:<34} {:<7} {:<22} {:>12} {:>10}",
        "tên", "kiểu", "shape (PyTorch)", "phần tử", "byte"
    );
    for (name, info) in g.tensors() {
        let shape = format!(
            "[{}]",
            info.dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "{:<34} {:<7} {:<22} {:>12} {:>10}",
            truncate(name, 34),
            info.ty.label(),
            truncate(&shape, 22),
            human_count(info.n_elements()),
            human_bytes(info.nbytes().unwrap_or(0) as u64),
        );
    }

    if g.unsupported_tensor_count() > 0 {
        println!();
        println!(
            "cảnh báo: {} tensor dùng kiểu chưa hỗ trợ — v4 hỗ trợ f32/f16/q8_0/q4_0/q4_k/q6_k.",
            g.unsupported_tensor_count()
        );
    }

    if opts.inspect_gpu {
        let loaded = Model::load_with_options(&g, false).ok();
        println!();
        print_gpu_adapters(loaded.as_ref());
    }

    Ok(ExitCode::SUCCESS)
}

#[cfg(any(feature = "gpu-cuda", feature = "gpu-vulkan", feature = "gpu-wgpu"))]
fn print_gpu_adapters(model: Option<&Model<'_>>) {
    #[cfg(feature = "gpu-cuda")]
    {
        let cu_adapters = acme_engine::gpu_cuda::enumerate_adapters();
        println!("== CUDA ADAPTERS ({}) ==", cu_adapters.len());
        for a in &cu_adapters {
            println!(
                "#{} {} | sm_{} supported={} sms={} total_mem={} max_optin_smem={}B",
                a.index,
                a.name,
                a.sm(),
                a.is_supported(),
                a.sm_count,
                human_bytes(a.total_mem_bytes as u64),
                a.max_optin_smem_bytes
            );
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    {
        let vk_adapters = acme_engine::gpu_vk::enumerate_adapters();
        println!("== VULKAN ADAPTERS ({}) ==", vk_adapters.len());
        for a in &vk_adapters {
            let c = &a.caps;
            println!(
                "#{} {} | vk={} type={} coopmat={} f16={} dp4a={} wave={}..{} lds_bytes={} max_buf={} uma_rebar={}",
                a.index,
                a.name,
                a.api_version_str,
                a.device_type,
                c.coopmat_16x16x16_f16_f32,
                c.has_f16_int8,
                c.has_dp4a_signed && c.has_dp4a_mixed,
                c.min_subgroup_size,
                c.max_subgroup_size,
                c.max_shared_mem_bytes,
                human_bytes(c.max_storage_buffer_range),
                c.is_uma_or_rebar
            );
        }
    }
    #[cfg(feature = "gpu-wgpu")]
    {
        let adapters = acme_engine::gpu::enumerate_adapters();
        println!("== WGPU ADAPTERS ({}) ==", adapters.len());
        for a in &adapters {
            println!(
                "#{} {} | backend={} type={} max_bind={} max_buf={} subgroups={}",
                a.index,
                a.name,
                a.backend,
                a.device_type,
                human_bytes(a.max_binding_size),
                human_bytes(a.max_buffer_size),
                a.has_subgroups
            );
        }
    }
    if let Some(m) = model {
        let ctx = m.cfg.n_ctx.min(DEFAULT_CTX_CAP);
        println!("-- Ước lượng VRAM (ctx={ctx}) --");
        for kv_ty in [KvType::F32, KvType::F16, KvType::Q8] {
            let hyb =
                acme_engine::gpu_backend::estimate_vram_bytes(m, m.cfg.n_layers, false, kv_ty, ctx)
                    .unwrap_or(0);
            let full =
                acme_engine::gpu_backend::estimate_vram_bytes(m, m.cfg.n_layers, true, kv_ty, ctx)
                    .unwrap_or(0);
            println!(
                "  kv={:<3}: hybrid(prefill)={} | full-gpu(all)={}",
                kv_ty.name(),
                human_bytes(hyb),
                human_bytes(full)
            );
        }
    }
}

#[cfg(not(any(feature = "gpu-cuda", feature = "gpu-vulkan", feature = "gpu-wgpu")))]
fn print_gpu_adapters(_model: Option<&Model<'_>>) {
    println!("== GPU ADAPTERS ==");
    println!("(binary chưa biên dịch với `--features gpu-cuda`, `--features gpu-vulkan` hoặc `--features gpu-wgpu`)");
}

fn print_ram_estimate(cfg: &ModelConfig) {
    let ctx = cfg.n_ctx.min(DEFAULT_CTX_CAP);
    let f32_bytes = std::mem::size_of::<f32>();
    let kv = 2 * cfg.n_layers * ctx * cfg.kv_width() * f32_bytes;
    let weights_f32 = cfg.est_params() as usize * f32_bytes;
    println!("RAM KV cache: {} (ctx={ctx}, f32)", human_bytes(kv as u64));
    println!(
        "RAM f32 ướm : {} (trọng số) + {} (KV)",
        human_bytes(weights_f32 as u64),
        human_bytes(kv as u64)
    );
}

fn cmd_generate(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let prompt = opts
        .prompt
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --prompt".into()))?;
    let max_new_tokens = opts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);

    let (model, bpe, _) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let ids = if opts.template == Template::None {
        let mut raw = bpe.encode(prompt);
        if raw.is_empty() {
            raw.push(bpe.bos);
        }
        raw
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = opts.system.as_deref().filter(|s| !s.is_empty()) {
            msgs.push(Message::system(sys));
        }
        msgs.push(Message::user(prompt));
        encode_chat(&bpe, &msgs, opts.template)
    };

    let need = match opts.kv_mode() {
        KvMode::Strict => ids.len() + max_new_tokens,
        KvMode::Shift { sink_tokens } => sink_tokens + 2,
    };
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, need)?;
    if opts.verbose {
        eprintln!(
            "prompt: {} token, ctx: {ctx}, max_new_tokens: {max_new_tokens}, kv: {}/{}",
            ids.len(),
            opts.kv_type.name(),
            opts.kv_mode().name()
        );
    }

    let grammar_tmpl = load_cli_grammar(opts)?;
    let trie = grammar_tmpl.as_ref().map(|_| VocabTrie::from_bpe(&bpe));
    let compiled_grammar = match (grammar_tmpl, trie.as_ref()) {
        (Some(g), Some(tr)) => Some(Arc::new(CompiledGrammar::compile(g, tr)?)),
        _ => None,
    };

    let spec_modes = usize::from(opts.draft_model.is_some())
        + usize::from(opts.draft_ngram.is_some())
        + usize::from(opts.eagle3.is_some());
    if spec_modes > 1 {
        return Err(AppError::Cli(
            "chỉ được chọn 1 trong 3: --draft-model, --draft-ngram hoặc --eagle3".into(),
        ));
    }

    if let Some(ref draft_path) = opts.draft_model {
        let (draft_model, draft_bpe, _) = load_model(
            draft_path,
            !opts.no_prefetch,
            opts.want_repack_width(),
            opts.verbose,
        )?;
        check_vocab_compatibility(&draft_bpe, &bpe)?;
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut draft_sess = Session::with_options(&draft_model, ctx, opts.session_options())?;
        let mut sampler_d = Sampler::new(draft_model.cfg.vocab, opts.sampler());
        let mut sampler_t = Sampler::new(model.cfg.vocab, opts.sampler());
        let mut runner = SpeculativeRunner::new(
            SpeculativeConfig {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut draft_sess,
                &mut target_sess,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sampler_d,
                &mut sampler_t,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative: {} token / {:.2}s = {:.2} tok/s (accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ngram_n) = opts.draft_ngram {
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut sampler_t = Sampler::new(model.cfg.vocab, opts.sampler());
        let mut runner = PromptLookupRunner::new(
            PromptLookupConfig {
                max_ngram: ngram_n,
                min_ngram: ngram_n.min(3),
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut target_sess,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sampler_t,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative(ngram={ngram_n}): {} token / {:.2}s = {:.2} tok/s (hits={}, misses={}, drafted={}, accepted={}, accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.lookup_hits,
                runner.stats.lookup_misses,
                runner.stats.drafted,
                runner.stats.accepted,
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ref e3_path) = opts.eagle3 {
        let e3_weights = Eagle3Weights::load(Path::new(e3_path), &model.cfg)?;
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut sd = Sampler::new(e3_weights.draft_vocab, opts.sampler());
        let mut st = Sampler::new(model.cfg.vocab, opts.sampler());
        let mut runner = Eagle3Runner::new(
            Eagle3Config {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
            e3_weights.draft_vocab,
        )?;
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut target_sess,
                &e3_weights,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sd,
                &mut st,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative(eagle3): {} token / {:.2}s = {:.2} tok/s (drafted={}, accepted={}, accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.drafted,
                runner.stats.accepted,
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    let mut session = Session::with_options(&model, ctx, opts.session_options())?;
    if opts.verbose {
        eprintln!("backend: {}", session.backend_label());
        if let Some(reason) = session.gpu_fallback_reason() {
            eprintln!("gpu_fallback: {reason}");
        }
    }
    if opts.verbose && opts.large_pages {
        eprintln!("large_pages: {}", session.large_pages_applied());
    }
    let mut sampler = Sampler::new(model.cfg.vocab, opts.sampler());

    let t0 = Instant::now();
    session.prefill(&ids)?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.verbose {
        eprintln!("prefill: {} token, {:.1} ms", ids.len(), prefill_ms);
    }

    let mut gm = match (&compiled_grammar, &trie) {
        (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
        _ => None,
    };
    let g_pair = match (gm.as_mut(), trie.as_ref()) {
        (Some(g), Some(tr)) => Some((g, tr)),
        _ => None,
    };

    let t1 = Instant::now();
    let stats = decode_loop(
        &mut session,
        &bpe,
        &mut sampler,
        max_new_tokens,
        ctx,
        opts.stream,
        opts.verbose,
        None,
        g_pair,
        opts.logits_out.is_some(),
    )?;
    let decode_s = t1.elapsed().as_secs_f64();

    if let Some(logits_path) = opts.logits_out.as_deref() {
        write_logits_f32(logits_path, session.logits())?;
    }

    if opts.verbose {
        let prefill_s = prefill_ms / 1000.0;
        eprintln!(
            "prefill: {} token / {:.2}s = {:.2} tok/s",
            ids.len(),
            prefill_s,
            ids.len() as f64 / prefill_s.max(1e-9)
        );
        if stats.generated > 0 {
            eprintln!(
                "decode : {} token / {decode_s:.2}s = {:.2} tok/s",
                stats.generated,
                stats.generated as f64 / decode_s.max(1e-9)
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_chat(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let max_new_tokens = opts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let (model, bpe, _) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;
    let min_chat_ctx = if opts.ctx_size.is_some() {
        opts.sink_tokens + 2
    } else {
        DEFAULT_CHAT_RESERVE.min(model.cfg.n_ctx)
    };
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, min_chat_ctx)?;
    let template = opts.template;

    let mut session = Session::with_options(&model, ctx, opts.session_options())?;
    eprintln!(
        "{} [threads={}, backend={}, kv={}, mode={}]",
        model.cfg.summary(),
        session.threads(),
        session.backend_label(),
        session.kv_type().name(),
        session.kv_mode().name(),
    );
    if opts.verbose {
        if let Some(reason) = session.gpu_fallback_reason() {
            eprintln!("gpu_fallback: {reason}");
        }
    }
    eprintln!("ctx={ctx}. Gõ câu hỏi rồi Enter. /exit để thoát, /reset để xoá lịch sử.");
    eprintln!();

    let mut sampler = Sampler::new(model.cfg.vocab, opts.sampler());
    let mut has_system = false;
    let stdin = std::io::stdin();

    let grammar_tmpl = load_cli_grammar(opts)?;
    let trie = grammar_tmpl.as_ref().map(|_| VocabTrie::from_bpe(&bpe));
    let compiled_grammar = match (grammar_tmpl, trie.as_ref()) {
        (Some(g), Some(tr)) => Some(Arc::new(CompiledGrammar::compile(g, tr)?)),
        _ => None,
    };

    loop {
        eprint!("> ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                eprintln!();
                break;
            }
            Err(e) => {
                return Err(AppError::Io {
                    path: "<stdin>".into(),
                    source: e,
                });
            }
        }
        let line = line.trim_end_matches(['\n', '\r']).trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" => break,
            "/reset" => {
                session.reset();
                sampler.reset(opts.seed.unwrap_or(DEFAULT_SEED));
                has_system = false;
                eprintln!("[đã xoá lịch sử]");
                continue;
            }
            _ => {}
        }

        // Giữ nguyên KV cache giữa các lượt: chỉ mã hoá phần hội thoại mới của lượt này.
        let mut turn_msgs = Vec::new();
        if !has_system {
            if let Some(sys) = opts.system.as_deref().filter(|s| !s.is_empty()) {
                turn_msgs.push(Message::system(sys));
            }
        }
        turn_msgs.push(Message::user(line.to_string()));
        let turn_ids = encode_chat(&bpe, &turn_msgs, template);

        if matches!(session.kv_mode(), KvMode::Strict) && session.pos() + turn_ids.len() >= ctx {
            let err = AppError::ContextOverflow {
                pos: session.pos() + turn_ids.len(),
                ctx,
            };
            eprintln!("lỗi: {err} (gõ /reset để bắt đầu hội thoại mới)");
            continue;
        }

        let t0 = Instant::now();
        session.prefill(&turn_ids)?;
        has_system = true;
        if opts.verbose {
            eprintln!(
                "prefill: {} token, {:.1} ms (pos={}/{ctx}, shifts={})",
                turn_ids.len(),
                t0.elapsed().as_secs_f64() * 1000.0,
                session.pos(),
                session.shift_count()
            );
        }

        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let g_pair = match (gm.as_mut(), trie.as_ref()) {
            (Some(g), Some(tr)) => Some((g, tr)),
            _ => None,
        };
        let stats = decode_loop(
            &mut session,
            &bpe,
            &mut sampler,
            max_new_tokens,
            ctx,
            opts.stream,
            opts.verbose,
            None,
            g_pair,
            false,
        )?;

        // Đóng lượt assistant trong KV cache để lượt kế tiếp chỉ cần nối user mới.
        let is_shift = matches!(session.kv_mode(), KvMode::Shift { .. });
        if stats.stopped_on_eos && (is_shift || session.pos() + 2 <= ctx) {
            let closing = match template {
                Template::ChatMl | Template::ChatMlThink => "<|im_end|>\n",
                Template::None => "\n",
            };
            for tok in bpe.encode(closing) {
                if is_shift || session.pos() < ctx {
                    session.step(tok)?;
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

struct DecodeStats {
    generated: usize,
    stopped_on_eos: bool,
}

#[allow(clippy::too_many_arguments)]
fn decode_loop(
    session: &mut Session<'_, '_>,
    bpe: &Bpe,
    sampler: &mut Sampler,
    max_new_tokens: usize,
    ctx: usize,
    stream: bool,
    verbose: bool,
    mut record_ids: Option<&mut Vec<u32>>,
    mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
    keep_logits: bool,
) -> Result<DecodeStats> {
    let mut recent: Vec<u32> = Vec::with_capacity(max_new_tokens.min(DEFAULT_REPEAT_LAST_N));
    let mut pending: Vec<u8> = Vec::new();
    let mut buffered = String::new();
    let mut out = std::io::stdout().lock();

    let mut generated = 0usize;
    let mut stopped_on_eos = false;
    let t_start = Instant::now();
    let mask_init = match grammar.as_mut() {
        Some((g, tr)) => g.compute_mask(tr)?,
        None => None,
    };
    let mut next = sampler.sample_with_mask(session.logits(), &recent, mask_init)?;
    if let Some((g, _)) = grammar.as_mut() {
        g.advance_token(bpe, next)?;
    }

    for i in 0..max_new_tokens {
        if bpe.is_stop(next) {
            stopped_on_eos = true;
            break;
        }
        if verbose {
            eprintln!(
                "decode: token {} @ {:.1} ms",
                i + 1,
                t_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        let piece = bpe.decode_one(next, &mut pending);
        if !piece.is_empty() {
            if stream {
                let _ = out.write_all(piece.as_bytes());
                let _ = out.flush();
            } else {
                buffered.push_str(&piece);
            }
        }
        recent.push(next);
        if let Some(ref mut ids) = record_ids {
            ids.push(next);
        }
        generated += 1;

        if matches!(session.kv_mode(), KvMode::Strict) && session.pos() >= ctx {
            break;
        }
        let mask_next = match grammar.as_mut() {
            Some((g, tr)) => g.compute_mask(tr)?,
            None => None,
        };
        next = session.step_sample(next, sampler, &recent, mask_next, keep_logits)?;
        if let Some((g, _)) = grammar.as_mut() {
            g.advance_token(bpe, next)?;
        }
    }

    let tail = bpe.flush_pending(&mut pending);
    if !tail.is_empty() {
        if stream {
            let _ = out.write_all(tail.as_bytes());
        } else {
            buffered.push_str(&tail);
        }
    }
    if !stream && !buffered.is_empty() {
        let _ = out.write_all(buffered.as_bytes());
    }
    let _ = out.write_all(b"\n");
    let _ = out.flush();

    Ok(DecodeStats {
        generated,
        stopped_on_eos,
    })
}

fn load_cli_grammar(opts: &Options) -> Result<Option<Grammar>> {
    if opts.json_schema.is_some() && opts.grammar.is_some() {
        return Err(AppError::Cli(
            "không thể truyền đồng thời --json-schema và --grammar".into(),
        ));
    }
    if let Some(ref p) = opts.json_schema {
        let raw = std::fs::read_to_string(p).map_err(|source| AppError::Io {
            path: p.clone(),
            source,
        })?;
        let val = parse_json(&raw)?;
        return Ok(Some(compile_json_schema(&val)?));
    }
    if let Some(ref p) = opts.grammar {
        let raw = std::fs::read_to_string(p).map_err(|source| AppError::Io {
            path: p.clone(),
            source,
        })?;
        return Ok(Some(parse_gbnf(&raw)?));
    }
    Ok(None)
}

fn cmd_serve(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let model_path = PathBuf::from(path);
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("acme-model")
        .to_string();
    let total_ctx = opts.ctx_size.unwrap_or(DEFAULT_SERVER_CTX);
    let mut cfg = ServerConfig::with_defaults(model_path, model_name);
    cfg.host = opts.host.clone();
    cfg.port = opts.port;
    cfg.draft_model_path = opts.draft_model.as_ref().map(PathBuf::from);
    cfg.draft_ngram = opts.draft_ngram;
    cfg.eagle3_path = opts.eagle3.as_ref().map(PathBuf::from);
    cfg.draft_cfg = SpeculativeConfig {
        k_draft: opts.draft_tokens,
        adaptive: opts.draft_adaptive,
    };
    cfg.parallel = opts.parallel;
    cfg.total_ctx = total_ctx;
    cfg.prefill_chunk = opts.prefill_chunk;
    cfg.max_queue = opts.max_queue;
    cfg.max_body_bytes = opts.max_body_bytes;
    cfg.read_timeout_ms = opts.read_timeout_ms;
    cfg.write_timeout_ms = opts.write_timeout_ms;
    cfg.max_connections = opts.max_connections;
    cfg.http_workers = opts.http_workers;
    cfg.keep_alive_timeout_ms = opts.keep_alive_timeout_ms;
    cfg.keep_alive_max_requests = opts.keep_alive_max_requests;
    cfg.request_timeout_ms = opts.request_timeout_ms;
    cfg.log_json = opts.log_json;
    cfg.api_key = opts.api_key.clone();
    cfg.cors_origin = opts.cors_origin.clone();
    cfg.enable_metrics = opts.metrics;
    cfg.guardrail_path = opts.guardrail.as_ref().map(PathBuf::from);
    cfg.template = opts.template;
    cfg.default_max_tokens = opts.max_new_tokens;
    cfg.session_opts = opts.session_options();

    let log_json = opts.log_json;
    let server = start_server(cfg)?;
    if !log_json {
        eprintln!(
            "engine serve v{VERSION}: đang lắng nghe tại http://{} [model={}, backend={}, slots={}, slot_ctx={}]",
            server.addr,
            server.summary.model_name,
            server.summary.device_label,
            server.summary.parallel,
            server.summary.slot_ctx
        );
    }
    loop {
        std::thread::sleep(Duration::from_secs(60));
    }
}

fn cmd_bench(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let (model, bpe, load_ms) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let spec_modes = usize::from(opts.draft_model.is_some())
        + usize::from(opts.draft_ngram.is_some())
        + usize::from(opts.eagle3.is_some());
    if spec_modes > 1 {
        return Err(AppError::Cli(
            "chỉ được chọn 1 trong 3: --draft-model, --draft-ngram hoặc --eagle3".into(),
        ));
    }

    if let Some(ref draft_path) = opts.draft_model {
        let (draft_model, draft_bpe, _) = load_model(
            draft_path,
            !opts.no_prefetch,
            opts.want_repack_width(),
            opts.verbose,
        )?;
        check_vocab_compatibility(&draft_bpe, &bpe)?;
        let n_prompt = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1);
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut draft_sess = Session::with_options(&draft_model, ctx, opts.session_options())?;
        let prompt_ids: Vec<u32> = (0..n_prompt)
            .map(|i| ((i * 13 + 5) % model.cfg.vocab.max(1)) as u32)
            .collect();

        let t_prefill = Instant::now();
        if prompt_ids.len() > 1 {
            draft_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
            target_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let mut sd = Sampler::new(draft_model.cfg.vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let mut runner = SpeculativeRunner::new(
            SpeculativeConfig {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;

        target_sess.reset();
        draft_sess.reset();
        let t_dec = Instant::now();
        let toks = runner.generate(
            &mut draft_sess,
            &mut target_sess,
            &bpe,
            &prompt_ids,
            n_gen,
            &mut sd,
            &mut st,
            None,
        )?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "spec_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms,
            dtype: format!("{dtype_str}+spec"),
        };
        println!("model      : {path} (draft={draft_path})");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ngram_n) = opts.draft_ngram {
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let (prompt_ids, prompt_kind) = if let Some(ref ptxt) = opts.prompt {
            let mut ids = bpe.encode(ptxt);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            (ids, "user")
        } else if let Some(ref tf) = opts.text_file {
            let raw = std::fs::read_to_string(tf).map_err(|source| AppError::Io {
                path: tf.clone(),
                source,
            })?;
            let mut ids = bpe.encode(&raw);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            (ids, "text-file")
        } else {
            let target_len = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(16);
            let record = "{\"service\":\"acme-engine\",\"backend\":\"vulkan\",\"kv_type\":\"q8\",\"status\":\"ok\",\"note\":\"verified\"}\n";
            let prefix = "Repeat the following JSON records verbatim without changes:\n";
            let mut text = String::from(prefix);
            let mut approx = bpe.encode(&text);
            let rec_toks = bpe.encode(record);
            if rec_toks.len() >= 4 {
                while approx.len() < target_len {
                    let take = (target_len - approx.len()).min(rec_toks.len());
                    approx.extend_from_slice(&rec_toks[..take]);
                }
            } else {
                while approx.len() < target_len {
                    approx.push(bpe.bos);
                }
            }
            let _ = &mut text;
            (approx, "synthetic-repeat")
        };
        let n_prompt = prompt_ids.len();
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let label = target_sess.backend_label();
        let is_gpu = label.contains("cuda") || label.contains("vulkan") || label.contains("wgpu");
        if is_gpu && ctx >= 20 && !prompt_ids.is_empty() {
            let max_w = ctx.saturating_sub(17).max(1);
            let w_len = prompt_ids.len().clamp(1, 256).min(max_w);
            let _ = target_sess.prefill(&prompt_ids[..w_len])?;
            for _ in 0..16.min(n_gen) {
                let _ = target_sess.step_sample(prompt_ids[0], &mut st, &[], None, false)?;
            }
            target_sess.reset();
            st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        }
        let t_prefill = Instant::now();
        if prompt_ids.len() > 1 {
            target_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        target_sess.reset();

        let mut runner = PromptLookupRunner::new(
            PromptLookupConfig {
                max_ngram: ngram_n,
                min_ngram: ngram_n.min(3),
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;
        let t_dec = Instant::now();
        let toks = runner.generate(&mut target_sess, &bpe, &prompt_ids, n_gen, &mut st, None)?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "ngram{ngram_n}_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms,
            dtype: format!("{dtype_str}+ngram"),
        };
        println!("model      : {path} (prompt={prompt_kind}, ngram={ngram_n})");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: hits={} misses={} drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.lookup_hits,
            runner.stats.lookup_misses,
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ref e3_path) = opts.eagle3 {
        let e3_load_t = Instant::now();
        let e3_weights = Eagle3Weights::load(Path::new(e3_path), &model.cfg)?;
        let e3_load_ms = e3_load_t.elapsed().as_secs_f64() * 1e3;
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let prompt_ids = if let Some(ref ptxt) = opts.prompt {
            let mut ids = bpe.encode(ptxt);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            ids
        } else {
            let n_prompt = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1);
            (0..n_prompt)
                .map(|i| (((i * 13 + 5) % model.cfg.vocab.max(1)) as u32).max(1))
                .collect()
        };
        let n_prompt = prompt_ids.len();
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let t_prefill = Instant::now();
        let _ = target_sess.prefill_with_features(&prompt_ids, e3_weights.tap_layers)?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        target_sess.reset();

        let mut sd = Sampler::new(e3_weights.draft_vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let mut runner = Eagle3Runner::new(
            Eagle3Config {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
            e3_weights.draft_vocab,
        )?;
        let t_dec = Instant::now();
        let toks = runner.generate(
            &mut target_sess,
            &e3_weights,
            &bpe,
            &prompt_ids,
            n_gen,
            &mut sd,
            &mut st,
            None,
        )?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "eagle3_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms: load_ms + e3_load_ms,
            dtype: format!("{dtype_str}+eagle3"),
        };
        println!("model      : {path} (eagle3={e3_path}, load={e3_load_ms:.1} ms)");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    let cfg = BenchConfig {
        n_prompt: opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1),
        n_gen: opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN),
        ctx_size: opts.ctx_size,
        threads: opts.threads,
        kernel: opts.kernel,
        rope_layout: if opts.llamacpp_layout {
            RopeLayout::Interleaved
        } else {
            RopeLayout::HalfSplit
        },
        kv_type: opts.kv_type,
        kv_mode: opts.kv_mode(),
        prefill_batch: opts.prefill_batch,
        pin_threads: opts.pin_threads,
        large_pages: opts.large_pages,
        device: opts.device,
        gpu_backend: opts.gpu_backend,
        gpu_offload: opts.gpu_offload,
        gpu_min_prompt: opts.gpu_min_prompt,
        gpu_prefill_chunk: opts.gpu_prefill_chunk,
        gpu_adapter: opts.gpu_adapter.clone(),
        no_repack: opts.no_repack,
        repack_width: opts.repack_width,
        kvbits_path: opts.kvbits_path.as_deref().map(PathBuf::from),
        runs: opts.runs,
        warmup_runs: opts.warmup,
        load_ms,
        dtype: String::new(),
    };
    let summary = run_bench_multi(&model, &bpe, &cfg)?;
    let model_name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);

    println!("model      : {path}");
    println!("config     : {}", model.cfg.summary());
    println!("load       : {:.1} ms", load_ms);
    println!("{}", summary.format_report());
    if let Some(csv_path) = opts.csv.as_deref() {
        let rep = summary.representative();
        append_csv(csv_path, model_name, &rep)?;
        println!("csv        : đã ghi -> {csv_path}");
    }
    if let Some(json_path) = opts.json_out.as_deref() {
        write_bench_json(json_path, model_name, &summary)?;
        println!("json       : đã ghi -> {json_path}");
    }
    Ok(ExitCode::SUCCESS)
}

fn load_model(
    path: &str,
    prefetch: bool,
    repack_width: Option<RepackWidth>,
    verbose: bool,
) -> Result<(Model<'static>, Bpe, f64)> {
    let t0 = Instant::now();
    // Mmap phải sống suốt chương trình → leak có chủ đích (CLI chạy một lần).
    // Khi repack bật, quá trình đóng gói sẽ đọc toàn bộ tensor trọng số nên không cần prefetch mmap trước.
    let effective_prefetch = prefetch && repack_width.is_none();
    let g = Box::new(GgufFile::open_with_options(path, effective_prefetch)?);
    let g: &'static GgufFile = Box::leak(g);
    if verbose {
        eprintln!(
            "gguf: mở {}, {} tensor, {:.1} MB",
            g.path().display(),
            g.tensors().len(),
            g.file_len() as f64 / (1024.0 * 1024.0)
        );
    }
    let model = Model::load_with_repack(g, repack_width)?;
    let bpe = Bpe::from_gguf(g)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if verbose {
        let c = &model.cfg;
        eprintln!(
            "config: {} L={} d={} H={} Hkv={} D={} I={}",
            c.arch, c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.head_dim, c.ffn_len
        );
        eprintln!("load: {:.1} ms", load_ms);
    }
    Ok((model, bpe, load_ms))
}

fn write_logits_f32(path: &str, logits: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(logits));
    for &v in logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).map_err(|source| AppError::Io {
        path: path.to_string(),
        source,
    })
}

fn pick_ctx(cfg: &ModelConfig, requested: Option<usize>, need: usize) -> Result<usize> {
    let cap = requested.unwrap_or_else(|| cfg.n_ctx.min(DEFAULT_CTX_CAP));
    if cap == 0 {
        return Err(AppError::Cli("--ctx-size phải > 0".into()));
    }
    if cap > cfg.n_ctx {
        return Err(AppError::ContextOverflow {
            pos: cap,
            ctx: cfg.n_ctx,
        });
    }
    if need > cap {
        return Err(AppError::ContextOverflow {
            pos: need,
            ctx: cap,
        });
    }
    Ok(cap)
}

fn encode_chat(bpe: &Bpe, history: &[Message], template: Template) -> Vec<u32> {
    let prompt = render(
        history,
        &RenderOptions {
            template,
            add_generation_prompt: true,
            open_thinking: false,
            bos: false,
            eos: false,
        },
    );
    let mut ids = bpe.encode(&prompt);
    if ids.is_empty() {
        ids.push(bpe.bos);
    }
    ids
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < UNITS.len() {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

fn human_count(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push('.');
        }
        out.push(*b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_respects_char_boundaries() {
        assert_eq!(truncate("xin chào", 20), "xin chào");
        assert_eq!(truncate("xin chào bạn", 6), "xin c…");
    }

    #[test]
    fn thousands_separator() {
        assert_eq!(human_count(1), "1");
        assert_eq!(human_count(1000), "1.000");
        assert_eq!(human_count(63_800_000), "63.800.000");
    }

    #[test]
    fn byte_units() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1024), "1.0 KB");
        assert_eq!(human_bytes(1024 * 1024), "1.0 MB");
    }

    #[test]
    fn parses_model_flag_both_forms() {
        let a = Options::parse(&["--model".into(), "x.gguf".into()]).unwrap();
        assert_eq!(a.model.as_deref(), Some("x.gguf"));
        let b = Options::parse(&["--model=y.gguf".into()]).unwrap();
        assert_eq!(b.model.as_deref(), Some("y.gguf"));
    }

    #[test]
    fn parses_spec_cli_flags() {
        let opts = Options::parse(&[
            "--max-new-tokens=64".into(),
            "--template".into(),
            "none".into(),
            "--system".into(),
            "sys".into(),
            "--threads".into(),
            "4".into(),
            "--no-stream".into(),
            "--logits-out".into(),
            "out.bin".into(),
            "--tokens".into(),
            "32".into(),
            "--verbose".into(),
        ])
        .unwrap();
        assert_eq!(opts.max_new_tokens, Some(64));
        assert_eq!(opts.template, Template::None);
        assert_eq!(opts.system.as_deref(), Some("sys"));
        assert_eq!(opts.threads, Some(4));
        assert!(!opts.stream);
        assert_eq!(opts.logits_out.as_deref(), Some("out.bin"));
        assert_eq!(opts.n_gen, Some(32));
        assert!(opts.verbose);
    }

    #[test]
    fn parses_v1_cli_flags() {
        let opts = Options::parse(&[
            "--in".into(),
            "in.gguf".into(),
            "--out".into(),
            "out.gguf".into(),
            "--type".into(),
            "q4_0".into(),
            "--embed-type".into(),
            "q8_0".into(),
            "--verify".into(),
            "--kernel".into(),
            "avx2".into(),
            "--threads".into(),
            "auto".into(),
            "--no-prefetch".into(),
            "--llamacpp-layout".into(),
            "--csv".into(),
            "bench/results.csv".into(),
            "--profile".into(),
            "78m".into(),
        ])
        .unwrap();
        assert_eq!(opts.in_path.as_deref(), Some("in.gguf"));
        assert_eq!(opts.out.as_deref(), Some("out.gguf"));
        assert_eq!(opts.quant_type, Some(QuantType::Q4_0));
        assert_eq!(opts.embed_type, Some(EmbedType::Q8_0));
        assert!(opts.verify);
        assert_eq!(opts.kernel, KernelKind::Avx2);
        assert_eq!(opts.threads, None);
        assert!(opts.no_prefetch);
        assert!(opts.llamacpp_layout);
        assert_eq!(opts.csv.as_deref(), Some("bench/results.csv"));
        assert_eq!(opts.profile.as_deref(), Some("78m"));
        assert!(Options::parse(&["--threads".into(), "0".into()]).is_err());
    }

    #[test]
    fn parses_v2_cli_flags() {
        let opts = Options::parse(&[
            "--type".into(),
            "q4_k_m".into(),
            "--embed-type".into(),
            "q6_k".into(),
            "--kv-type".into(),
            "q8".into(),
            "--kv-mode".into(),
            "shift".into(),
            "--sink-tokens".into(),
            "8".into(),
            "--prefill-batch".into(),
            "16".into(),
            "--kernel".into(),
            "avx512".into(),
            "--pin-threads".into(),
            "--large-pages".into(),
        ])
        .unwrap();
        assert_eq!(opts.quant_type, Some(QuantType::Q4_K_M));
        assert_eq!(opts.embed_type, Some(EmbedType::Q6_K));
        assert_eq!(opts.kv_type, KvType::Q8);
        assert_eq!(opts.kv_mode(), KvMode::Shift { sink_tokens: 8 });
        assert_eq!(opts.prefill_batch, 16);
        assert_eq!(opts.kernel, KernelKind::Avx512);
        assert!(opts.pin_threads);
        assert!(opts.large_pages);
        assert!(Options::parse(&["--prefill-batch".into(), "0".into()]).is_err());
        assert!(Options::parse(&["--prefill-batch".into(), "513".into()]).is_err());
        let rep = Options::parse(&["--no-repack".into()]).unwrap();
        assert!(rep.no_repack);
        assert_eq!(rep.want_repack_width(), None);
        let rw4 = Options::parse(&["--repack-width".into(), "4".into()]).unwrap();
        assert_eq!(rw4.repack_width, RepackWidth::W4);
        let rw8 = Options::parse(&["--repack-width=8".into()]).unwrap();
        assert_eq!(rw8.repack_width, RepackWidth::W8);
        assert!(Options::parse(&["--repack-width".into(), "16".into()]).is_err());
    }

    #[test]
    fn parses_v3_cli_flags() {
        let def = Options::parse(&[]).unwrap();
        assert_eq!(def.device, DeviceMode::Auto);
        assert_eq!(def.gpu_offload, GpuOffload::Prefill);
        assert_eq!(def.gpu_min_prompt, DEFAULT_GPU_MIN_PROMPT);
        assert_eq!(def.gpu_prefill_chunk, DEFAULT_GPU_PREFILL_CHUNK);

        let opts = Options::parse(&[
            "--device".into(),
            "gpu".into(),
            "--gpu-backend".into(),
            "vulkan".into(),
            "--gpu-offload".into(),
            "layers:6".into(),
            "--gpu-min-prompt".into(),
            "32".into(),
            "--gpu-prefill-chunk".into(),
            "128".into(),
            "--gpu-adapter".into(),
            "780M".into(),
            "--gpu".into(),
        ])
        .unwrap();
        assert_eq!(opts.device, DeviceMode::Gpu);
        assert_eq!(opts.gpu_backend, GpuBackend::Vulkan);
        assert_eq!(opts.gpu_offload, GpuOffload::Layers(6));
        assert_eq!(opts.gpu_min_prompt, 32);
        assert_eq!(opts.gpu_prefill_chunk, 128);
        assert_eq!(opts.gpu_adapter.as_deref(), Some("780M"));
        assert!(opts.inspect_gpu);
        assert!(Options::parse(&["--gpu-prefill-chunk".into(), "0".into()]).is_err());
        assert!(Options::parse(&["--gpu-prefill-chunk".into(), "513".into()]).is_err());
        assert!(Options::parse(&["--device".into(), "tpu".into()]).is_err());
        assert!(Options::parse(&["--gpu-offload".into(), "layers:0".into()]).is_err());
    }

    #[test]
    fn parses_v4_cli_flags() {
        let opts = Options::parse(&[
            "--host".into(),
            "0.0.0.0".into(),
            "--port".into(),
            "9090".into(),
            "--parallel".into(),
            "8".into(),
            "--prefill-chunk".into(),
            "64".into(),
            "--max-queue".into(),
            "16".into(),
            "--max-body-bytes".into(),
            "1048576".into(),
            "--read-timeout-ms".into(),
            "5000".into(),
            "--write-timeout-ms".into(),
            "15000".into(),
            "--max-connections".into(),
            "32".into(),
            "--http-workers".into(),
            "8".into(),
            "--keep-alive-timeout-ms".into(),
            "2500".into(),
            "--keep-alive-max-requests".into(),
            "50".into(),
            "--request-timeout-ms".into(),
            "12000".into(),
            "--log-json".into(),
            "--api-key".into(),
            "secret-k".into(),
            "--cors-origin".into(),
            "*".into(),
            "--metrics".into(),
            "--guardrail".into(),
            "rules.json".into(),
            "--json-schema".into(),
            "schema.json".into(),
            "--draft-model".into(),
            "draft.gguf".into(),
            "--draft-tokens".into(),
            "6".into(),
            "--draft-adaptive".into(),
        ])
        .unwrap();
        assert_eq!(opts.host, "0.0.0.0");
        assert_eq!(opts.port, 9090);
        assert_eq!(opts.parallel, 8);
        assert_eq!(opts.prefill_chunk, 64);
        assert_eq!(opts.max_queue, 16);
        assert_eq!(opts.max_body_bytes, 1_048_576);
        assert_eq!(opts.read_timeout_ms, 5000);
        assert_eq!(opts.write_timeout_ms, 15000);
        assert_eq!(opts.max_connections, 32);
        assert_eq!(opts.http_workers, 8);
        assert_eq!(opts.keep_alive_timeout_ms, 2500);
        assert_eq!(opts.keep_alive_max_requests, 50);
        assert_eq!(opts.request_timeout_ms, 12000);
        assert!(opts.log_json);
        assert!(Options::parse(&["--keep-alive-max-requests".into(), "0".into()]).is_err());
        assert_eq!(opts.api_key.as_deref(), Some("secret-k"));
        assert!(Options::parse(&["--max-connections".into(), "0".into()]).is_err());
        assert!(Options::parse(&["--write-timeout-ms".into(), "50".into()]).is_err());
        let br =
            Options::parse(&["--runs".into(), "5".into(), "--warmup".into(), "2".into()]).unwrap();
        assert_eq!(br.runs, 5);
        assert_eq!(br.warmup, Some(2));
        assert!(Options::parse(&["--runs".into(), "0".into()]).is_err());
        assert_eq!(opts.cors_origin.as_deref(), Some("*"));
        assert!(opts.metrics);
        assert_eq!(opts.guardrail.as_deref(), Some("rules.json"));
        assert_eq!(opts.json_schema.as_deref(), Some("schema.json"));
        assert_eq!(opts.draft_model.as_deref(), Some("draft.gguf"));
        assert_eq!(opts.draft_tokens, 6);
        assert!(opts.draft_adaptive);
        assert!(Options::parse(&["--draft-tokens".into(), "0".into()]).is_err());
        assert!(Options::parse(&["--draft-tokens".into(), "9".into()]).is_err());
    }
}
