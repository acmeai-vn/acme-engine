//! CLI usage text, `Options` struct, and argument parsing.

use std::path::PathBuf;

use acme_engine::gpu_config::{
    DeviceMode, GpuBackend, GpuOffload, DEFAULT_GPU_MIN_PROMPT, DEFAULT_GPU_PREFILL_CHUNK,
    MAX_GPU_PREFILL_CHUNK,
};
use acme_engine::kv_cache::{KvMode, KvType, DEFAULT_SINK_TOKENS};
use acme_engine::model::repack::RepackWidth;
use acme_engine::ops::{KernelKind, RopeLayout, DEFAULT_PREFILL_BATCH, MAX_PREFILL_BATCH};
use acme_engine::quantize::{EmbedType, QuantType};
use acme_engine::server::http::{
    DEFAULT_HOST, DEFAULT_HTTP_WORKERS, DEFAULT_KEEP_ALIVE_MAX_REQUESTS,
    DEFAULT_KEEP_ALIVE_TIMEOUT_MS, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_CONNECTIONS, DEFAULT_PORT,
    DEFAULT_READ_TIMEOUT_MS, DEFAULT_WRITE_TIMEOUT_MS,
};
use acme_engine::server::routes::DEFAULT_REQUEST_TIMEOUT_MS;
use acme_engine::server::scheduler::{
    DEFAULT_MAX_QUEUE, DEFAULT_PARALLEL_SLOTS, DEFAULT_PREFILL_CHUNK,
};
use acme_engine::speculative::{DEFAULT_DRAFT_TOKENS, MAX_DRAFT_TOKENS, MAX_NGRAM_N, MIN_NGRAM_N};
use acme_engine::tokenizer::Template;
use acme_engine::{AppError, Result, SamplerConfig, SessionOptions};

use super::{
    DEFAULT_REPEAT_LAST_N, DEFAULT_REPEAT_PENALTY, DEFAULT_SEED, DEFAULT_TEMP, DEFAULT_TOP_K,
    DEFAULT_TOP_P,
};

pub const USAGE: &str = "\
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
    --template <t>           auto | chatml | chatml-think | llama2 | mistral | gemma | none (mặc định auto)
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
    --kv-paged / --no-kv-paged  bật/tắt PagedAttention KV block pool cho serve (mặc định bật)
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

#[derive(Debug)]
pub(crate) struct Options {
    pub(crate) model: Option<String>,
    pub(crate) in_path: Option<String>,
    pub(crate) out: Option<String>,
    pub(crate) quant_type: Option<QuantType>,
    pub(crate) embed_type: Option<EmbedType>,
    pub(crate) plan_path: Option<String>,
    pub(crate) profile_iters: Option<usize>,
    pub(crate) include_f16: bool,
    pub(crate) text: Option<String>,
    pub(crate) text_file: Option<String>,
    pub(crate) json_out: Option<String>,
    pub(crate) parity_ref: Option<String>,
    pub(crate) parity_cand: Option<String>,
    pub(crate) ref_kv_type: Option<KvType>,
    pub(crate) cos_tol: Option<f64>,
    pub(crate) abs_tol: Option<f32>,
    pub(crate) verify: bool,
    pub(crate) prompt: Option<String>,
    pub(crate) system: Option<String>,
    pub(crate) template: Template,
    pub(crate) max_new_tokens: Option<usize>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_k: Option<usize>,
    pub(crate) top_p: Option<f32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) ctx_size: Option<usize>,
    pub(crate) kv_type: KvType,
    pub(crate) kvbits_path: Option<String>,
    pub(crate) kv_shift: bool,
    pub(crate) sink_tokens: usize,
    pub(crate) prefill_batch: usize,
    pub(crate) threads: Option<usize>,
    pub(crate) kernel: KernelKind,
    pub(crate) pin_threads: bool,
    pub(crate) large_pages: bool,
    pub(crate) device: DeviceMode,
    pub(crate) gpu_backend: GpuBackend,
    pub(crate) gpu_offload: GpuOffload,
    pub(crate) gpu_min_prompt: usize,
    pub(crate) gpu_prefill_chunk: usize,
    pub(crate) gpu_adapter: Option<String>,
    pub(crate) inspect_gpu: bool,
    pub(crate) no_prefetch: bool,
    pub(crate) no_repack: bool,
    pub(crate) repack_width: RepackWidth,
    pub(crate) llamacpp_layout: bool,
    pub(crate) csv: Option<String>,
    pub(crate) stream: bool,
    pub(crate) logits_out: Option<String>,
    pub(crate) n_prompt: Option<usize>,
    pub(crate) n_gen: Option<usize>,
    pub(crate) runs: usize,
    pub(crate) warmup: Option<usize>,
    pub(crate) profile: Option<String>,
    pub(crate) verbose: bool,
    pub(crate) json_schema: Option<String>,
    pub(crate) grammar: Option<String>,
    pub(crate) draft_model: Option<String>,
    pub(crate) draft_ngram: Option<usize>,
    pub(crate) eagle3: Option<String>,
    pub(crate) draft_tokens: usize,
    pub(crate) draft_adaptive: bool,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) parallel: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) max_queue: usize,
    pub(crate) max_body_bytes: usize,
    pub(crate) read_timeout_ms: u64,
    pub(crate) write_timeout_ms: u64,
    pub(crate) max_connections: usize,
    pub(crate) http_workers: usize,
    pub(crate) keep_alive_timeout_ms: u64,
    pub(crate) keep_alive_max_requests: usize,
    pub(crate) request_timeout_ms: u64,
    pub(crate) log_json: bool,
    pub(crate) api_key: Option<String>,
    pub(crate) cors_origin: Option<String>,
    pub(crate) metrics: bool,
    pub(crate) guardrail: Option<String>,
    pub(crate) kv_paged: bool,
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
            template: Template::Auto,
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
            kv_paged: true,
        }
    }
}

impl Options {
    pub(crate) fn parse(args: &[String]) -> Result<Self> {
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
                "--kv-paged" => {
                    require_no_inline(flag, inline_val)?;
                    out.kv_paged = true;
                    i += 1;
                }
                "--no-kv-paged" => {
                    require_no_inline(flag, inline_val)?;
                    out.kv_paged = false;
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
                            "--template `{v}` không hợp lệ (chọn: auto | chatml | chatml-think | llama2 | mistral | gemma | none)"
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

    pub(crate) fn require_model(&self) -> Result<&str> {
        self.model
            .as_deref()
            .ok_or_else(|| AppError::Cli("thiếu --model <đường dẫn .gguf>".into()))
    }

    pub(crate) fn sampler(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature.unwrap_or(DEFAULT_TEMP),
            top_k: self.top_k.unwrap_or(DEFAULT_TOP_K),
            top_p: self.top_p.unwrap_or(DEFAULT_TOP_P),
            repeat_penalty: self.repeat_penalty.unwrap_or(DEFAULT_REPEAT_PENALTY),
            repeat_last_n: DEFAULT_REPEAT_LAST_N,
            seed: self.seed.unwrap_or(DEFAULT_SEED),
        }
    }

    pub(crate) fn kv_mode(&self) -> KvMode {
        if self.kv_shift {
            KvMode::Shift {
                sink_tokens: self.sink_tokens,
            }
        } else {
            KvMode::Strict
        }
    }

    pub(crate) fn session_options(&self) -> SessionOptions {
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

    pub(crate) fn want_repack_width(&self) -> Option<RepackWidth> {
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

#[cfg(test)]
mod tests {
    use super::super::{human_bytes, human_count, truncate};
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
        let def_p = Options::parse(&[]).unwrap();
        assert!(def_p.kv_paged);
        let no_p = Options::parse(&["--no-kv-paged".into()]).unwrap();
        assert!(!no_p.kv_paged);
        let on_p = Options::parse(&["--no-kv-paged".into(), "--kv-paged".into()]).unwrap();
        assert!(on_p.kv_paged);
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

    #[test]
    fn parses_sentencepiece_and_auto_templates() {
        assert_eq!(Options::default().template, Template::Auto);
        for (raw, expected) in [
            ("auto", Template::Auto),
            ("chatml", Template::ChatMl),
            ("chatml-think", Template::ChatMlThink),
            ("llama2", Template::Llama2),
            ("mistral", Template::Mistral),
            ("gemma", Template::Gemma),
            ("none", Template::None),
        ] {
            let o = Options::parse(&["--template".into(), raw.into()]).unwrap();
            assert_eq!(o.template, expected, "flag={raw}");
        }
        assert!(Options::parse(&["--template".into(), "unknown".into()]).is_err());
    }
}
