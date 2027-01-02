//! `inspect` subcommand and hardware adapter / RAM reporting.

use std::process::ExitCode;

use acme_engine::bench::DEFAULT_CTX_CAP;
use acme_engine::gguf::GgufFile;
use acme_engine::model::{Model, ModelConfig};
use acme_engine::tokenizer::Template;
use acme_engine::Result;

use super::options::Options;
use super::{human_bytes, human_count, truncate};

pub fn cmd_inspect(opts: &Options) -> Result<ExitCode> {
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
            println!("chat_template: {}", Template::detect_from_gguf(&g).as_str());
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
        use acme_engine::kv_cache::KvType;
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
