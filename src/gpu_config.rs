//! Tuỳ chọn cấu hình thực thi GPU/Hybrid dùng chung cho CLI, `bench` và `SessionOptions`.
//!
//! Module này luôn được biên dịch ngay cả khi tắt feature `gpu-wgpu` để giữ CLI
//! và thư viện nhất quán ở bản CPU mặc định (0 crate proc-macro).

use std::fmt;

/// Số token tối thiểu mặc định để chế độ `Auto` + `Hybrid` chuyển pha prefill lên GPU.
pub const DEFAULT_GPU_MIN_PROMPT: usize = 64;

/// Kích thước chunk tối đa mặc định cho mỗi lần `queue.submit()` khi prefill (chống TDR).
pub const DEFAULT_GPU_PREFILL_CHUNK: usize = 512;

/// Giới hạn trần kích thước chunk prefill trên GPU.
pub const MAX_GPU_PREFILL_CHUNK: usize = 512;

/// Thiết bị thực thi chính.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceMode {
    /// Tự phát hiện GPU phù hợp (fallback êm về CPU nếu không có hoặc prompt ngắn).
    #[default]
    Auto,
    /// Chạy hoàn toàn trên CPU (hành vi giống hệt v2).
    Cpu,
    /// Ép dùng GPU; trả lỗi `AppError::Gpu` nếu không khả dụng.
    Gpu,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "gpu" => Some(Self::Gpu),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// Chiến lược chia tải giữa CPU và GPU (`docs/B-v3-spec.md §7.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuOffload {
    /// Mặc định v3 (Hybrid): prefill chạy trên GPU, đồng bộ KV về CPU và decode bằng CPU.
    #[default]
    Prefill,
    /// Full-GPU: cả prefill và decode chạy trên GPU (0 VRAM alloc trong vòng lặp decode).
    All,
    /// Chia theo lớp: `0..n` lớp đầu trên GPU, các lớp còn lại trên CPU (chỉ prefill hoặc lai).
    Layers(usize),
}

impl GpuOffload {
    pub fn parse(s: &str) -> Option<Self> {
        let trimmed = s.trim().to_ascii_lowercase();
        if trimmed == "prefill" {
            return Some(Self::Prefill);
        }
        if trimmed == "all" {
            return Some(Self::All);
        }
        if let Some(rest) = trimmed.strip_prefix("layers:") {
            let n = rest.parse::<usize>().ok()?;
            if n > 0 {
                return Some(Self::Layers(n));
            }
        }
        None
    }
}

impl fmt::Display for GpuOffload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prefill => write!(f, "prefill"),
            Self::All => write!(f, "all"),
            Self::Layers(n) => write!(f, "layers:{n}"),
        }
    }
}

/// Backend GPU mong muốn khi bật `--features gpu-cuda`, `gpu-vulkan` hoặc `gpu-wgpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuBackend {
    /// Tự chọn: ưu tiên `cuda` (nếu bật `gpu-cuda` và có GPU `sm_75+`) → `vulkan` → `wgpu` → CPU.
    #[default]
    Auto,
    /// Bắt buộc dùng Native CUDA (`libcuda` + `libcublasLt`).
    Cuda,
    /// Bắt buộc dùng Native Vulkan (`ash`).
    Vulkan,
    /// Bắt buộc dùng WebGPU (`wgpu`).
    Wgpu,
}

impl GpuBackend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cuda" | "cu" => Some(Self::Cuda),
            "vulkan" | "vk" => Some(Self::Vulkan),
            "wgpu" => Some(Self::Wgpu),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Wgpu => "wgpu",
        }
    }
}

impl fmt::Display for GpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_config_defaults_to_auto_hybrid_and_parses_flags() {
        assert_eq!(DeviceMode::default(), DeviceMode::Auto);
        assert_eq!(GpuOffload::default(), GpuOffload::Prefill);
        assert_eq!(GpuBackend::default(), GpuBackend::Auto);

        assert_eq!(DeviceMode::parse("auto"), Some(DeviceMode::Auto));
        assert_eq!(DeviceMode::parse("CPU"), Some(DeviceMode::Cpu));
        assert_eq!(DeviceMode::parse("gpu"), Some(DeviceMode::Gpu));
        assert_eq!(DeviceMode::parse("tpu"), None);

        assert_eq!(GpuOffload::parse("prefill"), Some(GpuOffload::Prefill));
        assert_eq!(GpuOffload::parse("ALL"), Some(GpuOffload::All));
        assert_eq!(GpuOffload::parse("layers:6"), Some(GpuOffload::Layers(6)));
        assert_eq!(GpuOffload::parse("layers:0"), None);
        assert_eq!(GpuOffload::parse("invalid"), None);
        assert_eq!(GpuOffload::Layers(4).to_string(), "layers:4");

        assert_eq!(GpuBackend::parse("auto"), Some(GpuBackend::Auto));
        assert_eq!(GpuBackend::parse("CUDA"), Some(GpuBackend::Cuda));
        assert_eq!(GpuBackend::parse("cu"), Some(GpuBackend::Cuda));
        assert_eq!(GpuBackend::parse("Vulkan"), Some(GpuBackend::Vulkan));
        assert_eq!(GpuBackend::parse("vk"), Some(GpuBackend::Vulkan));
        assert_eq!(GpuBackend::parse("WGPU"), Some(GpuBackend::Wgpu));
        assert_eq!(GpuBackend::parse("rocm"), None);
        assert_eq!(GpuBackend::Cuda.to_string(), "cuda");
        assert_eq!(GpuBackend::Vulkan.to_string(), "vulkan");
    }
}
