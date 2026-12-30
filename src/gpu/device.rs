//! Khám phá adapter GPU `wgpu`, khởi tạo `Device`/`Queue` và helper byte an toàn (0 `unsafe`).

use std::sync::{Arc, Mutex};

use crate::error::{AppError, Result};

/// Thông tin tóm tắt một GPU adapter do `wgpu` tìm thấy.
#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: &'static str,
    pub device_type: &'static str,
    pub max_binding_size: u64,
    pub max_buffer_size: u64,
    pub has_subgroups: bool,
}

fn backend_name(b: wgpu::Backend) -> &'static str {
    match b {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Gl => "gl",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        wgpu::Backend::Empty => "empty",
    }
}

fn device_type_name(t: wgpu::DeviceType) -> &'static str {
    match t {
        wgpu::DeviceType::DiscreteGpu => "discrete",
        wgpu::DeviceType::IntegratedGpu => "integrated",
        wgpu::DeviceType::VirtualGpu => "virtual",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
}

fn preferred_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL
}

/// Liệt kê tất cả adapter khả dụng (Vulkan / DX12 / Metal).
pub fn enumerate_adapters() -> Vec<GpuAdapterInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: preferred_backends(),
        ..Default::default()
    });
    instance
        .enumerate_adapters(preferred_backends())
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| adapter_info_from_raw(index, &adapter))
        .collect()
}

fn adapter_info_from_raw(index: usize, adapter: &wgpu::Adapter) -> GpuAdapterInfo {
    let info = adapter.get_info();
    let limits = adapter.limits();
    let features = adapter.features();
    GpuAdapterInfo {
        index,
        name: info.name,
        backend: backend_name(info.backend),
        device_type: device_type_name(info.device_type),
        max_binding_size: limits.max_storage_buffer_binding_size as u64,
        max_buffer_size: limits.max_buffer_size,
        has_subgroups: features.contains(wgpu::Features::SUBGROUP),
    }
}

fn adapter_rank(adapter: &wgpu::Adapter) -> (u8, u8) {
    let info = adapter.get_info();
    let dev_rank = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    };
    #[cfg(target_os = "macos")]
    let backend_rank = match info.backend {
        wgpu::Backend::Metal => 0,
        wgpu::Backend::Vulkan => 1,
        _ => 2,
    };
    #[cfg(not(target_os = "macos"))]
    let backend_rank = match info.backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Dx12 => 1,
        _ => 2,
    };
    (dev_rank, backend_rank)
}

/// Ngữ cảnh `wgpu` đang mở: `Device`, `Queue`, `info` và bộ thu lỗi bất đồng bộ.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: GpuAdapterInfo,
    uncaptured_err: Arc<Mutex<Option<String>>>,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("info", &self.info)
            .finish()
    }
}

impl GpuContext {
    /// Khởi tạo `GpuContext`, ưu tiên adapter khớp `adapter_filter` (index hoặc tên con).
    pub fn new(adapter_filter: Option<&str>) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: preferred_backends(),
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(preferred_backends());
        if adapters.is_empty() {
            return Err(AppError::Gpu(
                "không tìm thấy GPU adapter hỗ trợ Vulkan/DX12/Metal".into(),
            ));
        }

        let (chosen_idx, adapter) = select_adapter(adapters, adapter_filter)?;
        let info = adapter_info_from_raw(chosen_idx, &adapter);

        let adapter_limits = adapter.limits();
        let mut limits = adapter_limits.clone();
        limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(1024 * 1024 * 1024);
        limits.max_buffer_size = adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024);

        let required_features = if adapter.features().contains(wgpu::Features::SUBGROUP) {
            wgpu::Features::SUBGROUP
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("acme-gpu-device"),
                required_features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| AppError::Gpu(format!("request_device thất bại cho {}: {e}", info.name)))?;

        let uncaptured_err = Arc::new(Mutex::new(None));
        let err_slot = Arc::clone(&uncaptured_err);
        device.on_uncaptured_error(Box::new(move |err| {
            let mut guard = err_slot.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err.to_string());
            }
        }));

        Ok(Self {
            device,
            queue,
            info,
            uncaptured_err,
        })
    }

    /// Kiểm tra và thu hồi lỗi `wgpu` chưa bắt được sau mỗi lần `submit`/`poll`.
    pub fn take_uncaptured_error(&self) -> Result<()> {
        let mut guard = self
            .uncaptured_err
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(msg) = guard.take() {
            return Err(AppError::Gpu(msg));
        }
        Ok(())
    }

    /// Đồng bộ chờ toàn bộ lệnh GPU trong hàng đợi hoàn tất và kiểm tra lỗi.
    pub fn poll_wait(&self) -> Result<()> {
        let _ = self.device.poll(wgpu::Maintain::Wait);
        self.take_uncaptured_error()
    }
}

fn select_adapter(
    mut adapters: Vec<wgpu::Adapter>,
    filter: Option<&str>,
) -> Result<(usize, wgpu::Adapter)> {
    if let Some(raw) = filter.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(idx) = raw.parse::<usize>() {
            if idx < adapters.len() {
                let adapter = adapters.swap_remove(idx);
                return Ok((idx, adapter));
            }
            return Err(AppError::Gpu(format!(
                "--gpu-adapter={idx} vượt quá số adapter tìm thấy ({})",
                adapters.len()
            )));
        }
        let pat = raw.to_ascii_lowercase();
        let mut matched: Vec<(usize, wgpu::Adapter)> = adapters
            .into_iter()
            .enumerate()
            .filter(|(_, a)| {
                let info = a.get_info();
                info.name.to_ascii_lowercase().contains(&pat) || backend_name(info.backend) == pat
            })
            .collect();
        if matched.is_empty() {
            return Err(AppError::Gpu(format!(
                "không có GPU adapter nào khớp bộ lọc `--gpu-adapter {raw}`"
            )));
        }
        matched.sort_by_key(|(_, a)| adapter_rank(a));
        return Ok(matched.swap_remove(0));
    }

    let mut ranked: Vec<(usize, wgpu::Adapter)> = adapters.into_iter().enumerate().collect();
    ranked.sort_by_key(|(_, a)| adapter_rank(a));
    Ok(ranked.swap_remove(0))
}

pub use crate::gpu_backend::{bytes_to_f32_slice, f32_slice_to_bytes, u32_slice_to_bytes};
