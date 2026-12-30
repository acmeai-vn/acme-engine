//! Khám phá thiết bị Vulkan 1.3, đàm phán phần cứng (`coopmat`, `f16`, `dp4a`, `subgroup_size_control`)
//! và quản lý vòng đời RAII cho `Instance` / `Device` / `Queue` / `CommandPool` (`docs/B-v7-spec.md §4.2`).

use std::ffi::CStr;
use std::sync::Mutex;

use ash::vk;

use crate::error::{AppError, Result};

/// Năng lực phần cứng Vulkan 1.3 trích xuất từ thiết bị được chọn.
#[derive(Debug, Clone)]
pub struct VkCaps {
    pub has_coopmat: bool,
    pub coopmat_16x16x16_f16_f32: bool,
    pub has_f16_int8: bool,
    pub has_dp4a_signed: bool,
    pub has_dp4a_mixed: bool,
    pub has_subgroup_size_control: bool,
    pub has_compute_full_subgroups: bool,
    pub has_subgroup_arithmetic: bool,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub supports_wave32: bool,
    pub supports_wave64: bool,
    pub max_shared_mem_bytes: u32,
    pub max_storage_buffer_range: u64,
    pub min_storage_offset_align: u64,
    pub non_coherent_atom_size: u64,
    pub max_push_constant_size: u32,
    pub max_memory_allocs: u32,
    pub is_uma_or_rebar: bool,
}

/// Thông tin tóm tắt một Vulkan 1.3 adapter để in ở `engine inspect --gpu`.
#[derive(Debug, Clone)]
pub struct VkAdapterInfo {
    pub index: usize,
    pub name: String,
    pub device_type: &'static str,
    pub api_version_str: String,
    pub caps: VkCaps,
}

struct InstanceGuard {
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        // SAFETY: mọi `VkDevice` con sử dụng `instance` đã bị huỷ trước khi `InstanceGuard` drop
        // nhờ thứ tự khai báo trường trong `VkContext`.
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

/// Ngữ cảnh Vulkan 1.3 đang mở với một hàng đợi compute và một `VkCommandPool` dùng chung cho upload/sync.
pub struct VkContext {
    pub caps: VkCaps,
    pub info: VkAdapterInfo,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub compute_queue_family: u32,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub transfer_pool: vk::CommandPool,
    pub queue_lock: Mutex<()>,
    pub device: ash::Device,
    instance: InstanceGuard,
}

impl std::fmt::Debug for VkContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkContext")
            .field("info", &self.info)
            .field("compute_queue_family", &self.compute_queue_family)
            .finish()
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // SAFETY: chờ mọi lệnh trên device hoàn tất trước khi giải phóng `transfer_pool` và `device`,
        // rồi `instance` tự động drop sau thân hàm này.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.transfer_pool, None);
            self.device.destroy_device(None);
        }
    }
}

fn device_type_label(ty: vk::PhysicalDeviceType) -> &'static str {
    match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

fn device_rank(ty: vk::PhysicalDeviceType, caps: &VkCaps) -> (u8, u8) {
    let type_rank = match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 3,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 5,
    };
    let coop_rank = u8::from(!caps.coopmat_16x16x16_f16_f32);
    (type_rank, coop_rank)
}

fn cstr_to_string(raw: &[std::ffi::c_char]) -> String {
    // SAFETY: mảng `device_name` cố định của Vulkan luôn kết thúc bằng byte NUL trong giới hạn slice.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn format_vk_version(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

fn create_vk_instance() -> Result<(ash::Entry, InstanceGuard)> {
    // SAFETY: `ash::Entry::load()` tải động `vulkan-1.dll`/`libvulkan.so.1` qua `libloading`.
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| AppError::Gpu(format!("không thể tải thư viện Vulkan runtime: {e}")))?;

    let app_name = c"acme-engine";
    let engine_name = c"acme-engine";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 9, 3))
        .engine_name(engine_name)
        .engine_version(vk::make_api_version(0, 0, 9, 3))
        .api_version(vk::API_VERSION_1_3);

    let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // SAFETY: `inst_info` hợp lệ và chuỗi C tĩnh sống qua lời gọi `create_instance`.
    let instance = unsafe { entry.create_instance(&inst_info, None) }
        .map_err(|e| AppError::Gpu(format!("vkCreateInstance (1.3) thất bại: {e:?}")))?;

    Ok((
        entry.clone(),
        InstanceGuard {
            _entry: entry,
            instance,
        },
    ))
}

struct ProbedDevice {
    index: usize,
    pdev: vk::PhysicalDevice,
    name: String,
    dev_type: vk::PhysicalDeviceType,
    api_version: u32,
    compute_qf: u32,
    caps: VkCaps,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    f11: vk::PhysicalDeviceVulkan11Features<'static>,
    f12: vk::PhysicalDeviceVulkan12Features<'static>,
    f13: vk::PhysicalDeviceVulkan13Features<'static>,
    ext_coopmat_supported: bool,
}

fn probe_physical_devices(
    entry: &ash::Entry,
    instance: &ash::Instance,
) -> Result<Vec<ProbedDevice>> {
    // SAFETY: `instance` hợp lệ và đang mở.
    let pdevs = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| AppError::Gpu(format!("enumerate_physical_devices thất bại: {e:?}")))?;

    let mut out = Vec::new();
    for (idx, pdev) in pdevs.into_iter().enumerate() {
        // SAFETY: truy vấn mở rộng và hàng đợi của `pdev` thuộc `instance`.
        let exts =
            unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
        let ext_coopmat = exts.iter().any(|e| {
            // SAFETY: `extension_name` trong `vk::ExtensionProperties` là chuỗi NUL-terminated.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == vk::KHR_COOPERATIVE_MATRIX_NAME
        });

        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let props = {
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut p11)
                .push_next(&mut p13);
            // SAFETY: chuỗi `pNext` (`p11`, `p13`) sống trên stack trong suốt lời gọi Vulkan 1.3.
            unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
            props2.properties
        };

        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }

        // SAFETY: `get_physical_device_queue_family_properties` chỉ đọc thuộc tính hàng đợi của `pdev`.
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let compute_qf = qf_props
            .iter()
            .enumerate()
            .filter(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .min_by_key(|(_, q)| {
                let is_dedicated_compute = !q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                u8::from(!is_dedicated_compute)
            })
            .map(|(i, _)| i as u32);
        let Some(compute_qf) = compute_qf else {
            continue;
        };

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if ext_coopmat {
            feat2 = feat2.push_next(&mut f_cm);
        }
        // SAFETY: các struct feature đều sống trên stack trong phạm vi lời gọi.
        unsafe { instance.get_physical_device_features2(pdev, &mut feat2) };

        if f13.synchronization2 == vk::FALSE {
            continue;
        }

        let mut coopmat_16x16x16_f16_f32 = false;
        let has_coopmat = ext_coopmat
            && f_cm.cooperative_matrix == vk::TRUE
            && f12.vulkan_memory_model == vk::TRUE;
        if has_coopmat {
            let cm_inst = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            // SAFETY: `VK_KHR_cooperative_matrix` đã được xác nhận nằm trong extension list của `pdev`.
            if let Ok(cm_props) =
                unsafe { cm_inst.get_physical_device_cooperative_matrix_properties(pdev) }
            {
                coopmat_16x16x16_f16_f32 = cm_props.iter().any(|m| {
                    m.m_size == 16
                        && m.n_size == 16
                        && m.k_size == 16
                        && m.a_type == vk::ComponentTypeKHR::FLOAT16
                        && m.b_type == vk::ComponentTypeKHR::FLOAT16
                        && m.c_type == vk::ComponentTypeKHR::FLOAT32
                        && m.result_type == vk::ComponentTypeKHR::FLOAT32
                        && m.scope == vk::ScopeKHR::SUBGROUP
                });
            }
        }

        // SAFETY: truy vấn thuộc tính memory heap của `pdev`.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let is_uma_or_rebar = (0..mem_props.memory_type_count as usize).any(|mt| {
            let flags = mem_props.memory_types[mt].property_flags;
            flags.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        });

        let has_subgroup_size_control = f13.subgroup_size_control == vk::TRUE
            && p13
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let min_sg = if has_subgroup_size_control {
            p13.min_subgroup_size
        } else {
            p11.subgroup_size
        };
        let max_sg = if has_subgroup_size_control {
            p13.max_subgroup_size
        } else {
            p11.subgroup_size
        };

        let limits = &props.limits;
        let caps = VkCaps {
            has_coopmat,
            coopmat_16x16x16_f16_f32,
            has_f16_int8: f11.storage_buffer16_bit_access == vk::TRUE
                && f12.shader_float16 == vk::TRUE
                && f12.shader_int8 == vk::TRUE
                && f12.storage_buffer8_bit_access == vk::TRUE,
            has_dp4a_signed: f13.shader_integer_dot_product == vk::TRUE
                && p13.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE,
            has_dp4a_mixed: f13.shader_integer_dot_product == vk::TRUE
                && p13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE,
            has_subgroup_size_control,
            has_compute_full_subgroups: has_subgroup_size_control
                && f13.compute_full_subgroups == vk::TRUE,
            has_subgroup_arithmetic: p11
                .subgroup_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && p11
                    .subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
            subgroup_size: p11.subgroup_size,
            min_subgroup_size: min_sg,
            max_subgroup_size: max_sg,
            supports_wave32: (has_subgroup_size_control && min_sg <= 32 && 32 <= max_sg)
                || p11.subgroup_size == 32,
            supports_wave64: (has_subgroup_size_control && min_sg <= 64 && 64 <= max_sg)
                || p11.subgroup_size == 64,
            max_shared_mem_bytes: limits.max_compute_shared_memory_size,
            max_storage_buffer_range: limits.max_storage_buffer_range as u64,
            min_storage_offset_align: limits.min_storage_buffer_offset_alignment.max(4),
            non_coherent_atom_size: limits.non_coherent_atom_size.max(1),
            max_push_constant_size: limits.max_push_constants_size,
            max_memory_allocs: limits.max_memory_allocation_count,
            is_uma_or_rebar,
        };

        out.push(ProbedDevice {
            index: idx,
            pdev,
            name: cstr_to_string(&props.device_name),
            dev_type: props.device_type,
            api_version: props.api_version,
            compute_qf,
            caps,
            mem_props,
            f11: vk::PhysicalDeviceVulkan11Features {
                p_next: std::ptr::null_mut(),
                _marker: std::marker::PhantomData,
                ..f11
            },
            f12: vk::PhysicalDeviceVulkan12Features {
                p_next: std::ptr::null_mut(),
                _marker: std::marker::PhantomData,
                ..f12
            },
            f13: vk::PhysicalDeviceVulkan13Features {
                p_next: std::ptr::null_mut(),
                _marker: std::marker::PhantomData,
                ..f13
            },
            ext_coopmat_supported: has_coopmat,
        });
    }
    Ok(out)
}

/// Liệt kê toàn bộ adapter Vulkan 1.3 hợp lệ (dùng cho `engine inspect --gpu`).
pub fn enumerate_adapters() -> Vec<VkAdapterInfo> {
    let Ok((entry, inst_guard)) = create_vk_instance() else {
        return Vec::new();
    };
    let Ok(devs) = probe_physical_devices(&entry, &inst_guard.instance) else {
        return Vec::new();
    };
    devs.into_iter()
        .map(|d| VkAdapterInfo {
            index: d.index,
            name: d.name,
            device_type: device_type_label(d.dev_type),
            api_version_str: format_vk_version(d.api_version),
            caps: d.caps,
        })
        .collect()
}

fn pick_device(mut devs: Vec<ProbedDevice>, filter: Option<&str>) -> Result<ProbedDevice> {
    if devs.is_empty() {
        return Err(AppError::Gpu(
            "không tìm thấy thiết bị Vulkan 1.3 hỗ trợ compute & synchronization2".into(),
        ));
    }
    if let Some(raw) = filter.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(idx) = raw.parse::<usize>() {
            if let Some(pos) = devs.iter().position(|d| d.index == idx) {
                return Ok(devs.swap_remove(pos));
            }
            return Err(AppError::Gpu(format!(
                "không tìm thấy Vulkan adapter index {idx}"
            )));
        }
        let pat = raw.to_ascii_lowercase();
        let mut matched: Vec<ProbedDevice> = devs
            .into_iter()
            .filter(|d| d.name.to_ascii_lowercase().contains(&pat) || pat == "vulkan")
            .collect();
        if matched.is_empty() {
            return Err(AppError::Gpu(format!(
                "không có Vulkan adapter nào khớp bộ lọc `--gpu-adapter {raw}`"
            )));
        }
        matched.sort_by_key(|d| device_rank(d.dev_type, &d.caps));
        return Ok(matched.swap_remove(0));
    }
    devs.sort_by_key(|d| device_rank(d.dev_type, &d.caps));
    Ok(devs.swap_remove(0))
}

impl VkContext {
    /// Mở thiết bị Vulkan 1.3 ưu tiên (hoặc khớp `adapter_filter`).
    pub fn new(adapter_filter: Option<&str>) -> Result<Self> {
        let (entry, inst_guard) = create_vk_instance()?;
        let devs = probe_physical_devices(&entry, &inst_guard.instance)?;
        let picked = pick_device(devs, adapter_filter)?;

        let queue_prio = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(picked.compute_qf)
            .queue_priorities(&queue_prio)];

        let mut ext_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        if picked.ext_coopmat_supported {
            ext_ptrs.push(vk::KHR_COOPERATIVE_MATRIX_NAME.as_ptr());
        }

        let mut en_f11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(picked.f11.storage_buffer16_bit_access == vk::TRUE);
        let mut en_f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(picked.f12.shader_float16 == vk::TRUE)
            .shader_int8(picked.f12.shader_int8 == vk::TRUE)
            .storage_buffer8_bit_access(picked.f12.storage_buffer8_bit_access == vk::TRUE)
            .uniform_and_storage_buffer8_bit_access(
                picked.f12.uniform_and_storage_buffer8_bit_access == vk::TRUE,
            )
            .vulkan_memory_model(picked.f12.vulkan_memory_model == vk::TRUE)
            .vulkan_memory_model_device_scope(
                picked.f12.vulkan_memory_model_device_scope == vk::TRUE,
            )
            .shader_subgroup_extended_types(picked.f12.shader_subgroup_extended_types == vk::TRUE);
        let mut en_f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(picked.f13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(picked.f13.compute_full_subgroups == vk::TRUE)
            .shader_integer_dot_product(picked.f13.shader_integer_dot_product == vk::TRUE)
            .maintenance4(picked.f13.maintenance4 == vk::TRUE);
        let mut en_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(picked.caps.has_coopmat);

        let mut dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut en_f11)
            .push_next(&mut en_f12)
            .push_next(&mut en_f13);
        if picked.ext_coopmat_supported {
            dev_info = dev_info.push_next(&mut en_cm);
        }

        // SAFETY: toàn bộ `en_f11`, `en_f12`, `en_f13`, `en_cm`, `q_info`, `ext_ptrs` sống trên stack tới hết `create_device`.
        let device = unsafe {
            inst_guard
                .instance
                .create_device(picked.pdev, &dev_info, None)
        }
        .map_err(|e| {
            AppError::Gpu(format!(
                "vkCreateDevice cho `{}` thất bại: {e:?}",
                picked.name
            ))
        })?;

        // SAFETY: `compute_qf` và queue index `0` vừa được bật trong `DeviceCreateInfo`.
        let queue = unsafe { device.get_device_queue(picked.compute_qf, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(picked.compute_qf)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: tạo `CommandPool` dùng chung cho thao tác copy upload/download đồng bộ.
        let transfer_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.map_err(|e| {
                // SAFETY: dọn `device` nếu tạo pool thất bại để tránh leak handle.
                unsafe { device.destroy_device(None) };
                AppError::Gpu(format!("create_command_pool thất bại: {e:?}"))
            })?;

        let info = VkAdapterInfo {
            index: picked.index,
            name: picked.name,
            device_type: device_type_label(picked.dev_type),
            api_version_str: format_vk_version(picked.api_version),
            caps: picked.caps.clone(),
        };

        Ok(Self {
            caps: picked.caps,
            info,
            mem_props: picked.mem_props,
            compute_queue_family: picked.compute_qf,
            physical_device: picked.pdev,
            queue,
            transfer_pool,
            queue_lock: Mutex::new(()),
            device,
            instance: inst_guard,
        })
    }

    /// Thực thi một chuỗi lệnh đồng bộ ngắn (upload staging, copy KV) trên `transfer_pool`.
    pub fn submit_one_shot(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let _guard = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.transfer_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: giữ `queue_lock` để truy cập an toàn `transfer_pool` và `queue`.
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| AppError::Gpu(format!("allocate one-shot cmd failed: {e:?}")))?[0];

        struct CmdCleanup<'a> {
            dev: &'a ash::Device,
            pool: vk::CommandPool,
            cmd: vk::CommandBuffer,
            fence: Option<vk::Fence>,
        }
        impl Drop for CmdCleanup<'_> {
            fn drop(&mut self) {
                // SAFETY: dọn `fence` và `cmd` sau khi đã `wait_for_fences` (hoặc nếu lỗi sớm).
                unsafe {
                    if let Some(f) = self.fence {
                        self.dev.destroy_fence(f, None);
                    }
                    self.dev.free_command_buffers(self.pool, &[self.cmd]);
                }
            }
        }
        let mut cleanup = CmdCleanup {
            dev: &self.device,
            pool: self.transfer_pool,
            cmd,
            fence: None,
        };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` vừa được cấp phát hợp lệ.
        unsafe { self.device.begin_command_buffer(cmd, &begin) }
            .map_err(|e| AppError::Gpu(format!("begin one-shot cmd failed: {e:?}")))?;
        record(&self.device, cmd);
        // SAFETY: đã ghi xong toàn bộ lệnh copy.
        unsafe { self.device.end_command_buffer(cmd) }
            .map_err(|e| AppError::Gpu(format!("end one-shot cmd failed: {e:?}")))?;

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: tạo fence đồng bộ hoàn tất submit.
        let fence = unsafe { self.device.create_fence(&fence_info, None) }
            .map_err(|e| AppError::Gpu(format!("create one-shot fence failed: {e:?}")))?;
        cleanup.fence = Some(fence);

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        // SAFETY: `submit` trỏ tới `cmd` đã kết thúc, đồng bộ bằng `fence`.
        unsafe { self.device.queue_submit2(self.queue, &submit, fence) }
            .map_err(|e| AppError::Gpu(format!("queue_submit2 one-shot failed: {e:?}")))?;
        // SAFETY: chờ vô thời hạn cho tới khi `fence` bật tín hiệu xong, trước khi giải phóng buffer staging ở caller.
        unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
            .map_err(|e| AppError::Gpu(format!("wait_for_fences one-shot failed: {e:?}")))?;
        Ok(())
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance.instance
    }
}
