//! Cấp phát bộ nhớ Vulkan theo Arena (`VRAM`, `UMA_OR_REBAR`, `STAGING`) & RAII handle kín (`docs/B-v7-spec.md §4.3`).

use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::error::{AppError, Result};
use crate::gpu_vk::device::VkContext;

const DEFAULT_SLAB_BYTES: u64 = 64 * 1024 * 1024;
const DIRECT_ALLOC_THRESHOLD: u64 = 32 * 1024 * 1024;

/// Nhóm bộ nhớ Vulkan theo mục đích sử dụng.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPoolKind {
    /// Ưu tiên `DEVICE_LOCAL_BIT` (hoặc `DEVICE_LOCAL | HOST_VISIBLE` nếu UMA/ReBAR).
    DeviceLocal,
    /// Bắt buộc `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` nếu có; ngược lại fallback `HostStaging`.
    UmaOrStaging,
    /// `HOST_VISIBLE | HOST_COHERENT` (ưu tiên `HOST_CACHED` cho readback CPU).
    HostStaging,
}

struct MappedMemory(*mut u8);

// SAFETY: con trỏ từ `vkMapMemory` là ánh xạ bộ nhớ tiến trình hợp lệ cho tới khi `unmap_memory` khi huỷ `MemoryChunk`.
unsafe impl Send for MappedMemory {}
// SAFETY: từng `VkAllocatedBuffer` sở hữu dải `[offset..offset+size)` tách biệt, truy cập đồng bộ từ caller.
unsafe impl Sync for MappedMemory {}

struct MemoryChunk {
    memory: vk::DeviceMemory,
    memory_type_idx: u32,
    size: u64,
    cursor: u64,
    mapped: Option<MappedMemory>,
    host_visible: bool,
    ctx: Arc<VkContext>,
}

impl Drop for MemoryChunk {
    fn drop(&mut self) {
        // SAFETY: mọi `VkAllocatedBuffer` giữ `Arc<VkArenaAllocator>` đều đã `destroy_buffer` trước khi `MemoryChunk` drop.
        unsafe {
            if self.mapped.is_some() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

#[derive(Default)]
struct ArenaInner {
    chunks: Vec<MemoryChunk>,
    total_allocated_bytes: u64,
}

/// Bộ cấp phát Arena gom nhiều `VkBuffer` vào ít `VkDeviceMemory` block.
pub struct VkArenaAllocator {
    ctx: Arc<VkContext>,
    inner: Mutex<ArenaInner>,
    alloc_count: AtomicUsize,
}

impl std::fmt::Debug for VkArenaAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkArenaAllocator")
            .field("alloc_count", &self.alloc_count.load(Ordering::Relaxed))
            .finish()
    }
}

impl VkArenaAllocator {
    pub fn new(ctx: Arc<VkContext>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            inner: Mutex::new(ArenaInner::default()),
            alloc_count: AtomicUsize::new(0),
        })
    }

    pub fn alloc_count(&self) -> usize {
        self.alloc_count.load(Ordering::Relaxed)
    }

    pub fn total_allocated_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_allocated_bytes
    }

    /// Chọn `memoryTypeIndex` phù hợp với `type_bits` và `MemoryPoolKind`.
    fn pick_memory_type(&self, type_bits: u32, kind: MemoryPoolKind) -> Option<(u32, bool)> {
        let props = &self.ctx.mem_props;
        let candidates: &[vk::MemoryPropertyFlags] = match kind {
            MemoryPoolKind::DeviceLocal => &[
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ],
            MemoryPoolKind::UmaOrStaging => &[
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ],
            MemoryPoolKind::HostStaging => &[
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ],
        };

        for &want in candidates {
            for idx in 0..props.memory_type_count {
                if (type_bits & (1u32 << idx)) == 0 {
                    continue;
                }
                let flags = props.memory_types[idx as usize].property_flags;
                // Với `DeviceLocal`, tránh vô tình lấy system RAM chậm nếu GPU rời có heap VRAM riêng không map được.
                if kind == MemoryPoolKind::DeviceLocal
                    && want.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                {
                    let heap_idx = props.memory_types[idx as usize].heap_index as usize;
                    let heap_bytes = props.memory_heaps[heap_idx].size;
                    // Nếu heap `DEVICE_LOCAL | HOST_VISIBLE` <= 512 MiB (ReBAR tắt trên dGPU), bỏ qua cho weights lớn, dùng pure DEVICE_LOCAL.
                    if !self.ctx.caps.is_uma_or_rebar || heap_bytes <= 512 * 1024 * 1024 {
                        continue;
                    }
                }
                if flags.contains(want) {
                    let host_visible = flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                    return Some((idx, host_visible));
                }
            }
        }

        // Fallback cuối cùng: bất kỳ bit hợp lệ nào nếu HOST_VISIBLE cần map.
        if kind != MemoryPoolKind::DeviceLocal {
            for idx in 0..props.memory_type_count {
                if (type_bits & (1u32 << idx)) == 0 {
                    continue;
                }
                let flags = props.memory_types[idx as usize].property_flags;
                if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    return Some((idx, true));
                }
            }
        }
        None
    }

    /// Cấp phát một `VkBuffer` gắn kết vào chunk phù hợp trong arena.
    pub fn allocate_buffer(
        self: &Arc<Self>,
        size: u64,
        usage: vk::BufferUsageFlags,
        kind: MemoryPoolKind,
    ) -> Result<VkAllocatedBuffer> {
        let alloc_bytes = size.max(16).div_ceil(4) * 4;
        let buf_info = vk::BufferCreateInfo::default()
            .size(alloc_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_info` hợp lệ, giải phóng ở guard nếu bước bind memory thất bại.
        let buffer = unsafe { self.ctx.device.create_buffer(&buf_info, None) }.map_err(|e| {
            AppError::Gpu(format!("vkCreateBuffer ({alloc_bytes} B) thất bại: {e:?}"))
        })?;

        struct RawBufGuard<'a> {
            dev: &'a ash::Device,
            buf: vk::Buffer,
            armed: bool,
        }
        impl Drop for RawBufGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    // SAFETY: dọn `buf` chưa sở hữu khi `allocate_buffer` trả lỗi sớm.
                    unsafe { self.dev.destroy_buffer(self.buf, None) };
                }
            }
        }
        let mut guard = RawBufGuard {
            dev: &self.ctx.device,
            buf: buffer,
            armed: true,
        };

        // SAFETY: `buffer` vừa tạo từ `self.ctx.device`.
        let req = unsafe { self.ctx.device.get_buffer_memory_requirements(buffer) };
        let align = req
            .alignment
            .max(self.ctx.caps.min_storage_offset_align)
            .max(self.ctx.caps.non_coherent_atom_size)
            .max(256);

        let (mem_type_idx, want_map) = self
            .pick_memory_type(req.memory_type_bits, kind)
            .ok_or_else(|| {
                AppError::Gpu(format!(
                    "không tìm thấy memoryTypeIndex phù hợp cho {kind:?} (bits=0x{:x})",
                    req.memory_type_bits
                ))
            })?;

        let host_cached = self.ctx.mem_props.memory_types[mem_type_idx as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED);

        let (memory, offset, base_ptr) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut found: Option<(vk::DeviceMemory, u64, Option<*mut u8>)> = None;

            if req.size < DIRECT_ALLOC_THRESHOLD {
                for ch in &mut inner.chunks {
                    if ch.memory_type_idx != mem_type_idx || ch.host_visible != want_map {
                        continue;
                    }
                    let aligned_off = align_up(ch.cursor, align);
                    if aligned_off.saturating_add(req.size) <= ch.size {
                        ch.cursor = aligned_off + req.size;
                        found = Some((ch.memory, aligned_off, ch.mapped.as_ref().map(|m| m.0)));
                        break;
                    }
                }
            }

            if let Some(hit) = found {
                hit
            } else {
                let chunk_bytes = if req.size >= DIRECT_ALLOC_THRESHOLD {
                    req.size
                } else {
                    DEFAULT_SLAB_BYTES.max(req.size)
                };
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(chunk_bytes)
                    .memory_type_index(mem_type_idx);
                // SAFETY: cấp phát khối `VkDeviceMemory` mới cho arena.
                let memory = unsafe { self.ctx.device.allocate_memory(&alloc_info, None) }
                    .map_err(|e| {
                        AppError::Gpu(format!(
                            "vkAllocateMemory ({chunk_bytes} B, type={mem_type_idx}) thất bại: {e:?}"
                        ))
                    })?;

                let mapped = if want_map {
                    // SAFETY: `memory` thuộc loại `HOST_VISIBLE`; map toàn phần 1 lần tới hết vòng đời `MemoryChunk`.
                    let ptr = unsafe {
                        self.ctx.device.map_memory(
                            memory,
                            0,
                            vk::WHOLE_SIZE,
                            vk::MemoryMapFlags::empty(),
                        )
                    }
                    .map_err(|e| {
                        // SAFETY: thu hồi `memory` nếu map thất bại.
                        unsafe { self.ctx.device.free_memory(memory, None) };
                        AppError::Gpu(format!("vkMapMemory thất bại: {e:?}"))
                    })?;
                    Some(MappedMemory(ptr as *mut u8))
                } else {
                    None
                };

                let base_ptr = mapped.as_ref().map(|m| m.0);
                inner.total_allocated_bytes += chunk_bytes;
                inner.chunks.push(MemoryChunk {
                    memory,
                    memory_type_idx: mem_type_idx,
                    size: chunk_bytes,
                    cursor: req.size,
                    mapped,
                    host_visible: want_map,
                    ctx: Arc::clone(&self.ctx),
                });
                (memory, 0, base_ptr)
            }
        };

        // SAFETY: `offset` đã căn lề `>= req.alignment` và nằm gọn trong `memory`.
        unsafe { self.ctx.device.bind_buffer_memory(buffer, memory, offset) }
            .map_err(|e| AppError::Gpu(format!("vkBindBufferMemory thất bại: {e:?}")))?;

        let mapped_ptr = base_ptr.and_then(|p| {
            // SAFETY: `offset + req.size <= chunk.size` trong vùng memory đã map.
            let elem_ptr = unsafe { p.add(offset as usize) };
            NonNull::new(elem_ptr)
        });

        self.alloc_count.fetch_add(1, Ordering::Relaxed);
        guard.armed = false;

        Ok(VkAllocatedBuffer {
            buffer,
            size: alloc_bytes,
            mapped_ptr,
            host_cached,
            ctx: Arc::clone(&self.ctx),
            _arena: Arc::clone(self),
        })
    }

    /// Tạo storage buffer và nạp sẵn dữ liệu byte (ghi thẳng nếu UMA hoặc copy staging 1 lượt nếu VRAM thuần).
    pub fn create_storage_from_bytes(
        self: &Arc<Self>,
        bytes: &[u8],
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<VkAllocatedBuffer> {
        let padded_len = (bytes.len().max(16)).div_ceil(4) * 4;
        let dst = self.allocate_buffer(
            padded_len as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | extra_usage,
            MemoryPoolKind::DeviceLocal,
        )?;

        if dst.is_host_mapped() {
            dst.write_bytes_at(0, bytes)?;
            if bytes.len() < padded_len {
                let tail = vec![0u8; padded_len - bytes.len()];
                dst.write_bytes_at(bytes.len(), &tail)?;
            }
            return Ok(dst);
        }

        let staging = self.allocate_buffer(
            padded_len as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryPoolKind::HostStaging,
        )?;
        staging.write_bytes_at(0, bytes)?;
        if bytes.len() < padded_len {
            let tail = vec![0u8; padded_len - bytes.len()];
            staging.write_bytes_at(bytes.len(), &tail)?;
        }

        self.ctx.submit_one_shot(|dev, cmd| {
            let regions = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(padded_len as u64)];
            // SAFETY: `staging` và `dst` đều đủ `padded_len` và được giữ sống qua `submit_one_shot`.
            unsafe {
                dev.cmd_copy_buffer(cmd, staging.handle(), dst.handle(), &regions);
            }
        })?;
        Ok(dst)
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    let mask = align - 1;
    (v + mask) & !mask
}

/// Tham chiếu tới một `VkBuffer` RAII gắn kết vào arena (cùng con trỏ persistent-map nếu host-visible).
pub struct VkAllocatedBuffer {
    buffer: vk::Buffer,
    size: u64,
    mapped_ptr: Option<NonNull<u8>>,
    host_cached: bool,
    ctx: Arc<VkContext>,
    _arena: Arc<VkArenaAllocator>,
}

// SAFETY: `VkBuffer` và vùng nhớ ánh xạ rời nhau thuộc quyền sở hữu của `VkAllocatedBuffer`.
unsafe impl Send for VkAllocatedBuffer {}
// SAFETY: chia sẻ bất biến an toàn; ghi thực hiện qua tham chiếu đồng bộ hoá hoặc vùng tách biệt.
unsafe impl Sync for VkAllocatedBuffer {}

impl std::fmt::Debug for VkAllocatedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkAllocatedBuffer")
            .field("size", &self.size)
            .field("host_mapped", &self.mapped_ptr.is_some())
            .finish()
    }
}

impl Drop for VkAllocatedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.buffer` thuộc `self.ctx.device` và được huỷ trước khi `_arena` giải phóng `VkDeviceMemory`.
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
        }
    }
}

/// Dạng mô tả nhẹ một lát cắt `VkBuffer` để liên kết vào descriptor set.
#[derive(Debug, Clone, Copy)]
pub struct VkBufferSlice {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub range: u64,
}

impl VkAllocatedBuffer {
    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn is_host_mapped(&self) -> bool {
        self.mapped_ptr.is_some()
    }

    pub fn is_host_cached(&self) -> bool {
        self.mapped_ptr.is_some() && self.host_cached
    }

    pub fn as_slice(&self) -> VkBufferSlice {
        VkBufferSlice {
            buffer: self.buffer,
            offset: 0,
            range: self.size,
        }
    }

    /// Chép `src` vào vùng memory đã map tại `byte_offset` (`HOST_COHERENT` nên không cần flush).
    pub fn write_bytes_at(&self, byte_offset: usize, src: &[u8]) -> Result<()> {
        let ptr = self.mapped_ptr.ok_or_else(|| {
            AppError::Gpu("write_bytes_at gọi trên buffer không có host mapping".into())
        })?;
        let end = byte_offset
            .checked_add(src.len())
            .ok_or_else(|| AppError::Gpu("tràn offset khi ghi VkAllocatedBuffer".into()))?;
        if (end as u64) > self.size {
            return Err(AppError::Gpu(format!(
                "write_bytes_at vượt biên buffer ({end} > {})",
                self.size
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `byte_offset + src.len() <= self.size` và vùng `mapped_ptr` đã map coherent suốt vòng đời buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr().add(byte_offset), src.len());
        }
        Ok(())
    }

    /// Đọc `dst.len()` byte từ vùng memory đã map tại `byte_offset`.
    pub fn read_bytes_at(&self, byte_offset: usize, dst: &mut [u8]) -> Result<()> {
        let ptr = self.mapped_ptr.ok_or_else(|| {
            AppError::Gpu("read_bytes_at gọi trên buffer không có host mapping".into())
        })?;
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| AppError::Gpu("tràn offset khi đọc VkAllocatedBuffer".into()))?;
        if (end as u64) > self.size {
            return Err(AppError::Gpu(format!(
                "read_bytes_at vượt biên buffer ({end} > {})",
                self.size
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `byte_offset + dst.len() <= self.size`, caller đã đồng bộ xong bằng `vkWaitForFences`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr().add(byte_offset),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Ok(())
    }
}
