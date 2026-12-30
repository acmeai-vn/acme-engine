//! Đọc header, metadata và bảng tensor của file GGUF (v2/v3).
//!
//! Module này **không** giải nén dữ liệu tensor; nó chỉ dựng bản đồ
//! `tên → TensorInfo` và xác định vị trí bắt đầu vùng dữ liệu.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use super::tensor::{TensorInfo, TensorView};
use super::types::GgmlType;
use super::value::{ArrayValue, Metadata, Value};
use crate::error::{AppError, Result};

/// Số byte tối đa cho một chuỗi trong metadata (chặn file hỏng gây cấp phát khổng lồ).
const MAX_STRING_BYTES: u64 = 1 << 26; // 64 MiB

/// Giới hạn cấp phát ban đầu khi đọc mảng metadata (tránh OOM với file hỏng).
const MAX_ARRAY_PREALLOC: usize = 65_536;

/// Độ sâu tối đa của mảng lồng nhau.
const MAX_ARRAY_DEPTH: u32 = 8;

/// Magic của GGUF: bốn byte `G G U F`.
const GGUF_MAGIC: [u8; 4] = [0x47, 0x47, 0x55, 0x46];

/// Một file GGUF đã mmap, sẵn sàng truy vấn.
pub struct GgufFile {
    path: PathBuf,
    map: Mmap,
    metadata: Metadata,
    tensors: BTreeMap<String, TensorInfo>,
    data_start: usize,
    alignment: usize,
    version: u32,
}

impl GgufFile {
    /// Mở và parse một file GGUF (mặc định bật prefetch vùng mmap).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, true)
    }

    /// Mở và parse file GGUF với tuỳ chọn `prefetch` (`--no-prefetch` truyền `false`).
    pub fn open_with_options(path: impl AsRef<Path>, prefetch: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = std::fs::File::open(&path).map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;

        if !file.metadata().map(|m| m.is_file()).unwrap_or(false) {
            return Err(AppError::bad_gguf(format!(
                "{}: không phải tệp thường",
                path.display()
            )));
        }

        // SAFETY: file được mở chỉ đọc và giữ nguyên trong suốt thời gian sống của `Mmap`.
        let map = unsafe { Mmap::map(&file) }.map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;

        if prefetch && !map.is_empty() {
            prefetch_mmap(&file, &map);
        }

        Self::parse(path, map)
    }

    fn parse(path: PathBuf, map: Mmap) -> Result<Self> {
        let mut r = ByteReader::new(&map);

        let magic = r.take(4, "magic")?;
        if magic != GGUF_MAGIC {
            return Err(AppError::bad_gguf(format!(
                "{}: magic sai (cần \"GGUF\", nhận {:?})",
                path.display(),
                String::from_utf8_lossy(magic)
            )));
        }

        let version = r.read_u32("version")?;
        if !(2..=3).contains(&version) {
            return Err(AppError::UnsupportedVersion(version));
        }

        let tensor_count = r.read_u64("tensor_count")?;
        let kv_count = r.read_u64("metadata_kv_count")?;

        let mut metadata = Metadata::default();
        for _ in 0..kv_count {
            let key = r.read_string("metadata key")?;
            let value = r.read_value(0)?;
            metadata.insert(key, value);
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let info = r.read_tensor_info()?;
            if tensors.contains_key(&info.name) {
                return Err(AppError::bad_gguf(format!(
                    "tên tensor trùng lặp: {}",
                    info.name
                )));
            }
            tensors.insert(info.name.clone(), info);
        }

        let alignment = metadata.opt_usize("general.alignment").unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(AppError::bad_gguf(format!(
                "general.alignment = {alignment} không phải luỹ thừa của 2"
            )));
        }

        let data_start = align_up(r.pos(), alignment);
        if data_start > map.len() {
            return Err(AppError::bad_gguf(format!(
                "vùng dữ liệu bắt đầu ở {data_start} nhưng file chỉ dài {}",
                map.len()
            )));
        }

        // Gán offset tuyệt đối cho từng tensor và kiểm tra biên.
        for info in tensors.values_mut() {
            let size = info.nbytes().ok_or_else(|| {
                AppError::bad_gguf(format!(
                    "không xác định được kích thước tensor {} ({})",
                    info.name,
                    info.ty.label()
                ))
            })?;
            let abs = data_start
                .checked_add(info.rel_offset)
                .ok_or_else(|| AppError::bad_gguf(format!("offset tràn: {}", info.name)))?;
            if abs.checked_add(size).is_none_or(|end| end > map.len()) {
                return Err(AppError::bad_gguf(format!(
                    "tensor {} vượt quá cuối file (offset {abs} + {size} byte > {})",
                    info.name,
                    map.len()
                )));
            }
            info.abs_offset = abs;
        }

        Ok(Self {
            path,
            map,
            metadata,
            tensors,
            data_start,
            alignment,
            version,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn data_start(&self) -> usize {
        self.data_start
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Yêu cầu tensor phải tồn tại, nếu không trả `MissingTensor`.
    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| AppError::MissingTensor(name.to_string()))
    }

    /// Lấy chế độ xem zero-copy trên dữ liệu tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| AppError::MissingTensor(name.to_string()))?;
        let size = info.nbytes().ok_or_else(|| {
            AppError::bad_gguf(format!(
                "không xác định được kích thước tensor {} ({})",
                info.name,
                info.ty.label()
            ))
        })?;
        let end = info
            .abs_offset
            .checked_add(size)
            .ok_or_else(|| AppError::bad_gguf(format!("offset tràn: {}", info.name)))?;
        let data = self.map.get(info.abs_offset..end).ok_or_else(|| {
            AppError::bad_gguf(format!("tensor {} vượt quá cuối file", info.name))
        })?;
        Ok(TensorView::with_name(data, &info.dims, info.ty, &info.name))
    }

    /// Toàn bộ byte của file (dùng cho thống kê).
    pub fn file_len(&self) -> usize {
        self.map.len()
    }

    /// Tổng byte dữ liệu tensor.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(|t| t.nbytes().unwrap_or(0) as u64)
            .sum()
    }

    /// Tổng số phần tử của mọi tensor.
    pub fn total_elements(&self) -> u64 {
        self.tensors.values().map(|t| t.n_elements()).sum()
    }

    /// Đếm số tensor chưa hỗ trợ tính toán (Q4, Q8, ...).
    pub fn unsupported_tensor_count(&self) -> usize {
        self.tensors
            .values()
            .filter(|t| !t.ty.is_compute_supported())
            .count()
    }
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("tensors", &self.tensors.len())
            .field("metadata", &self.metadata.len())
            .field("data_start", &self.data_start)
            .field("alignment", &self.alignment)
            .finish()
    }
}

/// `pos` làm tròn lên bội số của `align`.
pub fn align_up(pos: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (pos + align - 1) & !(align - 1)
}

/// Gợi ý hệ điều hành nạp trước vùng `mmap` để giảm page-fault lúc mở model lạnh.
/// Lỗi (nếu OS không hỗ trợ) được bỏ qua êm theo `docs/B-v1-spec.md §9.1`.
fn prefetch_mmap(_file: &std::fs::File, _map: &Mmap) {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct Win32MemoryRangeEntry {
            virtual_address: *const core::ffi::c_void,
            number_of_bytes: usize,
        }

        type PrefetchFn = unsafe extern "system" fn(
            *mut core::ffi::c_void,
            usize,
            *const Win32MemoryRangeEntry,
            u32,
        ) -> i32;

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetModuleHandleA(lp_module_name: *const u8) -> *mut core::ffi::c_void;
            fn GetProcAddress(
                h_module: *mut core::ffi::c_void,
                lp_proc_name: *const u8,
            ) -> *const core::ffi::c_void;
        }

        // SAFETY: Tìm `PrefetchVirtualMemory` trên `kernel32.dll` đang nạp sẵn (Windows 8+);
        // nếu tồn tại thì gọi với một `Win32MemoryRangeEntry` trỏ tới vùng mmap còn sống.
        unsafe {
            let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast::<u8>());
            if !k32.is_null() {
                let proc_ptr = GetProcAddress(k32, c"PrefetchVirtualMemory".as_ptr().cast::<u8>());
                if !proc_ptr.is_null() {
                    let prefetch: PrefetchFn =
                        std::mem::transmute::<*const core::ffi::c_void, PrefetchFn>(proc_ptr);
                    let entry = Win32MemoryRangeEntry {
                        virtual_address: _map.as_ptr() as *const core::ffi::c_void,
                        number_of_bytes: _map.len(),
                    };
                    let _ = prefetch(GetCurrentProcess(), 1, &entry, 0);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd as _;
        const POSIX_FADV_WILLNEED: i32 = 3;
        const MADV_WILLNEED: i32 = 3;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        // SAFETY: `fd` đang mở hợp lệ và `_map` trỏ tới vùng nhớ mmap dài `_map.len()` byte.
        unsafe {
            let _ = posix_fadvise(_file.as_raw_fd(), 0, _map.len() as i64, POSIX_FADV_WILLNEED);
            let _ = madvise(
                _map.as_ptr() as *mut core::ffi::c_void,
                _map.len(),
                MADV_WILLNEED,
            );
        }
    }
}

/// Đọc tuần tự trên một slice, mọi thao tác đều kiểm tra biên.
pub struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AppError::bad_gguf(format!("{what}: tràn vị trí đọc")))?;
        if end > self.buf.len() {
            return Err(AppError::bad_gguf(format!(
                "{what}: cần {n} byte ở vị trí {} nhưng file chỉ dài {}",
                self.pos,
                self.buf.len()
            )));
        }
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn take_array<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let bytes = self.take(N, what)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    pub fn read_u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    pub fn read_i8(&mut self, what: &str) -> Result<i8> {
        Ok(self.read_u8(what)? as i8)
    }

    pub fn read_u16(&mut self, what: &str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_i16(&mut self, what: &str) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_i32(&mut self, what: &str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_u64(&mut self, what: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_i64(&mut self, what: &str) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_f32(&mut self, what: &str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_f64(&mut self, what: &str) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take_array(what)?))
    }

    pub fn read_bool(&mut self, what: &str) -> Result<bool> {
        match self.read_u8(what)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(AppError::bad_gguf(format!(
                "{what}: giá trị bool phải là 0 hoặc 1, nhận {other}"
            ))),
        }
    }

    /// Chuỗi GGUF: `u64 len` + `len` byte UTF-8.
    pub fn read_string(&mut self, what: &str) -> Result<String> {
        let len = self.read_u64(what)?;
        if len > MAX_STRING_BYTES {
            return Err(AppError::bad_gguf(format!(
                "{what}: chuỗi dài {len} byte, vượt giới hạn {MAX_STRING_BYTES}"
            )));
        }
        let n = len as usize;
        let bytes = self.take(n, what)?;
        // GGUF yêu cầu UTF-8 hợp lệ; từ chối thay vì thay ký tự.
        String::from_utf8(bytes.to_vec())
            .map_err(|e| AppError::bad_gguf(format!("{what}: không phải UTF-8: {e}")))
    }

    /// Đọc một giá trị metadata theo mã kiểu.
    pub fn read_value(&mut self, depth: u32) -> Result<Value> {
        let tag = self.read_u32("metadata value type")?;
        self.read_typed_value(tag, depth)
    }

    fn read_typed_value(&mut self, tag: u32, depth: u32) -> Result<Value> {
        match tag {
            0 => Ok(Value::U8(self.read_u8("u8")?)),
            1 => Ok(Value::I8(self.read_i8("i8")?)),
            2 => Ok(Value::U16(self.read_u16("u16")?)),
            3 => Ok(Value::I16(self.read_i16("i16")?)),
            4 => Ok(Value::U32(self.read_u32("u32")?)),
            5 => Ok(Value::I32(self.read_i32("i32")?)),
            6 => Ok(Value::F32(self.read_f32("f32")?)),
            7 => Ok(Value::Bool(self.read_bool("bool")?)),
            8 => Ok(Value::String(self.read_string("string")?)),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(AppError::bad_gguf(format!(
                        "mảng lồng quá {MAX_ARRAY_DEPTH} cấp"
                    )));
                }
                let inner = self.read_u32("array elem_type")?;
                let len = self.read_u64("array len")?;
                if len > self.remaining() as u64 {
                    return Err(AppError::bad_gguf(format!(
                        "mảng dài {len} phần tử nhưng chỉ còn {} byte",
                        self.remaining()
                    )));
                }
                let mut items = Vec::with_capacity((len as usize).min(MAX_ARRAY_PREALLOC));
                for _ in 0..len {
                    items.push(self.read_typed_value(inner, depth + 1)?);
                }
                Ok(Value::Array(ArrayValue {
                    elem_type: inner,
                    items,
                }))
            }
            10 => Ok(Value::U64(self.read_u64("u64")?)),
            11 => Ok(Value::I64(self.read_i64("i64")?)),
            12 => Ok(Value::F64(self.read_f64("f64")?)),
            other => Err(AppError::bad_gguf(format!(
                "kiểu metadata không hỗ trợ: {other}"
            ))),
        }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub fn read_tensor_info(&mut self) -> Result<TensorInfo> {
        let name = self.read_string("tensor name")?;
        let n_dims = self.read_u32("tensor n_dims")?;
        if n_dims as u64 > 8 {
            return Err(AppError::bad_gguf(format!(
                "{name}: n_dims = {n_dims} quá lớn"
            )));
        }
        let mut ggml_dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = self.read_u64("tensor dim")?;
            ggml_dims.push(
                usize::try_from(d)
                    .map_err(|_| AppError::bad_gguf(format!("{name}: dim {d} vượt usize")))?,
            );
        }
        let ty_raw = self.read_u32("tensor type")?;
        let rel_offset = self.read_u64("tensor offset")?;

        // GGML ghi chiều nhanh nhất trước; đảo lại để khớp thứ tự PyTorch.
        let mut dims = ggml_dims;
        dims.reverse();

        Ok(TensorInfo {
            name,
            dims,
            ty: GgmlType::from_u32(ty_raw),
            rel_offset: usize::try_from(rel_offset)
                .map_err(|_| AppError::bad_gguf("tensor offset vượt usize"))?,
            abs_offset: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_correctly() {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(32, 32), 32);
        assert_eq!(align_up(33, 32), 64);
    }

    #[test]
    fn reader_rejects_out_of_bounds() {
        let buf = [1u8, 2, 3];
        let mut r = ByteReader::new(&buf);
        assert_eq!(r.read_u16("x").unwrap(), 0x0201);
        assert!(r.read_u32("y").is_err());
    }
}
