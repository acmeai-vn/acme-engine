//! Thread pool cố định chia việc theo hàng ma trận với chiến lược spin-then-park
//! (`docs/B-v1-spec.md §8`).
//!
//! - Nếu `threads <= 1`: thực thi tuần tự ngay trên luồng gọi (0 luồng nền, 0 chi phí đồng bộ).
//! - Mỗi chunk có tối thiểu `MIN_CHUNK_ROWS = 16` phần tử `f32` (= 64 byte = 1 cache line) để
//!   triệt tiêu false sharing khi các luồng ghi vào vùng disjoint của `&mut [f32]`.
//! - Chỉ bật đa luồng khi tổng số hàng `>= PARALLEL_ROW_THRESHOLD` (64).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Số hàng tối thiểu mỗi chunk (= 64 byte = 1 cache line f32).
pub const MIN_CHUNK_ROWS: usize = 16;

/// Ngưỡng số hàng tối thiểu mới chia đa luồng để tránh chi phí đồng bộ trên ma trận nhỏ.
pub const PARALLEL_ROW_THRESHOLD: usize = 64;

/// Thời gian spin nhẹ trước khi ngủ bằng `Condvar` giữa các layer decode.
const SPIN_DURATION: Duration = Duration::from_micros(50);

/// Số lượng lát cắt tối đa trong một lần gộp `parallel_for_batch` (QKV = 3, Gate+Up = 2)
/// không cần cấp phát heap.
const MAX_STACK_BATCH: usize = 8;

/// Ước lượng số luồng mặc định theo `docs/B-v1-spec.md §8.1`:
/// tránh dùng quá nhiều luồng SMT gây tranh chấp L3/RAM bandwidth.
pub fn default_threads() -> usize {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if avail >= 8 {
        (avail / 2).max(4)
    } else {
        avail.min(4)
    }
}

#[derive(Clone, Copy)]
struct RawMutTyped<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: Mỗi worker chỉ truy cập dải phần tử rời nhau (disjoint) trong `RawMutTyped<T>`,
// và lời gọi `run_job` luôn đợi tất cả worker kết thúc trước khi trả về.
unsafe impl<T: Send> Send for RawMutTyped<T> {}
// SAFETY: Như trên — không hai worker nào chạm cùng phần tử của slice.
unsafe impl<T: Send> Sync for RawMutTyped<T> {}

type RawMutSlice = RawMutTyped<f32>;

#[derive(Clone, Copy)]
struct Job {
    ctx: *const (),
    run: unsafe fn(*const (), usize),
}

impl Default for Job {
    fn default() -> Self {
        // SAFETY: `noop` không giải tham chiếu con trỏ hay thực hiện tác vụ nào;
        // chỉ dùng làm giá trị khởi tạo ban đầu trước khi `parallel_for_batch` ghi `Job` thật.
        unsafe fn noop(_: *const (), _: usize) {}
        Self {
            ctx: std::ptr::null(),
            run: noop,
        }
    }
}

// SAFETY: `ctx` chỉ trỏ tới dữ liệu `Sync` trên stack của luồng gọi và sống suốt
// khoảng thời gian từ trước khi `epoch` tăng tới khi `remaining == 0`.
unsafe impl Send for Job {}
// SAFETY: Như trên — worker chỉ đọc qua `&`.
unsafe impl Sync for Job {}

struct PoolInner {
    num_threads: usize,
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    has_panic: AtomicBool,
    worker_panic: Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
    park_lock: Mutex<usize>,
    park_cv: Condvar,
    dispatch_lock: Mutex<()>,
    job: UnsafeCell<Job>,
}

// SAFETY: `job` chỉ được ghi bởi luồng giữ `dispatch_lock` khi `remaining == 0`,
// và chỉ được đọc bởi các worker sau hiệu ứng `SeqCst` trên `epoch`.
unsafe impl Sync for PoolInner {}

/// Thread pool cố định khởi tạo 1 lần trong `Session::new`.
pub struct ThreadPool {
    inner: Arc<PoolInner>,
    handles: Vec<JoinHandle<()>>,
    pin_threads: bool,
}

impl std::fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.inner.num_threads)
            .field("pin_threads", &self.pin_threads)
            .finish()
    }
}

/// Ghim luồng hiện tại vào một CPU logical (best-effort; trả `false` nếu OS từ chối/chưa hỗ trợ).
pub(crate) fn pin_current_thread(worker_id: usize, num_threads: usize) -> bool {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if avail <= 1 {
        return false;
    }
    let step = if avail >= num_threads * 2 { 2 } else { 1 };
    let target_cpu = (worker_id * step) % avail;

    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
        }
        let max_bits = usize::BITS as usize;
        if target_cpu >= max_bits {
            return false;
        }
        let mask = 1usize << target_cpu;
        // SAFETY: `GetCurrentThread()` trả pseudo-handle hợp lệ của luồng gọi hiện tại; `mask != 0`.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }

    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
        }
        let bits = usize::BITS as usize;
        let mut set = [0usize; 16];
        let word = target_cpu / bits;
        if word >= set.len() {
            return false;
        }
        set[word] = 1usize << (target_cpu % bits);
        // SAFETY: `pid = 0` áp dụng cho luồng gọi; `set` là `cpu_set_t` 128-byte hợp lệ.
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = target_cpu;
        false
    }
}

struct RemainingGuard<'a>(&'a AtomicUsize);

impl Drop for RemainingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct WaitRemainingGuard<'a>(&'a AtomicUsize);

impl Drop for WaitRemainingGuard<'_> {
    fn drop(&mut self) {
        while self.0.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}

impl ThreadPool {
    /// Tạo thread pool với `threads` luồng thực thi (tính cả luồng gọi).
    /// `threads <= 1` sẽ không sinh luồng nền nào.
    pub fn new(threads: usize) -> Self {
        Self::with_options(threads, false)
    }

    /// Tạo thread pool kèm tuỳ chọn ghim CPU (`--pin-threads`, best-effort).
    pub fn with_options(threads: usize, pin_threads: bool) -> Self {
        let num_threads = threads.max(1);
        let inner = Arc::new(PoolInner {
            num_threads,
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            worker_panic: Mutex::new(None),
            park_lock: Mutex::new(0),
            park_cv: Condvar::new(),
            dispatch_lock: Mutex::new(()),
            job: UnsafeCell::new(Job::default()),
        });

        if pin_threads && num_threads > 1 {
            let _ = pin_current_thread(0, num_threads);
        }

        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_id in 1..num_threads {
            let shared = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name(format!("mm-worker-{worker_id}"))
                .spawn(move || {
                    if pin_threads {
                        let _ = pin_current_thread(worker_id, num_threads);
                    }
                    worker_loop(shared, worker_id);
                })
                .ok();
            if let Some(h) = handle {
                handles.push(h);
            }
        }
        // Nếu hệ điều hành từ chối tạo đủ luồng, điều chỉnh `num_threads` thực tế
        // — luôn an toàn vì `inner` chỉ được chia sẻ với các luồng đã spawn thành công.
        if handles.len() + 1 != num_threads {
            let actual = handles.len() + 1;
            // Không đổi field `num_threads` sau khi đã chia sẻ Arc: tạo lại nếu spawn thiếu.
            shutdown_and_join(&inner, &mut handles);
            return Self::with_options(actual, pin_threads);
        }

        Self {
            inner,
            handles,
            pin_threads,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.inner.num_threads
    }

    /// Chia đều `out` thành các chunk >= `min_chunk` và gọi `f(row_start, out_slice)`.
    pub fn parallel_for_mut<F>(&self, out: &mut [f32], min_chunk: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let mut slices = [out];
        self.parallel_for_batch(&mut slices, min_chunk, |_, row_start, slice| {
            f(row_start, slice);
        });
    }

    /// Chia đều một slice bất kỳ `out: &mut [T]` thành các chunk bội số `min_chunk`.
    pub fn parallel_for_slice<T: Send + Sync, F>(&self, out: &mut [T], min_chunk: usize, f: F)
    where
        F: Fn(usize, &mut [T]) + Sync,
    {
        let min_chunk = min_chunk.max(1);
        let total_chunks = out.len().div_ceil(min_chunk);
        if self.inner.num_threads <= 1 || total_chunks <= 1 {
            if !out.is_empty() {
                f(0, out);
            }
            return;
        }

        struct SliceCtx<'a, T, F> {
            buf: RawMutTyped<T>,
            min_chunk: usize,
            total_chunks: usize,
            next_chunk: AtomicUsize,
            grain: usize,
            f: &'a F,
        }

        unsafe fn trampoline<T: Send + Sync, F: Fn(usize, &mut [T]) + Sync>(
            ctx_ptr: *const (),
            _worker_id: usize,
        ) {
            // SAFETY: `ctx_ptr` trỏ tới `SliceCtx` hợp lệ suốt thời gian đợi của `run_job`.
            let ctx = unsafe { &*(ctx_ptr as *const SliceCtx<'_, T, F>) };
            loop {
                let gc0 = ctx.next_chunk.fetch_add(ctx.grain, Ordering::Relaxed);
                if gc0 >= ctx.total_chunks {
                    break;
                }
                let gc1 = (gc0 + ctx.grain).min(ctx.total_chunks);
                let start = (gc0 * ctx.min_chunk).min(ctx.buf.len);
                let end = (gc1 * ctx.min_chunk).min(ctx.buf.len);
                if start < end {
                    // SAFETY: Mỗi dải `[gc0, gc1)` chỉ được cấp duy nhất cho 1 worker qua `fetch_add`.
                    let slice = unsafe {
                        std::slice::from_raw_parts_mut(ctx.buf.ptr.add(start), end - start)
                    };
                    (ctx.f)(start, slice);
                }
            }
        }

        let grain = (total_chunks / (self.inner.num_threads * 8)).clamp(1, 16);
        let ctx = SliceCtx {
            buf: RawMutTyped {
                ptr: out.as_mut_ptr(),
                len: out.len(),
            },
            min_chunk,
            total_chunks,
            next_chunk: AtomicUsize::new(0),
            grain,
            f: &f,
        };
        let ctx_ptr = (&ctx as *const SliceCtx<'_, T, F>) as *const ();
        // SAFETY: `ctx` sống qua `run_job`; các worker ghi vào vùng disjoint của `out`.
        unsafe { self.run_job(ctx_ptr, trampoline::<T, F>) };
    }

    unsafe fn run_job(&self, ctx_ptr: *const (), run: unsafe fn(*const (), usize)) {
        let _dispatch_guard = match self.inner.dispatch_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        // SAFETY: Không có worker nào đang chạy công việc trước (`remaining == 0`) và
        // `dispatch_lock` chặn các luồng gọi khác cho tới khi kết thúc.
        unsafe {
            *self.inner.job.get() = Job { ctx: ctx_ptr, run };
        }

        self.inner
            .remaining
            .store(self.inner.num_threads, Ordering::Release);
        let next_epoch = self.inner.epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.inner.epoch.store(next_epoch, Ordering::SeqCst);

        if self.inner.sleeping.load(Ordering::SeqCst) > 0 {
            let mut g = match self.inner.park_lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *g = next_epoch;
            self.inner.park_cv.notify_all();
        }

        let _wait_guard = WaitRemainingGuard(&self.inner.remaining);
        let _self_done = RemainingGuard(&self.inner.remaining);
        // SAFETY: `ctx_ptr` và `run` hợp lệ cho phần việc của `worker_id = 0`.
        unsafe {
            run(ctx_ptr, 0);
        }
        drop(_self_done);
        drop(_wait_guard);
        if self.inner.has_panic.swap(false, Ordering::AcqRel) {
            let payload = self
                .inner
                .worker_panic
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            if let Some(p) = payload {
                std::panic::resume_unwind(p);
            }
        }
    }

    /// Gộp nhiều ma trận đầu ra (ví dụ `Q, K, V` hoặc `gate, up`) vào 1 lần dispatch duy nhất.
    ///
    /// Closure nhận `(matrix_idx, row_start, out_slice)` với các `out_slice` hoàn toàn rời nhau.
    pub fn parallel_for_batch<F>(&self, outs: &mut [&mut [f32]], min_chunk: usize, f: F)
    where
        F: Fn(usize, usize, &mut [f32]) + Sync,
    {
        let min_chunk = min_chunk.max(1);
        let total_rows: usize = outs.iter().map(|s| s.len()).sum();
        let total_chunks: usize = outs.iter().map(|s| s.len().div_ceil(min_chunk)).sum();

        if self.inner.num_threads <= 1
            || total_rows < PARALLEL_ROW_THRESHOLD
            || total_chunks <= 1
            || outs.len() > MAX_STACK_BATCH
        {
            for (m, slice) in outs.iter_mut().enumerate() {
                if !slice.is_empty() {
                    f(m, 0, slice);
                }
            }
            return;
        }

        let mut bufs = [RawMutSlice {
            ptr: std::ptr::null_mut(),
            len: 0,
        }; MAX_STACK_BATCH];
        let mut chunk_counts = [0usize; MAX_STACK_BATCH];
        let n_mats = outs.len();
        for (idx, s) in outs.iter_mut().enumerate() {
            bufs[idx] = RawMutSlice {
                ptr: s.as_mut_ptr(),
                len: s.len(),
            };
            chunk_counts[idx] = s.len().div_ceil(min_chunk);
        }

        struct BatchCtx<'a, F> {
            bufs: [RawMutSlice; MAX_STACK_BATCH],
            chunk_counts: [usize; MAX_STACK_BATCH],
            n_mats: usize,
            min_chunk: usize,
            total_chunks: usize,
            next_chunk: AtomicUsize,
            grain: usize,
            f: &'a F,
        }

        unsafe fn trampoline<F: Fn(usize, usize, &mut [f32]) + Sync>(
            ctx_ptr: *const (),
            _worker_id: usize,
        ) {
            // SAFETY: `ctx_ptr` trỏ tới `BatchCtx` hợp lệ suốt thời gian đợi của `WaitRemainingGuard`.
            let ctx = unsafe { &*(ctx_ptr as *const BatchCtx<'_, F>) };
            loop {
                let gc0 = ctx.next_chunk.fetch_add(ctx.grain, Ordering::Relaxed);
                if gc0 >= ctx.total_chunks {
                    break;
                }
                let gc1 = (gc0 + ctx.grain).min(ctx.total_chunks);
                let mut offset = 0usize;
                for m in 0..ctx.n_mats {
                    let mc = ctx.chunk_counts[m];
                    let m_end = offset + mc;
                    let lo = gc0.max(offset);
                    let hi = gc1.min(m_end);
                    if lo < hi {
                        let lc0 = lo - offset;
                        let lc1 = hi - offset;
                        let row_start = lc0 * ctx.min_chunk;
                        let row_end = (lc1 * ctx.min_chunk).min(ctx.bufs[m].len);
                        if row_start < row_end {
                            // SAFETY: Mỗi dải `[gc0, gc1)` chỉ được cấp duy nhất qua `fetch_add`,
                            // nên các lát cắt `[row_start, row_end)` trên từng ma trận `m` rời nhau hoàn toàn.
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    ctx.bufs[m].ptr.add(row_start),
                                    row_end - row_start,
                                )
                            };
                            (ctx.f)(m, row_start, slice);
                        }
                    }
                    offset = m_end;
                }
            }
        }

        let grain = (total_chunks / (self.inner.num_threads * 8)).clamp(1, 16);
        let ctx = BatchCtx {
            bufs,
            chunk_counts,
            n_mats,
            min_chunk,
            total_chunks,
            next_chunk: AtomicUsize::new(0),
            grain,
            f: &f,
        };

        let ctx_ptr = (&ctx as *const BatchCtx<'_, F>) as *const ();
        // SAFETY: `ctx` sống tới khi `run_job` kết thúc.
        unsafe { self.run_job(ctx_ptr, trampoline::<F>) };
    }

    /// Chia tĩnh `out` theo dải chunk liên tiếp cho từng worker (0 `fetch_add` cho GEMV đều tải).
    pub fn parallel_for_mut_static<F>(&self, out: &mut [f32], min_chunk: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let mut slices = [out];
        self.parallel_for_batch_static(&mut slices, min_chunk, |_, row_start, slice| {
            f(row_start, slice);
        });
    }

    /// Gộp nhiều ma trận đầu ra với phân hoạch tĩnh rời nhau theo `worker_id` (0 atomic contention).
    pub fn parallel_for_batch_static<F>(&self, outs: &mut [&mut [f32]], min_chunk: usize, f: F)
    where
        F: Fn(usize, usize, &mut [f32]) + Sync,
    {
        let min_chunk = min_chunk.max(1);
        let total_rows: usize = outs.iter().map(|s| s.len()).sum();
        let total_chunks: usize = outs.iter().map(|s| s.len().div_ceil(min_chunk)).sum();

        if self.inner.num_threads <= 1
            || total_rows < PARALLEL_ROW_THRESHOLD
            || total_chunks <= 1
            || outs.len() > MAX_STACK_BATCH
        {
            for (m, slice) in outs.iter_mut().enumerate() {
                if !slice.is_empty() {
                    f(m, 0, slice);
                }
            }
            return;
        }

        let mut bufs = [RawMutSlice {
            ptr: std::ptr::null_mut(),
            len: 0,
        }; MAX_STACK_BATCH];
        let mut chunk_counts = [0usize; MAX_STACK_BATCH];
        let n_mats = outs.len();
        for (idx, s) in outs.iter_mut().enumerate() {
            bufs[idx] = RawMutSlice {
                ptr: s.as_mut_ptr(),
                len: s.len(),
            };
            chunk_counts[idx] = s.len().div_ceil(min_chunk);
        }

        struct StaticBatchCtx<'a, F> {
            bufs: [RawMutSlice; MAX_STACK_BATCH],
            chunk_counts: [usize; MAX_STACK_BATCH],
            n_mats: usize,
            min_chunk: usize,
            total_chunks: usize,
            num_threads: usize,
            f: &'a F,
        }

        unsafe fn trampoline_static<F: Fn(usize, usize, &mut [f32]) + Sync>(
            ctx_ptr: *const (),
            worker_id: usize,
        ) {
            // SAFETY: `ctx_ptr` trỏ tới `StaticBatchCtx` hợp lệ suốt thời gian đợi của `WaitRemainingGuard`.
            let ctx = unsafe { &*(ctx_ptr as *const StaticBatchCtx<'_, F>) };
            let base = ctx.total_chunks / ctx.num_threads;
            let rem = ctx.total_chunks % ctx.num_threads;
            let gc0 = worker_id * base + worker_id.min(rem);
            let gc1 = gc0 + base + usize::from(worker_id < rem);
            if gc0 >= gc1 {
                return;
            }
            let mut offset = 0usize;
            for m in 0..ctx.n_mats {
                let mc = ctx.chunk_counts[m];
                let m_end = offset + mc;
                let lo = gc0.max(offset);
                let hi = gc1.min(m_end);
                if lo < hi {
                    let row_start = (lo - offset) * ctx.min_chunk;
                    let row_end = ((hi - offset) * ctx.min_chunk).min(ctx.bufs[m].len);
                    if row_start < row_end {
                        // SAFETY: `[gc0, gc1)` phân hoạch rời nhau theo `worker_id`, các slice không giao nhau.
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                ctx.bufs[m].ptr.add(row_start),
                                row_end - row_start,
                            )
                        };
                        (ctx.f)(m, row_start, slice);
                    }
                }
                offset = m_end;
            }
        }

        let ctx = StaticBatchCtx {
            bufs,
            chunk_counts,
            n_mats,
            min_chunk,
            total_chunks,
            num_threads: self.inner.num_threads,
            f: &f,
        };
        let ctx_ptr = (&ctx as *const StaticBatchCtx<'_, F>) as *const ();
        // SAFETY: `ctx` sống tới khi `run_job` kết thúc.
        unsafe { self.run_job(ctx_ptr, trampoline_static::<F>) };
    }

    /// Phân phối động `n_panels` panel độc lập qua `AtomicUsize::fetch_add(1)` lên 3 buffer rời (`i32`, `f32`, `i32`).
    #[allow(clippy::too_many_arguments)]
    pub fn parallel_for_panels<F>(
        &self,
        n_panels: usize,
        panel_i32: &mut [i32],
        i32_per_panel: usize,
        panel_d: &mut [f32],
        d_per_panel: usize,
        panel_bsum: &mut [i32],
        bsum_per_panel: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [i32], &mut [f32], &mut [i32]) + Sync,
    {
        if n_panels == 0 {
            return;
        }
        assert!(
            panel_i32.len() >= n_panels * i32_per_panel
                && panel_d.len() >= n_panels * d_per_panel
                && panel_bsum.len() >= n_panels * bsum_per_panel
        );
        if n_panels < 2 || self.inner.num_threads <= 1 {
            for p in 0..n_panels {
                let pi = &mut panel_i32[p * i32_per_panel..(p + 1) * i32_per_panel];
                let pd = &mut panel_d[p * d_per_panel..(p + 1) * d_per_panel];
                let pb = &mut panel_bsum[p * bsum_per_panel..(p + 1) * bsum_per_panel];
                f(p, pi, pd, pb);
            }
            return;
        }

        struct PanelCtx<'a, F> {
            pi_ptr: *mut i32,
            pd_ptr: *mut f32,
            pb_ptr: *mut i32,
            i32_per_panel: usize,
            d_per_panel: usize,
            bsum_per_panel: usize,
            n_panels: usize,
            next_panel: AtomicUsize,
            f: &'a F,
        }
        // SAFETY: mỗi `p` nhận từ `next_panel.fetch_add(1)` là duy nhất, trỏ tới đoạn rời nhau trên cả 3 buffer.
        unsafe impl<F: Sync> Sync for PanelCtx<'_, F> {}

        fn trampoline_panels<F: Fn(usize, &mut [i32], &mut [f32], &mut [i32]) + Sync>(
            ctx: *const (),
            _worker_id: usize,
        ) {
            // SAFETY: `ctx` trỏ tới `PanelCtx` hợp lệ sống suốt `run_job`.
            let ctx = unsafe { &*(ctx as *const PanelCtx<'_, F>) };
            loop {
                let p = ctx.next_panel.fetch_add(1, Ordering::Relaxed);
                if p >= ctx.n_panels {
                    break;
                }
                // SAFETY: `p < n_panels` được cấp duy nhất qua `fetch_add(1)`, rời nhau giữa các worker.
                let pi = unsafe {
                    std::slice::from_raw_parts_mut(
                        ctx.pi_ptr.add(p * ctx.i32_per_panel),
                        ctx.i32_per_panel,
                    )
                };
                // SAFETY: cùng biên rời nhau theo `p`.
                let pd = unsafe {
                    std::slice::from_raw_parts_mut(
                        ctx.pd_ptr.add(p * ctx.d_per_panel),
                        ctx.d_per_panel,
                    )
                };
                // SAFETY: cùng biên rời nhau theo `p`.
                let pb = unsafe {
                    std::slice::from_raw_parts_mut(
                        ctx.pb_ptr.add(p * ctx.bsum_per_panel),
                        ctx.bsum_per_panel,
                    )
                };
                (ctx.f)(p, pi, pd, pb);
            }
        }

        let ctx = PanelCtx {
            pi_ptr: panel_i32.as_mut_ptr(),
            pd_ptr: panel_d.as_mut_ptr(),
            pb_ptr: panel_bsum.as_mut_ptr(),
            i32_per_panel,
            d_per_panel,
            bsum_per_panel,
            n_panels,
            next_panel: AtomicUsize::new(0),
            f: &f,
        };
        let ctx_ptr = (&ctx as *const PanelCtx<'_, F>) as *const ();
        // SAFETY: `ctx` sống tới khi `run_job` kết thúc.
        unsafe { self.run_job(ctx_ptr, trampoline_panels::<F>) };
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        shutdown_and_join(&self.inner, &mut self.handles);
    }
}

fn shutdown_and_join(inner: &PoolInner, handles: &mut Vec<JoinHandle<()>>) {
    inner.shutdown.store(true, Ordering::SeqCst);
    {
        let mut g = match inner.park_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *g = usize::MAX;
        inner.park_cv.notify_all();
    }
    for h in handles.drain(..) {
        let _ = h.join();
    }
}

fn worker_loop(inner: Arc<PoolInner>, worker_id: usize) {
    let mut seen_epoch = 0usize;
    loop {
        // Spin nhẹ ~50 µs trước khi ngủ để giảm độ trễ giữa các layer trong pha decode.
        let mut new_epoch = inner.epoch.load(Ordering::Acquire);
        if new_epoch == seen_epoch {
            let start = Instant::now();
            let mut spins = 0u32;
            loop {
                if inner.shutdown.load(Ordering::Acquire) {
                    return;
                }
                new_epoch = inner.epoch.load(Ordering::Acquire);
                if new_epoch != seen_epoch {
                    break;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 0xFF == 0 && start.elapsed() >= SPIN_DURATION {
                    break;
                }
            }
        }

        if new_epoch == seen_epoch {
            inner.sleeping.fetch_add(1, Ordering::SeqCst);
            let mut guard = match inner.park_lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            while inner.epoch.load(Ordering::SeqCst) == seen_epoch {
                if inner.shutdown.load(Ordering::SeqCst) {
                    inner.sleeping.fetch_sub(1, Ordering::SeqCst);
                    return;
                }
                guard = match inner.park_cv.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            new_epoch = inner.epoch.load(Ordering::Acquire);
            inner.sleeping.fetch_sub(1, Ordering::SeqCst);
        }

        if inner.shutdown.load(Ordering::Acquire) {
            return;
        }

        seen_epoch = new_epoch;
        // SAFETY: Khi `epoch` đã đổi sang `seen_epoch`, `job` đã được ghi ổn định bởi
        // coordinator và giữ nguyên cho tới khi `remaining` giảm về 0.
        let job = unsafe { *inner.job.get() };
        let _done = RemainingGuard(&inner.remaining);
        // Bắt panic trên worker để tránh luồng chết làm deadlock các lần dispatch sau,
        // đồng thời chuyển tiếp payload panic về luồng coordinator.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `job.ctx` sống ít nhất tới sau khi `_done` giảm `remaining`.
            unsafe {
                (job.run)(job.ctx, worker_id);
            }
        }));
        if let Err(payload) = res {
            let mut slot = inner.worker_panic.lock().unwrap_or_else(|p| p.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
            inner.has_panic.store(true, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_thread_executes_inline() {
        let pool = ThreadPool::new(1);
        assert_eq!(pool.num_threads(), 1);
        let mut out = vec![0.0f32; 128];
        pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |row_start, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = (row_start + i) as f32;
            }
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i as f32);
        }
    }

    #[test]
    fn multi_thread_disjoint_writes_match_single_thread() {
        let pool1 = ThreadPool::new(1);
        let pool4 = ThreadPool::new(4);
        let pool8 = ThreadPool::new(8);

        for &len in &[17usize, 63, 64, 129, 512, 1519] {
            let mut ref_out = vec![0.0f32; len];
            let mut out4 = vec![0.0f32; len];
            let mut out8 = vec![0.0f32; len];

            let fill = |row_start: usize, slice: &mut [f32]| {
                for (i, slot) in slice.iter_mut().enumerate() {
                    let r = row_start + i;
                    *slot = (r as f32 * 0.37).sin() + r as f32;
                }
            };

            pool1.parallel_for_mut(&mut ref_out, MIN_CHUNK_ROWS, fill);
            pool4.parallel_for_mut(&mut out4, MIN_CHUNK_ROWS, fill);
            pool8.parallel_for_mut(&mut out8, MIN_CHUNK_ROWS, fill);

            assert_eq!(out4, ref_out, "len={len} threads=4");
            assert_eq!(out8, ref_out, "len={len} threads=8");
        }
    }

    #[test]
    fn batch_dispatch_splits_across_matrices() {
        let pool = ThreadPool::new(4);
        let mut q = vec![0.0f32; 256];
        let mut k = vec![0.0f32; 128];
        let mut v = vec![0.0f32; 133];

        pool.parallel_for_batch(&mut [&mut q, &mut k, &mut v], MIN_CHUNK_ROWS, |m, r0, s| {
            for (i, slot) in s.iter_mut().enumerate() {
                *slot = (m * 1000 + r0 + i) as f32;
            }
        });

        for (i, &x) in q.iter().enumerate() {
            assert_eq!(x, i as f32);
        }
        for (i, &x) in k.iter().enumerate() {
            assert_eq!(x, (1000 + i) as f32);
        }
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(x, (2000 + i) as f32);
        }
    }

    #[test]
    fn wakes_workers_after_parking() {
        let pool = ThreadPool::new(4);
        let mut out = vec![0.0f32; 256];
        pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |r0, s| {
            for (i, slot) in s.iter_mut().enumerate() {
                *slot = (r0 + i) as f32;
            }
        });
        // Đợi > 2 ms để các worker kịp park vào Condvar, rồi dispatch lại.
        std::thread::sleep(Duration::from_millis(3));
        pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |r0, s| {
            for (i, slot) in s.iter_mut().enumerate() {
                *slot = ((r0 + i) * 2) as f32;
            }
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, (i * 2) as f32);
        }
    }

    #[test]
    fn stress_repeated_dispatches_stay_deterministic() {
        let pool = ThreadPool::new(4);
        for iter in 0..500usize {
            let len = match iter % 6 {
                0 => 16,
                1 => 63,
                2 => 64,
                3 => 65,
                4 => 257,
                _ => 513,
            };
            let mut out = vec![0.0f32; len];
            pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |r0, slice| {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = ((iter * 1000) + r0 + i) as f32;
                }
            });
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, ((iter * 1000) + i) as f32, "iter={iter} idx={i}");
            }
        }
    }

    #[test]
    fn wait_guard_survives_closure_panic() {
        let pool = ThreadPool::new(4);
        let mut out = vec![0.0f32; 256];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |r0, slice| {
                if r0 == 0 {
                    panic!("simulated worker/coordinator panic");
                }
                for slot in slice.iter_mut() {
                    *slot = 1.0;
                }
            });
        }));
        assert!(res.is_err());

        // Pool vẫn sạch và tiếp tục chạy được bình thường sau panic.
        pool.parallel_for_mut(&mut out, MIN_CHUNK_ROWS, |r0, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = (r0 + i) as f32;
            }
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i as f32);
        }
    }
}
