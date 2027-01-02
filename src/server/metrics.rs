//! Bộ đếm & histogram Prometheus lock-free cho `GET /metrics` (`acme_*`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bench::rss_peak_bytes;

pub const TTFT_MS_BOUNDS: [u64; 11] = [5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000];
pub const TPOT_MS_BOUNDS: [u64; 10] = [1, 2, 5, 10, 20, 35, 50, 100, 250, 500];
pub const QUEUE_WAIT_MS_BOUNDS: [u64; 10] = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 5000];

/// Histogram cố định bucket không cấp phát heap, không lock.
pub struct AtomicHistogram<const N: usize> {
    bounds: &'static [u64],
    buckets: [AtomicU64; N],
    overflow: AtomicU64,
    sum: AtomicU64,
    count: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    pub fn new(bounds: &'static [u64]) -> Self {
        assert_eq!(bounds.len(), N, "histogram bounds length mismatch");
        Self {
            bounds,
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, val: u64) {
        self.sum.fetch_add(val, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        for (i, &b) in self.bounds.iter().enumerate() {
            if val <= b {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.overflow.fetch_add(1, Ordering::Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub fn render_prometheus(&self, name: &str, out: &mut String) {
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cumulative = 0u64;
        for (i, &b) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{b}\"}} {cumulative}");
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let _ = writeln!(out, "{name}_sum {}", self.sum.load(Ordering::Relaxed));
        let _ = writeln!(out, "{name}_count {}", self.count.load(Ordering::Relaxed));
    }
}

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub queue_depth: AtomicU64,
    pub queue_rejected_total: AtomicU64,
    pub http_connections_active: AtomicU64,
    pub http_connections_max: AtomicU64,
    pub http_connections_rejected_total: AtomicU64,
    pub http_keepalive_requests_total: AtomicU64,
    pub requests_timed_out_total: AtomicU64,
    pub slots_total: AtomicU64,
    pub slots_busy: AtomicU64,
    pub prefill_tokens_total: AtomicU64,
    pub decode_tokens_total: AtomicU64,
    pub ttft_ms: AtomicHistogram<11>,
    pub tpot_ms: AtomicHistogram<10>,
    pub queue_wait_ms: AtomicHistogram<10>,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cached_tokens_total: AtomicU64,
    pub kv_blocks_total: AtomicU64,
    pub kv_blocks_used: AtomicU64,
    pub kv_blocks_cached_prefix: AtomicU64,
    pub kv_preemptions_total: AtomicU64,
    pub speculative_drafted_total: AtomicU64,
    pub speculative_accepted_total: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_active: AtomicU64::new(0),
            queue_depth: AtomicU64::new(0),
            queue_rejected_total: AtomicU64::new(0),
            http_connections_active: AtomicU64::new(0),
            http_connections_max: AtomicU64::new(0),
            http_connections_rejected_total: AtomicU64::new(0),
            http_keepalive_requests_total: AtomicU64::new(0),
            requests_timed_out_total: AtomicU64::new(0),
            slots_total: AtomicU64::new(0),
            slots_busy: AtomicU64::new(0),
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            ttft_ms: AtomicHistogram::new(&TTFT_MS_BOUNDS),
            tpot_ms: AtomicHistogram::new(&TPOT_MS_BOUNDS),
            queue_wait_ms: AtomicHistogram::new(&QUEUE_WAIT_MS_BOUNDS),
            prefix_cache_hits_total: AtomicU64::new(0),
            prefix_cached_tokens_total: AtomicU64::new(0),
            kv_blocks_total: AtomicU64::new(0),
            kv_blocks_used: AtomicU64::new(0),
            kv_blocks_cached_prefix: AtomicU64::new(0),
            kv_preemptions_total: AtomicU64::new(0),
            speculative_drafted_total: AtomicU64::new(0),
            speculative_accepted_total: AtomicU64::new(0),
        }
    }
}

impl ServerMetrics {
    pub fn render_prometheus(&self) -> String {
        let mut s = String::new();
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let _ = writeln!(s, "# TYPE acme_requests_total counter");
        let _ = writeln!(s, "acme_requests_total {}", g(&self.requests_total));
        let _ = writeln!(s, "# TYPE acme_requests_active gauge");
        let _ = writeln!(s, "acme_requests_active {}", g(&self.requests_active));
        let _ = writeln!(s, "# TYPE acme_queue_depth gauge");
        let _ = writeln!(s, "acme_queue_depth {}", g(&self.queue_depth));
        let _ = writeln!(s, "# TYPE acme_queue_rejected_total counter");
        let _ = writeln!(
            s,
            "acme_queue_rejected_total {}",
            g(&self.queue_rejected_total)
        );
        let _ = writeln!(s, "# TYPE acme_http_connections_active gauge");
        let _ = writeln!(
            s,
            "acme_http_connections_active {}",
            g(&self.http_connections_active)
        );
        let _ = writeln!(s, "# TYPE acme_http_connections_max gauge");
        let _ = writeln!(
            s,
            "acme_http_connections_max {}",
            g(&self.http_connections_max)
        );
        let _ = writeln!(s, "# TYPE acme_http_connections_rejected_total counter");
        let _ = writeln!(
            s,
            "acme_http_connections_rejected_total {}",
            g(&self.http_connections_rejected_total)
        );
        let _ = writeln!(s, "# TYPE acme_http_keepalive_requests_total counter");
        let _ = writeln!(
            s,
            "acme_http_keepalive_requests_total {}",
            g(&self.http_keepalive_requests_total)
        );
        let _ = writeln!(s, "# TYPE acme_requests_timed_out_total counter");
        let _ = writeln!(
            s,
            "acme_requests_timed_out_total {}",
            g(&self.requests_timed_out_total)
        );
        let _ = writeln!(s, "# TYPE acme_slots_total gauge");
        let _ = writeln!(s, "acme_slots_total {}", g(&self.slots_total));
        let _ = writeln!(s, "# TYPE acme_slots_busy gauge");
        let _ = writeln!(s, "acme_slots_busy {}", g(&self.slots_busy));
        let _ = writeln!(s, "# TYPE acme_prefill_tokens_total counter");
        let _ = writeln!(
            s,
            "acme_prefill_tokens_total {}",
            g(&self.prefill_tokens_total)
        );
        let _ = writeln!(s, "# TYPE acme_decode_tokens_total counter");
        let _ = writeln!(
            s,
            "acme_decode_tokens_total {}",
            g(&self.decode_tokens_total)
        );
        self.ttft_ms.render_prometheus("acme_ttft_ms", &mut s);
        self.tpot_ms.render_prometheus("acme_tpot_ms", &mut s);
        self.queue_wait_ms
            .render_prometheus("acme_queue_wait_ms", &mut s);
        let _ = writeln!(s, "# TYPE acme_prefix_cache_hits_total counter");
        let _ = writeln!(
            s,
            "acme_prefix_cache_hits_total {}",
            g(&self.prefix_cache_hits_total)
        );
        let _ = writeln!(s, "# TYPE acme_prefix_cached_tokens_total counter");
        let _ = writeln!(
            s,
            "acme_prefix_cached_tokens_total {}",
            g(&self.prefix_cached_tokens_total)
        );
        let _ = writeln!(s, "# TYPE acme_kv_blocks_total gauge");
        let _ = writeln!(s, "acme_kv_blocks_total {}", g(&self.kv_blocks_total));
        let _ = writeln!(s, "# TYPE acme_kv_blocks_used gauge");
        let _ = writeln!(s, "acme_kv_blocks_used {}", g(&self.kv_blocks_used));
        let _ = writeln!(s, "# TYPE acme_kv_blocks_cached_prefix gauge");
        let _ = writeln!(
            s,
            "acme_kv_blocks_cached_prefix {}",
            g(&self.kv_blocks_cached_prefix)
        );
        let _ = writeln!(s, "# TYPE acme_kv_preemptions_total counter");
        let _ = writeln!(
            s,
            "acme_kv_preemptions_total {}",
            g(&self.kv_preemptions_total)
        );
        let _ = writeln!(s, "# TYPE acme_speculative_drafted_total counter");
        let _ = writeln!(
            s,
            "acme_speculative_drafted_total {}",
            g(&self.speculative_drafted_total)
        );
        let _ = writeln!(s, "# TYPE acme_speculative_accepted_total counter");
        let _ = writeln!(
            s,
            "acme_speculative_accepted_total {}",
            g(&self.speculative_accepted_total)
        );
        if let Some(rss) = rss_peak_bytes() {
            let _ = writeln!(s, "# TYPE acme_rss_peak_bytes gauge");
            let _ = writeln!(s, "acme_rss_peak_bytes {rss}");
        }
        s
    }
}
