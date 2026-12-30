//! Bộ đếm Prometheus cho `GET /metrics` (`docs/B-v4-spec.md §5.3`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bench::rss_peak_bytes;

#[derive(Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub queue_depth: AtomicU64,
    pub slots_total: AtomicU64,
    pub slots_busy: AtomicU64,
    pub prefill_tokens_total: AtomicU64,
    pub decode_tokens_total: AtomicU64,
    pub ttft_ms_sum: AtomicU64,
    pub ttft_ms_count: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cached_tokens_total: AtomicU64,
    pub speculative_drafted_total: AtomicU64,
    pub speculative_accepted_total: AtomicU64,
}

impl ServerMetrics {
    pub fn render_prometheus(&self) -> String {
        let mut s = String::new();
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let _ = writeln!(s, "# TYPE minimind_requests_total counter");
        let _ = writeln!(s, "minimind_requests_total {}", g(&self.requests_total));
        let _ = writeln!(s, "# TYPE minimind_requests_active gauge");
        let _ = writeln!(s, "minimind_requests_active {}", g(&self.requests_active));
        let _ = writeln!(s, "# TYPE minimind_queue_depth gauge");
        let _ = writeln!(s, "minimind_queue_depth {}", g(&self.queue_depth));
        let _ = writeln!(s, "# TYPE minimind_slots_total gauge");
        let _ = writeln!(s, "minimind_slots_total {}", g(&self.slots_total));
        let _ = writeln!(s, "# TYPE minimind_slots_busy gauge");
        let _ = writeln!(s, "minimind_slots_busy {}", g(&self.slots_busy));
        let _ = writeln!(s, "# TYPE minimind_prefill_tokens_total counter");
        let _ = writeln!(
            s,
            "minimind_prefill_tokens_total {}",
            g(&self.prefill_tokens_total)
        );
        let _ = writeln!(s, "# TYPE minimind_decode_tokens_total counter");
        let _ = writeln!(
            s,
            "minimind_decode_tokens_total {}",
            g(&self.decode_tokens_total)
        );
        let _ = writeln!(s, "# TYPE minimind_ttft_ms_sum counter");
        let _ = writeln!(s, "minimind_ttft_ms_sum {}", g(&self.ttft_ms_sum));
        let _ = writeln!(s, "# TYPE minimind_ttft_ms_count counter");
        let _ = writeln!(s, "minimind_ttft_ms_count {}", g(&self.ttft_ms_count));
        let _ = writeln!(s, "# TYPE minimind_prefix_cache_hits_total counter");
        let _ = writeln!(
            s,
            "minimind_prefix_cache_hits_total {}",
            g(&self.prefix_cache_hits_total)
        );
        let _ = writeln!(s, "# TYPE minimind_prefix_cached_tokens_total counter");
        let _ = writeln!(
            s,
            "minimind_prefix_cached_tokens_total {}",
            g(&self.prefix_cached_tokens_total)
        );
        let _ = writeln!(s, "# TYPE minimind_speculative_drafted_total counter");
        let _ = writeln!(
            s,
            "minimind_speculative_drafted_total {}",
            g(&self.speculative_drafted_total)
        );
        let _ = writeln!(s, "# TYPE minimind_speculative_accepted_total counter");
        let _ = writeln!(
            s,
            "minimind_speculative_accepted_total {}",
            g(&self.speculative_accepted_total)
        );
        if let Some(rss) = rss_peak_bytes() {
            let _ = writeln!(s, "# TYPE minimind_rss_peak_bytes gauge");
            let _ = writeln!(s, "minimind_rss_peak_bytes {rss}");
        }
        s
    }
}
