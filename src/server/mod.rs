//! Module HTTP Server OpenAI-compatible, Tool Calling, Guardrail và Continuous Batching (`docs/B-v4-spec.md §5, §8`).

pub mod guardrail;
pub mod http;
pub mod log;
pub mod metrics;
pub mod routes;
pub mod scheduler;
pub mod sse;
pub mod tools;

pub use routes::{start_server, RunningServer, ServerConfig};
