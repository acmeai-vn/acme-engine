//! Ngữ pháp ràng buộc đầu ra (JSON Schema & GBNF), `VocabTrie` và `GrammarMatcher` (`docs/B-v4-spec.md §6`).
//!
//! Toàn bộ module giữ **0 `unsafe`** và tái dùng bitset/arena để đường nóng decode **0 cấp phát heap**.

pub mod cache;
pub mod gbnf;
pub mod matcher;
pub mod schema;
pub mod trie;

pub use cache::CompiledGrammar;
pub use gbnf::{parse_gbnf, ByteSet, Element, Grammar, Rule};
pub use matcher::{GrammarMatcher, GrammarSnapshot};
pub use schema::{
    compile_json_object, compile_json_schema, compile_tool_call_grammar, ToolSchemaRef,
};
pub use trie::VocabTrie;
