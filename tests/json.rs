//! Kiểm thử cho parser/serializer JSON thuần Rust (`docs/B-v4-spec.md §5.1 & §11.1`).

use acme_engine::{parse_json, AppError, JsonValue, MAX_JSON_DEPTH};

#[test]
fn roundtrip_vietnamese_escapes_and_surrogate_pair() {
    let raw = r#"{
        "model": "part-a-78m",
        "text": "Xin chào \"Đậu hũ & Cà chua\" \n\t emoji: \uD83D\uDE00",
        "count": 42,
        "ratio": -0.25,
        "ok": true,
        "extra": null,
        "tags": ["chay", "thanh đạm", 1.5]
    }"#;
    let parsed = parse_json(raw).expect("parse hợp lệ");
    assert_eq!(parsed.get_str("model"), Some("part-a-78m"));
    assert_eq!(
        parsed.get_str("text"),
        Some("Xin chào \"Đậu hũ & Cà chua\" \n\t emoji: \u{1F600}")
    );
    assert_eq!(parsed.get_i64("count"), Some(42));
    assert_eq!(parsed.get_f64("ratio"), Some(-0.25));
    assert_eq!(parsed.get_bool("ok"), Some(true));
    assert!(parsed.get("extra").unwrap().is_null());
    assert_eq!(parsed.get("tags").unwrap().as_array().unwrap().len(), 3);

    let serialized = parsed.to_json_string();
    let reparsed = parse_json(&serialized).expect("reparse sau serialize");
    assert_eq!(parsed, reparsed);
}

#[test]
fn nesting_depth_limit_accepts_64_and_rejects_65() {
    let exact_64 = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH),
        "]".repeat(MAX_JSON_DEPTH)
    );
    assert!(parse_json(&exact_64).is_ok());

    let deep_65 = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 1),
        "]".repeat(MAX_JSON_DEPTH + 1)
    );
    let err = parse_json(&deep_65).unwrap_err();
    assert!(matches!(err, AppError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn rejects_malformed_inputs_without_panic() {
    let bad_inputs = [
        "",
        "   ",
        "{",
        "[1, 2,]",
        "{\"a\": 1,}",
        "{\"a\": 01}",
        "{\"a\": 1.} ",
        "{\"a\": 1e}",
        "\"\\uD800\"",
        "\"\\uDC00\"",
        "\"\\uD800\\u0041\"",
        "\"line\nbreak\"",
        "{\"a\":1} trailing",
        "{1: 2}",
    ];
    for bad in bad_inputs {
        let res = parse_json(bad);
        assert!(res.is_err(), "đáng lẽ phải từ chối `{bad}`, nhận {res:?}");
    }
}

#[test]
fn number_serialization_preserves_zero_and_integers() {
    let v = JsonValue::object([
        ("zero", JsonValue::Number(-0.0)),
        ("neg", JsonValue::Number(-12.0)),
        ("exp", JsonValue::Number(3.5)),
    ]);
    let s = v.to_json_string();
    assert!(s.contains("\"zero\":0"), "{s}");
    assert!(s.contains("\"neg\":-12"), "{s}");
    assert!(s.contains("\"exp\":3.5"), "{s}");
}
