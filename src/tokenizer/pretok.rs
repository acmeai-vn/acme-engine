//! Tách sơ bộ (pre-tokenization) theo đúng biểu thức của GPT-2:
//!
//! ```text
//! '(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! Viết tay thay vì dùng crate `regex` để engine giữ 0 phụ thuộc nặng và
//! chạy nhanh hơn trên chuỗi ngắn.
//!
//! Đầu vào là **văn bản gốc** (chưa ánh xạ byte). Mỗi mảnh trả về sẽ được
//! encode UTF-8 → ánh xạ byte-level ở tầng BPE.

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_digit(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// Thứ tự thử đúng như regex, trả về độ dài mảnh (tính theo số ký tự) bắt đầu tại `i`.
fn match_len(chars: &[char], i: usize) -> usize {
    let n = chars.len();
    let c = chars[i];

    // 1. '(?:s|t|re|ve|m|ll|d)  — không phân biệt hoa thường
    if c == '\'' && i + 1 < n {
        let rest: String = chars[i + 1..(i + 5).min(n)]
            .iter()
            .collect::<String>()
            .to_lowercase();
        for pat in ["re", "ve", "ll", "s", "t", "m", "d"] {
            if rest.starts_with(pat) {
                return 1 + pat.chars().count();
            }
        }
    }

    // 2. ` ?\p{L}+`
    let len = match_run(chars, i, is_letter);
    if len > 0 {
        return len;
    }

    // 3. ` ?\p{N}+`
    let len = match_run(chars, i, is_digit);
    if len > 0 {
        return len;
    }

    // 4. ` ?[^\s\p{L}\p{N}]+`
    let other = |ch: char| !is_space(ch) && !is_letter(ch) && !is_digit(ch);
    let len = match_run(chars, i, other);
    if len > 0 {
        return len;
    }

    // 5./6. khoảng trắng: `\s+(?!\S)` rồi `\s+`
    if is_space(c) {
        let mut end = i;
        while end < n && is_space(chars[end]) {
            end += 1;
        }
        if end == n {
            return end - i;
        }
        // Còn ký tự không phải khoảng trắng phía sau → giữ lại ký tự trắng cuối
        // cùng cho mảnh kế tiếp (đúng như `(?!\S)`).
        if end - i > 1 {
            return end - i - 1;
        }
        return 1;
    }

    // Không khớp nhánh nào (không xảy ra) — tiêu thụ một ký tự để không treo.
    1
}

/// Khớp mẫu ` ?<pred>+` bắt đầu tại `i`, trả về 0 nếu không khớp.
fn match_run(chars: &[char], i: usize, pred: fn(char) -> bool) -> usize {
    let n = chars.len();
    let mut j = i;
    if chars[i] == ' ' && i + 1 < n && pred(chars[i + 1]) {
        j += 1;
    }
    if j < n && pred(chars[j]) {
        while j < n && pred(chars[j]) {
            j += 1;
        }
        return j - i;
    }
    0
}

/// Tách văn bản gốc thành các mảnh.
pub fn split(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let len = match_len(&chars, i).max(1);
        let end = (i + len).min(chars.len());
        out.push(chars[i..end].iter().collect());
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(s: &str) -> Vec<String> {
        split(s)
    }

    #[test]
    fn splits_simple_words() {
        assert_eq!(pieces("hello world"), vec!["hello", " world"]);
    }

    #[test]
    fn leading_space_joins_letters() {
        assert_eq!(pieces("xin chào"), vec!["xin", " chào"]);
    }

    #[test]
    fn splits_numbers_separately() {
        assert_eq!(pieces("abc123"), vec!["abc", "123"]);
    }

    #[test]
    fn punctuation_run_is_one_piece() {
        assert_eq!(pieces("a...b"), vec!["a", "...", "b"]);
    }

    #[test]
    fn contraction_is_one_piece() {
        assert_eq!(pieces("it's"), vec!["it", "'s"]);
        assert_eq!(pieces("I'll"), vec!["I", "'ll"]);
        assert_eq!(pieces("they're"), vec!["they", "'re"]);
    }

    #[test]
    fn double_space_splits_off_one() {
        // Đúng hành vi của `\s+(?!\S)`: giữ một khoảng trắng cho mảnh sau.
        assert_eq!(pieces("a  b"), vec!["a", " ", " b"]);
    }

    #[test]
    fn trailing_space_is_last_piece() {
        assert_eq!(pieces("a "), vec!["a", " "]);
    }

    #[test]
    fn newlines_become_their_own_pieces() {
        assert_eq!(pieces("a\nb"), vec!["a", "\n", "b"]);
    }

    #[test]
    fn empty_input() {
        assert!(pieces("").is_empty());
    }

    #[test]
    fn no_chars_lost() {
        for s in [
            "ăn chay mỗi ngày",
            "Giá 25.000đ — rẻ!",
            "  khoảng   trắng  ",
            "Đại đức Thích Nhất Hạnh (1926–2022)",
            "\tTab\tvà\ndòng\nmới\n",
        ] {
            let joined: String = pieces(s).concat();
            assert_eq!(joined, s, "mất ký tự ở {s:?}");
        }
    }

    #[test]
    fn unicode_letters_stay_together() {
        // Đây là hồi quy cho bug "pretok trên ký tự đã ánh xạ byte".
        assert_eq!(pieces("chào bạn"), vec!["chào", " bạn"]);
    }
}
