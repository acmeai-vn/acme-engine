//! Ánh xạ byte ↔ ký tự của GPT-2 (byte-level BPE).
//!
//! Văn bản được chuyển thành byte UTF-8, rồi mỗi byte được ánh xạ sang một ký
//! tự Unicode in được để có thể xử lý như chuỗi ký tự.
//!
//! Quy ước (đúng theo `gpt2/encoder.py`):
//!
//! - các byte "đẹp" (`33..=126`, `161..=172`, `174..=255`) → giữ nguyên ký tự tương ứng
//! - các byte còn lại → lần lượt `U+0100 + n` theo thứ tự byte tăng dần
//!
//! Lưu ý: không phải `U+0100 + b` cho byte b, mà là `U+0100 + n` với n là thứ tự
//! của b trong danh sách byte "không đẹp". Sai công thức này sẽ hỏng encode với
//! mọi chuỗi UTF-8 chứa byte 127..=160 hoặc 173 (ví dụ 'à' = C3 A0 có byte 160).

use std::sync::OnceLock;

const OFFSET: u32 = 0x100;

/// Byte → ký tự theo đúng GPT-2 encoder.
pub fn byte_to_char(b: u8) -> char {
    byte_table()[b as usize]
}

fn is_direct(b: u8) -> bool {
    matches!(b, 33..=126 | 161..=172 | 174..=255)
}

fn build_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n: u32 = 0;
    for b in 0u16..=255 {
        let b = b as u8;
        t[b as usize] = if is_direct(b) {
            b as char
        } else {
            let c = char::from_u32(OFFSET + n).expect("0x100..0x1FF là scalar hợp lệ");
            n += 1;
            c
        };
    }
    t
}

/// Bảng tra 256 ký tự, dựng một lần.
pub fn byte_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(build_table)
}

/// Bảng nghịch: ký tự → byte.
pub fn char_table() -> &'static std::collections::HashMap<char, u8> {
    static TABLE: OnceLock<std::collections::HashMap<char, u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        byte_table()
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u8))
            .collect()
    })
}

/// Chuỗi ký tự (đã ánh xạ) → byte gốc → chuỗi UTF-8.
pub fn chars_to_bytes_string(chars: &[char]) -> Vec<u8> {
    let table = char_table();
    chars.iter().filter_map(|c| table.get(c).copied()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_letters_are_themselves() {
        assert_eq!(byte_to_char(b'a'), 'a');
        assert_eq!(byte_to_char(b'~'), '~');
        assert_eq!(byte_to_char(b'!'), '!');
    }

    #[test]
    fn control_bytes_are_shifted() {
        // 0..=32 là 33 byte đầu tiên trong nhóm "không đẹp" → 0x100..0x120
        assert_eq!(byte_to_char(0), '\u{100}');
        assert_eq!(byte_to_char(10), '\u{10a}');
        assert_eq!(byte_to_char(32), '\u{120}');
        // 127 theo sau 32 trong nhóm không đẹp → 0x121 (không phải 0x17f!)
        assert_eq!(byte_to_char(127), '\u{121}');
        assert_eq!(byte_to_char(160), '\u{142}');
        assert_eq!(byte_to_char(173), '\u{143}');
    }

    #[test]
    fn high_bytes_are_kept() {
        assert_eq!(byte_to_char(161), '\u{a1}');
        assert_eq!(byte_to_char(172), '\u{ac}');
        assert_eq!(byte_to_char(174), '\u{ae}');
        assert_eq!(byte_to_char(255), '\u{ff}');
    }

    #[test]
    fn table_is_a_bijection() {
        let mut seen = std::collections::HashSet::new();
        for &c in byte_table().iter() {
            assert!(seen.insert(c), "ký tự trùng: {c:?}");
        }
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn roundtrip_every_byte() {
        for b in 0u16..=255 {
            let c = byte_to_char(b as u8);
            assert_eq!(char_table()[&c], b as u8);
        }
    }

    #[test]
    fn roundtrip_vietnamese_bytes() {
        let s = "ăn chay rất lành";
        let chars: Vec<char> = s.bytes().map(byte_to_char).collect();
        let back = chars_to_bytes_string(&chars);
        assert_eq!(String::from_utf8(back).unwrap(), s);
    }
}
