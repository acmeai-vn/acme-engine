//! Kiểu tensor của GGML/GGUF.
//!
//! v2 hỗ trợ tính toán `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K` và `Q6_K`, đồng thời
//! nhận diện bảng kích thước cho các kiểu lượng tử khác khi `inspect`.

/// Kiểu dữ liệu tensor theo mã GGML.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4_K,
    Q6_K,
    Iq4Nl,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            14 => Self::Q6_K,
            20 => Self::Iq4Nl,
            other => Self::Other(other),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q6_K => 14,
            Self::Iq4Nl => 20,
            Self::Other(v) => v,
        }
    }

    /// Bảng thông tin duy nhất cho mọi mã GGML: `(tên, (phần_tử/khối, byte/khối))`.
    fn spec(self) -> Option<(&'static str, Option<(usize, usize)>)> {
        let entry = match self.as_u32() {
            0 => ("f32", Some((1, 4))),
            1 => ("f16", Some((1, 2))),
            2 => ("q4_0", Some((32, 18))),
            3 => ("q4_1", Some((32, 20))),
            6 => ("q5_0", Some((32, 22))),
            7 => ("q5_1", Some((32, 24))),
            8 => ("q8_0", Some((32, 34))),
            9 => ("q8_1", Some((32, 36))),
            10 => ("q2_k", Some((256, 84))),
            11 => ("q3_k", Some((256, 110))),
            12 => ("q4_k", Some((256, 144))),
            13 => ("q5_k", Some((256, 176))),
            14 => ("q6_k", Some((256, 210))),
            15 => ("q8_k", Some((256, 292))),
            20 => ("iq4_nl", Some((32, 18))),
            24 => ("i8", Some((1, 1))),
            25 => ("i16", Some((1, 2))),
            26 => ("i32", Some((1, 4))),
            27 => ("i64", Some((1, 8))),
            28 => ("f64", Some((1, 8))),
            29 => ("iq1_m", Some((256, 56))),
            30 => ("bf16", Some((1, 2))),
            _ => return None,
        };
        Some(entry)
    }

    /// Tên ngắn, ổn định (dùng cho log và test).
    pub fn name(self) -> &'static str {
        self.spec().map_or("other", |(name, _)| name)
    }

    /// Nhãn để in ra: tên nếu biết, ngược lại `type{n}`.
    pub fn label(self) -> String {
        match self.spec() {
            Some((name, _)) => name.to_string(),
            None => format!("type{}", self.as_u32()),
        }
    }

    /// `(số phần tử mỗi khối, số byte mỗi khối)`.
    ///
    /// Trả `None` với kiểu chưa biết kích thước.
    pub fn block(self) -> Option<(usize, usize)> {
        self.spec().and_then(|(_, block)| block)
    }

    /// Số byte của một phần tử, chỉ với kiểu không nén khối.
    pub fn elem_bytes(self) -> Option<usize> {
        match self.block()? {
            (1, bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Kiểu dữ liệu hỗ trợ tính toán đầy đủ (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q4_K`, `Q6_K`).
    pub fn is_compute_supported(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Q4_0
                | Self::Q5_0
                | Self::Q8_0
                | Self::Q4_K
                | Self::Q6_K
                | Self::Iq4Nl
        )
    }

    /// Kiểu lượng tử hoá theo khối (`Q4_0`, `Q5_0`, `IQ4_NL`, `Q8_0`, `Q4_K`, `Q6_K`).
    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Q4_K | Self::Q6_K | Self::Iq4Nl
        )
    }

    /// Kiểu lượng tử hoá thế hệ cũ (`QK = 32`: `Q4_0`, `Q5_0`, `IQ4_NL`, hoặc `Q8_0`).
    pub fn is_legacy_quant(self) -> bool {
        matches!(self, Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Iq4Nl)
    }

    /// Kiểu lượng tử hoá K-quant (`QK_K = 256`: `Q4_K` hoặc `Q6_K`).
    pub fn is_kquant(self) -> bool {
        matches!(self, Self::Q4_K | Self::Q6_K)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_known_types() {
        assert_eq!(GgmlType::from_u32(0), GgmlType::F32);
        assert_eq!(GgmlType::from_u32(1), GgmlType::F16);
        assert_eq!(GgmlType::from_u32(8), GgmlType::Q8_0);
        assert_eq!(GgmlType::from_u32(12), GgmlType::Q4_K);
        assert_eq!(GgmlType::from_u32(14), GgmlType::Q6_K);
        assert_eq!(GgmlType::from_u32(8).name(), "q8_0");
        assert_eq!(GgmlType::from_u32(14).name(), "q6_k");
        assert!(GgmlType::Q4_K.is_kquant());
        assert!(GgmlType::Q6_K.is_compute_supported());
    }

    #[test]
    fn unknown_type_is_labelled() {
        let t = GgmlType::from_u32(999);
        assert_eq!(t.label(), "type999");
        assert!(t.block().is_none());
        assert!(!t.is_compute_supported());
    }

    #[test]
    fn block_sizes_are_consistent() {
        assert_eq!(GgmlType::F32.block(), Some((1, 4)));
        assert_eq!(GgmlType::F16.block(), Some((1, 2)));
        assert_eq!(GgmlType::from_u32(8).block(), Some((32, 34)));
        assert_eq!(GgmlType::from_u32(12).block(), Some((256, 144)));
    }
}
