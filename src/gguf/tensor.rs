//! Thông tin và chế độ xem (view) zero-copy trên dữ liệu tensor.

use super::types::GgmlType;
use crate::error::{AppError, Result};

/// Mô tả một tensor trong file GGUF.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Kích thước theo **thứ tự PyTorch**, ví dụ `[out_features, in_features]`.
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    /// Offset tương đối so với đầu vùng dữ liệu tensor.
    pub rel_offset: usize,
    /// Offset tuyệt đối trong file (điền sau khi biết `data_start`).
    pub abs_offset: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().map(|&d| d as u64).product()
    }

    /// Số phần tử của một "hàng" = tích các chiều sau chiều đầu.
    pub fn row_elems(&self) -> usize {
        self.dims.iter().skip(1).product::<usize>().max(1)
    }

    pub fn rows(&self) -> usize {
        self.dims.first().copied().unwrap_or(0)
    }

    /// Số byte của dữ liệu tensor. `None` nếu kiểu không xác định được kích thước.
    pub fn nbytes(&self) -> Option<usize> {
        bytes_for(self.ty, self.n_elements())
    }
}

/// `(phần tử, byte)` của một khối, kiểm tra chia hết.
pub fn bytes_for(ty: GgmlType, n_elements: u64) -> Option<usize> {
    let (per_block, bytes_per_block) = ty.block()?;
    let per_block = per_block as u64;
    if !n_elements.is_multiple_of(per_block) {
        return None;
    }
    let blocks = n_elements / per_block;
    usize::try_from(blocks.checked_mul(bytes_per_block as u64)?).ok()
}

/// Chế độ xem zero-copy trên vùng byte của một tensor.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub dims: &'a [usize],
    pub ty: GgmlType,
    pub name: &'a str,
}

impl<'a> TensorView<'a> {
    pub fn new(data: &'a [u8], dims: &'a [usize], ty: GgmlType) -> Self {
        Self {
            data,
            dims,
            ty,
            name: "<tensor>",
        }
    }

    pub fn with_name(data: &'a [u8], dims: &'a [usize], ty: GgmlType, name: &'a str) -> Self {
        Self {
            data,
            dims,
            ty,
            name,
        }
    }

    /// Kích thước theo thứ tự PyTorch.
    pub fn shape(&self) -> &[usize] {
        self.dims
    }

    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn rows(&self) -> usize {
        self.dims.first().copied().unwrap_or(0)
    }

    pub fn row_elems(&self) -> usize {
        self.dims.iter().skip(1).product::<usize>().max(1)
    }

    /// Số byte của một hàng.
    pub fn row_bytes(&self) -> Result<usize> {
        let n = self.row_elems() as u64;
        if let Some(bytes) = bytes_for(self.ty, n) {
            return Ok(bytes);
        }
        if self.ty.is_compute_supported() {
            return Err(AppError::bad_gguf(format!(
                "{}: số phần tử mỗi hàng ({n}) không chia hết kích thước khối của {}",
                self.name,
                self.ty.label()
            )));
        }
        Err(AppError::UnsupportedTensorType(self.ty.as_u32()))
    }

    /// Yêu cầu kiểu tensor tính toán được ở v0.
    pub fn ensure_compute_supported(&self) -> Result<()> {
        if self.ty.is_compute_supported() {
            Ok(())
        } else {
            Err(AppError::UnsupportedTensorType(self.ty.as_u32()))
        }
    }

    /// Copy một hàng ra `Vec<f32>`.
    pub fn row_f32(&self, row: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.row_elems()];
        self.row_into(row, &mut out)?;
        Ok(out)
    }

    /// Giải nén toàn bộ tensor thành `Vec<f32>`.
    ///
    /// Chỉ dùng cho tensor nhỏ (norm weight, bias). Với tensor lớn, dùng `row_f32`.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.n_elements()];
        decode_into(self.data, self.ty, &mut out)?;
        Ok(out)
    }

    /// Giải mã một hàng vào `out` mà không cấp phát (đường nóng của v1).
    pub fn row_into(&self, row: usize, out: &mut [f32]) -> Result<()> {
        let expected_elems = self.row_elems();
        if out.len() != expected_elems {
            return Err(AppError::ShapeMismatch {
                tensor: self.name.to_string(),
                expected: vec![expected_elems],
                got: vec![out.len()],
            });
        }
        let row_bytes = self.row_bytes()?;
        let start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| AppError::bad_gguf(format!("{}: offset hàng tràn", self.name)))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| AppError::bad_gguf(format!("{}: offset hàng tràn", self.name)))?;
        let bytes = self.data.get(start..end).ok_or_else(|| {
            AppError::bad_gguf(format!(
                "{}: hàng {row} vượt quá dữ liệu tensor ({} byte)",
                self.name,
                self.data.len()
            ))
        })?;
        decode_into(bytes, self.ty, out)
    }
}

/// Giải mã `bytes` (theo `ty`) thành `out` f32. Độ dài phải khớp chính xác.
pub fn decode_into(bytes: &[u8], ty: GgmlType, out: &mut [f32]) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            if bytes.len() != out.len() * 4 {
                return Err(AppError::bad_gguf(format!(
                    "f32: {} byte cho {} phần tử",
                    bytes.len(),
                    out.len()
                )));
            }
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
        GgmlType::F16 => {
            if bytes.len() != out.len() * 2 {
                return Err(AppError::bad_gguf(format!(
                    "f16: {} byte cho {} phần tử",
                    bytes.len(),
                    out.len()
                )));
            }
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            }
            Ok(())
        }
        GgmlType::Q8_0 => crate::ops::quant::dequantize_row_q8_0(bytes, out),
        GgmlType::Q4_0 => crate::ops::quant::dequantize_row_q4_0(bytes, out),
        GgmlType::Q5_0 => crate::ops::quant::dequantize_row_q5_0(bytes, out),
        GgmlType::Iq4Nl => crate::ops::quant::dequantize_row_iq4_nl(bytes, out),
        GgmlType::Q4_K => crate::ops::kquants::dequantize_row_q4_k(bytes, out),
        GgmlType::Q6_K => crate::ops::kquants::dequantize_row_q6_k(bytes, out),
        other => Err(AppError::UnsupportedTensorType(other.as_u32())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_math_f16() {
        assert_eq!(bytes_for(GgmlType::F16, 1024), Some(2048));
        assert_eq!(bytes_for(GgmlType::F32, 1024), Some(4096));
    }

    #[test]
    fn byte_math_quantised() {
        // q8_0: 32 phần tử / 34 byte
        assert_eq!(bytes_for(GgmlType::from_u32(8), 64), Some(68));
        // không chia hết khối → None
        assert_eq!(bytes_for(GgmlType::from_u32(8), 33), None);
    }

    #[test]
    fn row_math() {
        let info = TensorInfo {
            name: "w".into(),
            dims: vec![4, 8],
            ty: GgmlType::F32,
            rel_offset: 0,
            abs_offset: 0,
        };
        assert_eq!(info.rows(), 4);
        assert_eq!(info.row_elems(), 8);
        assert_eq!(info.n_elements(), 32);
        assert_eq!(info.nbytes(), Some(128));
    }

    #[test]
    fn decode_f16_values() {
        let v = [1.0f32, -2.5, 0.25];
        let mut bytes = Vec::new();
        for x in v {
            bytes.extend_from_slice(&half::f16::from_f32(x).to_bits().to_le_bytes());
        }
        let mut out = [0f32; 3];
        decode_into(&bytes, GgmlType::F16, &mut out).unwrap();
        assert_eq!(out, v);
    }

    #[test]
    fn row_into_decodes_q8_0_and_q4_0_zero_alloc() {
        let mut row0 = [0.0f32; 32];
        let mut row1 = [0.0f32; 32];
        for i in 0..32 {
            row0[i] = (i as f32 - 16.0) * 0.1;
            row1[i] = ((i as f32) * 0.25).sin();
        }
        let mut q8_bytes = vec![0u8; 2 * 34];
        crate::ops::quant::quantize_row_q8_0_disk(&row0, &mut q8_bytes[..34]).unwrap();
        crate::ops::quant::quantize_row_q8_0_disk(&row1, &mut q8_bytes[34..]).unwrap();

        let dims = [2usize, 32];
        let tv8 = TensorView::with_name(&q8_bytes, &dims, GgmlType::Q8_0, "emb_q8");
        let mut out = [0f32; 32];
        tv8.row_into(1, &mut out).unwrap();
        for (a, b) in row1.iter().zip(out.iter()) {
            assert!((a - b).abs() < 0.015, "{a} vs {b}");
        }

        let mut q4_bytes = vec![0u8; 2 * 18];
        crate::ops::quant::quantize_row_q4_0(&row0, &mut q4_bytes[..18]).unwrap();
        crate::ops::quant::quantize_row_q4_0(&row1, &mut q4_bytes[18..]).unwrap();
        let tv4 = TensorView::with_name(&q4_bytes, &dims, GgmlType::Q4_0, "emb_q4");
        tv4.row_into(1, &mut out).unwrap();
        let d4 = half::f16::from_bits(u16::from_le_bytes([q4_bytes[18], q4_bytes[19]]))
            .to_f32()
            .abs();
        for (a, b) in row1.iter().zip(out.iter()) {
            // Q4_0 có miền bất đối xứng [-8, +7], sai số biên tối đa 1.0 * d + f16 rounding.
            assert!((a - b).abs() <= d4 + 1e-3, "{a} vs {b} (d={d4})");
        }
    }
}
