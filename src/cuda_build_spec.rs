//! Pure-`std` multi-architecture CUDA build specification shared by `build.rs` and the library crate.

/// Required kernel `.cu` stems compiled into `$OUT_DIR/<stem>.fatbin`.
pub const EXPECTED_KERNEL_STEMS: [&str; 6] = [
    "mmq_dp4a",
    "prefill_gemm",
    "flash_attn",
    "ops",
    "eagle_cuda",
    "kvbits_cuda",
];

/// Minimum supported SM version (Turing `sm_75`, e.g. Colab T4, supporting `__dp4a` and FP16 Tensor Cores).
pub const MIN_SUPPORTED_SM: u32 = 75;

/// Default target SM architectures intersected with `nvcc --list-gpu-code`.
pub const CANDIDATE_DEFAULT_SMS: [u32; 7] = [75, 80, 86, 89, 90, 100, 120];

/// Fallback SM architectures used when `nvcc --list-gpu-code` is unavailable.
pub const FALLBACK_DEFAULT_SMS: [u32; 5] = [75, 80, 86, 89, 90];

/// Parses `nvcc --list-gpu-code` output into sorted, deduplicated base SM versions.
///
/// Architecture-specific suffixes (e.g. `sm_90a`, `sm_100a`) and virtual `compute_*`
/// targets are ignored so standard forward-compatible SASS/PTX flags are emitted.
pub fn parse_nvcc_list_gpu_code(stdout: &str) -> Vec<u32> {
    let mut sms = Vec::new();
    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("sm_") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(sm) = rest.parse::<u32>() {
            sms.push(sm);
        }
    }
    sms.sort_unstable();
    sms.dedup();
    sms
}

/// Resolves `nvcc` `-gencode` / `-arch=native` flags from `ACME_CUDA_ARCHS`,
/// optional toolkit SM list, and optional detected `native_sm`.
///
/// All SMs `< 75` (pre-Turing) are rejected. For explicit or auto-detected SM lists,
/// the highest SM also embeds virtual PTX (`code=[sm_<hi>,compute_<hi>]`) so newer
/// GPUs can JIT-compile forward without rebuilding.
pub fn resolve_cuda_arch_flags(
    archs_env: Option<&str>,
    supported_sms: Option<&[u32]>,
    native_sm: Option<u32>,
) -> std::result::Result<Vec<String>, String> {
    if let Some(raw) = archs_env {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "ACME_CUDA_ARCHS cannot be empty; expected \"native\" or comma-separated SM versions >= 75"
                    .to_string(),
            );
        }
        if trimmed.eq_ignore_ascii_case("native") {
            if let Some(sm) = native_sm {
                if sm < MIN_SUPPORTED_SM {
                    return Err(format!(
                        "detected native CUDA architecture sm_{sm} is unsupported (minimum is sm_{MIN_SUPPORTED_SM} / Turing)"
                    ));
                }
            }
            return Ok(vec!["-arch=native".to_string()]);
        }

        let mut sms = Vec::new();
        for part in trimmed.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return Err(format!(
                    "empty architecture entry in ACME_CUDA_ARCHS={raw:?}"
                ));
            }
            let digits = token
                .strip_prefix("sm_")
                .or_else(|| token.strip_prefix("SM_"))
                .unwrap_or(token);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "invalid CUDA architecture {token:?} in ACME_CUDA_ARCHS={raw:?}"
                ));
            }
            let sm = digits.parse::<u32>().map_err(|err| {
                format!("invalid CUDA architecture {token:?} in ACME_CUDA_ARCHS={raw:?}: {err}")
            })?;
            if sm < MIN_SUPPORTED_SM {
                return Err(format!(
                    "CUDA architecture sm_{sm} is unsupported (minimum is sm_{MIN_SUPPORTED_SM} / Turing)"
                ));
            }
            sms.push(sm);
        }
        sms.sort_unstable();
        sms.dedup();
        return Ok(format_gencode_flags(&sms));
    }

    let sms: Vec<u32> = match supported_sms {
        Some(supported) if !supported.is_empty() => {
            let filtered: Vec<u32> = CANDIDATE_DEFAULT_SMS
                .iter()
                .copied()
                .filter(|sm| supported.contains(sm))
                .collect();
            if filtered.is_empty() {
                return Err(format!(
                    "nvcc reports no supported sm_{MIN_SUPPORTED_SM}+ architectures from candidate set {:?}",
                    CANDIDATE_DEFAULT_SMS
                ));
            }
            filtered
        }
        _ => FALLBACK_DEFAULT_SMS.to_vec(),
    };

    Ok(format_gencode_flags(&sms))
}

fn format_gencode_flags(sms: &[u32]) -> Vec<String> {
    let mut flags = Vec::with_capacity(sms.len() * 2);
    let last_idx = sms.len().saturating_sub(1);
    for (idx, &sm) in sms.iter().enumerate() {
        flags.push("-gencode".to_string());
        if idx == last_idx {
            flags.push(format!("arch=compute_{sm},code=[sm_{sm},compute_{sm}]"));
        } else {
            flags.push(format!("arch=compute_{sm},code=sm_{sm}"));
        }
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nvcc_filters_suffixes_and_virtual_targets() {
        let out = "\
compute_75
sm_75
sm_80
sm_90a
sm_90
sm_100a
sm_120
sm_86
";
        assert_eq!(parse_nvcc_list_gpu_code(out), vec![75, 80, 86, 90, 120]);
    }

    #[test]
    fn resolve_fallback_blackwell_native_and_errors() {
        let expected_fallback = vec![
            "-gencode",
            "arch=compute_75,code=sm_75",
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-gencode",
            "arch=compute_86,code=sm_86",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-gencode",
            "arch=compute_90,code=[sm_90,compute_90]",
        ];
        assert_eq!(
            resolve_cuda_arch_flags(None, None, None).unwrap(),
            expected_fallback
        );
        assert_eq!(
            resolve_cuda_arch_flags(None, Some(&[]), None).unwrap(),
            expected_fallback
        );

        let blackwell =
            resolve_cuda_arch_flags(None, Some(&[75, 80, 86, 89, 90, 100, 120]), None).unwrap();
        assert_eq!(
            blackwell,
            vec![
                "-gencode",
                "arch=compute_75,code=sm_75",
                "-gencode",
                "arch=compute_80,code=sm_80",
                "-gencode",
                "arch=compute_86,code=sm_86",
                "-gencode",
                "arch=compute_89,code=sm_89",
                "-gencode",
                "arch=compute_90,code=sm_90",
                "-gencode",
                "arch=compute_100,code=sm_100",
                "-gencode",
                "arch=compute_120,code=[sm_120,compute_120]",
            ]
        );

        let explicit = resolve_cuda_arch_flags(Some("sm_89, 75, SM_89"), None, None).unwrap();
        assert_eq!(
            explicit,
            vec![
                "-gencode",
                "arch=compute_75,code=sm_75",
                "-gencode",
                "arch=compute_89,code=[sm_89,compute_89]",
            ]
        );

        assert_eq!(
            resolve_cuda_arch_flags(Some("native"), None, Some(75)).unwrap(),
            vec!["-arch=native"]
        );
        assert_eq!(
            resolve_cuda_arch_flags(Some("native"), None, None).unwrap(),
            vec!["-arch=native"]
        );

        assert!(resolve_cuda_arch_flags(Some("native"), None, Some(70)).is_err());
        assert!(resolve_cuda_arch_flags(Some("70"), None, None).is_err());
        assert!(resolve_cuda_arch_flags(Some(""), None, None).is_err());
        assert!(resolve_cuda_arch_flags(Some("80,,89"), None, None).is_err());
        assert!(resolve_cuda_arch_flags(Some("sm_abc"), None, None).is_err());
        assert!(resolve_cuda_arch_flags(None, Some(&[60, 70]), None).is_err());
    }
}
