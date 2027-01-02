#!/usr/bin/env python3
"""Static CUDA ABI, Q6_K alignment, duplicate kernel, BOM & docs hygiene checker."""

import json
import os
import re
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
EXTS = {".rs", ".cu", ".cuh", ".md", ".txt", ".toml", ".ipynb", ".py", ".yml", ".yaml"}

# 1. BOM check
bom_fails = []
for cur, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in {".git", "target", "node_modules"}]
    for f in files:
        if os.path.splitext(f)[1].lower() in EXTS:
            p = os.path.join(cur, f)
            with open(p, "rb") as fh:
                if fh.read(3) == b"\xef\xbb\xbf":
                    bom_fails.append(p)
print(f"BOM_FAIL={len(bom_fails)}")
for p in bom_fails:
    print("  BOM:", p)

# 2. Notebook JSON validity
nb_path = os.path.join(ROOT, "notebooks", "acme_engine_cuda_colab.ipynb")
with open(nb_path, "r", encoding="utf-8") as fh:
    nb = json.load(fh)
assert "cells" in nb and len(nb["cells"]) > 0
print(f"NOTEBOOK_OK (cells={len(nb['cells'])})")

# 3. Extract CUDA kernels from cuda/*.cu (expanding DEFINE_* macros)
cuda_dir = os.path.join(ROOT, "cuda")
kernel_params = {}
cu_texts = {}
for f in sorted(os.listdir(cuda_dir)):
    if f.endswith(".cu"):
        with open(os.path.join(cuda_dir, f), "r", encoding="utf-8") as fh:
            cu_texts[f] = fh.read()

pat_kernel = re.compile(
    r'extern\s+"C"\s+__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)',
    re.S,
)
dup_kernels = []
for f, txt in cu_texts.items():
    for m in pat_kernel.finditer(txt):
        name = m.group(1)
        args = m.group(2).strip()
        n_args = 0 if (not args or args == "void") else len([a for a in args.split(",") if a.strip()])
        if name != "NAME":
            if name in kernel_params:
                dup_kernels.append((name, kernel_params[name][0], f))
            kernel_params[name] = (f, n_args)
    for m in re.finditer(r"^\s*DEFINE_MATVEC_Q\(([A-Za-z0-9_]+)\s*,", txt, re.M):
        name = m.group(1)
        if name in kernel_params:
            dup_kernels.append((name, kernel_params[name][0], f))
        kernel_params[name] = (f, 6)
    for m in re.finditer(r"^\s*DEFINE_MMQ_SMALL_Q\(([A-Za-z0-9_]+)\s*,", txt, re.M):
        name = m.group(1)
        if name in kernel_params:
            dup_kernels.append((name, kernel_params[name][0], f))
        kernel_params[name] = (f, 7)
    for m in re.finditer(r"^\s*DEFINE_DEQUANT_F16\(([A-Za-z0-9_]+)\s*,", txt, re.M):
        name = m.group(1)
        if name in kernel_params:
            dup_kernels.append((name, kernel_params[name][0], f))
        kernel_params[name] = (f, 5)
    for m in re.finditer(r"^\s*DEFINE_MMQ_PREFILL[A-Z0-9_]*\(([A-Za-z0-9_]+)\s*,", txt, re.M):
        name = m.group(1)
        if name in kernel_params:
            dup_kernels.append((name, kernel_params[name][0], f))
        kernel_params[name] = (f, 8)
print(f"DUP_KERNELS={len(dup_kernels)}")
for d in dup_kernels:
    print("  DUP:", d)

# 4. Extract loaded symbols from src/gpu_cuda/device.rs
with open(os.path.join(ROOT, "src", "gpu_cuda", "device.rs"), "r", encoding="utf-8") as fh:
    dev_txt = fh.read()
loaded_set = set(re.findall(r'get_fn\([^,]+,\s*"([A-Za-z0-9_]+)"', dev_txt, re.S))
defined_set = set(kernel_params.keys())

missing_in_cu = sorted(loaded_set - defined_set)
unused_in_rs = sorted(defined_set - loaded_set)
print(f"KERNELS_LOADED={len(loaded_set)} KERNELS_DEFINED={len(defined_set)}")
if missing_in_cu:
    print("  MISSING_IN_CU:", missing_in_cu)
if unused_in_rs:
    print("  UNUSED_IN_RS:", unused_in_rs)

# 5. ABI param count checks
expected_abi = {
    "acme_qk_norm_rope_kv_append": 26,
    "acme_qk_norm_rope_kv_append_paged": 27,
    "acme_qk_norm_rope_kv_append_batched": 18,
    "acme_qk_norm_rope_kv_append_paged_batched": 23,
    "acme_qk_norm_rope_kv_append_packed": 23,
    "acme_qk_norm_rope_kv_append_packed_paged": 24,
    "acme_qk_norm_rope_kv_append_packed_f16": 24,
    "acme_qk_norm_rope_kv_append_packed_f16_paged": 25,
    "acme_rmsnorm_f16": 6,
    "acme_rmsnorm_f32": 6,
    "acme_rmsnorm_q8_1": 8,
    "acme_swiglu_f16": 4,
    "acme_swiglu_packed_f16": 4,
    "acme_swiglu_packed_f16_in": 4,
    "acme_matvec_q6_k_r4_dp4a": 6,
    "acme_matvec_q4_k_multi_dp4a": 12,
    "acme_mmq_small_q6_k_dp4a": 7,
    "acme_mmq_small_q4_k_multi_dp4a": 13,
    "acme_kv_shift_rope": 17,
    "acme_flash_attn_prefill": 16,
    "acme_flash_attn_prefill_f16": 17,
    "acme_flash_attn_prefill_paged": 17,
    "acme_flash_attn_prefill_paged_f16": 18,
    "acme_flash_attn_decode_splitk_part": 19,
    "acme_flash_attn_decode_splitk_part_batched": 12,
    "acme_flash_attn_decode_splitk_part_paged_batched": 17,
    "acme_flash_attn_decode_splitk_reduce": 8,
    "acme_flash_attn_decode_splitk_reduce_batched": 9,
    "acme_dequant_f16_q4_k": 5,
    "acme_dequant_f16_q6_k": 5,
}
abi_fails = []
for k, exp in expected_abi.items():
    got = kernel_params.get(k)
    if got is None or got[1] != exp:
        abi_fails.append((k, exp, got))

sess_dir = os.path.join(ROOT, "src", "gpu_cuda", "session")
if os.path.isdir(sess_dir):
    sess_parts = []
    for f in sorted(os.listdir(sess_dir)):
        if f.endswith(".rs"):
            with open(os.path.join(sess_dir, f), "r", encoding="utf-8") as fh:
                sess_parts.append(fh.read())
    sess = "\n".join(sess_parts)
else:
    with open(os.path.join(ROOT, "src", "gpu_cuda", "session.rs"), "r", encoding="utf-8") as fh:
        sess = fh.read()
with open(os.path.join(ROOT, "src", "gpu_cuda", "eagle.rs"), "r", encoding="utf-8") as fh:
    eag = fh.read()

rust_abi_checks = [
    ("session.rs:rmsnorm_f32", sess, r'fn launch_rmsnorm_f32.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 6),
    ("session.rs:rmsnorm_f16", sess, r'fn launch_rmsnorm_f16.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 6),
    ("session.rs:rmsnorm_q8_1", sess, r'fn launch_rmsnorm_q8_1_ptr.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 8),
    ("session.rs:swiglu_f16", sess, r'fn launch_swiglu_f16.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 4),
    ("session.rs:swiglu_packed_f16", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_swiglu_packed_f16"', 4),
    ("session.rs:swiglu_packed_f16_in", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_swiglu_packed_f16_in"', 4),
    ("session.rs:qk_norm_rope_kv_append_packed", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_packed"', 23),
    ("session.rs:qk_norm_rope_kv_append_packed_paged", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_packed_paged"', 24),
    ("session.rs:qk_norm_rope_kv_append_packed_f16", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_packed_f16"', 24),
    ("session.rs:qk_norm_rope_kv_append_packed_f16_paged", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_packed_f16_paged"', 25),
    ("session.rs:qk_norm_rope_kv_append", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append"', 26),
    ("session.rs:qk_norm_rope_kv_append_paged", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_paged"', 27),
    ("session.rs:qk_norm_rope_kv_append_batched", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_batched"', 18),
    ("session.rs:qk_norm_rope_kv_append_paged_batched", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_qk_norm_rope_kv_append_paged_batched"', 23),
    ("eagle.rs:qk_norm_rope_kv_append", eag, r'let mut inv_freq_p = 0u64;\s*let mut params:\s*\[\*mut c_void;\s*(\d+)\]', 26),
    ("session.rs:matvec_q4_k_multi", sess, r'fn launch_matvec_q4_k_multi.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 12),
    ("session.rs:mmq_small_q4_k_multi", sess, r'fn launch_mmq_small_q4_k_multi.*?params:\s*\[\*mut c_void;\s*(\d+)\]', 13),
    ("session.rs:splitk_part", sess, r'let mut p1:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_decode_splitk_part"', 19),
    ("session.rs:splitk_part_batched", sess, r'let mut p1:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_decode_splitk_part_batched"', 12),
    ("session.rs:splitk_part_paged_batched", sess, r'let mut p1:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_decode_splitk_part_paged_batched"', 17),
    ("session.rs:splitk_reduce", sess, r'let mut p2:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_decode_splitk_reduce"', 8),
    ("session.rs:splitk_reduce_batched", sess, r'let mut p2:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_decode_splitk_reduce_batched"', 9),
    ("session.rs:flash_attn_prefill", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_prefill"', 16),
    ("session.rs:flash_attn_prefill_f16", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_prefill_f16"', 17),
    ("session.rs:flash_attn_prefill_paged", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_prefill_paged"', 17),
    ("session.rs:flash_attn_prefill_paged_f16", sess, r'let mut params:\s*\[\*mut c_void;\s*(\d+)\]\s*=\s*\[(?:(?!let mut).)*?"acme_flash_attn_prefill_paged_f16"', 18),
]
for label, src, pat, exp in rust_abi_checks:
    m = re.search(pat, src, re.S)
    got = int(m.group(1)) if m else None
    if got != exp:
        abi_fails.append((label, exp, got))

print(f"ABI_FAIL={len(abi_fails)}")
for row in abi_fails:
    print("  ABI_MISMATCH:", row)

# 6. Q6_K alignment check (no uint2/uint4 source casts on Q6_K in mmq_dp4a.cu or prefill_gemm.cu)
q6k_align_bad = []
mmq_txt = cu_texts["mmq_dp4a.cu"]
for fn_name in [
    "q6k_sb_dot",
    "q6k_row_dot",
    "q6k_small_row_dot",
    "q6k_swar_lane_dot_row2_tok",
    "q6k_small_row2_dot",
    "q6k_swar_lane_dot_row4_tok",
    "q6k_small_row4_dot",
    "acme_matvec_q6_k_dp4a",
    "acme_matvec_q6_k_r4_dp4a",
    "acme_mmq_small_q6_k_dp4a",
]:
    idx = mmq_txt.find(fn_name)
    assert idx != -1, f"missing {fn_name}"
    end = mmq_txt.find("\n}\n", idx)
    body = mmq_txt[idx:end] if end != -1 else mmq_txt[idx:]
    if re.search(r"\buint[24]\b", body):
        q6k_align_bad.append(f"mmq_dp4a.cu:{fn_name}")

pre_txt = cu_texts["prefill_gemm.cu"]
idx = pre_txt.find("acme_dequant_f16_q6_k")
assert idx != -1
end = pre_txt.find("\n}\n", idx)
q6k_deq_body = pre_txt[idx:end] if end != -1 else pre_txt[idx:]
for line in q6k_deq_body.splitlines():
    stripped = line.strip()
    if stripped.startswith("//"):
        continue
    if re.search(r"\buint[24]\b", stripped) and not ("dst_row" in stripped or "lo_v" in stripped or "hi_v" in stripped):
        q6k_align_bad.append(f"prefill_gemm.cu:acme_dequant_f16_q6_k:{stripped}")

print(f"Q6_K_ALIGN_CHECK={'OK' if not q6k_align_bad else 'FAIL'}")
for b in q6k_align_bad:
    print("  BAD:", b)

# 6b. ops.cu `*_impl` helpers must use `kv_pos`, never undefined `pos`, for KV indexing
ops_txt = cu_texts["ops.cu"]
kv_pos_bad = False
for impl_name in (
    "qk_norm_rope_kv_append_impl",
    "qk_norm_rope_kv_append_packed_impl",
    "qk_norm_rope_kv_append_packed_f16_impl",
):
    impl_idx = ops_txt.find(f"void {impl_name}(")
    assert impl_idx != -1, f"missing {impl_name}"
    impl_end = ops_txt.find("\n}\n", impl_idx)
    impl_body = ops_txt[impl_idx:impl_end] if impl_end != -1 else ops_txt[impl_idx:]
    if re.search(r"\bn_ctx\s*\+\s*pos\b", impl_body):
        kv_pos_bad = True
for pk in ("acme_qk_norm_rope_kv_append_packed", "acme_qk_norm_rope_kv_append_packed_f16"):
    p_idx = ops_txt.find(f"void {pk}(")
    assert p_idx != -1, f"missing {pk}"
    p_end = ops_txt.find("\n}\n", p_idx)
    p_body = ops_txt[p_idx:p_end] if p_end != -1 else ops_txt[p_idx:]
    if re.search(r"\bkv_pos\b", p_body):
        kv_pos_bad = True
print(f"OPS_KV_POS_CHECK={'OK' if not kv_pos_bad else 'FAIL'}")

# 6c. flash_attn.cu `acme_flash_attn_prefill_paged` generic fallback must use `blockIdx.y * blockDim.y`
fa_txt = cu_texts["flash_attn.cu"]
pf_idx = fa_txt.find("void acme_flash_attn_prefill_paged(")
assert pf_idx != -1, "missing acme_flash_attn_prefill_paged"
pf_end = fa_txt.find("\n}\n", pf_idx)
pf_body = fa_txt[pf_idx:pf_end] if pf_end != -1 else fa_txt[pf_idx:]
paged_prefill_tbase_ok = (
    "blockIdx.y * 4u" not in pf_body
    and "blockIdx.y * blockDim.y" in pf_body
)
print(f"PAGED_PREFILL_TBASE_CHECK={'OK' if paged_prefill_tbase_ok else 'FAIL'}")

# 6d. flash_attn.cu `flash_attn_prefill_wmma_paged` must avoid conditional `__shfl_sync`
#     deadlock in epilogue and buffer `sS` into `float4` registers + `__syncwarp()` before writing `sP`.
pw_idx = fa_txt.find("void flash_attn_prefill_wmma_paged(")
assert pw_idx != -1, "missing flash_attn_prefill_wmma_paged"
pw_end = fa_txt.find("\n}\n", pw_idx)
pw_body = fa_txt[pw_idx:pw_end] if pw_end != -1 else fa_txt[pw_idx:]
ep_idx = pw_body.find("if (OUT_F16)")
ep_body = pw_body[ep_idx:] if ep_idx != -1 else pw_body
paged_wmma_sync_ok = (
    "__shfl_sync" not in pw_body
    and "const float4* s_row4" in pw_body
    and ep_idx != -1
    and "if (gt < batch)" not in ep_body
)
print(f"PAGED_WMMA_SYNC_CHECK={'OK' if paged_wmma_sync_ok else 'FAIL'}")

# 7. Docs hygiene check
living_docs = [
    "README.md",
    "README.vi.md",
    "CODING_STANDARDS.md",
    "llms.txt",
    os.path.join("docs", "architecture.md"),
    os.path.join("docs", "architecture.vi.md"),
    os.path.join("docs", "manual.md"),
    os.path.join("docs", "manual.vi.md"),
]
legacy_hits = []
ver_headers = []
for rel in living_docs:
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if re.search(r"\b(Engine B|minimind-engine)\b|docs/B-engine-", line):
                legacy_hits.append((rel, i, line.strip()))
            if line.lstrip().startswith("#") and not re.match(r"^###\s+6\.\d+", line.lstrip()) and re.search(r"\bv0\.\d+", line):
                ver_headers.append((rel, i, line.strip()))
print(f"LEGACY_HITS={len(legacy_hits)}")
print(f"VERSION_IN_NON_HISTORY_HEADERS={len(ver_headers)}")

ok = (
    not bom_fails
    and not dup_kernels
    and not missing_in_cu
    and not unused_in_rs
    and len(loaded_set) == 74
    and not abi_fails
    and not q6k_align_bad
    and not kv_pos_bad
    and paged_prefill_tbase_ok
    and paged_wmma_sync_ok
    and not legacy_hits
    and not ver_headers
)
print(f"AUDIT_OVERALL={'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
