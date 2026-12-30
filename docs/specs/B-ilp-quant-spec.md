# Đặc tả kỹ thuật — Lượng tử hoá ILP hai ràng buộc (Pha 1)

| Trường | Giá trị |
|---|---|
| Phạm vi | `minimind-engine` (`engine/`) + công cụ Python offline (`engine/tools/ilp_quant/`) |
| Schema JSON | `schema_version = 1` (UTF-8, **không BOM**) |
| Ràng buộc hệ thống | **0 crate Rust mới**, **0 proc-macro** (`default` & `gpu-vulkan`), **0 `unsafe`** ngoài `gpu_vk/` |

Tài liệu này mô tả **Pha 1** của pipeline lượng tử hoá hai ràng buộc dung lượng–độ trễ theo True Fisher (`arXiv:2612.31117`), được điều chỉnh riêng cho đặc tính thực thi thực tế của **`minimind-engine v0.7.1`** trên CPU AVX-512/AVX2/NEON và Native Vulkan Compute (`dp4a`).

---

## 1. Kiến trúc tổng thể (4 bước)

```text
[1. engine profile-kernels]          [2. calibrate_fisher.py (PyTorch)]
Đo τ(group, f) theo backend thật     1 forward + 1 backward → True Fisher D̂_{t,f}
              │                                        │
              ▼                                        ▼
     kernel_profile.json                        sensitivity.json
              └───────────────► [3. solve_ilp.py] ◄─── Ràng buộc cấu trúc engine
                                (HiGHS / NumPy fallback)
                                        │
                                        ▼
                                    plan.json
                                        │
                                        ▼
                [4. engine quantize --plan plan.json] → model_ilp.gguf
```

---

## 2. Bốn điều chỉnh bắt buộc so với đề xuất gốc (`v0.7.1`)

1. **Loại `F16` mặc định trên Vulkan (`--include-f16` để bật tay):**
   - Trong `engine/src/gpu_vk/pipelines.rs`, `F16` không có kernel `dp4a` và gây hiệu ứng dây chuyền làm tắt `MUL_MAT_ADD`, `SKIP_F32_OUT` và fused `Q8_1` output của Flash-Decoding.
   - Tập ứng viên mặc định trên Vulkan là `{q4_0, q4_k, q6_k, q8_0}` (loại `f16`). Trên CPU vẫn có thể giữ `f16`.
2. **Đo kernel theo đúng nhóm thực thi thật + đủ 3 chỉ số dung lượng:**
   - Đo riêng từng đơn vị thực thi runtime: `qkv_fused`, `qk_fused`, `v_split`, `q_split`, `k_split`, `attn_out`, `ffn_gate_up_fused`, `ffn_gate_split`, `ffn_down`, `lm_head`.
   - Ghi đồng thời `disk_bytes`, `cpu_repack_bytes` (`W4`/`W8`), và `vk_vram_bytes` (khớp đóng gói 8-block `uvec4` trong `gpu_vk/buffer.rs`).
   - Trên CPU, đo thêm chi phí lượng tử hoá activation `act_quant_q8_0_us` (`legacy`) và `act_quant_q8_k_us` (`kquant`) để mô hình hoá chính xác trường hợp trộn họ `legacy`/`kquant`.
3. **Tied Embeddings cộng đủ 2 nguồn True Fisher:**
   - Khi `tie_word_embeddings == true` (`Qwen3-0.6B`, `MiniMind-3`), `token_embd.weight` dùng chung cho cả lookup đầu vào lẫn `lm_head`.
   - Bộ calibrate cộng cả hai độ lệch $\Delta \ell_s$ từ `embed_tokens` và `lm_head` trên cùng mẫu trước khi bình phương thành $\widehat{D}_{\text{embd}, f}$, đồng thời ILP tính dung lượng 1 lần và độ trễ 1 lần ở `lm_head`.
4. **Đối chiếu bit-exact giữa bộ giả lập Python và Rust:**
   - `engine/tools/ilp_quant/quant_sim.py` mô phỏng chính xác từng công thức lượng tử hoá trong `engine/src/ops/quant.rs` và `engine/src/ops/kquants.rs` (kể cả làm tròn `round_away`, `Q4_0` dùng `max_val / -8.0`, `Q4_K` dùng `min(0, sub)`, `Q6_K` dùng `amax / 31.0`).
   - `test_quant_sim_parity.py` kiểm chứng sai số tuyệt đối tối đa `<= 1e-5` so với `engine quantize` trên cả 4 kiểu nén khối + `f16`.

---

## 3. Ràng buộc cấu trúc ILP đặc thù của `minimind-engine`

Với biến nhị phân chọn phương án theo từng nhóm thực thi $g$:

$$\min_{z \in \{0,1\}} \sum_{g, c} \widehat{D}_{g,c}\, z_{g,c} \quad \text{s.t.} \quad \sum_{g,c} \sigma_{g,c}\, z_{g,c} \le \bar{\sigma}, \quad \sum_{g,c} \tau_{g,c}\, z_{g,c} \le \bar{\tau}, \quad \sum_{c} z_{g,c} = 1\;\forall g$$

- **Fusion `Gate+Up`:** luôn gộp thành 1 quyết định `f_gu` chung (`type(gate) == type(up)`), dùng thời gian `ffn_gate_up_fused`.
- **Fusion `QKV` / `QK+V`:** khi `f_qk == f_v` dùng `qkv_fused`; khi cho phép `--allow-split-v` và `f_qk != f_v`, dùng `qk_fused + v_split` (cộng thêm chi phí `act_quant_extra_us` nếu khác họ `legacy`/`kquant` trên CPU).
- **Chia hết block:** tensor có `in_dim % 256 != 0` loại sẵn `q4_k`, `q6_k`; nếu `in_dim % 32 != 0` loại cả `q4_0`, `q8_0`.
- **Norm & 1D:** mọi `*_norm.weight` và tensor 1D luôn giữ cố định ở `f32` (cả trong solver lẫn `engine quantize --plan`).
- **Bộ giải:** ưu tiên `scipy.optimize.milp` (HiGHS); khi môi trường không có `scipy`, `solve_ilp.py` tự dùng bộ giải thuần NumPy (2D Lagrangian dual ascent + feasibility repair + 1-opt/2-opt polish) và kiểm tra chặt cả 2 ràng buộc trước khi xuất `plan.json`.

---

## 4. Hợp đồng JSON (`schema_version = 1`)

### 4.1 `kernel_profile.json` (`engine profile-kernels`)

```json
{
  "schema_version": 1,
  "model": "minimind-3-f32.gguf",
  "arch": "qwen3",
  "backend": "vulkan",
  "device_name": "AMD Radeon 780M Graphics",
  "repack_width": 4,
  "threads": 8,
  "iters": 80,
  "warmup": 12,
  "include_f16": false,
  "tied_embeddings": true,
  "n_layers": 8,
  "d_model": 768,
  "q_width": 768,
  "kv_width": 384,
  "ffn_len": 2432,
  "vocab": 6400,
  "act_quant_q8_0_us": 0.0,
  "act_quant_q8_k_us": 0.0,
  "groups": {
    "qkv_fused": {
      "rows": 1536,
      "cols": 768,
      "formats": {
        "q4_k": { "latency_us": 12.3, "disk_bytes": 663552, "cpu_repack_bytes": 681984, "vk_vram_bytes": 663552 }
      }
    }
  },
  "tensors": [
    { "name": "blk.0.attn_q.weight", "rows": 768, "cols": 768, "role": "attn_q", "layer": 0, "eligible": ["q4_0", "q4_k", "q6_k", "q8_0"] }
  ]
}
```

### 4.2 `sensitivity.json` (`calibrate_fisher.py`)

```json
{
  "schema_version": 1,
  "hf_model": "models/hf/minimind-3",
  "samples": 16,
  "seq_len": 64,
  "tied_embeddings": true,
  "loss_type": "true_fisher",
  "tensors": {
    "blk.0.attn_q.weight": { "q4_0": 0.0123, "q4_k": 0.0045, "q6_k": 0.0008, "q8_0": 0.0001 }
  }
}
```

### 4.3 `plan.json` (`engine quantize --plan`)

Parser `load_quant_plan()` trong `engine/src/quantize.rs` chấp nhận cả hai dạng:
- Dạng bọc khuyến nghị: `{ "schema_version": 1, "metadata": { ... }, "tensors": { "blk.0.attn_q.weight": "q4_k", ... } }`.
- Dạng phẳng: `{ "blk.0.attn_q.weight": "q4_k", ... }`.

---

## 5. Lệnh sử dụng chuẩn

```powershell
# 1. Đo profile kernel thực tế trên Vulkan (mặc định loại F16)
engine\target\release\engine.exe profile-kernels --model models\minimind-3-f32.gguf --device gpu --gpu-backend vulkan --out profile_vk.json

# 2. Tính True Fisher sensitivity offline
python engine\tools\ilp_quant\calibrate_fisher.py --hf-model models\hf\minimind-3 --profile profile_vk.json --out sens.json --samples 16 --seq-len 64

# 3. Giải bài toán ILP hai ràng buộc
python engine\tools\ilp_quant\solve_ilp.py --profile profile_vk.json --sensitivity sens.json --avg-bits 5.0 --out plan.json

# 4. Lượng tử hoá GGUF theo kế hoạch + kiểm chứng cosine
engine\target\release\engine.exe quantize --in models\minimind-3-f32.gguf --out minimind-3-ilp.gguf --plan plan.json --verify
```

---

## 6. Tiêu chí nghiệm thu Pha 1 & Hướng Pha 2

- **Nghiệm thu Pha 1:**
  - `test_quant_sim_parity.py`: `max_abs_diff <= 1e-5` trên cả `f16`, `q8_0`, `q4_0`, `q4_k`, `q6_k`.
  - `cargo test --release --test ilp_quant` và `MM_REQUIRE_VULKAN=1 cargo test --release --features gpu-vulkan --test ilp_quant --test vk_parity -- --test-threads=1` pass 100%.
  - Pipeline E2E trên `MiniMind-3` (`models/minimind-3-f32.gguf` + `models/hf/minimind-3`) sinh `minimind-3-ilp.gguf`, pass `--verify` và benchmark được trên Vulkan Full-GPU.
- **Hướng Pha 2 (đã triển khai ở Gói 2A/2B1/2B2):**
  - Bổ sung kernel CPU + `wgpu` + Native Vulkan cho **`Q5_0`** (`type 6`, `5.50 bpe`, `QK=32`) và **`IQ4_NL`** (`type 20`, `4.50 bpe`, `QK=32`, bảng tra phi tuyến 16 tâm `KVALUES_IQ4NL`) — nâng tổng số shader lên **48 SPIR-V** (`spirv-val=True`) và **35 WGSL**.
  - Bổ sung lệnh đánh giá chất lượng thật **`engine ppl`**, công cụ hiệu chỉnh độ trễ **`engine/tools/ilp_quant/recalibrate_latency.py`**, và tham số **`--target-tok-s`** kèm **`fixed_overhead_us`** trong `solve_ilp.py`.

---

## 7. Pha 2 — `Q5_0`, `IQ4_NL`, `engine ppl` & Hiệu chỉnh độ trễ (`recalibrate_latency.py`)

### 7.1 Hai định dạng lượng tử mới lấp kín biên Pareto (`4.50 → 6.56 bpe`)

| Định dạng | Mã GGML | Khối / Đĩa | CPU repack `W4` / `W8` | Vulkan VRAM (8-block `uvec4`) | Ghi chú kernel |
|---|---:|---:|---:|---:|---|
| **`Q5_0`** | `6` | `32 pt` / `22 B` (`5.50 bpe`) | `96 B` (`6.00 bpe`) / `192 B` | `11 × uvec4 = 176 B / 256 pt` (tail `3 + rem`) | `AVX2`/`AVX-512 VNNI` (`unpack_q5_0_u8`), Vulkan `dotPacked4x8EXT` + `coopmat_128`, `embed_type=6` |
| **`IQ4_NL`** | `20` | `32 pt` / `18 B` (`4.50 bpe`) | `80 B` (`5.00 bpe`) / `160 B` | `9 × uvec4 = 144 B / 256 pt` (tail `1 + rem`) | 1-step LS scale refinement + LUT `KVALUES_IQ4NL`; **AVX2 dùng signed `cvtepi8_epi16 + madd_epi16`** tránh tràn `i16` của `maddubs_epi16`, **AVX-512 VNNI** dùng `lut+128` + `dpbusd_epi32`; tái sử dụng `RepackedQ4_0Block4`/`8` và `pack_uvec4_group8_blocks`; `embed_type=7` |

- Đối chiếu bit-exact `test_quant_sim_parity.py` (`engine quantize` vs `quant_sim.py`): **`max_abs_diff = 0.000e+00`** trên toàn bộ **6** định dạng (`q8_0`, `q4_0`, `q5_0`, `iq4_nl`, `q4_k`, `q6_k`). (Với `iq4_nl`, `quant_sim.py` tích luỹ tuần tự `num`/`den` theo trục `QK=32` để khớp tuyệt đối thứ tự cộng `f32` của Rust.)

### 7.2 Hiệu chỉnh độ trễ (`recalibrate_latency.py`) & `fixed_overhead_us`

- `recalibrate_latency.py` tự sinh các anchor thuần (`iq4_nl`, `q4_0`, `q4_k`, `q5_0`, `q6_k`, `q8_0`) + 1 `anchor_mixed`, đo tốc độ decode thật qua `engine bench`, rồi khớp hồi quy ridge có ràng buộc `T_real_us ≈ c0 + Σ_f α_f · τ_profile(f)` (`c0 >= 0`, `α_f ∈ [0.5, 2.0]`).
- `solve_ilp.py` trừ `fixed_overhead_us` khỏi ngân sách độ trễ (tính từ `--max-latency-us` hoặc `--target-tok-s`) trước khi giải ILP.

### 7.3 Kết quả đo thực tế Pha 2 (AMD Radeon 780M Graphics, Vulkan Full-GPU)

**Hiệu chỉnh sai số độ trễ (`recalibrate_latency.py`, `kv=q8`, `n_prompt=128, tokens=64`):**

| Mô hình | `c0` (µs) | Sai số max trước → sau | Hệ số `α_f` |
|---|---:|---:|---|
| **`Qwen3-0.6B`** | `890.1` | `11.4%` → **`0.2%`** | `iq4_nl=0.935, q4_0=1.029, q4_k=1.006, q5_0=0.987, q6_k=1.002, q8_0=1.022` |
| **`MiniMind-3`** | `881.3` | `28.8%` → **`1.0%`** | `iq4_nl=0.653, q4_0=0.620, q4_k=0.610, q5_0=0.724, q6_k=0.706, q8_0=0.800` |

**Biên Pareto `Qwen3-0.6B` (`pp512 / tg128`, eval text cố định 256 token Anh+Việt, `engine ppl`):**

| Cấu hình | Dung lượng đĩa / VRAM trọng số | RSS đỉnh | **PPL (`eval`)** | `pp512` (`kv=q8`) | **`tg128` (`kv=q8`)** | `pp512 / tg128` (`kv=f16`) | Phân bổ tensor (197 tuyến tính) |
|---|---:|---:|---:|---:|---:|---:|---|
| `f16` (tham chiếu) | `~1.1 GB` | `2724 MB` | **`94.6025`** | `1834.0` | `26.6` | — | all `f16` |
| `q4_k_m` (heuristic) | `400.48 MB` (`381.93 MiB`) | `1039 MB` | `97.3840` | **`2381.4`** | `72.4` | `2385.2 / 73.0` | `q4_k` + `q6_k` |
| **`ilp-balanced`** (`--max-bytes 398M`) | `403.58 MB` (`379.55 MiB` VRAM) | **`1001 MB`** (`-38 MB`) | **`96.6431`** (`-0.74` vs `q4_k_m`) | `2245.7` | **`73.7`** (`+1.3`) | `2290.3 / 70.2` | `iq4_nl=64, q5_0=63, q6_k=35, q4_k=21, q4_0=10, q8_0=4` |
| **`ilp-fast`** (`--max-bytes 385M --target-tok-s 93`) | **`369.61 MB`** (`347.05 MiB` VRAM) | **`932 MB`** (`-107 MB`) | `102.8711` | `2303.6` | **`81.7`** (`+12.8%`) | `2276.5 / 73.6` | `q4_k=66, q4_0=48, q6_k=39, iq4_nl=24, q5_0=17, q8_0=3` |
| `llama.cpp b13141` (`q4_k_m-pad`) | `376.26 MiB` | — | — | `2363.61 ± 48.20` | `78.45 ± 1.18` | `2604.06 / 76.94` | same-session Vulkan `-ngl 99 -fa 1` |

> **Lưu ý phương pháp đo:** `engine bench` đo `tg128` ở **`pos = 512..639`** (sau prefill 512 token), còn `llama-bench` đo `tg128` ở **`pos = 0..127`**. Dung lượng file đĩa của `ilp-balanced` (`403.58 MB`) lớn hơn giới hạn VRAM trọng số (`379.55 MiB`) vì cộng thêm metadata/tokenizer GGUF và 113 tensor norm `f32` (`~5.33 MiB`).

**`MiniMind-3` (`--avg-bits 5.0`, `pp512 / tg128`, `kv=q8`):**

| Cấu hình | Dung lượng đĩa / VRAM trọng số | RSS đỉnh | **PPL (`eval`)** | `pp512` | `tg128` | Phân bổ tensor (57 tuyến tính) |
|---|---:|---:|---:|---:|---:|---|
| `f32` (tham chiếu) | `244.0 MB` | `571 MB` | **`611.7017`** | `4907.0` | `128.5` | all `f32` |
| `q4_k_m` (heuristic) | `41.85 MB` (`39.91 MiB`) | `160 MB` | `719.2355` | **`10268.8`** | **`611.2`** | `q4_k` + `q6_k` |
| **`ilp-p2`** (`--avg-bits 5.0`) | **`40.12 MB`** (`38.08 MiB` VRAM) | **`158 MB`** | **`714.0645`** (`-5.17` vs `q4_k_m`) | `10051.4` | `565.9` | `q5_0=25, iq4_nl=20, q6_k=7, q4_k=4, q4_0=1` |

- `verify`: `ilp-balanced` `mean_cos=0.998122` (`worst=blk.15.ffn_down.weight cos=0.995825`), `ilp-fast` `mean_cos=0.997507` (`worst=blk.10.ffn_down.weight cos=0.995819`), `mm3-ilp-p2` `mean_cos=0.998355` (`worst=blk.0.ffn_down.weight cos=0.996659`).

---

## 8. Sau Pha 2 — `AquaPIC`, Tối ưu kernel Stage 2 & `KVBits` (`MMKV` v1)

Sau Pha 2, ba hướng nghiên cứu từ `research-digests/` đã được triển khai và đo đạc tuần tự trên cùng máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` (`ilp-p2-eval.txt` 256 token giữ tách biệt tuyệt đối khỏi calibration/training).

### 8.1 Đề xuất 1 — Bù lỗi GPTQ Cholesky kiểu `AquaPIC` (`arXiv:2612.36316`)

- **Công cụ:** `engine/tools/ilp_quant/compensate_aquapic.py` (block-Cholesky GPTQ từng layer trên activation thực + tuỳ chọn `--scale-search` + ghi đè trọng số `F32` tạm rồi chạy `engine quantize --plan --verify`) và `engine/tools/ilp_quant/test_aquapic.py`.
- **Chi phí runtime:** **`0`** (không đổi định dạng GGUF, không đổi kernel suy luận).
- **Kiểm chứng đơn vị (`test_aquapic.py`):** tỉ số MSE so với RTN — `q4_0=0.2557`, `iq4_nl=0.2476`, `q5_0=0.2409`, `q4_k=0.5473`, `q6_k=0.5357`, `q8_0=0.2371`; sai lệch lượng tử hoá lại `0.0`; roundtrip GGUF override pass.
- **Kết quả held-out PPL (`backend=vulkan`, `ilp-p2-eval.txt` 256 token) & Vulkan `pp512 / tg128` (`kv=q8`):**

| Mô hình / Cấu hình | Thiết lập `AquaPIC` | `mse_ratio` (calib) | **PPL (`vulkan`)** | So với `q4_k_m` / RTN | `pp512 / tg128` (`RSS`) |
|---|---|---:|---:|---|---:|
| `MiniMind-3` `f32` | — | — | `611.7017` | tham chiếu | — |
| `MiniMind-3` `q4_k_m` | — | — | `719.2355` | baseline | `10268.8 / 611.2` (`160 MB`) |
| `MiniMind-3` `ilp-p2` RTN | — | — | `714.0645` | `-5.17` vs `q4_k_m` | `10051.4 / 565.9` (`158 MB`) |
| **`MiniMind-3` `ilp-p2 + AquaPIC`** | `damp=0.01`, `scale_search=True`, `1691` tok (`64.6s`) | `0.2039` (`-79.6%`) | **`670.1564`** *(hybrid: `685.8240`)* | **`-49.08` vs `q4_k_m` / `-43.91` vs RTN** | (0 đổi runtime) |
| `Qwen3-0.6B` `f16` | — | — | `94.6025` | tham chiếu | — |
| `Qwen3-0.6B` `q4_k_m` (`400.48 MB`) | — | — | `97.3840` | baseline | `2410.0 / 75.7` (`1039 MB`) |
| `Qwen3-0.6B` `ilp-fast` RTN (`369.61 MB`) | — | — | `102.8711` | `+5.49` vs `q4_k_m` | `2368.7 / 82.0` (`932 MB`) |
| `Qwen3-0.6B` `ilp-fast + AquaPIC` | `damp=0.01`, `scale_search=True`, `2065` tok (`438.8s`) | `0.1973` (`-80.3%`) | `106.9145` *(hybrid, **overfit**)* | `+4.04` vs RTN | — |
| **`Qwen3-0.6B` `ilp-fast + AquaPIC`** | **`damp=0.10`, `scale_search=False`, `2065` tok (`431.3s`)** | `0.3619` (`-63.8%`) | **`96.2087`** *(mean_cos `0.997507`)* | **`-1.18` vs `q4_k_m` / `-6.66` vs RTN** | **`2358.0 / 82.6`** (`931 MB`) |
| `Qwen3-0.6B` `ilp-balanced` RTN (`403.58 MB`) | — | — | `96.6431` | `-0.74` vs `q4_k_m` | `2290.7 / 74.5` (`1001 MB`) |
| `Qwen3-0.6B` `ilp-balanced + AquaPIC` | `damp=0.10`, `scale_search=False`, `2065` tok (`426.4s`) | `0.3345` (`-66.6%`) | `98.5946` *(mean_cos `0.998122`)* | `+1.21` vs `q4_k_m` / `+1.95` vs RTN | `2302.8 / 74.7` (`1000 MB`) |

> **Nhận xét trung thực về `damp` và số token calibration:** Trên `Qwen3-0.6B`, `ffn_down` có `in_dim = 3072 > N_tok = 2065` nên ma trận Hessian thiếu hạng. Ở `damp=0.01` + `--scale-search`, GPTQ overfit không gian null (`102.87 → 106.91`). Khi tăng `--damp 0.10` và tắt `--scale-search`, **`ilp-fast` giảm `-6.66` PPL xuống `96.2087` (vượt `Q4_K_M` `97.3840` và chỉ cách `F16` `+1.61`)** trong khi vẫn nhỏ hơn `30.9 MB`, ít RAM hơn `108 MB`, và decode **`82.6 tok/s`** (**`+3.5%` nhanh hơn `llama.cpp b13141` `79.79 tok/s`**). Riêng `ilp-balanced` (đã gần sát `Q4_K_M` nhờ nhiều `iq4_nl`/`q5_0`) hơi tăng nhẹ (`+1.95`) — cần tập calibration lớn hơn (`>= 4096–8192` token trên GPU) để ổn định đều trên mọi plan.

### 8.2 Đề xuất 2 — Tối ưu vi kiến trúc kernel Stage 2 (cùng file `Q4_K_M`)

- **CPU (`engine/src/ops/`):**
  - Thêm `cvt_f16_to_f32` (`simd/{mod,scalar,avx2,avx512,neon}.rs`) và hợp nhất giải mã `f16 → f32` 1 lần/token theo nhóm GQA trong `flash_kv_group_online` (`ops/flash_attn.rs`).
  - Viết lại `gemm_mtile4_q4k_vnni512` (chuyển vị `w0_t/w1_t[c][k4][r]`, tách `sub0`/`sub1`, tích luỹ trực tiếp `accum_dst_512` ≤ `19` thanh ghi ZMM sống, giải nén mỗi khối 1 lần cho mọi panel) và `gemm_mtile4_q6k_vnni512` (`blk_i → dt → p` với `accum_dst_512`).
- **Vulkan (`engine/src/gpu_vk/`):**
  - Đóng gói **`Q6_K`** thành **`14 × uvec4 = 224 B/block`** (`buffer.rs`, `profile_kernels.rs`, `embed_tokens`, `matmul_q6_k_{f16,coopmat}`, `matvec_q6_k_dp4a`); nạp **`uvec2 q8_v2[]`** trong `matvec_{q4_k,q6_k}_dp4a.comp`.
  - Nâng `matmul_{q4_k,q6_k}_coopmat_128.comp` lên **`BK = 64` (`31.0 KB` LDS, `uvec4` load)**; chuyển `qk_norm_rope.comp` sang **Wave32 (`local_size_x = 32`)**, bỏ `red_smem` barrier trên RMSNorm.
- **Kết quả đo cùng phiên (`pp512 / tg128`, `llama.cpp b13141` `qwen3-0.6b-q4_k_m-pad.gguf`):**

| Cấu hình (`Qwen3-0.6B`, 8T) | Trước Stage 2 | **Sau Stage 2** | `llama.cpp b13141` | Ghi chú |
|---|---:|---:|---:|---|
| Vulkan `Q4_K_M kv=q8` | `2381.4 / 72.4` | **`2410.0 / 75.7`** | `2393.88 ± 30.53 / 79.79 ± 0.51` | Prefill **`+28.6`** (**`+0.7%` vượt `llama.cpp`**), Decode **`+3.3` (`+4.6%`)** |
| Vulkan `Q4_K_M kv=f16` | `2385.2 / 73.0` | **`2410.0 / 72.7`** | `2594.68 ± 48.97 / 79.94 ± 1.19` | Prefill `+24.8` |
| Vulkan `ilp-fast kv=q8` | `2303.6 / 81.7` | **`2368.7 / 82.0`** *(+AquaPIC: `2358.0 / 82.6`)* | `2393.88 ± 30.53 / 79.79 ± 0.51` | Prefill `+65.1`, Decode **`+2.8%` / `+3.5%` vượt `llama.cpp`** |
| Vulkan `ilp-balanced kv=q8` | `2245.7 / 73.7` | **`2290.7 / 74.5`** *(+AquaPIC: `2302.8 / 74.7`)* | `2393.88 ± 30.53 / 79.79 ± 0.51` | Prefill `+45.0`, Decode `+0.8` |
| CPU 8T `Q4_K_M kv=f16 W4` | `522.5 / 70.4` | **`691.6 / 75.4`** | — | Prefill **`+169.1` (`+32.4%`)**, Decode **`+5.0` (`+7.1%`)**; `W8`=`629.3 / 60.3` → giữ `Auto=W4` |

### 8.3 Đề xuất 3 — `KVBits` (`arXiv:2612.40502`, *"The 2KB Token"*)

- **Định dạng & công cụ:** sidecar nhị phân **`MMKV` v1**, script offline `engine/tools/kvbits/{train_kvbits,test_kvbits_py}.py` (SVD + KL self-distillation, `test_kvbits_py.py` `max_diff = 0.000e+00`), runtime **`engine/src/kvbits.rs` (`0 unsafe`, `0` alloc decode)** thực thi **Absorbed Latent Attention** trực tiếp trên mã `int4` group-32 mà không khôi phục KV về `[H_kv, D]` `f16`/`f32`.
- **CLI & backend:** cờ `--kvbits <path.kvbits>` tự bật `KvType::KvBits` trên **CPU** và **Native Vulkan** (3 shader mới: `kvbits_encode.comp`, `flash_attn_kvbits_decode.comp`, `flash_attn_kvbits_prefill.comp` — nâng tổng số lên **51 shader GLSL→SPIR-V**, `spirv-val` pass; `wgpu` trả `AppError::Unsupported`). Test `cargo test --features gpu-vulkan --test kvbits`: **`3/3` PASS** (CPU==Vulkan).
- **Mức nén KV VRAM (`Qwen3-0.6B`):**

| Ngữ cảnh | `f16` KV | `q8` (`Q8_G`) | **`KVBits r=64` (`2,016 B/tok`)** | **`KVBits r=128` (`4,032 B/tok`)** |
|---|---:|---:|---:|---:|
| `ctx = 2048` | `224.0 MB` | `126.0 MB` | **`3.9 MB` (`57.4×`)** | **`7.9 MB` (`28.4×`)** |
| `ctx = 2304` | `252.0 MB` | `141.8 MB` | **`4.4 MB` (`57.3×`)** | **`8.9 MB` (`28.3×`)** |

- **Tốc độ Vulkan (`Qwen3-0.6B` `Q4_K_M`, `pp/tg`):**
  - `r=64`: `pp512 / tg128` = `1573.7 / 30.3 tok/s`; `pp2048 / tg128` (`ctx=2304`) = `918.1 / 20.7 tok/s`.
  - `r=128`: `pp512 / tg128` = `1129.3 / 19.1 tok/s`; `pp2048 / tg128` (`ctx=2304`) = `562.3 / 12.5 tok/s`.
  - Tham chiếu `pp2048 / tg128`: `f16` = `1524.5 / 51.7 tok/s`; `q8` = `1531.1 / 59.2 tok/s`.
- **Chẩn đoán chất lượng (`ilp-p2-eval.txt`, held-out 256 tok):**

| Model (`KV` tham chiếu `f16` / `q8`) | Rank | `SVD-only` (`steps=0`) | KL ngắn (`40–60` bước) | KL dài hơn (`rec_w=0.05`, `lr=2e-3`) |
|---|---|---:|---:|---:|
| `MiniMind-3` (`719.47` / `709.89`) | `r=64` | `9066.11` *(CPU==Vulkan)* | `3928.32` (`60` bước, `-56.7%`) | **`3358.17`** (`vulkan`, `120` bước, `27.0s`; `hybrid`: `3267.06`) |
| `MiniMind-3` (`719.47` / `709.89`) | `r=32` | — | `3569.87` (`60` bước) | — |
| `Qwen3-0.6B` (`99.24` / `105.48`) | `r=128` | `599341.89` | `6212.85` (`40` bước, `96.5×` ↓) | **`4338.33`** (`vulkan`, `100` bước, `104.3s`, **`138.2×` ↓**; `hybrid`: `4324.46`) |
| `Qwen3-0.6B` (`99.24` / `105.48`) | `r=64` | — | `8026.43` (`40` bước) | — |

> **Giới hạn hiện tại cần lưu ý:** (1) `flash_attn_kvbits_decode.comp` hiện quét `t = 0..n_kv` tuần tự trên 1 Wave32/head (chưa split-K theo `n_kv`), nên dù VRAM KV giảm **`57.3×`**, decode vẫn chậm hơn `q8` ở `ctx=2048`. (2) Do post-RoPE `K` với `rope_theta = 1e6` mang thành phần DC rất lớn, SVD thuần không trọng số làm PPL vọt cao (`599k`); KL self-distillation kéo giảm **`138×`** chỉ sau `100` bước CPU (`104s`), nhưng để đạt chất lượng ngang `f16`/`q8` theo bài báo vẫn cần tập dữ liệu và số bước huấn luyện dài hơn trên GPU.


### 8.4 Cập nhật `v0.8.1` & `v0.8.2` — Gói 1 (`Q6_K` `105×uvec4`) & Gói 2 (`KVBits` Split-K `dp4a`)

Xem nhật ký chi tiết tại [`docs/B-engine-changelog.md`](B-engine-changelog.md):
- **`v0.8.1` (Gói 1):** đóng gói `Q6_K` kiểu 8-block zero-pad **`105 × uvec4 = 1680 B`** (tail `1 + rem × 13`), `matvec_{q4_k,q6_k}_dp4a` 4-row/subgroup pair-interleaved (`lm_head q6_k 3328.9 → 3225.1 µs`), `kv=f16` zero-conv `flash_attn_prefill_coopmat` + `split_count = div_ceil(128)`, `coopmat_128` `XBuf uvec4`. Đẩy `Q4_K_M kv=q8` lên **`2432.9 / 80.7 tok/s`** (vượt prefill `+2.5%`, ngang decode `llama.cpp b13141` `2374.29 / 80.76`) và `ilp-fast + AquaPIC` lên **`2346.7 / 84.8 tok/s`** (vượt decode **`+5.0%`**).
- **`v0.8.2` (Gói 2):** `E/D` `f16x2` transposed coalesced, `kvbits_encode` `32×8`, Split-K + GQA + `uvec4` + `dp4a` + fused `Q8_1` (`flash_attn_kvbits_decode_reduce.comp`, tổng **52 shader SPIR-V**), và tiled `32×4` Prefill. `KVBits r=64`: `pp512` `1753.6 / 69.5` (**`2.29×`**), `pp2048` `1004.8 / 62.0 tok/s` (**`3.00×`**, **`4.4 MB` KV**); `r=128`: `pp512` `1408.6 / 62.7` (**`3.28×`**), `pp2048` `786.9 / 55.7 tok/s` (**`4.46×`**, **`8.9 MB` KV**). PPL `Qwen3 r=128` = **`4328.27`** (`-0.23%`), `MiniMind-3 r=64` = `3440.08` (`+2.4%`).
