# Release & Documentation Process — ACME Engine

Mỗi khi hoàn thành **một bản build / phiên bản mới** (hoặc có số đo benchmark phần cứng thật mới) trong repository này, **bắt buộc tự động thực hiện đủ 5 bước sau mà không chờ người dùng nhắc**:

1. **Đồng bộ version crate:** Cập nhật `version` trong `Cargo.toml` và đồng bộ `Cargo.lock` khớp `X.Y.Z` để `acme-engine version` báo đúng phiên bản phát hành.
2. **Cập nhật Changelog (`docs/changelog.vi.md` & `docs/changelog.md`):**
   - Cập nhật bảng tổng quan tiến hóa và bảng tiến trình Native CUDA (nếu có thay đổi CUDA).
   - Thêm hoặc cập nhật mục ``### `vX.Y.Z` `` gồm thay đổi kỹ thuật và **bảng Markdown** kết quả benchmark (ghi nhận ngay khi có số đo phần cứng thật / Colab).
3. **Cập nhật Benchmark & Tài liệu sống:**
   - Cập nhật số liệu nổi bật mới nhất dạng bảng Markdown trong `README.md`, `README.vi.md`, `docs/architecture.md`, `docs/architecture.vi.md`, `docs/manual.md`, `docs/manual.vi.md` và `llms.txt` khi kết quả mới thay thế hoặc vượt số cũ.
   - Giữ quy chuẩn tài liệu: chỉ dùng tên **`ACME Engine`** / **`acme-engine`** (không dùng `Engine B` / `minimind-engine`), không gắn số version vào title/header tổng, UTF-8 không BOM.
4. **Tạo Release tag có bản build riêng theo backend:**
   - Commit và push `main`.
   - Tạo annotated tag `git tag -a vX.Y.Z -m "Release vX.Y.Z"` rồi push `git push origin vX.Y.Z` để kích hoạt `.github/workflows/release.yml`.
   - Release asset tuân theo quy ước đặt tên: `acme-engine-<tag>-<os>-<arch>-<backend>.<ext>`
     - **CPU:** `linux-x86_64-cpu.tar.gz`, `linux-aarch64-cpu.tar.gz`, `windows-x86_64-cpu.zip`, `macos-arm64-cpu.tar.gz`
     - **Native Vulkan 1.3:** `linux-x86_64-vulkan.tar.gz`, `windows-x86_64-vulkan.zip`
     - **Native NVIDIA CUDA `sm_75+`:** `linux-x86_64-cuda.tar.gz`, `windows-x86_64-cuda.zip`
     - **`wgpu` (DX12/Metal/WebGPU):** `linux-x86_64-wgpu.tar.gz`, `windows-x86_64-wgpu.zip`, `macos-arm64-wgpu.tar.gz`
     - **Checksum:** `SHA256SUMS.txt`
5. **Xác nhận workflow đã chạy:** Chạy `gh run list --workflow release.yml --limit 2` và đính kèm link Release / GitHub Actions trong báo cáo cuối lượt.
