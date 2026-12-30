#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHADER_DIR="${SCRIPT_DIR}/../src/gpu_vk/shaders"
SPV_DIR="${SHADER_DIR}/spv"
mkdir -p "${SPV_DIR}"

find_tool() {
  local name="$1"
  if [[ -n "${VK_TOOLS_DIR:-}" && -x "${VK_TOOLS_DIR}/${name}" ]]; then
    echo "${VK_TOOLS_DIR}/${name}"
    return 0
  fi
  if [[ -n "${VULKAN_SDK:-}" && -x "${VULKAN_SDK}/bin/${name}" ]]; then
    echo "${VULKAN_SDK}/bin/${name}"
    return 0
  fi
  if command -v "${name}" >/dev/null 2>&1; then
    command -v "${name}"
    return 0
  fi
  return 1
}

GLSLC="$(find_tool glslc || true)"
GLSLANG="$(find_tool glslangValidator || find_tool glslang || true)"
SPIRV_VAL="$(find_tool spirv-val || true)"

if [[ -z "${GLSLC}" && -z "${GLSLANG}" ]]; then
  echo "Khong tim thay glslc hay glslangValidator/glslang." >&2
  exit 1
fi

count=0
shopt -s nullglob
for comp in "${SHADER_DIR}"/*.comp; do
  base="$(basename "${comp}" .comp)"
  out_spv="${SPV_DIR}/${base}.spv"
  if [[ -n "${GLSLC}" ]]; then
    "${GLSLC}" --target-env=vulkan1.3 -O -fshader-stage=compute "${comp}" -o "${out_spv}"
  else
    "${GLSLANG}" -V --target-env vulkan1.3 -S comp "${comp}" -o "${out_spv}"
  fi
  if [[ -n "${SPIRV_VAL}" ]]; then
    "${SPIRV_VAL}" --target-env vulkan1.3 "${out_spv}"
  fi
  count=$((count + 1))
done

echo "Da bien dich & xac thuc ${count} shader SPIR-V -> ${SPV_DIR}"
