param(
    [string]$ToolsDir = $env:VK_TOOLS_DIR
)

$ErrorActionPreference = "Stop"

$EngineRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ShaderDir = Join-Path $EngineRoot "src\gpu_vk\shaders"
$SpvDir = Join-Path $ShaderDir "spv"
New-Item -ItemType Directory -Force -Path $SpvDir | Out-Null

function Resolve-Tool([string]$Name) {
    $candidates = @()
    if ($ToolsDir) {
        $candidates += (Join-Path $ToolsDir "$Name.exe")
        $candidates += (Join-Path $ToolsDir $Name)
    }
    if ($env:VULKAN_SDK) {
        $candidates += (Join-Path $env:VULKAN_SDK "Bin\$Name.exe")
        $candidates += (Join-Path $env:VULKAN_SDK "bin\$Name")
    }
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$Glslc = Resolve-Tool "glslc"
$Glslang = Resolve-Tool "glslangValidator"
if (-not $Glslang) { $Glslang = Resolve-Tool "glslang" }
$SpirvVal = Resolve-Tool "spirv-val"

if (-not $Glslc -and -not $Glslang) {
    throw "Khong tim thay glslc hay glslang/glslangValidator. Dat VK_TOOLS_DIR, VULKAN_SDK hoac truyen -ToolsDir."
}

$comps = Get-ChildItem $ShaderDir -File -Filter "*.comp" | Sort-Object Name
if ($comps.Count -eq 0) {
    Write-Host "Khong co file .comp nao trong $ShaderDir"
    exit 0
}

$count = 0
foreach ($f in $comps) {
    $outSpv = Join-Path $SpvDir ($f.BaseName + ".spv")
    if ($Glslc) {
        & $Glslc --target-env=vulkan1.3 -O -fshader-stage=compute $f.FullName -o $outSpv
        if ($LASTEXITCODE -ne 0) {
            throw "glslc that bai khi bien dich $($f.Name)"
        }
    } else {
        & $Glslang -V --target-env vulkan1.3 -S comp $f.FullName -o $outSpv
        if ($LASTEXITCODE -ne 0) {
            throw "glslang that bai khi bien dich $($f.Name)"
        }
    }
    if ($SpirvVal) {
        & $SpirvVal --target-env vulkan1.3 $outSpv
        if ($LASTEXITCODE -ne 0) {
            throw "spirv-val that bai khi kiem chung $($f.BaseName).spv"
        }
    }
    $count += 1
}

Write-Host "Da bien dich & xac thuc $count shader SPIR-V -> $SpvDir (spirv-val=$($null -ne $SpirvVal))"
