param(
    [string]$Model = "..\models\qwen3-0.6b-q4_0.gguf",
    [int]$PromptTokens = 512,
    [int]$GenTokens = 128,
    [string]$Threads = "auto",
    [string]$Kernel = "auto",
    [string]$Csv = "..\bench\results.csv"
)

$ErrorActionPreference = "Stop"
$EngineDir = Split-Path -Parent $PSScriptRoot

Push-Location $EngineDir
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $cmdArgs = @(
        "bench",
        "--model", $Model,
        "--n-prompt", $PromptTokens,
        "--tokens", $GenTokens,
        "--threads", $Threads,
        "--kernel", $Kernel
    )
    if ($Csv -ne "") {
        $cmdArgs += @("--csv", $Csv)
    }
    & ".\target\release\engine.exe" @cmdArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
