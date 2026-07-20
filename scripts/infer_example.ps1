$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonPath = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonPath)) {
    throw "缺少 .venv，请先运行 scripts\setup_windows.ps1"
}
if (-not $env:TRISENSE_TEST_DATA) {
    throw "请设置 TRISENSE_TEST_DATA 为官方测试集目录。"
}
if (-not $env:TRISENSE_CHECKPOINT) {
    throw "请设置 TRISENSE_CHECKPOINT 为训练得到的 best.pt。"
}

Push-Location $RepoRoot
try {
    & $PythonPath -m trisense.infer `
        --data $env:TRISENSE_TEST_DATA `
        --checkpoint $env:TRISENSE_CHECKPOINT `
        --output "runs\predictions" `
        --zip "runs\submission.zip" `
        --device auto
}
finally {
    Pop-Location
}
