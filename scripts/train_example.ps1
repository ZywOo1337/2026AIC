$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonPath = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonPath)) {
    throw "缺少 .venv，请先运行 scripts\setup_windows.ps1"
}
if (-not $env:TRISENSE_DATA) {
    throw "请先设置 TRISENSE_DATA 为完整官方训练集目录。不要使用 18 组样例进行正式训练。"
}

Push-Location $RepoRoot
try {
    & $PythonPath -m trisense.train `
        --config "configs\baseline_all.json" `
        --data $env:TRISENSE_DATA `
        --splits "runs\official_splits" `
        --output "runs\train" `
        --device auto
}
finally {
    Pop-Location
}
