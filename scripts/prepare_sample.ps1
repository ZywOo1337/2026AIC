$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ProjectRoot = Split-Path -Parent $RepoRoot
$PythonPath = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$DataPath = Join-Path $ProjectRoot "01_数据\样例原始数据"

if (-not (Test-Path $PythonPath)) {
    throw "缺少 .venv，请先运行 scripts\setup_windows.ps1"
}

Push-Location $RepoRoot
try {
    & $PythonPath -m trisense.prepare --data $DataPath --output "runs\sample_splits" --val-ratio 0.2 --seed 42
}
finally {
    Pop-Location
}
