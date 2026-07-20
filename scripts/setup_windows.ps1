$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = Join-Path $RepoRoot ".venv"
$PythonPath = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "未找到 uv。请先安装 uv，或按照 README 使用 Python 3.10-3.12 手工创建虚拟环境。"
}

Push-Location $RepoRoot
try {
    uv venv $VenvPath --python 3.12
    uv pip install --python $PythonPath torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python $PythonPath "numpy>=2.1,<3" "Pillow>=11,<13" "pytest>=8.3,<10" "ruff>=0.9,<1"
    uv pip install --python $PythonPath --editable . --no-deps
    & $PythonPath -m trisense.smoke --forward --train-forward
    Write-Host "环境安装与冒烟测试完成。" -ForegroundColor Green
}
finally {
    Pop-Location
}
