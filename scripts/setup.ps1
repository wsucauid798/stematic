$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$bootstrapPython = (Get-Command python -ErrorAction Stop).Source
$bootstrapVenv = Join-Path $root ".bootstrap-venv"
$uv = Join-Path $bootstrapVenv "Scripts\uv.exe"

if (-not (Test-Path $uv)) {
    & $bootstrapPython -m venv $bootstrapVenv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create the bootstrap environment." }
    & (Join-Path $bootstrapVenv "Scripts\python.exe") -m pip install uv
    if ($LASTEXITCODE -ne 0) { throw "Failed to install uv." }
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $root ".python"
$env:UV_CACHE_DIR = Join-Path $root ".uv-cache"

& $uv python install 3.14 --install-dir $env:UV_PYTHON_INSTALL_DIR --no-bin
if ($LASTEXITCODE -ne 0) { throw "Failed to install Python 3.14." }
& $uv venv .venv --python 3.14 --managed-python --clear
if ($LASTEXITCODE -ne 0) { throw "Failed to create the Python 3.14 environment." }
& $uv pip install --python .\.venv\Scripts\python.exe -e ".[dev,inference]" --torch-backend auto
if ($LASTEXITCODE -ne 0) { throw "Failed to install Stematic's dependencies." }

Write-Host ""
Write-Host "Stematic is ready. Start it with: .\scripts\run.ps1" -ForegroundColor Green
