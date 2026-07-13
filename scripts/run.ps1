$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Stematic is not set up yet. Run .\scripts\setup.ps1 first."
}

Set-Location $root
& $python -m stematic

