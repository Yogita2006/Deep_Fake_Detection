# DeepGuard 2.0 setup for Windows (PowerShell).  Usage: .\setup.ps1 [-Torch]
param([switch]$Torch)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
if ($Torch) { & .\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
& .\.venv\Scripts\python.exe -m deepguard2.download_weights
if ($LASTEXITCODE -ne 0) { throw "checkpoint download failed" }
& .\.venv\Scripts\python.exe -m deepguard2.check
Write-Host "`nSetup complete. Start the app with .\run.ps1 and open http://127.0.0.1:5000"
