$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
if (-not (Test-Path '.\.venv\Scripts\python.exe')) { throw 'Python venv not found: .venv' }
& .\.venv\Scripts\python.exe -m pip --version | Out-Null
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw 'ffmpeg is not on PATH' }
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { Write-Warning 'ollama is not on PATH; AI features may fail.' }
Write-Host ''
Write-Host 'AIClipAgent - repaired launcher' -ForegroundColor Cyan
Write-Host 'Project:' $Root
Write-Host ''
& .\.venv\Scripts\python.exe -m compileall app
if ($LASTEXITCODE -ne 0) { throw 'Python compile check failed.' }
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
