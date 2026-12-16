<#
.SYNOPSIS
    Запуск backend OT Assistant (FastAPI + uvicorn).

.EXAMPLE
    .\scripts\run.ps1
    .\scripts\run.ps1 -Port 9000 -Reload
#>
param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8756,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Нет .venv. Сначала выполните .\scripts\setup.ps1"
}

$arguments = @("-m", "uvicorn", "app.asgi:app", "--app-dir", "backend", "--host", $HostAddress, "--port", $Port)
if ($Reload) { $arguments += "--reload" }

Write-Host "OT Assistant: http://${HostAddress}:${Port}/health" -ForegroundColor Cyan
& $venvPython @arguments
