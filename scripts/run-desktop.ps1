<#
.SYNOPSIS
    Запуск десктопной версии OT Assistant на Python.
.DESCRIPTION
    Запускает встроенный backend и открывает приложение в окне Edge WebView2.
.EXAMPLE
    .\scripts\run-desktop.ps1
#>

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Нет .venv. Сначала выполните .\scripts\setup.ps1"
}

& $venvPython (Join-Path $root "desktop_app.py")
