<#
.SYNOPSIS
    Установка зависимостей OT Assistant: venv, пакеты, локальная модель Ollama.

.EXAMPLE
    .\scripts\setup.ps1
    .\scripts\setup.ps1 -Model qwen2.5:7b-instruct
    .\scripts\setup.ps1 -SkipModel
#>
param(
    [string]$Model = "qwen2.5:3b-instruct",
    [switch]$SkipModel
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== Python ==" -ForegroundColor Cyan
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python не найден в PATH. Установите Python 3.11+ и повторите."
}
python --version

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Создаю виртуальное окружение .venv" -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "== Зависимости ==" -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt -r requirements-dev.txt
if (-not $?) { throw "Не удалось установить зависимости" }

if (-not (Test-Path (Join-Path $root ".env"))) {
    Copy-Item (Join-Path $root ".env.example") (Join-Path $root ".env")
    Write-Host "Создан .env из .env.example" -ForegroundColor Yellow
}

Write-Host "== Ollama ==" -ForegroundColor Cyan
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Warning "Ollama не установлена. Скачайте установщик: https://ollama.com/download/windows"
    Write-Warning "После установки повторите: .\scripts\setup.ps1"
}
elseif (-not $SkipModel) {
    $env:OT_LOCAL_MODEL = $Model
    Write-Host "Загружаю модель $Model (может занять несколько минут)" -ForegroundColor Cyan
    ollama pull $Model
}

Write-Host "== Проверка окружения ==" -ForegroundColor Cyan
& $venvPython scripts\check_env.py --model $Model
