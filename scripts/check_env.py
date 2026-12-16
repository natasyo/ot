"""Проверка окружения: Python, CPU, RAM, диск, доступность Ollama.

Запускается без сторонних зависимостей (stdlib), чтобы работать до установки пакетов:
    python scripts/check_env.py [--model qwen2.5:3b-instruct]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import urllib.request

OLLAMA_URL = os.environ.get("OT_OLLAMA_URL", "http://127.0.0.1:11434")


def setup_console() -> None:
    """Переводит консоль Windows в UTF-8, иначе кириллица выводится мусором."""
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def total_memory_gb() -> float | None:
    if sys.platform != "win32":
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / 1024 / 1024
        except OSError:
            return None
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullTotalPhys / 1024**3


def ollama_models() -> list[str] | None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as response:
            data = json.load(response)
    except Exception:
        return None
    return sorted(item.get("name", "") for item in data.get("models", []))


def main() -> int:
    setup_console()
    parser = argparse.ArgumentParser(description="Проверка окружения для OT Assistant")
    parser.add_argument("--model", default=os.environ.get("OT_LOCAL_MODEL", "qwen2.5:3b-instruct"))
    args = parser.parse_args()

    print(f"Python:        {sys.version.split()[0]} ({sys.executable})")
    print(f"Платформа:     {sys.platform}")
    print(f"Ядра CPU:      {os.cpu_count()}")

    memory = total_memory_gb()
    if memory is None:
        print("RAM:           не удалось определить")
    else:
        verdict = "недостаточно" if memory < 8 else "ок"
        print(f"RAM:           {memory:.1f} ГБ ({verdict}, рекомендуется 16 ГБ)")

    free = shutil.disk_usage(os.path.abspath(os.sep)).free / 1024**3 if sys.platform == "win32" else None
    if free is not None:
        print(f"Свободно на C: {free:.1f} ГБ")

    models = ollama_models()
    if models is None:
        print(f"Ollama:        НЕДОСТУПНА ({OLLAMA_URL})")
        print("               Установите: https://ollama.com/download/windows")
        return 1

    print(f"Ollama:        доступна, моделей: {len(models)}")
    for name in models:
        marker = "  <- ожидаемая" if args.model and name.startswith(args.model.split(":")[0]) else ""
        print(f"               - {name}{marker}")

    if args.model and not any(name.startswith(args.model) for name in models):
        print(f"               Модель '{args.model}' не найдена: ollama pull {args.model}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
