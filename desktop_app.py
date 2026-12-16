"""Десктопное приложение OT Assistant на Python (pywebview).

Что делает:
1. Поднимает backend (uvicorn) в фоновом потоке — или подключается к уже запущенному.
2. При необходимости запускает Ollama (`ollama serve`).
3. Открывает нативное окно (Edge WebView2) с веб-интерфейсом.
4. При закрытии окна останавливает то, что запускало само.

Запуск:
    .\\.venv\\Scripts\\python.exe desktop_app.py
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("OT_PORT", "8756"))
BASE_URL = f"http://{HOST}:{PORT}"
OLLAMA_URL = os.environ.get("OT_OLLAMA_URL", "http://127.0.0.1:11434")

PROJECT_ROOT = Path(__file__).resolve().parent
WINDOW_TITLE = "OT Assistant — охрана труда"
STARTUP_TIMEOUT = 60.0
OLLAMA_TIMEOUT = 30.0


def _port_open(url: str, timeout: float = 1.5) -> bool:
    host, port = url.replace("http://", "").replace("https://", "").split(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_health(timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


class Backend:
    """Запуск uvicorn в фоновом потоке внутри этого же процесса."""

    def __init__(self) -> None:
        self.server = None
        self.thread: threading.Thread | None = None
        self.started_by_us = False

    def start(self) -> None:
        if _wait_health(1.0):
            print(f"[backend] уже запущен на {BASE_URL}")
            return

        # Пакет `app` лежит в backend/, поэтому добавляем его в sys.path,
        # чтобы uvicorn мог импортировать `app.asgi:app`.
        backend_dir = str(PROJECT_ROOT / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)

        import uvicorn

        config = uvicorn.Config(
            "app.asgi:app",
            host=HOST,
            port=PORT,
            log_level="warning",
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="uvicorn")
        self.thread.start()
        self.started_by_us = True

        if not _wait_health(STARTUP_TIMEOUT):
            raise RuntimeError(
                f"backend не ответил за {STARTUP_TIMEOUT:.0f} с. "
                "Проверьте зависимости: scripts\\setup.ps1"
            )
        print(f"[backend] готов на {BASE_URL}")

    def stop(self) -> None:
        if self.server is not None and self.started_by_us:
            self.server.should_exit = True
            if self.thread is not None:
                self.thread.join(timeout=5)
            print("[backend] остановлен")


class Ollama:
    """Запуск локального сервера Ollama, если его ещё нет."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.started_by_us = False

    def _executable(self) -> str:
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        candidate = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        return str(candidate) if candidate.exists() else "ollama"

    def start(self) -> None:
        if _port_open(OLLAMA_URL):
            print("[ollama] уже работает")
            return

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(
                [self._executable(), "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self.started_by_us = True
        except OSError as exc:
            print(f"[ollama] не удалось запустить: {exc} — приложение откроется без модели")
            return

        deadline = time.monotonic() + OLLAMA_TIMEOUT
        while time.monotonic() < deadline:
            if _port_open(OLLAMA_URL):
                print("[ollama] готов")
                return
            time.sleep(0.5)
        print("[ollama] не ответила за 30 с — интерфейс откроется без модели")

    def stop(self) -> None:
        if self.process is not None and self.started_by_us:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            print("[ollama] остановлен")


def main() -> None:
    backend = Backend()
    ollama = Ollama()

    # Сначала модель (быстро), затем backend.
    ollama.start()
    try:
        backend.start()
    except RuntimeError as exc:
        print(f"[ошибка] {exc}", file=sys.stderr)
        return

    import webview

    webview.create_window(
        WINDOW_TITLE,
        f"{BASE_URL}/",
        width=1280,
        height=860,
        min_size=(900, 600),
    )

    try:
        webview.start(gui="edgechromium")
    except Exception as exc:  # откат на выбор рендерера по умолчанию
        print(f"[предупреждение] edgechromium недоступен ({exc}), пробую рендерер по умолчанию")
        webview.start()
    # webview.start возвращается, когда окно закрыто.

    backend.stop()
    ollama.stop()
    print("[app] выход")


if __name__ == "__main__":
    main()
