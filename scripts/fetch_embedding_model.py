"""Скачивание модели эмбеддингов (ONNX) для офлайн-работы.

    python scripts/fetch_embedding_model.py
    python scripts/fetch_embedding_model.py --model intfloat/multilingual-e5-base
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = PROJECT_ROOT / "backend" / "data" / "models" / "multilingual-e5-small"

REPO = "Xenova/multilingual-e5-small"
FILES = {
    "model.onnx": "onnx/model_quantized.onnx",
    "tokenizer.json": "tokenizer.json",
}


def download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  уже есть: {destination.name} "
              f"({destination.stat().st_size / 1024 / 1024:.1f} МБ)")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"  скачиваю {destination.name} ...")

    def report(blocks: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        percent = min(100.0, blocks * block_size * 100 / total)
        print(f"\r    {percent:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, partial, report)  # noqa: S310 - доверенный источник
    partial.replace(destination)
    print(f"\r    готово: {destination.stat().st_size / 1024 / 1024:.1f} МБ")


def main() -> int:
    parser = argparse.ArgumentParser(description="Скачать модель эмбеддингов")
    parser.add_argument("--target", default=str(TARGET), help="каталог назначения")
    args = parser.parse_args()

    target = Path(args.target)
    print(f"Модель {REPO} → {target}")
    base = f"https://huggingface.co/{REPO}/resolve/main"
    try:
        for name, remote in FILES.items():
            download(f"{base}/{remote}", target / name)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print("Готово. Проверка: python scripts/check_env.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
