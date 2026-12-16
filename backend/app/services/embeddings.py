"""Локальные эмбеддинги на ONNX (intfloat/multilingual-e5-small).

Модель работает в процессе backend: ~250 МБ RAM, не конкурирует с Ollama
за память и не отправляет документы наружу.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "models" / "multilingual-e5-small"
)

MAX_TOKENS = 512
BATCH_SIZE = 16
PAD_ID = 1  # <pad> в словаре XLM-R

# E5 обучена с префиксами: разные для запроса и для документа.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class EmbedderError(RuntimeError):
    """Модель эмбеддингов недоступна или вернула некорректный результат."""


class Embedder:
    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        max_tokens: int = MAX_TOKENS,
        batch_size: int = BATCH_SIZE,
        threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        onnx_path, tokenizer_path = self._locate()
        self.max_tokens = max_tokens
        self.batch_size = batch_size

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            options.intra_op_num_threads = threads
        try:
            self._session = ort.InferenceSession(
                str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise EmbedderError(f"не удалось загрузить модель {onnx_path}: {exc}") from exc

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._tokenizer.enable_padding(pad_id=PAD_ID, pad_token="<pad>")
        self._inputs = {item.name for item in self._session.get_inputs()}
        self._dim: int | None = None
        logger.info("эмбеддинги загружены: %s", onnx_path.name)

    def _locate(self) -> tuple[Path, Path]:
        if not self.model_dir.is_dir():
            raise EmbedderError(f"нет каталога модели: {self.model_dir}")
        onnx = next(iter(sorted(self.model_dir.glob("*.onnx"))), None)
        tokenizer = next(iter(sorted(self.model_dir.glob("tokenizer.json"))), None)
        if onnx is None or tokenizer is None:
            raise EmbedderError(
                f"в {self.model_dir} нужны *.onnx и tokenizer.json "
                "(см. scripts/fetch_embedding_model.py)"
            )
        return onnx, tokenizer

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.encode(["размерность"], kind="passage")
        assert self._dim is not None
        return self._dim

    def encode(self, texts: list[str], *, kind: str = "passage") -> np.ndarray:
        """Возвращает матрицу (n, dim) нормализованных векторов float32."""
        if not texts:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        prefix = QUERY_PREFIX if kind == "query" else PASSAGE_PREFIX
        prepared = [f"{prefix}{text}" for text in texts]

        vectors: list[np.ndarray] = []
        for start in range(0, len(prepared), self.batch_size):
            chunk = prepared[start : start + self.batch_size]
            vectors.append(self._run(chunk))
        matrix = np.vstack(vectors).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        np.divide(matrix, np.maximum(norms, 1e-12), out=matrix)
        self._dim = int(matrix.shape[1])
        return matrix

    def _run(self, batch: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(batch)
        input_ids = np.array([item.ids for item in encodings], dtype=np.int64)
        attention = np.array([item.attention_mask for item in encodings], dtype=np.int64)

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention,
        }
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.zeros_like(input_ids)

        try:
            outputs = self._session.run(None, feeds)
        except Exception as exc:
            raise EmbedderError(f"ошибка инференса: {exc}") from exc

        hidden = outputs[0]
        if hidden.ndim == 2:  # модель уже вернула пулинг
            return hidden
        mask = attention[..., None].astype(np.float32)
        summed = (hidden * mask).sum(axis=1)
        counts = np.maximum(mask.sum(axis=1), 1e-9)
        return summed / counts
