from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.core.config import DEFAULT_APP_CONFIG, DEFAULT_LLM_CONFIG, ConfigError, load_config
from app.services.llm import build_providers
from app.services.llm.router import LLMRouter

LLM_TEMPLATE = """
llm:
  policy: hybrid
  providers:
    local:
      type: ollama
      base_url: "${OT_TEST_URL:-http://127.0.0.1:11434}"
      model: qwen2.5:3b-instruct
  routing:
    default: [local]
"""


def write_configs(tmp_path: Path, llm_text: str = LLM_TEMPLATE) -> tuple[Path, Path]:
    llm_file = tmp_path / "llm.yaml"
    llm_file.write_text(llm_text, encoding="utf-8")
    app_file = tmp_path / "app.yaml"
    app_file.write_text(
        "storage:\n"
        "  data_dir: " + str(tmp_path / "data") + "\n"
        "  db_path: app.db\n",
        encoding="utf-8",
    )
    return llm_file, app_file


def test_env_default_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OT_TEST_URL", raising=False)
    llm_file, app_file = write_configs(tmp_path)

    config = load_config(llm_file, app_file)

    assert config.llm.providers["local"].base_url == "http://127.0.0.1:11434"
    assert config.storage.db_path == tmp_path / "data" / "app.db"
    assert config.storage.qdrant_url == "http://127.0.0.1:6333"
    assert config.storage.qdrant_collection == "ot_chunks"


def test_env_value_overrides_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OT_TEST_URL", "http://10.0.0.5:11434")
    monkeypatch.setenv("OT_QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("OT_QDRANT_COLLECTION", "regulations")
    llm_file, app_file = write_configs(tmp_path)

    config = load_config(llm_file, app_file)

    assert config.llm.providers["local"].base_url == "http://10.0.0.5:11434"
    assert config.storage.qdrant_url == "http://qdrant:6333"
    assert config.storage.qdrant_collection == "regulations"


def test_dotenv_file_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OT_TEST_URL=http://dotenv-host:11434\n", encoding="utf-8")
    monkeypatch.delenv("OT_TEST_URL", raising=False)
    monkeypatch.setenv("OT_ENV_FILE", str(env_file))
    llm_file, app_file = write_configs(tmp_path)

    try:
        config = load_config(llm_file, app_file)
        assert config.llm.providers["local"].base_url == "http://dotenv-host:11434"
    finally:
        os.environ.pop("OT_TEST_URL", None)


def test_policy_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OT_LLM_POLICY", "local_only")
    llm_file, app_file = write_configs(tmp_path)

    assert load_config(llm_file, app_file).llm.policy == "local_only"


def test_default_config_keeps_zai_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("OT_ENV_FILE", str(env_file))
    monkeypatch.delenv("OT_LLM_POLICY", raising=False)

    config = load_config(DEFAULT_LLM_CONFIG, DEFAULT_APP_CONFIG)

    assert config.llm.policy == "local_only"
    assert set(config.llm.providers) == {"local", "zai"}
    assert config.llm.providers["zai"].base_url == "https://api.z.ai/api/paas/v4"
    assert config.llm.providers["zai"].model == "glm-4.7-flash"
    assert config.llm.providers["zai"].api_key_ref == "zai_api_key"
    assert config.llm.providers["zai"].json_mode is True
    assert all(chain == ["local", "zai"] for chain in config.llm.routing.values())

    router = LLMRouter(build_providers(config.llm), config.llm)
    assert router.resolve_chain("chat") == ["local"]
    config.llm.policy = "external_preferred"
    assert router.resolve_chain("chat") == ["zai", "local"]


def test_unknown_provider_in_routing_is_rejected(tmp_path: Path) -> None:
    broken = LLM_TEMPLATE.replace("default: [local]", "default: [ghost]")
    llm_file, app_file = write_configs(tmp_path, broken)

    with pytest.raises(ConfigError, match="ghost"):
        load_config(llm_file, app_file)


def test_unknown_policy_is_rejected(tmp_path: Path) -> None:
    broken = LLM_TEMPLATE.replace("policy: hybrid", "policy: yolo")
    llm_file, app_file = write_configs(tmp_path, broken)

    with pytest.raises(ConfigError, match="yolo"):
        load_config(llm_file, app_file)
