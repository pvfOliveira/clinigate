"""Config loading: config.example.toml parses, boundary defaults, error paths."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from clinigate.config import BoundaryConfig, Config, ModelRole, load_config
from clinigate.errors import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_TOML = REPO_ROOT / "config.example.toml"


class TestLoadExampleConfig:
    @pytest.fixture()
    def config(self, tmp_path) -> Config:
        target = tmp_path / "config.toml"
        shutil.copy(EXAMPLE_TOML, target)
        return load_config(target)

    def test_example_config_loads(self, config):
        assert isinstance(config, Config)

    def test_model_roles(self, config):
        assert set(config.models) == {"chat", "embedding"}
        chat = config.models["chat"]
        assert chat.local_provider == "ollama"
        assert chat.local_model == "qwen3:8b"
        assert chat.cloud_provider == "anthropic"
        assert chat.cloud_model == "claude-sonnet-5"
        embedding = config.models["embedding"]
        assert embedding.local_provider == "ollama"
        assert embedding.cloud_provider is None  # embedding never leaves the machine

    def test_boundary_section(self, config):
        assert config.boundary.policy == "redact"
        assert config.boundary.classifiers == ["regex"]
        assert config.boundary.audit_path == "data/audit.jsonl"

    def test_routing_and_chat_sections(self, config):
        assert config.routing.escalate_over_tokens == 100_000
        assert config.chat.history_window == 10


class TestBoundaryDefaults:
    def test_defaults_without_boundary_section(self, tmp_path):
        # Minimal config with no [boundary] table -> safe defaults.
        path = tmp_path / "config.toml"
        path.write_text(
            "[models.chat]\n"
            'local_provider = "ollama"\n'
            'local_model = "qwen3:8b"\n'
            "[models.embedding]\n"
            'local_provider = "ollama"\n'
            'local_model = "nomic-embed-text"\n'
        )
        config = load_config(path)
        assert config.boundary == BoundaryConfig(
            policy="redact", classifiers=["regex"], audit_path="data/audit.jsonl"
        )

    def test_boundary_config_model_defaults(self):
        boundary = BoundaryConfig()
        assert boundary.policy == "redact"
        assert boundary.classifiers == ["regex"]
        assert boundary.audit_path == "data/audit.jsonl"


class TestLoadConfigErrors:
    def test_missing_file_raises_configuration_error(self, tmp_path):
        with pytest.raises(ConfigurationError, match="config.example.toml"):
            load_config(tmp_path / "missing.toml")

    def test_missing_required_roles_raises(self, tmp_path):
        path = tmp_path / "config.toml"
        path.write_text(
            "[models.chat]\n"
            'local_provider = "ollama"\n'
            'local_model = "qwen3:8b"\n'
        )
        with pytest.raises(ConfigurationError, match="models.embedding"):
            load_config(path)


class TestModelRole:
    def test_cloud_fields_optional(self):
        role = ModelRole(local_provider="ollama", local_model="qwen3:8b")
        assert role.cloud_provider is None
        assert role.cloud_model is None
