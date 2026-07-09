"""select_route: local-first policy, cloud only when forced/oversized AND configured."""
from __future__ import annotations

import pytest

from clinigate.config import Config, ModelRole, RoutingConfig
from clinigate.errors import ConfigurationError
from clinigate.routing import Route, select_model, select_route


def make_config(*, with_cloud: bool = True, escalate_over_tokens: int = 100_000) -> Config:
    chat = ModelRole(
        local_provider="ollama",
        local_model="qwen3:8b",
        cloud_provider="anthropic" if with_cloud else None,
        cloud_model="claude-sonnet-5" if with_cloud else None,
    )
    embedding = ModelRole(local_provider="ollama", local_model="nomic-embed-text")
    return Config(
        models={"chat": chat, "embedding": embedding},
        routing=RoutingConfig(escalate_over_tokens=escalate_over_tokens),
    )


class TestSelectRoute:
    def test_local_by_default(self):
        route = select_route(make_config(), "chat")
        assert route == Route(provider="ollama", model="qwen3:8b", egress="local")

    def test_force_cloud_with_cloud_configured(self):
        route = select_route(make_config(), "chat", force_cloud=True)
        assert route == Route(provider="anthropic", model="claude-sonnet-5", egress="cloud")

    def test_force_cloud_without_cloud_configured_stays_local(self):
        route = select_route(make_config(with_cloud=False), "chat", force_cloud=True)
        assert route.egress == "local"
        assert route.provider == "ollama"

    def test_content_over_token_budget_escalates_to_cloud(self):
        cfg = make_config(escalate_over_tokens=5)
        route = select_route(cfg, "chat", content="palavras suficientes para passar o orçamento de tokens")
        assert route.egress == "cloud"

    def test_small_content_stays_local(self):
        cfg = make_config(escalate_over_tokens=5)
        route = select_route(cfg, "chat", content="oi")
        assert route.egress == "local"

    def test_oversized_content_without_cloud_stays_local(self):
        cfg = make_config(with_cloud=False, escalate_over_tokens=5)
        route = select_route(cfg, "chat", content="palavras suficientes para passar o orçamento de tokens")
        assert route.egress == "local"

    def test_unknown_role_raises_configuration_error(self):
        with pytest.raises(ConfigurationError):
            select_route(make_config(), "diagnosis")

    def test_embedding_role_local_only(self):
        route = select_route(make_config(), "embedding")
        assert route == Route(provider="ollama", model="nomic-embed-text", egress="local")


class TestSelectModelShim:
    def test_returns_provider_model_tuple(self):
        assert select_model(make_config(), "chat") == ("ollama", "qwen3:8b")

    def test_respects_force_cloud(self):
        assert select_model(make_config(), "chat", force_cloud=True) == (
            "anthropic", "claude-sonnet-5",
        )
