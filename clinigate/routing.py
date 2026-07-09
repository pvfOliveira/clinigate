"""Local-vs-cloud model selection policy.

Pick local unless content exceeds the role budget or cloud is forced — and
only if a cloud model is actually configured for that role. The returned
Route says WHERE the call will go; the egress boundary keys off `egress`.
"""
from __future__ import annotations

from dataclasses import dataclass

from clinigate.chunking import token_count
from clinigate.config import Config
from clinigate.errors import ConfigurationError


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    egress: str  # "local" | "cloud"


def select_route(
    config: Config, role: str, content: str = "", force_cloud: bool = False
) -> Route:
    """Return the Route (provider, model, egress) for the given role."""
    if role not in config.models:
        raise ConfigurationError(f"No model role '{role}' configured.")
    spec = config.models[role]
    has_cloud = bool(spec.cloud_provider and spec.cloud_model)
    wants_cloud = force_cloud or token_count(content) > config.routing.escalate_over_tokens
    if wants_cloud and has_cloud:
        return Route(spec.cloud_provider, spec.cloud_model, "cloud")  # type: ignore[arg-type]
    return Route(spec.local_provider, spec.local_model, "local")


def select_model(
    config: Config, role: str, content: str = "", force_cloud: bool = False
) -> tuple[str, str]:
    """Back-compat shim over select_route (embedding path uses this)."""
    route = select_route(config, role, content, force_cloud)
    return route.provider, route.model
