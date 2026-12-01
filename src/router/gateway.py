"""Async OpenAI-compatible chat-completion routing with bounded failover."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import yaml

LOGGER = logging.getLogger(__name__)


class RoutingError(RuntimeError):
    """Raised when a request cannot be routed or all provider attempts fail."""


@dataclass(frozen=True)
class Provider:
    """OpenAI-compatible endpoint metadata needed for routing."""

    name: str
    base_url: str
    model: str
    api_key_env: str
    context_window: int
    expected_latency_ms: float
    long_context: bool

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Provider":
        try:
            provider = cls(
                name=str(value["name"]),
                base_url=str(value["base_url"]).rstrip("/"),
                model=str(value["model"]),
                api_key_env=str(value["api_key_env"]),
                context_window=int(value["context_window"]),
                expected_latency_ms=float(value["expected_latency_ms"]),
                long_context=bool(value.get("long_context", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid provider configuration: {exc}") from exc
        if provider.context_window <= 0 or provider.expected_latency_ms < 0:
            raise ValueError(f"Invalid limits for provider {provider.name!r}")
        return provider


class AsyncRouterGateway:
    """Select a suitable endpoint, issue a chat request, and log telemetry."""

    def __init__(
        self,
        *,
        providers: Sequence[Provider],
        token_window_threshold: int = 32_000,
        max_attempts: int = 4,
        request_timeout_seconds: float = 90,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not providers:
            raise ValueError("At least one provider must be configured")
        if (
            token_window_threshold < 0
            or max_attempts < 1
            or request_timeout_seconds <= 0
        ):
            raise ValueError("Routing threshold and max_attempts are invalid")
        self.providers = tuple(providers)
        self.token_window_threshold = token_window_threshold
        self.max_attempts = max_attempts
        self.request_timeout_seconds = request_timeout_seconds
        self._client = client
        self._owns_client = client is None

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> "AsyncRouterGateway":
        """Construct a gateway from the project's YAML routing configuration."""
        with Path(path).open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, Mapping):
            raise ValueError("Router configuration must be a YAML mapping")
        if config.get("policy") != "latency_and_context_aware":
            raise ValueError("Unsupported or missing routing policy")
        providers_raw = config.get("providers")
        if not isinstance(providers_raw, list):
            raise ValueError("Router configuration must contain a providers list")
        providers = [
            Provider.from_mapping(item)
            for item in providers_raw
            if isinstance(item, Mapping)
        ]
        if len(providers) != len(providers_raw):
            raise ValueError("Each provider entry must be a mapping")
        return cls(
            providers=providers,
            token_window_threshold=int(config.get("token_window_threshold", 32_000)),
            max_attempts=int(config.get("max_attempts", 4)),
            request_timeout_seconds=float(
                config.get("request_timeout_seconds", 90)
            ),
            client=client,
        )

    async def __aenter__(self) -> "AsyncRouterGateway":
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.request_timeout_seconds
            )
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
        """Estimate prompt tokens as roughly one token per four text characters."""
        text = " ".join(str(message.get("content", "")) for message in messages)
        return max(1, math.ceil(len(text) / 4))

    def select_providers(self, required_tokens: int) -> list[Provider]:
        """Return providers that fit, prioritizing context capacity when needed."""
        if required_tokens < 1:
            raise ValueError("required_tokens must be positive")
        candidates = [
            provider
            for provider in self.providers
            if provider.context_window >= required_tokens
        ]
        if required_tokens > self.token_window_threshold:
            candidates.sort(
                key=lambda provider: (
                    not provider.long_context,
                    provider.expected_latency_ms,
                )
            )
        else:
            candidates.sort(key=lambda provider: provider.expected_latency_ms)
        return candidates[: self.max_attempts]

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        estimated_input_tokens: int | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Submit a chat completion, failing over across eligible providers."""
        input_tokens = estimated_input_tokens or self.estimate_tokens(messages)
        if input_tokens < 1:
            raise ValueError("estimated_input_tokens must be positive")
        max_tokens = int(parameters.get("max_tokens", 1024))
        if max_tokens < 0:
            raise ValueError("max_tokens must not be negative")
        required_tokens = input_tokens + max_tokens
        candidates = self.select_providers(required_tokens)
        if not candidates:
            largest = max(provider.context_window for provider in self.providers)
            raise RoutingError(
                f"Request requires {required_tokens} tokens, exceeding the "
                f"largest configured context window ({largest})"
            )
        client = self._client
        owns_request_client = client is None
        if client is None:
            client = httpx.AsyncClient(timeout=self.request_timeout_seconds)

        failures: list[str] = []
        try:
            for attempt, provider in enumerate(candidates, start=1):
                api_key = os.getenv(provider.api_key_env)
                if not api_key:
                    failures.append(
                        f"{provider.name}: missing {provider.api_key_env}"
                    )
                    LOGGER.warning(
                        "routing_attempt_failed provider=%s attempt=%d reason=missing_api_key",
                        provider.name,
                        attempt,
                    )
                    continue

                payload = {
                    "model": provider.model,
                    "messages": list(messages),
                    **parameters,
                }
                started = time.perf_counter()
                try:
                    response = await client.post(
                        f"{provider.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                    response.raise_for_status()
                    result = response.json()
                    if not isinstance(result, dict):
                        raise ValueError("Provider response must be a JSON object")
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    usage = result.get("usage", {})
                    if not isinstance(usage, dict):
                        usage = {}
                    LOGGER.info(
                        "routing_success provider=%s model=%s input_tokens=%d "
                        "reported_prompt_tokens=%s completion_tokens=%s latency_ms=%.1f",
                        provider.name,
                        provider.model,
                        input_tokens,
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                        elapsed_ms,
                    )
                    return result
                except (httpx.HTTPError, ValueError) as exc:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    failures.append(f"{provider.name}: {type(exc).__name__}")
                    LOGGER.warning(
                        "routing_attempt_failed provider=%s attempt=%d "
                        "error_type=%s latency_ms=%.1f",
                        provider.name,
                        attempt,
                        type(exc).__name__,
                        elapsed_ms,
                    )
            raise RoutingError(
                f"All {len(candidates)} eligible provider attempt(s) failed: "
                + "; ".join(failures)
            )
        finally:
            if owns_request_client:
                await client.aclose()


def _dry_run(config_path: Path) -> None:
    gateway = AsyncRouterGateway.from_yaml(config_path)
    sample_tokens = 40_000
    selected = gateway.select_providers(sample_tokens)
    if not selected:
        raise SystemExit("Dry run failed: no configured provider fits sample request")
    print(f"Policy: latency_and_context_aware")
    print(f"Sample prompt: {sample_tokens:,} tokens")
    print(f"First provider: {selected[0].name} ({selected[0].model})")
    print("Network access: disabled")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/router_fallback_chain.yaml"),
        help="Path to router YAML configuration",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and simulate route selection without credentials",
    )
    args = parser.parse_args()
    if args.dry_run:
        _dry_run(args.config)
    else:
        parser.error("Use --dry-run to validate routing; network calls use the Python API")


if __name__ == "__main__":
    main()
