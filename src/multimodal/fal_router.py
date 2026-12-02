"""Async Fal queue client with per-modality routing and validated responses."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping
from enum import Enum
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

LOGGER = logging.getLogger(__name__)
FAL_QUEUE_URL = "https://queue.fal.run"
T = TypeVar("T", bound=BaseModel)


class Modality(str, Enum):
    """Supported Fal inference categories."""

    VISION = "vision"
    AUDIO = "audio"
    IMAGE = "image"
    VIDEO = "video"


DEFAULT_MODELS: dict[Modality, str] = {
    Modality.VISION: "fal-ai/florence-2-large/ocr-with-region",
    Modality.AUDIO: "fal-ai/whisper",
    Modality.IMAGE: "fal-ai/flux/schnell",
    Modality.VIDEO: "minimax/h3/text-to-video",
}

_MODEL_ENV = {
    Modality.VISION: "FAL_MODEL_VISION",
    Modality.AUDIO: "FAL_MODEL_AUDIO",
    Modality.IMAGE: "FAL_MODEL_IMAGE",
    Modality.VIDEO: "FAL_MODEL_VIDEO",
}


class FalRequestError(RuntimeError):
    """Raised when a Fal inference request fails or times out."""


class EndpointResult(BaseModel):
    """Base for provider results; endpoint-specific extra fields are retained."""

    model_config = ConfigDict(extra="allow")


class VisionEndpointResult(EndpointResult):
    results: Any = None
    text: str | None = None
    output: Any = None
    claims: list[dict[str, Any]] | None = None

    @model_validator(mode="before")
    @classmethod
    def require_vision_content(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not any(
            key in value for key in ("results", "text", "output", "claims")
        ):
            raise ValueError("Vision response has no recognized content field")
        return value


class AudioEndpointResult(EndpointResult):
    text: str | None = None
    chunks: list[dict[str, Any]] | None = None
    segments: list[dict[str, Any]] | None = None

    @model_validator(mode="before")
    @classmethod
    def require_audio_content(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not any(
            key in value for key in ("text", "chunks", "segments")
        ):
            raise ValueError("Audio response has no recognized content field")
        return value


class ImageEndpointResult(EndpointResult):
    images: list[dict[str, Any]] | None = None
    image: dict[str, Any] | None = None
    output: Any = None

    @model_validator(mode="before")
    @classmethod
    def require_image_content(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not any(
            key in value for key in ("images", "image", "output")
        ):
            raise ValueError("Image response has no recognized content field")
        return value


class VideoEndpointResult(EndpointResult):
    video: dict[str, Any] | None = None
    videos: list[dict[str, Any]] | None = None
    output: Any = None

    @model_validator(mode="before")
    @classmethod
    def require_video_content(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not any(
            key in value for key in ("video", "videos", "output")
        ):
            raise ValueError("Video response has no recognized content field")
        return value


_RESULT_TYPES: dict[Modality, type[EndpointResult]] = {
    Modality.VISION: VisionEndpointResult,
    Modality.AUDIO: AudioEndpointResult,
    Modality.IMAGE: ImageEndpointResult,
    Modality.VIDEO: VideoEndpointResult,
}


def _validate_fal_url(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise FalRequestError(f"Fal queue response is missing {field}")
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname != "queue.fal.run":
        raise FalRequestError(f"Fal queue response has an invalid {field}")
    return value


class FalMultimodalRouter:
    """Route async inference jobs to Fal endpoints and collect typed telemetry.

    The default model IDs are examples and can be overridden with FAL_MODEL_*
    environment variables or the ``models`` constructor argument. Endpoint
    request fields remain model-specific and are supplied unchanged by callers.
    """

    def __init__(
        self,
        *,
        models: Mapping[Modality | str, str] | None = None,
        api_key: str | None = None,
        base_url: str = FAL_QUEUE_URL,
        timeout_seconds: float = 600,
        poll_interval_seconds: float = 1,
        max_poll_interval_seconds: float = 5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if timeout_seconds <= 0 or poll_interval_seconds <= 0:
            raise ValueError("Timeout and polling intervals must be positive")
        if max_poll_interval_seconds < poll_interval_seconds:
            raise ValueError("Maximum poll interval must not be less than the initial interval")
        self.models = dict(DEFAULT_MODELS)
        for modality, env_name in _MODEL_ENV.items():
            if os.getenv(env_name):
                self.models[modality] = os.environ[env_name]
        for modality, model_id in (models or {}).items():
            self.models[Modality(modality)] = model_id
        self.api_key = api_key or os.getenv("FAL_KEY")
        self.base_url = base_url.rstrip("/")
        parsed_base_url = urlparse(self.base_url)
        if (
            parsed_base_url.scheme != "https"
            or parsed_base_url.hostname != "queue.fal.run"
        ):
            raise ValueError("Fal API base URL must be https://queue.fal.run")
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.max_poll_interval_seconds = max_poll_interval_seconds
        self._client = client
        self._owns_client = client is None
        self.telemetry: list[dict[str, Any]] = []

    async def __aenter__(self) -> "FalMultimodalRouter":
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def model_for(self, modality: Modality | str) -> str:
        """Return the configured endpoint ID for a modality."""
        selected = Modality(modality)
        model_id = self.models[selected].strip("/")
        if not self._valid_model_id(model_id):
            raise ValueError(f"Invalid Fal endpoint ID for {selected.value}")
        return model_id

    @staticmethod
    def _valid_model_id(model_id: str) -> bool:
        return (
            bool(model_id)
            and all(part not in {"", ".", ".."} for part in model_id.split("/"))
            and all(character.isalnum() or character in "._-/" for character in model_id)
        )

    async def run(
        self,
        modality: Modality | str,
        payload: Mapping[str, Any],
        *,
        model_id: str | None = None,
        response_model: type[T] | None = None,
    ) -> T | EndpointResult:
        """Submit a job, poll its Fal queue result, and validate its schema."""
        selected = Modality(modality)
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        key = self.api_key or os.getenv("FAL_KEY")
        if not key:
            raise RuntimeError("Set FAL_KEY to authenticate Fal API requests")
        endpoint = model_id or self.model_for(selected)
        endpoint = endpoint.strip("/")
        if not self._valid_model_id(endpoint):
            raise ValueError("Invalid Fal endpoint ID")

        client = self._client
        owns_request_client = client is None
        if client is None:
            client = httpx.AsyncClient()
        started = time.perf_counter()
        request_id: str | None = None
        try:
            headers = {"Authorization": f"Key {key}"}
            response = await client.post(
                f"{self.base_url}/{endpoint.lstrip('/')}",
                headers=headers,
                json=dict(payload),
                timeout=min(60.0, self.timeout_seconds),
            )
            response.raise_for_status()
            submitted = response.json()
            if not isinstance(submitted, Mapping):
                raise FalRequestError("Fal submit response must be a JSON object")
            request_id = str(submitted.get("request_id", "")) or None
            status_url = _validate_fal_url(submitted.get("status_url"), "status_url")
            response_url = _validate_fal_url(
                submitted.get("response_url"), "response_url"
            )
            result = await self._poll_result(
                client,
                status_url=status_url,
                response_url=response_url,
                headers=headers,
                started=started,
            )
            schema = response_model or _RESULT_TYPES[selected]
            try:
                validated = schema.model_validate(result)
            except ValidationError as exc:
                raise FalRequestError(
                    f"Fal {selected.value} response failed "
                    f"{schema.__name__} validation"
                ) from exc
            self._record(selected, endpoint, request_id, started, "completed")
            return validated
        except FalRequestError as exc:
            status = "timeout" if "timeout" in str(exc).casefold() else "failed"
            self._record(selected, endpoint, request_id, started, status)
            raise
        except httpx.HTTPStatusError as exc:
            self._record(selected, endpoint, request_id, started, "http_error")
            raise FalRequestError(
                f"Fal {selected.value} endpoint returned HTTP "
                f"{exc.response.status_code}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            self._record(selected, endpoint, request_id, started, "request_error")
            raise FalRequestError(
                f"Fal {selected.value} request failed: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_request_client:
                await client.aclose()

    async def _poll_result(
        self,
        client: httpx.AsyncClient,
        *,
        status_url: str,
        response_url: str,
        headers: Mapping[str, str],
        started: float,
    ) -> Mapping[str, Any]:
        interval = self.poll_interval_seconds
        while (remaining := self.timeout_seconds - (time.perf_counter() - started)) > 0:
            status_response = await client.get(
                status_url, headers=headers, timeout=min(30.0, remaining)
            )
            status_response.raise_for_status()
            status_data = status_response.json()
            if not isinstance(status_data, Mapping):
                raise FalRequestError("Fal status response must be a JSON object")
            status = status_data.get("status")
            if status == "COMPLETED":
                result_response = await client.get(
                    response_url,
                    headers=headers,
                    timeout=min(60.0, remaining),
                )
                result_response.raise_for_status()
                result = result_response.json()
                if not isinstance(result, Mapping):
                    raise FalRequestError("Fal result must be a JSON object")
                return result
            if status == "FAILED":
                raise FalRequestError("Fal inference job failed")
            if status not in {"IN_QUEUE", "IN_PROGRESS"}:
                raise FalRequestError(f"Unexpected Fal job status: {status!r}")
            await asyncio.sleep(min(interval, remaining))
            interval = min(interval * 1.5, self.max_poll_interval_seconds)
        raise FalRequestError(
            f"Fal inference exceeded timeout of {self.timeout_seconds:g} seconds"
        )

    def _record(
        self,
        modality: Modality,
        model_id: str,
        request_id: str | None,
        started: float,
        status: str,
    ) -> None:
        elapsed_ms = (time.perf_counter() - started) * 1000
        event = {
            "modality": modality.value,
            "model_id": model_id,
            "request_id": request_id,
            "latency_ms": round(elapsed_ms, 2),
            "status": status,
        }
        self.telemetry.append(event)
        LOGGER.info(
            "fal_request modality=%s model_id=%s request_id=%s "
            "latency_ms=%.2f status=%s",
            modality.value,
            model_id,
            request_id,
            elapsed_ms,
            status,
        )
