"""Generate short visual state-transition clips for human-in-the-loop review."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from src.multimodal.fal_router import FalMultimodalRouter, Modality


class SimulationArtifact(BaseModel):
    model_id: str
    video_url: str | None = None
    raw_response: dict[str, Any]
    human_review_required: bool = True
    limitation: str = (
        "A generated video is a visualization aid, not a physical simulation or "
        "verification of the governing equations."
    )


class SimulationRenderer:
    """Render a concise motion concept from explicit, source-verified parameters."""

    def __init__(
        self,
        router: FalMultimodalRouter,
        *,
        text_to_video_model: str | None = None,
        image_to_video_model: str | None = None,
    ) -> None:
        self.router = router
        self.text_to_video_model = text_to_video_model
        self.image_to_video_model = image_to_video_model

    async def render(
        self,
        verified_specification: dict[str, Any],
        *,
        initial_frame_url: str | None = None,
        duration_seconds: int = 5,
        prompt: str = "Show the specified system state transition clearly and slowly.",
    ) -> SimulationArtifact:
        if duration_seconds < 5 or duration_seconds > 15:
            raise ValueError("duration_seconds must be between 5 and 15")
        if not verified_specification:
            raise ValueError("verified_specification must not be empty")
        for name, value in verified_specification.items():
            if not isinstance(value, dict):
                continue
            if "status" in value and value["status"] not in {"supported", "verified"}:
                raise ValueError(
                    f"Specification entry {name!r} is not source-verified"
                )
            if "verified" in value and value["verified"] is not True:
                raise ValueError(
                    f"Specification entry {name!r} is not source-verified"
                )
        full_prompt = (
            f"{prompt} Use only these verified parameters: {verified_specification}. "
            "Do not add unlisted forces, dimensions, materials, or operating values. "
            "This is a qualitative visualization for human review, not a numerical "
            "solver."
        )
        payload: dict[str, Any] = {
            "prompt": full_prompt,
            "duration": duration_seconds,
        }
        if initial_frame_url:
            if not initial_frame_url.startswith("https://"):
                raise ValueError("initial_frame_url must use HTTPS")
            if not self.image_to_video_model:
                raise ValueError(
                    "An image_to_video_model must be configured for an initial frame"
                )
            payload["image_url"] = initial_frame_url
            model_id = self.image_to_video_model
        else:
            model_id = self.text_to_video_model or self.router.model_for(Modality.VIDEO)
        response = await self.router.run(
            Modality.VIDEO, payload, model_id=model_id
        )
        raw = response.model_dump()
        video = raw.get("video") or {}
        videos = raw.get("videos") or []
        video_url = video.get("url") if isinstance(video, dict) else None
        if not video_url and videos and isinstance(videos[0], dict):
            video_url = videos[0].get("url")
        if not video_url and isinstance(raw.get("output"), dict):
            video_url = raw["output"].get("url")
        return SimulationArtifact(
            model_id=model_id,
            video_url=video_url,
            raw_response=raw,
        )
