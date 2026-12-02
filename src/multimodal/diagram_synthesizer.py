"""Generate claim-grounded diagram drafts for human visual inspection."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.multimodal.fal_router import FalMultimodalRouter, Modality


class DiagramReview(BaseModel):
    observations: list[str] = Field(default_factory=list)
    possible_contradictions: list[str] = Field(default_factory=list)
    requires_engineer_review: bool = True


class DiagramArtifact(BaseModel):
    model_id: str
    image_url: str | None = None
    raw_response: dict[str, Any]
    review: DiagramReview | None = None
    limitation: str = (
        "Generative renderings are illustrative, not validated engineering drawings "
        "or evidence of physical correctness."
    )


class DiagramSynthesizer:
    """Render only source-verified graph claims and optionally request a critique."""

    def __init__(
        self,
        router: FalMultimodalRouter,
        *,
        vision_model: str | None = None,
    ) -> None:
        self.router = router
        self.vision_model = vision_model

    async def synthesize(
        self,
        claim_graph: dict[str, Any],
        *,
        style: str = "clean technical schematic, orthographic view, white background",
        control_image_url: str | None = None,
        audit_generated_image: bool = False,
    ) -> DiagramArtifact:
        nodes = claim_graph.get("nodes")
        if not isinstance(nodes, list):
            raise ValueError("claim_graph must contain a nodes array")
        verified = [
            node
            for node in nodes
            if isinstance(node, dict)
            and (
                node.get("status") in {"supported", "verified"}
                or node.get("verified") is True
            )
        ]
        if not verified:
            raise ValueError("claim_graph contains no verified nodes to render")
        prompt = (
            "Create an illustrative engineering diagram from these source-verified "
            "specifications. Preserve all stated labels, units, and relationships. "
            "Do not invent dimensions or imply certification. Make uncertainty "
            "visually explicit. This image is for engineering review, not fabrication.\n"
            f"Style: {style}\nVerified graph nodes:\n"
            f"{json.dumps(verified, ensure_ascii=False)}"
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "num_images": 1,
            "image_size": "square",
        }
        if control_image_url:
            if not control_image_url.startswith("https://"):
                raise ValueError("control_image_url must use HTTPS")
            payload["control_image_url"] = control_image_url
        response = await self.router.run(
            Modality.IMAGE,
            payload,
        )
        raw = response.model_dump()
        images = raw.get("images") or []
        image_url: str | None = None
        if images and isinstance(images[0], dict):
            image_url = images[0].get("url")
        elif isinstance(raw.get("image"), dict):
            image_url = raw["image"].get("url")
        elif isinstance(raw.get("output"), dict):
            image_url = raw["output"].get("url")

        review: DiagramReview | None = None
        if audit_generated_image:
            if not image_url:
                raise ValueError("Image endpoint returned no image URL to audit")
            if not self.vision_model:
                raise ValueError(
                    "Set vision_model to a vision-language endpoint for automated "
                    "render critique; OCR-only endpoints are insufficient"
                )
            critique = await self.router.run(
                Modality.VISION,
                {
                    "image_url": image_url,
                    "prompt": (
                        "Compare this illustrative diagram with the verified claims. "
                        "Report only visible label, connectivity, or geometry concerns "
                        "that can be assessed from the render. Return JSON with "
                        "`observations` and `possible_contradictions` arrays. "
                        "This is not a certification."
                    ),
                },
                model_id=self.vision_model,
            )
            critique_data = critique.model_dump()
            text = critique_data.get("text") or critique_data.get("output")
            if isinstance(text, str):
                try:
                    review = DiagramReview.model_validate_json(text)
                except ValueError as exc:
                    raise ValueError(
                        "Vision-language review did not return valid DiagramReview JSON"
                    ) from exc
            else:
                review = DiagramReview(
                    observations=[
                        "The configured vision endpoint returned structured content; "
                        "inspect it manually.",
                        json.dumps(critique_data, ensure_ascii=False),
                    ]
                )
        return DiagramArtifact(
            model_id=self.router.model_for(Modality.IMAGE),
            image_url=image_url,
            raw_response=raw,
            review=review,
        )
