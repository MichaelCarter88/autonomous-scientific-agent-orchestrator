"""OCR ingestion and provenance-preserving claim-node normalization."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.multimodal.fal_router import FalMultimodalRouter, Modality


class BoundingBox(BaseModel):
    """Axis-aligned normalized image box in [0, 1] coordinates."""

    model_config = ConfigDict(extra="forbid")

    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)


class VisualClaimNode(BaseModel):
    """Extracted text claim with source-page and image-region provenance."""

    claim_id: str
    text: str
    source_uri: str
    page_number: int | None = Field(default=None, ge=1)
    bounding_box: BoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    modality: str = "vision_ocr"


class ParsedSchematic(BaseModel):
    source_uri: str
    raw_ocr: str
    claim_nodes: list[VisualClaimNode]
    model_id: str


_NUMBERED_LINE = re.compile(r"(?m)^\s*(?:[-*]\s*)?(.{3,})\s*$")


def _xyxy(value: Any) -> BoundingBox | None:
    """Convert provider quadrilateral/box coordinates to normalized bounds."""
    points: list[tuple[float, float]] = []
    if isinstance(value, dict):
        raw_points = (
            value.get("points")
            or value.get("quad")
            or value.get("quad_box")
            or value.get("box")
        )
        if raw_points is None and all(
            key in value for key in ("x_min", "y_min", "x_max", "y_max")
        ):
            raw_points = [
                value["x_min"],
                value["y_min"],
                value["x_max"],
                value["y_max"],
            ]
    else:
        raw_points = value
    if isinstance(raw_points, list) and len(raw_points) == 4 and all(
        isinstance(point, (int, float)) for point in raw_points
    ):
        x1, y1, x2, y2 = (float(point) for point in raw_points)
        points = [(x1, y1), (x2, y2)]
    elif (
        isinstance(raw_points, list)
        and len(raw_points) >= 8
        and len(raw_points) % 2 == 0
        and all(isinstance(point, (int, float)) for point in raw_points)
    ):
        points = [
            (float(raw_points[index]), float(raw_points[index + 1]))
            for index in range(0, len(raw_points), 2)
        ]
    elif isinstance(raw_points, list):
        for point in raw_points:
            if isinstance(point, dict) and "x" in point and "y" in point:
                points.append((float(point["x"]), float(point["y"])))
            elif isinstance(point, (list, tuple)) and len(point) >= 2:
                points.append((float(point[0]), float(point[1])))
    if not points:
        return None
    # Provider OCR coordinates may be pixel-space or normalized.
    scale = 1.0 if max(max(point) for point in points) <= 1 else 1000.0
    xs = [min(1.0, max(0.0, x / scale)) for x, _ in points]
    ys = [min(1.0, max(0.0, y / scale)) for _, y in points]
    box = BoundingBox(
        x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys)
    )
    return box if box.x_min <= box.x_max and box.y_min <= box.y_max else None


def _extract_ocr(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    content = (
        result.get("results")
        or result.get("text")
        or result.get("output")
        or ""
    )
    if isinstance(content, str):
        return content, []
    if isinstance(content, dict):
        lines: list[str] = []
        boxes: list[dict[str, Any]] = []
        raw_boxes = content.get("quad_boxes") or content.get("bboxes") or []
        for item in raw_boxes:
            if isinstance(item, dict):
                text = str(item.get("text") or item.get("label") or "").strip()
                if text:
                    lines.append(text)
                    boxes.append({"text": text, "box": item})
        return "\n".join(lines), boxes
    return "", []


class VisionSchematicParser:
    """Parse public image URLs through a configured OCR/VLM Fal endpoint."""

    def __init__(self, router: FalMultimodalRouter) -> None:
        self.router = router

    async def parse(
        self,
        image_url: str,
        *,
        document_id: str,
        page_number: int | None = None,
        task_prompt: str = (
            "Transcribe all legible text, dimensions, units, labels, and table "
            "cells. Preserve reading order and do not infer missing values."
        ),
    ) -> ParsedSchematic:
        if not image_url.startswith(("https://", "data:image/")):
            raise ValueError("image_url must be HTTPS or an image data URI")
        if not document_id.strip():
            raise ValueError("document_id must not be empty")
        response = await self.router.run(
            Modality.VISION,
            {"image_url": image_url, "prompt": task_prompt},
        )
        data = response.model_dump()
        raw_ocr, regional_boxes = _extract_ocr(data)
        if not raw_ocr.strip() and isinstance(data.get("claims"), list):
            raw_ocr = "\n".join(
                str(item.get("text", ""))
                for item in data["claims"]
                if isinstance(item, dict)
            )
        if not raw_ocr.strip():
            raise ValueError("Vision endpoint returned no OCR text")

        nodes: list[VisualClaimNode] = []
        if regional_boxes:
            for index, region in enumerate(regional_boxes, start=1):
                text = region["text"]
                nodes.append(
                    VisualClaimNode(
                        claim_id=f"{document_id}:p{page_number or 1}:r{index}",
                        text=text,
                        source_uri=image_url,
                        page_number=page_number,
                        bounding_box=_xyxy(region["box"]),
                    )
                )
        else:
            for index, match in enumerate(_NUMBERED_LINE.finditer(raw_ocr), start=1):
                text = match.group(1).strip()
                if text:
                    nodes.append(
                        VisualClaimNode(
                            claim_id=f"{document_id}:p{page_number or 1}:r{index}",
                            text=text,
                            source_uri=image_url,
                            page_number=page_number,
                        )
                    )
        return ParsedSchematic(
            source_uri=image_url,
            raw_ocr=raw_ocr,
            claim_nodes=nodes,
            model_id=self.router.model_for(Modality.VISION),
        )
