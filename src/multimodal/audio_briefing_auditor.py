"""Timestamped technical assertions from audio and specification comparison."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from src.multimodal.fal_router import FalMultimodalRouter, Modality


class TimestampedAssertion(BaseModel):
    text: str
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    speaker: str | None = None
    parameter_values: list[str] = Field(default_factory=list)


class SpecificationAudit(BaseModel):
    assertion: TimestampedAssertion
    specification_match: bool | None
    explanation: str


class AudioAuditResult(BaseModel):
    audio_uri: str
    transcript: str
    assertions: list[TimestampedAssertion]
    specification_audit: list[SpecificationAudit]
    model_id: str


_QUANTITY = re.compile(
    r"(?<![\w.])[-+]?\d+(?:\.\d+)?\s*"
    r"(?:%|°[CFK]?|(?:k?N|MPa|GPa|Pa|kg|g|mg|m|mm|cm|km|s|ms|Hz|rpm|"
    r"V|A|W|kW|J|Nm|bar|psi|K|C|F)\b)?",
    re.IGNORECASE,
)


def _timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", value)
        if match:
            hours = int(match.group(1) or 0)
            minutes = int(match.group(2))
            seconds = float(match.group(3))
            return hours * 3600 + minutes * 60 + seconds
    return None


class AudioBriefingAuditor:
    """Transcribe with a Whisper-class endpoint and flag numeric spec mismatches."""

    def __init__(self, router: FalMultimodalRouter) -> None:
        self.router = router

    async def audit(
        self,
        audio_url: str,
        *,
        written_specification: str,
        language: str | None = None,
    ) -> AudioAuditResult:
        if not audio_url.startswith(("https://", "data:audio/")):
            raise ValueError("audio_url must be HTTPS or an audio data URI")
        if not written_specification.strip():
            raise ValueError("written_specification must not be empty")
        payload: dict[str, Any] = {
            "audio_url": audio_url,
            "chunk_level": "segment",
        }
        if language:
            payload["language"] = language
        response = await self.router.run(Modality.AUDIO, payload)
        data = response.model_dump()
        transcript = str(data.get("text") or "").strip()
        raw_segments = data.get("chunks") or data.get("segments") or []
        assertions: list[TimestampedAssertion] = []
        if isinstance(raw_segments, list):
            for segment in raw_segments:
                if not isinstance(segment, dict):
                    continue
                text = str(segment.get("text") or "").strip()
                if not text:
                    continue
                timestamp = segment.get("timestamp")
                if isinstance(timestamp, (list, tuple)) and len(timestamp) == 2:
                    start, end = _timestamp(timestamp[0]), _timestamp(timestamp[1])
                else:
                    start = _timestamp(segment.get("start"))
                    end = _timestamp(segment.get("end"))
                assertions.append(
                    TimestampedAssertion(
                        text=text,
                        start_seconds=start,
                        end_seconds=end,
                        speaker=segment.get("speaker"),
                        parameter_values=[
                            match.group(0).strip()
                            for match in _QUANTITY.finditer(text)
                        ],
                    )
                )
        if not transcript and assertions:
            transcript = " ".join(assertion.text for assertion in assertions)
        if not transcript:
            raise ValueError("Audio endpoint returned no transcript")
        if not assertions:
            assertions = [
                TimestampedAssertion(
                    text=sentence.strip(),
                    parameter_values=[
                        match.group(0).strip()
                        for match in _QUANTITY.finditer(sentence)
                    ],
                )
                for sentence in re.split(r"(?<=[.!?])\s+", transcript)
                if sentence.strip()
            ]

        audit = [
            SpecificationAudit(
                assertion=assertion,
                specification_match=(
                    self._matches_spec(assertion, written_specification)
                    if assertion.parameter_values
                    else None
                ),
                explanation=(
                    "All recognized numeric/unit strings also occur in the supplied "
                    "specification."
                    if assertion.parameter_values
                    and self._matches_spec(assertion, written_specification)
                    else "At least one recognized numeric/unit string is absent from "
                    "the supplied specification; review the transcript and context."
                    if assertion.parameter_values
                    else "No numeric parameter was recognized for automatic comparison."
                ),
            )
            for assertion in assertions
        ]
        return AudioAuditResult(
            audio_uri=audio_url,
            transcript=transcript,
            assertions=assertions,
            specification_audit=audit,
            model_id=self.router.model_for(Modality.AUDIO),
        )

    @staticmethod
    def _matches_spec(
        assertion: TimestampedAssertion, written_specification: str
    ) -> bool:
        normalized_spec = re.sub(r"\s+", "", written_specification).casefold()
        for value in assertion.parameter_values:
            candidate = re.sub(r"\s+", "", value).casefold()
            pattern = rf"(?<![\d.]){re.escape(candidate)}(?![\w])"
            if not re.search(pattern, normalized_spec):
                return False
        return True
