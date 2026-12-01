"""Three-stage claim extraction and source-context verification workflow."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field


class CompletionClient(Protocol):
    """Minimal interface implemented by the async routing gateway."""

    async def complete(
        self, messages: Sequence[dict[str, str]], **parameters: Any
    ) -> dict[str, Any]: ...


class ExtractedClaim(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)
    quantitative: bool = False


class ExtractionResult(BaseModel):
    markdown: str
    claims: list[ExtractedClaim]


class ClaimCheck(BaseModel):
    claim: str
    evidence: list[str] = Field(default_factory=list)
    status: str
    reasoning: str


class ConsistencyResult(BaseModel):
    claims: list[ClaimCheck]


class CritiqueFinding(BaseModel):
    claim: str
    severity: str
    issue: str
    evidence_needed: str


class CritiqueResult(BaseModel):
    findings: list[CritiqueFinding]
    summary: str


class VerificationReport(BaseModel):
    markdown: str
    extracted_claims: list[ExtractedClaim]
    consistency: ConsistencyResult
    critique: CritiqueResult


def _message_content(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Completion response lacks choices[0].message.content") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Completion response contains empty message content")
    return content.strip()


def _parse_json_response(content: str, model: type[BaseModel]) -> Any:
    """Parse model JSON, accepting a fenced JSON block but no partial fallback."""
    candidate = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    try:
        return model.model_validate_json(candidate)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Model response did not match {model.__name__} JSON schema"
        ) from exc


class LiteratureVerifier:
    """Extract claims, compare them to evidence, and adversarially critique them."""

    def __init__(
        self,
        client: CompletionClient,
        *,
        model: str | None = None,
        temperature: float = 0,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature

    async def _ask(self, prompt: str) -> str:
        parameters: dict[str, Any] = {"temperature": self.temperature}
        if self.model:
            parameters["model"] = self.model
        response = await self.client.complete(
            [{"role": "user", "content": prompt}], **parameters
        )
        return _message_content(response)

    async def verify(
        self,
        *,
        technical_text: str,
        source_context: str,
    ) -> VerificationReport:
        """Run extraction, cross-reference, and adversarial-critique stages."""
        if not technical_text.strip():
            raise ValueError("technical_text must not be empty")
        if not source_context.strip():
            raise ValueError("source_context must not be empty")

        extracted = _parse_json_response(
            await self._ask(
                "Stage 1 — structured extraction. From the technical text below, "
                "produce JSON with keys `markdown` (a concise structured Markdown "
                "summary) and `claims` (an array of objects with `text`, `citations` "
                "as an array of source identifiers or quoted references, and "
                "`quantitative` as a boolean). Extract claims without adding facts. "
                "Return JSON only.\n\nTECHNICAL TEXT:\n"
                f"{technical_text}"
            ),
            ExtractionResult,
        )
        claims_json = json.dumps(
            [claim.model_dump() for claim in extracted.claims],
            ensure_ascii=False,
        )
        consistency = _parse_json_response(
            await self._ask(
                "Stage 2 — source-context consistency. Compare each supplied claim "
                "only with the source context. Return JSON with `claims`, each "
                "containing `claim`, `evidence` (supporting excerpts), `status` "
                "(supported, contradicted, or unverified), and `reasoning`. Do not "
                "use outside knowledge; absence of evidence is unverified. Return "
                "JSON only.\n\nCLAIMS:\n"
                f"{claims_json}\n\nSOURCE CONTEXT:\n{source_context}"
            ),
            ConsistencyResult,
        )
        critique = _parse_json_response(
            await self._ask(
                "Stage 3 — adversarial quantitative-claim review. Inspect every "
                "claim, especially numerical values, units, comparisons, dates, "
                "and derived quantities. Flag unsupported, ambiguous, or conflicting "
                "claims. Return JSON with `findings`, an array containing `claim`, "
                "`severity`, `issue`, and `evidence_needed`, plus a `summary`. Do "
                "not invent evidence. Return JSON only.\n\nCLAIMS:\n"
                f"{claims_json}\n\nCONSISTENCY CHECK:\n"
                f"{json.dumps(consistency.model_dump(), ensure_ascii=False)}\n\n"
                f"SOURCE CONTEXT:\n{source_context}"
            ),
            CritiqueResult,
        )
        return VerificationReport(
            markdown=extracted.markdown,
            extracted_claims=extracted.claims,
            consistency=consistency,
            critique=critique,
        )
