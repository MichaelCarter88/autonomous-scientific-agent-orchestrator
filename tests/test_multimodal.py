"""Offline tests for multimodal routing, adapters, and benchmark metrics."""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest.mock import patch

import httpx

from benchmarks.fal_multimodal_benchmark import evaluate
from src.multimodal.audio_briefing_auditor import AudioBriefingAuditor
from src.multimodal.fal_router import (
    AudioEndpointResult,
    FalMultimodalRouter,
    Modality,
    VisionEndpointResult,
)
from src.multimodal.vision_schematic_parser import VisionSchematicParser


class FalRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_queue_lifecycle_and_telemetry(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "request_id": "request-1",
                        "status_url": "https://queue.fal.run/request-1/status",
                        "response_url": "https://queue.fal.run/request-1",
                    },
                )
            if request.url.path.endswith("/status"):
                return httpx.Response(200, json={"status": "COMPLETED"})
            return httpx.Response(200, json={"results": "12 mm"})

        with patch.dict(os.environ, {"FAL_KEY": "test-key"}):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                async with FalMultimodalRouter(
                    models={Modality.VISION: "fal-ai/test"},
                    client=client,
                ) as router:
                    result = await router.run(
                        Modality.VISION, {"image_url": "https://x"}
                    )

        self.assertIsInstance(result, VisionEndpointResult)
        self.assertEqual(result.results, "12 mm")
        self.assertEqual(len(router.telemetry), 1)
        self.assertEqual(router.telemetry[0]["status"], "completed")
        self.assertIn("Authorization", requests[0].headers)
        self.assertEqual(requests[0].headers["Authorization"], "Key test-key")

    async def test_rejects_non_fal_queue_urls(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "request_id": "request-1",
                    "status_url": "https://attacker.example/status",
                    "response_url": "https://queue.fal.run/request-1",
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            router = FalMultimodalRouter(
                api_key="test-key",
                models={Modality.VISION: "fal-ai/test"},
                client=client,
            )
            with self.assertRaisesRegex(RuntimeError, "invalid status_url"):
                await router.run(Modality.VISION, {})


class StubRouter:
    def __init__(self, response: Any, modality: Modality) -> None:
        self.response = response
        self.modality = modality

    async def run(self, modality: Modality, payload: dict[str, Any], **_: Any) -> Any:
        if modality != self.modality:
            raise AssertionError(f"Unexpected modality {modality}")
        self.payload = payload
        return self.response

    def model_for(self, modality: Modality) -> str:
        return f"test/{modality.value}"


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_vision_regions_become_provenanced_claim_nodes(self) -> None:
        response = VisionEndpointResult.model_validate(
            {
                "results": {
                    "quad_boxes": [
                        {
                            "label": "Span: 2.4 m",
                            "quad_box": [10, 20, 100, 20, 100, 60, 10, 60],
                        }
                    ]
                }
            }
        )
        parser = VisionSchematicParser(StubRouter(response, Modality.VISION))
        result = await parser.parse(
            "https://example.test/drawing.png",
            document_id="drawing-1",
            page_number=2,
        )
        self.assertEqual(len(result.claim_nodes), 1)
        claim = result.claim_nodes[0]
        self.assertEqual(claim.page_number, 2)
        self.assertEqual(claim.text, "Span: 2.4 m")
        self.assertIsNotNone(claim.bounding_box)

    async def test_audio_parameter_comparison_avoids_substring_match(self) -> None:
        response = AudioEndpointResult.model_validate(
            {
                "text": "Pressure is 5 bar.",
                "chunks": [
                    {
                        "text": "Pressure is 5 bar.",
                        "timestamp": [1.0, 2.5],
                    }
                ],
            }
        )
        auditor = AudioBriefingAuditor(StubRouter(response, Modality.AUDIO))
        result = await auditor.audit(
            "https://example.test/review.wav",
            written_specification="Pressure is 15 bar.",
        )
        self.assertEqual(result.assertions[0].start_seconds, 1.0)
        self.assertFalse(result.specification_audit[0].specification_match)


class BenchmarkTests(unittest.TestCase):
    def test_metrics_cover_claims_audio_diagrams_and_latency(self) -> None:
        report = evaluate(
            [
                {
                    "vision": {
                        "predicted_claims": ["Length = 2 m"],
                        "reference_claims": ["Length = 2 m"],
                        "latency_ms": 100,
                    },
                    "audio": {
                        "parameter_matches": [True, False],
                        "latency_ms": 200,
                    },
                    "diagram": {"fidelity_scores": [0.8], "latency_ms": 300},
                }
            ]
        )
        self.assertEqual(report["vision_claim_extraction"]["f1"], 1.0)
        self.assertEqual(report["audio_to_spec_alignment"]["accuracy"], 0.5)
        self.assertEqual(report["diagram_fidelity"]["mean_score"], 0.8)
        self.assertEqual(report["mean_latency_ms"]["audio"], 200)


if __name__ == "__main__":
    unittest.main()
