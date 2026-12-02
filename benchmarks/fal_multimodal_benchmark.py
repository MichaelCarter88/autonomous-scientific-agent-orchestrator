"""Reproducibly score human-labeled multimodal evaluation records."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable


def _normalize_claim(claim: str) -> str:
    return " ".join(claim.casefold().strip().split()).rstrip(".;:")


def _claim_scores(
    predicted: list[str], reference: list[str]
) -> dict[str, float | int | None]:
    predicted_set = {_normalize_claim(claim) for claim in predicted}
    reference_set = {_normalize_claim(claim) for claim in reference}
    predicted_set.discard("")
    reference_set.discard("")
    true_positives = len(predicted_set & reference_set)
    precision = true_positives / len(predicted_set) if predicted_set else None
    recall = true_positives / len(reference_set) if reference_set else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0
        else 0.0
        if precision is not None and recall is not None
        else None
    )
    return {
        "predicted_claims": len(predicted_set),
        "reference_claims": len(reference_set),
        "exact_matches": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate vision, audio alignment, diagram fidelity, and latency scores.

    Each record contains ``vision`` (predicted/reference claim strings and
    latency_ms), ``audio`` (boolean parameter_matches and latency_ms), and
    ``diagram`` (0-to-1 fidelity_scores and latency_ms). Labels must be prepared
    independently by human reviewers against a documented gold standard.
    """
    rows = list(records)
    if not rows:
        raise ValueError("At least one benchmark record is required")
    vision_matches = vision_predicted = vision_reference = 0
    audio_matches: list[bool] = []
    diagram_scores: list[float] = []
    latencies: dict[str, list[float]] = {
        "vision": [],
        "audio": [],
        "diagram": [],
    }

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Record {index} must be an object")
        for modality in ("vision", "audio", "diagram"):
            result = row.get(modality)
            if not isinstance(result, dict):
                raise ValueError(f"Record {index} lacks a {modality} object")
            try:
                latency = float(result["latency_ms"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Record {index} has invalid {modality} latency_ms"
                ) from exc
            if not math.isfinite(latency) or latency < 0:
                raise ValueError(f"Record {index} has invalid latency")
            latencies[modality].append(latency)

        vision = row["vision"]
        predicted, reference = vision.get("predicted_claims"), vision.get(
            "reference_claims"
        )
        if not isinstance(predicted, list) or not isinstance(reference, list) or not all(
            isinstance(claim, str) for claim in predicted + reference
        ):
            raise ValueError(f"Record {index} vision claims must be string arrays")
        claim_score = _claim_scores(predicted, reference)
        vision_matches += int(claim_score["exact_matches"] or 0)
        vision_predicted += int(claim_score["predicted_claims"] or 0)
        vision_reference += int(claim_score["reference_claims"] or 0)

        audio_values = row["audio"].get("parameter_matches")
        if not isinstance(audio_values, list) or not all(
            isinstance(value, bool) for value in audio_values
        ):
            raise ValueError(
                f"Record {index} audio.parameter_matches must be a boolean array"
            )
        audio_matches.extend(audio_values)

        scores = row["diagram"].get("fidelity_scores")
        if not isinstance(scores, list):
            raise ValueError(f"Record {index} diagram.fidelity_scores must be an array")
        for score in scores:
            if (
                not isinstance(score, (float, int))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Diagram fidelity scores must be between 0 and 1")
            diagram_scores.append(float(score))

    vision_precision = (
        vision_matches / vision_predicted if vision_predicted else None
    )
    vision_recall = (
        vision_matches / vision_reference if vision_reference else None
    )
    vision_f1 = (
        2 * vision_precision * vision_recall / (vision_precision + vision_recall)
        if vision_precision is not None
        and vision_recall is not None
        and vision_precision + vision_recall
        else 0.0
        if vision_precision is not None and vision_recall is not None
        else None
    )
    return {
        "n_records": len(rows),
        "vision_claim_extraction": {
            "exact_matches": vision_matches,
            "predicted_claims": vision_predicted,
            "reference_claims": vision_reference,
            "precision": vision_precision,
            "recall": vision_recall,
            "f1": vision_f1,
        },
        "audio_to_spec_alignment": {
            "n_parameters": len(audio_matches),
            "accuracy": (
                sum(audio_matches) / len(audio_matches) if audio_matches else None
            ),
        },
        "diagram_fidelity": {
            "n_ratings": len(diagram_scores),
            "mean_score": (
                statistics.fmean(diagram_scores) if diagram_scores else None
            ),
        },
        "mean_latency_ms": {
            modality: statistics.fmean(values) if values else None
            for modality, values in latencies.items()
        },
    }


def _dry_run() -> dict[str, Any]:
    return evaluate(
        [
            {
                "vision": {
                    "predicted_claims": ["Span length is 2.4 m", "Material is Al 6061"],
                    "reference_claims": ["Span length is 2.4 m", "Material is Al 6061"],
                    "latency_ms": 2400,
                },
                "audio": {
                    "parameter_matches": [True, False, True],
                    "latency_ms": 5100,
                },
                "diagram": {"fidelity_scores": [0.8, 0.9], "latency_ms": 8300},
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON array of labeled benchmark records")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate synthetic example data without credentials or network access",
    )
    args = parser.parse_args()
    if args.dry_run:
        report = _dry_run()
    elif args.input:
        with args.input.open("r", encoding="utf-8") as file:
            records = json.load(file)
        if not isinstance(records, list):
            parser.error("Input JSON must be an array of records")
        report = evaluate(records)
    else:
        parser.error("Provide --input or --dry-run")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
