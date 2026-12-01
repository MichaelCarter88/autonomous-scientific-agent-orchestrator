"""Compute lightweight grounding, consistency, and latency metrics."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _bucket(context_tokens: int) -> str:
    if context_tokens <= 8_000:
        return "0–8k"
    if context_tokens <= 32_000:
        return "8k–32k"
    if context_tokens <= 128_000:
        return "32k–128k"
    return "128k+"


def evaluate(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate binary claim labels and request latency by context size."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        try:
            context_tokens = int(record["context_tokens"])
            latency_ms = float(record["latency_ms"])
            citation_present = record["citation_present"]
            citation_supported = record["citation_supported"]
            factually_consistent = record["factually_consistent"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid evaluation record at index {index}: {exc}") from exc
        if context_tokens < 0 or latency_ms < 0:
            raise ValueError(f"Negative context size or latency at index {index}")
        if not all(
            isinstance(value, bool)
            for value in (citation_present, citation_supported, factually_consistent)
        ):
            raise ValueError(f"Metric labels must be booleans at index {index}")
        if citation_supported and not citation_present:
            raise ValueError(
                f"A supported citation must be present at index {index}"
            )
        groups[_bucket(context_tokens)].append(
            {
                "latency_ms": latency_ms,
                "citation_present": citation_present,
                "citation_supported": citation_supported,
                "factually_consistent": factually_consistent,
            }
        )

    order = ("0–8k", "8k–32k", "32k–128k", "128k+")
    report: list[dict[str, Any]] = []
    for bucket in order:
        values = groups.get(bucket, [])
        if not values:
            continue
        report.append(
            {
                "context_bucket": bucket,
                "n": len(values),
                "citation_grounding_precision": (
                    sum(item["citation_supported"] for item in values)
                    / sum(item["citation_present"] for item in values)
                    if any(item["citation_present"] for item in values)
                    else None
                ),
                "factual_consistency": sum(
                    item["factually_consistent"] for item in values
                )
                / len(values),
                "mean_latency_ms": statistics.fmean(
                    item["latency_ms"] for item in values
                ),
            }
        )
    return report


def _dry_run() -> list[dict[str, Any]]:
    sample = [
        {
            "context_tokens": 6_000,
            "latency_ms": 720,
            "citation_present": True,
            "citation_supported": True,
            "factually_consistent": True,
        },
        {
            "context_tokens": 28_000,
            "latency_ms": 1_240,
            "citation_present": True,
            "citation_supported": True,
            "factually_consistent": False,
        },
        {
            "context_tokens": 96_000,
            "latency_ms": 3_900,
            "citation_present": True,
            "citation_supported": False,
            "factually_consistent": True,
        },
    ]
    return evaluate(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON file containing labeled records")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate synthetic example records without credentials",
    )
    args = parser.parse_args()
    if args.dry_run:
        records = _dry_run()
    elif args.input:
        with args.input.open("r", encoding="utf-8") as input_file:
            data = json.load(input_file)
        if not isinstance(data, list):
            parser.error("Input JSON must be an array of evaluation records")
        records = evaluate(data)
    else:
        parser.error("Provide --input or --dry-run")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
