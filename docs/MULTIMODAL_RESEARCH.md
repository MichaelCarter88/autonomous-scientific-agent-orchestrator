# Phase 2 multimodal research roadmap

## Scope and status

This document defines an experimental roadmap for multimodal ingestion and
generative visualization alongside the repository's existing text-based claim
extraction and verification workflow. The current repository does not include
an annotated multimodal evaluation corpus or measured study results. The
workstreams below are active engineering experiments, not claims of validated
performance.

All automated outputs are candidate observations. OCR can misread symbols,
speech recognition can normalize numbers incorrectly, and generative imagery
can introduce unsupported geometry. Human review remains mandatory for
engineering decisions.

## Pipeline

```text
Engineering artifact / public media URL
                     |
                     v
         FalMultimodalRouter (FAL_KEY)
          |          |          |          |
          v          v          v          v
       Vision       Audio      Image      Video
       OCR/VLM      ASR       synthesis   generation
          |          |          |          |
          v          v          v          v
  Claim nodes    Timed claims  Diagram     State-transition
  + provenance   + spec audit  + critique  visualization
          \          |          |          /
           \         v          v         /
            Existing text claim-graph workflow
                             |
                             v
                   Human-labeled evaluation
```

The multimodal package is additive: it does not replace or mutate the current
text gateway or literature-verification agent. Fal model IDs can be overridden
with `FAL_MODEL_VISION`, `FAL_MODEL_AUDIO`, `FAL_MODEL_IMAGE`, and
`FAL_MODEL_VIDEO`; endpoint-specific input schemas should be checked against the
selected model's API reference. `fal-ai/flux-general` is one configurable image
endpoint with ControlNet conditioning; select it with `FAL_MODEL_IMAGE` and
provide a compatible HTTPS `control_image_url` when that endpoint's input
schema requires it.

## Active workstreams and research questions

### Vision and schematic OCR

- How do OCR/VLM systems recover dimension strings, units, leaders, and
  multi-column table relationships from scans with skew, low resolution, or
  mixed LaTeX/math typography?
- How should bounding boxes and page identity be normalized across PDFs,
  raster scans, and model-specific OCR coordinate systems?
- Which claims require a second pass or manual transcription, and how should
  uncertainty be calibrated?

### Audio and design-review auditing

- What is the error rate for spoken decimals, units, negations, and corrections
  in recorded engineering reviews?
- How often do timestamps and speaker labels remain aligned with technical
  assertions after ASR segmentation?
- Can numeric parameter matching reduce review burden without treating
  substring matches as semantic agreement?

### Generated diagrams

- Do image models preserve graph connectivity, relative dimensions, and
  component labels from verified claim graphs?
- Which failure modes are detectable by a separate vision-language critique
  pass, and which require deterministic graph checks or engineering review?
- How do prompt constraints and image-control endpoints change topology fidelity?

### Video visualizations

- Can short generated clips communicate state transitions without inventing
  forces, components, or boundary conditions?
- How should a qualitative generated clip be distinguished from a numerical
  physical simulation in user interfaces and evaluation?
- Which initial-frame and duration controls improve reviewability without
  creating false precision?

## Reproducible evaluation protocol

1. Freeze a corpus split and preserve original source artifacts, identifiers,
   page/frame locations, and licensing or access conditions.
2. Create claim-level gold annotations with independent reviewers. Record
   exact text, numeric value, unit, source region or timestamp, and adjudication.
3. Pin endpoint IDs, model versions where available, request payloads, and run
   dates. Never record the `FAL_KEY` value.
4. Score normalized exact claim extraction precision/recall/F1; score spoken
   parameter alignment as the proportion of manually adjudicated assertions
   matching the written specification; collect blinded 0–1 diagram-fidelity
   ratings for label, geometry, and topology criteria.
5. Report sample sizes and latency distributions per modality. Add confidence
   intervals and inter-rater agreement before publication; the lightweight
   benchmark script currently reports aggregate means only.
6. Preserve model outputs, failure labels, and annotation versions so reported
   values can be regenerated from a fixed JSON dataset.

Run the credential-free harness:

```bash
python benchmarks/fal_multimodal_benchmark.py --dry-run
```

For labeled data, supply a JSON array with one record per source item:

```json
[
  {
    "vision": {
      "predicted_claims": ["Span length is 2.4 m"],
      "reference_claims": ["Span length is 2.4 m"],
      "latency_ms": 2400
    },
    "audio": {
      "parameter_matches": [true, false],
      "latency_ms": 5100
    },
    "diagram": {
      "fidelity_scores": [0.8, 0.9],
      "latency_ms": 8300
    }
  }
]
```

`parameter_matches` and `fidelity_scores` must come from the annotation
protocol, not from model self-assessment.

## Operational and safety considerations

- Set `FAL_KEY` in the process environment or secret manager. It is never
  embedded in source, checked into configuration, or logged.
- Model IDs and input keys vary by endpoint. Verify the current model schema
  before using production workloads; the defaults are representative starting
  points, not a compatibility guarantee.
- The client submits asynchronous jobs to Fal's queue API and records model,
  modality, request ID, status, and elapsed time. It does not log prompts or
  API credentials.
- Supply URLs accessible to the selected endpoint. Do not send sensitive,
  export-controlled, or personally identifying material to a third-party
  service without the necessary authorization and data-handling review.
- Generated diagrams and videos are illustrative outputs, not CAD, validated
  simulations, or certification evidence. Review all values and geometry
  against the original source.

## API references

- [Fal inference queue API](https://fal.ai/docs/api-reference/inference-api)
- [Fal CDN and file inputs](https://fal.ai/docs/documentation/model-apis/fal-cdn)
- [Florence-2 OCR with regions](https://fal.ai/models/fal-ai/florence-2-large/ocr-with-region)
- [Whisper transcription](https://fal.ai/models/fal-ai/whisper)
- [FLUX.1 Schnell image generation](https://fal.ai/models/fal-ai/flux/schnell)
- [FLUX.1 with ControlNet](https://fal.ai/models/fal-ai/flux-general)
- [MiniMax H3 text-to-video](https://fal.ai/models/minimax/h3/text-to-video)
