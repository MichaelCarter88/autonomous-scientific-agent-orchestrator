# Autonomous Scientific Agent Orchestrator

**Author:** Bryce Alexander  
**Affiliation:** Department of Engineering & Applied Sciences, Miami Dade College

## Overview

Autonomous Scientific Agent Orchestrator is an experimental framework for routing OpenAI-compatible chat-completion requests and auditing technical claims against supplied source context. It combines a latency- and context-aware routing layer with a three-stage verification loop: structured claim extraction, source-context comparison, and adversarial review of quantitative claims.

The design targets long-context technical and aerospace corpora in the 128k–256k token range. Requests exceeding the configured 32k-token routing threshold are preferentially sent to a configured long-context endpoint, subject to that provider's declared context limit. Verification prompts require explicit source evidence and mark unsupported claims rather than treating fluent generation as proof. These mechanisms are intended to reduce unsupported outputs; their effectiveness must be established empirically on the intended corpus and task.

Provider model identifiers and context limits in the sample configuration are operator-supplied settings, not claims that a provider currently offers those exact identifiers or limits. Check provider documentation and account entitlements before deployment.

## Architecture

```text
       Application / CLI
              |
              v
   Async OpenAI-compatible gateway <---- router_fallback_chain.yaml
   (context fit, latency order, failover)       |
              |                                 +-- provider endpoints
              v
      Chat completion response
              |
              v
   Literature verification agent
     1. Extract claims and structure
     2. Compare with supplied sources
     3. Critique unsupported quantities
              |
              v
     Structured verification report
              |
              v
   Evaluation metrics / benchmark report
```

The verifier does not independently retrieve literature. Callers must provide source context, and all conclusions remain subject to human review.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Configuration and credentials

Edit `configs/router_fallback_chain.yaml` to match models, provider URLs, context limits, and measured latency estimates available to your deployment. Set the API-key environment variable for each provider you intend to use:

```bash
export MOONSHOT_API_KEY="..."
export DEEPSEEK_API_KEY="..."
export DASHSCOPE_API_KEY="..."
export ZHIPU_API_KEY="..."
```

Only the selected provider's key is required for a live request. Never commit credentials. Provider context-window settings are used as routing constraints and must be verified against current provider documentation.

## Usage

The dry run parses the configuration and exercises route selection without credentials or network access:

```bash
python -m src.router.gateway --dry-run
```

An application can submit an OpenAI-compatible chat request asynchronously:

```python
import asyncio

from src.router.gateway import AsyncRouterGateway


async def main() -> None:
    async with AsyncRouterGateway.from_yaml(
        "configs/router_fallback_chain.yaml"
    ) as gateway:
        response = await gateway.complete(
            [{"role": "user", "content": "Summarize the supplied test data."}],
            max_tokens=512,
        )
        print(response["choices"][0]["message"]["content"])


asyncio.run(main())
```

Run the verifier with source material supplied by the caller:

```python
import asyncio

from src.agents.literature_verifier import LiteratureVerifier
from src.router.gateway import AsyncRouterGateway


async def main() -> None:
    async with AsyncRouterGateway.from_yaml(
        "configs/router_fallback_chain.yaml"
    ) as gateway:
        verifier = LiteratureVerifier(gateway)
        report = await verifier.verify(
            technical_text="The report states that the assembly weighs 12 kg.",
            source_context="Table 2 reports an assembly mass of 12 kg.",
        )
        print(report.model_dump_json(indent=2))


asyncio.run(main())
```

## Evaluation

`benchmarks/eval_metrics.py` computes citation-grounding precision, factual consistency, and mean latency per context-length bucket from labeled JSON records. Each record represents one evaluated claim and includes a boolean `citation_present`, `citation_supported`, and `factually_consistent` label. Precision is supported cited claims divided by claims with citations; it is `null` for a bucket with no citations. Use the built-in synthetic dry run to inspect its output:

```bash
python benchmarks/eval_metrics.py --dry-run
```

For an actual evaluation, pass a JSON array with records containing `context_tokens`, `latency_ms`, `citation_present`, `citation_supported`, and `factually_consistent`:

```bash
python benchmarks/eval_metrics.py --input evaluation_records.json
```

Benchmark comparisons should use the same source corpus, claim set, model/version where possible, and quality rubric. Randomize method order, record prompt and retrieval configuration, annotate claims against a gold evidence set, and report sample sizes and uncertainty. The bundled report is an illustrative template only; its values are synthetic and are not experimental findings.

## Limitations

- Token counts inferred from text use a conservative character-based estimate, not the provider's tokenizer. Callers may supply an estimate from a tokenizer appropriate to the selected model.
- The routing layer does not retry individual providers indefinitely and does not guarantee availability, semantic equivalence, or a particular model's behavior.
- The literature verifier analyzes only submitted text and context; it does not establish source authenticity or replace expert review.
- Latency-aware ordering uses configured estimates and should be updated from deployment telemetry.

## License

No license is specified. Add a license before redistributing this project.
