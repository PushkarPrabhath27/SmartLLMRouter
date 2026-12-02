<div align="center">

# SmartRoute

**Local-first, embeddable LLM prompt router with sub-10ms heuristic classification and closed-loop adaptive learning.**

[![CI](https://github.com/PushkarPrabhath27/SmartLLMRouter/actions/workflows/ci.yml/badge.svg)](https://github.com/PushkarPrabhath27/SmartLLMRouter/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/smartroute-ai.svg)](https://pypi.org/project/smartroute-ai/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://pypi.org/project/smartroute-ai/)
[![Typing: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-informational.svg)](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/LICENSE)

[Demo](#-demo) · [Why SmartRoute](#-why-smartroute) · [Quickstart](#-quickstart) · [Architecture](#-architecture--closed-loop-lifecycle) · [API & Streaming](#-production-usage--api-reference) · [Inspection UI](#-interactive-inspection-ui) · [Configuration](#-configuration-reference)

</div>

---

SmartRoute is an **in-process Python library** (`import smartroute`) that routes LLM prompts to the most cost-effective model tier in **<10ms** without calling an auxiliary classification model or running a proxy sidecar. It learns per-project routing quality from implicit user signals (regenerations, corrections, and conversation continuations) and persists reputation state in a local **SQLite WAL** database.

```bash
pip install smartroute-ai
```

---

## 🎬 Demo

<div align="center">
  <a href="https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/assets/SmartRoute_Demo.mp4">
    <img src="https://raw.githubusercontent.com/PushkarPrabhath27/SmartLLMRouter/main/assets/SmartRoute_Demo.gif" alt="SmartRoute Demo — Live Heuristic Classification, Streaming & SQLite Inspection UI" width="100%" />
  </a>
</div>

> **Full HD Video (with audio):** [▶ SmartRoute_Demo.mp4](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/assets/SmartRoute_Demo.mp4) — Live walkthrough of sub-10ms heuristic classification, multi-provider streaming, adaptive reputation updates, and the local inspection dashboard.

---

## ⚡ Why SmartRoute

Most teams either hardcode a single frontier model (overpaying on 70%+ of routine queries) or deploy an HTTP router proxy that introduces extra network hops, operational overhead, and a second point of failure. SmartRoute embeds directly inside your application process.

| Dimension | Static Single-Model | HTTP Router Proxy (e.g., Sidecar) | **SmartRoute (In-Process)** |
|---|---|---|---|
| **Routing Overhead** | 0ms (no routing) | 50–200ms (network hop + LLM/ML router) | **<10ms** (local single-pass heuristics) |
| **Infrastructure** | None | Separate container / proxy daemon | **Zero** (`pip install`, runs in-process) |
| **Adaptation** | Manual prompt/model tuning | Static rules or centralized telemetry | **Closed-loop EMA** from implicit signals |
| **Privacy** | Depends on vendor | Prompts transit proxy logs | **SHA-256 hash + 100-char preview only** |
| **Streaming & Errors** | Native | Buffered / translated through proxy | **Native `AsyncIterator` & direct exceptions** |

### Core Engineering Invariants
- **Zero Auxiliary LLM Calls:** Classification uses deterministic lexical and structural features (`tiktoken` + precompiled regexes) — no embedding models, no GPU, and no network I/O on the hot path.
- **Fail-Open Classifier:** If feature extraction encounters unexpected input, `HeuristicClassifier` degrades gracefully to token-length fallback rather than blocking a completion.
- **Privacy-Preserving Persistence:** Raw prompt bodies are never written to disk. Only a SHA-256 `prompt_hash` and an administrative 100-character `prompt_preview` are persisted in `.smartroute/db.sqlite`.
- **Zero External Telemetry:** No outbound network calls are ever made except to your configured LLM providers.

---

## 🚀 Quickstart

Set your provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`) and run:

```python
import asyncio
from smartroute import Router


async def main() -> None:
    async with Router() as router:
        result = await router.complete("Explain Python decorators in simple terms")
        print(f"Model:      {result.meta.model}")
        print(f"Task/Tier:  {result.meta.task_type} / {result.meta.complexity_bucket} ({result.meta.complexity:.2f})")
        print(f"Decision:   {result.meta.reason}")
        print(f"Latency:    {result.meta.latency_ms}ms")
        print(f"Est. Cost:  ${result.meta.estimated_cost_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
```

Sample output:

```text
Model:      groq/llama-3.1-8b
Task/Tier:  general / low (0.20)
Decision:   Default routing: general task, low complexity (0.20) -> groq
Latency:    312ms
Est. Cost:  $0.000016
```

Every response returns a `RoutingResult(text, meta)` where `RoutingMeta` provides a complete, deterministic audit trail (`decision_id`, `model`, `task_type`, `complexity`, `complexity_bucket`, `confidence`, `reason`, `reputation_score`, `was_adapted`, `override_applied`, `estimated_cost_usd`, `latency_ms`).

---

## 🏗 Architecture & Closed-Loop Lifecycle

SmartRoute executes a deterministic 6-step lifecycle on every `complete()` or `stream()` call, paired with an asynchronous feedback loop that continuously calibrates model reputation per `(task_type, complexity_bucket)` bucket.

```text
  User Prompt (+ optional ConversationContext)
       │
       ├──► [1. Signal Collector] ────────► Detects hard/soft regens & multi-turn corrections
       │                                    (updates EMA reputation asynchronously in SQLite WAL)
       ▼
  [2. Heuristic Classifier (<10ms)] ──────► Extracts F1–F9 features → TaskType + Complexity [0, 1]
       │
       ▼
  [3. 4-Tier Decision Engine] ────────────► (1) Override Hook → (2) YAML Rules → (3) Reputation → (4) Default Tier
       │
       ▼
  [4. Unified Provider Dispatcher] ───────► Async httpx dispatch (OpenAI / Anthropic / Groq) + fallback chain
       │
       ▼
  [5. Privacy-Preserving Storage] ────────► Persists SHA-256 prompt_hash, preview, cost & latency to SQLite
       │
       ▼
  RoutingResult / StreamChunk + RoutingMeta
```

### 1. Zero-LLM Heuristic Classifier (`<10ms`)

Instead of paying a 50–200ms latency tax to run an LLM-as-a-router, `HeuristicClassifier` extracts **9 deterministic features (`F1`–`F9`)** in a single pass using cached `tiktoken` encodings and import-time compiled regexes:

| Feature | Signal Extracted | Role in Classification |
|---|---|---|
| **F1 — Token Count** | `tiktoken` (`gpt-4o-mini`) token count | Base complexity band (`<50`, `50–200`, `200–500`, `>500`) |
| **F2 — Code Block Ratio** | Fraction of tokens inside fenced ```` ```...``` ```` blocks | Boosts complexity (`+0.2 * ratio`) and confidence |
| **F3 — Question vs. Instruction** | Trailing `?` / wh-words vs. imperative verbs | Pure questions reduce complexity (`-0.15`); mixed lowers confidence |
| **F4 — Multi-Step Markers** | Sequential cues (`first`, `then`, `next`, `step`, `finally`) | Adds up to `+0.30` complexity (`+0.05` per marker) |
| **F5 — Ambiguity / Hedge Words** | Hedge-word density (`maybe`, `perhaps`, `not sure`, `either...or`) | Adds `+0.15` complexity when `ambiguity_score > 0.1` |
| **F6 — Domain Keyword Hints** | Precompiled keyword matching across 5 domains | Maps to `TaskType`: `code`, `creative`, `reasoning`, `summarization`, `translation` (fallback: `general`) |
| **F7 — File Path References** | Unique source/config file paths (`.py`, `.ts`, `.rs`, etc.) | Adds up to `+0.10` complexity; feeds YAML `path` override rules |
| **F8 — Urgency Markers** | Urgency keywords (`asap`, `incident`, `outage`, etc.) | Captured for decision explainability |
| **F9 — Instruction Verb Density** | Imperative verbs divided by total word count | Adds `+0.10` complexity when density `> 0.1` |

The resulting complexity score is clamped to $[0.0, 1.0]$ and mapped to a discrete bucket:
- **`low`**: `complexity < 0.33`
- **`medium`**: `0.33 <= complexity < 0.66`
- **`high`**: `complexity >= 0.66`

### 2. Deterministic 4-Tier Decision Hierarchy

`RoutingEngine` evaluates routing rules in strict precedence order. Every decision produces a human-readable `reason` string explaining *why* a provider was chosen:

| Precedence | Tier | Mechanism | Fallthrough Condition |
|---|---|---|---|
| **1 (Highest)** | Programmatic Override | User-supplied `override_hook(prompt, context)` | Returns `None` |
| **2** | YAML Configuration Rules | Ordered `routing.overrides` (`exact`, `contains`, `regex`, `path`) | No rule matches |
| **3** | Adaptive Reputation | Checks if bucket EMA `< bump_threshold` (`0.30`) outside cooldown | Score healthy ($\ge 0.30$) or in cooldown |
| **4 (Lowest)** | Default Tier Mapping | Maps `complexity_bucket` (`low`/`medium`/`high`) to configured provider | None (terminates evaluation) |

### 3. Unified Provider Dispatcher & Failover

`ProviderDispatcher` manages async `httpx` clients for **OpenAI**, **Anthropic**, and **Groq** with normalized error handling, per-provider timeouts/retries, and ordered **fallback chains**:
- For `complete()`, if the primary provider fails after retries, the next provider in `routing.fallback.<tier>` is invoked automatically and `RoutingMeta.reason` records the failover.
- For `stream()`, if the primary provider fails **before the first token is yielded**, SmartRoute transparently fails over to the next provider in the chain.

### 4. Implicit Feedback Loop & EMA Reputation

SmartRoute observes downstream user behavior automatically via `SignalCollector` (fire-and-forget async tasks isolated from request latency) and updates the bucket's Exponential Moving Average (EMA) reputation score:

$$\text{EMA}_t = \alpha \cdot s + (1 - \alpha) \cdot \text{EMA}_{t-1} \quad (\alpha = 0.30,\ \text{clamped to } [0.0, 1.0])$$

| Signal Type | Weight ($s$) | Detection Heuristic |
|---|---|---|
| `hard_regen` | `-0.30` | Exact same prompt resubmitted within **30 seconds**. |
| `explicit_correction` | `-0.20` | Follow-up turn (<200 tokens) matches negative feedback patterns across **6 languages** (`EN`, `ES`, `FR`, `DE`, `ZH`, `JA`). |
| `soft_regen` | `-0.10` | Jaccard token overlap between sequential prompts exceeds **80%** within **60 seconds**. |
| `acceptance` | `+0.05` | Normal conversation continuation without negative signals. |

#### Auto-Bump Escalation
A `(task_type, complexity_bucket)` bucket automatically escalates one tier (`low` $\rightarrow$ `medium` $\rightarrow$ `high`) when all three conditions hold:
1. `call_count >= min_calls_before_bump` (default: `10`)
2. `ema_score < bump_threshold` (default: `0.30`)
3. Cooldown expired: `(now - last_bumped_at) >= cooldown_minutes` (default: `5` minutes)

### 5. Privacy-Preserving SQLite WAL Storage

All state lives in a single local SQLite database (`.smartroute/db.sqlite`, overridable via `storage_path` or `SMARTROUTE_STORAGE`):
- **Concurrency:** Initialized with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, and `PRAGMA busy_timeout=5000` for non-blocking concurrent reads during background signal writes.
- **Schema:** Five tables — `decisions`, `signals`, `reputation`, `adaptations`, and `config_overrides` — enabling full local auditability.

---

## 🛠 Production Usage & API Reference

### FastAPI SSE Streaming

`router.stream()` yields `StreamChunk` deltas (`is_finished=False`) and terminates with a final chunk (`is_finished=True`) carrying the full `RoutingMeta`:

```python
from collections.abc import AsyncIterator
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from smartroute import Router

app = FastAPI()
router = Router()


@app.post("/chat")
async def chat(prompt: str) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        async for chunk in router.stream(prompt):
            if chunk.is_finished:
                if chunk.meta:
                    yield f"event: meta\ndata: {chunk.meta.reason}\n\n"
                break
            yield f"data: {chunk.text}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
```

### Multi-Turn Context Tracking

Pass `ConversationContext` to correlate implicit correction and acceptance signals across turns:

```python
import asyncio
from smartroute import ConversationContext, Router


async def main() -> None:
    async with Router() as router:
        ctx = ConversationContext(conversation_id="session_01")

        # Turn 1: Routed based on heuristic classification
        res1 = await router.complete("Write a SQL query to calculate 30-day user churn", context=ctx)
        print(f"Turn 1 ({res1.meta.model}): {res1.meta.reason}")

        # Turn 2: Negative feedback triggers explicit_correction (-0.20) on Turn 1's bucket
        res2 = await router.complete("That's wrong, exclude trial accounts first", context=ctx)
        print(f"Turn 2 ({res2.meta.model}): {res2.meta.reason}")
```

### Programmatic Override Hook

Inject custom runtime routing logic (e.g., tenant tiers, feature flags, or compliance rules) via `override_hook`:

```python
from smartroute import ConversationContext, Router


def enterprise_override(prompt: str, context: ConversationContext | None) -> str | None:
    if "pii" in prompt.lower() or "hipaa" in prompt.lower():
        return "anthropic"
    return None  # Fall through to YAML rules and adaptive routing


router = Router(override_hook=enterprise_override)
```

### Observability, Manual Feedback & Reputation Control

```python
# 1. Inspect project health, cost, latency, and adapted buckets
report = await router.report()
print(report.total_decisions, report.total_cost_usd, report.adapted_buckets)

# 2. Record explicit UI feedback (e.g., thumbs up / thumbs down)
await router.report_signal(decision_id=result.meta.decision_id, signal_type="thumbs_down")

# 3. Reset learned reputation for a specific bucket or all buckets
await router.reset_reputation("code_low")
await router.reset_reputation()  # resets all buckets

# 4. Hot-reload YAML configuration without restarting the process
router.reload_config()
```

See the [`examples/`](https://github.com/PushkarPrabhath27/SmartLLMRouter/tree/main/examples) directory for complete runnable scripts covering every capability (`basic_usage.py`, `fastapi_streaming.py`, `custom_override.py`, `domain_preset.py`, `manual_signals.py`, `report_reading.py`, `reset_reputation.py`).

---

## 🖥 Interactive Inspection UI

SmartRoute includes a zero-dependency presentation server (`serve_ui.py`) and web dashboard (`ui/`) to inspect routing decisions, live SSE streaming, heuristic feature scores, and SQLite tables in real time:

```bash
python serve_ui.py --port 8765
```

Then open `http://localhost:8765` to test prompts across complexity tiers and watch the `decisions`, `reputation`, and `signals` tables update live.

---

## ⚙ Configuration Reference

Configuration is loaded in layers (lowest to highest priority): **built-in defaults** $\rightarrow$ **preset** $\rightarrow$ **user YAML** (`smartroute.yaml` or explicit `config_path`). All YAML schemas are validated strictly with Pydantic v2 (`extra="forbid"`), and `${VAR}` / `$VAR` environment variable interpolation is supported.

```yaml
preset: "general"

providers:
  openai:
    api_key: "${OPENAI_API_KEY}"
    model: "gpt-4o-mini"
    timeout: 30
    max_retries: 2
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
    model: "claude-3-sonnet"
    timeout: 30
    max_retries: 2
  groq:
    api_key: "${GROQ_API_KEY}"
    model: "llama-3.1-8b"
    timeout: 30
    max_retries: 2

routing:
  low_complexity: "groq"
  medium_complexity: "openai"
  high_complexity: "anthropic"
  fallback:
    low: ["openai", "anthropic"]
    medium: ["anthropic", "groq"]
    high: ["openai"]
  overrides:
    - match: "incident"
      match_type: "contains"
      model: "anthropic"
      description: "Escalate production incident queries"
    - match: "src/payments/"
      match_type: "path"
      model: "anthropic"

adaptation:
  enabled: true
  bump_threshold: 0.30
  cooldown_minutes: 5
  ema_alpha: 0.30
  min_calls_before_bump: 10

logging:
  level: "INFO"
```

### Parameter Reference

| Parameter | Type | Default | Description |
|---|---|---|---|
| `preset` | `str \| None` | `None` | Built-in preset to merge (`general`, `web_dev`, `data_science`). |
| `providers.<name>.api_key` | `str` | Required | Provider API key; supports `${VAR}` interpolation (raises `ConfigError` if unset). |
| `providers.<name>.model` | `str` | Provider default | Model identifier passed to the provider API. |
| `providers.<name>.base_url` | `str \| None` | `None` | Optional custom endpoint (proxies, Azure-compatible gateways). |
| `providers.<name>.timeout` | `int` | `30` | Request timeout in seconds ($\ge 1$). |
| `providers.<name>.max_retries` | `int` | `2` | Retry attempts on transient HTTP/network failures ($\ge 0$). |
| `routing.low_complexity` | `str` | `"groq"` | Provider key for `low` complexity prompts. |
| `routing.medium_complexity` | `str` | `"openai"` | Provider key for `medium` complexity prompts. |
| `routing.high_complexity` | `str` | `"anthropic"` | Provider key for `high` complexity prompts. |
| `routing.fallback.<tier>` | `list[str]` | `None` | Ordered failover provider keys on request/stream-init errors. |
| `routing.overrides` | `list[OverrideRule]` | `[]` | Ordered rules (`exact`, `contains`, `regex`, `path`); first match wins. |
| `adaptation.enabled` | `bool` | `true` | Enables implicit signal detection and EMA reputation updates. |
| `adaptation.bump_threshold` | `float` | `0.30` | EMA threshold below which a tier auto-escalates. |
| `adaptation.cooldown_minutes` | `int` | `5` | Minimum quiet period between consecutive auto-bumps. |
| `adaptation.ema_alpha` | `float` | `0.30` | Smoothing factor $\alpha$ applied to incoming feedback signals. |
| `adaptation.min_calls_before_bump` | `int` | `10` | Minimum recorded calls before evaluating auto-escalation. |

### Built-in Presets
- `general`: Balanced cost-to-capability allocation across general queries.
- `web_dev`: Biases frontend/backend refactoring, debugging, and `.tsx`/`.py`/`.css` path patterns toward higher-capability models.
- `data_science`: Enforces high-capability routing on SQL, statistical, and analytical workflows.

---

## 🧪 Verification & Quality Gates

SmartRoute is built with strict typing, deterministic error handling, and comprehensive unit/integration tests:

```bash
# Run full test suite with coverage
uv run pytest --cov=smartroute --cov-report=term-missing -q

# Lint, format check, and strict static type checking
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict smartroute/
```

| Metric | Status |
|---|---|
| **Test Suite** | 459 passing tests (`tests/`) |
| **Coverage** | 97% overall (100% on public `Router` API) |
| **Type Safety** | `mypy --strict` compliant (`py.typed` bundled) |
| **Classification Latency** | `<10ms` single-pass local execution |

---

## 📁 Project Layout & Documentation

```text
SmartllmRouter/
├── smartroute/
│   ├── classifier/     # F1–F9 feature extraction, domain keywords, HeuristicClassifier
│   ├── routing/        # 4-tier RoutingEngine, EMA reputation math, explainability
│   ├── providers/      # Async httpx clients (OpenAI, Anthropic, Groq) & ProviderDispatcher
│   ├── signals/        # Multi-language detectors & async SignalCollector
│   ├── storage/        # SQLite WAL connection, schema, decision & reputation repositories
│   ├── config/         # Pydantic v2 schemas, env interpolation, built-in presets
│   └── router.py       # Public Router API
├── ui/ & serve_ui.py   # Live SSE inspection dashboard & SQLite explorer
├── examples/           # Runnable scripts for streaming, overrides, presets, and reports
├── specs/              # 14 architecture & subsystem design specifications
└── tests/              # 459 unit & integration tests
```

- [Architecture & Subsystem Specs](https://github.com/PushkarPrabhath27/SmartLLMRouter/tree/main/specs)
- [Changelog](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/CHANGELOG.md)
- [Contributing Guide](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/CONTRIBUTING.md)

---

## 📄 License

MIT License. See [LICENSE](https://github.com/PushkarPrabhath27/SmartLLMRouter/blob/main/LICENSE) for details.
