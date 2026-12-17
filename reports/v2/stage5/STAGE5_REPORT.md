# Stage 5 — Evidence-backed diagnostic assistant

## Scope
A read-only question-answering module over 15 curated passages derived from
the project's versioned technical reports and diagnostic code. It interprets
engine RUL, anomaly flags, battery SOH, experimental state transitions,
dataset limitations and measured benchmarks. This is an **extractive RAG
prototype**: the optional external LLM selects cited evidence, not free-form
fault diagnoses. The final answer is assembled from exact local passages.
There is no vehicle actuation, tool execution, or mutation of model outputs.

The small corpus is version-controlled in `src/v2/rag/knowledge.json`;
all passage sources must exist in the repository. It should be reviewed
when models, reports or thresholds change. No arbitrary document upload is
accepted.

## Architecture
1. TF-IDF word/bigram cosine retrieval over title plus passage.
2. Optional Gemini dense document and query embeddings with cosine hybrid
   reranking; cached document embeddings keyed by corpus content and model.
3. A lexical evidence gate and bounded top-k. Low lexical support causes
   abstention; the cutoff is heuristic, not calibrated.
4. Offline fallback joins local passages with stable IDs.
5. Optional Gemini generation requests **only** a JSON list of source IDs;
   output IDs must be unique and drawn from retrieved candidates. An empty
   list permits abstention. Invalid output, network errors, timeouts or quota
   errors trigger the local extractive path. No external free-form text is
   rendered. This limits unsupported statements, but cannot guarantee that
   selected passages are relevant or complete.
6. Optional typed event context is returned locally; the assistant cannot
   change the event state or metric. No event context is sent to the
   provider. The user question and selected curated text are sent only
   with explicit online mode; never include secrets or private telemetry
   in a question.

Dependencies: Python, NumPy and scikit-learn, already in .venv-v2.
No separate vector database, agent framework, or additional dependency.

## Reproduction (PowerShell)
```powershell
.\.venv-v2\Scripts\python.exe -m pytest tests/v2/test_stage5_rag.py -q
.\.venv-v2\Scripts\python.exe -m src.v2.rag "Why does stale telemetry produce UNKNOWN?"
.\.venv-v2\Scripts\python.exe -m src.v2.rag.evaluate
```

The default execution is offline even if a key is present. Optional online mode
requires a locally configured GEMINI_API_KEY and SENTINELX_GEMINI_MODEL
(a generateContent-capable model available to your account). The default
embedding model is gemini-embedding-001; override SENTINELX_EMBEDDING_MODEL
with a compatible text retrieval embedding model if necessary. Do not
commit or share keys. Online calls can incur cost; check your provider's
quota before use.

```powershell
.\.venv-v2\Scripts\python.exe -m src.v2.rag "What is battery SOH?" --online
```

API references: https://ai.google.dev/api/embeddings and
https://ai.google.dev/api/generate-content. The optional live Gemini calls
have **not** yet been executed in this implementation environment.
Mocked provider tests verify interface control and fallback, not actual model behavior.

## Development smoke evaluation
The corpus author also created 18 questions (15 in scope, 3 unrelated), so
this is a development check, not an independently labeled held-out dataset.
See [offline_smoke.json](offline_smoke.json) for actual rankings and timings.
On the implementation host, TF-IDF returned the expected first passage for
14/15 questions and abstained for all three unrelated questions. The missed
battery persistence question illustrates ambiguity between engine and
battery states. Citation consistency is checked structurally, not via an
independent semantic judge; abstained responses have no citations.
Runtime timings exclude startup/index construction. Re-run locally to
measure the Windows laptop; do not compare directly with ML inference timing.

Nine unit tests passed in the implementation environment, including mock
semantic retrieval/cache, unavailable providers, invalid citation handling,
abstention, and read-only context. No external API quality or latency claim
is made until separately tested. Broader human evaluation is future work.

## Integration checkpoint
The assistant is a separate module and CLI. It is not yet connected to a
unified API/dashboard or PostgreSQL. The existing APIs and Stage 1–4A
artifacts are unchanged; Stage 4B report was finalized using the measured
committed results and owner-provided regression output.

## Windows verification and live integration

All 9 Stage 5 tests passed on Windows.
Offline development retrieval: 14/15 top-1 hits,
3/3 unrelated questions abstained, median latency 0.61985 ms.

Live semantic retrieval passed using Gemini Embedding 001.
Gemini 2.5 Flash-Lite generation failed; automatic extractive
fallback returned a cited answer.

Gemini 3.1 Flash-Lite successfully selected the battery-soh
passage using hybrid retrieval, with no warning and
2076.24 ms response latency for one online query.

This is a live integration smoke test, not a comprehensive
LLM accuracy or latency benchmark.
