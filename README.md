# st_engineer — Python

Two parts, both in Python:

| Part | Brief section | Location |
|---|---|---|
| Agent harness for an operations assistant | 4 | `harness/` |
| Aircraft MRO unscheduled-removal model (synthetic data) | 5 (senior only) | `mro/` |

Requirements: [docs/SPEC.md](docs/SPEC.md). Slides: [slides/st_engineer_slides.pptx](slides/st_engineer_slides.pptx) (rebuild with `python slides/build_deck.py`). Public dataset: [vincentchauau/st-engineer-ai-test-data](https://huggingface.co/datasets/vincentchauau/st-engineer-ai-test-data).

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt    # Windows
# .venv/bin/python -m pip install -r requirements.txt         # macOS/Linux
```

The harness itself needs only the standard library. The `requirements.txt` packages are for section 5 and the tests.

## Agent harness (section 4)

```bash
python -m harness.cli "Raise a critical incident: payments outage"   # CLI; asks for approval
python -m harness                                                    # HTTP API on PORT (default 3000)
```

Default LLM is a deterministic mock planner, so nothing needs an API key. For a real model set
`LLM_PROVIDER=openai` and `OPENAI_API_KEY` (any OpenAI-compatible endpoint via `LLM_BASE_URL`).

### API

| Method | Path | Body | Notes |
|---|---|---|---|
| GET | `/health` | — | |
| POST | `/runs` | `{"objective": "..."}` | 201; may return `awaiting_approval` |
| GET | `/runs/<id>` | — | 404 if unknown |
| POST | `/runs/<id>/approvals/<approval id>` | `{"decision": "approve" \| "reject"}` | 409 if not pending |

Responses use `{success, data, error}`. A Postman collection is in [postman/](postman/).

```bash
curl -s -X POST localhost:3000/runs -H "content-type: application/json" \
  -d '{"objective":"Raise a critical incident: payments outage"}'
# status "awaiting_approval", pendingApproval.id = apr_1
curl -s -X POST localhost:3000/runs/<runId>/approvals/apr_1 \
  -H "content-type: application/json" -d '{"decision":"approve"}'
```

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `openai` |
| `OPENAI_API_KEY` | — | Required for `openai`. Never commit it. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_TIMEOUT_MS` | `30000` | Per LLM request |
| `MAX_STEPS` | `8` | Max LLM decisions per run |
| `RUN_TIMEOUT_MS` | `60000` | Max active run time (waiting for approval is not counted) |
| `TOOL_TIMEOUT_MS` | `5000` | Per tool call |
| `MAX_TOOL_RETRIES` | `2` | Retries for retryable tool failures |
| `MAX_LLM_ATTEMPTS` | `3` | Attempts per decision (malformed replies, retryable LLM errors) |
| `RETRY_BASE_DELAY_MS` | `200` | Base of exponential backoff |
| `PORT` | `3000` | HTTP port |
| `TRACE_DIR` | — | If set, each run's events are appended to `<TRACE_DIR>/<runId>.jsonl` |
| `MAX_RUNS` | `1000` | Runs kept in memory. The oldest finished run is evicted; when every run is active, new runs get HTTP 503 |
| `MAX_TOOL_WORKERS` | `8` | Size of the shared pool that runs tools. Timed-out tools keep their worker until they return |

### Design

```
objective ─► AgentHarness loop ─┬─► llm.complete(messages) ─► parse_decision (strict JSON contract)
                                │      malformed? → correction message, retry (≤ MAX_LLM_ATTEMPTS)
                                ├─► final answer → completed
                                └─► tool_call
                                      ├─ unknown tool       → UNKNOWN_TOOL observation
                                      ├─ requires_approval  → awaiting_approval (tool NOT run)
                                      └─ run_tool: validate input → execute (timeout) → validate output
                                                   retryable? → backoff retry (≤ MAX_TOOL_RETRIES)
                                      observation appended to history → next step
limits checked every step: MAX_STEPS → max_steps_exceeded; RUN_TIMEOUT_MS → timeout
```

- **Approval is enforced by the harness, not the LLM.** The approved action runs with the input stored when it was requested, so the model cannot change the payload afterwards.
- **Errors become data.** Tool and validation errors go back to the LLM as observations, so it can recover.
- **Retries only for retryable errors**, with exponential backoff.
- **Per-run state:** `messages`, `step`, `approvals`, `status`, `failure_reason`, `trace`.
- **Trace events:** `run_started`, `llm_request`, `llm_response`, `llm_malformed`, `llm_error`, `tool_call`, `tool_rejected`, `tool_retry`, `tool_result`, `approval_requested`, `approval_decided`, `run_finished`.

Layout:

```
harness/
  config.py        environment configuration (frozen dataclass)
  agent.py         loop, limits, approvals, run state
  tool_runner.py   input/output validation, timeout, retries
  protocol.py      LLM reply contract and parser
  validate.py      JSON-schema-like validator
  tracer.py        event recorder (memory + optional JSONL)
  errors.py        HTTP-mapped errors
  server.py        http.server API (stdlib, ThreadingHTTPServer)
  cli.py           interactive CLI
  app.py           wires config, tools and LLM
  llm/             mock planner, OpenAI-compatible client (urllib)
  tools/           tool spec, mock tools for search / service status / create_incident
  data/            mock knowledge base and service status
tests/test_harness_*.py   tools, agent loop, HTTP API
```

### Limitations

- In-memory run store: runs are lost on restart and are not shared across processes. The table is capped by `MAX_RUNS`.
- No authentication on the HTTP API; anyone who can reach it can approve incidents.
- Approval is a single yes/no with no identity or audit beyond the trace.
- Timed-out tools keep their worker thread until they return. The pool is bounded by `MAX_TOOL_WORKERS`, so this cannot grow without limit, but a hung tool still holds a worker.
- The LLM contract is JSON in text; native tool calling would be more reliable.
- `create_incident` is not idempotent. A timed-out call may have created an incident, and a retry could duplicate it.
- Mock data only; no public HuggingFace dataset was published.

### Future improvements

- Persist runs and traces (PostgreSQL tables `runs`, `run_events`, `approvals`).
- Use provider-native tool calling and schema-constrained output.
- Authentication, role-based approval, and an idempotency key for `create_incident`.
- Cancellation for tools and LLM calls, and a per-run token/cost budget.
- A queue/worker so runs survive restarts and HTTP requests do not block.
- OpenTelemetry traces and metrics; an evaluation suite of scripted scenarios against real models.

## MRO model (section 5, synthetic data)

```bash
python -m mro.run_pipeline    # writes mro/output/results.json and mro/REPORT.md
python -m pytest              # all Python tests
```

Predicts whether a component will be removed unscheduled within 30 flight cycles, using a group split by aircraft (no aircraft or component appears in two splits), history features, logistic regression vs gradient boosting, threshold chosen on validation to stay within 5 alerts per 100 snapshots, and PSI drift monitoring. The data is **synthetic** (`mro/data_gen.py`); results show that the pipeline works, not real-world performance. Details and limitations are in `mro/REPORT.md`.

## Tests

```bash
python -m pytest -q
```

Covers: validation, tool timeouts and retries, success, tool failure, malformed LLM replies, unknown tools, approval approve/reject/conflict, max-steps and time limits, HTTP envelope and errors, and the MRO split, preprocessing, threshold and PSI logic.
