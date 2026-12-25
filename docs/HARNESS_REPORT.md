# Agent Harness for an Operations Assistant — Submission Report (Section 4)

## 1. Goal and approach

The harness runs a loop in which an LLM proposes either a tool call or a final answer. The harness, not the LLM, decides what runs: it validates inputs, enforces timeouts and retries, validates outputs, pauses for human approval before `create_incident`, and stops runs that exceed step or time limits. Every event is recorded in a per-run trace.

```
objective ─► loop ─┬─► LLM reply ─► strict JSON contract (malformed → correction, bounded retries)
                   ├─► final answer → completed
                   └─► tool_call
                        ├─ unknown tool            → observation UNKNOWN_TOOL
                        ├─ requires approval       → awaiting_approval (tool not executed)
                        └─ validate input → run with timeout → validate output
                                              retryable failure → exponential backoff retry
                        observation appended to history → next step
limits: MAX_STEPS → max_steps_exceeded, RUN_TIMEOUT_MS (active time) → timeout
```

## 2. Technology stack

- Python 3.13, standard library only (`http.server`, `urllib`, `concurrent.futures`, `dataclasses`).
- Tests: pytest. No runtime dependencies for the harness itself.
- LLM: a deterministic mock planner by default; an OpenAI-compatible client for real models.

## 3. State and data design

The current implementation keeps runs in memory. The proposed production schema is:

| Table | Key columns | Purpose |
|---|---|---|
| `runs` | id, objective, status, step, failure_reason, answer, created_at, finished_at | One row per run |
| `run_events` | run_id, seq, ts, type, step, data (JSONB) | Append-only trace |
| `approvals` | id, run_id, tool, input (JSONB), status, requested_at, decided_at, decided_by | Approval record; input is frozen at request time |
| `messages` | run_id, seq, role, content | Conversation history sent to the LLM |

## 4. Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `openai` |
| `OPENAI_API_KEY` | — | Required for `openai` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_TIMEOUT_MS` | `30000` | Per LLM request |
| `MAX_STEPS` | `8` | Max LLM decisions per run |
| `RUN_TIMEOUT_MS` | `60000` | Max active run time (approval wait excluded) |
| `TOOL_TIMEOUT_MS` | `5000` | Per tool call |
| `MAX_TOOL_RETRIES` | `2` | Retries for retryable tool failures (tools that need approval are never retried) |
| `MAX_RUNS` | `1000` | Runs kept in memory; oldest finished run evicted; HTTP 503 when all are active |
| `MAX_TOOL_WORKERS` | `8` | Size of the shared, bounded tool thread pool |
| `MAX_LLM_ATTEMPTS` | `3` | Attempts per decision |
| `RETRY_BASE_DELAY_MS` | `200` | Backoff base |
| `PORT` | `3000` | HTTP port |
| `TRACE_DIR` | — | Write `<runId>.jsonl` trace files here when set |

## 5. How to run and test

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt
python -m harness.cli "Raise a critical incident: payments outage"   # CLI with approval prompt
python -m harness                                                    # HTTP API on PORT
python -m pytest -q                                                  # all tests
```

## 6. API and Postman

Endpoints: `GET /health`, `POST /runs`, `GET /runs/<id>`, `POST /runs/<id>/approvals/<approval id>`. The collection is in `postman/st_engineer.postman_collection.json` and includes a status assertion on each request. It was run with Newman, Postman's command-line runner, against the live server: 7 requests, 7 assertions, 0 failed. `tests/test_postman_collection.py` replays the same requests in the Python test suite.

## 7. Test coverage

| Area | Examples |
|---|---|
| Success | Full search → answer run; trace sequence |
| Tool failure | Failure returned to the LLM; transient retry; timeout after retry budget |
| Malformed LLM output | Corrected on retry; failed after attempt budget |
| Validation | Enum and length checks on inputs; output schema check |
| Approval | Not executed before approval; executes with original input; rejection reported to LLM; repeat decision is a conflict |
| Limits | `max_steps_exceeded`, `timeout`, `llm_unavailable` |
| API | Envelope, 400/404/409 responses, approval flow over HTTP |
| Postman | Collection requests return the expected statuses against a live server |

## 8. Limitations

- Runs are stored in memory; they are lost on restart and not shared between processes.
- No authentication or authorization on the API. Anyone who can reach it can approve an incident.
- Approval is a single yes/no with no identity or reason recorded beyond the trace.
- A timed-out tool keeps running in its worker thread; Python cannot stop it.
- The LLM contract is JSON in text. Native tool calling would be more reliable.
- `create_incident` is not idempotent. A timed-out call may have created an incident, and a retry could create a duplicate.
- Mock data only.

## 9. Future improvements

- Persist runs, events, approvals and messages in PostgreSQL, as in section 3.
- Native provider tool calling with schema-constrained output.
- Authentication, role-based approval, and an idempotency key for `create_incident`.
- Cancellation for tools and LLM calls; a per-run token and cost budget.
- A queue and worker model so runs survive restarts.
- OpenTelemetry traces and metrics; an evaluation suite of scripted scenarios run against real models.
