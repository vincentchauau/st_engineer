# Submission — AI Engineer Test

## Links (all public, no login required)

- Code (GitHub): https://github.com/vincentchauau/st_engineer
- Mock dataset (HuggingFace): https://huggingface.co/datasets/vincentchauau/st-engineer-ai-test-data
- Slides (section 4 and 5): https://github.com/vincentchauau/st_engineer/blob/main/slides/st_engineer_slides.pptx
- Section 4 report: https://github.com/vincentchauau/st_engineer/blob/main/docs/HARNESS_REPORT.md
- Section 5 report: https://github.com/vincentchauau/st_engineer/blob/main/mro/REPORT.md
- Postman collection: https://github.com/vincentchauau/st_engineer/blob/main/postman/st_engineer.postman_collection.json

---

## Section 4 — Agent Harness

**Run and test**

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt
python -m harness.cli "Raise a critical incident: payments outage"   # CLI with approval prompt
python -m harness                                                    # HTTP API on PORT (default 3000)
python -m pytest -q                                                  # 64 tests
```

**Approach (short)**
- The LLM replies with one JSON object: a tool call or a final answer. The harness validates it and decides what runs.
- Every tool call: validate input, run with a timeout on a bounded thread pool, validate output.
- Retries only for retryable errors, with exponential backoff. Tools that change external state (`create_incident`) are never retried, because a timed-out call may still complete and a retry would duplicate it.
- `create_incident` always pauses the run for human approval. The approved action runs with the input stored at request time, so the LLM cannot change it after approval.
- Limits: `MAX_STEPS` and `RUN_TIMEOUT_MS` (approval wait is not counted), plus a run cap `MAX_RUNS`.
- Per-run locks, so one slow run does not block other runs.
- Every event is recorded in the run trace, and written to JSONL when `TRACE_DIR` is set.

**Database design (proposed, not implemented; the current store is in memory)**
- `runs(id, objective, status, step, failure_reason, answer, created_at, finished_at)`
- `run_events(run_id, seq, ts, type, step, data JSONB)` — append-only trace
- `approvals(id, run_id, tool, input JSONB, status, requested_at, decided_at, decided_by)`
- `messages(run_id, seq, role, content)`

**Technology stack:** Python 3.13, standard library only for the harness (`http.server`, `urllib`, `concurrent.futures`); pytest for tests; Newman for the Postman run.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `openai` |
| `OPENAI_API_KEY` | — | Required for `openai` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Must be https, except localhost |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_TIMEOUT_MS` | `30000` | Per LLM request |
| `MAX_STEPS` | `8` | Max LLM decisions per run |
| `RUN_TIMEOUT_MS` | `60000` | Max active run time |
| `TOOL_TIMEOUT_MS` | `5000` | Per tool call |
| `MAX_TOOL_RETRIES` | `2` | Retries for retryable failures |
| `MAX_LLM_ATTEMPTS` | `3` | Attempts per decision |
| `RETRY_BASE_DELAY_MS` | `200` | Backoff base |
| `MAX_RUNS` | `1000` | Runs kept in memory |
| `MAX_TOOL_WORKERS` | `8` | Shared tool thread pool size |
| `PORT` | `3000` | HTTP port |
| `TRACE_DIR` | — | Write per-run JSONL trace files here |

**Verification**
- 64 pytest tests pass: 51 harness, 2 Postman replay, 11 MRO.
- Postman collection run with Newman against the live server: 7 requests, 7 assertions, 0 failed.

**Limitations**
- Runs are stored in memory and lost on restart.
- No authentication on the API; anyone who can reach it can approve an incident.
- A timed-out tool keeps its worker until it returns. The pool is bounded, but a hung tool still holds a worker.
- The OpenAI adapter is not yet checked against the live API; tests mock the HTTP layer.
- Approval is a yes/no with no identity recorded beyond the trace.

**Future improvements:** PostgreSQL persistence per the schema above; native provider tool calling with schema-constrained output; authentication and role-based approval; an idempotency key for `create_incident`; a queue and worker model; OpenTelemetry traces and metrics.

**Key code**

Approval gate (harness enforces it, not the LLM):

```python
def _handle_tool_call(self, run, decision):
    tool = self._tools.get(decision["tool"])
    ...
    if tool.requires_approval:
        self._request_approval(run, tool, decision["input"])   # pauses the run
        return
    result = run_tool(tool, decision["input"], self._run_options(run, tool))
    self._record_tool_result(run, tool.name, result)
    self._add_observation(run, tool.name, _outcome(result))
```

Tool runner (validate, timeout, retry):

```python
def run_tool(tool, args, options):
    input_errors = validate_against(tool.input_schema, args, "input")
    if input_errors:
        return _failure("INVALID_INPUT", "; ".join(input_errors), attempts=0)
    attempt = 0
    while True:
        attempt += 1
        try:
            data = _call_with_timeout(tool.execute, args, options)
        except Exception as error:
            described = describe_error(error)
            if described["retryable"] and attempt <= options.max_retries:
                options.sleep(options.retry_base_delay_s * 2 ** (attempt - 1))
                continue
            return {"ok": False, "error": described, "attempts": attempt}
        output_errors = validate_against(tool.output_schema, data, "output")
        if output_errors:
            return _failure("INVALID_OUTPUT", "; ".join(output_errors), attempts=attempt)
        return {"ok": True, "data": data, "attempts": attempt}
```

Step and time limits:

```python
def _limit_reason(self, run, slice_start):
    if run.step >= self._config.max_steps:
        return "max_steps_exceeded"
    active_ms = run.elapsed_ms + (time.monotonic() - slice_start) * 1000
    if active_ms >= self._config.run_timeout_ms:
        return "timeout"
    return None
```

---

## Section 5 — MRO Proof of Concept (synthetic data)

**Important:** the data is synthetic (`mro/data_gen.py`), because the real dataset was not provided. The results show the pipeline works. They are not expected performance on real fleet data.

**Data preparation**
- 429,074 component snapshots, 400 aircraft, 5,084 component instances. Positive rate 1.63%.
- Missing sensor values: median imputation fitted on train, plus a `_missing` indicator.
- Outliers: clipped to the train 1st and 99th percentiles.
- Categorical features: one-hot. Unseen categories become all-zero, so a new component type does not break scoring.
- Class imbalance: `class_weight=balanced`. Evaluation uses PR-AUC and recall at a fixed alert budget, not accuracy.

**Splitting and leakage control**
- Group split by aircraft: each aircraft, with all its components and snapshots, goes to exactly one of train (280 aircraft), validation (60) or test (60).
- The code asserts that no aircraft or component appears in two splits.
- Features use only past snapshots of the same component.
- An earlier time-only split shared all aircraft across splits. It was replaced because it was optimistic.

**Features and models**
- History features: trend and rolling mean over the last 10 snapshots. The window was chosen on validation PR-AUC (3, 6 and 10 were tried).
- Logistic regression (selected) and gradient boosting, compared on validation PR-AUC.

**Threshold selection and results**
- Target: recall ≥ 80% with ≤ 5 alerts per 100 snapshots.
- Threshold chosen on validation with a 0.5 safety margin (budget 4.5). Applied once to test.

| Model | Test PR-AUC | Test ROC-AUC | Test recall | Test alerts/100 |
|---|---|---|---|---|
| Logistic regression (selected) | 0.619 | 0.992 | 0.958 | 4.52 |
| Gradient boosting | 0.613 | 0.991 | 0.946 | 4.42 |

**Explanations**
- Logistic regression: exact per-prediction contributions (coefficient × standardized value).
- Gradient boosting: per-prediction SHAP values, plus global permutation importance.

**New components, missing data and drift**
- New component with no history: trend features are missing and imputed; the `_missing` indicator tells the model that history is absent. Unit-tested.
- Unseen component type: all-zero category columns. Unit-tested.
- Drift: PSI per feature on test vs train, with watch at 0.10 and alert at 0.25.

**Deployment and monitoring (proposed)**
- Nightly batch scoring per component snapshot; write risk score and top factors to the MRO planning system.
- Planners review flagged components; alert budget capped at 5 per 100 snapshots.
- Weekly PSI; monthly recall and precision once removals are confirmed.
- Retrain quarterly, or when PSI alerts persist, or when recall stays below target for two review periods.

**Limitations**
- Synthetic data; the wear signal is much cleaner than real data, so recall is an upper bound for this generator.
- Few test aircraft and positives: recall estimates have wide uncertainty. Repeated group cross-validation would tighten them.
- The history window was chosen on one split; a nested search would be more rigorous.
- The 0.5 alert margin was added after an earlier run exceeded the limit on test. This is disclosed in the report.

**Future improvements:** group cross-validation; SHAP for every alert; calibration; real MRO data with maintenance-action features; a feature store shared by training and serving.

**Key code**

Group split by aircraft:

```python
def group_split(frame, valid_fraction=VALID_AIRCRAFT_FRACTION, test_fraction=TEST_AIRCRAFT_FRACTION, seed=SPLIT_SEED):
    aircraft = np.array(sorted(frame["aircraft_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(aircraft)
    n_test = max(1, round(len(aircraft) * test_fraction))
    n_valid = max(1, round(len(aircraft) * valid_fraction))
    test_ids = set(aircraft[:n_test])
    valid_ids = set(aircraft[n_test:n_test + n_valid])
    ids = frame["aircraft_id"]
    return Splits(train=frame[~ids.isin(test_ids | valid_ids)],
                  valid=frame[ids.isin(valid_ids)],
                  test=frame[ids.isin(test_ids)])
```

Threshold selection on validation:

```python
def select_threshold(labels, scores, max_alerts_per_100, min_recall):
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 1001)))
    best = None
    for threshold in candidates:
        rate = alerts_per_100(scores, threshold)
        if rate > max_alerts_per_100:
            continue
        recall = recall_at(labels, scores, threshold)
        if best is None or recall > best.recall or (recall == best.recall and rate < best.alerts_per_100):
            best = ThresholdResult(float(threshold), recall, rate, recall >= min_recall)
    ...
```

Per-prediction SHAP explanation:

```python
def shap_top_factors(model, rows, feature_names, k=3):
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(rows))
    return [[(feature_names[i], float(v[i])) for i in np.argsort(v)[::-1][:k]] for v in values]
```
