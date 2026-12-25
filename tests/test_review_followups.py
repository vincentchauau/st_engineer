"""Tests for the remaining review items: per-run locking, trace files, OpenAI HTTP errors, CLI."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from harness.cli import main
from harness.config import load_config
from harness.llm import LlmUnavailableError
from harness.llm.openai_llm import OpenAiLlm
from tests.harness_helpers import ScriptedLlm, build_harness, final_answer, mock_tools_with_spy, with_config


class SlowForSlowObjective:
    """Answers immediately, except when the objective contains 'slow'."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        user = next(m["content"] for m in messages if m["role"] == "user")
        if "slow" in user:
            time.sleep(0.6)
        return final_answer(user)


@pytest.mark.unit
def test_a_slow_run_does_not_block_another_run() -> None:
    tools, _ = mock_tools_with_spy()
    harness = build_harness(SlowForSlowObjective(), tools)
    worker = threading.Thread(target=harness.start_run, args=("slow objective",))
    worker.start()
    time.sleep(0.05)  # let the slow run take its lock first

    started = time.monotonic()
    fast = harness.start_run("fast objective")
    elapsed = time.monotonic() - started
    worker.join()

    assert fast["status"] == "completed"
    assert elapsed < 0.4


@pytest.mark.unit
def test_tracer_writes_one_jsonl_line_per_event(tmp_path: Path) -> None:
    tools, _ = mock_tools_with_spy()
    harness = build_harness(ScriptedLlm([final_answer("ok")]), tools, with_config(trace_dir=str(tmp_path)))

    run = harness.start_run("hello")

    lines = (tmp_path / f"{run['id']}.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert [e["type"] for e in events] == [e["type"] for e in run["trace"]]


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", hdrs=None, fp=io.BytesIO(b"{}"))


@pytest.mark.unit
def test_openai_rate_limit_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*_args: Any, **_kwargs: Any) -> None:
        raise _http_error(429)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAiLlm("key", "https://api.example.com/v1", "m", 5)

    with pytest.raises(LlmUnavailableError) as info:
        client.complete([{"role": "user", "content": "hi"}])

    assert info.value.retryable is True


@pytest.mark.unit
def test_openai_bad_request_is_not_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*_args: Any, **_kwargs: Any) -> None:
        raise _http_error(400)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAiLlm("key", "https://api.example.com/v1", "m", 5)

    with pytest.raises(LlmUnavailableError) as info:
        client.complete([{"role": "user", "content": "hi"}])

    assert info.value.retryable is False


@pytest.mark.unit
def test_cli_without_objective_prints_usage_and_returns_1() -> None:
    out = io.StringIO()

    code = main([], input_fn=lambda _prompt: "n", out=out)

    assert code == 1
    assert "Usage" in out.getvalue()


@pytest.mark.unit
def test_cli_approval_flow_with_mock_llm_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    out = io.StringIO()
    answers = iter(["y"])

    code = main(["raise", "a", "critical", "incident", "for", "payments", "outage"],
                input_fn=lambda _prompt: next(answers), out=out)

    assert code == 0
    assert "Approval needed: create_incident" in out.getvalue()
    assert "completed" in out.getvalue()


@pytest.mark.unit
def test_config_rejects_non_integer_worker_count() -> None:
    with pytest.raises(ValueError, match="MAX_TOOL_WORKERS"):
        load_config({"MAX_TOOL_WORKERS": "many"})
