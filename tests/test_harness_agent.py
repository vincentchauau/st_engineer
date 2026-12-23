"""Agent loop tests: success, tool failure, malformed LLM output, approval, and execution limits."""

from __future__ import annotations

import json
import time

import pytest

from harness.errors import ConflictError
from tests.harness_helpers import (
    FAST_CONFIG,
    ScriptedLlm,
    build_harness,
    final_answer,
    mock_tools_with_spy,
    search_result,
    stub_tool,
    tool_call,
    with_config,
)


@pytest.mark.unit
def test_completes_run_through_llm_tool_loop_and_records_trace() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([
        tool_call("search_knowledge_base", {"query": "payments latency"}),
        final_answer("Check payments-db replica lag and restart the worker pool."),
    ])

    run = build_harness(llm, tools).start_run("How do I fix payments latency?")

    assert run["status"] == "completed"
    assert run["step"] == 2
    assert "replica lag" in run["answer"]
    assert search_result(run)["ok"] is True
    assert [e["type"] for e in run["trace"]] == [
        "run_started", "llm_request", "llm_response", "tool_call", "tool_result",
        "llm_request", "llm_response", "run_finished",
    ]


@pytest.mark.unit
def test_feeds_tool_failure_back_to_llm_and_lets_it_recover() -> None:
    def boom(_args: dict) -> dict:
        raise RuntimeError("backend down")

    llm = ScriptedLlm([
        tool_call("get_service_status", {}),
        final_answer("The status service is unavailable; please retry later."),
    ])

    run = build_harness(llm, [stub_tool("get_service_status", boom)]).start_run("status check")

    assert run["status"] == "completed"
    observation = json.loads(llm.calls[1][-1]["content"])
    assert observation["ok"] is False
    assert observation["error"]["code"] == "TOOL_FAILED"


@pytest.mark.unit
def test_retries_transient_tool_failure_and_traces_each_retry() -> None:
    from harness.tools.spec import ToolError

    attempts = {"n": 0}

    def flaky(_args: dict) -> dict:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ToolError("TEMPORARY", "temporary", retryable=True)
        return {"results": []}

    tool = stub_tool("search_knowledge_base", flaky, output_schema={"type": "object", "required": ["results"]})
    llm = ScriptedLlm([tool_call("search_knowledge_base", {}), final_answer("done")])

    run = build_harness(llm, [tool]).start_run("retry please")

    assert run["status"] == "completed"
    assert attempts["n"] == 3
    assert sum(1 for e in run["trace"] if e["type"] == "tool_retry") == 2


@pytest.mark.unit
def test_reports_tool_timeout_and_stops_after_retry_budget() -> None:
    import threading

    release = threading.Event()
    tool = stub_tool("search_knowledge_base", lambda _a: release.wait(5))
    config = with_config(tool_timeout_s=0.02, max_tool_retries=1)
    llm = ScriptedLlm([tool_call("search_knowledge_base", {}), final_answer("gave up")])

    try:
        run = build_harness(llm, [tool], config).start_run("slow search")
    finally:
        release.set()

    result = search_result(run)
    assert result["ok"] is False
    assert result["error"]["code"] == "TIMEOUT"
    assert result["attempts"] == 2


@pytest.mark.unit
def test_asks_llm_to_correct_malformed_reply_then_completes() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm(["sure! here is my answer", '{"type":"final"}', final_answer("recovered")])

    run = build_harness(llm, tools).start_run("anything")

    assert run["status"] == "completed"
    assert run["answer"] == "recovered"
    assert sum(1 for e in run["trace"] if e["type"] == "llm_malformed") == 2


@pytest.mark.unit
def test_fails_with_malformed_response_when_every_reply_is_invalid() -> None:
    tools, _ = mock_tools_with_spy()

    run = build_harness(ScriptedLlm(["nope", "still nope", "never valid"]), tools).start_run("anything")

    assert run["status"] == "failed"
    assert run["failureReason"] == "malformed_llm_response"


@pytest.mark.unit
def test_unknown_tool_and_invalid_input_become_observations_without_crashing() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([
        tool_call("delete_everything", {}),
        tool_call("get_service_status", {"service_name": "nope"}),
        final_answer("ok"),
    ])

    run = build_harness(llm, tools).start_run("odd request")

    assert run["status"] == "completed"
    codes = [json.loads(m["content"])["error"]["code"] for m in run["messages"] if m["role"] == "tool"]
    assert codes == ["UNKNOWN_TOOL", "INVALID_INPUT"]


@pytest.mark.unit
def test_pauses_before_create_incident_and_does_not_execute_until_approved() -> None:
    tools, executions = mock_tools_with_spy()
    args = {"title": "Payments outage", "description": "Checkout is failing", "severity": "critical"}
    llm = ScriptedLlm([tool_call("create_incident", args), final_answer("Incident raised.")])

    paused = build_harness(llm, tools).start_run("raise an incident")

    assert paused["status"] == "awaiting_approval"
    assert paused["pendingApproval"]["tool"] == "create_incident"
    assert executions == []


@pytest.mark.unit
def test_executes_create_incident_with_original_input_once_approved() -> None:
    tools, executions = mock_tools_with_spy()
    args = {"title": "Payments outage", "description": "Checkout is failing", "severity": "critical"}
    harness = build_harness(ScriptedLlm([tool_call("create_incident", args), final_answer("Incident raised.")]), tools)
    paused = harness.start_run("raise an incident")

    run = harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "approve")

    assert run["status"] == "completed"
    assert executions == [args]
    assert run["approvals"][0]["status"] == "approved"


@pytest.mark.unit
def test_rejected_create_incident_is_not_executed_and_llm_is_told() -> None:
    tools, executions = mock_tools_with_spy()
    llm = ScriptedLlm([
        tool_call("create_incident", {"title": "Payments outage", "description": "Checkout failing", "severity": "high"}),
        final_answer("Not raised because the user rejected it."),
    ])
    harness = build_harness(llm, tools)
    paused = harness.start_run("raise an incident")

    run = harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "reject")

    assert run["status"] == "completed"
    assert executions == []
    assert json.loads(llm.calls[1][-1]["content"])["error"]["code"] == "APPROVAL_REJECTED"


@pytest.mark.unit
def test_second_decision_on_same_approval_is_a_conflict() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([
        tool_call("create_incident", {"title": "Payments outage", "description": "Checkout failing", "severity": "high"}),
        final_answer("done"),
    ])
    harness = build_harness(llm, tools)
    paused = harness.start_run("raise an incident")
    harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "approve")

    with pytest.raises(ConflictError):
        harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "approve")


@pytest.mark.unit
def test_stops_with_max_steps_exceeded_when_llm_never_finishes() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([tool_call("search_knowledge_base", {"query": "loop"})] * 10)

    run = build_harness(llm, tools, with_config(max_steps=3)).start_run("loop forever")

    assert run["status"] == "failed"
    assert run["failureReason"] == "max_steps_exceeded"
    assert run["step"] == 3
    assert len(llm.calls) == 3


@pytest.mark.unit
def test_stops_with_timeout_when_run_exceeds_time_budget() -> None:
    tools, _ = mock_tools_with_spy()

    class SlowLlm:
        def complete(self, _messages: list[dict[str, str]]) -> str:
            time.sleep(0.04)
            return tool_call("search_knowledge_base", {"query": "slow"})

    run = build_harness(SlowLlm(), tools, with_config(run_timeout_ms=30, max_steps=50)).start_run("take too long")

    assert run["status"] == "failed"
    assert run["failureReason"] == "timeout"


@pytest.mark.unit
def test_fails_with_llm_unavailable_after_retryable_errors_exhaust_attempts() -> None:
    from harness.llm import LlmUnavailableError

    tools, _ = mock_tools_with_spy()
    error = LlmUnavailableError("HTTP 503", retryable=True)

    run = build_harness(ScriptedLlm([error, error, error]), tools).start_run("anything")

    assert run["status"] == "failed"
    assert run["failureReason"] == "llm_unavailable"


@pytest.mark.unit
def test_default_test_config_is_fast_and_bounded() -> None:
    assert FAST_CONFIG.max_steps <= 10
    assert FAST_CONFIG.tool_timeout_s <= 1
