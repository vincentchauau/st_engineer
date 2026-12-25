"""Tests for input/output validation and the tool runner (timeouts, retries)."""

from __future__ import annotations

import pytest

import threading
from concurrent.futures import ThreadPoolExecutor

from harness.tool_runner import RunOptions, run_tool
from harness.tools.mock_tools import create_mock_tools, load_mock_data
from harness.tools.spec import ToolError, ToolSpec
from harness.validate import validate_against
from tests.harness_helpers import stub_tool

NO_SLEEP = lambda _seconds: None  # noqa: E731
EXECUTOR = ThreadPoolExecutor(max_workers=4)
OPTIONS = RunOptions(tool_timeout_s=0.5, max_retries=0, retry_base_delay_s=0.0, sleep=NO_SLEEP, executor=EXECUTOR)


def _mock(name: str) -> ToolSpec:
    knowledge_base, services = load_mock_data()
    return next(t for t in create_mock_tools(knowledge_base, services) if t.name == name)


@pytest.mark.unit
def test_validator_reports_bad_enum_and_short_string() -> None:
    schema = {
        "type": "object",
        "required": ["title", "severity"],
        "properties": {
            "title": {"type": "string", "minLength": 5},
            "severity": {"type": "string", "enum": ["low", "high"]},
        },
    }

    errors = validate_against(schema, {"title": "ab", "severity": "extreme"})

    assert len(errors) == 2
    assert any("at least 5" in e for e in errors)
    assert any("must be one of low, high" in e for e in errors)


@pytest.mark.unit
def test_validator_treats_bool_as_boolean_not_integer() -> None:
    errors = validate_against({"type": "integer"}, True)

    assert errors and "boolean" in errors[0]


@pytest.mark.unit
def test_search_knowledge_base_returns_ranked_results() -> None:
    result = run_tool(_mock("search_knowledge_base"), {"query": "payments latency"}, OPTIONS)

    assert result["ok"] is True
    assert result["data"]["results"][0]["id"] == "KB-001"


@pytest.mark.unit
def test_get_service_status_rejects_service_outside_enum_before_execution() -> None:
    result = run_tool(_mock("get_service_status"), {"service_name": "unknown-svc"}, OPTIONS)

    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_INPUT"


@pytest.mark.unit
def test_create_incident_stores_incident_and_returns_id() -> None:
    store: list[dict] = []
    knowledge_base, services = load_mock_data()
    tool = next(t for t in create_mock_tools(knowledge_base, services, incident_store=store) if t.name == "create_incident")

    result = run_tool(tool, {"title": "Payments down", "description": "Checkout fails", "severity": "critical"}, OPTIONS)

    assert result["ok"] is True
    assert result["data"]["incidentId"] == "INC-0001"
    assert len(store) == 1


@pytest.mark.unit
def test_runner_reports_invalid_output_when_schema_is_broken() -> None:
    tool = stub_tool("bad_output", lambda _a: {"wrong": True}, output_schema={"type": "object", "required": ["answer"]})

    result = run_tool(tool, {}, OPTIONS)

    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_OUTPUT"


@pytest.mark.unit
def test_runner_retries_retryable_failure_then_succeeds() -> None:
    calls = {"n": 0}

    def flaky(_args: dict) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ToolError("TEMPORARY", "network blip", retryable=True)
        return {}

    result = run_tool(stub_tool("flaky", flaky), {}, RunOptions(0.5, 2, 0.0, NO_SLEEP, EXECUTOR))

    assert result["ok"] is True
    assert result["attempts"] == 2


@pytest.mark.unit
def test_runner_does_not_retry_non_retryable_failure() -> None:
    calls = {"n": 0}

    def broken(_args: dict) -> dict:
        calls["n"] += 1
        raise ValueError("bad request")

    result = run_tool(stub_tool("broken", broken), {}, RunOptions(0.5, 3, 0.0, NO_SLEEP, EXECUTOR))

    assert result["ok"] is False
    assert calls["n"] == 1


@pytest.mark.unit
def test_runner_turns_a_slow_tool_into_a_timeout_error() -> None:
    release = threading.Event()

    result = run_tool(stub_tool("slow", lambda _a: release.wait(5)), {}, RunOptions(0.05, 0, 0.0, NO_SLEEP, EXECUTOR))

    assert result["ok"] is False
    assert result["error"]["code"] == "TIMEOUT"
    assert result["error"]["retryable"] is True
    release.set()
