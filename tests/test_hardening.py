"""Regression tests for the issues found in the three-pass review."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import pytest

from harness.config import load_config
from harness.errors import CapacityError, NotFoundError
from harness.llm.openai_llm import OpenAiLlm
from harness.server import create_server
from harness.validate import validate_against
from tests.harness_helpers import (
    ScriptedLlm,
    build_harness,
    final_answer,
    mock_tools_with_spy,
    stub_tool,
    tool_call,
    with_config,
)


def _raw_request(port: int, header_value: bytes) -> str:
    sock = socket.create_connection(("127.0.0.1", port), timeout=3)
    try:
        sock.sendall(b"POST /runs HTTP/1.1\r\nHost: x\r\nContent-Length: " + header_value + b"\r\n\r\n")
        return sock.recv(4096).split(b"\r\n")[0].decode()
    except socket.timeout:
        return "NO_RESPONSE"
    finally:
        sock.close()


@pytest.fixture()
def port() -> Any:
    tools, _ = mock_tools_with_spy()
    server = create_server(build_harness(ScriptedLlm([]), tools))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.unit
def test_non_numeric_content_length_is_bad_request_not_server_error(port: int) -> None:
    assert "400" in _raw_request(port, b"abc")


@pytest.mark.unit
def test_negative_content_length_is_rejected_instead_of_hanging(port: int) -> None:
    assert "400" in _raw_request(port, b"-1")


@pytest.mark.unit
def test_timed_out_approved_tool_is_not_retried_to_avoid_duplicates() -> None:
    attempts = {"n": 0}

    def slow_then_ok(_args: dict) -> dict:
        attempts["n"] += 1
        time.sleep(0.3)
        return {"incidentId": "INC-1", "status": "created"}

    tool = stub_tool(
        "create_incident", slow_then_ok,
        requires_approval=True,
        input_schema={"type": "object", "required": [], "properties": {}, "additionalProperties": False},
        output_schema={"type": "object"},
    )
    config = with_config(tool_timeout_s=0.05, max_tool_retries=3)
    llm = ScriptedLlm([tool_call("create_incident", {}), final_answer("done")])
    harness = build_harness(llm, [tool], config)
    paused = harness.start_run("raise an incident")

    harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "approve")
    time.sleep(0.4)

    assert attempts["n"] == 1


@pytest.mark.unit
def test_llm_programming_error_is_not_hidden_as_llm_unavailable() -> None:
    class Broken:
        def complete(self, _messages: list[dict[str, str]]) -> str:
            raise KeyError("bug in adapter")

    tools, _ = mock_tools_with_spy()
    harness = build_harness(Broken(), tools)

    with pytest.raises(KeyError):
        harness.start_run("anything")


@pytest.mark.unit
def test_run_store_evicts_finished_runs_and_refuses_when_all_active() -> None:
    tools, _ = mock_tools_with_spy()
    config = with_config(max_runs=2)
    llm = ScriptedLlm([final_answer("a"), final_answer("b"), final_answer("c"), final_answer("d")])
    harness = build_harness(llm, tools, config)

    first = harness.start_run("one")
    harness.start_run("two")
    harness.start_run("three")

    with pytest.raises(NotFoundError):
        harness.get_run(first["id"])
    assert harness.get_run(harness.start_run("four")["id"])["status"] == "completed"


@pytest.mark.unit
def test_run_store_refuses_new_run_when_every_run_is_still_active() -> None:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([tool_call("create_incident", {"title": "Payments outage", "description": "x", "severity": "high"})])
    harness = build_harness(llm, tools, with_config(max_runs=1))
    harness.start_run("raise an incident")  # pauses for approval, so it stays active

    with pytest.raises(CapacityError):
        harness.start_run("another objective")


@pytest.mark.unit
def test_capacity_error_maps_to_503() -> None:
    assert CapacityError("full").status == 503


@pytest.mark.unit
def test_snapshot_does_not_expose_system_prompt() -> None:
    tools, _ = mock_tools_with_spy()
    run = build_harness(ScriptedLlm([final_answer("ok")]), tools).start_run("hello")

    assert all(message["role"] != "system" for message in run["messages"])


@pytest.mark.unit
def test_openai_client_refuses_plain_http_to_remote_host() -> None:
    with pytest.raises(ValueError, match="https"):
        OpenAiLlm("key", "http://example.com/v1", "m", 5)


@pytest.mark.unit
def test_openai_client_allows_plain_http_for_localhost() -> None:
    OpenAiLlm("key", "http://localhost:8080/v1", "m", 5)


@pytest.mark.unit
def test_validator_does_not_accept_boolean_for_numeric_enum() -> None:
    errors = validate_against({"enum": [0, 1]}, True)

    assert errors


@pytest.mark.unit
def test_validator_still_accepts_integer_for_numeric_enum() -> None:
    assert validate_against({"enum": [0, 1]}, 1) == []


@pytest.mark.unit
def test_config_reads_capacity_and_worker_limits() -> None:
    config = load_config({"MAX_RUNS": "5", "MAX_TOOL_WORKERS": "2"})

    assert config.max_runs == 5
    assert config.max_tool_workers == 2


@pytest.mark.unit
def test_tool_exception_during_approved_execution_is_observed_not_raised() -> None:
    def broken(_args: dict) -> dict:
        raise RuntimeError("backend exploded")

    tool = stub_tool(
        "create_incident", broken, requires_approval=True,
        input_schema={"type": "object", "required": [], "properties": {}, "additionalProperties": False},
    )
    llm = ScriptedLlm([tool_call("create_incident", {}), final_answer("reported")])
    harness = build_harness(llm, [tool])
    paused = harness.start_run("raise an incident")

    run = harness.decide_approval(paused["id"], paused["pendingApproval"]["id"], "approve")

    assert run["status"] == "completed"
