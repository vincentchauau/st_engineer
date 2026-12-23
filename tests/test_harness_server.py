"""HTTP API tests: envelope, validation, approval flow over HTTP, and config errors."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

from harness.config import load_config
from harness.server import create_server
from tests.harness_helpers import ScriptedLlm, build_harness, final_answer, mock_tools_with_spy, tool_call


@pytest.fixture()
def base_url() -> Iterator[str]:
    tools, _ = mock_tools_with_spy()
    llm = ScriptedLlm([
        tool_call("create_incident", {"title": "Payments outage", "description": "Checkout failing", "severity": "critical"}),
        final_answer("Incident raised after approval."),
    ])
    server = create_server(build_harness(llm, tools))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _request(url: str, method: str = "GET", body: Any = None, raw: bytes | None = None) -> tuple[int, dict[str, Any]]:
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    request = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


@pytest.mark.unit
def test_health_returns_success_envelope(base_url: str) -> None:
    status, body = _request(f"{base_url}/health")

    assert status == 200
    assert body == {"success": True, "data": {"status": "ok"}, "error": None}


@pytest.mark.unit
def test_empty_objective_is_rejected_with_400_envelope(base_url: str) -> None:
    status, body = _request(f"{base_url}/runs", "POST", {"objective": "   "})

    assert status == 400
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.unit
def test_malformed_json_body_returns_bad_request(base_url: str) -> None:
    status, body = _request(f"{base_url}/runs", "POST", raw=b"{not json")

    assert status == 400
    assert body["error"]["code"] == "BAD_REQUEST"


@pytest.mark.unit
def test_approval_flow_over_http_pauses_then_completes(base_url: str) -> None:
    _, created = _request(f"{base_url}/runs", "POST", {"objective": "raise an incident for checkout"})
    run = created["data"]
    assert run["status"] == "awaiting_approval"

    status, decided = _request(
        f"{base_url}/runs/{run['id']}/approvals/{run['pendingApproval']['id']}", "POST", {"decision": "approve"}
    )
    _, fetched = _request(f"{base_url}/runs/{run['id']}")

    assert status == 200
    assert decided["data"]["status"] == "completed"
    assert fetched["data"]["answer"] == "Incident raised after approval."


@pytest.mark.unit
def test_unknown_run_returns_404(base_url: str) -> None:
    status, body = _request(f"{base_url}/runs/run_missing")

    assert status == 404
    assert body["error"]["code"] == "NOT_FOUND"


@pytest.mark.unit
def test_unknown_provider_is_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="Invalid LLM_PROVIDER"):
        load_config({"LLM_PROVIDER": "fancy"})
