"""Runs the Postman collection's requests in order against a live harness server.

This is not Postman itself. It reads the collection file, substitutes variables the same way
Postman does, and replays the "test" scripts that store runId/approvalId, so the collection
stays in sync with the API.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from harness.app import create_app
from harness.server import create_server

COLLECTION = Path(__file__).resolve().parent.parent / "postman" / "st_engineer.postman_collection.json"

# Expected HTTP status per request name, in collection order.
EXPECTED_STATUS = {
    "Health": 200,
    "Create run (search only)": 201,
    "Create run (requires approval)": 201,
    "Get run": 200,
    "Approve create_incident": 200,
    "Reject create_incident": 409,  # already decided by the approve request above
    "Invalid objective (expect 400)": 400,
}


def _send(base: str, method: str, url: str, body: str | None) -> tuple[int, dict[str, Any]]:
    data = body.encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _substitute(text: str, variables: dict[str, str]) -> str:
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _store_ids(name: str, body: dict[str, Any], variables: dict[str, str]) -> None:
    """Replays the collection's test scripts that save runId and approvalId."""
    if name == "Create run (requires approval)":
        variables["runId"] = body["data"]["id"]
        pending = body["data"].get("pendingApproval")
        variables["approvalId"] = pending["id"] if pending else ""


@pytest.fixture()
def server_base() -> str:
    app = create_app(env={})
    server = create_server(app.harness)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.unit
def test_collection_is_valid_json_with_expected_requests() -> None:
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))

    names = [item["name"] for item in collection["item"]]

    assert names == list(EXPECTED_STATUS)


@pytest.mark.unit
def test_collection_requests_return_expected_statuses_against_live_server(server_base: str) -> None:
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))
    variables = {"baseUrl": server_base, "runId": "", "approvalId": ""}
    observed: dict[str, int] = {}

    for item in collection["item"]:
        request = item["request"]
        url = _substitute(request["url"], variables)
        raw = request.get("body", {}).get("raw")
        body = _substitute(raw, variables) if raw is not None else None
        status, payload = _send(server_base, request["method"], url, body)
        observed[item["name"]] = status
        _store_ids(item["name"], payload, variables)

    assert observed == EXPECTED_STATUS
