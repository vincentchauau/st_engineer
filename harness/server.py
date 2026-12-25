"""HTTP API around the harness, built on http.server from the standard library.

Endpoints:
    GET  /health
    POST /runs                                 {"objective": "..."}
    GET  /runs/<id>
    POST /runs/<id>/approvals/<approval id>    {"decision": "approve" | "reject"}

Responses use the envelope {success, data, error}.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from harness.agent import AgentHarness
from harness.errors import CapacityError, HarnessError, ValidationError

MAX_BODY_BYTES = 64 * 1024
MAX_OBJECTIVE_LENGTH = 2000


class BodyError(Exception):
    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _ok(data: Any) -> dict[str, Any]:
    return {"success": True, "data": data, "error": None}


def _fail(code: str, message: str) -> dict[str, Any]:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def validate_objective(objective: Any) -> str:
    if not isinstance(objective, str) or not objective.strip():
        raise ValidationError("objective must be a non-empty string")
    if len(objective) > MAX_OBJECTIVE_LENGTH:
        raise ValidationError(f"objective must be at most {MAX_OBJECTIVE_LENGTH} characters")
    return objective.strip()


def make_handler(harness: AgentHarness) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to one harness. Concurrency control lives in the harness (per run)."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "st-engineer-harness/1.0"

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            try:
                status, body = self._route(method)
            except BodyError as error:
                status, body = error.status, _fail("BAD_REQUEST", error.message)
            except HarnessError as error:
                status, body = error.status, _fail(error.code, error.message)
            except CapacityError:
                status, body = HTTPStatus.SERVICE_UNAVAILABLE, _fail("CAPACITY", "Too many active runs")
            except Exception:  # never leak internals to the client
                status, body = HTTPStatus.INTERNAL_SERVER_ERROR, _fail("INTERNAL_ERROR", "Unexpected server error")
            self._send(status, body)

        def _route(self, method: str) -> tuple[int, dict[str, Any]]:
            parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
            if method == "GET" and parts == ["health"]:
                return HTTPStatus.OK, _ok({"status": "ok"})
            if method == "POST" and parts == ["runs"]:
                objective = validate_objective(self._read_json().get("objective"))
                return HTTPStatus.CREATED, _ok(harness.start_run(objective))
            if method == "GET" and len(parts) == 2 and parts[0] == "runs":
                return HTTPStatus.OK, _ok(harness.get_run(parts[1]))
            if method == "POST" and len(parts) == 4 and parts[0] == "runs" and parts[2] == "approvals":
                decision = self._read_json().get("decision")
                return HTTPStatus.OK, _ok(harness.decide_approval(parts[1], parts[3], decision))
            return HTTPStatus.NOT_FOUND, _fail("NOT_FOUND", "Route not found")

        def _read_json(self) -> dict[str, Any]:
            length = _content_length(self.headers.get("content-length"))
            if length > MAX_BODY_BYTES:
                raise BodyError("Request body too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            raw = self.rfile.read(length) if length else b""
            if not raw.strip():
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BodyError("Request body is not valid JSON") from exc
            if not isinstance(parsed, dict):
                raise BodyError("Request body must be a JSON object")
            return parsed

        def _send(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # silence default stderr access log
            return

    return Handler


def _content_length(raw: str | None) -> int:
    """Parse the Content-Length header. A missing header means an empty body."""
    if raw is None or raw.strip() == "":
        return 0
    try:
        length = int(raw)
    except ValueError as exc:
        raise BodyError("Content-Length must be an integer") from exc
    if length < 0:
        raise BodyError("Content-Length must not be negative")
    return length


def create_server(harness: AgentHarness, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(harness))
