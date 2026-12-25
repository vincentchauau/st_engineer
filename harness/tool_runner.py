"""Runs one tool call: validates input, enforces a timeout, validates output, retries transient failures.

Tools run on a shared, bounded thread pool. A timed-out tool cannot be killed in Python, so it keeps
its worker until it returns. The bounded pool caps how many such threads can pile up.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any

from harness.tools.spec import ToolError, ToolSpec
from harness.validate import validate_against


@dataclass(frozen=True)
class RunOptions:
    tool_timeout_s: float
    max_retries: int
    retry_base_delay_s: float
    sleep: Callable[[float], None]
    executor: Executor
    on_retry: Callable[[int, dict[str, Any]], None] | None = None


def describe_error(error: BaseException) -> dict[str, Any]:
    if isinstance(error, ToolError):
        return {"code": error.code, "message": error.message, "retryable": error.retryable}
    return {
        "code": "TOOL_FAILED",
        "message": str(error),
        "retryable": bool(getattr(error, "retryable", False)),
    }


def _call_with_timeout(fn: Callable[[dict[str, Any]], Any], args: dict[str, Any],
                       options: RunOptions) -> Any:
    future = options.executor.submit(fn, args)
    try:
        return future.result(timeout=options.tool_timeout_s)
    except FutureTimeout as exc:
        future.cancel()  # no effect if already running; we stop waiting for it
        raise ToolError("TIMEOUT", f"Tool did not finish within {options.tool_timeout_s} s", retryable=True) from exc


def _failure(code: str, message: str, attempts: int) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message, "retryable": False}, "attempts": attempts}


def run_tool(tool: ToolSpec, args: dict[str, Any], options: RunOptions) -> dict[str, Any]:
    """Return {ok, data | error, attempts}. Never raises for tool failures."""
    input_errors = validate_against(tool.input_schema, args, "input")
    if input_errors:
        return _failure("INVALID_INPUT", "; ".join(input_errors), attempts=0)

    attempt = 0
    while True:
        attempt += 1
        try:
            data = _call_with_timeout(tool.execute, args, options)
        except Exception as error:  # tool code is untrusted; any failure becomes an observation
            described = describe_error(error)
            if described["retryable"] and attempt <= options.max_retries:
                if options.on_retry:
                    options.on_retry(attempt, described)
                options.sleep(options.retry_base_delay_s * 2 ** (attempt - 1))
                continue
            return {"ok": False, "error": described, "attempts": attempt}

        output_errors = validate_against(tool.output_schema, data, "output")
        if output_errors:
            return _failure("INVALID_OUTPUT", "; ".join(output_errors), attempts=attempt)
        return {"ok": True, "data": data, "attempts": attempt}
