"""The agent harness: runs the LLM <-> tool loop, enforces limits, and holds approvals.

The LLM proposes actions; the harness decides what actually runs.

Concurrency: each run has its own lock, so a slow run does not block other runs. The registry
lock protects the run table only. Reads (get_run) do not wait for a running loop.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from harness.config import Config
from harness.errors import CapacityError, ConflictError, NotFoundError, ValidationError
from harness.llm import LlmUnavailableError
from harness.protocol import MalformedResponseError, build_system_prompt, parse_decision
from harness.tool_runner import RunOptions, run_tool
from harness.tools.spec import ToolSpec
from harness.tracer import Tracer
from harness.validate import validate_against

FINISHED_STATUSES = ("completed", "failed")


class LlmClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


@dataclass
class Approval:
    id: str
    tool: str
    input: dict[str, Any]
    status: str = "pending"  # pending | approved | rejected
    requested_at: str = ""
    decided_at: str | None = None


@dataclass
class Run:
    id: str
    objective: str
    status: str = "running"  # running | awaiting_approval | completed | failed
    step: int = 0
    elapsed_ms: float = 0.0
    answer: str | None = None
    failure_reason: str | None = None
    approvals: list[Approval] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    finished_at: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentHarness:
    def __init__(
        self,
        llm: LlmClient,
        tools: Sequence[ToolSpec],
        config: Config,
        tracer: Tracer | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._llm = llm
        self._tools = {tool.name: tool for tool in tools}
        self._config = config
        self._tracer = tracer or Tracer(config.trace_dir)
        self._sleep = sleep
        self._runs: dict[str, Run] = {}
        self._registry_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=config.max_tool_workers, thread_name_prefix="tool")
        self._system_prompt = build_system_prompt(self._tools)

    # ----- public API -------------------------------------------------

    def start_run(self, objective: str) -> dict[str, Any]:
        run = Run(
            id=f"run_{uuid.uuid4()}",
            objective=objective,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": objective},
            ],
            created_at=_now(),
        )
        with self._registry_lock:
            self._make_room()
            self._runs[run.id] = run
        with run.lock:
            self._tracer.record(run, "run_started", 0, {"objective": objective})
            self._drive(run)
            return snapshot(run)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return snapshot(self._require_run(run_id))

    def decide_approval(self, run_id: str, approval_id: str, decision: str) -> dict[str, Any]:
        if decision not in ("approve", "reject"):
            raise ValidationError('decision must be "approve" or "reject"')
        run = self._require_run(run_id)
        with run.lock:
            approval = self._find_pending_approval(run, approval_id)
            approval.status = "approved" if decision == "approve" else "rejected"
            approval.decided_at = _now()
            run.status = "running"
            self._tracer.record(run, "approval_decided", run.step, {"approvalId": approval_id, "decision": approval.status})

            if approval.status == "approved":
                observation = self._execute_approved(run, approval)
            else:
                observation = {"ok": False, "error": {"code": "APPROVAL_REJECTED", "message": "A human rejected this action", "retryable": False}}
            self._add_observation(run, approval.tool, observation)

            self._drive(run)
            return snapshot(run)

    # ----- run table --------------------------------------------------

    def _make_room(self) -> None:
        """Evict the oldest finished run when the table is full. Refuse if every run is still active."""
        if len(self._runs) < self._config.max_runs:
            return
        for run_id, run in list(self._runs.items()):
            if run.status in FINISHED_STATUSES:
                del self._runs[run_id]
                return
        raise CapacityError("Too many active runs; try again later")

    def _require_run(self, run_id: str) -> Run:
        with self._registry_lock:
            run = self._runs.get(run_id)
        if run is None:
            raise NotFoundError(f"Run {run_id} not found")
        return run

    @staticmethod
    def _find_pending_approval(run: Run, approval_id: str) -> Approval:
        approval = next((a for a in run.approvals if a.id == approval_id), None)
        if approval is None:
            raise NotFoundError(f"Approval {approval_id} not found")
        if run.status != "awaiting_approval" or approval.status != "pending":
            raise ConflictError(f"Approval {approval_id} is not pending")
        return approval

    # ----- loop -------------------------------------------------------

    def _run_options(self, run: Run, tool: ToolSpec) -> RunOptions:
        # Tools that change external state are never retried: a timed-out call may still
        # complete in the background, and a retry would then duplicate the action.
        retries = 0 if tool.requires_approval else self._config.max_tool_retries
        return RunOptions(
            tool_timeout_s=self._config.tool_timeout_s,
            max_retries=retries,
            retry_base_delay_s=self._config.retry_base_delay_s,
            sleep=self._sleep,
            executor=self._executor,
            on_retry=lambda attempt, error: self._tracer.record(
                run, "tool_retry", run.step, {"attempt": attempt, "error": error}
            ),
        )

    def _drive(self, run: Run) -> None:
        """Run steps until the run completes, fails, or waits for approval."""
        slice_start = time.monotonic()
        try:
            while run.status == "running":
                reason = self._limit_reason(run, slice_start)
                if reason:
                    self._finish(run, "failed", reason)
                    return
                run.step += 1
                decision = self._request_decision(run)
                if decision is None:
                    return
                if decision["type"] == "final":
                    self._finish(run, "completed", None, decision["answer"])
                    return
                self._handle_tool_call(run, decision)
        finally:
            run.elapsed_ms += (time.monotonic() - slice_start) * 1000

    def _limit_reason(self, run: Run, slice_start: float) -> str | None:
        if run.step >= self._config.max_steps:
            return "max_steps_exceeded"
        active_ms = run.elapsed_ms + (time.monotonic() - slice_start) * 1000
        if active_ms >= self._config.run_timeout_ms:
            return "timeout"
        return None

    def _request_decision(self, run: Run) -> dict[str, Any] | None:
        """Return a parsed decision, or None after the run was finished or retried-out."""
        for attempt in range(1, self._config.max_llm_attempts + 1):
            raw = self._call_llm(run, attempt)
            if raw is None:
                if run.status != "running":
                    return None
                continue
            try:
                return parse_decision(raw)
            except MalformedResponseError as error:
                self._tracer.record(run, "llm_malformed", run.step, {"reason": error.reason, "attempt": attempt})
                run.messages.append({
                    "role": "user",
                    "content": f"Your reply was invalid: {error.reason}. Reply with exactly one JSON object as specified.",
                })
        self._finish(run, "failed", "malformed_llm_response")
        return None

    def _call_llm(self, run: Run, attempt: int) -> str | None:
        """Return the raw reply, or None when the call failed (run is finished or will be retried).

        Only LlmUnavailableError is treated as a provider failure. Any other exception is a bug:
        the run is marked failed, and the exception is re-raised so it is not hidden.
        """
        self._tracer.record(run, "llm_request", run.step, {"attempt": attempt, "messageCount": len(run.messages)})
        try:
            raw = self._llm.complete(list(run.messages))
        except LlmUnavailableError as error:
            self._tracer.record(run, "llm_error", run.step, {"message": str(error), "retryable": error.retryable, "attempt": attempt})
            if error.retryable and attempt < self._config.max_llm_attempts:
                self._sleep(self._config.retry_base_delay_s * 2 ** (attempt - 1))
                return None
            self._finish(run, "failed", "llm_unavailable")
            return None
        except Exception:
            self._finish(run, "failed", "internal_error")
            raise
        self._tracer.record(run, "llm_response", run.step, {"raw": raw})
        return raw

    def _handle_tool_call(self, run: Run, decision: dict[str, Any]) -> None:
        tool = self._tools.get(decision["tool"])
        if tool is None:
            self._tracer.record(run, "tool_rejected", run.step, {"tool": decision["tool"], "reason": "unknown_tool"})
            self._add_observation(run, decision["tool"], {
                "ok": False,
                "error": {"code": "UNKNOWN_TOOL", "message": f"Tool {decision['tool']} does not exist", "retryable": False},
            })
            return
        self._tracer.record(run, "tool_call", run.step, {"tool": tool.name, "input": decision["input"]})

        if tool.requires_approval:
            self._request_approval(run, tool, decision["input"])
            return
        result = run_tool(tool, decision["input"], self._run_options(run, tool))
        self._record_tool_result(run, tool.name, result)
        self._add_observation(run, tool.name, _outcome(result))

    def _execute_approved(self, run: Run, approval: Approval) -> dict[str, Any]:
        tool = self._tools[approval.tool]
        result = run_tool(tool, approval.input, self._run_options(run, tool))
        self._record_tool_result(run, approval.tool, result)
        return _outcome(result)

    def _request_approval(self, run: Run, tool: ToolSpec, args: dict[str, Any]) -> None:
        # Validate before asking a human, so nobody approves a malformed action.
        input_errors = validate_against(tool.input_schema, args, "input")
        if input_errors:
            self._add_observation(run, tool.name, {
                "ok": False,
                "error": {"code": "INVALID_INPUT", "message": "; ".join(input_errors), "retryable": False},
            })
            return
        approval = Approval(
            id=f"apr_{len(run.approvals) + 1}",
            tool=tool.name,
            input=copy.deepcopy(args),
            requested_at=_now(),
        )
        run.approvals.append(approval)
        run.status = "awaiting_approval"
        self._tracer.record(run, "approval_requested", run.step, {"approvalId": approval.id, "tool": tool.name, "input": args})

    def _record_tool_result(self, run: Run, tool_name: str, result: dict[str, Any]) -> None:
        self._tracer.record(run, "tool_result", run.step, {"tool": tool_name, "attempts": result["attempts"], **_outcome(result)})

    @staticmethod
    def _add_observation(run: Run, tool_name: str, payload: dict[str, Any]) -> None:
        run.messages.append({"role": "tool", "content": json.dumps({"tool": tool_name, **payload})})

    def _finish(self, run: Run, status: str, failure_reason: str | None, answer: str | None = None) -> None:
        run.status = status
        run.failure_reason = failure_reason
        run.answer = answer
        run.finished_at = _now()
        self._tracer.record(run, "run_finished", run.step, {"status": status, "failureReason": failure_reason})


def _outcome(result: dict[str, Any]) -> dict[str, Any]:
    if result["ok"]:
        return {"ok": True, "data": result["data"]}
    return {"ok": False, "error": result["error"]}


def snapshot(run: Run) -> dict[str, Any]:
    """Plain, JSON-safe copy of a run for API responses. The system prompt is not included."""
    pending = next((a for a in run.approvals if a.status == "pending"), None)
    return {
        "id": run.id,
        "objective": run.objective,
        "status": run.status,
        "step": run.step,
        "answer": run.answer,
        "failureReason": run.failure_reason,
        "pendingApproval": _approval_dict(pending) if run.status == "awaiting_approval" and pending else None,
        "approvals": [_approval_dict(a) for a in run.approvals],
        "messages": [copy.deepcopy(m) for m in run.messages if m["role"] != "system"],
        "trace": copy.deepcopy(run.trace),
        "createdAt": run.created_at,
        "finishedAt": run.finished_at,
    }


def _approval_dict(approval: Approval) -> dict[str, Any]:
    return {
        "id": approval.id,
        "tool": approval.tool,
        "input": copy.deepcopy(approval.input),
        "status": approval.status,
        "requestedAt": approval.requested_at,
        "decidedAt": approval.decided_at,
    }
