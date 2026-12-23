"""Shared helpers for the harness tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from harness.agent import AgentHarness
from harness.config import Config, load_config
from harness.tools.mock_tools import create_mock_tools, load_mock_data
from harness.tools.spec import ToolSpec

FAST_CONFIG: Config = replace(
    load_config({}),
    max_steps=6,
    run_timeout_ms=2000,
    tool_timeout_s=0.2,
    max_tool_retries=2,
    max_llm_attempts=3,
    retry_base_delay_s=0.0,
)


def with_config(**overrides: Any) -> Config:
    return replace(FAST_CONFIG, **overrides)


class ScriptedLlm:
    """Replies come from a script. Items may be strings, callables(messages)->str, or exceptions to raise."""

    def __init__(self, script: list[Any]) -> None:
        self._queue = list(script)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(list(messages))
        if not self._queue:
            raise RuntimeError("scripted LLM ran out of replies")
        nxt = self._queue.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if callable(nxt):
            return nxt(messages)
        return nxt


def tool_call(tool: str, args: dict[str, Any]) -> str:
    return json.dumps({"type": "tool_call", "tool": tool, "input": args})


def final_answer(answer: str) -> str:
    return json.dumps({"type": "final", "answer": answer})


def mock_tools_with_spy() -> tuple[list[ToolSpec], list[dict[str, Any]]]:
    """Real mock tools; create_incident is wrapped so tests can count executions."""
    knowledge_base, services = load_mock_data()
    tools = create_mock_tools(knowledge_base, services)
    executions: list[dict[str, Any]] = []
    incident = next(t for t in tools if t.name == "create_incident")
    original: Callable[[dict[str, Any]], Any] = incident.execute

    def spied(args: dict[str, Any]) -> Any:
        executions.append(dict(args))
        return original(args)

    tools = [replace(t, execute=spied) if t is incident else t for t in tools]
    return tools, executions


def stub_tool(name: str, execute: Callable[[dict[str, Any]], Any], **overrides: Any) -> ToolSpec:
    base = {
        "name": name,
        "description": f"stub {name}",
        "input_schema": {"type": "object", "required": [], "properties": {}, "additionalProperties": False},
        "output_schema": {"type": "object"},
        "execute": execute,
        "requires_approval": False,
    }
    base.update(overrides)
    return ToolSpec(**base)


def build_harness(llm: Any, tools: list[ToolSpec], config: Config = FAST_CONFIG) -> AgentHarness:
    return AgentHarness(llm, tools, config, sleep=lambda _seconds: None)


def search_result(run: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (e["data"] for e in run["trace"] if e["type"] == "tool_result" and e["data"]["tool"] == "search_knowledge_base"),
        None,
    )
