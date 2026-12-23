"""The LLM reply contract.

The model must answer with exactly one JSON object:
    {"type": "tool_call", "tool": "<name>", "input": {...}}
    {"type": "final", "answer": "<text>"}
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from harness.tools.spec import ToolSpec

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class MalformedResponseError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(f"Malformed LLM response: {reason}")
        self.reason = reason


def parse_decision(raw: Any) -> dict[str, Any]:
    """Parse raw LLM text into a decision dict. Raises MalformedResponseError."""
    if not isinstance(raw, str):
        raise MalformedResponseError("response is not text")
    text = _FENCE.sub("", raw.strip()).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedResponseError("not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise MalformedResponseError("expected a JSON object")
    if parsed.get("type") == "final":
        answer = parsed.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise MalformedResponseError("final answer must be a non-empty string")
        return {"type": "final", "answer": answer}
    if parsed.get("type") == "tool_call":
        tool = parsed.get("tool")
        if not isinstance(tool, str) or not tool:
            raise MalformedResponseError("tool_call needs a tool name")
        tool_input = parsed.get("input")
        if not isinstance(tool_input, dict):
            raise MalformedResponseError("tool_call needs an input object")
        return {"type": "tool_call", "tool": tool, "input": tool_input}
    raise MalformedResponseError('type must be "tool_call" or "final"')


def build_system_prompt(tools: Mapping[str, ToolSpec]) -> str:
    tool_lines = [
        f"- {tool.name}: {tool.description} Input schema: {json.dumps(tool.input_schema)}"
        for tool in tools.values()
    ]
    return "\n".join([
        "You are an operations assistant. Achieve the user objective using the tools below.",
        "Reply with exactly one JSON object and nothing else:",
        '{"type":"tool_call","tool":"<tool name>","input":{...}} to call a tool, or',
        '{"type":"final","answer":"<answer for the user>"} when finished.',
        "Tools:",
        *tool_lines,
    ])
