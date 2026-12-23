"""Deterministic stand-in for an LLM, so the harness runs end to end without an API key.

It plans from the objective and the tool observations recorded so far.
"""

from __future__ import annotations

import json
import re
from typing import Any

Message = dict[str, str]


class MockLlm:
    def complete(self, messages: list[Message]) -> str:
        objective = next((m["content"] for m in messages if m["role"] == "user"), "")
        observations = [_parse_observation(m["content"]) for m in messages if m["role"] == "tool"]
        return json.dumps(_plan(objective, observations))


def _parse_observation(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"tool": "unknown", "ok": False}


def _plan(objective: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    text = objective.lower()
    used = {o.get("tool") for o in observations}
    service = re.search(r"status of ([\w-]+)", text)

    if service and "get_service_status" not in used:
        return _call("get_service_status", {"service_name": service.group(1)})
    if "incident" in text and "search_knowledge_base" not in used:
        return _call("search_knowledge_base", {"query": objective[:500]})
    if "incident" in text and "create_incident" not in used:
        severity = "critical" if re.search(r"outage|critical", text) else "medium"
        return _call("create_incident", {
            "title": f"Ops incident: {objective}"[:120],
            "description": (_summarize(observations) or objective)[:2000],
            "severity": severity,
        })
    if not used:
        return _call("search_knowledge_base", {"query": objective[:500]})
    return {"type": "final", "answer": _summarize(observations) or "No information found."}


def _call(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_call", "tool": tool, "input": args}


def _summarize(observations: list[dict[str, Any]]) -> str:
    lines = []
    for obs in observations:
        if obs.get("ok"):
            lines.append(f"{obs.get('tool')}: {json.dumps(obs.get('data'))}")
        else:
            error = obs.get("error") or {}
            lines.append(f"{obs.get('tool')} failed: {error.get('message') or error.get('code') or 'unknown error'}")
    return "\n".join(lines)
