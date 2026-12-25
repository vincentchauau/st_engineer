"""Mock implementations of the three required operations tools."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any

from harness.tools.spec import ToolError, ToolSpec

SEVERITIES = ["low", "medium", "high", "critical"]
SERVICE_STATES = ["operational", "degraded", "outage"]


def load_mock_data() -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Load the bundled knowledge base and service status data."""
    data_dir = resources.files("harness") / "data"
    knowledge_base = json.loads((data_dir / "knowledge_base.json").read_text(encoding="utf-8"))
    services = json.loads((data_dir / "services.json").read_text(encoding="utf-8"))
    return knowledge_base, services


def _score(doc: Mapping[str, str], terms: Sequence[str]) -> int:
    haystack = f"{doc['title']} {doc['content']}".lower()
    return sum(1 for term in terms if term in haystack)


def _search_tool(knowledge_base: Sequence[Mapping[str, str]]) -> ToolSpec:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        terms = args["query"].lower().split()
        scored = [(doc, _score(doc, terms)) for doc in knowledge_base]
        ranked = sorted((pair for pair in scored if pair[1] > 0), key=lambda pair: pair[1], reverse=True)
        return {
            "results": [
                {"id": doc["id"], "title": doc["title"], "snippet": doc["content"][:160]}
                for doc, _ in ranked[:3]
            ]
        }

    return ToolSpec(
        name="search_knowledge_base",
        description="Search internal documentation. Input: {query}.",
        input_schema={
            "type": "object",
            "required": ["query"],
            "additionalProperties": False,
            "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}},
        },
        output_schema={
            "type": "object",
            "required": ["results"],
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "title", "snippet"],
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "snippet": {"type": "string"},
                        },
                    },
                }
            },
        },
        execute=execute,
    )


def _status_tool(services: Mapping[str, Mapping[str, str]]) -> ToolSpec:
    service_names = list(services)

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        name = args["service_name"]
        if name not in services:
            raise ToolError("NOT_FOUND", f"Unknown service: {name}")
        return {"service": name, **services[name]}

    return ToolSpec(
        name="get_service_status",
        description=f"Get the current status of a service. service_name must be one of: {', '.join(service_names)}.",
        input_schema={
            "type": "object",
            "required": ["service_name"],
            "additionalProperties": False,
            "properties": {"service_name": {"type": "string", "enum": service_names}},
        },
        output_schema={
            "type": "object",
            "required": ["service", "status", "updatedAt"],
            "properties": {
                "service": {"type": "string"},
                "status": {"type": "string", "enum": SERVICE_STATES},
                "updatedAt": {"type": "string"},
            },
        },
        execute=execute,
    )


def _incident_tool(store: list[dict[str, Any]]) -> ToolSpec:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        incident_id = f"INC-{len(store) + 1:04d}"
        store.append({"incidentId": incident_id, **args})
        return {"incidentId": incident_id, "status": "created"}

    return ToolSpec(
        name="create_incident",
        description="Create an incident in the external incident system. Requires human approval. Input: {title, description, severity}.",
        input_schema={
            "type": "object",
            "required": ["title", "description", "severity"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 5, "maxLength": 120},
                "description": {"type": "string", "minLength": 1, "maxLength": 2000},
                "severity": {"type": "string", "enum": SEVERITIES},
            },
        },
        output_schema={
            "type": "object",
            "required": ["incidentId", "status"],
            "properties": {
                "incidentId": {"type": "string"},
                "status": {"type": "string", "enum": ["created"]},
            },
        },
        execute=execute,
        requires_approval=True,
    )


def create_mock_tools(
    knowledge_base: Sequence[Mapping[str, str]],
    services: Mapping[str, Mapping[str, str]],
    incident_store: list[dict[str, Any]] | None = None,
) -> list[ToolSpec]:
    """Build the three tools. `incident_store` collects created incidents (for inspection in tests)."""
    store = incident_store if incident_store is not None else []
    return [_search_tool(knowledge_base), _status_tool(services), _incident_tool(store)]
