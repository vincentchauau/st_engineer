"""Execution trace recorder: keeps events on the run and optionally appends JSONL to disk."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, trace_dir: str = "") -> None:
        self._trace_dir = Path(trace_dir) if trace_dir else None

    def record(self, run: Any, event_type: str, step: int, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append an event to run.trace and write it to <trace_dir>/<run id>.jsonl if configured."""
        event = {
            "seq": len(run.trace) + 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "step": step,
            "data": data or {},
        }
        run.trace.append(event)
        if self._trace_dir is not None:
            self._trace_dir.mkdir(parents=True, exist_ok=True)
            with (self._trace_dir / f"{run.id}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, default=str) + "\n")
        return event
