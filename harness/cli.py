"""Command-line entry: run an objective and approve or reject each pending action interactively.

Usage:  python -m harness.cli "Raise a critical incident: payments outage"
"""

from __future__ import annotations

import sys
from typing import Any, TextIO

from harness.agent import AgentHarness
from harness.app import create_app


def run_interactively(harness: AgentHarness, objective: str, input_fn: Any, out: TextIO) -> dict[str, Any]:
    run = harness.start_run(objective)
    while run["status"] == "awaiting_approval":
        pending = run["pendingApproval"]
        out.write(f"\nApproval needed: {pending['tool']}\n")
        out.write(f"{pending['input']}\n")
        answer = input_fn("Approve? [y/N] ").strip().lower()
        decision = "approve" if answer in ("y", "yes") else "reject"
        run = harness.decide_approval(run["id"], pending["id"], decision)
    return run


def print_result(run: dict[str, Any], out: TextIO) -> None:
    reason = f" ({run['failureReason']})" if run["failureReason"] else ""
    out.write(f"\nRun {run['id']}: {run['status']}{reason}\n")
    out.write(f"{run['answer'] or ''}\n")
    out.write(f"Steps: {run['step']}, trace events: {len(run['trace'])}\n")


def main(argv: list[str], input_fn: Any = input, out: TextIO = sys.stdout) -> int:
    objective = " ".join(argv).strip()
    if not objective:
        out.write('Usage: python -m harness.cli "<objective>"\n')
        return 1
    app = create_app()
    run = run_interactively(app.harness, objective, input_fn, out)
    print_result(run, out)
    return 0 if run["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
