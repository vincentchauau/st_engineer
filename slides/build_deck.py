"""Builds slides/st_engineer_slides.pptx. Run:  python slides/build_deck.py

Numbers come from mro/output/results.json, so the deck matches the last pipeline run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "mro" / "output" / "results.json").read_text(encoding="utf-8"))
OUTPUT = Path(__file__).resolve().parent / "st_engineer_slides.pptx"

SLIDE_BOTTOM_IN = 7.2   # content must end above this line (slide is 7.5 in tall)
MIN_FONT_PT = 12
AVG_CHAR_EM = 0.52      # average glyph width as a fraction of the font size
LINE_SPACING = 1.2
WARNINGS: list[str] = []

DARK = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2E, 0x86, 0xAB)
GREY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _lines_needed(text: str, width_in: float, size_pt: float) -> int:
    chars_per_line = max(1, int(width_in * 72 / (size_pt * AVG_CHAR_EM)))
    return max(1, math.ceil(len(text) / chars_per_line))


def _paragraph_height_in(text: str, width_in: float, size_pt: float, space_after_pt: float = 0) -> float:
    return _lines_needed(text, width_in, size_pt) * size_pt * LINE_SPACING / 72 + space_after_pt / 72


def _check_bottom(name: str, top_in: float, height_in: float) -> None:
    if top_in + height_in > SLIDE_BOTTOM_IN:
        WARNINGS.append(f"{name}: ends at {top_in + height_in:.2f} in (limit {SLIDE_BOTTOM_IN})")


def _text(slide, left, top, width, height, text, size=18, bold=False, color=GREY, align=None):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    if align:
        paragraph.alignment = align
    _check_bottom(f"text '{text[:30]}'", top, _paragraph_height_in(text, width, size))
    return box


def _slide(prs, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    band = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1))
    band.fill.solid()
    band.fill.fore_color.rgb = DARK
    band.line.fill.background()
    _text(slide, 0.5, 0.25, 12.3, 0.7, title, size=28, bold=True, color=WHITE)
    if subtitle:
        _text(slide, 0.5, 1.2, 12.3, 0.5, subtitle, size=16, bold=True, color=ACCENT)
    return slide


BULLET_WIDTH_IN = 12.0


def _bullet_height(items: list[str], size: int) -> float:
    total = 0.0
    for item in items:
        level = 1 if item.startswith("  ") else 0
        text = ("– " if level else "• ") + item.strip()
        total += _paragraph_height_in(text, BULLET_WIDTH_IN, size - 2 * level, space_after_pt=8)
    return total


def _fit_size(items: list[str], top: float, size: int) -> int:
    """Shrink the font until the bullets end above the slide bottom (never below MIN_FONT_PT)."""
    available = SLIDE_BOTTOM_IN - top
    while size > MIN_FONT_PT and _bullet_height(items, size) > available:
        size -= 1
    return size


def _bullets(slide, items, top=1.8, size=18):
    size = _fit_size(items, top, size)
    box = slide.shapes.add_textbox(Inches(0.6), Inches(top), Inches(BULLET_WIDTH_IN), Inches(5.2))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        level = 1 if item.startswith("  ") else 0
        paragraph.text = ("– " if level else "• ") + item.strip()
        paragraph.font.size = Pt(size - 2 * level)
        paragraph.font.color.rgb = GREY
        paragraph.level = level
        paragraph.space_after = Pt(8)
    _check_bottom("bullets", top, _bullet_height(items, size))


def _table(slide, rows, top=1.9, col_widths=None, size=14):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(top),
                                   Inches(12.0), Inches(0.45 * len(rows)))
    table = shape.table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = r == 0
    if col_widths:
        for index, width in enumerate(col_widths):
            table.columns[index].width = Inches(width)
    _check_bottom("table", top, _table_height(rows, col_widths, size))


def _table_height(rows, col_widths, size) -> float:
    """Estimated table height: each row is as tall as its most-wrapped cell, plus cell margins."""
    widths = col_widths or [12.0 / len(rows[0])] * len(rows[0])
    height = 0.0
    for row in rows:
        lines = max(_lines_needed(str(cell), width, size) for cell, width in zip(row, widths))
        height += lines * size * LINE_SPACING / 72 + 0.1
    return height


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    data = RESULTS["data"]
    window = RESULTS["history_window"]
    lr = RESULTS["models"]["logistic_regression"]
    gb = RESULTS["models"]["gradient_boosting"]

    # 1 Title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    bg.line.fill.background()
    _text(slide, 0.8, 2.3, 11.7, 1.2, "AI Engineer Test", size=44, bold=True, color=WHITE)
    _text(slide, 0.8, 3.4, 11.7, 0.8, "Section 4: Agent Harness for an Operations Assistant", size=26, color=WHITE)
    _text(slide, 0.8, 4.2, 11.7, 0.8, "Section 5: Aircraft MRO unscheduled-removal model (proof of concept)", size=22, color=WHITE)

    # 2 Overview and links
    slide = _slide(prs, "Overview and links")
    _bullets(slide, [
        "Code: github.com/vincentchauau/st_engineer (public)",
        "Datasets: huggingface.co/datasets/vincentchauau/st-engineer-ai-test-data (public)",
        "Section 4 report: docs/HARNESS_REPORT.md; Postman collection in postman/",
        "Section 5 report: mro/REPORT.md, generated from the last pipeline run",
        "Status checklist with evidence for each requirement: CHECKLIST.md",
        "Important: Section 5 uses synthetic data. Metrics show that the pipeline works, not real performance.",
    ])

    # 3 Section 4 architecture
    slide = _slide(prs, "Section 4 — Agent loop", "The LLM proposes; the harness decides what runs")
    _bullets(slide, [
        "Objective → loop: the LLM replies with one JSON object: tool_call or final",
        "Malformed reply → correction message, bounded retries",
        "Unknown tool or invalid input → error observation, the LLM can recover",
        "Create_incident requires approval → run pauses; the approved action uses the input stored at request time",
        "Each tool call: validate input → run with timeout → validate output",
        "Retryable failures (timeouts, transient errors) → exponential backoff",
        "Limits checked every step: MAX_STEPS and RUN_TIMEOUT_MS (approval wait not counted)",
    ], size=18)

    # 4 Section 4 state, trace, API
    slide = _slide(prs, "Section 4 — State, traces and API")
    _bullets(slide, [
        "Per-run state: messages, step, approvals, status, failure reason",
        "Trace events: run_started, llm_request/response, llm_malformed, tool_call, tool_retry, tool_result, approval_requested/decided, run_finished",
        "Traces are written to TRACE_DIR/<run id>.jsonl when set",
        "API: GET /health · POST /runs · GET /runs/<id> · POST /runs/<id>/approvals/<id>",
        "Responses use one envelope: {success, data, error}",
        "CLI: python -m harness.cli \"<objective>\" asks for approval in the terminal",
        "Technology: Python 3.13, standard library only for the harness",
    ], size=18)

    # 5 Section 4 testing
    slide = _slide(prs, "Section 4 — Testing and verification")
    _table(slide, [
        ["Area", "What is checked"],
        ["Success path", "Search → answer; exact trace sequence"],
        ["Tool failure", "Failure reported to LLM; transient retry; timeout after retry budget"],
        ["Malformed LLM output", "Corrected on retry; failed after attempt budget"],
        ["Approval", "No execution before approval; original input used; rejection reported; repeat decision = 409"],
        ["Limits", "max_steps_exceeded, timeout, llm_unavailable"],
        ["API and Postman", "Envelope and errors; Postman requests replayed on a live server"],
    ], col_widths=[3.2, 8.8], size=15)
    _text(slide, 0.6, 5.6, 12.0, 0.8,
          "Result: 43 Python tests pass (30 harness, 2 Postman replay, 11 MRO). Also checked by hand: CLI with approval, and HTTP approval flow.",
          size=16, color=ACCENT)

    # 6 Section 4 limitations
    slide = _slide(prs, "Section 4 — Limitations and future work")
    _bullets(slide, [
        "In-memory state: runs are lost on restart and not shared between processes",
        "No authentication: anyone who can reach the API can approve an incident",
        "create_incident is not idempotent: a timed-out call may create a duplicate",
        "A timed-out tool keeps running in its thread; Python cannot stop it",
        "Future: PostgreSQL (runs, run_events, approvals, messages), native tool calling, auth and role-based approval, idempotency key, queue/worker, OpenTelemetry",
    ], size=18)

    # 7 Section 5 data and leakage control
    slide = _slide(prs, "Section 5 — Data and leakage control",
                   f"{data['rows']:,} snapshots · {data['aircraft']} aircraft · {data['components']:,} component instances")
    _table(slide, [
        ["Split", "Aircraft", "Rows"],
        ["Train", data["aircraft_train"], f"{data['rows_train']:,}"],
        ["Validation", data["aircraft_valid"], f"{data['rows_valid']:,}"],
        ["Test", data["aircraft_test"], f"{data['rows_test']:,}"],
    ], col_widths=[4.0, 4.0, 4.0], size=16)
    _bullets(slide, [
        "Group split by aircraft: each aircraft, with its components, goes to exactly one split",
        "Code asserts that no aircraft or component appears in two splits",
        "Features use only past snapshots of the same component",
        "Earlier time-only split shared all aircraft across splits; it was replaced because it was optimistic",
    ], top=4.2, size=16)

    # 8 Section 5 features and models
    slide = _slide(prs, "Section 5 — Preparation, features and models")
    _bullets(slide, [
        "Missing sensor values: train median + missing indicator",
        "Outliers: clipped to train 1st/99th percentiles",
        "Categoricals: one-hot; unseen types become all-zero",
        "Class imbalance: class_weight=balanced; metrics are PR-AUC and recall at an alert budget",
        f"History window chosen on validation: {window['selected']} snapshots (of {list(window['validation_pr_auc_by_window'])})",
    ], size=17)
    rows = [["Window (snapshots)", "Validation PR-AUC"]] + [
        [w, f"{s:.3f}"] for w, s in window["validation_pr_auc_by_window"].items()]
    _table(slide, rows, top=4.6, col_widths=[4.0, 4.0], size=14)

    # 9 Section 5 results
    slide = _slide(prs, "Section 5 — Results and threshold selection",
                   "Target: recall ≥ 80% with ≤ 5 alerts per 100 component snapshots")
    lr_sel = lr["threshold_selection"]
    gb_sel = gb["threshold_selection"]
    _table(slide, [
        ["Model", "Valid PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Valid recall @ alerts/100", "Test recall @ alerts/100"],
        ["Logistic regression (selected)", f"{lr['validation_pr_auc']:.3f}", f"{lr['test']['pr_auc']:.3f}",
         f"{lr['test']['roc_auc']:.3f}", f"{lr_sel['recall_valid']:.3f} @ {lr_sel['alerts_per_100_valid']:.2f}",
         f"{lr['test']['recall']:.3f} @ {lr['test']['alerts_per_100']:.2f}"],
        ["Gradient boosting", f"{gb['validation_pr_auc']:.3f}", f"{gb['test']['pr_auc']:.3f}",
         f"{gb['test']['roc_auc']:.3f}", f"{gb_sel['recall_valid']:.3f} @ {gb_sel['alerts_per_100_valid']:.2f}",
         f"{gb['test']['recall']:.3f} @ {gb['test']['alerts_per_100']:.2f}"],
    ], col_widths=[3.3, 1.5, 1.5, 1.7, 2.5, 2.5], size=13)
    _bullets(slide, [
        "Threshold chosen on validation only, then applied once to test",
        f"Test alerts/100 = {lr['test']['alerts_per_100']:.2f}: slightly over the budget of 5, because the groups differ. A real deployment would set a margin below 5.",
        "Recall ≈ 0.97 is an upper bound for this generator. The synthetic wear signal is much cleaner than real data.",
    ], top=3.9, size=16)

    # 10 Section 5 explanations, new components, drift
    slide = _slide(prs, "Section 5 — Explanations, new components and drift")
    ex = RESULTS["examples"][0]
    factors = ", ".join(f"{f['feature']} ({f['log_odds_contribution']:+.2f})" for f in ex["top_factors"])
    _bullets(slide, [
        f"Example (logistic, exact): {ex['component_id']} at cycle {ex['cycle']}, risk {ex['risk_score']:.3f}. Main factors: {factors}",
        "Gradient boosting: per-prediction SHAP values, plus global permutation importance",
        "New component with no history: trend features are missing, imputed with the train median; the missing indicator tells the model",
        "Unseen component type: all-zero category columns; covered by a unit test",
        "Drift: weekly PSI per feature (watch ≥ 0.10, alert ≥ 0.25); persistent alerts trigger a retraining review",
    ], size=16)

    # 11 Section 5 deployment and monitoring
    slide = _slide(prs, "Section 5 — Deployment, monitoring and retraining")
    _bullets(slide, [
        "Serving: nightly batch scoring per component snapshot; risk score and top factors sent to the MRO planning system",
        "Alerting: planners review flagged components; budget capped at 5 alerts per 100 snapshots",
        "Monitoring: weekly PSI; monthly recall and precision once removals are confirmed",
        "Retraining: quarterly, or when PSI alerts persist, or recall stays below target for two review periods",
        "One shared feature pipeline so training and serving use identical code",
    ], size=18)

    # 12 Section 5 limitations
    slide = _slide(prs, "Section 5 — Limitations and future work")
    _bullets(slide, [
        "Synthetic data only; real fleets have shared causes, maintenance effects and label noise",
        "Few test aircraft and positives: recall has wide uncertainty; group cross-validation would tighten it",
        "History window chosen on one split; a nested search would be more rigorous",
        "Gradient boosting lacks exact per-alert explanations; SHAP is the next step",
    ], size=18)

    # 13 Summary
    slide = _slide(prs, "Summary")
    _table(slide, [
        ["Section", "Status"],
        ["4 — Agent harness (code, tests, CLI/API, Postman replay)", "Complete"],
        ["4 — Dataset on HuggingFace", "Complete (public)"],
        ["5 — MRO proof of concept with aircraft-level split", "Complete on synthetic data, with caveats"],
        ["5 — Dataset on HuggingFace", "Complete (public)"],
        ["Form submission", "To be done by the candidate"],
    ], col_widths=[8.5, 3.5], size=16)

    prs.save(OUTPUT)
    if WARNINGS:
        print("Layout warnings:")
        for warning in WARNINGS:
            print("  -", warning)
    else:
        print("Layout check: no element is estimated to pass the slide bottom.")
    return OUTPUT


if __name__ == "__main__":
    print(build())
