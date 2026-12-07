"""Read evaluation reports (reports/*.json) defensively: whatever their shape, never raise."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPORT_FILES: dict[str, str] = {
    "split_eval.json": "Splitting",
    "classify_eval.json": "Classification",
    "extract_eval.json": "Extraction",
    "metrics.json": "Pipeline metrics",
}
MAX_BARS = 40


@dataclass
class Report:
    name: str
    title: str
    status: str  # "ok" | "missing" | "error"
    message: str | None = None
    numbers: dict[str, float] = field(default_factory=dict)  # flattened numeric leaves
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # lists of records


def numeric_leaves(data: Any, prefix: str = "") -> dict[str, float]:
    """Every int/float (not bool) inside nested dicts, keyed by its dotted path."""
    out: dict[str, float] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float):
                out[path] = float(value)
            elif isinstance(value, dict):
                out.update(numeric_leaves(value, path))
    return out


def record_tables(data: Any, prefix: str = "") -> dict[str, list[dict[str, Any]]]:
    """Every list of dicts inside nested dicts (or the top level), keyed by its dotted path."""
    out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
        out[prefix or "rows"] = data
    elif isinstance(data, dict):
        for key, value in data.items():
            out.update(record_tables(value, f"{prefix}.{key}" if prefix else str(key)))
    return out


def load_report(reports_dir: Path, name: str) -> Report:
    title = REPORT_FILES.get(name, name)
    path = reports_dir / name
    if not path.is_file():
        return Report(name, title, "missing", "Not generated yet.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return Report(name, title, "error", f"Could not read {name}: {exc}")
    report = Report(name, title, "ok", numbers=numeric_leaves(data), tables=record_tables(data))
    if not report.numbers and not report.tables:
        report.status, report.message = "error", f"{name} has no numbers to show."
    return report
