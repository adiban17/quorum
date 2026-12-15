"""results-summary: one Markdown page (docs/results.md) from the evaluation reports and the pipeline database.

Reads whichever of the six report files exist under project_root/reports (a missing one is shown as "not run",
an unreadable or unexpected one as such), opens the database read-only for the pipeline run counts, and copies
the known-limitation bullets from docs/decisions.md. It never runs an evaluation or writes to the database.
Kept out of cli.py like cli_extract; handlers log through the "quorum.cli" logger.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Assignment, Attachment, FieldCheck, Packet, Reconciliation
from quorum.db.status import FieldCheckStatus, FilingStatus, PacketStatus, Queue
from quorum.fileio import write_atomic

logger = logging.getLogger("quorum.cli")

EXIT_OK = 0

# key -> (file name, command that writes it)
REPORTS: dict[str, tuple[str, str]] = {
    "split_ablation": ("split_ablation.json", "train-splitter"),
    "split_eval": ("split_eval.json", "eval-split"),
    "classify_cv": ("classify_cv.json", "train-classifier"),
    "classify_eval": ("classify_eval.json", "eval-classify"),
    "extract_eval_train": ("extract_eval_train.json", "eval-extract --split train"),
    "extract_eval": ("extract_eval.json", "eval-extract --split test"),
}

SPLIT_METHODS = ("rules", "pairwise", "hybrid", "llm")
SPLIT_KINDS = ("full", "bundle", "single")
NUMERIC_FIELDS = (
    "revenue",
    "net_income",
    "eps_diluted",
    "total_assets",
    "cash_and_equivalents",
    "operating_cash_flow",
)
COVER_FIELDS = ("company_name", "form_type", "period_end")
LIMITATION_MARKERS = ("known limit", "not fixed")
NOT_RUN = "not run"


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Report:
    """One report file: data when it loaded, else a note ("not run", "unreadable: ...")."""

    key: str
    path: Path
    data: dict[str, Any] | None
    note: str | None = None


def load_report(key: str, reports_dir: Path) -> Report:
    name, _command = REPORTS[key]
    path = reports_dir / name
    if not path.is_file():
        return Report(key, path, None, NOT_RUN)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return Report(key, path, None, f"unreadable: {type(exc).__name__}: {exc}")
    if not isinstance(data, dict):
        return Report(key, path, None, "unreadable: not a JSON object")
    return Report(key, path, data)


def load_reports(reports_dir: Path) -> dict[str, Report]:
    return {key: load_report(key, reports_dir) for key in REPORTS}


@dataclass
class PipelineCounts:
    """What the database says about the pipeline run. note is set (and the rest empty) when it could not be read."""

    db_label: str
    note: str | None = None
    packets: dict[str, int] = field(default_factory=dict)
    failed: list[dict[str, Any]] = field(default_factory=list)
    filing_status: dict[str, int] = field(default_factory=dict)
    field_checks: dict[str, int] = field(default_factory=dict)
    assignments: list[dict[str, Any]] = field(default_factory=list)


def _readonly_engine(path: Path) -> Engine:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return create_engine("sqlite://", creator=lambda: sqlite3.connect(uri, uri=True))


def _counts(session: Session, column: Any, members: Iterable[Any]) -> dict[str, int]:
    """Row counts by an enum column, every member listed (0 when absent), in enum order."""
    found = {_value(value): n for value, n in session.execute(select(column, func.count()).group_by(column))}
    return {member.value: int(found.get(member.value, 0)) for member in members}


def _value(member: Any) -> Any:
    return getattr(member, "value", member)


def read_pipeline_counts(
    db_path: Path, db_label: str, analyst_names: dict[str, str] | None = None
) -> PipelineCounts:
    """Counts from the database at db_path, opened read-only (a missing file is never created)."""
    counts = PipelineCounts(db_label=db_label)
    if not db_path.is_file():
        counts.note = "database not found"
        return counts
    names = analyst_names or {}
    engine = _readonly_engine(db_path)
    try:
        with Session(engine) as session:
            counts.packets = _counts(session, Packet.status, PacketStatus)
            failed = session.execute(
                select(Packet.id, Packet.current_stage, Packet.error, Attachment.filename)
                .join(Attachment, Packet.attachment_id == Attachment.id)
                .where(Packet.status == PacketStatus.FAILED)
                .order_by(Packet.id)
            )
            counts.failed = [
                {"packet_id": pid, "stage": stage, "error": error, "attachment": filename}
                for pid, stage, error, filename in failed
            ]
            counts.filing_status = _counts(session, Reconciliation.filing_status, FilingStatus)
            counts.field_checks = _counts(session, FieldCheck.status, FieldCheckStatus)
            rows = session.execute(
                select(
                    Assignment.analyst_id, Assignment.queue, Assignment.decision.is_(None), func.count()
                ).group_by(Assignment.analyst_id, Assignment.queue, Assignment.decision.is_(None))
            )
            tally: dict[tuple[str, str], list[int]] = {}
            for analyst_id, queue, undecided, n in rows:
                entry = tally.setdefault((analyst_id, _value(queue)), [0, 0])
                entry[0] += int(n)
                if undecided:
                    entry[1] += int(n)
            counts.assignments = [
                {
                    "analyst_id": analyst_id,
                    "analyst": names.get(analyst_id, analyst_id),
                    "queue": queue,
                    "assignments": total,
                    "open": open_,
                }
                for (analyst_id, queue), (total, open_) in sorted(tally.items())
            ]
    except (SQLAlchemyError, sqlite3.Error) as exc:
        return PipelineCounts(db_label=db_label, note=f"database unreadable: {type(exc).__name__}: {exc}")
    finally:
        engine.dispose()
    return counts


def _analyst_names(path: Path) -> dict[str, str]:
    """id -> name from analysts.csv; empty when the file is missing or unreadable (ids are shown instead)."""
    from quorum.route.assign import load_analysts

    try:
        return {person.id: person.name for person in load_analysts(path)}
    except Exception as exc:  # noqa: BLE001 - names are cosmetic; the summary still lists analyst ids
        logger.warning("results-summary: analyst names unavailable (%s): %s", path, exc)
        return {}


def _bullets(lines: Sequence[str]) -> list[str]:
    """Top-level "- " bullets with their indented continuation lines joined by single spaces."""
    bullets: list[list[str]] = []
    open_bullet = False
    for line in lines:
        if line.startswith("- "):
            bullets.append([line[2:].strip()])
            open_bullet = True
        elif open_bullet and line.startswith(" ") and line.strip():
            bullets[-1].append(line.strip())
        else:
            open_bullet = False
    return [" ".join(parts) for parts in bullets]


def _first_sentence_end(text: str, start: int = 0) -> int:
    match = re.search(r"\.(\s|$)", text[start:])
    return start + match.end() if match else len(text)


def load_limitations(decisions_path: Path) -> list[str]:
    """The known-limitation bullets of decisions.md.

    If it has a "## Known limitations" section, its bullets. Otherwise every bullet mentioning "known limit" or
    "not fixed": the whole bullet when that phrase is in its first sentence, else only the sentence holding it.
    """
    if not decisions_path.is_file():
        return []
    lines = decisions_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if re.fullmatch(r"#{2,}\s+known limitations\s*", line.strip(), re.IGNORECASE):
            section = []
            for following in lines[i + 1 :]:
                if following.startswith("#"):
                    break
                section.append(following)
            return _bullets(section)
    picked: list[str] = []
    for bullet in _bullets(lines):
        lower = bullet.lower()
        hits = [lower.find(m) for m in LIMITATION_MARKERS if m in lower]
        if not hits:
            continue
        at = min(hits)
        if at < _first_sentence_end(bullet):
            picked.append(bullet)
        else:
            sentence_start = bullet.rfind(". ", 0, at)
            sentence_start = 0 if sentence_start < 0 else sentence_start + 2
            sentence = bullet[sentence_start : _first_sentence_end(bullet, at)].strip()
            topic = bullet.split(":", 1)[0] if ":" in bullet[:80] else ""
            picked.append(f"{topic}: {sentence}" if topic else sentence)
    return picked


# --------------------------------------------------------------------------- formatting


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _sentence(text: str) -> str:
    """First letter upper-cased, the rest untouched (str.capitalize would lower-case "JSONDecodeError")."""
    return text[:1].upper() + text[1:]


def _cell(value: Any) -> str:
    """A table cell: pipes escaped, line breaks flattened."""
    return " ".join(str(value).split()).replace("|", "\\|")


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    body = ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return [*out, *body] if body else [*out, "| " + " | ".join("" for _ in headers) + " |"]


def _source(report: Report, root: Path) -> str:
    _name, command = REPORTS[report.key]
    try:
        shown = report.path.relative_to(root).as_posix()
    except ValueError:
        shown = report.path.as_posix()
    return f"`{shown}` (`{command}`)"


def _section_body(report: Report, root: Path, render: Callable[[dict[str, Any]], list[str]]) -> list[str]:
    """A report's lines, or one line saying why there are none. An unexpected shape never stops the summary."""
    head = [f"Source: {_source(report, root)}.", ""]
    if report.data is None:
        return [*head, f"_{_sentence(report.note or NOT_RUN)}._"]
    try:
        return [*head, *render(report.data)]
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        logger.warning("results-summary: %s has an unexpected format: %s", report.path, exc)
        return [*head, f"_Unexpected format ({type(exc).__name__}: {exc})._"]


def _split_rows(metrics_by_method: dict[str, Any], with_speed: bool) -> list[list[Any]]:
    rows = []
    for method in [m for m in SPLIT_METHODS if m in metrics_by_method]:
        overall = metrics_by_method[method]["overall"]
        row = [
            method,
            _num(overall.get("packets")),
            _num(overall.get("precision")),
            _num(overall.get("recall")),
            _num(overall.get("f1")),
            _num(overall.get("exact_match")),
        ]
        if with_speed:
            row.append(_num(overall.get("seconds_per_packet"), 4))
        rows.append(row)
    return rows


def _split_kind_rows(metrics_by_method: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for method in [m for m in SPLIT_METHODS if m in metrics_by_method]:
        by_kind = metrics_by_method[method].get("by_kind", {})
        for kind in [k for k in SPLIT_KINDS if k in by_kind]:
            m = by_kind[kind]
            rows.append(
                [method, kind, _num(m.get("packets")), _num(m.get("precision")), _num(m.get("recall")),
                 _num(m.get("f1")), _num(m.get("exact_match"))]
            )  # fmt: skip
    return rows


def render_split_oof(data: dict[str, Any]) -> list[str]:
    hybrid = data.get("hybrid") or {}
    lines = [
        (
            f"{_num(data.get('folds'))} company folds, {_num(data.get('oof_packets'))} packets scored out of fold, "
            f"{_num(data.get('excluded_bundles'))} cross-fold bundles left out. Chosen variant "
            f"**{data.get('chosen_variant', 'n/a')}**, pairwise threshold {_num(data.get('pairwise_threshold'), 2)}, "
            f"hybrid veto {_num(hybrid.get('veto_threshold'), 2)} / strong {_num(hybrid.get('strong_threshold'), 2)}; "
            f"recommended method **{data.get('recommended_method', 'n/a')}**."
        ),
        "",
        "Variants (each tunes its own threshold on OOF scores):",
        "",
    ]
    variants = [
        [v.get("variant"), _num(v.get("features")), _num(v.get("threshold"), 2), _num(v.get("precision")),
         _num(v.get("recall")), _num(v.get("f1")), _num(v.get("exact_match")), "yes" if v.get("chosen") else ""]
        for v in data.get("variants", [])
    ]  # fmt: skip
    lines += table(
        ["variant", "features", "threshold", "precision", "recall", "F1", "exact", "chosen"], variants
    )
    validation = data.get("validation", {})
    lines += ["", "Methods, out of fold:", ""]
    lines += table(
        ["method", "packets", "precision", "recall", "F1", "exact"], _split_rows(validation, False)
    )
    lines += ["", "By packet kind, out of fold:", ""]
    lines += table(
        ["method", "kind", "packets", "precision", "recall", "F1", "exact"], _split_kind_rows(validation)
    )
    return lines


def render_split_test(data: dict[str, Any]) -> list[str]:
    methods = data.get("methods", {})
    lines = [
        (
            f"{_num(data.get('packets'))} {data.get('split', 'test')} packets, {_num(data.get('packet_errors'))} "
            "unreadable. Seconds per packet count predict_starts only."
        ),
        "",
    ]
    lines += table(
        ["method", "packets", "precision", "recall", "F1", "exact", "s/packet"], _split_rows(methods, True)
    )
    lines += ["", "By packet kind, test:", ""]
    lines += table(
        ["method", "kind", "packets", "precision", "recall", "F1", "exact"], _split_kind_rows(methods)
    )
    return lines


def _classify_summary(block: dict[str, Any]) -> list[Any]:
    review = block.get("review") or {}
    return [
        _num(block.get("documents")),
        _num(block.get("accuracy")),
        _num(block.get("macro_f1")),
        _num(review.get("below_share")),
        _num(review.get("accuracy_confident")),
        _num(review.get("accuracy_below")),
    ]


CLASSIFY_HEADERS = [
    "documents",
    "accuracy",
    "macro-F1",
    "share below 0.6",
    "acc. confident",
    "acc. below 0.6",
]


def _classify_detail(block: dict[str, Any]) -> list[str]:
    per_class = [
        [
            c.get("class"),
            _num(c.get("precision")),
            _num(c.get("recall")),
            _num(c.get("f1")),
            _num(c.get("support")),
        ]
        for c in block.get("per_class", [])
    ]
    lines = ["", *table(["class", "precision", "recall", "F1", "support"], per_class)]
    confusions = block.get("top_confusions") or []
    if confusions:
        pairs = ", ".join(f"{c.get('true')} -> {c.get('predicted')} ({c.get('count')})" for c in confusions)
        lines += ["", f"Top confusions (true -> predicted): {pairs}."]
    return lines


def render_classify_oof(data: dict[str, Any]) -> list[str]:
    oof = data["oof"]
    lines = [
        (
            f"{_num(data.get('documents'))} train documents from {_num(data.get('companies'))} companies "
            f"({_num(data.get('duplicates_dropped'))} duplicates dropped), {_num(data.get('folds'))} company folds; "
            f"C = {_num(data.get('chosen_c'), 1)} chosen by OOF macro-F1."
        ),
        "",
        *table(CLASSIFY_HEADERS, [_classify_summary(oof)]),
    ]
    return lines + _classify_detail(oof)


def render_classify_test(data: dict[str, Any]) -> list[str]:
    test = data["test"]
    lines = [
        (
            f"Model trained {data.get('model_trained_at', 'n/a')}, C = {_num(data.get('c'), 1)}; "
            f"{_num(len(data.get('errors') or []))} unreadable packets. True boundaries, so this measures the "
            "classifier alone."
        ),
        "",
        *table(CLASSIFY_HEADERS, [_classify_summary(test)]),
    ]
    return lines + _classify_detail(test)


def render_extract(data: dict[str, Any]) -> list[str]:
    fields = data.get("fields", {})
    errors = data.get("errors") or []
    lines = [
        (
            f"{_num(data.get('documents'))} {data.get('split', '')} 10-Ks, {_num(data.get('evaluated_documents'))} "
            f"evaluated, {_num(len(errors))} errors. Accuracy = MATCH / (MATCH + MISMATCH + NOT_EXTRACTED); "
            "NOT_IN_SEC is left out."
        ),
        "",
    ]
    rows = [
        [name, _num(f.get("match")), _num(f.get("mismatch")), _num(f.get("not_extracted")),
         _num(f.get("not_in_sec")), _num(f.get("accuracy")), _num(f.get("misses_page_finder")),
         _num(f.get("misses_row_matching"))]
        for name in [n for n in NUMERIC_FIELDS if n in fields] + [n for n in fields if n not in NUMERIC_FIELDS]
        for f in [fields[name]]
    ]  # fmt: skip
    lines += table(
        ["field", "match", "mismatch", "not extracted", "not in SEC", "accuracy", "miss: page finder",
         "miss: row matching"],
        rows,
    )  # fmt: skip
    cover = data.get("cover", {})
    cover_rows = [
        [name, _num(c.get("correct")), _num(c.get("total")), _num(c.get("accuracy"))]
        for name in [n for n in COVER_FIELDS if n in cover]
        for c in [cover[name]]
    ]
    lines += ["", "Cover fields:", "", *table(["field", "correct", "total", "accuracy"], cover_rows)]
    if not data.get("evaluated_documents") and errors:
        lines += [
            "",
            "**No document was evaluated: every 10-K failed. Re-run the command that writes this report.**",
        ]
    if errors:
        first = errors[0]
        lines += ["", f"First error ({first.get('ticker', '?')}): {_cell(first.get('error', ''))}"]
    return lines


def _headline(reports: dict[str, Report]) -> list[str]:
    """One row per stage: the headline OOF (or train) number next to the test number."""

    def pick(key: str, getter: Callable[[dict[str, Any]], Any]) -> str:
        data = reports[key].data
        if data is None:
            return NOT_RUN if reports[key].note == NOT_RUN else "unreadable"
        try:
            return _num(getter(data))
        except (KeyError, TypeError, AttributeError):
            return "n/a"

    def split_f1(path: str) -> Callable[[dict[str, Any]], Any]:
        def get(d: dict[str, Any]) -> Any:
            method = (reports["split_ablation"].data or {}).get("recommended_method", "pairwise")
            return d[path][method]["overall"]["f1"]

        return get

    def mean_accuracy(d: dict[str, Any]) -> Any:
        values = [f["accuracy"] for f in d["fields"].values() if f.get("accuracy") is not None]
        return sum(values) / len(values) if values else None

    rows = [
        ["Split (boundary F1, recommended method)", pick("split_ablation", split_f1("validation")),
         pick("split_eval", split_f1("methods"))],
        ["Classify (macro-F1)", pick("classify_cv", lambda d: d["oof"]["macro_f1"]),
         pick("classify_eval", lambda d: d["test"]["macro_f1"])],
        ["Extract (mean field accuracy)", pick("extract_eval_train", mean_accuracy),
         pick("extract_eval", mean_accuracy)],
    ]  # fmt: skip
    return table(["stage", "out of fold / train", "test"], rows)


def render_pipeline(counts: PipelineCounts) -> list[str]:
    lines = [f"Database: `{counts.db_label}` (opened read-only).", ""]
    if counts.note:
        return [*lines, f"_{_sentence(counts.note)}._"]
    total = sum(counts.packets.values())
    lines += [f"Packets by status ({_num(total)} in all):", ""]
    lines += table(["status", "packets"], [[s, _num(n)] for s, n in counts.packets.items()])
    lines += ["", "FAILED packets:", ""]
    if counts.failed:
        lines += table(
            ["packet", "attachment", "stage", "error"],
            [[f["packet_id"], f["attachment"], f["stage"] or "n/a", f["error"] or ""] for f in counts.failed],
        )
    else:
        lines += ["None."]
    lines += ["", "Reconciliations by filing_status:", ""]
    lines += table(["filing_status", "documents"], [[s, _num(n)] for s, n in counts.filing_status.items()])
    lines += ["", "Field checks by status:", ""]
    lines += table(["status", "field checks"], [[s, _num(n)] for s, n in counts.field_checks.items()])
    lines += ["", "Assignments by analyst and queue (open = no decision yet):", ""]
    if counts.assignments:
        lines += table(
            ["analyst", "id", "queue", "assignments", "open"],
            [[a["analyst"], a["analyst_id"], a["queue"], _num(a["assignments"]), _num(a["open"])]
             for a in counts.assignments],
        )  # fmt: skip
        by_queue = Counter[str]()
        for a in counts.assignments:
            by_queue[a["queue"]] += a["assignments"]
        lines += ["", "Per queue: " + ", ".join(f"{q.value} {_num(by_queue[q.value])}" for q in Queue) + "."]
    else:
        lines += ["None."]
    return lines


def render_results(
    reports: dict[str, Report],
    counts: PipelineCounts,
    limitations: Sequence[str],
    root: Path,
    now: datetime,
) -> str:
    lines = [
        "# Quorum results",
        "",
        (
            f"Generated {now.astimezone(UTC).isoformat(timespec='seconds')} by `python -m quorum.cli results-summary` "
            "from the evaluation reports and the pipeline database. Out-of-fold numbers chose every model, variant and "
            "threshold; test numbers come from one run after that and changed nothing. Do not edit by hand: re-run "
            "the command."
        ),
        "",
        "## Headline",
        "",
        *_headline(reports),
        "",
        "## 1. Split (page boundaries)",
        "",
        "### Out of fold (train companies, grouped by company)",
        "",
        *_section_body(reports["split_ablation"], root, render_split_oof),
        "",
        "### Test (held-out companies, run once)",
        "",
        *_section_body(reports["split_eval"], root, render_split_test),
        "",
        "## 2. Classify (document type)",
        "",
        "### Out of fold (train companies, grouped by company)",
        "",
        *_section_body(reports["classify_cv"], root, render_classify_oof),
        "",
        "### Test (held-out companies, run once)",
        "",
        *_section_body(reports["classify_eval"], root, render_classify_test),
        "",
        "## 3. Extract (10-K fields vs SEC XBRL)",
        "",
        "Extraction is rules, so there is no fitted model to score out of fold: the train split is the tuning set.",
        "",
        "### Train (tuning set)",
        "",
        *_section_body(reports["extract_eval_train"], root, render_extract),
        "",
        "### Test (held-out companies, run once)",
        "",
        *_section_body(reports["extract_eval"], root, render_extract),
        "",
        "## 4. Pipeline run (reconcile and route)",
        "",
        *render_pipeline(counts),
        "",
        "## Known limitations",
        "",
        "From [decisions.md](decisions.md).",
        "",
        *([f"- {item}" for item in limitations] or ["_None recorded._"]),
        "",
    ]
    text = "\n".join(lines)
    # Report errors and packet errors may hold absolute paths; show them relative to the project.
    return text.replace(f"{root.as_posix()}/", "")


# --------------------------------------------------------------------------- command


def _label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def write_results_summary(
    settings: Settings,
    out: Path | None = None,
    db_path: Path | None = None,
    now: datetime | None = None,
) -> tuple[Path, dict[str, Report], PipelineCounts]:
    """Build docs/results.md (or out) and write it atomically. Returns the path, the reports and the counts."""
    root = settings.project_root
    out = out or root / "docs" / "results.md"
    db_path = db_path or settings.paths.db_path
    reports = load_reports(root / "reports")
    names = _analyst_names(settings.paths.analysts_csv) if db_path.is_file() else {}
    counts = read_pipeline_counts(db_path, _label(db_path, root), names)
    limitations = load_limitations(root / "docs" / "decisions.md")
    text = render_results(reports, counts, limitations, root, now or datetime.now(UTC))
    write_atomic(out, text.encode("utf-8"))
    return out, reports, counts


def _cmd_results_summary(args: argparse.Namespace, settings: Settings) -> int:
    out, reports, counts = write_results_summary(
        settings,
        out=Path(args.out) if args.out else None,
        db_path=Path(args.db) if args.db else None,
    )
    for report in reports.values():
        status = "ok" if report.data is not None else report.note
        logger.info("results-summary: %s: %s", report.path.name, status)
    if counts.note:
        logger.info("results-summary: %s: %s", counts.db_label, counts.note)
    else:
        logger.info("results-summary: %s: %d packets", counts.db_label, sum(counts.packets.values()))
    logger.info("results-summary: wrote %s", out)
    return EXIT_OK


def add_results_commands(commands: argparse._SubParsersAction) -> None:
    summary = commands.add_parser(
        "results-summary",
        help="Write docs/results.md from the reports/ evaluation files and the pipeline database (read-only).",
    )
    summary.add_argument("--out", help="Output Markdown file (default: docs/results.md).")
    summary.add_argument("--db", help="Database to count from (default: settings.paths.db_path).")
    summary.set_defaults(handler=_cmd_results_summary)
