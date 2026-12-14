"""Smoke tests: the entry point and every page render against a seeded demo database without exceptions."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import select
from streamlit.testing.v1 import AppTest

from demo_support import APP_DIR, DemoProject, app_import, build_demo_project, copy_db
from quorum.config import PROJECT_ROOT_ENV, get_settings
from quorum.db import queries
from quorum.db.models import Assignment
from quorum.db.session import get_session, make_engine
from quorum.db.status import Decision, Queue

PAGES = ["inbox", "packets", "verification", "queue", "metrics", "control"]
TIMEOUT = 60

db_component = app_import("components.db")
pipeline_component = app_import("components.pipeline")
reports_component = app_import("components.reports")


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> DemoProject:
    return build_demo_project(tmp_path_factory.mktemp("ui"))


@pytest.fixture
def ui_db(project: DemoProject, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A private copy of the demo DB; settings come from the demo project root."""
    db_path = copy_db(project.demo_db, tmp_path / "ui.db")
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(project.root))
    monkeypatch.setenv(db_component.UI_DB_ENV, str(db_path))
    get_settings.cache_clear()
    yield db_path
    get_settings.cache_clear()


def _run(script: str) -> AppTest:
    app = AppTest.from_file(str(APP_DIR / script), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_entry_point_renders_with_demo_badge(ui_db: Path) -> None:
    app = _run("streamlit_app.py")
    assert "Demo data" in _texts(app.sidebar.markdown)
    assert "Live Inbox" in _texts(app.title)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(ui_db: Path, page: str) -> None:
    _run(f"pages/{page}.py")


def test_inbox_shows_kpis(ui_db: Path) -> None:
    app = _run("pages/inbox.py")
    labels = [m.label for m in app.metric]
    assert labels == ["Emails today", "Packets", "Documents", "Verified", "Needs review", "Failed"]
    assert app.metric[1].value == "16"


def _ids(ui_db: Path, frame: str, column: str) -> list[int]:
    engine = make_engine(ui_db)
    with get_session(engine) as db:
        ids = [int(v) for v in getattr(queries, frame)(db)[column]]
    engine.dispose()
    return ids


def test_every_packet_renders(ui_db: Path) -> None:
    app = _run("pages/packets.py")
    packet_ids = _ids(ui_db, "packet_list", "packet_id")
    assert len(app.selectbox[0].options) == len(packet_ids) == 16
    for packet_id in packet_ids:  # AppTest applies format_func to the value, so select raw ids
        app.selectbox[0].select(packet_id).run()
        assert not app.exception, packet_id


def test_verification_shows_a_page_for_every_10k(ui_db: Path) -> None:
    app = _run("pages/verification.py")
    for document_id in _ids(ui_db, "tenk_documents", "document_id"):
        app.selectbox[0].select(document_id).run()
        assert not app.exception, document_id
    assert app.get("imgs") or app.caption  # a page image or an explanatory caption


def test_queue_approve_records_the_decision(ui_db: Path) -> None:
    app = _run("pages/queue.py")
    app.text_input[0].input("checked").run()
    approve = next(b for b in app.button if b.label == "Approve")
    approve.click().run()
    assert not app.exception
    engine = make_engine(ui_db)
    with get_session(engine) as db:
        notes = db.scalars(select(Assignment.note).where(Assignment.decision == Decision.APPROVED)).all()
    engine.dispose()
    assert "checked" in notes


def test_queue_correction(ui_db: Path) -> None:
    engine = make_engine(ui_db)
    with get_session(engine) as db:
        undecided = queries.assignments(db, queue=Queue.REVIEW, decision=queries.UNDECIDED)
        analyst = next(
            a for a in undecided.analyst_id.unique()
            if queries.assignments(db, analyst_id=a, queue=Queue.REVIEW, decision=queries.UNDECIDED)
            .doc_type.iloc[0] == "10-K"
        )
    engine.dispose()
    app = _run("pages/queue.py")
    app.selectbox[0].select(analyst).run()  # the analyst's newest review item is a 10-K with fields
    save = next(b for b in app.button if b.label == "Save correction")
    save.click().run()
    assert not app.exception
    engine = make_engine(ui_db)
    with get_session(engine) as db:
        corrected = db.scalars(select(Assignment).where(Assignment.decision == Decision.CORRECTED)).all()
    engine.dispose()
    assert len(corrected) == 2  # the seeded one and this one


def test_metrics_with_and_without_reports(ui_db: Path, project: DemoProject) -> None:
    app = _run("pages/metrics.py")
    assert _texts(app.caption).count("Not generated yet.") == 4

    reports = project.root / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps({"split": {"f1": 0.91}, "per_doc": [{"doc": "10-K", "f1": 0.9}]}))
    (reports / "split_eval.json").write_text("{not json")
    try:
        app = _run("pages/metrics.py")
        assert len(app.get("plotly_chart")) == 1
        assert "Could not read split_eval.json" in _texts(app.warning)
    finally:
        for name in ("metrics.json", "split_eval.json"):
            (reports / name).unlink()


def test_control_process_now_calls_run_once(ui_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quorum.pipeline import orchestrator

    calls: list[tuple] = []

    def fake_run_once(*args: object, **kwargs: object) -> str:
        calls.append((args, kwargs))
        return "eml: 0 new emails (0 packets); 0 packets processed, 0 ok, 0 failed"

    monkeypatch.setattr(orchestrator, "run_once", fake_run_once)
    app = _run("pages/control.py")
    next(b for b in app.button if b.label == "Process now").click().run()
    assert not app.exception
    [(args, kwargs)] = calls
    assert args == () and set(kwargs) == {"engine"}
    assert Path(kwargs["engine"].url.database) == ui_db  # the database the page shows, not settings' db_path
    assert "Done: eml: 0 new emails" in _texts(app.success)
    assert app.checkbox  # demo DB: the reset confirmation is offered


def test_control_process_now_shows_pipeline_errors(ui_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quorum.config import ConfigError
    from quorum.pipeline import orchestrator

    def broken(**kwargs: object) -> None:
        raise ConfigError("document classifier unusable")

    monkeypatch.setattr(orchestrator, "run_once", broken)
    app = _run("pages/control.py")
    next(b for b in app.button if b.label == "Process now").click().run()
    assert not app.exception
    assert "ConfigError: document classifier unusable" in _texts(app.error)


def test_missing_database_stops_cleanly(ui_db: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(db_component.UI_DB_ENV, str(tmp_path / "missing.db"))
    app = _run("pages/inbox.py")
    assert "Database not found" in _texts(app.error)
    assert not (tmp_path / "missing.db").exists()


# --------------------------------------------------------------------------- component helpers


def test_find_run_once() -> None:
    from quorum.pipeline import orchestrator

    assert pipeline_component.find_run_once() is orchestrator.run_once
    assert pipeline_component.find_run_once("quorum.no_such_module") is None
    assert pipeline_component.find_run_once("quorum.demo.seed") is None
    assert callable(pipeline_component.find_run_once.__call__)


def test_report_helpers(tmp_path: Path) -> None:
    data = {"a": 1, "b": {"c": 0.5, "flag": True, "d": "x"}, "rows": [{"k": 1}], "e": [1, 2]}
    assert reports_component.numeric_leaves(data) == {"a": 1.0, "b.c": 0.5}
    assert reports_component.record_tables(data) == {"rows": [{"k": 1}]}
    assert reports_component.record_tables([{"x": 1}]) == {"rows": [{"x": 1}]}
    assert reports_component.load_report(tmp_path, "metrics.json").status == "missing"
    (tmp_path / "metrics.json").write_text('"just a string"')
    assert reports_component.load_report(tmp_path, "metrics.json").status == "error"


def test_ui_db_path(monkeypatch: pytest.MonkeyPatch, ui_db: Path, project: DemoProject) -> None:
    assert db_component.ui_db_path() == ui_db
    monkeypatch.delenv(db_component.UI_DB_ENV)
    assert db_component.ui_db_path() == project.settings.paths.db_path
    analysts = db_component.load_analysts()
    assert len(analysts) == 13 and list(analysts.columns) == db_component.ANALYST_COLUMNS
