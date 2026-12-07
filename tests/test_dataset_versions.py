"""render_version guards: stale renders, and packets built from them, are refused wherever they are used."""

from __future__ import annotations

import hashlib
import json

import pytest

from conftest import write_rendered_dataset
from quorum.config import Settings
from quorum.eval.split_data import load_split_packets
from quorum.simulator.files import DatasetError, read_jsonl, write_jsonl
from quorum.simulator.mailer import send_emails
from quorum.simulator.packets import (
    MANIFEST_FIELDS,
    PACKET_FIELDS,
    PACKET_OPTIONAL,
    build_packets,
    manifest_path,
    packets_index_path,
    validate_manifest,
)
from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, RENDER_VERSION, rendered_path


def _manifest(settings: Settings) -> list[dict]:
    return [json.loads(line) for line in manifest_path(settings).read_text().splitlines()]


def _set_render_version(settings: Settings, version: int | None, ticker: str | None = None) -> None:
    rows = read_jsonl(rendered_path(settings), RENDER_FIELDS, RENDER_OPTIONAL)
    for row in rows:
        if ticker is None or row["ticker"] == ticker:
            row["render_version"] = version
    write_jsonl(rendered_path(settings), rows)


@pytest.fixture
def built(dataset_settings: Settings) -> Settings:
    write_rendered_dataset(dataset_settings)
    assert build_packets(dataset_settings).errors == []
    return dataset_settings


def test_packet_rows_carry_the_render_version(built: Settings) -> None:
    manifest = _manifest(built)
    index = [json.loads(line) for line in packets_index_path(built).read_text().splitlines()]
    assert {e["render_version"] for e in manifest} == {RENDER_VERSION}
    assert list(manifest[0]) == list(MANIFEST_FIELDS)
    assert [list(p) for p in index] == [list(PACKET_FIELDS)] * len(manifest)


@pytest.mark.parametrize("version", [None, 1])
def test_packets_refuse_stale_renders(dataset_settings: Settings, version: int | None) -> None:
    write_rendered_dataset(dataset_settings)
    _set_render_version(dataset_settings, version, ticker="BKA")
    with pytest.raises(DatasetError, match=r"predate render version 2.*--step render"):
        build_packets(dataset_settings)


def test_failed_rows_need_no_version(dataset_settings: Settings) -> None:
    rows = write_rendered_dataset(dataset_settings)
    rows[0].update(status="failed", pdf_path=None, page_count=None, error="boom", render_version=None)
    write_jsonl(rendered_path(dataset_settings), rows)
    assert build_packets(dataset_settings).errors == []


def test_old_packet_is_rebuilt_not_reused(built: Settings) -> None:
    first = _manifest(built)
    pdf = built.paths.packets_dir / first[0]["file"]
    stale = [{**e, "render_version": 1} for e in first]
    stale[0]["sha256"] = hashlib.sha256(b"old leaky packet").hexdigest()
    pdf.write_bytes(b"old leaky packet")
    write_jsonl(manifest_path(built), stale)

    build_packets(built)

    rebuilt = _manifest(built)
    assert {e["render_version"] for e in rebuilt} == {RENDER_VERSION}
    assert rebuilt[0]["sha256"] == first[0]["sha256"] != stale[0]["sha256"]
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == first[0]["sha256"]


def test_validate_manifest_reports_stale_packets(built: Settings) -> None:
    entries = _manifest(built)
    entries[0]["render_version"] = 1
    del entries[1]["render_version"]
    errors = validate_manifest(entries, built.paths.packets_dir)
    assert [e.split(":")[0] for e in errors] == [entries[0]["packet_id"], entries[1]["packet_id"]]
    assert "built from render version 1, not 2" in errors[0]
    assert "built from render version None, not 2" in errors[1]


def test_old_manifest_still_reads(built: Settings) -> None:
    entries = _manifest(built)
    for e in entries:
        del e["render_version"]
    write_jsonl(manifest_path(built), entries)
    rows = read_jsonl(manifest_path(built), MANIFEST_FIELDS, PACKET_OPTIONAL)
    assert {r["render_version"] for r in rows} == {None}


def test_training_and_evaluation_refuse_stale_packets(built: Settings) -> None:
    entries = _manifest(built)
    entries[-1]["render_version"] = 1
    write_jsonl(manifest_path(built), entries)
    for split in ("train", "test", None):
        with pytest.raises(
            DatasetError, match="1 manifest packets were built from renders older than version 2"
        ):
            load_split_packets(built, split)


def test_mailer_refuses_stale_packets(built: Settings) -> None:
    settings = built.model_copy(update={"mail_user": "sim@example.com", "mail_to": "inbox@example.com"})
    index = read_jsonl(packets_index_path(settings), PACKET_FIELDS, PACKET_OPTIONAL)
    index[0]["render_version"] = None
    write_jsonl(packets_index_path(settings), index)
    with pytest.raises(DatasetError, match="1 packets were built from renders older than version 2"):
        send_emails(settings, n=1, mode="eml")
    assert not settings.paths.eml_outbox_dir.exists() or not list(settings.paths.eml_outbox_dir.glob("*.eml"))
