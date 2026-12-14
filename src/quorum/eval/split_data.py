"""Ground-truth packets for splitter training and evaluation, and the per-packet page-feature cache.

Reads manifest.jsonl (through quorum.eval.dataset_stats.load_manifest); that is why it lives in quorum.eval.
"""

from __future__ import annotations

import hashlib
import io
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

from quorum.config import Settings
from quorum.eval.dataset_stats import load_manifest
from quorum.fileio import write_atomic
from quorum.pdfutils.pages import PageFeatures, extract_page_features
from quorum.simulator.files import DatasetError
from quorum.simulator.render import RENDER_VERSION
from quorum.split.base import Range

logger = logging.getLogger(__name__)

FEATURES_VERSION = 5  # 3: footer anywhere; 4, 5: exhibit-label rounds (cache reset)
PROGRESS_EVERY = 10

ProgressFn = Callable[[int, int], None]  # (packets done, total)


@dataclass(frozen=True)
class DocMeta:
    """Ground truth of one true document, in the order of true_ranges."""

    ticker: str
    raw_type: str  # SEC TYPE, e.g. EX-31.1
    accession: str


@dataclass(frozen=True)
class EvalPacket:
    packet_id: str
    kind: str
    split: str
    path: Path
    sha256: str
    page_count: int
    companies: tuple[str, ...]  # tickers, sorted
    true_ranges: tuple[Range, ...]  # 0-based inclusive, in page order
    docs: tuple[DocMeta, ...] = ()  # one per true range

    @property
    def true_starts(self) -> list[int]:
        return [start for start, _end in self.true_ranges]


def load_split_packets(settings: Settings, split: str | None) -> list[EvalPacket]:
    """Manifest entries of one split (train / test; None = every packet), sorted by packet_id.
    Raises DatasetError if the manifest is missing."""
    entries = load_manifest(settings)
    stale = [e["packet_id"] for e in entries if e["render_version"] != RENDER_VERSION]
    if stale:
        raise DatasetError(
            f"{len(stale)} manifest packets were built from renders older than version {RENDER_VERSION} "
            "(EDGAR wrapper line, a label leak); rebuild with: python -m quorum.cli build-dataset"
        )
    packets = []
    for entry in entries:
        if split is not None and entry["split"] != split:
            continue
        docs = sorted(entry["docs"], key=lambda d: d["start_page"])
        packets.append(
            EvalPacket(
                packet_id=entry["packet_id"],
                kind=entry["kind"],
                split=entry["split"],
                path=settings.paths.packets_dir / entry["file"],
                sha256=entry["sha256"],
                page_count=entry["page_count"],
                companies=tuple(sorted({d["ticker"] for d in docs})),
                true_ranges=tuple((d["start_page"] - 1, d["end_page"] - 1) for d in docs),
                docs=tuple(DocMeta(d["ticker"], d["raw_type"], d["accession"]) for d in docs),
            )
        )
    return sorted(packets, key=lambda p: p.packet_id)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_path(settings: Settings, packet_id: str, pdf_sha256: str) -> Path:
    """features_dir/<packet_id>_<sha256 of the PDF bytes>_v<FEATURES_VERSION>.joblib"""
    return settings.paths.features_dir / f"{packet_id}_{pdf_sha256}_v{FEATURES_VERSION}.joblib"


def cached_features(settings: Settings, packet: EvalPacket) -> list[PageFeatures]:
    """Page features of the packet. The cache key holds the packet_id, the sha256 of the PDF bytes on disk
    (never the manifest's value, so a rebuilt or re-rendered packet always misses) and FEATURES_VERSION,
    which is also checked inside the file. A miss extracts the features and caches them atomically."""
    path = cache_path(settings, packet.packet_id, file_sha256(packet.path))
    if path.is_file():
        try:
            cached = joblib.load(path)
            if isinstance(cached, dict) and cached.get("version") == FEATURES_VERSION:
                return [PageFeatures(**page) for page in cached["pages"]]
        except Exception as exc:  # noqa: BLE001 - a broken cache file is simply rebuilt
            logger.warning("Feature cache %s unreadable (%s); rebuilding", path, exc)
    pages = extract_page_features(packet.path)
    buffer = io.BytesIO()
    joblib.dump({"version": FEATURES_VERSION, "pages": [asdict(p) for p in pages]}, buffer)
    write_atomic(path, buffer.getvalue())
    return pages


def features_for(
    settings: Settings, packets: list[EvalPacket], progress: ProgressFn | None = None
) -> dict[str, list[PageFeatures]]:
    """Cached features for every packet, keyed by packet_id; progress every PROGRESS_EVERY packets."""
    result: dict[str, list[PageFeatures]] = {}
    for done, packet in enumerate(packets, start=1):
        result[packet.packet_id] = cached_features(settings, packet)
        if progress and (done % PROGRESS_EVERY == 0 or done == len(packets)):
            progress(done, len(packets))
    return result
