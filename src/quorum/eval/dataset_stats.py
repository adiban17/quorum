"""Dataset statistics from the packet manifest (ground truth, so it lives in quorum.eval)."""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field

from quorum.config import Settings
from quorum.simulator.files import Row, require_jsonl
from quorum.simulator.packets import (
    KIND_BUNDLE,
    KIND_FULL,
    KIND_SINGLE,
    MANIFEST_FIELDS,
    PACKET_OPTIONAL,
    SPLIT_FIELDS,
    SPLIT_TEST,
    SPLIT_TRAIN,
    manifest_path,
    splits_path,
    validate_manifest,
)

KINDS = (KIND_FULL, KIND_BUNDLE, KIND_SINGLE)
SPLITS = (SPLIT_TRAIN, SPLIT_TEST)


@dataclass
class DatasetStats:
    packets: int = 0
    by_kind_split: Counter[tuple[str, str]] = field(default_factory=Counter)
    total_pages: int = 0
    median_size_mb: float = 0.0
    max_size_mb: float = 0.0
    docs_by_type: Counter[str] = field(default_factory=Counter)
    companies_by_sector_split: Counter[tuple[str, str]] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)


def load_manifest(settings: Settings) -> list[Row]:
    return require_jsonl(manifest_path(settings), MANIFEST_FIELDS, "packets", PACKET_OPTIONAL)


def compute_stats(settings: Settings) -> DatasetStats:
    """Count packets, pages, sizes, document types and companies, and validate the manifest."""
    entries = load_manifest(settings)
    splits = require_jsonl(splits_path(settings), SPLIT_FIELDS, "packets")
    sizes = [e["size_mb"] for e in entries]
    return DatasetStats(
        packets=len(entries),
        by_kind_split=Counter((e["kind"], e["split"]) for e in entries),
        total_pages=sum(e["page_count"] for e in entries),
        median_size_mb=statistics.median(sizes) if sizes else 0.0,
        max_size_mb=max(sizes, default=0.0),
        docs_by_type=Counter(d["doc_type"] for e in entries for d in e["docs"]),
        companies_by_sector_split=Counter((s["sector"], s["split"]) for s in splits),
        errors=validate_manifest(entries, settings.paths.packets_dir),
    )


def format_stats(stats: DatasetStats) -> list[str]:
    lines = [
        (
            f"dataset: {stats.packets} packets, {stats.total_pages:,} pages, "
            f"size MB median {stats.median_size_mb:.2f} / max {stats.max_size_mb:.2f}"
        ),
        "packets by kind x split:",
        f"  {'kind':<10}{'train':>7}{'test':>7}{'total':>7}",
    ]
    for kind in KINDS:
        counts = [stats.by_kind_split[(kind, split)] for split in SPLITS]
        lines.append(f"  {kind:<10}{counts[0]:>7}{counts[1]:>7}{sum(counts):>7}")
    lines.append("docs by doc_type:")
    lines += [f"  {doc_type:<10}{count:>7}" for doc_type, count in sorted(stats.docs_by_type.items())]
    lines += ["companies per split by sector:", f"  {'sector':<14}{'train':>7}{'test':>7}"]
    for sector in sorted({sector for sector, _split in stats.companies_by_sector_split}):
        counts = [stats.companies_by_sector_split[(sector, split)] for split in SPLITS]
        lines.append(f"  {sector:<14}{counts[0]:>7}{counts[1]:>7}")
    if stats.errors:
        lines.append(f"manifest check: {len(stats.errors)} problem(s)")
        lines += [f"  {error}" for error in stats.errors]
    else:
        lines.append("manifest check: OK")
    return lines
