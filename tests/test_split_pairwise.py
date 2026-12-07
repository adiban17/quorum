"""Tests for quorum.split.pairwise and quorum.split.hybrid: features, variants, hybrid logic, bundles."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from quorum.config import Settings, SplitSettings
from quorum.pdfutils.pages import PageFeatures
from quorum.split import get_splitter
from quorum.split.hybrid import HybridSplitter, hybrid_starts
from quorum.split.pairwise import (
    ALL_FEATURES,
    BASE_FEATURES,
    BASELINE,
    COMPANY_FEATURES,
    STYLE_FEATURES,
    PairwiseSplitter,
    SplitterModelError,
    Variant,
    adjacent_cosines,
    load_bundle,
    make_bundle,
    model_path,
    pair_features,
    pair_matrix,
    pair_table,
    rules_start_flags,
)
from quorum.split.rules import RulesSplitter

FILLER = "Ordinary words, enough of them to not count as a blank page at all here."


def page(index: int, *lines: str, footer: int | None = None, chars: int = 100) -> PageFeatures:
    return PageFeatures(
        index=index,
        text="\n".join(lines),
        top_lines=list(lines),
        char_count=chars,
        footer_page_number=footer,
        largest_font_size=12.0,
    )


def test_pair_features_keys_and_values() -> None:
    prev = page(0, "Acme Corp annual report 2024", "body", footer=4, chars=99)
    cur = page(1, "EXHIBIT 21", "SUBSIDIARIES", footer=5, chars=49)

    features = pair_features(prev, cur, tfidf_cosine=0.25)

    assert list(features) == list(BASE_FEATURES)
    assert features["signal_exhibit_header"] == 1.0
    assert features["signal_cover_page"] == 0.0
    assert features["tfidf_cosine"] == 0.25
    assert features["footer_continues"] == 1.0 and features["footer_breaks"] == 0.0
    assert features["char_ratio"] == pytest.approx(0.5)
    assert features["largest_font_size"] == 12.0
    assert features["top_upper_share"] == 1.0
    assert features["first_line_changed"] == 1.0


def test_first_line_change_ignores_digits_and_case() -> None:
    prev = page(0, "ACME CORP Page 3", footer=3)
    cur = page(1, "Acme Corp page 4", footer=None)
    features = pair_features(prev, cur, 0.0)
    assert features["first_line_changed"] == 0.0
    assert features["footer_continues"] == 0.0 and features["footer_breaks"] == 0.0  # cur footer missing
    assert pair_features(page(0), page(1), 0.0)["first_line_changed"] == 0.0  # both blank


def footed(prefix: str | None, number: int | None) -> PageFeatures:
    return PageFeatures(
        index=0,
        text=FILLER,
        top_lines=["Body", FILLER],
        char_count=80,
        footer_prefix=prefix,
        footer_page_number=number,
    )


@pytest.mark.parametrize(
    ("prev", "cur", "continues", "breaks", "reset"),
    [
        ((None, 4), (None, 5), 1.0, 0.0, False),
        ((None, 14), (None, 1), 0.0, 1.0, True),  # back to 1: a break and a page reset
        ((None, 4), (None, 9), 0.0, 1.0, False),
        ((None, 98), ("F", 1), 0.0, 0.0, False),  # F-1 after page 98: neither a break nor a reset
        (("F", 1), ("F", 2), 1.0, 0.0, False),
        (("F", 2), ("F", 5), 0.0, 1.0, False),
        ((None, None), (None, 1), 0.0, 0.0, False),  # a missing footer never sets footer_breaks
        ((None, 7), (None, None), 0.0, 0.0, False),
        ((None, None), (None, None), 0.0, 0.0, False),
    ],
)
def test_footer_features_truth_table(
    prev: tuple, cur: tuple, continues: float, breaks: float, reset: bool
) -> None:
    features = pair_features(footed(*prev), footed(*cur), 0.0)
    assert (features["footer_continues"], features["footer_breaks"]) == (continues, breaks)
    assert features["signal_page_reset"] == float(reset)


def test_context_features_use_neighbouring_rules_starts() -> None:
    pages = [
        page(0, "Body", FILLER),
        page(1, "EXHIBIT 21", FILLER),
        page(2, "Body", FILLER),
        page(3, "Body", FILLER),
    ]
    assert rules_start_flags(pages) == [True, True, False, False]

    table = pair_table(pages)
    prev_col, next_col = ALL_FEATURES.index("prev_rules_start"), ALL_FEATURES.index("next_rules_start")

    assert table.shape == (3, len(ALL_FEATURES))
    assert table[:, prev_col].tolist() == [1.0, 1.0, 0.0]  # pages 0, 1, 2 as the previous page
    assert table[:, next_col].tolist() == [0.0, 0.0, 0.0]  # pages 2, 3, past the end
    assert pair_table([page(0, "EXHIBIT 1", FILLER), pages[0], pages[1]])[0, next_col] == 1.0


def test_variants() -> None:
    assert BASELINE.feature_names == BASE_FEATURES and BASELINE.uses_tfidf
    no_company = Variant("a", drop=COMPANY_FEATURES)
    assert not no_company.uses_tfidf and "first_line_changed" not in no_company.feature_names
    context = Variant("b", context=True)
    assert context.feature_names[-2:] == ("prev_rules_start", "next_rules_start")

    combined = context.combine(Variant("d", drop=STYLE_FEATURES)).combine(Variant("c", balanced=True))
    assert combined.name == "b+d+c"
    assert combined.context and combined.balanced and set(combined.drop) == set(STYLE_FEATURES)
    assert BASELINE.combine(context) == context
    assert Variant.from_dict(combined.to_dict()) == combined


def test_pair_matrix_selects_columns_and_cosines() -> None:
    pages = [page(0, "alpha beta gamma"), page(1, "alpha beta gamma"), page(2, "delta epsilon"), page(3)]
    vectorizer = TfidfVectorizer().fit([p.text for p in pages])

    assert adjacent_cosines(pages, vectorizer) == pytest.approx([1.0, 0.0, 0.0])
    matrix = pair_matrix(pages, vectorizer, ("tfidf_cosine", "char_ratio"))
    assert matrix.shape == (3, 2)
    assert matrix[:, 0] == pytest.approx([1.0, 0.0, 0.0])
    assert pair_matrix(pages, None, ("tfidf_cosine",))[:, 0].tolist() == [0.0, 0.0, 0.0]
    assert pair_matrix(pages[:1], vectorizer, BASE_FEATURES).shape == (0, len(BASE_FEATURES))


# --------------------------------------------------------------------------- hybrid


@pytest.mark.parametrize(
    ("rules", "probs", "expected"),
    [
        ([0, 1, 2, 3], [0.5, 0.5, 0.5], [0, 1, 2, 3]),  # rules starts above the veto stay
        ([0, 1, 2, 3], [0.1, 0.5, 0.05], [0, 2]),  # weak rules starts are vetoed
        ([0], [0.1, 0.97, 0.5], [0, 2]),  # a confident model start is added without the rules
        ([0, 2], [0.3, 0.2, 0.96], [0, 2, 3]),  # p exactly at veto (0.2) keeps; at strong (0.96) adds
        ([0], [], [0]),  # one page
    ],
)
def test_hybrid_starts(rules: list[int], probs: list[float], expected: list[int]) -> None:
    assert hybrid_starts(rules, np.asarray(probs), veto=0.2, strong=0.96) == expected


class FixedModel:
    """predict_proba returns fixed probabilities for pages 1..n-1."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.asarray(self.probs[: len(x)])
        return np.column_stack([1 - p, p])


def test_hybrid_splitter_on_synthetic_probabilities() -> None:
    pages = [
        page(0, "Body", FILLER),
        page(1, "EXHIBIT 21", FILLER),
        page(2, "Body", FILLER),
        page(3, "Body", FILLER),
    ]
    pairwise = PairwiseSplitter(None, FixedModel([0.4, 0.1, 0.97]), 0.5, ("char_ratio",))

    assert RulesSplitter().predict_starts(pages) == [0, 1]
    assert HybridSplitter(pairwise, 0.3, 0.95).predict_starts(pages) == [0, 1, 3]
    assert HybridSplitter(pairwise, 0.5, 0.99).predict_starts(pages) == [0]  # rules start vetoed
    assert pairwise.predict_starts(pages) == [0, 3]
    assert HybridSplitter(pairwise, 0.3, 0.95).predict_starts(pages[:1]) == [0]


# --------------------------------------------------------------------------- bundles


def _bundle(**overrides: object) -> dict:
    bundle = make_bundle(Variant("a", drop=COMPANY_FEATURES), None, FixedModel([0.9]), 0.5, 0.2, 0.9, {}, "t")
    bundle.update(overrides)
    return bundle


def test_bundle_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "m.joblib"
    joblib.dump(_bundle(), path)

    splitter = PairwiseSplitter.load(path)
    hybrid = HybridSplitter.load(path)

    assert (
        splitter.threshold == 0.5
        and splitter.feature_names == Variant("a", drop=COMPANY_FEATURES).feature_names
    )
    assert (hybrid.veto_threshold, hybrid.strong_threshold) == (0.2, 0.9)
    assert hybrid.pairwise.feature_names == splitter.feature_names


def test_bundle_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.joblib")

    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"not a joblib file")
    with pytest.raises(SplitterModelError, match="cannot read"):
        load_bundle(garbage)

    cases = {
        "version 1": _bundle(version=1),  # the phase 4 format
        "unknown": _bundle(feature_names=["x"]),
        "no vectoriser": _bundle(feature_names=list(BASE_FEATURES)),
    }
    for message, bundle in cases.items():
        path = tmp_path / f"{message}.joblib"
        joblib.dump(bundle, path)
        with pytest.raises(SplitterModelError, match=message):
            PairwiseSplitter.load(path)
        with pytest.raises(SplitterModelError, match=message):
            HybridSplitter.load(path)


@pytest.mark.parametrize("method", ["pairwise", "hybrid"])
def test_old_bundle_falls_back_to_rules(
    sec_settings: Settings, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    settings = sec_settings.model_copy(update={"split": SplitSettings(method=method)})
    path = model_path(settings)
    path.parent.mkdir(parents=True)
    joblib.dump({"version": 1, "feature_names": list(BASE_FEATURES), "threshold": 0.5}, path)

    with caplog.at_level(logging.WARNING):
        splitter = get_splitter(settings)

    assert isinstance(splitter, RulesSplitter)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and f"split method {method}" in warnings[0] and "version 1" in warnings[0]


def test_get_splitter_loads_hybrid(sec_settings: Settings) -> None:
    settings = sec_settings.model_copy(update={"split": SplitSettings(method="hybrid")})
    path = model_path(settings)
    path.parent.mkdir(parents=True)
    joblib.dump(_bundle(), path)
    splitter = get_splitter(settings)
    assert isinstance(splitter, HybridSplitter) and splitter.method == "hybrid"


def test_single_page_packet_is_one_document() -> None:
    splitter = PairwiseSplitter(vectorizer=None, model=None, threshold=0.5)
    assert splitter.predict_starts([page(0, "only page")]) == [0]
    assert splitter.predict_starts([]) == []


def test_exhibit_label_features_use_the_lookback() -> None:
    pages = [
        page(0, "Exhibit 19", FILLER),
        page(1, "Exhibit 19", FILLER),  # running header
        page(2, "Body", FILLER),  # unlabelled page inside the exhibit
        page(3, "Exhibit 19", FILLER),  # still the same exhibit
        page(4, "Exhibit 31.1", FILLER),
        page(5, "Exhibit 31.2", FILLER),  # same family, new document
    ]
    table = pair_table(pages)
    same = table[:, ALL_FEATURES.index("signal_exhibit_label_same")].tolist()
    changed = table[:, ALL_FEATURES.index("signal_exhibit_label_changed")].tolist()
    header = table[:, ALL_FEATURES.index("signal_exhibit_header")].tolist()

    assert same == [1.0, 0.0, 1.0, 0.0, 0.0]  # pages 1..5
    assert changed == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert header == [1.0, 0.0, 1.0, 1.0, 1.0]
    assert rules_start_flags(pages) == [True, False, False, False, True, True]
    features = pair_features(pages[0], pages[1], 0.0)
    assert features["signal_exhibit_label_same"] == 1.0 and features["signal_exhibit_label_changed"] == 0.0
