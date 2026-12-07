"""Pick the configured splitter (settings.split.method), falling back to the rules when needed."""

from __future__ import annotations

import logging

from quorum.config import ConfigError, Settings
from quorum.split.base import Splitter
from quorum.split.hybrid import HybridSplitter
from quorum.split.llm import LlmSplitter
from quorum.split.pairwise import PairwiseSplitter, SplitterModelError, model_path
from quorum.split.rules import RulesSplitter

logger = logging.getLogger(__name__)


def check_processed_dir(settings: Settings) -> None:
    """Split documents are stored relative to data_dir, so processed_dir must be inside it."""
    data_dir = settings.paths.data_dir.resolve()
    processed_dir = settings.paths.processed_dir.resolve()
    if processed_dir == data_dir or not processed_dir.is_relative_to(data_dir):
        raise ConfigError(
            f"paths.processed_dir ({processed_dir}) must be a folder inside paths.data_dir ({data_dir})"
        )


def _load_model_splitter(settings: Settings, method: str) -> Splitter:
    """PairwiseSplitter or HybridSplitter from the model file, else RulesSplitter with one WARNING."""
    path = model_path(settings)
    loader = HybridSplitter if method == "hybrid" else PairwiseSplitter
    try:
        return loader.load(path)
    except FileNotFoundError:
        logger.warning(
            "split method %s: model %s not found (run train-splitter); using the rules splitter", method, path
        )
    except SplitterModelError as exc:
        logger.warning("split method %s: %s; using the rules splitter", method, exc)
    return RulesSplitter()


def get_splitter(settings: Settings) -> Splitter:
    """rules; pairwise or hybrid (rules with one WARNING if the model is missing or unusable); or llm."""
    method = settings.split.method
    if method in ("pairwise", "hybrid"):
        return _load_model_splitter(settings, method)
    if method == "llm":
        return LlmSplitter(settings)
    return RulesSplitter()
