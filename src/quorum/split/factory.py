"""Pick the configured splitter (settings.split.method), falling back to the rules when needed."""

from __future__ import annotations

import logging

from quorum.config import ConfigError, Settings
from quorum.split.base import Splitter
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


def get_splitter(settings: Settings) -> Splitter:
    """rules, pairwise (rules with one WARNING if the model is missing or unusable) or llm."""
    method = settings.split.method
    if method == "pairwise":
        path = model_path(settings)
        try:
            return PairwiseSplitter.load(path)
        except FileNotFoundError:
            logger.warning(
                "split method pairwise: model %s not found (run train-splitter); using the rules splitter",
                path,
            )
        except SplitterModelError as exc:
            logger.warning("split method pairwise: %s; using the rules splitter", exc)
        return RulesSplitter()
    if method == "llm":
        return LlmSplitter(settings)
    return RulesSplitter()
