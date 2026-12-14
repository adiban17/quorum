"""Ground truth stays in quorum.eval: split/ and pipeline/ code never references manifest.jsonl."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "quorum"
PIPELINE_PACKAGES = ("split", "pipeline", "classify")


def _python_files(package: str) -> list[Path]:
    files = sorted((SRC / package).rglob("*.py"))
    assert files, f"no files found under {SRC / package}"
    return files


@pytest.mark.parametrize("package", PIPELINE_PACKAGES)
def test_pipeline_code_never_mentions_the_manifest(package: str) -> None:
    offenders = [
        str(path.relative_to(SRC))
        for path in _python_files(package)
        if "manifest" in path.read_text(encoding="utf-8").lower()
    ]
    assert offenders == []


@pytest.mark.parametrize("package", PIPELINE_PACKAGES)
def test_pipeline_code_never_imports_eval(package: str) -> None:
    for path in _python_files(package):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n == "quorum.eval" or n.startswith("quorum.eval.") for n in names), path


def test_training_and_evaluation_read_the_manifest_through_quorum_eval() -> None:
    for name in ("split_data.py",):
        text = (SRC / "eval" / name).read_text(encoding="utf-8")
        assert "load_manifest" in text
    for name in ("train_splitter.py", "split_eval.py", "train_classifier.py", "classify_eval.py"):
        text = (SRC / "eval" / name).read_text(encoding="utf-8")
        assert "quorum.eval.split_data" in text
