"""Smoke test: the quorum package imports."""

import quorum


def test_import() -> None:
    assert quorum is not None
    assert True
