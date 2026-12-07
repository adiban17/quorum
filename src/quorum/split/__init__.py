"""Packet splitting into individual documents. Never reads ground truth; see quorum.eval for that."""

from quorum.split.factory import check_processed_dir, get_splitter

__all__ = ["check_processed_dir", "get_splitter"]
