"""Render PDF pages with PyMuPDF and draw an extraction box with PIL. Renders are cached by (path, page, zoom)."""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

PAGE_ZOOM = 2.0
THUMB_ZOOM = 0.2
BOX_FILL = (255, 196, 0, 80)
BOX_OUTLINE = (234, 88, 12, 255)
BOX_WIDTH = 3
BOX_PAD = 3


@st.cache_data(show_spinner=False, max_entries=512)
def page_png(path: str, page_no: int, zoom: float) -> bytes:
    """PNG bytes of a 1-based page at a zoom factor."""
    with pymupdf.open(path) as doc:
        pixmap = doc[page_no - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pixmap.tobytes("png")


@st.cache_data(show_spinner=False, max_entries=64)
def page_count(path: str) -> int:
    with pymupdf.open(path) as doc:
        return doc.page_count


def thumbnail_png(path: str, page_no: int) -> bytes:
    return page_png(path, page_no, THUMB_ZOOM)


def draw_box(image: Image.Image, bbox: Sequence[float], zoom: float) -> Image.Image:
    """A copy of image with bbox (PDF points, [x0, y0, x1, y1]) highlighted at the given zoom."""
    x0, y0, x1, y1 = (float(v) * zoom for v in bbox)
    rect = (x0 - BOX_PAD, y0 - BOX_PAD, x1 + BOX_PAD, y1 + BOX_PAD)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle(rect, fill=BOX_FILL, outline=BOX_OUTLINE, width=BOX_WIDTH)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def page_image(
    path: str | Path, page_no: int, zoom: float = PAGE_ZOOM, bbox: Sequence[float] | None = None
) -> Image.Image:
    """A page as a PIL image, with bbox highlighted when given."""
    image = Image.open(io.BytesIO(page_png(str(path), page_no, zoom))).convert("RGB")
    return draw_box(image, bbox, zoom) if bbox else image


def bordered_thumb(png: bytes, colour: str, width: int = 4) -> Image.Image:
    """A thumbnail with a coloured border (the colour of the document the page belongs to)."""
    return ImageOps.expand(Image.open(io.BytesIO(png)).convert("RGB"), border=width, fill=colour)


@st.cache_data(show_spinner=False, max_entries=64)
def pdf_bytes(path: str) -> bytes:
    return Path(path).read_bytes()
