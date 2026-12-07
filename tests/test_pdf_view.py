"""PDF rendering: pages, thumbnails and the highlight box."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image

from demo_support import app_import

pdf_view = app_import("components.pdf_view")

WHITE = (255, 255, 255)


def _blank_pdf(path: Path, pages: int = 2) -> Path:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=300, height=400)
    doc.save(path)
    doc.close()
    return path


def test_page_image_draws_the_box(tmp_path: Path) -> None:
    path = _blank_pdf(tmp_path / "a.pdf")
    plain = pdf_view.page_image(path, 1, zoom=2.0)
    assert plain.size == (600, 800)
    assert plain.getpixel((150, 120)) == WHITE

    boxed = pdf_view.page_image(path, 1, zoom=2.0, bbox=[50, 50, 100, 70])
    inside = boxed.getpixel((150, 120))  # centre of the box at zoom 2
    assert inside != WHITE and inside[2] < inside[0]  # yellow/orange tint
    edge = boxed.getpixel((98, 98))  # on the outline: (x0*2 - pad, y0*2 - pad) plus 1
    assert edge[0] > 200 and edge[2] < 60
    assert boxed.getpixel((20, 20)) == WHITE
    assert boxed.getpixel((300, 300)) == WHITE


def test_thumbnail_and_border(tmp_path: Path) -> None:
    path = _blank_pdf(tmp_path / "b.pdf")
    png = pdf_view.thumbnail_png(str(path), 2)
    thumb = pdf_view.bordered_thumb(png, "#2563eb", width=4)
    assert thumb.size == (60 + 8, 80 + 8)
    assert thumb.getpixel((0, 0)) == (0x25, 0x63, 0xEB)
    assert pdf_view.page_count(str(path)) == 2


def test_draw_box_returns_a_copy() -> None:
    image = Image.new("RGB", (100, 100), WHITE)
    boxed = pdf_view.draw_box(image, [10, 10, 20, 20], zoom=1.0)
    assert image.getpixel((15, 15)) == WHITE
    assert boxed.getpixel((15, 15)) != WHITE


def test_pdf_bytes(tmp_path: Path) -> None:
    path = _blank_pdf(tmp_path / "c.pdf", 1)
    assert pdf_view.pdf_bytes(str(path)) == path.read_bytes()
