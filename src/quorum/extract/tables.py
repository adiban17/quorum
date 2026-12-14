"""Read a financial statement page as rows of (label, numeric cells by column) with header years per column.

page.find_tables() is tried first; when it finds nothing usable, words within LINE_TOLERANCE points of each
other vertically are grouped into lines, the trailing numeric tokens of each line are its cells, and the text to
their left is the label. Cells are assigned to columns clustered by their right edge.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import pymupdf

from quorum.extract.normalize import DASHES, parse_number

logger = logging.getLogger(__name__)

LINE_TOLERANCE = 3.0  # points: words whose vertical centres are this close share a line
COLUMN_TOLERANCE = 12.0  # points: right edges this close belong to one column
YEAR_DISTANCE = 60.0  # points: a header year further than this from every column is ignored
MIN_USABLE_ROWS = 3
MIN_COLUMN_SHARE = 0.2  # a column needs at least this share of the fullest column's cells (stray text numbers don't)
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_PREFIX_TOKENS = frozenset({"$", "(", "$(", "($"})
_SUFFIX_TOKENS = frozenset({")", ")%", "%"})

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Cell:
    text: str  # as printed with $ and spaces removed, e.g. "(1,234)", "391,035", "6.08", "—"
    rect: Rect
    column: int


@dataclass
class TableRow:
    label: str
    label_rect: Rect | None
    cells: dict[int, Cell]
    y0: float
    y1: float
    text: str  # the whole line, label and cells

    def cell(self, column: int) -> Cell | None:
        return self.cells.get(column)


@dataclass
class ParsedTable:
    rows: list[TableRow] = field(default_factory=list)
    column_centres: list[float] = field(default_factory=list)  # x centre per column, left to right
    column_years: dict[int, int] = field(default_factory=dict)
    column_counts: list[int] = field(default_factory=list)  # cells per column
    source: str = "words"  # "find_tables" | "words"

    def row_at(self, y: float) -> TableRow | None:
        """The row whose vertical band contains y (with LINE_TOLERANCE slack), the closest one if several."""
        inside = [r for r in self.rows if r.y0 - LINE_TOLERANCE <= y <= r.y1 + LINE_TOLERANCE]
        return min(inside, key=lambda r: abs((r.y0 + r.y1) / 2 - y)) if inside else None


@dataclass
class _Piece:
    text: str
    rect: Rect


@dataclass
class _Line:
    pieces: list[_Piece]
    label: str = ""
    label_rect: Rect | None = None
    numbers: list[_Piece] = field(default_factory=list)  # merged numeric groups, left to right

    @property
    def y0(self) -> float:
        return min(p.rect[1] for p in self.pieces)

    @property
    def y1(self) -> float:
        return max(p.rect[3] for p in self.pieces)

    @property
    def text(self) -> str:
        return " ".join(p.text for p in self.pieces)


def _union(rects: Sequence[Rect]) -> Rect:
    return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))


def is_numeric_text(text: str) -> bool:
    """A cell value: a number (any sign/format parse_number accepts) or a lone dash."""
    stripped = text.replace("$", "").strip()
    return stripped in DASHES or parse_number(text) is not None


# Number-shaped text that may not parse, such as a value cut off at the page edge ("35,6"): still a cell, so the
# numbers before it are not pulled into the label.
_NUMBER_SHAPED_RE = re.compile(r"^\(?\$?\(?\d(?:[\d,.]*\d)?\)?$")  # ends in a digit: "30," (a date) is not one


def _cell_like(text: str) -> bool:
    return is_numeric_text(text) or bool(_NUMBER_SHAPED_RE.match(text.strip()))


def _clean(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("$", "")


def _merge_numeric(pieces: list[_Piece]) -> list[tuple[_Piece, bool]]:
    """Merge "$", "(" and ")" pieces into their neighbouring number; flag each result as numeric or not."""
    out: list[tuple[_Piece, bool]] = []
    index = 0
    while index < len(pieces):
        piece = pieces[index]
        text = piece.text.strip()
        if text in _PREFIX_TOKENS and index + 1 < len(pieces) and _cell_like(pieces[index + 1].text):
            nxt = pieces[index + 1]
            merged = _Piece(text + nxt.text.strip(), _union([piece.rect, nxt.rect]))
            out.append((merged, True))
            index += 2
            continue
        if text in _SUFFIX_TOKENS and out and out[-1][1]:
            previous = out[-1][0]
            out[-1] = (_Piece(previous.text + text, _union([previous.rect, piece.rect])), True)
            index += 1
            continue
        if text == "$":  # a dollar sign before a dash or at the end of a line
            index += 1
            continue
        out.append((piece, _cell_like(text)))
        index += 1
    return out


def _split_line(line: _Line) -> None:
    """Trailing numeric groups become the line's numbers; everything to their left is its label."""
    merged = _merge_numeric(line.pieces)
    cut = len(merged)
    while cut > 0 and merged[cut - 1][1]:
        cut -= 1
    label_pieces = [p for p, _ in merged[:cut]]
    line.label = " ".join(p.text for p in label_pieces).strip()
    line.label_rect = _union([p.rect for p in label_pieces]) if label_pieces else None
    line.numbers = [_Piece(_clean(p.text), p.rect) for p, _ in merged[cut:]]


def _cluster(edges: Sequence[float]) -> list[float]:
    """Right edges clustered within COLUMN_TOLERANCE, as their mean, sorted. A cluster is a column when it has at
    least 2 edges and MIN_COLUMN_SHARE of the fullest cluster's edges."""
    clusters: list[list[float]] = []
    for edge in sorted(edges):
        if clusters and edge - sum(clusters[-1]) / len(clusters[-1]) <= COLUMN_TOLERANCE:
            clusters[-1].append(edge)
        else:
            clusters.append([edge])
    fullest = max((len(c) for c in clusters), default=0)
    return [sum(c) / len(c) for c in clusters if len(c) >= max(2, MIN_COLUMN_SHARE * fullest)]


def _is_year_piece(piece: _Piece) -> bool:
    return bool(YEAR_RE.fullmatch(piece.text.strip().rstrip(",")))


def _is_header_line(line: _Line) -> bool:
    """Column headings: only years, or at least two years ("... fiscal years ended June 30 2026 2025 2024")."""
    years = sum(1 for p in line.numbers if _is_year_piece(p))
    return bool(line.numbers) and (years == len(line.numbers) or years >= 2)


def _build(lines: list[_Line], source: str) -> ParsedTable:
    for line in lines:
        _split_line(line)
    data_lines = [ln for ln in lines if ln.numbers and not _is_header_line(ln)]
    edges = [p.rect[2] for ln in data_lines for p in ln.numbers]
    columns = _cluster(edges)
    table = ParsedTable(source=source)
    if not columns:
        table.rows = [
            TableRow(ln.label or ln.text, ln.label_rect, {}, ln.y0, ln.y1, ln.text) for ln in lines if ln.pieces
        ]
        return table

    centres: dict[int, list[float]] = {i: [] for i in range(len(columns))}
    data_ids = {id(ln) for ln in data_lines}
    for line in lines:
        cells: dict[int, Cell] = {}
        label_extra: list[_Piece] = []
        # A header line (years) gets no cells: its years head the columns.
        numbers = line.numbers if id(line) in data_ids else []
        for position, piece in enumerate(numbers):
            nearest = min(range(len(columns)), key=lambda i: abs(columns[i] - piece.rect[2]))
            if abs(columns[nearest] - piece.rect[2]) > COLUMN_TOLERANCE or nearest in cells:
                if position == len(label_extra):  # a leading stray number belongs to the label ("due 2030")
                    label_extra.append(piece)
                continue
            cells[nearest] = Cell(piece.text, piece.rect, nearest)
            centres[nearest].append((piece.rect[0] + piece.rect[2]) / 2)
        label = " ".join([line.label, *(p.text for p in label_extra)]).strip()
        label_rects = [r for r in [line.label_rect, *(p.rect for p in label_extra)] if r is not None]
        table.rows.append(
            TableRow(label, _union(label_rects) if label_rects else None, cells, line.y0, line.y1, line.text)
        )
    table.column_centres = [
        sum(centres[i]) / len(centres[i]) if centres[i] else columns[i] - 15 for i in range(len(columns))
    ]
    table.column_counts = [len(centres[i]) for i in range(len(columns))]
    table.column_years = _header_years(lines, data_lines, table.column_centres)
    return table


def _header_years(lines: list[_Line], data_lines: list[_Line], centres: list[float]) -> dict[int, int]:
    """Years printed above the first data row (a labelled line with numbers in at least two columns, or one when
    the table has a single column), each given to the nearest column centre. When a column gets years from several
    header lines, the line closest to the data wins."""
    needed = min(2, len(centres))
    first_data = next((ln for ln in data_lines if ln.label and len(ln.numbers) >= needed), None)
    if first_data is None:
        return {}
    years: dict[int, tuple[float, int]] = {}
    for line in lines:
        if line.y1 > first_data.y0 + LINE_TOLERANCE:
            continue
        for piece in line.pieces:
            if not _is_year_piece(piece):
                continue
            centre = (piece.rect[0] + piece.rect[2]) / 2
            nearest = min(range(len(centres)), key=lambda i: abs(centres[i] - centre))
            if abs(centres[nearest] - centre) > YEAR_DISTANCE:
                continue
            if nearest not in years or line.y0 > years[nearest][0]:
                years[nearest] = (line.y0, int(piece.text.strip().rstrip(",")))
    return {column: year for column, (_y, year) in sorted(years.items())}


def _word_lines(page: pymupdf.Page) -> list[_Line]:
    words = sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list[tuple]] = []
    centre = None
    for word in words:
        y = (word[1] + word[3]) / 2
        if lines and centre is not None and abs(y - centre) <= LINE_TOLERANCE:
            lines[-1].append(word)
        else:
            lines.append([word])
            centre = y
    return [
        _Line([_Piece(w[4], (w[0], w[1], w[2], w[3])) for w in sorted(line, key=lambda w: w[0])])
        for line in lines
    ]


def _table_lines(page: pymupdf.Page) -> list[_Line] | None:
    """Lines from the biggest page.find_tables() table, or None when no table is usable."""
    try:
        found = page.find_tables()
    except (RuntimeError, ValueError, IndexError, ZeroDivisionError) as exc:  # odd pages; words still work
        logger.debug("find_tables failed on page %s: %s", page.number + 1, exc)
        return None
    best: list[_Line] | None = None
    best_rows = 0
    page_words = page.get_text("words")
    for table in found.tables:
        lines: list[_Line] = []
        merged_rows = False
        for row in table.rows:
            pieces = []
            row_centres: list[float] = []
            for rect in row.cells:
                if rect is None:
                    continue
                # Words whose centre lies in the cell: a clip would cut a number that overhangs the table's edge.
                x0, y0, x1, y1 = rect
                words = [
                    w for w in page_words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1
                ]
                text = " ".join(w[4] for w in sorted(words, key=lambda w: (w[1], w[0])))
                if not text:
                    continue
                centres = [(w[1] + w[3]) / 2 for w in words]
                row_centres += centres
                numeric = sum(1 for w in words if is_numeric_text(w[4]))
                if max(centres) - min(centres) > 2 * LINE_TOLERANCE and numeric:
                    merged_rows = True  # a cell holding numbers from several printed lines: not a real grid
                if numeric > 1:
                    merged_rows = True
                pieces.append(_Piece(text, tuple(rect)))  # type: ignore[arg-type]
            if row_centres and max(row_centres) - min(row_centres) > 2 * LINE_TOLERANCE:
                merged_rows = True  # a label from one printed line paired with numbers from another
            if pieces:
                lines.append(_Line(pieces))
        if merged_rows:
            continue
        usable = 0
        for line in lines:
            probe = _Line(list(line.pieces))
            _split_line(probe)
            if probe.label and probe.numbers and any(parse_number(p.text) is not None for p in probe.numbers):
                usable += 1
        if usable >= MIN_USABLE_ROWS and usable > best_rows:
            best, best_rows = lines, usable
    if best is None:
        return None
    # Lines above the table (titles, years) and below it (EPS rows a table finder left out) come from the page's
    # words and share the table's columns.
    top = min(line.y0 for line in best)
    bottom = max(line.y1 for line in best)
    words = _word_lines(page)
    return [ln for ln in words if ln.y1 < top - 1] + best + [ln for ln in words if ln.y0 > bottom + 1]


def read_table(page: pymupdf.Page) -> ParsedTable:
    """The page as a ParsedTable: find_tables() when it gives a usable table, else words grouped into lines."""
    lines = _table_lines(page)
    if lines is not None:
        return _build(lines, "find_tables")
    return _build(_word_lines(page), "words")
