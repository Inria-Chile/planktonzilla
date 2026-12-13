"""
(c) Inria

apply_taxonomy_curation.py
==========================
Apply a manually curated sheet to ``planktonzilla_taxonomy.csv``.

Why this exists
---------------
The taxonomy table is curated by hand: the team reviews it as a spreadsheet and hands the
corrected sheet back. Such a sheet is rarely the whole table (the team's manual curation of
2026-12-12 reviewed 2,006 of its 2,358 rows, every one of them living in the sheet, and left 14
living rows out; KI-33, KI-34), it may carry working columns the table does not have, and a
spreadsheet does not preserve the file's serialisation. Replacing the CSV with an export of the
sheet would therefore drop rows and rewrite every byte of the rest. This module *applies* the
sheet instead, by the four rules below, and leaves untouched everything the sheet says nothing
about.

Rules
-----
    R1  A sheet row replaces the table row with the same ``(Dataset, Raw_Labels)``: every cell
        is taken from the sheet as it stands. Only ``Raw_Labels`` keeps the table's bytes,
        because it is the class-directory name ``build_taxonomy_lookup`` joins on; a no-break
        space (U+00A0) in the sheet's key matches a plain space.
    R2  A table row the sheet does not contain keeps its row-level cells: the key,
        ``proposed_label``, ``plankton``, ``living``, ``root_class``, ``qualifier`` and
        ``ecotaxa_ID``.
    R3  Lineage (``Kingdom`` .. ``Species``) and the four authority identifiers are properties
        of the ``proposed_label``, not of the row. A kept row whose label the sheet contains
        therefore follows the sheet's lineage and identifiers for that label, blanks included:
        an identifier the team removed from a label is removed from every row of it. A kept
        row whose label the sheet does not contain is copied byte for byte.
    R4  A column that exists only in the sheet is not written. It is reported.

The sheet has to be unambiguous: its keys unique and all present in the table, every table
column present, a label, both flags and a ``root_class`` on every row, and one lineage and one
set of identifiers per label. Anything else raises :class:`CurationError` — the tool never
guesses, and never adds, drops or reorders a row.

Serialisation is the table's own: row order, LF, ``csv.QUOTE_MINIMAL``, booleans as
``True``/``False``, numeric identifiers as ``X.0`` (KI-12), ``ecotaxa_ID`` without decimals
(one identifier or a ``;``-separated list). A row no rule changes is copied byte for byte, so
applying the same sheet a second time changes nothing.

One thing the rules cannot settle is reported instead of decided. A row outside the sheet
keeps its own ``proposed_label`` (R2), so when the sheet moves all of its rows away from a
label, the unreviewed rows still carrying that label stay behind; the summary counts them, for
the team to look at.

After a run
-----------
The table is pinned from several sides, and each pin is meant to be re-examined rather than
bulk-updated: re-harvest the authority snapshot and regenerate the findings
(``pz_verify_taxonomy --refresh-snapshot``, then ``--report``), re-adjudicate both waiver files
(``AUTHORITY_WAIVERS.json``, ``LABEL_CONSISTENCY_WAIVERS.json``), and re-measure the numbers
that ``KNOWN_ISSUES.md`` records and that the tests pin: ``tests/test_taxonomy_*.py``,
``test_frepj_taxonomy_coverage.py`` with its digest in
``tests/fixtures/frepj/pre_frepj_taxonomy.sha256``, ``test_daplankton_taxonomy_coverage.py``,
``test_tara_pacific_taxonomy.py`` and ``test_sankey.py``.

Usage:
    pz_apply_curation SHEET                       # dry run: report what would change
    pz_apply_curation SHEET --write               # rewrite the CSV in place
    pz_apply_curation SHEET --changes log.tsv     # also write the cell-level change log
    python -m planktonzilla.planktonzilla_dataset.utils.apply_taxonomy_curation SHEET

``SHEET`` is the ``.xlsx`` workbook itself (read with ``openpyxl``, which is in this project's
``dev`` dependency group and is imported only when a workbook is given) or a UTF-8 CSV export
of it. Without ``--write`` the table is not touched.
"""

import argparse
import csv
import io
import os
import shutil
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from planktonzilla.planktonzilla_dataset.constants import DEFAULT_TAXONOMY_CSV_FILENAME, ID_NUM_COLS, TAXONOMY_RANKS

KEY_COLS = ("Dataset", "Raw_Labels")
LABEL_COL = "proposed_label"
BOOL_COLS = ("plankton", "living")
ECOTAXA_COL = "ecotaxa_ID"
AUTHORITY_ID_COLS = ("wikidata_ID", *ID_NUM_COLS)
# What R3 treats as a property of the label rather than of the row.
LABEL_LEVEL_COLS = (*TAXONOMY_RANKS, *AUTHORITY_ID_COLS)
# Cells no row of the table leaves blank: a sheet row that does was cut short or cleared by accident.
REQUIRED_COLS = (LABEL_COL, *BOOL_COLS, "root_class")

CHANGE_LOG_HEADER = ("source", "Dataset", "Raw_Labels", "column", "old", "new")
FROM_SHEET = "sheet"  # R1: the row is in the sheet
FROM_LABEL = "propagated"  # R3: the row is not, but its label is

_SHEET_DELIMITERS = (",", ";", "\t")
_NBSP = "\xa0"
# What a spreadsheet shows in a cell whose formula failed: never a value anyone curated.
_SPREADSHEET_ERRORS = frozenset({"#N/A", "#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#NUM!", "#NULL!"})
# Unicode categories of characters that do not show: controls (every kind of line break among them),
# format characters (zero-width space, soft hyphen, byte-order mark), line and paragraph separators,
# lone surrogates. Spaces other than U+0020 (category Zs) are refused alongside them.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})


class CurationError(ValueError):
    """The sheet cannot be applied to the table without guessing."""


@dataclass(frozen=True)
class CurationResult:
    """Outcome of :func:`apply_curation`.

    Attributes:
        text: The curated table, serialised and ready to be written.
        changes: One ``(source, Dataset, Raw_Labels, column, old, new)`` tuple per changed
            cell, in table order; ``source`` is ``sheet`` (R1) or ``propagated`` (R3).
        n_rows: Data rows in the table (the same before and after).
        n_sheet_rows: Rows the sheet supplied (R1).
        n_sheet_rows_identical: How many of those already matched the table.
        n_kept_rows: Rows the sheet does not contain (R2).
        n_propagated_rows: How many of those changed because their label did (R3).
        sheet_only_columns: Columns of the sheet that were not written (R4).
        left_behind: ``(label, rows)`` for every label the sheet moved all of its rows away
            from while rows outside the sheet still carry it, most rows first, then by name.
            Those rows are untouched (R2); whether they should follow is the team's call, not
            the tool's.
    """

    text: str
    changes: tuple[tuple[str, str, str, str, str, str], ...]
    n_rows: int
    n_sheet_rows: int
    n_sheet_rows_identical: int
    n_kept_rows: int
    n_propagated_rows: int
    sheet_only_columns: tuple[str, ...] = field(default=())
    left_behind: tuple[tuple[str, int], ...] = field(default=())

    @property
    def n_changed_rows(self) -> int:
        """Rows with at least one changed cell."""
        return len({(change[1], change[2]) for change in self.changes})

    def changed_cells_by_column(self) -> dict[str, int]:
        """Changed cells per column, most frequent first."""
        return dict(Counter(change[3] for change in self.changes).most_common())

    def summary(self) -> str:
        """Human-readable account of what the run did."""
        lines = [
            f"{self.n_rows} rows: {self.n_sheet_rows} from the sheet "
            f"({self.n_sheet_rows_identical} already identical), {self.n_kept_rows} not in the sheet "
            f"({self.n_propagated_rows} of them follow a corrected label).",
            f"{len(self.changes)} cells changed on {self.n_changed_rows} rows.",
        ]
        lines += [f"  {column}: {count}" for column, count in self.changed_cells_by_column().items()]
        lines += [f"Sheet-only column not written: {column}" for column in self.sheet_only_columns]
        if self.left_behind:
            listing = ", ".join(f"{label} ({count})" for label, count in self.left_behind)
            lines.append(
                f"{sum(count for _, count in self.left_behind)} rows not in the sheet keep a label "
                f"the sheet moved all of its rows away from: {listing}."
            )
        return "\n".join(lines)


# ── Serialisation ──────────────────────────────────────────────────────────────────────────
def serialise_row(fields: list[str]) -> str:
    """Serialise one row the way the table is stored: LF-terminated, minimal quoting.

    Args:
        fields: The row's cells, already rendered as text.

    Returns:
        One line of CSV, line terminator included.
    """
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL).writerow(fields)
    return buffer.getvalue()


def _whole_number(column: str, value: object) -> int | None:
    """Read a cell that has to hold a whole number, however the sheet typed it.

    A spreadsheet hands the same identifier back as ``1248``, ``1248.0`` or ``"1248"``
    depending on the cell format and the export, so all three are accepted. ``None`` means
    the cell is blank.

    Raises:
        CurationError: The cell is neither blank nor a positive whole number.
    """
    if isinstance(value, bool):
        raise CurationError(f"{column}: {value!r} is not an identifier")
    if isinstance(value, float):
        if not value.is_integer():
            raise CurationError(f"{column}: {value!r} is not a whole number")
        number = int(value)
    elif isinstance(value, int):
        number = value
    else:
        text = str(value).strip()
        if not text:
            return None
        digits = text.removesuffix(".0")
        if not (digits.isascii() and digits.isdigit()):
            raise CurationError(f"{column}: {value!r} is not a whole number")
        number = int(digits)
    if number <= 0:
        raise CurationError(f"{column}: {value!r} is not a positive identifier")
    return number


def _text(column: str, value: object) -> str:
    """Take a text cell as it is, refusing what would not read back the way it looks."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise CurationError(f"{column}: {value!r} is a {type(value).__name__}, not text")
    if isinstance(value, float):
        if not value.is_integer():
            raise CurationError(f"{column}: unexpected number {value!r}")
        return str(int(value))
    text = str(value)
    if text in _SPREADSHEET_ERRORS:
        raise CurationError(f"{column}: {text!r} is a spreadsheet error, not a value")
    if text != text.strip():
        raise CurationError(f"{column}: {text!r} has leading or trailing whitespace")
    for character in text:
        category = unicodedata.category(character)
        if category in _INVISIBLE_CATEGORIES or (category == "Zs" and character != " "):
            raise CurationError(f"{column}: {text!r} holds the invisible character U+{ord(character):04X}")
    return text


def serialise_cell(column: str, value: object) -> str:
    """Render one sheet cell the way the table stores that column.

    Types are checked where the serialisation depends on them: the boolean columns, the
    numeric identifiers (stored as ``X.0``, KI-12) and ``ecotaxa_ID`` (stored without
    decimals, one identifier or a ``;``-separated list). Every other cell is text, taken as
    it is.

    Args:
        column: Name of the table column the cell belongs to.
        value: The cell as the sheet reader returned it (``None`` for a blank cell).

    Returns:
        The text to write to the CSV.

    Raises:
        CurationError: The value cannot be stored in that column without guessing — an
            identifier that is not a positive whole number, an unrecognised boolean, a date
            or a spreadsheet error where text is expected, or text carrying whitespace that
            does not show (leading, trailing, a line break, a tab, a no-break or zero-width
            space, ...).
    """
    if value is None:
        return ""
    if column in BOOL_COLS:
        text = str(value).strip().lower()
        if not text:
            return ""
        if text not in ("true", "false"):
            raise CurationError(f"{column}: {value!r} is neither True nor False")
        return "True" if text == "true" else "False"
    if column in ID_NUM_COLS:
        number = _whole_number(column, value)
        return "" if number is None else f"{number}.0"
    if column == ECOTAXA_COL:
        if isinstance(value, str) and ";" in value:
            numbers = [_whole_number(column, element) for element in value.split(";")]
            if None in numbers:
                raise CurationError(f"{column}: {value!r} has an empty element")
            return ";".join(str(number) for number in numbers)
        number = _whole_number(column, value)
        return "" if number is None else str(number)
    return _text(column, value)


# ── Reading ────────────────────────────────────────────────────────────────────────────────
def _parse_line(line: str) -> list[str]:
    """Split one physical line of the table into its fields (none for a blank line)."""
    try:
        return next(csv.reader([line]), [])
    except csv.Error as error:
        raise CurationError(f"cannot parse {line!r}: {error}") from error


def parse_table(text: str) -> tuple[list[str], list[tuple[str, dict[str, str]]]]:
    """Split the table into its header and ``(raw line, cells)`` records.

    Every line is required to be in the table's own serialisation, so that a row can later
    be copied byte for byte and a rewritten row cannot differ from its neighbours in anything
    but content.

    Args:
        text: The whole CSV file.

    Returns:
        ``(header, records)``; each record is the raw line and its cells keyed by column.

    Raises:
        CurationError: A line is not canonically serialised (CRLF, non-minimal quoting, a
            field spanning lines, a wrong number of fields), the file starts with a byte-order
            mark or does not end with a line feed, a column the rules need is missing, or two
            rows share a ``(Dataset, Raw_Labels)`` key.
    """
    if not text:
        raise CurationError("the table is empty")
    if text.startswith("\ufeff"):
        raise CurationError("the table starts with a byte-order mark: save it as plain UTF-8")
    # LF is the table's only line end. str.splitlines would also cut a field in two at a form feed, U+2028 and the like.
    lines = [line + "\n" for line in text.split("\n")]
    if lines.pop() != "\n":
        raise CurationError("the table does not end with a line feed")
    header = _parse_line(lines[0])
    if serialise_row(header) != lines[0] or len(set(header)) != len(header):
        raise CurationError("the table's header is not canonically serialised or repeats a column")
    missing = [column for column in (*KEY_COLS, *REQUIRED_COLS, *LABEL_LEVEL_COLS) if column not in header]
    if missing:
        raise CurationError(f"the table lacks the column(s) {missing}")
    records: list[tuple[str, dict[str, str]]] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(lines[1:], start=2):
        fields = _parse_line(line)
        if len(fields) != len(header) or serialise_row(fields) != line:
            raise CurationError(f"table line {number} is not in the table's serialisation: {line!r}")
        cells = dict(zip(header, fields, strict=True))
        key = (cells[KEY_COLS[0]], cells[KEY_COLS[1]])
        if key in seen:
            raise CurationError(f"table line {number} repeats the key {key}")
        seen.add(key)
        records.append((line, cells))
    return header, records


def _is_blank(cell: object) -> bool:
    return cell is None or cell == ""


def _read_xlsx(path: Path, worksheet: str | None) -> list[list[object]]:
    """Read every row of one worksheet, cell values typed as the workbook stores them."""
    try:
        import openpyxl
    except ImportError as error:
        raise CurationError(
            f"reading {path.name} needs openpyxl, which is in this project's dev dependency group "
            "(`uv sync` installs it); or export the sheet as UTF-8 CSV and pass that"
        ) from error
    try:
        # Not read_only: that mode trusts the sheet's recorded dimensions, which some writers get wrong.
        workbook = openpyxl.load_workbook(path, data_only=False)
    except OSError:
        raise
    except Exception as error:  # a damaged workbook fails wherever the damage is: BadZipFile, KeyError, ParseError, ...
        raise CurationError(f"{path.name} is not a readable workbook ({type(error).__name__}: {error})") from error
    if worksheet is None:
        if len(workbook.sheetnames) != 1:
            raise CurationError(f"{path.name} has the worksheets {workbook.sheetnames}: choose one with --worksheet")
        worksheet = workbook.sheetnames[0]
    elif worksheet not in workbook.sheetnames:
        raise CurationError(f"{path.name} has no worksheet {worksheet!r} (it has {workbook.sheetnames})")
    sheet = workbook[worksheet]
    # Only the top-left cell of a merged range holds its value. The others read as blank, and a blank is a value here.
    merged = sorted(str(cell_range) for cell_range in sheet.merged_cells.ranges)
    if merged:
        raise CurationError(f"{path.name}: cells {merged[0]} are merged; unmerge them and fill in every row")
    rows: list[list[object]] = []
    for row in sheet.iter_rows():
        for cell in row:
            if cell.data_type == "f":
                raise CurationError(f"{path.name}: cell {cell.coordinate} holds a formula; paste the sheet as values")
        rows.append([cell.value for cell in row])
    return rows


def _read_delimited(path: Path) -> list[list[object]]:
    """Read a CSV export of the sheet; the delimiter is the one that splits the key columns apart."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise CurationError(f"{path.name} is not UTF-8: export the sheet as 'CSV UTF-8'") from error
    if not text.strip():
        raise CurationError(f"{path.name} is empty")
    first_line = text.split("\n", 1)[0]
    try:
        fitting = [
            delimiter
            for delimiter in _SHEET_DELIMITERS
            if set(KEY_COLS) <= {cell.strip() for cell in next(csv.reader([first_line], delimiter=delimiter), [])}
        ]
        if len(fitting) != 1:
            raise CurationError(
                f"{path.name}: row 1 has to hold the column names, {list(KEY_COLS)} among them, "
                "separated by commas, semicolons or tabs"
            )
        return [list(row) for row in csv.reader(io.StringIO(text, newline=""), delimiter=fitting[0])]
    except csv.Error as error:
        raise CurationError(f"{path.name} cannot be read as delimited text: {error}") from error


def read_sheet(path: Path, worksheet: str | None = None) -> tuple[list[str], list[list[object]]]:
    """Read a curated sheet from an ``.xlsx`` workbook or from a CSV export of it.

    Nothing is interpreted here: cells are returned as the file holds them. Empty trailing
    rows and columns, which spreadsheets leave behind freely, are dropped, and a row shorter
    than the header is padded with blanks, because an export omits the empty cells a row ends
    with. Rows hidden by a filter are read like any other.

    Args:
        path: The sheet. ``.xlsx``/``.xlsm`` is read with ``openpyxl`` (imported lazily: it is
            a development dependency, not a runtime one); anything else is read as delimited
            UTF-8 text.
        worksheet: Worksheet name, required only when a workbook has more than one.

    Returns:
        ``(header, rows)``. ``rows[i]`` is row ``i + 2`` of the sheet, the header being row 1:
        a blank row inside the data is kept, as a row of blanks, so that every message can
        name the row a person sees. Every row is as long as the header.

    Raises:
        CurationError: The file cannot be read unambiguously — it is empty, row 1 is not a row
            of column names, a row holds a value beyond the last named column, a workbook has
            several worksheets and none was chosen, or it holds a formula or merged cells.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        raw_rows = _read_xlsx(path, worksheet)
    else:
        if worksheet is not None:
            raise CurationError("--worksheet only applies to a workbook")
        raw_rows = _read_delimited(path)
    while raw_rows and all(_is_blank(cell) for cell in raw_rows[-1]):
        raw_rows.pop()
    if not raw_rows:
        raise CurationError(f"{path.name} is empty")
    header_cells = list(raw_rows[0])
    while header_cells and _is_blank(header_cells[-1]):
        header_cells.pop()
    if not header_cells or any(not isinstance(cell, str) or not cell.strip() for cell in header_cells):
        raise CurationError(f"{path.name}: row 1 has to hold the column names, found {list(raw_rows[0])!r}")
    width = len(header_cells)
    rows: list[list[object]] = []
    for number, row in enumerate(raw_rows[1:], start=2):
        beyond = [cell for cell in row[width:] if not _is_blank(cell)]
        if beyond:
            raise CurationError(f"{path.name}: row {number} holds {beyond[0]!r} beyond the last named column")
        rows.append([*row[:width], *[None] * (width - len(row))])
    return [cell.strip() for cell in header_cells], rows


# ── The merge ──────────────────────────────────────────────────────────────────────────────
def _index_sheet(
    table_header: list[str], table_keys: set[tuple[str, str]], sheet_header: list[str], sheet_rows: list[list[object]]
) -> dict[tuple[str, str], dict[str, str]]:
    """Check the sheet against the table and return its rows, serialised, keyed like the table."""
    if len(set(sheet_header)) != len(sheet_header):
        repeated = [column for column, count in Counter(sheet_header).items() if count > 1]
        raise CurationError(f"the sheet repeats the column(s) {repeated}")
    missing = [column for column in table_header if column not in sheet_header]
    if missing:
        raise CurationError(f"the sheet lacks the table column(s) {missing}")
    position = {column: index for index, column in enumerate(sheet_header)}
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for number, row in enumerate(sheet_rows, start=2):
        if len(row) != len(sheet_header):
            raise CurationError(f"sheet row {number} has {len(row)} cells, the header has {len(sheet_header)}")
        if all(_is_blank(cell) for cell in row):
            continue
        dataset, raw_label = (row[position[column]] for column in KEY_COLS)
        if not isinstance(dataset, str) or not isinstance(raw_label, str):
            raise CurationError(f"sheet row {number}: the key ({dataset!r}, {raw_label!r}) is not text")
        key = (dataset, raw_label)
        if key not in table_keys:
            key = (dataset, raw_label.replace(_NBSP, " "))
        if key not in table_keys:
            raise CurationError(f"sheet row {number}: the table has no row {key} (this tool never adds rows)")
        if key in indexed:
            raise CurationError(f"sheet row {number} repeats the key {key}")
        try:
            cells = {column: serialise_cell(column, row[position[column]]) for column in table_header if column != KEY_COLS[1]}
        except CurationError as error:
            raise CurationError(f"sheet row {number} {key}: {error}") from error
        blank = [column for column in REQUIRED_COLS if not cells[column]]
        if blank:
            raise CurationError(f"sheet row {number} {key}: {blank} must not be blank")
        cells[KEY_COLS[1]] = key[1]  # R1: the join key keeps the table's bytes
        indexed[key] = cells
    if not indexed:
        raise CurationError("the sheet has no data rows")
    return indexed


def _label_level_values(indexed: dict[tuple[str, str], dict[str, str]]) -> dict[str, tuple[str, ...]]:
    """Map each label of the sheet to its lineage and authority identifiers (R3)."""
    by_label: dict[str, tuple[str, ...]] = {}
    owner: dict[str, tuple[str, str]] = {}
    for key, cells in indexed.items():
        label = cells[LABEL_COL]
        values = tuple(cells[column] for column in LABEL_LEVEL_COLS)
        if by_label.setdefault(label, values) != values:
            raise CurationError(
                f"the sheet gives the label {label!r} two lineages or sets of identifiers (rows {owner[label]} and {key})"
            )
        owner.setdefault(label, key)
    return by_label


def apply_curation(table_text: str, sheet_header: list[str], sheet_rows: list[list[object]]) -> CurationResult:
    """Apply a curated sheet to the taxonomy table (rules R1-R4 of the module docstring).

    Pure: nothing is read from or written to disk.

    Args:
        table_text: The current ``planktonzilla_taxonomy.csv``, whole.
        sheet_header: Column names of the sheet.
        sheet_rows: Its data rows, as :func:`read_sheet` returns them: each as long as the
            header, a blank row for every blank row of the sheet.

    Returns:
        The curated table and an account of what changed.

    Raises:
        CurationError: The table is not canonically serialised, or the sheet is ambiguous
            (see :func:`parse_table` and the module docstring).
    """
    header, records = parse_table(table_text)
    table_keys = {(cells[KEY_COLS[0]], cells[KEY_COLS[1]]) for _, cells in records}
    indexed = _index_sheet(header, table_keys, sheet_header, sheet_rows)
    by_label = _label_level_values(indexed)

    out_lines = [serialise_row(header)]
    changes: list[tuple[str, str, str, str, str, str]] = []
    n_identical = n_propagated = 0
    labels_before: set[str] = set()  # what the table calls the rows the sheet supplies
    kept_labels: Counter[str] = Counter()  # what it calls the rows the sheet does not
    for line, cells in records:
        key = (cells[KEY_COLS[0]], cells[KEY_COLS[1]])
        label = cells[LABEL_COL]
        if key in indexed:  # R1
            labels_before.add(label)
            new_cells, source = indexed[key], FROM_SHEET
        else:
            kept_labels[label] += 1
            if label not in by_label:  # R2
                out_lines.append(line)
                continue
            new_cells, source = {**cells, **dict(zip(LABEL_LEVEL_COLS, by_label[label], strict=True))}, FROM_LABEL  # R3
        differences = [(column, cells[column], new_cells[column]) for column in header if cells[column] != new_cells[column]]
        if not differences:
            n_identical += source == FROM_SHEET
            out_lines.append(line)
            continue
        n_propagated += source == FROM_LABEL
        out_lines.append(serialise_row([new_cells[column] for column in header]))
        changes += [(source, *key, column, old, new) for column, old, new in differences]

    left_behind = sorted(
        ((label, kept_labels[label]) for label in labels_before - set(by_label) if kept_labels[label]),
        key=lambda item: (-item[1], item[0]),
    )
    return CurationResult(
        text="".join(out_lines),
        changes=tuple(changes),
        n_rows=len(records),
        n_sheet_rows=len(indexed),
        n_sheet_rows_identical=n_identical,
        n_kept_rows=len(records) - len(indexed),
        n_propagated_rows=n_propagated,
        sheet_only_columns=tuple(column for column in sheet_header if column not in header),
        left_behind=tuple(left_behind),
    )


def write_change_log(path: Path, changes: tuple[tuple[str, str, str, str, str, str], ...]) -> None:
    """Write the cell-level change log as tab-separated text, one changed cell per line."""
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(CHANGE_LOG_HEADER)
        writer.writerows(changes)


def replace_file(path: Path, text: str) -> None:
    """Replace an existing file with ``text`` in one step: a write that fails leaves the file as it was."""
    path = Path(path).resolve()
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ── CLI ────────────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Exits ``0`` on success and ``2`` when the sheet cannot be applied; in that case the table is not written.
    """
    parser = argparse.ArgumentParser(
        description="Apply a manually curated sheet to planktonzilla_taxonomy.csv (dry run unless --write).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sheet", type=Path, help="The curated sheet: an .xlsx workbook or a UTF-8 CSV export of it.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_TAXONOMY_CSV_FILENAME, help="Taxonomy table to curate.")
    parser.add_argument("--worksheet", default=None, help="Worksheet name, when the workbook has more than one.")
    parser.add_argument(
        "--write", action="store_true", help="Rewrite --csv in place. Without it nothing is written to the table."
    )
    parser.add_argument("--changes", type=Path, default=None, help="Write the cell-level change log (TSV) to this path.")
    args = parser.parse_args(argv)

    try:
        if args.changes is not None and args.changes.resolve() in (args.csv.resolve(), args.sheet.resolve()):
            raise CurationError("--changes names the table or the sheet: the change log needs a file of its own")
        with args.csv.open(encoding="utf-8", newline="") as handle:
            table_text = handle.read()
        sheet_header, sheet_rows = read_sheet(args.sheet, args.worksheet)
        result = apply_curation(table_text, sheet_header, sheet_rows)
        print(result.summary())
        if args.changes is not None:
            write_change_log(args.changes, result.changes)
            print(f"Change log written to {args.changes}")
        if not args.write:
            print(f"Dry run: {args.csv} was not touched (pass --write to rewrite it).")
        elif result.text == table_text:
            print(f"{args.csv} already carries this sheet; nothing written.")
        else:
            replace_file(args.csv, result.text)
            print(
                f"Wrote {args.csv}. Now refresh the authority snapshot, the findings, the waivers and the pins "
                "(see the docstring)."
            )
    except (CurationError, OSError, UnicodeError, csv.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
