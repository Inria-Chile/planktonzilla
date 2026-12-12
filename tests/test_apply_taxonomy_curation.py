"""
(c) Inria

`apply_taxonomy_curation`: how a manually curated sheet is applied to `planktonzilla_taxonomy.csv`.

`planktonzilla/planktonzilla_dataset/utils/apply_taxonomy_curation.py` does not replace the
table with the sheet; it applies the sheet by four rules (R1-R4 of its docstring) and copies
everything else byte for byte. Each rule decides what gets published for some set of images, so
each has its own test here, and so does every way the tool refuses to guess.

Two kinds of test live here, as in the other taxonomy test modules:

  * ENGINE tests build tiny synthetic tables and sheets. They need neither the shipped table
    nor a spreadsheet library.
  * DATA-STATE tests run over the real shipped table: it must be in exactly the serialisation
    the tool writes, and it must be a fixed point of the tool — applying the table to itself
    as a sheet changes nothing. That holds only while every row is canonically serialised and
    every `proposed_label` has one lineage and one set of authority identifiers table-wide.

Reading an `.xlsx` needs `openpyxl`. It is in the `dev` dependency group, so CI has it, and it is
not a runtime dependency: the tool imports it only when it is handed a workbook. The tests that
write a workbook are skipped where it is absent, and the message a user gets in that case is
tested unconditionally.

Run the tool directly with:
    pz_apply_curation SHEET
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import csv
import datetime
import os
import stat
import subprocess
import sys
import tomllib
import types

import pytest

from planktonzilla.planktonzilla_dataset.constants import DEFAULT_TAXONOMY_CSV_FILENAME, TAXONOMY_RANKS
from planktonzilla.planktonzilla_dataset.utils import apply_taxonomy_curation as atc

HEADER = [
    "Dataset",
    "Raw_Labels",
    *TAXONOMY_RANKS,
    "proposed_label",
    "plankton",
    "living",
    "root_class",
    "qualifier",
    "wikidata_ID",
    "aphia_ID",
    "NCBI_ID",
    "BOLD_ID",
    "ecotaxa_ID",
]
NBSP = "\xa0"


# ── Builders for synthetic tables and sheets ───────────────────────────────────────────────
def _table_row(dataset: str, raw_label: str, **cells: str) -> dict[str, str]:
    """A table row: every cell is text, exactly as the CSV stores it."""
    row = dict.fromkeys(HEADER, "")
    row.update(
        Dataset=dataset, Raw_Labels=raw_label, plankton="True", living="True", root_class="living", qualifier="full_body"
    )
    row.update(cells)
    return row


def _table(*rows: dict[str, str]) -> str:
    return atc.serialise_row(HEADER) + "".join(atc.serialise_row([row[column] for column in HEADER]) for row in rows)


def _sheet_row(dataset: str, raw_label: str, **cells: object) -> dict[str, object]:
    """A sheet row as a workbook holds it: blanks are ``None``, numeric identifiers are numbers."""
    row: dict[str, object] = dict.fromkeys(HEADER)
    row.update(
        Dataset=dataset, Raw_Labels=raw_label, plankton="True", living="True", root_class="living", qualifier="full_body"
    )
    row.update(cells)
    return row


def _sheet(*rows: dict[str, object], extra_columns: tuple[str, ...] = ()) -> tuple[list[str], list[list[object]]]:
    header = [*HEADER, *extra_columns]
    return header, [[row.get(column) for column in header] for row in rows]


def _lines(text: str) -> dict[tuple[str, str], str]:
    """Raw output lines keyed by ``(Dataset, Raw_Labels)``."""
    return {
        (fields[0], fields[1]): line for line in text.splitlines(keepends=True)[1:] for fields in [next(csv.reader([line]))]
    }


def _cells(text: str) -> dict[tuple[str, str], dict[str, str]]:
    return {key: dict(zip(HEADER, next(csv.reader([line])), strict=True)) for key, line in _lines(text).items()}


COPEPODA = {
    "Kingdom": "animalia",
    "Phylum": "arthropoda",
    "Class": "copepoda",
    "proposed_label": "copepoda",
    "wikidata_ID": "Q189973",
    "aphia_ID": "1080.0",
    "NCBI_ID": "6830.0",
    "BOLD_ID": "100.0",
}


# ── R1: a sheet row replaces the table row ─────────────────────────────────────────────────
def test_r1_a_sheet_row_replaces_the_table_row_cell_for_cell():
    table = _table(_table_row("zooscan", "Calanus", **COPEPODA, ecotaxa_ID="1;2;3"))
    sheet = _sheet(
        _sheet_row(
            "zooscan",
            "Calanus",
            Kingdom="animalia",
            Phylum="arthropoda",
            Class="copepoda",
            Order="calanoida",
            Family="calanidae",
            Genus="calanus",
            proposed_label="calanus",
            plankton="True",
            qualifier="juvenile",
            wikidata_ID="Q134134",
            aphia_ID=104152,
            NCBI_ID=6836,
            BOLD_ID=None,
            ecotaxa_ID=61993,
        )
    )
    result = atc.apply_curation(table, *sheet)

    assert result.text.splitlines()[1] == (
        "zooscan,Calanus,animalia,arthropoda,copepoda,calanoida,calanidae,calanus,,calanus,True,True,living,juvenile,"
        "Q134134,104152.0,6836.0,,61993"
    )
    changed = {change[3]: (change[4], change[5]) for change in result.changes}
    assert changed["BOLD_ID"] == ("100.0", ""), "a cell the team blanked is blanked, not kept"
    assert changed["ecotaxa_ID"] == ("1;2;3", "61993")
    assert {change[0] for change in result.changes} == {atc.FROM_SHEET}
    assert (result.n_sheet_rows, result.n_sheet_rows_identical, result.n_kept_rows) == (1, 0, 0)


def test_r1_takes_every_cell_from_the_sheet_the_flags_included():
    """`plankton`, `living` and `root_class` say what an image shows and whether it counts as plankton: R1 takes them
    from the sheet like every other cell. Here the sheet differs from the table in all 17 columns but the key, and only
    the key survives."""
    table = _table(
        _table_row(  # a diatom chain the table files as a dead copepod
            "flowcam",
            "Chaetoceros socialis",
            **COPEPODA,
            Order="calanoida",
            Family="calanidae",
            Genus="calanus",
            Species="calanus finmarchicus",
            plankton="False",
            living="False",
            root_class="detritus",
            ecotaxa_ID="1;2;3",
        )
    )
    sheet = _sheet(
        _sheet_row(
            "flowcam",
            "Chaetoceros socialis",
            Kingdom="chromista",
            Phylum="ochrophyta",
            Class="bacillariophyceae",
            Order="chaetocerotales",
            Family="chaetocerotaceae",
            Genus="chaetoceros",
            Species="chaetoceros socialis",
            proposed_label="chaetoceros socialis",
            plankton="True",
            living=True,
            root_class="living",
            qualifier="chain",
            wikidata_ID="Q2",
            aphia_ID=2,
            NCBI_ID=3,
            BOLD_ID=4,
            ecotaxa_ID=5,
        )
    )
    result = atc.apply_curation(table, *sheet)

    assert result.text.splitlines()[1] == (
        "flowcam,Chaetoceros socialis,chromista,ochrophyta,bacillariophyceae,chaetocerotales,chaetocerotaceae,chaetoceros,"
        "chaetoceros socialis,chaetoceros socialis,True,True,living,chain,Q2,2.0,3.0,4.0,5"
    )
    assert {change[3] for change in result.changes} == set(HEADER) - {"Dataset", "Raw_Labels"}


def test_r1_the_join_key_keeps_the_tables_bytes():
    """`Raw_Labels` is the class-directory name: no-break spaces typed into the sheet, however many, must not reach the
    table."""
    table = _table(
        _table_row("lensless", "Alexandrium sp", **COPEPODA),
        _table_row("lensless", "Pseudo nitzschia sp", proposed_label="old"),
    )
    sheet = _sheet(
        _sheet_row("lensless", f"Alexandrium{NBSP}sp", proposed_label="alexandrium", Genus="alexandrium"),
        _sheet_row("lensless", f"Pseudo{NBSP}nitzschia{NBSP}sp", proposed_label="pseudo-nitzschia", Genus="pseudo-nitzschia"),
    )
    result = atc.apply_curation(table, *sheet)

    cells = _cells(result.text)
    assert list(cells) == [("lensless", "Alexandrium sp"), ("lensless", "Pseudo nitzschia sp")]
    assert NBSP not in result.text
    assert cells["lensless", "Alexandrium sp"]["proposed_label"] == "alexandrium"
    assert cells["lensless", "Pseudo nitzschia sp"]["proposed_label"] == "pseudo-nitzschia"


def test_r1_an_exact_key_wins_over_the_no_break_space_fallback():
    """Should the table itself ever hold a no-break space in a key, the sheet row with the same bytes is that row."""
    table = _table(
        _table_row("lensless", f"A{NBSP}sp", proposed_label="old"), _table_row("lensless", "A sp", proposed_label="other")
    )
    result = atc.apply_curation(table, *_sheet(_sheet_row("lensless", f"A{NBSP}sp", proposed_label="new")))

    cells = _cells(result.text)
    assert cells["lensless", f"A{NBSP}sp"]["proposed_label"] == "new"
    assert cells["lensless", "A sp"]["proposed_label"] == "other"


def test_r1_joins_on_the_pair_not_on_the_raw_label_alone():
    """A `Raw_Labels` value is unique only within its dataset (hundreds recur across datasets): a sheet row for one
    dataset is not a row of the others."""
    table = _table(
        _table_row("zooscan", "Copepoda", **COPEPODA),
        _table_row("zoocam", "Copepoda", proposed_label="crustacea", Kingdom="animalia", qualifier="juvenile"),
    )
    result = atc.apply_curation(
        table, *_sheet(_sheet_row("zooscan", "Copepoda", proposed_label="calanoida", Order="calanoida"))
    )

    assert _lines(result.text)["zoocam", "Copepoda"] == _lines(table)["zoocam", "Copepoda"]
    assert {change[1] for change in result.changes} == {"zooscan"}


def test_r1_a_sheet_row_that_already_matches_is_copied_byte_for_byte():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA, ecotaxa_ID="25828"))
    sheet = _sheet(
        _sheet_row(
            "zooscan",
            "Copepoda",
            Kingdom="animalia",
            Phylum="arthropoda",
            Class="copepoda",
            proposed_label="copepoda",
            wikidata_ID="Q189973",
            aphia_ID=1080,
            NCBI_ID=6830.0,
            BOLD_ID="100",
            ecotaxa_ID=25828,
        )
    )
    result = atc.apply_curation(table, *sheet)

    assert result.text == table
    assert result.changes == ()
    assert (result.n_sheet_rows, result.n_sheet_rows_identical) == (1, 1)


# ── R2: a row the sheet does not contain ───────────────────────────────────────────────────
def test_r2_a_row_whose_label_the_sheet_does_not_contain_is_copied_byte_for_byte():
    kept = _table_row(
        "uvp5", "detritus", proposed_label="detritus", plankton="False", living="False", root_class="detritus", qualifier=""
    )
    table = _table(
        kept, _table_row("zooscan", "Copepoda", **COPEPODA), _table_row("uvp5", 'fiber, "thin"', proposed_label="fiber")
    )
    result = atc.apply_curation(
        table, *_sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Kingdom="animalia"))
    )

    before, after = _lines(table), _lines(result.text)
    assert after["uvp5", "detritus"] == before["uvp5", "detritus"]
    assert after["uvp5", 'fiber, "thin"'] == before["uvp5", 'fiber, "thin"'], "quoting is preserved, not re-derived"
    assert after["zooscan", "Copepoda"] != before["zooscan", "Copepoda"]
    assert (result.n_kept_rows, result.n_propagated_rows) == (2, 0)


# ── R3: lineage and identifiers belong to the label ────────────────────────────────────────
def test_r3_a_kept_row_follows_the_lineage_and_identifiers_of_its_label():
    """The motivating case: a `part<Ctenophora` row outside the sheet must not keep the lineage the team corrected."""
    old = {"Kingdom": "animalia", "Phylum": "ctenophora", "Class": "tentaculata", "proposed_label": "ctenophora"}
    table = _table(
        _table_row("zooscan", "Ctenophora", **old, wikidata_ID="Q1", aphia_ID="1.0"),
        _table_row(
            "uvp5",
            "part<Ctenophora",
            **old,
            wikidata_ID="Q1",
            aphia_ID="1.0",
            plankton="False",
            living="False",
            root_class="detritus",
            qualifier="part",
            ecotaxa_ID="85076",
        ),
    )
    sheet = _sheet(
        _sheet_row(
            "zooscan",
            "Ctenophora",
            Kingdom="animalia",
            Phylum="ctenophora",
            proposed_label="ctenophora",
            wikidata_ID="Q102778",
            aphia_ID=1248,
            NCBI_ID=10197,
        )
    )
    result = atc.apply_curation(table, *sheet)

    part = _cells(result.text)["uvp5", "part<Ctenophora"]
    assert [part[rank] for rank in TAXONOMY_RANKS] == ["animalia", "ctenophora", "", "", "", "", ""]
    assert (part["wikidata_ID"], part["aphia_ID"], part["NCBI_ID"], part["BOLD_ID"]) == ("Q102778", "1248.0", "10197.0", "")
    # Row-level cells are the row's own: R3 never touches them.
    assert (part["plankton"], part["living"], part["root_class"], part["qualifier"], part["ecotaxa_ID"]) == (
        "False",
        "False",
        "detritus",
        "part",
        "85076",
    )
    assert result.n_propagated_rows == 1
    propagated = [change for change in result.changes if change[0] == atc.FROM_LABEL]
    assert {change[2] for change in propagated} == {"part<Ctenophora"}
    assert {change[3] for change in propagated} == {"Class", "wikidata_ID", "aphia_ID", "NCBI_ID"}


def test_r3_an_identifier_removed_from_a_label_is_removed_from_every_row_of_it():
    """A blank is a value: an identifier the team withdrew must not survive on the rows they did not review."""
    table = _table(
        _table_row(
            "flowcam", "Neoceratium", proposed_label="neoceratium", Genus="neoceratium", NCBI_ID="665866.0", BOLD_ID="7.0"
        ),
        _table_row(
            "uvp5",
            "dead<Neoceratium",
            proposed_label="neoceratium",
            Genus="neoceratium",
            NCBI_ID="665866.0",
            BOLD_ID="7.0",
            living="False",
            root_class="detritus",
        ),
    )
    sheet = _sheet(_sheet_row("flowcam", "Neoceratium", proposed_label="neoceratium", Genus="neoceratium"))
    result = atc.apply_curation(table, *sheet)

    dead = _cells(result.text)["uvp5", "dead<Neoceratium"]
    assert (dead["NCBI_ID"], dead["BOLD_ID"]) == ("", "")
    assert (dead["living"], dead["root_class"]) == ("False", "detritus")


# The columns R3 treats as the label's, spelled out rather than read from the tool, so that one missing from the
# tool's own list shows up here as a row that kept its old value.
LABEL_LEVEL = [*TAXONOMY_RANKS, "wikidata_ID", "aphia_ID", "NCBI_ID", "BOLD_ID"]


@pytest.mark.parametrize(
    ("corrected", "expected"),
    [
        (
            dict(zip(LABEL_LEVEL, ["k2", "p2", "c2", "o2", "f2", "g2", "s2", "Q2", 11, 12, 13], strict=True)),
            ["k2", "p2", "c2", "o2", "f2", "g2", "s2", "Q2", "11.0", "12.0", "13.0"],
        ),
        ({}, [""] * len(LABEL_LEVEL)),
    ],
    ids=["corrected", "withdrawn"],
)
def test_r3_reaches_every_rank_and_every_identifier(corrected, expected):
    """R3 is one rule for eleven columns: each rank and each identifier follows the label, and so does each blank.

    The second case is a label the team left without any lineage or identifier: the rows it did not review must not
    keep the old ones.
    """
    old = dict(zip(LABEL_LEVEL, ["k", "p", "c", "o", "f", "g", "s", "Q1", "1.0", "2.0", "3.0"], strict=True))
    table = _table(
        _table_row("zooscan", "Aulatractus", proposed_label="aulatractus", **old),
        _table_row("uvp5", "dead<Aulatractus", proposed_label="aulatractus", **old, living="False", root_class="detritus"),
    )
    sheet = _sheet(_sheet_row("zooscan", "Aulatractus", proposed_label="aulatractus", **corrected))
    dead = _cells(atc.apply_curation(table, *sheet).text)["uvp5", "dead<Aulatractus"]

    assert [dead[column] for column in LABEL_LEVEL] == expected
    assert (dead["living"], dead["root_class"], dead["qualifier"]) == ("False", "detritus", "full_body")


def test_r3_follows_the_label_a_kept_row_has_not_the_label_its_source_row_moves_to():
    """R3 keys on the kept row's own `proposed_label`: relabelling a reviewed row does not drag its neighbours along."""
    table = _table(
        _table_row("zooscan", "Gelatinous", proposed_label="other", plankton="False"),
        _table_row("uvp5", "badfocus", proposed_label="other", plankton="False", living="False", root_class="artefact"),
    )
    sheet = _sheet(_sheet_row("zooscan", "Gelatinous", proposed_label="gelatinous", Kingdom="animalia"))
    result = atc.apply_curation(table, *sheet)

    before, after = _lines(table), _lines(result.text)
    assert after["uvp5", "badfocus"] == before["uvp5", "badfocus"]
    assert _cells(result.text)["zooscan", "Gelatinous"]["proposed_label"] == "gelatinous"


def test_r3_matches_the_label_exactly():
    """R3 follows a label only on the rows that carry exactly that label: `Copepoda` and `copepoda` would be two
    classes, and deciding that they are one is not the tool's call."""
    table = _table(
        _table_row("zooscan", "Copepoda", **COPEPODA), _table_row("uvp5", "x", **(COPEPODA | {"proposed_label": "Copepoda"}))
    )
    result = atc.apply_curation(table, *_sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda")))

    assert _lines(result.text)["uvp5", "x"] == _lines(table)["uvp5", "x"]


def test_r3_never_reaches_a_kept_row_without_a_label():
    """A sheet row always has a label, so a kept row that has none follows nothing and is copied."""
    table = _table(_table_row("a", "x", proposed_label="", Kingdom="animalia"), _table_row("a", "y", proposed_label="old"))
    result = atc.apply_curation(table, *_sheet(_sheet_row("a", "y", proposed_label="new", Kingdom="chromista")))

    assert _lines(result.text)["a", "x"] == _lines(table)["a", "x"]


def test_rows_left_on_a_label_the_sheet_abandoned_are_reported():
    """R2 keeps an unreviewed row's label, so a label the team renamed lives on in the rows they did not review."""

    def unreviewed(raw_label: str, label: str) -> dict[str, str]:
        return _table_row(
            "uvp5", raw_label, proposed_label=label, plankton="False", living="False", root_class="artefact", qualifier=""
        )

    table = _table(
        _table_row("zooscan", "Gelatinous", proposed_label="other"),
        _table_row("zooscan", "Salp", proposed_label="other"),
        _table_row("zooscan", "Blob", proposed_label="shape"),
        _table_row("zooscan", "Crab", proposed_label="arthropoda"),
        _table_row("zooscan", "Shrimp", proposed_label="arthropoda"),
        unreviewed("badfocus", "other"),
        unreviewed("bubble", "other"),
        unreviewed("dark", "shape"),
        unreviewed("leg", "arthropoda"),
        unreviewed("fiber", "fiber"),
    )
    sheet = _sheet(
        _sheet_row("zooscan", "Gelatinous", proposed_label="gelatinous"),
        _sheet_row("zooscan", "Salp", proposed_label="gelatinous"),
        _sheet_row("zooscan", "Blob", proposed_label="other_living"),
        _sheet_row("zooscan", "Crab", proposed_label="crustacea"),
        _sheet_row("zooscan", "Shrimp", proposed_label="arthropoda"),  # one row stays: the label is still in use
    )
    result = atc.apply_curation(table, *sheet)

    assert result.left_behind == (("other", 2), ("shape", 1))
    assert (
        "3 rows not in the sheet keep a label the sheet moved all of its rows away from: other (2), shape (1)."
        in result.summary()
    )
    before, after = _lines(table), _lines(result.text)
    assert all(after["uvp5", raw_label] == before["uvp5", raw_label] for raw_label in ("badfocus", "bubble", "dark", "fiber"))
    # It is a statement about this run: applied again, the sheet moves nothing, so nothing is left behind by it.
    again = atc.apply_curation(result.text, *sheet)
    assert again.left_behind == ()
    assert "keep a label" not in again.summary()


def test_left_behind_labels_are_listed_most_rows_first_then_by_name_and_only_where_rows_were_left():
    """The listing is most rows first, then by name, so that a run prints the same summary every time it is made; a
    label that no row outside the sheet carries (`none`) is not listed: there is nothing to look at.

    Eight labels leave two rows each, so their order can only come from their names.
    """
    tied = [f"tied_{letter}" for letter in "abcdefgh"]
    left = {"last": 1, **dict.fromkeys(reversed(tied), 2), "first": 3, "none": 0}
    table = _table(
        *(_table_row("zooscan", label.upper(), proposed_label=label) for label in left),
        *(
            _table_row("uvp5", f"{label}_{index}", proposed_label=label)
            for label, count in left.items()
            for index in range(count)
        ),
    )
    sheet = _sheet(*(_sheet_row("zooscan", label.upper(), proposed_label="renamed") for label in left))
    result = atc.apply_curation(table, *sheet)

    assert result.left_behind == (("first", 3), *((label, 2) for label in tied), ("last", 1))
    assert (
        "20 rows not in the sheet keep a label the sheet moved all of its rows away from: first (3), tied_a (2), tied_b (2), "
        "tied_c (2), tied_d (2), tied_e (2), tied_f (2), tied_g (2), tied_h (2), last (1)." in result.summary()
    )


# ── R4: columns that exist only in the sheet ───────────────────────────────────────────────
def test_r4_a_sheet_only_column_is_reported_and_not_written():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    row = _sheet_row("zooscan", "Copepoda", proposed_label="copepoda") | {"instrument": "ZooScan", "notes": " checked "}
    result = atc.apply_curation(table, *_sheet(row, extra_columns=("instrument", "notes")))

    assert result.sheet_only_columns == ("instrument", "notes")
    assert result.text.splitlines()[0] == ",".join(HEADER)
    assert "ZooScan" not in result.text and "checked" not in result.text
    assert "Sheet-only column not written: instrument" in result.summary()


def test_the_sheet_may_order_its_columns_differently():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    header, rows = _sheet(_sheet_row("zooscan", "Copepoda", proposed_label="calanoida", Order="calanoida"))
    shuffled = [*header[5:], "instrument", *header[:5]]
    reordered = [[dict(zip(header, row, strict=True)).get(column) for column in shuffled] for row in rows]

    assert atc.apply_curation(table, shuffled, reordered).text == atc.apply_curation(table, header, rows).text


# ── Shape: rows are never added, dropped or reordered ──────────────────────────────────────
def test_rows_are_never_added_dropped_or_reordered():
    rows = [_table_row("d", f"label_{index}", proposed_label=f"taxon_{index % 3}") for index in range(12)]
    table = _table(*rows)
    sheet = _sheet(*(_sheet_row("d", f"label_{index}", proposed_label="renamed") for index in (9, 2, 5)))
    result = atc.apply_curation(table, *sheet)

    assert list(_lines(result.text)) == list(_lines(table))
    assert result.n_rows == 12
    assert (result.n_sheet_rows, result.n_kept_rows) == (3, 9)
    assert result.n_changed_rows == 3


def test_applying_the_same_sheet_twice_changes_nothing():
    table = _table(
        _table_row("zooscan", "Copepoda", **COPEPODA),
        _table_row("uvp5", "part<Copepoda", **COPEPODA, living="False", root_class="detritus", qualifier="part"),
        _table_row("uvp5", "detritus", proposed_label="detritus", living="False", root_class="detritus"),
    )
    sheet = _sheet(
        _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Kingdom="animalia", Class="copepoda", aphia_ID=1080)
    )
    once = atc.apply_curation(table, *sheet)
    twice = atc.apply_curation(once.text, *sheet)

    assert once.changes and once.text != table
    assert twice.text == once.text
    assert twice.changes == ()
    assert twice.n_sheet_rows_identical == 1


def test_blank_sheet_rows_are_skipped_and_a_refusal_names_the_row_a_person_sees():
    """`sheet row N` is row N of the spreadsheet, blank rows included: that is where the team will look."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("zooscan", "Calanus", **COPEPODA))
    header, rows = _sheet(
        _sheet_row("zooscan", "Copepoda", proposed_label="copepoda"),
        _sheet_row("zooscan", "Calanus", proposed_label="calanus", aphia_ID="n/a"),
    )
    blank = [None] * len(header)

    assert atc.apply_curation(table, header, [blank, rows[0], ["" for _ in header]]).n_sheet_rows == 1
    with pytest.raises(atc.CurationError, match=r"sheet row 5 \('zooscan', 'Calanus'\): aphia_ID"):
        atc.apply_curation(table, header, [rows[0], blank, blank, rows[1]])


def test_what_the_tool_writes_it_reads_back():
    """The table the tool writes has to be a table it accepts, whatever legitimate text the sheet held."""
    awkward = ['say "cheese"', "a,b", "d'Orbigny", "ångström; μ-flagellate", "桡足类", "x<y>z", "Ǝ & plain"]
    table = _table(*(_table_row("d", f"label_{index}", proposed_label="old") for index in range(len(awkward))))
    sheet = _sheet(*(_sheet_row("d", f"label_{index}", proposed_label=text, Genus=text) for index, text in enumerate(awkward)))
    once = atc.apply_curation(table, *sheet)

    header, records = atc.parse_table(once.text)
    assert [cells["Genus"] for _, cells in records] == awkward
    assert atc.apply_curation(once.text, *sheet).text == once.text
    assert atc.apply_curation(once.text, header, [[cells[column] for column in header] for _, cells in records]).changes == ()


# ── What a run reports ─────────────────────────────────────────────────────────────────────
def test_the_summary_counts_rows_and_cells_and_lists_the_columns_most_changed_first():
    """The summary is what the person running the tool reads before passing `--write`, and the change records are what
    the change log is made of: one record per changed cell, in table order, and every count means what it says."""
    old_class = COPEPODA | {"Class": "maxillopoda"}
    table = _table(
        _table_row("zooscan", "Copepoda", **old_class),
        _table_row("zoocam", "Copepoda", **COPEPODA),
        _table_row("uvp5", "part<Copepoda", **old_class, living="False", root_class="detritus", qualifier="part"),
        _table_row("uvp6", "dead<Copepoda", **(COPEPODA | {"NCBI_ID": ""}), living="False", root_class="detritus"),
        _table_row("uvp5", "detritus", proposed_label="detritus", living="False", root_class="detritus"),
    )
    corrected = {
        "Kingdom": "animalia",
        "Phylum": "arthropoda",
        "Class": "copepoda",
        "proposed_label": "copepoda",
        "wikidata_ID": "Q189973",
        "aphia_ID": 1080,
        "BOLD_ID": 100,
    }  # NCBI_ID withdrawn, Class corrected
    sheet = _sheet(
        _sheet_row("zooscan", "Copepoda", **corrected), _sheet_row("zoocam", "Copepoda", **corrected, qualifier="juvenile")
    )
    result = atc.apply_curation(table, *sheet)

    assert result.changes == (
        ("sheet", "zooscan", "Copepoda", "Class", "maxillopoda", "copepoda"),
        ("sheet", "zooscan", "Copepoda", "NCBI_ID", "6830.0", ""),
        ("sheet", "zoocam", "Copepoda", "qualifier", "full_body", "juvenile"),
        ("sheet", "zoocam", "Copepoda", "NCBI_ID", "6830.0", ""),
        ("propagated", "uvp5", "part<Copepoda", "Class", "maxillopoda", "copepoda"),
        ("propagated", "uvp5", "part<Copepoda", "NCBI_ID", "6830.0", ""),
    )
    # uvp6/dead<Copepoda carries a label of the sheet but already agrees with it: kept, not counted as following it.
    # zooscan/Copepoda and zoocam/Copepoda share their Raw_Labels and are two rows.
    assert result.summary().splitlines() == [
        "5 rows: 2 from the sheet (0 already identical), 3 not in the sheet (1 of them follow a corrected label).",
        "6 cells changed on 3 rows.",
        "  NCBI_ID: 3",
        "  Class: 2",
        "  qualifier: 1",
    ]


# ── Serialisation ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        # Numeric identifiers are stored as X.0 (KI-12), however the sheet typed them.
        ("aphia_ID", 1248, "1248.0"),
        ("aphia_ID", 1248.0, "1248.0"),
        ("NCBI_ID", "10197", "10197.0"),
        ("BOLD_ID", "20.0", "20.0"),
        ("BOLD_ID", " 20 ", "20.0"),
        ("aphia_ID", None, ""),
        ("aphia_ID", "", ""),
        ("aphia_ID", "  ", ""),
        # The smallest identifier there is: AphiaID 1 is Biota, NCBI taxid 1 the root of the tree.
        ("aphia_ID", 1, "1.0"),
        ("NCBI_ID", "1", "1.0"),
        # ecotaxa_ID is stored without decimals, alone or as a ;-separated list.
        ("ecotaxa_ID", 92600, "92600"),
        ("ecotaxa_ID", 92600.0, "92600"),
        ("ecotaxa_ID", "92600.0", "92600"),
        ("ecotaxa_ID", "116;368;571", "116;368;571"),
        ("ecotaxa_ID", "116.0;368.0", "116;368"),
        ("ecotaxa_ID", " 116 ; 368 ", "116;368"),
        ("ecotaxa_ID", None, ""),
        ("ecotaxa_ID", " ", ""),
        # Booleans, in whatever case an export chose, with the spaces it may have left around them.
        ("plankton", "True", "True"),
        ("plankton", "FALSE", "False"),
        ("plankton", " TRUE ", "True"),
        ("living", True, "True"),
        ("living", False, "False"),
        # A blank boolean is blank whether a workbook hands it back as None or an export as text.
        ("living", None, ""),
        ("plankton", "", ""),
        ("living", "  ", ""),
        # Everything else is text, taken as it is.
        ("wikidata_ID", "Q102778", "Q102778"),
        ("proposed_label", "chaetoceros inter. calothrix", "chaetoceros inter. calothrix"),
        ("Kingdom", None, ""),
        ("qualifier", "", ""),
        ("proposed_label", 7, "7"),
        ("proposed_label", 7.0, "7"),
        ("Species", "pseudo-nitzschia délicatissima", "pseudo-nitzschia délicatissima"),
        ("qualifier", "N/A", "N/A"),
    ],
)
def test_a_cell_is_rendered_the_way_the_table_stores_its_column(column, value, expected):
    assert atc.serialise_cell(column, value) == expected


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("aphia_ID", 1248.5),
        ("aphia_ID", "1248.5"),
        ("aphia_ID", "Q1248"),
        ("aphia_ID", "12 48"),
        ("aphia_ID", "1248.00"),
        ("NCBI_ID", 0),
        ("NCBI_ID", -6830),
        ("NCBI_ID", "-6830"),
        ("aphia_ID", "+1248"),
        ("BOLD_ID", True),
        ("BOLD_ID", "²"),
        ("ecotaxa_ID", 1.5),
        ("ecotaxa_ID", "abc"),
        # Every element of an ecotaxa_ID list is an identifier in its own right.
        ("ecotaxa_ID", "116;abc"),
        ("ecotaxa_ID", "116;368;"),
        ("ecotaxa_ID", ";"),
        ("ecotaxa_ID", "116;;368"),
        ("ecotaxa_ID", "116;0"),
        ("ecotaxa_ID", "116;-368"),
        ("ecotaxa_ID", "1.5;2"),
        ("plankton", "yes"),
        ("plankton", 1),
        ("living", "T"),
        ("proposed_label", True),
        ("proposed_label", 1.5),
        ("proposed_label", " copepoda"),
        ("proposed_label", "copepoda "),
        ("Genus", "cala\nnus"),
        ("Genus", "cala\rnus"),
        ("Species", f"finmarchicus{NBSP}"),
        ("Family", f"cala{NBSP}nidae"),
        ("wikidata_ID", "Q1 "),
        # What a spreadsheet turns a cell into behind the curator's back: a date, a failed formula.
        ("Genus", datetime.datetime(2026, 12, 12)),
        ("Genus", datetime.date(2026, 12, 12)),
        ("Genus", datetime.time(1, 2)),
        ("aphia_ID", datetime.datetime(2026, 12, 12)),
        ("plankton", datetime.datetime(2026, 12, 12)),
        ("Genus", "#N/A"),
        ("Family", "#REF!"),
        ("wikidata_ID", "#VALUE!"),
        ("proposed_label", "#NAME?"),
        ("Order", "#DIV/0!"),
        ("Species", "#NUM!"),
        ("qualifier", "#NULL!"),
    ],
)
def test_a_cell_that_cannot_be_stored_without_guessing_is_refused(column, value):
    with pytest.raises(atc.CurationError, match=column):
        atc.serialise_cell(column, value)


@pytest.mark.parametrize(
    "character",
    [
        "\t",  # tab
        "\x00",
        "\x0b",  # the eight characters below end a line for str.splitlines, though not for the CSV
        "\x0c",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x85",
        "\u2028",
        "\u2029",
        "\u00ad",  # soft hyphen
        "\u200b",  # zero-width space
        "\u200d",  # zero-width joiner
        "\u202e",  # right-to-left override
        "\ufeff",  # byte-order mark
        "\u2002",  # en space
        "\u202f",  # narrow no-break space
        "\u3000",  # ideographic space
        "\ud800",  # a lone surrogate
    ],
)
def test_text_holding_a_character_that_does_not_show_is_refused(character):
    """Two labels that look the same and differ in a character nobody can see would be two classes."""
    with pytest.raises(atc.CurationError, match=rf"Genus: .* holds the invisible character U\+{ord(character):04X}"):
        atc.serialise_cell("Genus", f"cala{character}nus")
    with pytest.raises(atc.CurationError, match="Genus"):
        atc.serialise_cell("Genus", f"{character}calanus")


def test_rows_are_serialised_with_minimal_quoting_and_a_line_feed():
    assert atc.serialise_row(["zooscan", "a,b", 'say "x"', "", "plain text"]) == 'zooscan,"a,b","say ""x""",,plain text\n'


def test_a_refused_cell_is_reported_with_its_row():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    with pytest.raises(atc.CurationError, match=r"sheet row 2 \('zooscan', 'Copepoda'\): aphia_ID"):
        atc.apply_curation(table, *_sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda", aphia_ID="n/a")))


# ── The sheet has to be unambiguous ────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "key",
    [
        ("zooscan", "copepoda"),
        ("zoocam", "Copepoda"),  # the table has this Raw_Labels, under another dataset
    ],
)
def test_a_sheet_row_the_table_does_not_have_is_refused(key):
    """The tool applies corrections; it never adds a row (a new source dataset arrives through its importer).

    The same `Raw_Labels` under another dataset is no match: a row whose `Dataset` was mistyped must be refused, not
    dropped without a word.
    """
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    with pytest.raises(atc.CurationError, match=rf"the table has no row \('{key[0]}', '{key[1]}'\) .*never adds rows"):
        atc.apply_curation(table, *_sheet(_sheet_row(*key, proposed_label="copepoda")))


def test_a_sheet_key_that_differs_by_more_than_a_no_break_space_is_refused():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    with pytest.raises(atc.CurationError, match="never adds rows"):
        atc.apply_curation(table, *_sheet(_sheet_row("zooscan", "Copepoda ", proposed_label="copepoda")))


def test_a_repeated_sheet_key_is_refused():
    table = _table(_table_row("lensless", "A sp", proposed_label="a"))
    sheet = _sheet(_sheet_row("lensless", "A sp", proposed_label="a"), _sheet_row("lensless", f"A{NBSP}sp", proposed_label="b"))
    with pytest.raises(atc.CurationError, match="sheet row 3 repeats the key"):
        atc.apply_curation(table, *sheet)


def test_a_sheet_lacking_a_table_column_is_refused():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    header, rows = _sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda"))
    drop = header.index("BOLD_ID")
    with pytest.raises(atc.CurationError, match=r"lacks the table column\(s\) \['BOLD_ID'\]"):
        atc.apply_curation(table, header[:drop] + header[drop + 1 :], [row[:drop] + row[drop + 1 :] for row in rows])


def test_a_sheet_repeating_a_column_is_refused():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    header, rows = _sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda"))
    with pytest.raises(atc.CurationError, match=r"repeats the column\(s\) \['Genus'\]"):
        atc.apply_curation(table, [*header, "Genus"], [[*row, "calanus"] for row in rows])


def test_a_ragged_sheet_row_is_refused():
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    header, rows = _sheet(_sheet_row("zooscan", "Copepoda", proposed_label="copepoda"))
    with pytest.raises(atc.CurationError, match="sheet row 2 has 18 cells"):
        atc.apply_curation(table, header, [rows[0][:-1]])


@pytest.mark.parametrize("blank", [None, "", "  "])
@pytest.mark.parametrize("column", atc.REQUIRED_COLS)
def test_a_sheet_row_without_a_cell_every_row_has_is_refused(column, blank):
    """A row an export cut short, or a cell cleared by accident, must not blank what every published row carries."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    row = _sheet_row("zooscan", "Copepoda", proposed_label="copepoda") | {column: blank}
    with pytest.raises(atc.CurationError, match=rf"sheet row 2 \('zooscan', 'Copepoda'\): .*{column}"):
        atc.apply_curation(table, *_sheet(row))


def test_the_cells_every_row_has_are_the_ones_the_shipped_header_names():
    assert atc.REQUIRED_COLS == ("proposed_label", "plankton", "living", "root_class")
    assert set(atc.REQUIRED_COLS) <= set(HEADER)


@pytest.mark.parametrize("rows", [[], [[None] * len(HEADER)], [["" for _ in HEADER], [None] * len(HEADER)]])
def test_a_sheet_without_data_rows_is_refused(rows):
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))
    with pytest.raises(atc.CurationError, match="the sheet has no data rows"):
        atc.apply_curation(table, HEADER, rows)


@pytest.mark.parametrize(("dataset", "raw_label"), [("zooscan", 7), (None, "7")])
def test_a_sheet_key_that_is_not_text_is_refused(dataset, raw_label):
    """A key cell that the workbook holds as a number, or holds empty, is refused for what it is: the table may well
    have the row, keyed by text, so being told that it has no such row would send the team looking in the wrong place."""
    table = _table(_table_row("zooscan", "7", proposed_label="seven"))
    with pytest.raises(atc.CurationError, match=r"sheet row 2: the key .* is not text"):
        atc.apply_curation(table, *_sheet(_sheet_row(dataset, raw_label, proposed_label="seven")))


@pytest.mark.parametrize(
    ("column", "one_value", "other_value"),
    [
        ("Order", None, "calanoida"),
        ("wikidata_ID", None, "Q5"),
        ("aphia_ID", None, 5),
        ("NCBI_ID", None, 5),
        ("BOLD_ID", None, 5),
        # Two values conflict as much as a blank and a value.
        ("Order", "cyclopoida", "calanoida"),
        ("aphia_ID", 1080, 1081),
    ],
)
def test_a_label_with_two_lineages_or_two_sets_of_identifiers_is_refused(column, one_value, other_value):
    """R3 needs one answer per label; a sheet that gives two is ambiguous, and which one is right is not ours to pick."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("zoocam", "Copepoda", **COPEPODA))
    one = _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Class="copepoda") | {column: one_value}
    other = _sheet_row("zoocam", "Copepoda", proposed_label="copepoda", Class="copepoda") | {column: other_value}
    with pytest.raises(atc.CurationError, match="'copepoda' two lineages or sets of identifiers"):
        atc.apply_curation(table, *_sheet(one, other))


def test_one_identifier_typed_two_ways_is_one_identifier():
    """A spreadsheet column mixes number cells and text cells freely: `1080` and `"1080.0"` are one identifier, so a
    label whose rows type it both ways has one set of identifiers, not two, and is written in the table's one form."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("zoocam", "Copepoda", **COPEPODA))
    one = _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", aphia_ID=1080, NCBI_ID=6830.0)
    other = _sheet_row("zoocam", "Copepoda", proposed_label="copepoda", aphia_ID="1080.0", NCBI_ID="6830")
    cells = _cells(atc.apply_curation(table, *_sheet(one, other)).text)

    assert {row["aphia_ID"] for row in cells.values()} == {"1080.0"}
    assert {row["NCBI_ID"] for row in cells.values()} == {"6830.0"}


def test_row_level_cells_may_differ_between_rows_of_one_label():
    """Only lineage and authority identifiers are label-level: `ecotaxa_ID`, the flags and the qualifier are per row."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("zoocam", "nauplii", **COPEPODA))
    sheet = _sheet(
        _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Class="copepoda", ecotaxa_ID=25828),
        _sheet_row("zoocam", "nauplii", proposed_label="copepoda", Class="copepoda", ecotaxa_ID=45071, qualifier="larvae"),
    )
    cells = _cells(atc.apply_curation(table, *sheet).text)

    assert (cells["zooscan", "Copepoda"]["ecotaxa_ID"], cells["zoocam", "nauplii"]["ecotaxa_ID"]) == ("25828", "45071")
    assert cells["zoocam", "nauplii"]["qualifier"] == "larvae"


# ── The table has to be in its own serialisation ───────────────────────────────────────────
@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda text: text.replace("\n", "\r\n"), "header is not canonically serialised"),
        (lambda text: text.replace("\nuvp5", "\r\nuvp5"), "table line 2 is not in the table's serialisation"),  # one line
        (
            lambda text: text.replace("zooscan,Copepoda", '"zooscan",Copepoda'),
            "table line 2 is not in the table's serialisation",
        ),
        (
            lambda text: text.replace("zooscan,Copepoda,", "zooscan,Copepoda,,"),
            "table line 2 is not in the table's serialisation",
        ),
        (
            lambda text: text.replace("zooscan,Copepoda", 'zooscan,"Cope\npoda"'),
            "table line 2 is not in the table's serialisation",
        ),
        (lambda text: text.replace("zooscan,Copepoda", "zooscan\rCopepoda"), "cannot parse"),
        (lambda text: text.removesuffix("\n"), "the table does not end with a line feed"),
        (lambda text: text + "\n", "table line 4 is not in the table's serialisation"),
        (lambda text: "\ufeff" + text, "starts with a byte-order mark"),
        (lambda text: text + text.splitlines(keepends=True)[1], "table line 4 repeats the key"),
        (lambda text: text.replace("BOLD_ID,", ""), "the table lacks the column"),
        (lambda text: text.replace("Dataset,Raw_Labels", "Dataset,Dataset"), "repeats a column"),
        (lambda text: "", "the table is empty"),
    ],
)
def test_a_table_that_is_not_in_its_own_serialisation_is_refused(damage, message):
    """Rows are copied byte for byte, so the tool must not paper over a file that is already off-format."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("uvp5", "detritus", proposed_label="detritus"))
    assert atc.parse_table(table)[0] == HEADER
    with pytest.raises(atc.CurationError, match=message):
        atc.parse_table(damage(table))


def _without_column(text: str, column: str) -> str:
    """The same table with one column removed from the header and from every row."""
    rows = list(csv.reader(text.splitlines()))
    drop = rows[0].index(column)
    return "".join(atc.serialise_row(row[:drop] + row[drop + 1 :]) for row in rows)


@pytest.mark.parametrize(
    "column", ["Dataset", "Raw_Labels", "proposed_label", "plankton", "living", "root_class", *LABEL_LEVEL]
)
def test_a_table_lacking_a_column_the_rules_need_is_refused(column):
    """The rules read these columns, so a table without one is refused, by name, before anything is applied. The table
    here is consistent without the column, not a header that merely lost a name."""
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA), _table_row("uvp5", "detritus", proposed_label="detritus"))
    with pytest.raises(atc.CurationError, match=rf"the table lacks the column\(s\) \['{column}'\]"):
        atc.parse_table(_without_column(table, column))


@pytest.mark.parametrize("character", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"])
def test_only_a_line_feed_ends_a_line_of_the_table(character):
    """`str.splitlines` would cut a cell in two at any of these; the table's only line end is LF."""
    table = _table(_table_row("d", f"a{character}b", proposed_label="x"), _table_row("d", "c", proposed_label="y"))

    assert [cells["Raw_Labels"] for _, cells in atc.parse_table(table)[1]] == [f"a{character}b", "c"]


# ── Reading a sheet ────────────────────────────────────────────────────────────────────────
SHEET_AS_TEXT = [
    ["Dataset", "instrument", "Raw_Labels", "proposed_label", "aphia_ID", "ecotaxa_ID"],
    ["zooscan", "ZooScan", "Copepoda", "copepoda", "1080", "1;2"],
    ["flowcam", "FlowCAM", "Chaetoceros, chain", "chaetoceros", "", "92600"],
]


@pytest.mark.parametrize(
    ("delimiter", "terminator", "encoding"),
    [(",", "\n", "utf-8"), (",", "\r\n", "utf-8-sig"), (";", "\r\n", "utf-8"), ("\t", "\n", "utf-8"), (",", "\r", "utf-8")],
)
def test_a_csv_export_is_read_whatever_delimiter_the_spreadsheet_used(tmp_path, delimiter, terminator, encoding):
    """A spreadsheet in a locale whose list separator is `;` exports `;`-delimited "CSV", and Excel's UTF-8 export has a BOM."""
    path = tmp_path / "sheet.csv"
    with path.open("w", encoding=encoding, newline="") as handle:
        csv.writer(handle, delimiter=delimiter, lineterminator=terminator).writerows(SHEET_AS_TEXT)

    header, rows = atc.read_sheet(path)
    assert header == SHEET_AS_TEXT[0]
    assert rows == SHEET_AS_TEXT[1:]


def test_empty_trailing_rows_and_columns_of_an_export_are_dropped(tmp_path):
    """A blank row inside the data stays, as a row of blanks, so that `rows[i]` remains row `i + 2` of the sheet."""
    path = tmp_path / "sheet.csv"
    path.write_text(
        "Dataset,Raw_Labels,proposed_label,,\nzooscan,Copepoda,copepoda,,\n,,,,\nuvp5,detritus,,,\n\n,,,,\n", encoding="utf-8"
    )

    header, rows = atc.read_sheet(path)
    assert header == ["Dataset", "Raw_Labels", "proposed_label"]
    assert rows == [["zooscan", "Copepoda", "copepoda"], ["", "", ""], ["uvp5", "detritus", ""]]


def test_a_row_an_export_ended_early_is_padded(tmp_path):
    """Some exports drop the empty cells a row ends with; what the row lacks is blank, not an error of shape."""
    path = tmp_path / "sheet.csv"
    path.write_text("Dataset,Raw_Labels,proposed_label,qualifier\nzooscan,Copepoda,copepoda\n\nuvp5,x\n", encoding="utf-8")

    assert atc.read_sheet(path)[1] == [["zooscan", "Copepoda", "copepoda", None], [None] * 4, ["uvp5", "x", None, None]]


def test_column_names_of_an_export_may_carry_stray_spaces(tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text(" Dataset ; Raw_Labels;proposed_label \nzooscan;Copepoda;copepoda\n", encoding="utf-8")

    assert atc.read_sheet(path) == (["Dataset", "Raw_Labels", "proposed_label"], [["zooscan", "Copepoda", "copepoda"]])


def test_the_delimiter_is_the_one_that_splits_both_key_columns_apart(tmp_path):
    """A `;` inside a column name does not make a comma export ambiguous; a first row that two delimiters both split into
    the key columns does, and which one the spreadsheet used is not the tool's to guess."""
    path = tmp_path / "sheet.csv"
    path.write_text("Dataset,Raw_Labels,notes;Dataset\nzooscan,Copepoda,x\n", encoding="utf-8")
    assert atc.read_sheet(path)[0] == ["Dataset", "Raw_Labels", "notes;Dataset"]

    path.write_text(
        'Dataset;Raw_Labels;"order: proposed_label, Dataset, Raw_Labels, Genus"\nzooscan;Copepoda;x\n', encoding="utf-8"
    )
    with pytest.raises(atc.CurationError, match="row 1 has to hold the column names"):
        atc.read_sheet(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"Dataset|Raw_Labels\nzooscan|Copepoda\n", "row 1 has to hold the column names"),
        (b"\nDataset,Raw_Labels\nzooscan,Copepoda\n", "row 1 has to hold the column names"),
        (
            b"Dataset,,Raw_Labels\nzooscan,x,Copepoda\n",
            r"row 1 has to hold the column names, found \['Dataset', '', 'Raw_Labels'\]",
        ),
        # A name of blanks only looks like no name in a spreadsheet.
        (
            b"Dataset,Raw_Labels,   \nzooscan,Copepoda,a value under no name\n",
            r"row 1 has to hold the column names, found \['Dataset', 'Raw_Labels', '   '\]",
        ),
        (
            b"Dataset,Raw_Labels,\nzooscan,Copepoda\nuvp5,x,orphan value\n",
            "row 3 holds 'orphan value' beyond the last named column",
        ),
        ("Dataset,Raw_Labels\nzooscan,Copépoda\n".encode("cp1252"), "not UTF-8"),
        (b"Dataset,Raw_Labels\nzooscan," + b"x" * 200_000 + b"\n", "cannot be read as delimited text"),
        (b"", "is empty"),
        (b"\n\n", "is empty"),
        (b",,\n,,\n", "row 1 has to hold the column names"),
    ],
)
def test_an_export_that_cannot_be_read_unambiguously_is_refused(tmp_path, content, message):
    path = tmp_path / "sheet.csv"
    path.write_bytes(content)
    with pytest.raises(atc.CurationError, match=message):
        atc.read_sheet(path)


def test_a_worksheet_name_only_applies_to_a_workbook(tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text("Dataset,Raw_Labels\nzooscan,Copepoda\n", encoding="utf-8")
    with pytest.raises(atc.CurationError, match="only applies to a workbook"):
        atc.read_sheet(path, worksheet="Hoja1")


def test_a_workbook_without_openpyxl_is_refused_with_the_way_out(tmp_path, monkeypatch):
    """`openpyxl` is not a runtime dependency: the error has to say how to proceed, not surface an ImportError."""
    monkeypatch.setitem(sys.modules, "openpyxl", None)  # makes `import openpyxl` raise ImportError
    path = tmp_path / "Taxonomy.xlsx"
    path.write_bytes(b"not read")
    with pytest.raises(atc.CurationError, match=r"needs openpyxl.*dev dependency group.*UTF-8 CSV"):
        atc.read_sheet(path)


def test_openpyxl_is_declared_for_development_only():
    """The workbook tests below skip where `openpyxl` is absent; the `dev` group is what keeps CI from skipping them."""
    with (root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)

    assert any(requirement.startswith("openpyxl") for requirement in project["dependency-groups"]["dev"])
    assert not any(requirement.startswith("openpyxl") for requirement in project["project"]["dependencies"])


def _write_workbook(path, sheets: dict[str, list[list[object]]], merged: tuple[str, ...] = ()) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        worksheet = workbook.create_sheet(name)
        for row in rows:
            worksheet.append(row)
        for cell_range in merged:
            worksheet.merge_cells(cell_range)
    workbook.save(path)


def test_a_workbook_is_read_with_its_cell_types(tmp_path):
    path = tmp_path / "Taxonomy.xlsx"
    _write_workbook(
        path,
        {
            "Hoja1": [
                ["Dataset", "Raw_Labels", "aphia_ID", "ecotaxa_ID"],
                ["zooscan", "Copepoda", 1080, None],
                [None] * 4,
                ["uvp5", "x", None, 5],
            ]
        },
    )

    header, rows = atc.read_sheet(path)
    assert header == ["Dataset", "Raw_Labels", "aphia_ID", "ecotaxa_ID"]
    assert rows == [["zooscan", "Copepoda", 1080, None], [None] * 4, ["uvp5", "x", None, 5]]


@pytest.mark.parametrize("name", ["Taxonomy.XLSX", "Taxonomy.xlsm"])
def test_a_workbook_is_recognised_by_its_suffix_whatever_its_case(tmp_path, name):
    """`.xlsx` and `.xlsm`, in whatever case the sender's system wrote them, name a workbook: read as delimited text, it
    would be refused as not UTF-8."""
    path = tmp_path / name
    _write_workbook(path, {"Hoja1": [["Dataset", "Raw_Labels"], ["zooscan", "Copepoda"]]})

    assert atc.read_sheet(path) == (["Dataset", "Raw_Labels"], [["zooscan", "Copepoda"]])


def test_an_empty_worksheet_is_refused(tmp_path):
    """A worksheet that holds nothing is refused as an empty export is, with a message that names the file rather than
    with a traceback: whoever applies the sheet learns which file came back empty."""
    path = tmp_path / "Taxonomy.xlsx"
    _write_workbook(path, {"Hoja1": []})
    with pytest.raises(atc.CurationError, match=r"Taxonomy\.xlsx is empty"):
        atc.read_sheet(path)


def test_a_workbook_with_several_worksheets_needs_one_chosen(tmp_path):
    path = tmp_path / "Taxonomy.xlsx"
    _write_workbook(
        path, {"Hoja1": [["Dataset", "Raw_Labels"], ["zooscan", "a"]], "notes": [["Dataset", "Raw_Labels"], ["uvp5", "b"]]}
    )

    with pytest.raises(atc.CurationError, match="choose one with --worksheet"):
        atc.read_sheet(path)
    with pytest.raises(atc.CurationError, match="has no worksheet 'Sheet1'"):
        atc.read_sheet(path, worksheet="Sheet1")
    assert atc.read_sheet(path, worksheet="notes")[1] == [["uvp5", "b"]]


def test_a_formula_cell_is_refused(tmp_path):
    """A formula has no value until a spreadsheet computes it; reading its cached result would be a guess."""
    path = tmp_path / "Taxonomy.xlsx"
    _write_workbook(path, {"Hoja1": [["Dataset", "Raw_Labels", "proposed_label"], ["zooscan", "Copepoda", "=LOWER(B2)"]]})
    with pytest.raises(atc.CurationError, match="cell C2 holds a formula"):
        atc.read_sheet(path)


def test_merged_cells_are_refused(tmp_path):
    """Only the first cell of a merged range holds its value: the others would be read, and written, as blanks."""
    path = tmp_path / "Taxonomy.xlsx"
    _write_workbook(
        path,
        {"Hoja1": [["Dataset", "Raw_Labels", "Kingdom"], ["zooscan", "Copepoda", "animalia"], ["zooscan", "Calanus", None]]},
        merged=("C2:C3",),
    )
    with pytest.raises(atc.CurationError, match="cells C2:C3 are merged"):
        atc.read_sheet(path)


def test_a_cell_the_spreadsheet_turned_into_a_date_is_refused(tmp_path):
    """Spreadsheets retype what looks like a date; the table must get neither the date nor a guess at the text."""
    path = tmp_path / "Taxonomy.xlsx"
    row = _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Genus=datetime.datetime(2026, 12, 12))
    header, rows = _sheet(row)
    _write_workbook(path, {"Hoja1": [header, *rows]})
    table = _table(_table_row("zooscan", "Copepoda", **COPEPODA))

    with pytest.raises(atc.CurationError, match=r"sheet row 2 \('zooscan', 'Copepoda'\): Genus: .* is a datetime, not text"):
        atc.apply_curation(table, *atc.read_sheet(path))


def test_a_file_that_is_not_a_workbook_is_refused(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "Taxonomy.xlsx"
    path.write_bytes(b"Dataset,Raw_Labels\nzooscan,Copepoda\n")  # a CSV export saved under the workbook's name
    with pytest.raises(atc.CurationError, match="is not a readable workbook"):
        atc.read_sheet(path)


# ── CLI ────────────────────────────────────────────────────────────────────────────────────
def _correction() -> tuple[list[str], list[list[object]]]:
    """A sheet, typed as a workbook holds it, that corrects one row of the `workspace` table."""
    return _sheet(
        _sheet_row("zooscan", "Copepoda", proposed_label="copepoda", Kingdom="animalia", Class="copepoda", aphia_ID=1080),
        extra_columns=("instrument",),
    )


@pytest.fixture
def workspace(tmp_path):
    """A small table on disk and a CSV export of a sheet that corrects one of its rows."""
    table_path = tmp_path / "taxonomy.csv"
    table = _table(
        _table_row("zooscan", "Copepoda", **COPEPODA),
        _table_row("uvp5", "part<Copepoda", **COPEPODA, living="False", root_class="detritus", qualifier="part"),
        _table_row("uvp5", "detritus", proposed_label="detritus", living="False", root_class="detritus"),
    )
    table_path.write_text(table, encoding="utf-8", newline="")
    sheet_path = tmp_path / "sheet.csv"
    header, rows = _correction()
    with sheet_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([header, *[["" if cell is None else cell for cell in row] for row in rows]])
    return table_path, sheet_path, table


def _files(directory) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_the_cli_is_a_dry_run_unless_told_to_write(workspace, capsys):
    table_path, sheet_path, table = workspace

    assert atc.main([str(sheet_path), "--csv", str(table_path)]) == 0
    out = capsys.readouterr().out
    assert table_path.read_bytes() == table.encode()
    assert "3 rows: 1 from the sheet (0 already identical), 2 not in the sheet (1 of them follow a corrected label)." in out
    assert "Sheet-only column not written: instrument" in out
    assert "Dry run" in out


def test_a_dry_run_writes_the_change_log_and_the_log_is_exactly_the_changed_cells(workspace, capsys):
    """The change log is the reviewable record of a run, and a dry run writes it too, so that the team can review it
    before the table is touched: one tab-separated, LF-terminated line per changed cell, in table order."""
    table_path, sheet_path, table = workspace
    log_path = table_path.with_name("changes.tsv")

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--changes", str(log_path)]) == 0
    assert table_path.read_bytes() == table.encode()
    assert f"Change log written to {log_path}" in capsys.readouterr().out
    assert log_path.read_bytes().decode() == (
        "source\tDataset\tRaw_Labels\tcolumn\told\tnew\n"
        "sheet\tzooscan\tCopepoda\tPhylum\tarthropoda\t\n"
        "sheet\tzooscan\tCopepoda\twikidata_ID\tQ189973\t\n"
        "sheet\tzooscan\tCopepoda\tNCBI_ID\t6830.0\t\n"
        "sheet\tzooscan\tCopepoda\tBOLD_ID\t100.0\t\n"
        "propagated\tuvp5\tpart<Copepoda\tPhylum\tarthropoda\t\n"
        "propagated\tuvp5\tpart<Copepoda\twikidata_ID\tQ189973\t\n"
        "propagated\tuvp5\tpart<Copepoda\tNCBI_ID\t6830.0\t\n"
        "propagated\tuvp5\tpart<Copepoda\tBOLD_ID\t100.0\t\n"
    )


def test_the_cli_writes_the_table_and_the_change_log(workspace, capsys):
    table_path, sheet_path, table = workspace
    log_path = table_path.with_name("changes.tsv")

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write", "--changes", str(log_path)]) == 0
    written = table_path.read_bytes().decode()
    assert written != table
    assert b"\r" not in table_path.read_bytes()
    assert written == atc.apply_curation(table, *atc.read_sheet(sheet_path)).text
    with log_path.open(encoding="utf-8", newline="") as handle:
        log = list(csv.reader(handle, delimiter="\t"))
    assert tuple(log[0]) == atc.CHANGE_LOG_HEADER
    assert ["sheet", "zooscan", "Copepoda", "Phylum", "arthropoda", ""] in log
    assert ["propagated", "uvp5", "part<Copepoda", "BOLD_ID", "100.0", ""] in log
    assert not [line for line in log[1:] if line[2] == "detritus"]
    # A written table leaves the snapshot, the findings, the waivers and the pins behind it: the run says so.
    assert f"Wrote {table_path}. Now refresh the authority snapshot, the findings, the waivers and the pins" in (
        capsys.readouterr().out
    )

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 0
    assert "already carries this sheet; nothing written" in capsys.readouterr().out
    assert table_path.read_bytes().decode() == written


def test_the_cli_writes_nothing_when_the_sheet_is_refused(workspace, capsys):
    table_path, sheet_path, table = workspace
    sheet_path.write_text(sheet_path.read_text(encoding="utf-8") + "zooscan,Unknown,\n", encoding="utf-8")
    log_path = table_path.with_name("changes.tsv")

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write", "--changes", str(log_path)]) == 2
    assert "error: sheet row 3" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()
    assert not log_path.exists()


def test_the_cli_reports_a_missing_file_instead_of_a_traceback(workspace, capsys):
    table_path, sheet_path, _ = workspace

    assert atc.main([str(sheet_path.with_name("absent.csv")), "--csv", str(table_path)]) == 2
    assert "error:" in capsys.readouterr().err
    assert atc.main([str(sheet_path), "--csv", str(table_path.with_name("absent.csv"))]) == 2
    assert "error:" in capsys.readouterr().err


def test_the_cli_reports_a_table_that_is_not_utf8(workspace, capsys):
    """The table here lacks nothing but the right encoding, so no other refusal can stand in for this one. Decoded any
    other way, its rows would be rewritten in another encoding, or with replacement characters in a key."""
    table_path, sheet_path, table = workspace
    damaged = table.replace("uvp5,part<Copepoda,", "uvp5,part<Copépoda,").encode("cp1252")
    table_path.write_bytes(damaged)

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 2
    assert "error: 'utf-8' codec can't decode byte 0xe9" in capsys.readouterr().err
    assert table_path.read_bytes() == damaged


def test_the_cli_refuses_a_table_with_crlf_line_ends_instead_of_normalising_it(workspace, capsys):
    """Converting the line ends would rewrite every line of the table, the rows the sheet does not touch included."""
    table_path, sheet_path, table = workspace
    crlf = table.replace("\n", "\r\n").encode()
    table_path.write_bytes(crlf)

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 2
    assert "error: the table's header is not canonically serialised" in capsys.readouterr().err
    assert table_path.read_bytes() == crlf


def test_the_cli_reports_a_file_that_is_not_a_workbook(workspace, capsys):
    pytest.importorskip("openpyxl")
    table_path, sheet_path, table = workspace
    renamed = sheet_path.with_suffix(".xlsx")
    renamed.write_bytes(sheet_path.read_bytes())

    assert atc.main([str(renamed), "--csv", str(table_path), "--write"]) == 2
    assert "is not a readable workbook" in capsys.readouterr().err
    assert atc.main([str(renamed.with_name("absent.xlsx")), "--csv", str(table_path), "--write"]) == 2
    assert "error:" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()


def test_a_workbook_and_its_csv_export_give_the_same_table(workspace):
    _, sheet_path, table = workspace
    workbook_path = sheet_path.with_suffix(".xlsx")
    header, rows = _correction()
    _write_workbook(workbook_path, {"Hoja1": [header, *rows]})

    from_workbook = atc.apply_curation(table, *atc.read_sheet(workbook_path))
    from_export = atc.apply_curation(table, *atc.read_sheet(sheet_path))
    assert from_workbook.changes
    assert from_workbook == from_export


def test_the_cli_applies_the_worksheet_it_is_told_to(workspace):
    """A workbook with several worksheets can only be applied by naming one: `--worksheet` has to reach the reader."""
    table_path, sheet_path, table = workspace
    workbook_path = sheet_path.with_suffix(".xlsx")
    header, rows = _correction()
    _write_workbook(workbook_path, {"notes": [["Dataset", "Raw_Labels"], ["uvp5", "unknown"]], "Hoja1": [header, *rows]})

    assert atc.main([str(workbook_path), "--csv", str(table_path), "--worksheet", "Hoja1", "--write"]) == 0
    assert table_path.read_bytes().decode() == atc.apply_curation(table, *atc.read_sheet(sheet_path)).text


def test_a_row_an_export_cut_short_is_refused(workspace, capsys):
    table_path, sheet_path, table = workspace
    header_line = sheet_path.read_text(encoding="utf-8").splitlines()[0]
    sheet_path.write_text(f"{header_line}\nzooscan,Copepoda,animalia\n", encoding="utf-8")

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 2
    assert "must not be blank" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()


@pytest.mark.parametrize("target", ["the table", "the table, spelled another way", "the sheet"])
def test_the_cli_refuses_a_change_log_aimed_at_one_of_its_inputs(workspace, capsys, target):
    """The change log is written even in a dry run: aimed at the table or the sheet, it would destroy it."""
    table_path, sheet_path, table = workspace
    sheet_bytes = sheet_path.read_bytes()
    log_path = {
        "the table": table_path,
        "the table, spelled another way": table_path.parent / "elsewhere" / ".." / table_path.name,
        "the sheet": sheet_path,
    }[target]

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--changes", str(log_path)]) == 2
    assert "--changes names the table or the sheet" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()
    assert sheet_path.read_bytes() == sheet_bytes


def test_the_cli_leaves_the_table_alone_when_the_change_log_cannot_be_written(workspace, capsys):
    table_path, sheet_path, table = workspace

    log_path = table_path.parent / "absent" / "changes.tsv"
    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write", "--changes", str(log_path)]) == 2
    assert "error:" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()


def test_the_table_is_replaced_in_one_step(workspace):
    """Written through a temporary file beside it: the table keeps its permissions and nothing else is left behind."""
    table_path, sheet_path, table = workspace
    table_path.chmod(0o640)

    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 0
    assert table_path.read_bytes() != table.encode()
    assert stat.S_IMODE(table_path.stat().st_mode) == 0o640
    assert _files(table_path.parent) == ["sheet.csv", "taxonomy.csv"]


def test_a_write_that_fails_leaves_the_table_as_it_was(workspace, capsys, monkeypatch):
    table_path, sheet_path, table = workspace

    def disk_full(source, destination):
        raise OSError("no space left on device")

    monkeypatch.setattr(atc, "os", types.SimpleNamespace(replace=disk_full))
    assert atc.main([str(sheet_path), "--csv", str(table_path), "--write"]) == 2
    assert "error: no space left on device" in capsys.readouterr().err
    assert table_path.read_bytes() == table.encode()
    assert _files(table_path.parent) == ["sheet.csv", "taxonomy.csv"]


def test_a_table_reached_through_a_symlink_stays_a_symlink(tmp_path):
    target = tmp_path / "real.csv"
    target.write_text("old\n", encoding="utf-8")
    link = tmp_path / "link.csv"
    link.symlink_to(target)

    atc.replace_file(link, "new\n")
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "new\n"
    assert _files(tmp_path) == ["link.csv", "real.csv"]


def test_the_cli_defaults_to_the_shipped_table(workspace, capsys, monkeypatch):
    """`pz_apply_curation SHEET`, the dry run that the module docstring and the README show, works on the shipped
    table. Here the default is pointed at the workspace table: no test aims the CLI at the real file."""
    table_path, sheet_path, table = workspace
    assert atc.DEFAULT_TAXONOMY_CSV_FILENAME == DEFAULT_TAXONOMY_CSV_FILENAME
    monkeypatch.setattr(atc, "DEFAULT_TAXONOMY_CSV_FILENAME", table_path)

    assert atc.main([str(sheet_path)]) == 0
    assert f"Dry run: {table_path} was not touched" in capsys.readouterr().out
    assert table_path.read_bytes() == table.encode()


def test_the_console_script_points_at_the_tool():
    with (root / "pyproject.toml").open("rb") as handle:
        scripts = tomllib.load(handle)["project"]["scripts"]

    assert scripts["pz_apply_curation"] == f"{atc.__name__}:main"


def _run_as_a_module(*args: str, cwd, **environment: str) -> subprocess.CompletedProcess:
    """Run the tool with `python -m`, as the module docstring gives it, in a child interpreter importing this checkout."""
    python_path = os.pathsep.join([str(root), *filter(None, [os.environ.get("PYTHONPATH")])])
    return subprocess.run(
        [sys.executable, "-m", atc.__name__, *args],
        capture_output=True,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": python_path, **environment},
        timeout=120,
        check=False,
    )


def test_run_as_a_module_the_tool_exits_with_the_code_main_returns(workspace):
    """A script or a CI step that applies a sheet with `python -m` has to see a refusal as a failure."""
    table_path, sheet_path, table = workspace

    done = _run_as_a_module(str(sheet_path.with_name("absent.csv")), "--csv", str(table_path), cwd=table_path.parent)
    assert done.returncode == 2
    assert b"error:" in done.stderr
    assert table_path.read_bytes() == table.encode()


def test_the_table_and_the_change_log_are_utf8_whatever_the_locale(workspace):
    """The table and the change log are UTF-8 on any machine. The tool runs here under an ASCII locale, where a file
    opened in the locale's encoding could not hold the `é` this table carries."""
    table_path, sheet_path, table = workspace
    table_path.write_bytes(table.replace("uvp5,part<Copepoda,", "uvp5,part<Copépoda,").encode())
    log_path = table_path.with_name("changes.tsv")

    done = _run_as_a_module(
        *(str(sheet_path), "--csv", str(table_path), "--write", "--changes", str(log_path)),
        cwd=table_path.parent,
        LC_ALL="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "uvp5,part<Copépoda,animalia,,copepoda,".encode() in table_path.read_bytes()
    assert "propagated\tuvp5\tpart<Copépoda\tPhylum\tarthropoda\t\n".encode() in log_path.read_bytes()


# ── The real shipped table ─────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def shipped_table() -> str:
    with DEFAULT_TAXONOMY_CSV_FILENAME.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def test_the_synthetic_header_is_the_shipped_one(shipped_table):
    assert atc.parse_table(shipped_table)[0] == HEADER, "the engine tests above describe a table shaped like the real one"


def test_the_shipped_table_is_in_the_serialisation_the_tool_writes(shipped_table):
    """Byte-for-byte copying is only safe if every shipped line already is what `serialise_row` would produce."""
    header, records = atc.parse_table(shipped_table)

    assert "\r" not in shipped_table and shipped_table.endswith("\n")
    assert "".join([atc.serialise_row(header), *(line for line, _ in records)]) == shipped_table


def test_the_shipped_table_is_a_fixed_point_of_the_tool(shipped_table):
    """Applying the table to itself changes nothing.

    That is true only while every cell is in the form `serialise_cell` writes (identifiers as
    ``X.0``, booleans as ``True``/``False``, no stray whitespace) AND every `proposed_label`
    has one lineage and one set of authority identifiers across the whole table — the property
    R3 relies on, which the curation of 2026-12-12 (KI-33) established.
    """
    header, records = atc.parse_table(shipped_table)
    result = atc.apply_curation(shipped_table, header, [[cells[column] for column in header] for _, cells in records])

    assert result.text == shipped_table
    assert result.changes == ()
    assert (result.n_sheet_rows, result.n_sheet_rows_identical, result.n_kept_rows) == (len(records), len(records), 0)
