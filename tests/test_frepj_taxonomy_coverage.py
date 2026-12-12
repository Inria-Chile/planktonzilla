"""
(c) Inria

Network-free tests pinning the FREPJ taxonomy rows of ``planktonzilla_taxonomy.csv``
and the bytes of the 1,485-row base that precedes them (Plan 18-01).

The six tests close TAX-05 (coverage / the silent left-join guard), TAX-06
(cross-source spelling consistency + the sentinel-cascade fix), and the byte pin
of the base. They are offline BY CONSTRUCTION: every assertion reads only the
committed fixtures and the committed CSV — no HTTP, no ``build_frepj_taxonomy``
call, no live lookup.

Status, 2026-12-12. The 229 frepj rows were appended by
``utils/build_frepj_taxonomy.py`` and their external IDs were filled in by
``utils/resolve_frepj_ids.py``. The team's manual curation of 2026-12-12 (KI-33)
then edited the table by hand: it changed 189 of the 229 frepj rows and 1,249 of
the 1,485 base rows. These tests therefore no longer check what a builder wrote.
They pin the curated rows, and wherever the curation changed what a test asserts,
a comment at the assertion says what changed. Until the curation the base was
"append-only" and byte-identical to the table as it stood before the frepj rows
were appended; it is now pinned at its curated bytes (see the last test).

Nothing here asserts anything about the four external-ID columns. They were blank
when these tests were written (Plan 18-01) and were filled in afterwards (Plan
18-02); the curation then changed 422 of those cells, on 170 of the 229 rows.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


import csv
import hashlib
from pathlib import Path

from planktonzilla.planktonzilla_dataset import constants

FIXTURES = Path(__file__).parent / "fixtures" / "frepj"
CLASS_DIRS_TSV = FIXTURES / "frepj_class_dirs.tsv"
# The sha256 of the first BASE_LINE_COUNT lines of the table. The fixture keeps its file name:
# "pre_frepj" reads as "the lines that precede the frepj block", which is still what it covers.
BASELINE_SHA256 = FIXTURES / "pre_frepj_taxonomy.sha256"

# The header and the 1,485-row base (the fifteen sources the table held before the first block
# was appended) are exactly 1486 lines; the frepj rows, and every block appended since, follow
# them. This constant was called PRISTINE_LINE_COUNT, and its comment promised that those lines
# "stay byte-frozen forever". Neither holds any more: the team's manual curation of 2026-12-12
# (KI-33) rewrote 1,249 of the 1,485 rows by hand. The COUNT is what it was, because the
# curation rewrote cells and never added, dropped or moved a row.
BASE_LINE_COUNT = 1486

DATASET = "frepj"

# The 9 class-dirs whose Genus column is a ``Ge._unk*`` sentinel. The cascade must
# null Species AND resolve proposed_label to the lowercased Family field of the
# class-dir — never leaking the echoed ``ge._unk`` string. (Locks the sentinel-cascade
# fix; the generic non-null-proposed_label test would happily pass a wrong-but-non-null
# value.) The team's manual curation of 2026-12-12 (KI-33) left the nine labels and the
# nine empty Species cells as they were.
GENUS_SENTINEL_EXPECTED = {
    "Arachnida,Trombidiformes,Hydrachnidia,Ge._unk,Ge._unk": "hydrachnidia",
    "Branchiopoda,Diplostraca,Chydoridae,Ge._unk,Ge._unk": "chydoridae",
    "Copepoda,Cyclopoida,Cyclopidae,Ge._unk,Ge._unk": "cyclopidae",
    "Eurotatoria,Bdelloidea,Habrotrochidae,Ge._unk,Ge._unk": "habrotrochidae",
    "Eurotatoria,Bdelloidea,Philodinidae,Ge._unk,Ge._unk": "philodinidae",
    "Eurotatoria,Flosculariaceae,Flosculariidae,Ge._unk,Ge._unk": "flosculariidae",
    "Eurotatoria,Ploima,Lecanidae,Ge._unk,Ge._unk": "lecanidae",
    "Eurotatoria,Ploima,Notommatidae,Ge._unk,Ge._unk": "notommatidae",
    "Insecta,Diptera,Chironomidae,Ge._unk_larva_stage,Ge._unk_larva_stage": "chironomidae",
}

# Of the cells the test below reads on those nine rows (Species, proposed_label and Family), the
# curation changed one, a Family cell. On eight rows the label is still what the row's own Family
# cell holds. On the Hydrachnidia row that cell is now empty: the curation emptied it and gave the
# row AphiaID 738272, which utils/authority_snapshot.json records as the SUBORDER Hydrachnidia.
# The table has no column for a suborder, so the row's lineage now ends at the Order and the name
# survives only as the label. The curation changed ten other cells on these rows, none of which
# the test reads: that AphiaID, three Orders, five BOLD_IDs and one qualifier.
GENUS_SENTINEL_FAMILY_CELL_EMPTIED = {"Arachnida,Trombidiformes,Hydrachnidia,Ge._unk,Ge._unk"}

_HIGHER_RANKS = ("Kingdom", "Phylum", "Class", "Order", "Family")
_RANKS = (*_HIGHER_RANKS, "Genus", "Species")


def _load_frozen_class_dirs() -> list[str]:
    """Load the frozen class-dir strings exactly like ``test_frepj_layout.py``.

    Split each line on tab and take field 0 — commas inside the class-dir are
    preserved verbatim (they are the Class,Order,Family,Genus,Species tuple).
    """
    lines = CLASS_DIRS_TSV.read_text().splitlines()
    return [line.split("\t")[0] for line in lines[1:]]


def _read_csv_rows() -> list[dict]:
    """Read the committed master CSV (quoted comma-bearing Raw_Labels handled)."""
    with constants.DEFAULT_TAXONOMY_CSV_FILENAME.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _frepj_rows() -> list[dict]:
    return [r for r in _read_csv_rows() if r["Dataset"] == DATASET]


def test_frepj_coverage_matches_frozen_class_dirs():
    """TAX-05: frepj Raw_Labels set == frozen class-dir set, byte-exact, 229, unique."""
    class_dirs = _load_frozen_class_dirs()
    assert len(class_dirs) == 229

    frepj = _frepj_rows()
    raw_labels = [r["Raw_Labels"] for r in frepj]

    # No duplicate join keys — a duplicate would silently over/under-count examples.
    assert len(raw_labels) == len(set(raw_labels)), "duplicate frepj Raw_Labels found"
    assert len(raw_labels) == 229

    # Byte-exact set equality (commas and the 6-tuple anomaly preserved). This is the
    # guard against the silent left-join at generate_planktonzilla.py:215.
    assert set(raw_labels) == set(class_dirs)


def test_no_null_proposed_label_for_frepj():
    """TAX-05: every frepj row has a non-null, non-empty proposed_label."""
    empty = [r["Raw_Labels"] for r in _frepj_rows() if r["proposed_label"] is None or r["proposed_label"].strip() == ""]
    assert empty == [], f"frepj rows with empty proposed_label: {empty}"


def test_genus_sentinel_cascade_nulls_species():
    """TAX-01: the 9 Ge._unk-echo rows null Species + resolve to a family-level label.

    "Family-level" is the source's word: the label is the Family field of the class-dir,
    lowercased, on all nine rows. Since the team's manual curation of 2026-12-12 (KI-33)
    it is the row's own Family cell on eight of them only; the ninth is pinned in
    ``GENUS_SENTINEL_FAMILY_CELL_EMPTIED``.
    """
    by_label = {r["Raw_Labels"]: r for r in _frepj_rows()}

    for class_dir, expected_family in GENUS_SENTINEL_EXPECTED.items():
        assert class_dir in by_label, f"missing frepj row for {class_dir!r}"
        row = by_label[class_dir]

        # Species must be nulled by the cascade (the echoed Ge._unk must not leak).
        assert (row["Species"] or "").strip() == "", f"{class_dir!r} Species not nulled: {row['Species']!r}"

        # proposed_label must be exactly the lowercased Family field of the class-dir.
        assert row["proposed_label"] == expected_family, (
            f"{class_dir!r} proposed_label {row['proposed_label']!r} != {expected_family!r}"
        )

        # The row's Family cell holds that same name, except where the curation emptied it. Before the
        # curation this was true of all nine rows and went unasserted; it is asserted now so that the one
        # exception is pinned, and a second emptied cell, or a refilled one, turns this red.
        expected_family_cell = "" if class_dir in GENUS_SENTINEL_FAMILY_CELL_EMPTIED else expected_family
        assert row["Family"] == expected_family_cell, f"{class_dir!r} Family cell {row['Family']!r} != {expected_family_cell!r}"

        # Neither field may carry the echoed sentinel substring.
        assert "_unk" not in (row["Species"] or "")
        assert "_unk" not in row["proposed_label"]


def test_no_unk_leak_in_any_frepj_rank_or_label():
    """WR-05: NO frepj row leaks a sentinel into ANY rank column or proposed_label.

    The hardcoded ``test_genus_sentinel_cascade_nulls_species`` above only pins 9
    known rows; this asserts the GENERIC invariant over all 229 shipped rows, so a
    regression that leaked ``_unk`` (or a bare ``sp``/``sp2``) into a DIFFERENT row or
    a different rank column (e.g. Order/Family) would be caught too.

    Since the team's manual curation of 2026-12-12 (KI-33) these rows are edited by hand
    and no longer come out of the builder, whose cascade could only leak a sentinel into
    the four ranks the source spells one in (Order to Species). All seven rank columns are
    therefore scanned now, which is what "ANY rank column" always said.
    """
    bad = []
    for r in _frepj_rows():
        for col in (*_RANKS, "proposed_label"):
            val = (r[col] or "").strip().lower()
            if "_unk" in val or val in ("sp", "sp2"):
                bad.append((r["Raw_Labels"], col, r[col]))
    assert bad == [], f"sentinel leaked into a rank/label column: {bad}"


def test_shared_higher_taxa_single_spelling():
    """TAX-06: a genus shared with another source carries one higher-rank spelling.

    This still holds after the team's manual curation of 2026-12-12 (KI-33), which changed
    a cell this test reads (Class, Order, Family or Genus) on 58 of the 229 frepj rows. On
    the curated table the loop below compares 79 frepj rows, under 18 genera that another
    source also has, and each of them spells Kingdom to Family exactly as a row of that other
    source does. (Before the curation it compared 76 rows under 19 genera.)

    What the test cannot see is a genus that only frepj has. Two of those now sit under two
    parents INSIDE the frepj block, because the curation moved one of their two rows and left
    the other where it was: ``leydigia`` is under the orders ``anomopoda`` and ``diplostraca``,
    ``centropyxis`` under the classes ``tubulinea`` and ``lobosa``. The rows left behind are
    pinned as an open known issue (KI-37) in tests/test_taxonomy_known_issues.py, not here.
    """
    rows = _read_csv_rows()

    # Existing (non-frepj) genus -> set of (Kingdom..Family) spellings.
    existing = {}
    for r in rows:
        if r["Dataset"] == DATASET:
            continue
        gen = (r["Genus"] or "").strip().lower()
        if gen:
            existing.setdefault(gen, set()).add(tuple(r[rk] for rk in _HIGHER_RANKS))

    for r in _frepj_rows():
        gen = (r["Genus"] or "").strip().lower()
        if not gen or gen not in existing:
            continue
        frepj_lineage = tuple(r[rk] for rk in _HIGHER_RANKS)
        # The frepj higher-rank spellings must be byte-identical to an existing
        # spelling for that genus — no shared higher taxon may carry two spellings.
        assert frepj_lineage in existing[gen], (
            f"genus {gen!r}: frepj lineage {frepj_lineage} not among existing {sorted(existing[gen])}"
        )


def test_base_rows_are_pinned_byte_for_byte():
    """The header and the 1,485-row base hash to the digest committed in the fixture.

    This test was ``test_existing_rows_byte_frozen``, and its claim was "append-only": the
    lines that were there before the frepj rows never change. That is no longer true, so the
    name went with the claim. The team's manual curation of 2026-12-12 (KI-33) rewrote 1,249
    of the 1,485 base rows by hand, on purpose, and the fixture was re-pinned to the curated
    bytes on that date. The base is no longer pristine, and no longer frozen: it is the
    curated base.

    What the pin guards now is that nothing rewrites the curated base UNNOTICED. The block
    builders under ``utils/`` each rewrite part of this file when run (they are kept as the
    record of how a block was first derived, and are not to be run against the committed
    table any more), and a later append or a merge resolution can disturb the lines above
    it. None of that may reach the base silently. A later deliberate curation of the base
    will change the digest as well; the fixture is then re-pinned in the same change, and
    the change says why.

    The digest is taken over bytes, so line endings and quoting count. The blocks appended
    after the base are outside it. Their own tests cover them, and
    tests/test_taxonomy_authority_crosschecks.py compares the digest of the whole file with
    the one recorded in ``utils/authority_snapshot.json``.
    """
    expected = BASELINE_SHA256.read_text().strip()

    raw = constants.DEFAULT_TAXONOMY_CSV_FILENAME.read_bytes()
    prefix = b"".join(raw.splitlines(keepends=True)[:BASE_LINE_COUNT])
    actual = hashlib.sha256(prefix).hexdigest()

    # Changed by the curation: the expected digest (e79b72ad... before, 0f5927f2... now), and the message,
    # which used to say the rows "are no longer byte-frozen".
    assert actual == expected, (
        "the header + 1,485 base rows no longer match the pinned digest: either something rewrote the curated "
        "base, or the base was curated again and tests/fixtures/frepj/pre_frepj_taxonomy.sha256 was not re-pinned"
    )
