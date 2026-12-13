"""
(c) Inria

Pinning tests for `planktonzilla_taxonomy.csv` — they assert the CURRENT state of the table,
one known issue at a time, as `planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md`
records it (resolved issues are written up in the sibling `RESOLVED_ISSUES.md`).

The table is hand-curated. In the team's manual curation of 2026-12-12 (KI-33) the taxonomists
reviewed a spreadsheet of the table — "the curation sheet" below — that held 2,006 of its 2,358
rows, every one of them living in the sheet, and the sheet's values were applied as they stand.
That corrected most of the table, and it changed what this file pins:

  * KI-8, KI-9, KI-10 and KI-13 were RESOLVED by that curation. Their tests stay as regression
    guards: each asserts the fix and, where something of the same shape is left, pins that
    residue by identity, so that one more case turns the test red.
  * KI-11 was resolved earlier (2026-07-13: the `QUALIFIERS` vocabulary was widened, with no
    CSV change). Its test has been such a guard ever since — every `qualifier` in the CSV is a
    recognized value — and it held through the curation because the vocabulary was widened
    again, by the six qualifiers the curation introduced.
  * KI-12 is still OPEN and is pinned as it stands.
  * KI-34 to KI-37 are NEW: what the curation did not review, and what it left or introduced
    in the rows it did review. They are pinned by identity and by count.

These tests PIN the table; they do NOT fix it. A failing assertion means the CSV has changed:
update the pin deliberately, in the same change and together with the known-issue entry it
belongs to, never silently. The table itself is no longer frozen. The datasets and models
published on HuggingFace Hub still are. An edit of this table reaches the published dataset when
a build that took its taxonomy from the table is pushed to the Hub; any `pz_planktonzilla` run
with a `base` takes it from the table by default (`sync_taxonomy` defaults to `true`; KI-33), and
no golden-output diff harness exists yet to compare such a build with the published reference.

KI-8..KI-13 were established by a two-method audit (deterministic checks + a 27-agent
adversarially-verified multi-lens audit) on 2026-07-13, each independently re-verified;
KI-34..KI-37 were measured on the curated table on 2026-12-12. Row numbers are 0-based data
rows (CSV line = row + 2), as in the known-issue entries.

Network-free: reads only the committed CSV.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import csv
import re
from collections import Counter, defaultdict
from itertools import pairwise

import pytest

from planktonzilla.planktonzilla_dataset.constants import QUALIFIERS

_CSV_PATH = root / "planktonzilla" / "planktonzilla_dataset" / "planktonzilla_taxonomy.csv"

RANKS = ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")
# Columns that are normalized to lowercase (Raw_Labels intentionally keeps source casing).
NORMALIZED_COLUMNS = (*RANKS, "proposed_label", "root_class", "qualifier")
ID_COLUMNS = ("wikidata_ID", "aphia_ID", "NCBI_ID", "ecotaxa_ID", "BOLD_ID")
# The four identifiers that belong to a `proposed_label`: one value on every row of the label, or none on any.
# `ecotaxa_ID` is not one of them any more — since the curation it belongs to the row (KI-35).
AUTHORITY_ID_COLUMNS = ("wikidata_ID", "aphia_ID", "NCBI_ID", "BOLD_ID")


@pytest.fixture(scope="module")
def rows():
    with _CSV_PATH.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _key(row):
    """A row's identity: the `(Dataset, Raw_Labels)` pair `build_taxonomy_lookup` keys the table on."""
    return (row["Dataset"], row["Raw_Labels"])


def _label(row):
    """A row's `proposed_label` as the guards compare it: surrounding whitespace and case ignored."""
    return row["proposed_label"].strip().lower()


def _values_by_label(rows, column):
    """proposed_label -> the distinct cells its rows hold in `column`; a blank cell counts, as ''."""
    values = defaultdict(set)
    for r in rows:
        if _label(r):
            values[_label(r)].add(r[column].strip())
    return dict(values)


def test_table_row_count_anchor(rows):
    """Sanity anchor: the 1,485-row base + 229 frepj (v1.2) + 44 daplankton + 600 Tara Pacific, expected schema.

    The counts are what they were: the team's manual curation of 2026-12-12 (KI-33) rewrote
    cells and never added, removed or moved a row. What it ended is the byte-freeze of the
    1,485-row base — 1,249 of those rows changed, on purpose — so the sha256 over the first
    1,486 lines (tests/test_frepj_taxonomy_coverage.py::test_base_rows_are_pinned_byte_for_byte,
    fixture tests/fixtures/frepj/pre_frepj_taxonomy.sha256) was re-pinned to the curated bytes.
    The later blocks were APPENDED after the base and are covered by their own tests
    (tests/test_frepj_taxonomy_coverage.py, tests/test_daplankton_taxonomy_coverage.py,
    tests/test_tara_pacific_taxonomy.py).
    """
    assert len(rows) == 1485 + 229 + 44 + 600
    assert {*NORMALIZED_COLUMNS, *ID_COLUMNS, "Dataset", "Raw_Labels", "plankton", "living"} <= set(rows[0])
    # The pins below name rows by `(Dataset, Raw_Labels)`, so that pair has to be unique.
    assert len({_key(r) for r in rows}) == len(rows)


def test_the_flags_agree_with_root_class_on_every_row(rows):
    """`living` is `True` exactly on the rows whose `root_class` is `living`, and every `plankton` row is one of them.

    KNOWN_ISSUES.md lists the first as a verified non-issue; both held on all 2,358 rows before
    and after the team's manual curation of 2026-12-12 (KI-33), which moved seven rows from
    `artefact` to `living` and set `living` with them. Only the Tara Pacific block was checked
    before (tests/test_tara_pacific_taxonomy.py::test_living_agrees_with_root_class), so a later
    sheet that changes one of these columns without the others would have passed.
    """
    assert [_key(r) for r in rows if (r["living"] == "True") != (r["root_class"] == "living")] == []
    assert [_key(r) for r in rows if r["plankton"] == "True" and r["living"] != "True"] == []
    assert {r["plankton"] for r in rows} | {r["living"] for r in rows} == {"True", "False"}


# --- KI-8 (RESOLVED 2026-12-12): no taxon sits in a rank slot its suffix contradicts ---
# Endings that mark one rank, with the column each belongs in: the three KI-8 was about, and the zoological family
# ending. `-aceae` is deliberately absent — it marks a family in botany, but two rotifer ORDERS (`collothecaceae`,
# `flosculariaceae`) legitimately end in it.
RANK_OF_SUFFIX = {"phyceae": "Class", "ales": "Order", "phyta": "Phylum", "idae": "Family"}


def _rank_columns(rows):
    """taxon name -> the set of rank columns it occupies, anywhere in the table."""
    columns = defaultdict(set)
    for r in rows:
        for rank in RANKS:
            if name := r[rank].strip().lower():
                columns[name].add(rank)
    return dict(columns)


def test_ki8_no_rank_column_contamination(rows):
    """Regression guard: KI-8 was resolved by the team's manual curation of 2026-12-12 (KI-33).

    Rows 153, 817 and 1126 were repaired by BLANKING the slot the stray name sat in, so
    `azadinium caudatum` and `pseudochattonella farcimen` skip a rank instead (KI-36, pinned
    below). On row 817, and on row 1739, the daplankton row of the same species, the Order
    `kathablepharidacea` was blanked as well, so `katablepharis remigera` skips two ranks,
    Class and Order. Row 945, `neomoelleria cornuta`, was relabelled `eucampia cornuta` and
    given a complete lineage.
    """
    columns = _rank_columns(rows)
    # The four names KI-8 listed, each now in its own rank column and nowhere else. Before the curation
    # `bacillariophyceae` was also in Order and Family (row 945), `dinophyceae` also in Order (row 153),
    # `florenciellales` also in Family (row 1126) and `cryptophyta` also in Class (row 817, and row 1739, the
    # daplankton row of the same species).
    assert columns.get("bacillariophyceae") == {"Class"}
    assert columns.get("dinophyceae") == {"Class"}
    assert columns.get("florenciellales") == {"Order"}
    assert columns.get("cryptophyta") == {"Phylum"}
    # The rule behind those four, as far as the curated table of 2026-12-12 proves it: a name with one of the endings of
    # RANK_OF_SUFFIX sits only in the rank column that ending marks.
    misplaced = {
        name: sorted(found)
        for name, found in columns.items()
        for suffix, rank in RANK_OF_SUFFIX.items()
        if name.endswith(suffix) and found != {rank}
    }
    assert not misplaced, f"a taxon sits in a rank slot its suffix contradicts: {misplaced}"
    # And no name occupies two rank columns at all, except a genus name that is also a species epithet (`Species`
    # holds the epithet only): the tautonym Porpita porpita, and Tripos beside Dinophysis tripos. Eight names did
    # before the curation. A legitimate homonym across ranks has to be added here deliberately.
    assert {name: found for name, found in columns.items() if len(found) > 1} == {
        "porpita": {"Genus", "Species"},
        "tripos": {"Genus", "Species"},
    }


# --- KI-9 (RESOLVED 2026-12-12): no uppercase character in any normalized column ---
def test_ki9_no_uppercase_in_normalized_columns(rows):
    """Regression guard: KI-9 was resolved by the team's manual curation of 2026-12-12 (KI-33)."""
    offenders = [(col, r[col]) for r in rows for col in NORMALIZED_COLUMNS if r[col] != r[col].lower()]
    # Before the curation there was exactly one: proposed_label='Eukaryota' (row 671, `global_uvp5/Eukaryota`),
    # which now reads 'eukaryota'.
    assert offenders == []


# --- KI-10 (RESOLVED 2026-12-12): identical fish-egg taxa no longer carry both `plankton` flags ---
def _plankton_splits(rows):
    """{(proposed_label, qualifier, root_class): its plankton=False rows}, for each group carrying BOTH flags."""
    flags, not_plankton = defaultdict(set), defaultdict(list)
    for r in rows:
        group = (_label(r), r["qualifier"].strip(), r["root_class"].strip())
        flags[group].add(r["plankton"].strip())
        if r["plankton"].strip() == "False":
            not_plankton[group].append(_key(r))
    return {group: not_plankton[group] for group, seen in flags.items() if len(seen) > 1}


def test_ki10_no_fish_egg_plankton_flag_contradiction(rows):
    """Regression guard: KI-10 was resolved by the team's manual curation of 2026-12-12 (KI-33).

    Rows 389/390 were `clupeiformes` + `egg` and rows 645/646 `engraulidae` + `egg`; each pair
    was identical in every other respect and split True/False on `plankton`. The curation
    relabelled the four rows (`engraulidae`, `sardina`, `actinopterygii` and `egg`, in row
    order) and made every one of them plankton=True. KI-10's softer second half went with it:
    the four `teleostei` larvae rows that were plankton=False are `chordata` larvae with
    plankton=True.
    """
    fish_eggs = {
        (_label(r), r["plankton"].strip())
        for r in rows
        if r["qualifier"].strip() == "egg" and _label(r) in {"clupeiformes", "engraulidae"}
    }
    # No `clupeiformes` egg row is left, and the one `engraulidae` egg row (row 389, `zoocamnet/egg_Engraudilae`)
    # is plankton. Before the curation each of the two labels gave {"True", "False"}.
    assert fish_eggs == {("engraulidae", "True")}


def test_ki10_residual_plankton_flag_splits(rows):
    """Pin (what is left of KI-10's shape): four (proposed_label, qualifier, root_class) groups carry both flags.

    Each group is listed with its rows flagged plankton=False. The `chordata` and `cnidaria`
    rows were in the curation sheet, so the flag is the team's own value: they are adult fish
    and polyps, which reads as a statement about the specimen rather than a contradiction
    about the taxon (the `chordata` split predates the curation; the polyps were plankton=True
    before it). The `egg` and `mix` rows are two of the 14 living rows the sheet left out
    (KI-34), so nobody reviewed them. A fifth group, or one more False row, turns this red.
    """
    assert _plankton_splits(rows) == {
        ("chordata", "full_body", "living"): [("jedioceans", "LClass_32.1Adult_Fish"), ("zoolake", "fish")],
        ("cnidaria", "full_body", "living"): [("jedioceans", "LClass_31.Polyp"), ("jedioceans", "LClass_Polyp")],
        ("egg", "egg", "living"): [("global_uvp5", "like<egg")],
        ("mix", "mix", "living"): [("jedioceans", "LClass_multiple")],
    }


# --- KI-11 (RESOLVED 2026-07-13): every CSV qualifier is a recognized vocabulary value ---
def test_ki11_qualifier_vocabulary_complete(rows):
    # constants.QUALIFIERS is the authoritative vocabulary; an empty cell = "unqualified".
    # part_carapace/part_skin/part_trunk are now members (the KI-11 widening), so the CSV
    # conforms. Fails if a future CSV adds a qualifier without updating the constant — as the
    # team's manual curation of 2026-12-12 (KI-33) would have, with its six new values (juvenile,
    # brooding, resting_stage, chain, colony, poor_focus), had the constant not been widened
    # in the same change.
    assert len(QUALIFIERS) == len(set(QUALIFIERS)), "constants.QUALIFIERS has duplicate entries"
    seen = {r["qualifier"].strip() for r in rows}
    unrecognized = seen - set(QUALIFIERS) - {""}
    assert not unrecognized, f"CSV qualifier value(s) absent from constants.QUALIFIERS: {sorted(unrecognized)}"


# --- KI-12 (OPEN): integer IDs serialized as floats ('X.0'); wikidata clean 'Qxxxx' ---
def test_ki12_float_serialized_ids(rows):
    float_int = re.compile(r"^\d+\.0+$")
    for col in ("aphia_ID", "NCBI_ID", "BOLD_ID"):
        vals = [r[col].strip() for r in rows if r[col].strip()]
        assert vals, f"{col} unexpectedly empty"
        assert all(float_int.match(v) for v in vals), f"{col} is expected to be entirely 'X.0'-formatted"
    wikidata = [r["wikidata_ID"].strip() for r in rows if r["wikidata_ID"].strip()]
    assert all(re.match(r"^Q\d+$", v) for v in wikidata)


# --- KI-13 (RESOLVED 2026-12-12): no external ID is stamped on two taxa, bar the residue pinned here ---
# Every identifier that still sits on two `proposed_label`s, per authority column. Three pairs involve an
# association label — a diatom with its epibiont or symbiont — that carries ONE partner's identifiers, in three
# columns each: the host diatom's for `chaetoceros inter. calothrix` and `climacodium crocosphaera`, the ciliate's
# for `chaetoceros inter ciliate` (KI-37). The fourth is BOLD 20 on `arthropoda` and `hexapoda`, two labels that
# have no row in the curation sheet (KI-34).
IDS_ON_TWO_LABELS = {
    "wikidata_ID": {
        "Q1761179": {"chaetoceros", "chaetoceros inter. calothrix"},
        "Q106345": {"chaetoceros inter ciliate", "ciliophora"},
        "Q25366289": {"climacodium", "climacodium crocosphaera"},
    },
    "aphia_ID": {
        "148985.0": {"chaetoceros", "chaetoceros inter. calothrix"},
        "11.0": {"chaetoceros inter ciliate", "ciliophora"},
        "196803.0": {"climacodium", "climacodium crocosphaera"},
    },
    "NCBI_ID": {
        "49237.0": {"chaetoceros", "chaetoceros inter. calothrix"},
        "5878.0": {"chaetoceros inter ciliate", "ciliophora"},
        "2022333.0": {"climacodium", "climacodium crocosphaera"},
    },
    "BOLD_ID": {"20.0": {"arthropoda", "hexapoda"}},
}


def _ids_on_two_labels(rows, column):
    """{identifier: the proposed_labels carrying it}, for each value of `column` found under more than one label."""
    labels = defaultdict(set)
    for r in rows:
        if r[column].strip():
            labels[r[column].strip()].add(_label(r))
    return {value: found for value, found in labels.items() if len(found) > 1}


def test_ki13_no_id_shared_by_two_labels_beyond_the_residue(rows):
    """Regression guard: KI-13 was resolved by the team's manual curation of 2026-12-12 (KI-33).

    Before it, 47 NCBI, 22 aphia, 26 wikidata and 73 BOLD identifiers sat on more than one
    label. What is left is `IDS_ON_TWO_LABELS`, pinned in full: one more shared identifier, in
    any of the four columns, turns this red.
    """
    # The collision the old pin named: NCBI 418941 on `discosphaera tubifera` and `rhabdosphaera clavigera`.
    # The curation blanked the NCBI cell of both rows, and the id is on no row now.
    assert not [_key(r) for r in rows if r["NCBI_ID"].strip() == "418941.0"]
    assert {column: _ids_on_two_labels(rows, column) for column in AUTHORITY_ID_COLUMNS} == IDS_ON_TWO_LABELS


# --- Guardrail (verified NON-issue): the FORWARD ID mapping is clean ---
def test_forward_id_mapping_is_clean(rows):
    """In each authority column a proposed_label carries ONE identifier on all of its rows, or none on any.

    Two halves. No label carries two different identifiers: 0 conflicts, as before. And — new
    with the team's manual curation of 2026-12-12 (KI-33), and stronger — no label is filled on
    some of its rows and blank on others; before it six labels were, in each of the four columns
    (`branchiopoda`, `calanoida`, `copepoda`, `cyclopoida`, `harpacticoida`, `ostracoda`).
    Together they make an authority identifier a property of the label and not of the row,
    which is the rule that carried the curation's corrections to the rows of the same label
    that its sheet did not contain. `ecotaxa_ID` used to be covered here and no longer is: it
    stopped being one value per label (KI-35, pinned below).
    """
    for col in AUTHORITY_ID_COLUMNS:
        values = _values_by_label(rows, col)
        conflicting = {label: sorted(found - {""}) for label, found in values.items() if len(found - {""}) > 1}
        assert not conflicting, f"{col} unexpectedly maps a taxon to >1 id: {conflicting}"
        partly_blank = sorted(label for label, found in values.items() if "" in found and len(found) > 1)
        assert not partly_blank, f"{col} is filled on some rows of a taxon and blank on others: {partly_blank}"


# --- KI-34 (OPEN): rows the curation sheet did not contain ---
# The 14 rows the table marks living although the sheet of the 2026-12-12 curation leaves them out, in table order,
# each with the label it carries. Some of those labels are a taxon a reviewer would question: a flea genus for
# `Echidnophaga`, the land-snail genus Helix for `helix`, the millipede genus Shelleyomorpha for `LClass_shell`,
# the class Thecofilosea for `unknown`.
KI34_LIVING_ROWS_OUTSIDE_THE_SHEET = [
    ("uvp6net", "dead<house", "appendicularia"),
    ("jedioceans", "LClass_crus_doubt", "arthropoda"),
    ("planktoscope", "frustule", "bacillariophyceae"),
    ("global_uvp5", "Echidnophaga", "echidnophaga"),
    ("global_uvp5", "like<egg", "egg"),
    ("global_uvp5", "helix", "helix"),
    ("jedioceans", "LClass_multiple", "mix"),
    ("planktoscope", "pollen", "pollen"),
    ("whoi", "pollen", "pollen"),
    ("jedioceans", "LClass_shell", "shelleyomorpha"),
    ("global_uvp5", "unknown", "thecofilosea"),
    ("jedioceans", "LClass_Barnacle_exuviae", "thecostraca"),
    ("jedioceans", "LClass_Pa.37.Barnacle_exuviae", "thecostraca"),
    ("tara_pacific_decknet", "pollen", "pollen"),
]


def test_ki34_living_rows_the_curation_sheet_omits(rows):
    """Pin (KI-34): the 14 rows above still exist, are still living=True and still carry the label shown.

    The sheet is not in the repository, so "outside the sheet" cannot be recomputed here and
    the rows are pinned by identity instead. The arithmetic that singles them out: the sheet
    held 2,006 rows, every one of them living, and the table has 2,020 living rows. The other
    338 rows are non-living and were not part of the review either. Whatever the team decides
    for the 14 — review them, or mark them non-living — changes this pin with that decision.
    """
    pinned = {(dataset, raw_label) for dataset, raw_label, _ in KI34_LIVING_ROWS_OUTSIDE_THE_SHEET}
    still_living = [(*_key(r), r["proposed_label"]) for r in rows if _key(r) in pinned and r["living"] == "True"]
    assert still_living == KI34_LIVING_ROWS_OUTSIDE_THE_SHEET
    assert Counter(r["living"] for r in rows) == {"True": 2020, "False": 338}


# Labels the team moved every reviewed row away from (`arthropoda` became `crustacea` on 20 rows, `thecostraca`
# became `cirripedia` on 10, `other` and `shape` became `other_living` or `gelatinous`, ...), with the number of
# rows that still carry each one. No reviewed row does, so all of these rows are rows outside the sheet.
KI34_LABELS_THE_REVIEWED_ROWS_LEFT = {
    "other": 36,
    "shape": 24,
    "arthropoda": 15,
    "chromista": 5,
    "hexapoda": 2,
    "thecostraca": 2,
    "thecofilosea": 1,
}


def test_ki34_labels_the_reviewed_rows_left_live_on_outside_the_sheet(rows):
    """Pin (KI-34): seven labels survive only on rows the team did not review, 85 rows in all.

    A row outside the curation sheet keeps its own `proposed_label`, so a label the team renamed
    or split on the rows they reviewed lives on in the rows they did not. `pz_apply_curation`
    reports exactly these counts when the sheet is applied to the table as it stood before the
    curation (applied to the curated table it reports none: the reviewed rows already carry the
    sheet's labels, so the sheet moves no row away from a label); here, without the sheet, they
    are pinned as the number of rows each label still has. 81 of the 85 rows are non-living parts
    and buckets (`part<Crustacea`, `wing`, `dark`, ...); the four living ones are among the 14
    rows pinned above. Whether these rows should follow the reviewed rows to the new label is
    the team's decision, and it changes this pin.
    """
    left = [r for r in rows if _label(r) in KI34_LABELS_THE_REVIEWED_ROWS_LEFT]
    assert Counter(_label(r) for r in left) == KI34_LABELS_THE_REVIEWED_ROWS_LEFT
    assert len(left) == 85
    assert sorted(_key(r) for r in left if r["living"] == "True") == [
        ("global_uvp5", "unknown"),
        ("jedioceans", "LClass_Barnacle_exuviae"),
        ("jedioceans", "LClass_Pa.37.Barnacle_exuviae"),
        ("jedioceans", "LClass_crus_doubt"),
    ]
    assert Counter(r["root_class"] for r in left) == {"artefact": 52, "detritus": 29, "living": 4}


# --- KI-35 (OPEN): `ecotaxa_ID` mixes two id spaces and is no longer one value per label ---
def _ecotaxa_kind(value):
    """`blank`, `single` (one id) or `list` (several ids joined by `;`)."""
    if not value:
        return "blank"
    return "list" if ";" in value else "single"


def test_ki35_ecotaxa_id_mixes_two_id_spaces(rows):
    """Pin (KI-35): what `ecotaxa_ID` holds since the team's manual curation of 2026-12-12 (KI-33).

    On the rows it reviewed, the team blanked the legacy crosswalk and wrote new ids on 472 of
    them: every Tara Pacific row of the sheet, and eight others. They are EcoTaxa taxon ids but
    840627; whether they are meant as the taxon the images were annotated with or as the one
    EcoTaxa uses today is the open question of KI-35. On the 352 rows it did not review the
    legacy values stayed: 106 `;`-lists and 21 single ids. The value alone does not say which id
    space a cell is from (the legacy ids run from 111 to 750, and 233 and 342 are among the
    modern ones), so the mix is pinned by count and by identity. Before the curation the column
    held 835 blanks, 925 single ids and 598 lists.
    """
    assert Counter(_ecotaxa_kind(r["ecotaxa_ID"]) for r in rows) == {"blank": 1759, "single": 493, "list": 106}
    # A modern id names an EcoTaxa taxon, not a `proposed_label`, so the column is no longer one value per label.
    # Before the curation no label had two values.
    assert sum(len(found - {""}) > 1 for found in _values_by_label(rows, "ecotaxa_ID").values()) == 43
    # KI-35 records that 840627 is not an EcoTaxa taxon id at all. It sits on the five `tripos furca` rows, and the
    # same number is in their `aphia_ID` cell, where it is the WoRMS id of Tripos furca. The Tara Pacific class map
    # (planktonzilla/dataset_import/tara_pacific_classes.tsv) has EcoTaxa taxon 31594 for the two Tara ones.
    assert [(*_key(r), r["proposed_label"], r["aphia_ID"]) for r in rows if r["ecotaxa_ID"] == "840627"] == [
        ("flowcamnet", "Neoceratium furca", "tripos furca", "840627.0"),
        ("medplanktonset", "Tripos_furca", "tripos furca", "840627.0"),
        ("planktoscope", "Neoceratium furca_Neoceratium", "tripos furca", "840627.0"),
        ("tara_pacific_bongo", "Neoceratium furca<Neoceratium", "tripos furca", "840627.0"),
        ("tara_pacific_decknet", "Neoceratium furca<Neoceratium", "tripos furca", "840627.0"),
    ]
    # Every `;`-list is a legacy value: 104 are on non-living rows, and these two on living rows the sheet leaves
    # out (KI-34).
    assert [_key(r) for r in rows if r["living"] == "True" and ";" in r["ecotaxa_ID"]] == [
        ("uvp6net", "dead<house"),
        ("global_uvp5", "like<egg"),
    ]


# --- KI-36 (OPEN): 49 rows skip a taxonomic rank ---
# (proposed_label, the ranks its lineage leaves blank above its deepest populated one) -> rows. Every row of each
# of these labels has the gap.
RANK_GAPS = {
    ("azadinium caudatum", ("Order",)): 1,
    ("bacteriastrum", ("Order",)): 6,
    ("branchiostoma lanceolatum", ("Order",)): 1,
    ("chaetoceros", ("Order",)): 16,
    ("chaetoceros affinis", ("Order",)): 1,
    ("chaetoceros anastomosans", ("Order",)): 1,
    ("chaetoceros dadayi", ("Order",)): 1,
    ("chaetoceros danicus", ("Order",)): 2,
    ("chaetoceros decipiens", ("Order",)): 1,
    ("chaetoceros didymus", ("Order",)): 2,
    ("chaetoceros diversus", ("Order",)): 1,
    ("chaetoceros inter. calothrix", ("Order",)): 1,
    ("chaetoceros peruvianus", ("Order",)): 4,
    ("chaetoceros protuberans", ("Order",)): 1,
    ("chaetoceros socialis", ("Order",)): 1,
    ("chaetoceros tortissimus", ("Order",)): 1,
    ("katablepharis remigera", ("Class", "Order")): 2,
    ("levanderina fissa", ("Order", "Family")): 1,
    ("lithoptera", ("Order", "Family")): 1,
    ("mediopyxis", ("Class", "Order", "Family")): 1,
    ("pseliodinium fusus", ("Class", "Order", "Family")): 1,
    ("pseudochattonella farcimen", ("Family",)): 1,
    ("sticholonche", ("Family",)): 1,
}


def _skipped_ranks(row):
    """The ranks a row leaves blank above its deepest populated one, in rank order; `()` when it skips none."""
    populated = [index for index, rank in enumerate(RANKS) if row[rank]]
    return tuple(rank for rank in RANKS[: populated[-1]] if not row[rank]) if populated else ()


def test_ki36_rank_gaps(rows):
    """Pin (KI-36): exactly 49 rows, under 23 labels, leave a rank blank above a populated one.

    None did before the team's manual curation of 2026-12-12 (KI-33), and all 49 are rows it
    reviewed. 39 of them have no `Order` above the family `chaetocerotaceae` (Chaetoceros and
    Bacteriastrum), where the superorder `chaetocerotanae` used to sit in the Order slot; three
    of the other labels are the KI-8 lineages that were repaired by blanking a slot. Filling
    one of the skipped ranks, and not only closing a gap altogether, turns this red.
    """
    gaps = Counter((r["proposed_label"], _skipped_ranks(r)) for r in rows if _skipped_ranks(r))
    assert gaps == RANK_GAPS
    assert (len(gaps), sum(gaps.values())) == (23, 49)
    assert sum(not r["Order"] and r["Family"] == "chaetocerotaceae" for r in rows) == 39


# --- KI-37 (OPEN): residue inside the rows the curation reviewed ---
# Four shapes are pinned by the tests below. The other KI-37 items are pinned where their check lives: the
# association labels that carry one partner's identifiers in `IDS_ON_TWO_LABELS` above; `aulatractus` by its entry
# in utils/LABEL_CONSISTENCY_WAIVERS.json; and `alciopini`, whose Wikidata id names the family Alciopidae, by its
# entry in utils/AUTHORITY_WAIVERS.json (it takes the authority snapshot to see that, and this file reads the CSV only).
def _taxa_with_two_parents(rows):
    """{taxon: {parent: its rows}} for every Kingdom..Genus name that sits under more than one parent.

    The parent is the nearest populated rank above. `Species` is left out: it holds the epithet
    only, and one epithet under several genera is normal.
    """
    under = defaultdict(lambda: defaultdict(list))
    for r in rows:
        names = [r[rank] for rank in RANKS[:-1] if r[rank]]
        for parent, taxon in pairwise(names):
            under[taxon][parent].append(_key(r))
    return {taxon: dict(parents) for taxon, parents in under.items() if len(parents) > 1}


def test_ki37_three_taxa_have_two_parents(rows):
    """Pin (KI-37): three taxa have two parents — one frepj row each disagrees with the rest of the table.

    Each of the three rows has the parent its own source label spells out (class Lobosa, order
    Diplostraca) where every other row of the taxon has Tubulinea or Anomopoda. The team's
    manual curation of 2026-12-12 (KI-33) left those three lineages as they were. `chydoridae`
    is new with it: all 18 of its rows were under Diplostraca, and the curation moved 17. The
    other two taxa were split before. Nine names had two parents before the curation.
    """
    split = _taxa_with_two_parents(rows)
    assert {taxon: {parent: len(where) for parent, where in parents.items()} for taxon, parents in split.items()} == {
        "arcellinida": {"tubulinea": 2, "lobosa": 1},
        "daphniidae": {"anomopoda": 21, "diplostraca": 1},
        "chydoridae": {"anomopoda": 17, "diplostraca": 1},
    }
    assert split["arcellinida"]["lobosa"] == [("frepj", "Lobosa,Arcellinida,Centropyxidae,Centropyxis,Centropyxis discoides")]
    assert split["daphniidae"]["diplostraca"] == [
        ("frepj", "Branchiopoda,Diplostraca,Daphniidae,Scapholeberis,Scapholeberis smirnovi")
    ]
    assert split["chydoridae"]["diplostraca"] == [("frepj", "Branchiopoda,Diplostraca,Chydoridae,Leydigia,Leydigia cliata")]


def test_ki37_one_label_has_identifiers_but_no_lineage(rows):
    """Pin (KI-37): `tripos_muelleri_like` is the only row with an authority identifier and no rank cell.

    Labels ending in `_like` are new with the team's manual curation of 2026-12-12 (KI-33).
    Each stands for a look-alike: its rows have the qualifier `like` as well, no lineage, and —
    this row apart — no authority identifier (three of them carry an `ecotaxa_ID`, a column this
    pin leaves out: 92 rows have one and no lineage, 94 did before the curation). This row has
    three authority identifiers, those of Tripos muelleri itself (BOLD is blank). Before the
    curation it was labelled `tripos`, with that genus's lineage and identifiers, and no row had
    an authority identifier without a lineage.
    """
    orphans = [
        (*_key(r), r["proposed_label"], r["qualifier"], *(r[col] for col in AUTHORITY_ID_COLUMNS))
        for r in rows
        if not any(r[rank] for rank in RANKS) and any(r[col] for col in AUTHORITY_ID_COLUMNS)
    ]
    assert orphans == [
        ("medplanktonset", "Tripos_muelleri-like", "tripos_muelleri_like", "like", "Q2185166", "495363.0", "2283694.0", "")
    ]


def test_ki37_living_rows_with_a_blank_qualifier(rows):
    """Pin (KI-37): eleven living rows have no qualifier; before the curation every living row had one.

    The three `gelatinous` and the four `other_living` rows were non-living before the team's
    manual curation of 2026-12-12 (KI-33) and kept the blank qualifier of a non-living row when
    they became living; the four `seaweed` rows were `full_body`. An empty cell means
    "unqualified" (see KI-11), so the vocabulary test passes on them — this is the pin.
    """
    assert [(*_key(r), r["proposed_label"]) for r in rows if r["living"] == "True" and not r["qualifier"]] == [
        ("global_uvp5", "gelatinous", "gelatinous"),
        ("zoocamnet", "gelatinous", "gelatinous"),
        ("planktoscope", "seaweed", "seaweed"),
        ("zooscan", "seaweed", "seaweed"),
        ("flowcamnet", "ball_bearing_like", "other_living"),
        ("flowcamnet", "contrasted_blob", "other_living"),
        ("flowcamnet", "crumple sphere", "other_living"),
        ("flowcamnet", "dinophyceae_shape", "other_living"),
        ("tara_pacific_hsn", "seaweed", "seaweed"),
        ("tara_pacific_hsn", "gelatinous", "gelatinous"),
        ("tara_pacific_manta", "seaweed", "seaweed"),
    ]


def _spellings_published_differently(rows):
    """{source label, with `-`, `_` and blanks alike: {spelling: its proposed_labels}} where the spellings disagree.

    A spelling is `Raw_Labels` as utils/verify_label_consistency.py groups it: case and
    whitespace ignored, `-` and `_` kept.
    """
    spellings = defaultdict(lambda: defaultdict(set))
    for r in rows:
        spelling = " ".join(r["Raw_Labels"].split()).lower()
        spellings[re.sub(r"[-_ ]+", " ", spelling).strip()][spelling].add(_label(r))
    return {name: dict(found) for name, found in spellings.items() if len(set(map(frozenset, found.values()))) > 1}


def test_ki37_two_spellings_of_one_source_label_publish_two_taxa(rows):
    """Pin (KI-37): `Cryptophyceae-Teleaulax` is the class `cryptophyceae` in one dataset, the genus `teleaulax` in another.

    `syke_ifcb_2022` spells the source label with `-` and `daplankton` with `_`, so the two
    rows are not one `Raw_Labels` group and the label-consistency check (KI-31) never puts them
    side by side. Both rows published the genus until the team's manual curation of 2026-12-12
    (KI-33) moved `syke_ifcb_2022`'s to the class. What is pinned is the general rule: where a
    source label occurs in spellings that differ only by `-`, `_` or a blank, every spelling is
    published under the same label — except here. Before the curation the one exception was
    another pair, `Eucampia_cornuta` / `Eucampia cornuta`, which it settled (row 945 of KI-8).
    """
    assert _spellings_published_differently(rows) == {
        "cryptophyceae teleaulax": {"cryptophyceae-teleaulax": {"cryptophyceae"}, "cryptophyceae_teleaulax": {"teleaulax"}}
    }
