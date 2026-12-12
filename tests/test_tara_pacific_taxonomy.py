"""
(c) Inria

Network-free tests pinning the 600 Tara Pacific taxonomy rows of
``planktonzilla_taxonomy.csv``.

The rows were DRAFTED by ``build_tara_pacific_taxonomy.py`` and appended to the table. The
team's manual curation of 2026-12-12 (KI-33) then changed 478 of the 600: the 464 it
reviewed, which are all the living rows but one, and 14 non-living rows that share a label
with reviewed rows and follow what the team decided for that label. So the committed rows
are the source of truth, not what the builder would produce, and these tests pin the block
as it stands.

Three things are guarded here:

  (a) COVERAGE — the ``Raw_Labels`` of each source are byte-exactly the class dirs its
      importer will create. ``build_taxonomy_lookup`` is a LEFT join: a label present in
      the imagefolder but absent from the CSV silently yields a row with a null taxonomy,
      so set equality here is the only thing standing between a renamed class dir and
      600 000 unlabelled images.

  (b) INVARIANTS — the block obeys the rules the whole table obeys (lowercase normalized
      columns, ``X.0``-formatted numeric IDs, a recognized qualifier, one lineage per
      ``proposed_label`` and, in each of the four authority ID columns, one value per
      ``proposed_label``), and it is still the last 600 lines of the file, one row per
      class-map entry and in the class map's order.

  (c) THE CURATED STATE — what the curation left open or introduced in this block, pinned
      by identity so that a further change in EITHER direction turns a test red. Eight rows
      skip a taxonomic rank (KI-36). ``ecotaxa_ID`` is no longer one value per label: the
      rows the team reviewed carry one id each, meant as today's EcoTaxa taxon id, the
      others what the legacy crosswalk left there (KI-35). And 33 rows differ from the
      lineage EcoTaxa's tree gives, 17 of them by naming a rank differently.

What is deliberately NOT tested any more: that re-running the builder reproduces the block.
The block is hand-curated, so a rebuild cannot reproduce it and must not replace it. The
tripwire against an unreviewed rewrite of the CSV, a rebuild included, is the whole-file
sha256 that
``tests/test_taxonomy_authority_crosschecks.py::test_snapshot_matches_the_committed_csv``
compares with the one recorded in the authority snapshot. The builder is kept as the record
of how the block was first derived, and the tests of its rules that read only the two
frozen inputs are kept with it.

Offline BY CONSTRUCTION: reads only the committed class map, the committed frozen EcoTaxa
taxon table and the committed CSV. No HTTP.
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

import pytest

from planktonzilla.dataset_import import tara_pacific_layout as layout
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset.utils import build_tara_pacific_taxonomy as builder

RANKS = constants.TAXONOMY_RANKS
NORMALIZED_COLUMNS = (*RANKS, "proposed_label", "root_class", "qualifier")
# The four identifiers that belong to a `proposed_label`: one value per label. `ecotaxa_ID` was the fifth until
# the team's manual curation of 2026-12-12 (KI-33); it now names an EcoTaxa taxon, not a label (KI-35).
AUTHORITY_ID_COLUMNS = ("wikidata_ID", "aphia_ID", "NCBI_ID", "BOLD_ID")

# The header and the 1,485-row base, the 229 frepj rows and the 44 daplankton rows are exactly
# 1759 lines; the Tara Pacific rows follow them. The curation rewrote cells in every one of
# those blocks, but it never added, dropped or moved a row, so the counts are what they were
# before it. (When the block was first appended only 1,715 lines preceded it: the daplankton
# rows were merged in front of it afterwards.)
LINES_BEFORE_TARA_PACIFIC = 1759
EXPECTED_ROWS = 600


@pytest.fixture(scope="module")
def all_rows():
    with constants.DEFAULT_TAXONOMY_CSV_FILENAME.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def tara_rows(all_rows):
    return [row for row in all_rows if row["Dataset"] in builder.DATASET_NAMES]


def _key(row):
    """A row's identity: the ``(Dataset, Raw_Labels)`` pair ``build_taxonomy_lookup`` joins on."""
    return (row["Dataset"], row["Raw_Labels"])


# --- (a) Coverage ---------------------------------------------------------------------


def test_the_block_has_one_row_per_committed_class_dir(tara_rows):
    assert len(tara_rows) == EXPECTED_ROWS == len(builder.read_class_map())


@pytest.mark.parametrize("source_name", builder.DATASET_NAMES)
def test_raw_labels_match_the_class_dirs_the_importer_will_create(tara_rows, source_name):
    """(a) The guard against ``build_taxonomy_lookup``'s silent left join."""
    labels = [row["Raw_Labels"] for row in tara_rows if row["Dataset"] == source_name]

    # A duplicate join key would silently over- or under-count examples.
    assert len(labels) == len(set(labels))
    # Byte-exact set equality with the map the IMPORTER reads — one file, no second list.
    assert set(labels) == set(layout.class_dirs(source_name))


def test_every_row_has_a_proposed_label(tara_rows):
    assert [row["Raw_Labels"] for row in tara_rows if not (row["proposed_label"] or "").strip()] == []


def test_the_four_sources_are_registered_everywhere(tara_rows):
    """A source in the CSV but not in the constants would raise at build time."""
    assert {row["Dataset"] for row in tara_rows} == set(builder.DATASET_NAMES)
    for name in builder.DATASET_NAMES:
        assert name in constants.DATASET_IMPORT_CONFIGS
        assert constants.license_fields(name) == {"license": layout.LICENSE, "license_url": layout.LICENSE_URL}


# --- (b) Invariants -------------------------------------------------------------------


def test_normalized_columns_are_lowercase(tara_rows):
    """KI-9, resolved: no uppercase character in a normalized column.

    The table's one uppercase value, 'Eukaryota', predated this block; the team's manual
    curation of 2026-12-12 (KI-33) lowercased it. These rows never had one.
    """
    offenders = [
        (row["Raw_Labels"], col, row[col]) for row in tara_rows for col in NORMALIZED_COLUMNS if row[col] != row[col].lower()
    ]
    assert offenders == []


def test_numeric_ids_are_float_formatted(tara_rows):
    """KI-12: the table stores integer IDs as ``X.0``; a bare int would break that test."""
    float_int = re.compile(r"^\d+\.0+$")
    for col in ("aphia_ID", "NCBI_ID", "BOLD_ID"):
        bad = [(row["Raw_Labels"], row[col]) for row in tara_rows if row[col].strip() and not float_int.match(row[col].strip())]
        assert bad == [], f"{col}: {bad}"

    wikidata = [row["wikidata_ID"].strip() for row in tara_rows if row["wikidata_ID"].strip()]
    # The message used to blame the builder's reuse rules. Since the curation the IDs are the team's own values, except
    # on seven rows whose label only rows outside its sheet carry (`arthropoda`, `hexapoda`, `chromista`; KI-34): those
    # keep the IDs the draft gave them.
    assert wikidata, "the block carries no wikidata ID at all"
    assert all(re.match(r"^Q\d+$", value) for value in wikidata)


def test_qualifiers_are_all_recognized(tara_rows):
    """KI-11: an unrecognized qualifier means the vocabulary constant needs updating."""
    seen = {row["qualifier"].strip() for row in tara_rows}
    assert not seen - set(constants.QUALIFIERS) - {""}


def test_living_agrees_with_root_class(tara_rows):
    mismatched = [row["Raw_Labels"] for row in tara_rows if (row["living"] == "True") != (row["root_class"] == "living")]
    assert mismatched == []


def test_root_class_uses_the_existing_vocabulary(all_rows, tara_rows):
    """No new root_class value: the four are living / detritus / artefact / inert."""
    existing = {row["root_class"] for row in all_rows if row["Dataset"] not in builder.DATASET_NAMES}
    assert {row["root_class"] for row in tara_rows} <= existing


def test_each_proposed_label_keeps_one_lineage_across_the_whole_table(all_rows):
    lineages = defaultdict(set)
    for row in all_rows:
        label = row["proposed_label"].strip().lower()
        if label:
            lineages[label].add(tuple(row[rank].strip().lower() for rank in RANKS))
    conflicting = {label: sorted(values) for label, values in lineages.items() if len(values) > 1}
    assert not conflicting


def test_no_taxon_acquires_a_second_authority_id(all_rows):
    """Whole table: a label carries at most one value in each of the four authority ID columns.

    The builder's reuse rules were written to keep it so in the draft, and the team's manual
    curation of 2026-12-12 (KI-33) kept it so by hand. This test was called
    ``test_no_taxon_acquires_a_second_external_id`` and covered ``ecotaxa_ID`` as well. That
    column left it with the curation, which wrote one id per EcoTaxa taxon into it, and one
    label is often several EcoTaxa taxa (KI-35). Section (c) below pins what the column holds
    instead.
    """
    for col in AUTHORITY_ID_COLUMNS:
        by_label = defaultdict(set)
        for row in all_rows:
            label, value = row["proposed_label"].strip().lower(), row[col].strip()
            if label and value:
                by_label[label].add(value)
        conflicting = {label: sorted(values) for label, values in by_label.items() if len(values) > 1}
        assert not conflicting, f"{col}: {conflicting}"


def test_the_microplastic_classes_are_inert_and_separable(tara_rows):
    """Anthropogenic material must be separable from both the organisms and the detritus.

    The Manta deposit is the one that SETS OUT to sample microplastics, and it carries the
    named morphologies. Two more turn up under bongo: EcoTaxa hangs its `rods` node from
    `not-living>plastic>other`, and the Bongo annotators used it — so those rows follow the
    annotators' own classification rather than being re-read as imaging artefacts.
    """
    inert = {(row["Dataset"], row["proposed_label"]) for row in tara_rows if row["root_class"] == "inert"}
    assert inert, "the Manta plastics project contributed no inert rows"

    manta_labels = {label for dataset, label in inert if dataset == "tara_pacific_manta"}
    assert manta_labels >= {"plastic film", "plastic fragment", "plastic pellet", "plastic fiber", "polystyrene"}

    # Never plankton, never living, whichever source they came from.
    for row in tara_rows:
        if row["root_class"] == "inert":
            assert (row["plankton"], row["living"]) == ("False", "False")
        # ...and the converse: nothing on the plastic branch was read as an organism.
        if row["proposed_label"].startswith("plastic") or row["proposed_label"] == "polystyrene":
            assert row["root_class"] == "inert"


def test_the_block_is_still_the_last_600_lines_in_class_map_order(tara_rows):
    """Layout: the block ends the file, one row per class-map entry, in the class map's order.

    This test was called ``test_the_rows_before_the_block_are_untouched``. It never read the
    bytes of those rows, and the name stopped being true: the team's manual curation of
    2026-12-12 (KI-33) changed 1,475 of the 1,758 rows in front of the block, on purpose. What
    the curation did not do, anywhere, is add, drop or move a row. This test checks what that
    means for the block: the file still has the same number of lines, the block is still its
    last 600, and the block's rows are in the class map's order. (A row moved elsewhere among
    the lines in front of the block would not show here; the whole-file sha256 named in the
    module docstring catches that.) The order within the block used to be implied by the
    rebuild test that was removed (see "The builder that drafted the block" below); it is
    asserted directly now.
    """
    lines = constants.DEFAULT_TAXONOMY_CSV_FILENAME.read_text(encoding="utf-8").splitlines()
    assert len(lines) == LINES_BEFORE_TARA_PACIFIC + EXPECTED_ROWS
    assert not any(
        line.startswith(tuple(f"{name}," for name in builder.DATASET_NAMES)) for line in lines[:LINES_BEFORE_TARA_PACIFIC]
    )
    assert all(
        line.startswith(tuple(f"{name}," for name in builder.DATASET_NAMES)) for line in lines[LINES_BEFORE_TARA_PACIFIC:]
    )
    assert [_key(row) for row in tara_rows] == [(entry["dataset"], entry["class_dir"]) for entry in builder.read_class_map()]


# --- (c) The curated state ------------------------------------------------------------
#
# What the team's manual curation of 2026-12-12 (KI-33) left open or introduced in this block.
# Each test pins rows by identity: one more case, or the repair of a pinned one, turns it red,
# and the pin is then updated on purpose, together with the known-issue entry it belongs to.

# Kingdom..Family of the seven Chaetocerotaceae rows below: no Order above the family. The draft had the superorder
# `chaetocerotanae` in that slot; the curation removed it from every row of the table and put nothing in its place.
_CHAETOCEROTACEAE = ("chromista", "heterokontophyta", "bacillariophyceae", "", "chaetocerotaceae")

# The rows of the block that leave a rank blank above a populated one, each with its seven rank cells (KI-36).
RANK_GAP_ROWS = {
    ("tara_pacific_bongo", "Bacteriastrum<Chaetocerotaceae"): (*_CHAETOCEROTACEAE, "bacteriastrum", ""),
    ("tara_pacific_bongo", "Chaetoceros<Chaetocerotaceae"): (*_CHAETOCEROTACEAE, "chaetoceros", ""),
    ("tara_pacific_bongo", "Chaetoceros inter. Calothrix"): (*_CHAETOCEROTACEAE, "chaetoceros", ""),
    ("tara_pacific_decknet", "Bacteriastrum<Chaetocerotaceae"): (*_CHAETOCEROTACEAE, "bacteriastrum", ""),
    ("tara_pacific_decknet", "Chaetoceros<Chaetocerotaceae"): (*_CHAETOCEROTACEAE, "chaetoceros", ""),
    ("tara_pacific_decknet", "Chaetoceros peruvianus"): (*_CHAETOCEROTACEAE, "chaetoceros", "peruvianus"),
    ("tara_pacific_decknet", "Chaetoceros protuberans"): (*_CHAETOCEROTACEAE, "chaetoceros", "protuberans"),
    # The lancelet. EcoTaxa's tree gives it no order; the draft filled `amphioxiformes` in by hand (the builder's
    # `RANK_GAP_FILLS`), and the curation blanked the cell again.
    ("tara_pacific_manta", "Branchiostoma lanceolatum"): (
        "animalia",
        "chordata",
        "leptocardii",
        "",
        "branchiostomatidae",
        "branchiostoma",
        "lanceolatum",
    ),
}


def test_only_the_pinned_rows_skip_a_taxonomic_rank(tara_rows):
    """KI-36: eight rows of the block leave a rank blank above a populated one.

    A hole in the ladder silently skips a rank in the published label graph. The draft had
    none, because the builder refuses to produce one, and until the team's manual curation of
    2026-12-12 (KI-33) this test was ``test_no_row_skips_a_taxonomic_rank`` and asserted
    exactly that. The curation blanked the ``Order`` of these eight rows. They are pinned with
    their lineage, so a ninth gap, the repair of one of the eight, or a change to any of their
    rank cells turns this red.
    """
    skipping = {}
    for row in tara_rows:
        values = tuple((row[rank] or "").strip() for rank in RANKS)
        first_gap = next((index for index, value in enumerate(values) if not value), len(values))
        if any(values[first_gap:]):
            skipping[_key(row)] = values
    assert skipping == RANK_GAP_ROWS


# The six living rows whose `ecotaxa_ID` is not the id the class map records for their class dir:
# row -> (this table's value, the class map's). EcoTaxa's API was asked about these ids when the curation was
# merged (KI-35). The class map's 11762, 31583 and 31593 are deprecated taxa, and the table holds the taxa that
# replaced them: 93382 "Acantharia", 92617 "Tripos pentagonus", 92600 "Tripos fusus". `Neoceratium pentagonum`
# was moved to the new id in one of its two sources only. 840627 is not an EcoTaxa taxon id at all: it is the
# WoRMS AphiaID of Tripos furca, which the same two rows carry in `aphia_ID`.
ECOTAXA_IDS_UNLIKE_THE_CLASS_MAP = {
    ("tara_pacific_bongo", "Acantharea"): ("93382", "11762"),
    ("tara_pacific_bongo", "Neoceratium pentagonum"): ("92617", "31583"),
    ("tara_pacific_bongo", "Neoceratium fusus<Neoceratium"): ("92600", "31593"),
    ("tara_pacific_bongo", "Neoceratium furca<Neoceratium"): ("840627", "31594"),
    ("tara_pacific_decknet", "Neoceratium fusus<Neoceratium"): ("92600", "31593"),
    ("tara_pacific_decknet", "Neoceratium furca<Neoceratium"): ("840627", "31594"),
}


def _ecotaxa_kind(value):
    """``blank``, ``single`` (one id) or ``list`` (several ids joined by ``;``)."""
    if not value:
        return "blank"
    return "list" if ";" in value else "single"


def test_the_ecotaxa_ids_match_the_class_map_except_as_pinned(tara_rows):
    """KI-35: ``ecotaxa_ID`` against the EcoTaxa taxon id the class map records for each class dir.

    The builder never wrote this column. The draft inherited a legacy crosswalk from the rows
    of the other sources, in an id space that does not resolve against today's EcoTaxa, and
    left the cell blank where there was nothing to inherit. The team's manual curation of
    2026-12-12 (KI-33) wrote one id into the cell of every row it reviewed, over whatever the
    draft had left there, meant as today's EcoTaxa taxon id (840627, on two rows, is not one;
    see ``ECOTAXA_IDS_UNLIKE_THE_CLASS_MAP``). So the column now relates to
    ``tara_pacific_classes.tsv``, the map the importer names class dirs from, and that
    relation is what is pinned:

      * A living row carries one id, and it is the class map's EcoTaxa taxon id. The
        exceptions are the six rows of ``ECOTAXA_IDS_UNLIKE_THE_CLASS_MAP`` and
        ``tara_pacific_decknet/pollen``, which has none: the table marks it living, but the
        review did not cover it (KI-34).
      * A non-living row was not reviewed, and its cell is what the draft gave it: nothing,
        or legacy ids, none of which is the class map's id for the row.

    The column therefore mixes two id spaces, and it is no longer one value per label, which
    is why ``test_no_taxon_acquires_a_second_authority_id`` stopped covering it.
    """
    class_map_ids = {(entry["dataset"], entry["class_dir"]): str(entry["taxon_id"]) for entry in builder.read_class_map()}
    living = [row for row in tara_rows if row["living"] == "True"]
    not_living = [row for row in tara_rows if row["living"] != "True"]

    assert [_key(row) for row in living if not row["ecotaxa_ID"]] == [("tara_pacific_decknet", "pollen")]
    unlike = {
        _key(row): (row["ecotaxa_ID"], class_map_ids[_key(row)])
        for row in living
        if row["ecotaxa_ID"] and row["ecotaxa_ID"] != class_map_ids[_key(row)]
    }
    assert unlike == ECOTAXA_IDS_UNLIKE_THE_CLASS_MAP
    assert sum(row["ecotaxa_ID"] == class_map_ids[_key(row)] for row in living) == 458

    assert Counter(_ecotaxa_kind(row["ecotaxa_ID"]) for row in not_living) == {"blank": 88, "list": 41, "single": 6}
    # Not even as one member of a `;`-list.
    assert not [_key(row) for row in not_living if class_map_ids[_key(row)] in row["ecotaxa_ID"].split(";")]

    # Before the curation no label of the table had two values in this column. 38 of this block's labels have now.
    values = defaultdict(set)
    for row in tara_rows:
        if row["ecotaxa_ID"]:
            values[row["proposed_label"]].add(row["ecotaxa_ID"])
    assert sum(len(found) > 1 for found in values.values()) == 38


# Three tests stood at the end of this file: `test_every_departure_from_the_ecotaxa_lineage_is_documented`,
# `test_no_documented_departure_has_gone_stale` and `test_the_shipped_departures_are_exactly_what_was_reviewed`.
# They compared the rows `build_rows` returns with EcoTaxa's tree, and required every difference to be an entry
# of the builder's `HOMONYM_NOTES` or `RANK_DEPARTURES` and every entry to be exercised. That described the
# committed block only while the block WAS the builder's output. It no longer is, and the builder's output has
# moved as well, because it is derived from rows of the other sources, which the curation also changed. So the
# three were retired, and the one test below takes their place. It keeps their guarantees for the rows that are
# actually committed (every difference is pinned here, nothing pinned here has gone stale, the counts are what was
# reviewed), and it reads those rows and the two frozen inputs only.
#
# The retired tests counted 19 "rows". They were 19 class-directory names: 29 rows of the draft. Counted the
# same way, the committed block has 11 names, 17 rows.


def _differences_from_the_ecotaxa_lineage(tara_rows):
    """Every rank cell of the committed block that is not what EcoTaxa's tree gives for the row.

    Returns ``[(row key, rank, EcoTaxa's name, this table's name), ...]`` in block order; a
    side that leaves the rank blank is ``""``. EcoTaxa's side is read off the frozen taxon
    table for the taxon id the class map records, with the two functions the builder drafted
    the rows from: the anchor (the taxon itself, or the nearest phylogenetic ancestor of a
    morphological label) and its seven ranks. A node of the tree fills a rank only if EcoTaxa
    gives it exactly that rank, so a node it leaves unranked fills none (a species also fills
    an empty ``Genus`` with the first word of its binomial). Neither function reads the master
    CSV, so the result depends on the committed rows and the two frozen inputs, never on what
    the builder would build today.
    """
    taxa = builder.read_taxa()
    taxon_ids = {(entry["dataset"], entry["class_dir"]): entry["taxon_id"] for entry in builder.read_class_map()}
    differences = []
    for row in tara_rows:
        taxon = taxa[taxon_ids[_key(row)]]
        ecotaxa = builder._derived_ranks(builder.anchor_taxon(taxon, taxa), taxa)
        differences.extend((_key(row), rank, ecotaxa[rank], row[rank]) for rank in RANKS if ecotaxa[rank] != row[rank])
    return differences


def _rows_and_ranks(differences):
    """``(number of rows, {rank: number of rows that differ at it})`` for a list of differences."""
    return len({key for key, *_ in differences}), dict(Counter(rank for _, rank, *_ in differences))


# Ranks the committed block and EcoTaxa's tree both name, differently:
# (rank, EcoTaxa's name, this table's name) -> the rows, in block order.
RANK_NAMES_UNLIKE_ECOTAXA = {
    # EcoTaxa hangs this `Cyanobacteria` node under `Bacteria > Proteobacteria`. As drafted (`RANK_DEPARTURES`).
    ("Phylum", "proteobacteria", "cyanobacteria"): [
        ("tara_pacific_bongo", "Cyanobacteria<Proteobacteria"),
        ("tara_pacific_decknet", "Cyanobacteria<Proteobacteria"),
    ],
    # New with the curation: this diatom-ciliate association is filed under the ciliate's phylum (KI-37). EcoTaxa
    # files it under the diatom genus Chaetoceros.
    ("Phylum", "heterokontophyta", "ciliophora"): [("tara_pacific_bongo", "Chaetoceros inter ciliate")],
    # New with the curation: insects are in the class Insecta. EcoTaxa ranks Hexapoda as the class and Insecta
    # as a subclass below it.
    ("Class", "hexapoda", "insecta"): [
        ("tara_pacific_hsn", "Insecta"),
        ("tara_pacific_hsn", "Halobates"),
        ("tara_pacific_manta", "Insecta"),
        ("tara_pacific_manta", "Gerridae"),
    ],
    # EcoTaxa hangs the genus Codonellopsis under Tintinnidiidae. As drafted (`RANK_DEPARTURES`).
    ("Family", "tintinnidiidae", "codonellopsidae"): [("tara_pacific_decknet", "Codonellopsis<Tintinnidiidae")],
    # The genus of these species is Tripos here and Neoceratium in EcoTaxa. As drafted (`RANK_DEPARTURES`).
    ("Genus", "neoceratium", "tripos"): [
        ("tara_pacific_bongo", "Neoceratium pentagonum"),
        ("tara_pacific_bongo", "Neoceratium fusus<Neoceratium"),
        ("tara_pacific_bongo", "Neoceratium furca<Neoceratium"),
        ("tara_pacific_bongo", "Neoceratium candelabrum"),
        ("tara_pacific_decknet", "Neoceratium pentagonum"),
        ("tara_pacific_decknet", "Neoceratium fusus<Neoceratium"),
        ("tara_pacific_decknet", "Neoceratium furca<Neoceratium"),
        ("tara_pacific_decknet", "Neoceratium candelabrum"),
        ("tara_pacific_decknet", "Neoceratium geniculatum"),
    ],
}

# Ranks EcoTaxa's tree names and the committed block leaves blank: row -> those ranks. All twelve are the
# curation's doing.
ECOTAXA_RANKS_LEFT_BLANK = {
    # Seven of the eight rank-gap rows above: the tree has `chaetocerotanae incertae sedis` in the Order rank.
    ("tara_pacific_bongo", "Bacteriastrum<Chaetocerotaceae"): ("Order",),
    ("tara_pacific_bongo", "Chaetoceros<Chaetocerotaceae"): ("Order",),
    ("tara_pacific_bongo", "Chaetoceros inter. Calothrix"): ("Order",),
    ("tara_pacific_decknet", "Bacteriastrum<Chaetocerotaceae"): ("Order",),
    ("tara_pacific_decknet", "Chaetoceros<Chaetocerotaceae"): ("Order",),
    ("tara_pacific_decknet", "Chaetoceros peruvianus"): ("Order",),
    ("tara_pacific_decknet", "Chaetoceros protuberans"): ("Order",),
    # The association filed under the ciliate's phylum: nothing is left of the diatom's ranks below it.
    ("tara_pacific_bongo", "Chaetoceros inter ciliate"): ("Class", "Order", "Family", "Genus"),
    # Four rows whose label has no lineage at all. Three are `*_like` labels (`ucyna_like` in two sources,
    # `laomediidae_like`), which repeat the qualifier `like` in the label and which the curation gives no ranks.
    # The fourth is `odontella_sp.`: EcoTaxa's node hangs under the springtail genus Odontella, the draft read it
    # as the diatom genus (the builder's `HOMONYM_NOTES`), and the curation gave it neither lineage.
    ("tara_pacific_bongo", "UCYNA like"): ("Kingdom", "Phylum", "Class"),
    ("tara_pacific_decknet", "UCYNA like"): ("Kingdom", "Phylum", "Class"),
    ("tara_pacific_manta", "like<Laomediidae"): ("Kingdom", "Phylum", "Class", "Order", "Family"),
    ("tara_pacific_bongo", "Odontella sp."): ("Kingdom", "Phylum", "Class"),
}

# Ranks the committed block names and EcoTaxa's tree, read as above, leaves blank: row -> {rank: this table's name}.
RANKS_NAMED_ONLY_HERE = {
    # These cells are as drafted, and they say more about how EcoTaxa ranks its nodes than about this table. The
    # frozen records give no rank to the species of Neoceratium or to the genus Codonellopsis, they rank
    # Chlorophyta `Phylum (Division)`, and they have neither a phylum nor a class on the way down to Acantharea.
    ("tara_pacific_bongo", "Acantharea"): {"Phylum": "radiozoa", "Class": "acantharia"},
    ("tara_pacific_bongo", "Neoceratium pentagonum"): {"Species": "pentagonus"},
    ("tara_pacific_bongo", "Neoceratium fusus<Neoceratium"): {"Species": "fusus"},
    ("tara_pacific_bongo", "Neoceratium furca<Neoceratium"): {"Species": "furca"},
    ("tara_pacific_bongo", "Neoceratium candelabrum"): {"Species": "candelabrum"},
    ("tara_pacific_decknet", "Pterosperma"): {"Phylum": "chlorophyta"},
    ("tara_pacific_decknet", "Codonellopsis<Tintinnidiidae"): {"Genus": "codonellopsis"},
    ("tara_pacific_decknet", "Neoceratium pentagonum"): {"Species": "pentagonus"},
    ("tara_pacific_decknet", "Neoceratium fusus<Neoceratium"): {"Species": "fusus"},
    ("tara_pacific_decknet", "Neoceratium furca<Neoceratium"): {"Species": "furca"},
    ("tara_pacific_decknet", "Neoceratium candelabrum"): {"Species": "candelabrum"},
    ("tara_pacific_decknet", "Neoceratium geniculatum"): {"Species": "geniculatus"},
    # New with the curation: two larval forms filed under a genus. EcoTaxa hangs `cyphonautes` from the phylum
    # Bryozoa and `phyllosoma` from the infraorder Achelata, and the draft went no deeper than that.
    ("tara_pacific_hsn", "cyphonautes"): {
        "Class": "gymnolaemata",
        "Order": "cheilostomatida",
        "Family": "electridae",
        "Genus": "electra",
    },
    ("tara_pacific_manta", "cyphonautes"): {
        "Class": "gymnolaemata",
        "Order": "cheilostomatida",
        "Family": "electridae",
        "Genus": "electra",
    },
    ("tara_pacific_hsn", "phyllosoma"): {"Family": "palinuridae", "Genus": "panulirus"},
}


def test_the_curated_block_differs_from_the_ecotaxa_lineage_exactly_as_pinned(tara_rows):
    """The distance between the curated block and its source taxonomy, on record.

    EcoTaxa's tree is where these 600 classes come from, so a rank cell that is not what the
    tree gives is a decision somebody made: the builder when it drafted the row, or the team
    when it curated it. 567 rows carry exactly the seven ranks the tree gives. The other 33
    differ in one or more of three ways, and each way is pinned by identity:

      * 17 rows NAME A RANK DIFFERENTLY: ``RANK_NAMES_UNLIKE_ECOTAXA``. This is the comparison
        the retired tests made, over the ranks both sides populate.
      * 12 rows LEAVE BLANK a rank the tree names: ``ECOTAXA_RANKS_LEFT_BLANK``. The draft had
        two such rows, the genus of ``Atlanta`` in two sources, and the curation filled them
        in; these twelve came with the curation.
      * 15 rows NAME A RANK THE TREE LEAVES BLANK: ``RANKS_NAMED_ONLY_HERE``. The draft had
        28 such rows. On 16 of them the curation removed every such name (among them the
        genus and species the draft gave ``Metridinidae`` and ``Creseidae``, and the lineage
        of the diatom genus Ctenophora it gave the three ``Ctenophora`` rows). On the other
        twelve the pinned cells are as drafted (the draft also named the species ``morchella``
        on the ``Codonellopsis`` row, which the curation removed); three came with the curation.

    The size of each, per rank, is pinned once more as a figure. A new difference, the repair
    of a pinned one, or a rank renamed on either side turns this red.
    """
    differences = _differences_from_the_ecotaxa_lineage(tara_rows)
    named_differently = [(key, rank, theirs, ours) for key, rank, theirs, ours in differences if theirs and ours]
    left_blank = [(key, rank) for key, rank, theirs, ours in differences if theirs and not ours]
    named_only_here = [(key, rank, ours) for key, rank, theirs, ours in differences if not theirs]

    rows_by_name = defaultdict(list)
    for key, rank, theirs, ours in named_differently:
        rows_by_name[(rank, theirs, ours)].append(key)
    assert dict(rows_by_name) == RANK_NAMES_UNLIKE_ECOTAXA

    blank_ranks = defaultdict(list)
    for key, rank in left_blank:
        blank_ranks[key].append(rank)
    assert {key: tuple(ranks) for key, ranks in blank_ranks.items()} == ECOTAXA_RANKS_LEFT_BLANK

    names_here = defaultdict(dict)
    for key, rank, ours in named_only_here:
        names_here[key][rank] = ours
    assert dict(names_here) == RANKS_NAMED_ONLY_HERE

    # The same in figures: (rows, {rank: rows that differ at it}).
    assert _rows_and_ranks(named_differently) == (17, {"Phylum": 3, "Class": 4, "Family": 1, "Genus": 9})
    assert _rows_and_ranks(left_blank) == (12, {"Kingdom": 4, "Phylum": 4, "Class": 5, "Order": 9, "Family": 2, "Genus": 1})
    assert _rows_and_ranks(named_only_here) == (
        15,
        {"Phylum": 2, "Class": 3, "Order": 2, "Family": 3, "Genus": 4, "Species": 9},
    )
    assert len({key for key, *_ in differences}) == 33

    # The builder's records document the DRAFT. What they still say about the committed block is pinned here,
    # because the status notes at the top of build_tara_pacific_taxonomy.py and of the reconciliation report
    # say the same: change them together. Three of the seven rank-name decisions still describe a committed row.
    # Of the three class dirs with a homonym note only `Odontella sp.` still differs from the tree, and not as
    # the note says: its row has no lineage. The `ctenophora` rows now carry the tree's lineage exactly.
    assert len(builder.RANK_DEPARTURES) == 7
    assert set(builder.RANK_DEPARTURES) & set(rows_by_name) == {
        ("Phylum", "proteobacteria", "cyanobacteria"),
        ("Family", "tintinnidiidae", "codonellopsidae"),
        ("Genus", "neoceratium", "tripos"),
    }
    assert set(builder.HOMONYM_NOTES) & {class_dir for (_, class_dir), *_ in differences} == {"Odontella sp."}


# --- The builder that drafted the block -----------------------------------------------
#
# `test_rebuilding_reproduces_the_committed_block_exactly` stood here. It built the 600 rows again and compared
# them with the committed ones column by column, which is the contract of a GENERATED block. Since the team's
# manual curation of 2026-12-12 (KI-33) the block is hand-curated: 478 of its rows differ from the draft. A
# rebuild is no longer meant to reproduce the committed rows, and nothing should invite one, so the test was
# removed rather than re-pinned. The tripwire against an unreviewed rewrite of the CSV, a rebuild included, is
# the whole-file sha256 in tests/test_taxonomy_authority_crosschecks.py::test_snapshot_matches_the_committed_csv.
#
# For the record, as measured on 2026-12-12: fed the committed table, `build_rows` raises at its own rank-gap
# guard, because eight of the rows it would build inherit a lineage without an `Order` from curated rows of the
# other sources (KI-36); fed the table as it stood before the curation, it still returns the draft row for row.
# Neither is asserted, because neither is a property this repository means to keep.
#
# What is still tested of the builder are the rules that read only its two frozen inputs, and its report.


def test_every_morphology_token_has_a_rule():
    """A token with no rule falls through to 'artefact', which is a curation decision the
    engine must never make silently."""
    taxa = builder.read_taxa()
    unruled = sorted(
        {
            taxon["name"]
            for entry in builder.read_class_map()
            for taxon in [taxa[entry["taxon_id"]]]
            if taxon["type"] == "M" and builder._branch(taxon) is None and taxon["name"] not in builder.MORPH_RULES
        }
    )
    assert unruled == []


def test_the_rank_gap_guard_rejects_a_hole():
    """The builder refuses to produce a row that skips a rank.

    That kept the DRAFT free of holes. It guards the builder's output only: the committed block
    is hand-curated and has eight such rows (``RANK_GAP_ROWS`` above).
    """
    good = [{"Dataset": "d", "Raw_Labels": "x", **{rank: "a" for rank in RANKS}}]
    builder._assert_no_rank_gaps(good)

    holed = [{"Dataset": "d", "Raw_Labels": "x", **{rank: "a" for rank in RANKS}}]
    holed[0]["Order"] = ""
    with pytest.raises(ValueError, match="skip a taxonomic rank"):
        builder._assert_no_rank_gaps(holed)


def test_the_reconciliation_report_is_committed_and_current():
    """The record of how the rows were DRAFTED is committed and in step with the builder's records.

    "Current" means current with ``HOMONYM_NOTES``, ``RANK_DEPARTURES`` and ``RANK_GAP_FILLS``,
    which document the draft. It does not mean current with the committed block, which the
    team's manual curation of 2026-12-12 (KI-33) took further; the report says so in a dated
    status note under its title.
    """
    report = builder.DEFAULT_RECONCILIATION_MD
    assert report.is_file()

    text = report.read_text(encoding="utf-8")
    assert "Tara Pacific taxonomy reconciliation" in text
    # The status note is written by hand. The builder's write path regenerates the report without it, so its
    # absence means the report was regenerated.
    assert "KI-33" in text
    # Every hand-made departure from upstream is named in the report, not just in code.
    for class_dir in builder.HOMONYM_NOTES:
        assert class_dir in text
    for label in builder.RANK_GAP_FILLS:
        assert label in text
    # ...including the rank-name decisions of the draft (finding 1.7).
    for rank, ecotaxa_name, table_name in builder.RANK_DEPARTURES:
        assert f"**{rank}** — EcoTaxa `{ecotaxa_name}`, this table `{table_name}`" in text
