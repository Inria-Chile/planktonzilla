"""
(c) Inria

Tests of the taxonomy table the published dataset was built with, kept as
``planktonzilla/paper/data/planktonzilla_taxonomy_paper.csv`` (paper, Section 2.1).

``planktonzilla_taxonomy.csv`` is curated all the time and is ahead of the paper on purpose,
so a rebuild of the paper's dataset needs the table as it was. These tests check that the
copy is that table byte for byte, that it holds the fifteen published sources and no other,
and that it gives each of the 1,482 published classes the taxonomy it has in the published
dataset, which the table at HEAD no longer does.

The published classes are read from the class table shipped with the package: one row per
(dataset, original label) of the pinned revision, with its taxonomy and its number of
images. That table has no external ids, so those of the published rows are pinned by a
digest. Nothing is downloaded.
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
import json
from collections import Counter

import pytest

from planktonzilla.paper import constants as paper
from planktonzilla.paper import metadata as paper_metadata
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset.generate_planktonzilla import build_taxonomy_lookup

PAPER_TABLE = root / "planktonzilla" / "paper" / "data" / "planktonzilla_taxonomy_paper.csv"

# Of the header and the rows of the fifteen published sources in the table of commit 963024a,
# the last one before the curation of 2026-12-12: `git show 963024a:<table> | head -n 1486`.
PAPER_TABLE_SHA256 = "e79b72ada025407c70d32732db4918db8fa0bcd0f3adc68021651267a90a2d2b"

# What the table decides for a class, and what a row of the published dataset carries of it.
TAXONOMY_COLUMNS = (*constants.TAXONOMY_RANKS, *constants.EXTRA_COLS)
ID_COLUMNS = ("wikidata_ID", "ecotaxa_ID", "aphia_ID", "NCBI_ID", "BOLD_ID")

# Of the JSON list (no spaces) of [dataset, original_label, *ID_COLUMNS] for the 1,482 published
# classes, in the order of the first two. Read from the 189 shards of revision 7fd542ef on
# 2026-12-27: 6.5 MB of column chunks, no image; every class has one combination of ids there.
PUBLISHED_IDS_SHA256 = "049443a04bf7aadf0cf1c6b2c5badb3457ff3863fbc99529d89c3cdda8ad2927"


@pytest.fixture(scope="module")
def published_classes():
    """The 1,482 classes of the published dataset: source, original label, taxonomy and number of images."""
    return paper_metadata.bundled_class_counts().to_dicts()


def _classes_given_another_taxonomy(table, published_classes):
    """Return the published classes ``table`` gives another taxonomy than the published one, or none at all."""
    lookup = build_taxonomy_lookup(str(table))
    differing = []
    for published in published_classes:
        given = lookup.get((published["dataset"], published["original_label"]))
        if given is None or any(given[column] != published[column] for column in TAXONOMY_COLUMNS):
            differing.append(published)
    return differing


def test_the_frozen_table_is_byte_for_byte_the_one_the_published_dataset_was_built_with():
    """The file must never follow the curation of the live table: one edited cell and a rebuild is no longer the paper's."""
    assert hashlib.sha256(PAPER_TABLE.read_bytes()).hexdigest() == PAPER_TABLE_SHA256


def test_the_frozen_table_holds_the_fifteen_published_sources_and_no_other(published_classes):
    """A source missing from the table is built without taxonomy; one too many is not a source of the paper."""
    with PAPER_TABLE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    sources = {row["Dataset"] for row in rows}
    assert sources == set(paper.SOURCE_KEYS) == {published["dataset"] for published in published_classes}
    assert len(sources) == 15

    labels_per_class = Counter((row["Dataset"], row["Raw_Labels"]) for row in rows)
    assert len(rows) == len(labels_per_class) == 1485, "a (Dataset, Raw_Labels) pair given twice has no single taxonomy"


def test_the_frozen_table_gives_every_published_class_the_taxonomy_it_has_in_the_published_dataset(published_classes):
    """The reason the table is kept: a rebuild with it labels all 17,404,047 images as the published dataset does."""
    assert len(published_classes) == 1482
    assert sum(published["n"] for published in published_classes) == 17_404_047

    assert _classes_given_another_taxonomy(PAPER_TABLE, published_classes) == []


def test_the_frozen_table_gives_every_published_class_the_external_ids_of_the_published_dataset(published_classes):
    """Five more columns of every row come from the table: a change in how an id is read from it would alter them unseen."""
    lookup = build_taxonomy_lookup(str(PAPER_TABLE))

    ids = sorted(
        (
            [c["dataset"], c["original_label"], *(lookup[(c["dataset"], c["original_label"])][column] for column in ID_COLUMNS)]
            for c in published_classes
        ),
        key=lambda row: row[:2],
    )

    assert hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() == PUBLISHED_IDS_SHA256


def test_the_frozen_table_marks_as_plankton_the_images_the_published_dataset_marks_as_plankton(published_classes):
    """The plankton flag selects the data of every experiment: 3,749,405 images, the 3.74M of the paper."""
    lookup = build_taxonomy_lookup(str(PAPER_TABLE))

    plankton = sum(c["n"] for c in published_classes if lookup[(c["dataset"], c["original_label"])]["plankton"] is True)

    assert plankton == sum(c["n"] for c in published_classes if c["plankton"]) == 3_749_405


def test_the_three_rows_of_the_frozen_table_that_no_published_image_has_are_known(published_classes):
    """1,485 rows for 1,482 classes: the difference is three PlanktoScope labels without an image, not lost classes."""
    published = {(c["dataset"], c["original_label"]) for c in published_classes}

    without_image = set(build_taxonomy_lookup(str(PAPER_TABLE))) - published

    assert without_image == {("planktoscope", "Dinobryon"), ("planktoscope", "Podon"), ("planktoscope", "Ptychocylis")}


def test_the_table_at_head_no_longer_gives_the_published_classes_their_published_taxonomy(published_classes):
    """Why a rebuild of the paper cannot use the live table: it has been curated since, and labels the same images otherwise."""
    # Only "more than none": the live table goes on changing, and this must not pin how far it has gone.
    assert len(_classes_given_another_taxonomy(constants.DEFAULT_TAXONOMY_CSV_FILENAME, published_classes)) > 0
