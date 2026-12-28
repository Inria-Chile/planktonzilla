"""
(c) Inria

Tests of planktonzilla.paper.dataset_stats: Table 1, Table 4, Table 8 and the counts of sections
2.1 and 2.2, measured on the published composite and laid beside the paper's.

Three kinds of test. The definitions (what a class of a source is, what happens to a plankton
image without any rank, how a count is printed, what a usable metadata value is) are checked on
tables small enough to count by hand. The numbers of the pinned revision are checked on the
class counts shipped with the package, each against a count made here in plain Python from the
same rows, without the module. The report and the list of differences are checked for what
they must say. Nothing touches the network.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from planktonzilla.paper import dataset_stats, metadata, reference
from planktonzilla.paper.constants import RANKS, SOURCE_BY_KEY, SOURCE_KEYS, SOURCES
from planktonzilla.paper.dataset_stats import humanize, printed_count
from planktonzilla.planktonzilla_dataset.constants import DATASET_LICENSES

# ----------------------------------------------------------------------------------------
# A table to count by hand
# ----------------------------------------------------------------------------------------

ARTHROPODA = ("animalia", "arthropoda")
CALANUS = (*ARTHROPODA, "copepoda", "calanoida", "calanidae", "calanus")  # six ranks: it ends at Genus
CALANUS_FINMARCHICUS = (*CALANUS, "finmarchicus")
DINOPHYCEAE = ("chromista", "myzozoa", "dinophyceae", "gonyaulacales", "ceratiaceae")
CERATIUM_FUSUS = (*DINOPHYCEAE, "ceratium", "fusus")
TRIPOS_FUSUS = (*DINOPHYCEAE, "tripos", "fusus")  # the same epithet under another genus
BLANK = ("", " ", "", "", "", "", "")  # cells of a taxonomy table left empty
NO_RANK = ()

# (dataset, original label, ranks, proposed label, plankton, root class, images)
HAND_ROWS = (
    ("whoi", "copepod", ARTHROPODA, "arthropoda", True, "living", 10),
    ("whoi", "Copepoda", ARTHROPODA, "arthropoda", True, "living", 5),  # a second label of the same lineage
    ("whoi", "calanus", CALANUS, "calanus", True, "living", 8),
    ("whoi", "spore", NO_RANK, "spore", True, "living", 7),  # plankton, and no rank at all
    ("whoi", "detritus", NO_RANK, "detritus", False, "detritus", 100),
    ("whoi", "fish_egg", ("animalia", "chordata"), "chordata", False, "living", 3),  # an organism, not plankton
    ("zooscan", "C. fin", CALANUS_FINMARCHICUS, "calanus finmarchicus", True, "living", 4),
    ("zooscan", "Ceratium fusus", CERATIUM_FUSUS, "ceratium fusus", True, "living", 6),
    ("zooscan", "Tripos fusus", TRIPOS_FUSUS, "tripos fusus", True, "living", 2),
    ("zooscan", "blank", BLANK, "blank", True, "living", 2),
    ("zooscan", "bubble", NO_RANK, "bubble", False, "artefact", 20),
    ("newsource", "thing", ARTHROPODA, "arthropoda", True, "living", 1),  # a source the paper does not have
    ("newsource", "odd", CALANUS, "copepod-like", True, "living", 1),  # a proposed label that is not its last rank
)


def class_counts(rows) -> pl.DataFrame:
    """A table in the shape of ``metadata.class_counts`` from rows like :data:`HAND_ROWS`."""
    records = [
        {
            "dataset": dataset,
            "original_label": label,
            **dict(zip(RANKS, (*ranks, *[None] * (len(RANKS) - len(ranks))), strict=True)),
            "proposed_label": proposed,
            "plankton": plankton,
            "root_class": root_class,
            "qualifier": None,
            "n": images,
        }
        for dataset, label, ranks, proposed, plankton, root_class, images in rows
    ]
    types = {name: pl.String for name in ("dataset", "original_label", *RANKS, "proposed_label")}
    return pl.DataFrame(
        records, schema={**types, "plankton": pl.Boolean, "root_class": pl.String, "qualifier": pl.String, "n": pl.UInt32}
    )


@pytest.fixture
def by_hand() -> pl.DataFrame:
    return class_counts(HAND_ROWS)


@pytest.fixture(scope="module")
def published() -> pl.DataFrame:
    """The class counts of the pinned revision, shipped with the package."""
    return metadata.bundled_class_counts()


@pytest.fixture(scope="module")
def rows(published) -> list[dict]:
    return list(published.iter_rows(named=True))


def lineage_of(row: dict) -> tuple[str, ...]:
    """The ranks a row has, Kingdom first, read without polars and without the module."""
    return tuple(row[rank] for rank in RANKS if row[rank] is not None and row[rank].strip())


def stands_for(printed: str) -> int:
    """The number a printed count stands for, read without the module: ``7.41M`` -> 7,410,000."""
    unit = {"K": 1_000, "M": 1_000_000}.get(printed[-1], 1)
    value = Decimal(printed[:-1] if unit > 1 else printed) * unit
    assert value == value.to_integral_value(), printed
    return int(value)


# ----------------------------------------------------------------------------------------
# How a count is printed
# ----------------------------------------------------------------------------------------


def test_every_count_of_table_1_is_printed_as_the_paper_prints_it(rows):
    """One rule gives the fourteen cells of the Images column that the published dataset agrees with."""
    samples = Counter()
    for row in rows:
        samples[row["dataset"]] += row["n"]
    assert set(samples) == set(reference.TABLE_1)
    for key, (printed, _, _) in reference.TABLE_1.items():
        if key == "flowcamnet":
            continue
        assert humanize(samples[key]) == printed, key
    # The fifteenth: the paper prints 141K, the dataset holds 301,247.
    assert samples["flowcamnet"] == 301_247
    assert humanize(samples["flowcamnet"]) == "301K" != reference.TABLE_1["flowcamnet"][0]
    assert humanize(sum(samples.values())) == "17.4M" == reference.HEADLINE["images"]


@pytest.mark.parametrize(
    ("count", "printed"),
    [
        (0, "0"),
        (7, "7"),
        (999, "999"),
        (1_000, "1K"),
        (1_234, "1.23K"),
        (1_235, "1.24K"),  # a half goes up
        (6_400, "6.4K"),  # no trailing zero
        (9_994, "9.99K"),
        (9_995, "10K"),  # and not 10.0K
        (10_050, "10.1K"),
        (17_942, "17.9K"),
        (99_949, "99.9K"),
        (99_950, "100K"),
        (100_000, "100K"),
        (999_499, "999K"),
        (999_500, "1M"),  # and not 1000K
        (999_600, "1M"),
        (1_000_000, "1M"),
        (1_005_000, "1.01M"),  # 1.005 is not a float that rounds up: the count is rounded as an integer
        (3_749_405, "3.75M"),
        (17_404_047, "17.4M"),
        (17_450_000, "17.5M"),
        (123_456_789, "123M"),
        (999_500_000, "1000M"),  # no unit above M
        (1_234_567_890, "1230M"),
    ],
)
def test_a_count_is_printed_with_three_significant_figures(count, printed):
    assert humanize(count) == printed


def test_a_printed_count_is_the_nearest_number_of_three_figures_and_never_a_thousand_thousands():
    pattern = re.compile(r"([1-9]\d{0,2})(?:\.(\d{1,2}))?([KM])")
    counts = set(range(1_000, 12_000)) | set(range(94_000, 106_000, 3)) | set(range(985_000, 1_015_000, 7))
    counts |= {10**power + shift for power in range(3, 9) for shift in (-501, -500, -499, -1, 0, 1, 499, 500, 501)}
    for count in sorted(counts):
        text = humanize(count)
        if count < 1_000:  # written in full
            assert text == str(count)
            continue
        match = pattern.fullmatch(text)
        assert match, (count, text)
        whole, decimals, unit = match.groups()
        assert len(whole + (decimals or "")) <= 3, (count, text)
        assert not (decimals or "").endswith("0"), (count, text)
        value = stands_for(text)
        assert (unit == "M") == (value >= 1_000_000), (count, text)
        step = 10 ** (len(str(count)) - 3)
        assert 2 * abs(value - count) <= step, (count, text)
        if 2 * abs(value - count) == step:
            assert value > count, (count, text)


def test_a_count_from_a_table_is_printed_like_a_python_integer(published):
    assert humanize(published["n"].sum()) == "17.4M"
    assert humanize(published["n"].max()) == humanize(int(published["n"].max()))


def test_a_negative_count_is_refused():
    with pytest.raises(ValueError, match="cannot be negative: -1"):
        humanize(-1)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("7.41M", 7_410_000),
        ("634K", 634_000),
        ("77.3K", 77_300),
        ("6.4K", 6_400),
        ("999", 999),
        (" 1.5k ", 1_500),
        ("1M", 1_000_000),
    ],
)
def test_a_printed_count_is_read_back_as_the_number_it_stands_for(text, number):
    assert printed_count(text) == number


@pytest.mark.parametrize("text", ["abc", "", "K", "1.2345K", "-3K", "1.5"])
def test_what_is_not_a_printed_count_is_refused(text):
    with pytest.raises(ValueError, match="Not a printed count"):
        printed_count(text)


def test_reading_a_printed_count_undoes_printing_it():
    for count in (0, 5, 999, 1_000, 6_400, 77_300, 634_000, 1_290_000, 17_400_000):
        assert printed_count(humanize(count)) == count


# ----------------------------------------------------------------------------------------
# Table 1 and Table 8: the definitions, by hand
# ----------------------------------------------------------------------------------------


def test_the_classes_of_a_source_are_its_labels_and_its_plankton_classes_its_lineages(by_hand):
    table = dataset_stats.source_table(by_hand)
    measured = {
        row["dataset"]: (
            row["samples"],
            row["classes"],
            row["plankton_samples"],
            row["plankton_classes"],
            row["plankton_samples_without_lineage"],
        )
        for row in table.iter_rows(named=True)
    }
    assert measured == {
        # 133 images under six labels; its 30 plankton images are two lineages and 7 images without any rank.
        "whoi": (133, 6, 30, 2, 7),
        # Two species share an epithet and stay two classes; the label of empty cells has no rank either.
        "zooscan": (34, 5, 14, 3, 2),
        "newsource": (2, 2, 2, 2, 0),
    }


def test_a_plankton_image_without_any_rank_is_in_no_class(by_hand):
    """The rule for the 516 rank-less plankton images: counted apart, never one more class."""
    without = class_counts([row for row in HAND_ROWS if row[1] not in ("spore", "blank")])
    with_them = dataset_stats.source_table(by_hand)
    assert with_them["plankton_classes"].to_list() == dataset_stats.source_table(without)["plankton_classes"].to_list()
    assert with_them["plankton_samples_without_lineage"].to_list() == [7, 2, 0]
    assert dataset_stats.headline(by_hand)["plankton_classes"] == dataset_stats.headline(without)["plankton_classes"] == 5
    assert dataset_stats.plankton_labels_without_lineage(by_hand).rows() == [
        ("whoi", "spore", "spore", 7),
        ("zooscan", "blank", "blank", 2),
    ]
    assert dataset_stats.plankton_labels_without_lineage(without).height == 0


def test_the_sources_come_in_the_order_of_table_1_and_one_the_paper_does_not_have_comes_last(by_hand):
    table = dataset_stats.source_table(by_hand)
    assert table["dataset"].to_list() == ["whoi", "zooscan", "newsource"]
    assert table["name"].to_list() == ["WHOI-plankton", "ZooScanNet", "newsource"]
    assert table["samples_printed"].to_list() == ["133", "34", "2"]
    paper, unknown = table.row(0, named=True), table.row(2, named=True)
    assert (paper["paper_samples"], paper["paper_classes"], paper["paper_license"]) == reference.TABLE_1["whoi"]
    assert paper["paper_url"] == reference.TABLE_8_URLS["whoi"]
    assert (paper["samples_match"], paper["classes_match"]) == (False, False)
    # The repository writes the licence in lower case and Table 8 in upper case: the same licence.
    assert (paper["license"], paper["paper_license"], paper["license_match"]) == ("mit", "MIT", True)
    for column in (
        "instrument",
        "license",
        "host",
        "paper_samples",
        "paper_classes",
        "paper_license",
        "paper_url",
        "source_url",
    ):
        assert unknown[column] is None, column
    assert (unknown["samples_match"], unknown["classes_match"], unknown["license_match"]) == (None, None, None)


def test_the_columns_the_source_table_has_always_had_come_first_in_their_order(by_hand):
    columns = dataset_stats.source_table(by_hand).columns
    assert columns[:14] == [
        "dataset",
        "name",
        "instrument",
        "samples",
        "samples_printed",
        "classes",
        "plankton_samples",
        "plankton_classes",
        "license",
        "license_url",
        "host",
        "paper_samples",
        "paper_classes",
        "paper_license",
    ]
    assert columns[14:] == [
        "plankton_samples_without_lineage",
        "source_url",
        "paper_url",
        "samples_match",
        "classes_match",
        "license_match",
    ]


def test_an_empty_table_gives_an_empty_source_table_with_its_columns():
    table = dataset_stats.source_table(class_counts([]))
    assert table.height == 0
    assert table.schema["samples"] == pl.Int64 and table.schema["license_match"] == pl.Boolean


# ----------------------------------------------------------------------------------------
# Sections 2.1 and 2.2: the definitions, by hand
# ----------------------------------------------------------------------------------------


def test_the_taxa_of_a_rank_are_lineages_and_two_species_of_one_epithet_stay_two(by_hand):
    table = dataset_stats.taxa_per_rank(by_hand)
    assert table["rank"].to_list() == list(RANKS)
    assert table["taxa"].to_list() == [2, 2, 2, 2, 2, 3, 3]
    assert table["values"].to_list() == [2, 2, 2, 2, 2, 3, 2]  # "fusus" is one value and two species
    # 46 plankton images; 37 have a kingdom, 16 stop at the phylum, 21 go on, 9 stop at the genus, 12 are species.
    assert table["samples"].to_list() == [37, 37, 21, 21, 21, 21, 12]
    assert table["deepest_samples"].to_list() == [0, 16, 0, 0, 0, 9, 12]
    assert table["share"].to_list() == pytest.approx([37 / 46, 37 / 46, 21 / 46, 21 / 46, 21 / 46, 21 / 46, 12 / 46])
    assert table["deepest_share"].to_list() == pytest.approx([0, 16 / 46, 0, 0, 0, 9 / 46, 12 / 46])
    assert table["paper_taxa"].to_list() == [5, 29, 62, 155, 242, 289, 201]


def test_the_headline_counts_of_a_table_counted_by_hand(by_hand):
    numbers = dataset_stats.headline(by_hand)
    assert numbers["images"] == 169
    assert numbers["source_datasets"] == 3
    # Of the three sources two are the paper's: an IFCB and a ZooScan in Table 1, "Microscopy" and ZooScan on the card.
    assert (numbers["imaging_systems"], numbers["imaging_systems_hub_card"]) == (2, 2)
    assert (numbers["plankton_images"], numbers["plankton_images_with_lineage"]) == (46, 37)
    assert (numbers["plankton_images_without_lineage"], numbers["plankton_labels_without_lineage"]) == (9, 2)
    assert numbers["plankton_classes"] == 5
    assert numbers["plankton_proposed_labels"] == 8
    assert numbers["species_level_classes"] == 3
    assert numbers["species_level_share"] == pytest.approx(12 / 46)
    assert numbers["genus_level_share"] == pytest.approx(9 / 46)
    assert numbers["genus_reached_share"] == pytest.approx(21 / 46)
    assert numbers["non_plankton_images"] == 123
    assert numbers["non_plankton_by_root_class"] == {"detritus": 100, "artefact": 20, "living": 3}
    assert numbers["images_by_root_class"] == {"detritus": 100, "living": 49, "artefact": 20}
    assert numbers["printed_samples_sum"] == 17_241_200


def test_living_holds_the_plankton_and_the_organisms_that_are_not(by_hand):
    table = dataset_stats.root_classes(by_hand)
    assert table.columns == ["root_class", "images", "share", "plankton_images", "non_plankton_images", "labels"]
    assert table.drop("share").rows() == [("detritus", 100, 0, 100, 1), ("living", 49, 46, 3, 11), ("artefact", 20, 0, 20, 1)]
    assert table["share"].to_list() == pytest.approx([100 / 169, 49 / 169, 20 / 169])


def test_the_rule_of_the_proposed_label(by_hand):
    table = dataset_stats.proposed_label_rule(by_hand)
    assert table.rows() == [
        (True, "binomial", 3, 12),  # genus and epithet, for the three species
        (True, "deepest rank", 4, 24),
        (True, "no lineage, original label", 2, 9),  # the case the paper says does not occur
        (True, "other", 1, 1),  # "copepod-like" for a lineage that ends at calanus
        (False, "deepest rank", 1, 3),
        (False, "no lineage, original label", 2, 120),
    ]
    assert dataset_stats.renamed_without_lineage(by_hand).height == 0  # every one of them kept its annotation
    # Then the sentence of the paper holds, and the list of the differences has nothing to say of it.
    assert "proposed label of the labels without a lineage" not in dataset_stats.differences(by_hand)["quantity"].to_list()


def test_a_label_without_any_rank_either_keeps_its_annotation_or_was_given_another_label():
    """The second half of the rule: "otherwise, the original annotation was retained"."""
    rows = (
        ("whoi", "detritus", NO_RANK, "detritus", False, "detritus", 100),  # kept
        ("whoi", "LClass_Detritus", NO_RANK, "detritus", False, "detritus", 40),  # two annotations, one name
        ("zooscan", "detritus", BLANK, "detritus", False, "detritus", 5),  # kept: empty cells are no lineage
        ("zooscan", "badfocus<artefact", NO_RANK, "bad focus", False, "artefact", 30),
        ("zooscan", "badfocus<artefact", NO_RANK, "bad focus", False, "artefact", 2),  # the same label, a second row
        ("zooscan", "other_plastic", NO_RANK, "other plastic", False, "inert", 7),  # an underscore is a difference
        ("zooscan", "Bubble", NO_RANK, "bubble", False, "artefact", 3),  # and so is a capital
        ("zoolake", "unknown_plankton", NO_RANK, "unknown", True, "living", 9),
        ("zoolake", "nothing", NO_RANK, None, False, "inert", 1),  # no proposed label is not the annotation
        ("whoi", "copepod", ARTHROPODA, "arthropoda", True, "living", 10),  # a lineage: the other half of the rule
    )
    table = class_counts(rows)
    assert dataset_stats.proposed_label_rule(table).rows() == [
        (True, "deepest rank", 1, 10),
        (True, "no lineage, another label", 1, 9),
        (False, "no lineage, another label", 5, 83),
        (False, "no lineage, original label", 2, 105),
    ]
    renamed = dataset_stats.renamed_without_lineage(table)
    assert renamed.columns == ["proposed_label", "labels", "images", "plankton_images"]
    assert renamed.rows() == [
        ("detritus", 1, 40, 0),  # the label that kept the name is not counted with the one that was given it
        ("bad focus", 1, 32, 0),
        ("unknown", 1, 9, 9),
        ("other plastic", 1, 7, 0),
        ("bubble", 1, 3, 0),
        (None, 1, 1, 0),
    ]
    row = dataset_stats.differences(table).filter(pl.col("quantity") == "proposed label of the labels without a lineage")
    assert row.rows() == [
        (
            "Section 2.1",
            "proposed label of the labels without a lineage",
            "the original annotation",
            "the original annotation for 2 of 8 labels (105 images); another label for 6 (92 images)",
            "Measured: the proposed label compared with the original label, character for character. The 6 labels were "
            "given 6 proposed labels; those with the most images are 'detritus' (1 labels, 40 images); 'bad focus' "
            "(1 labels, 32 images); 'unknown' (1 labels, 9 images); 'other plastic' (1 labels, 7 images).",
        )
    ]


def test_a_label_that_has_two_rows_of_the_counts_is_one_label():
    """The counts are grouped by qualifier too: an original label with two qualifiers has two rows."""
    rows = (
        ("whoi", "spore", NO_RANK, "spore", True, "living", 7),
        ("whoi", "spore", NO_RANK, "spore", True, "living", 2),
        ("whoi", "copepod", ARTHROPODA, "arthropoda", True, "living", 10),
        ("whoi", "copepod", ARTHROPODA, "arthropoda", True, "living", 5),
        ("whoi", "detritus", NO_RANK, "detritus", False, "detritus", 100),
    )
    table = class_counts(rows).with_columns(pl.Series("qualifier", ["full_body", "part", "full_body", "part", None]))
    numbers = dataset_stats.headline(table)
    assert (numbers["plankton_images_without_lineage"], numbers["plankton_labels_without_lineage"]) == (9, 1)
    assert dataset_stats.plankton_labels_without_lineage(table).rows() == [("whoi", "spore", "spore", 9)]
    assert dataset_stats.proposed_label_rule(table).rows() == [
        (True, "deepest rank", 1, 15),
        (True, "no lineage, original label", 1, 9),
        (False, "no lineage, original label", 1, 100),
    ]
    assert dataset_stats.root_classes(table).drop("share").rows() == [("detritus", 100, 0, 100, 1), ("living", 24, 24, 0, 2)]
    (source,) = dataset_stats.source_table(table).iter_rows(named=True)
    assert (source["samples"], source["classes"], source["plankton_classes"]) == (124, 3, 1)


def test_an_empty_table_has_no_plankton_and_no_share():
    table = dataset_stats.taxa_per_rank(class_counts([]))
    assert table["taxa"].to_list() == [0] * 7
    assert table["share"].to_list() == [0.0] * 7
    assert dataset_stats.headline(class_counts([]))["plankton_classes"] == 0
    assert dataset_stats.root_classes(class_counts([])).height == 0


# ----------------------------------------------------------------------------------------
# The published composite, against counts made here
# ----------------------------------------------------------------------------------------


def test_table_1_of_the_published_composite(published, rows):
    samples, labels, lineages, unranked = Counter(), {}, {}, Counter()
    for row in rows:
        key = row["dataset"]
        samples[key] += row["n"]
        labels.setdefault(key, set()).add(row["original_label"])
        if row["plankton"]:
            if lineage_of(row):
                lineages.setdefault(key, set()).add(lineage_of(row))
            else:
                unranked[key] += row["n"]
    table = dataset_stats.source_table(published)
    assert table["dataset"].to_list() == list(SOURCE_KEYS)
    for row in table.iter_rows(named=True):
        key = row["dataset"]
        assert row["samples"] == samples[key], key
        assert row["classes"] == len(labels[key]), key
        assert row["plankton_classes"] == len(lineages[key]), key
        assert row["plankton_samples_without_lineage"] == unranked[key], key
        assert row["name"] == SOURCE_BY_KEY[key].name and row["instrument"] == SOURCE_BY_KEY[key].instrument
    assert int(table["samples"].sum()) == 17_404_047
    # The paper's Classes column is the number of original labels, for every source but one.
    differing = table.filter(~pl.col("classes_match"))
    assert differing.select("dataset", "classes", "paper_classes").rows() == [("flowcamnet", 93, 38)]
    assert table.filter(~pl.col("samples_match")).select("dataset", "samples_printed", "paper_samples").rows() == [
        ("flowcamnet", "301K", "141K")
    ]
    # The rank-less plankton images are in three sources.
    assert dict(unranked) == {"global_uvp5": 1, "whoi": 444, "zoolake": 71}
    assert table["plankton_classes"].to_list() == [133, 76, 31, 83, 60, 29, 21, 210, 69, 126, 45, 49, 15, 27, 10]


def test_seven_of_the_fifteen_licences_of_table_8_are_not_the_repositorys(published):
    table = dataset_stats.source_table(published)
    expected = {
        key: licence.lower() == DATASET_LICENSES[key]["license"].lower() for key, (_, _, licence) in reference.TABLE_1.items()
    }
    assert dict(zip(table["dataset"].to_list(), table["license_match"].to_list(), strict=True)) == expected
    assert [key for key, same in expected.items() if not same] == [
        "global_uvp5",
        "zoocamnet",
        "medplanktonset",
        "syke_ifcb_2022",
        "planktonset1.0",
        "sykezooscan2024",
        "zoolake",
    ]
    assert table["license"].to_list() == [DATASET_LICENSES[key]["license"] for key in SOURCE_KEYS]
    assert table["license_url"].to_list() == [DATASET_LICENSES[key]["license_url"] for key in SOURCE_KEYS]


def test_the_addresses_of_the_importers_are_those_of_table_8_but_for_zoolake(published):
    urls = dataset_stats.importer_source_urls()
    assert set(urls) == set(SOURCE_KEYS)
    differing = [key for key in SOURCE_KEYS if urls[key].rstrip("/") != reference.TABLE_8_URLS[key].rstrip("/")]
    assert differing == ["zoolake"]
    # The importer downloads one file of the page Table 8 links to.
    assert urls["zoolake"].startswith(reference.TABLE_8_URLS["zoolake"] + "/")
    table = dataset_stats.source_table(published)
    assert table["source_url"].to_list() == [urls[key] for key in SOURCE_KEYS]
    assert table["paper_url"].to_list() == [reference.TABLE_8_URLS[key] for key in SOURCE_KEYS]


def test_a_package_without_its_importer_configs_still_has_its_statistics(published, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dataset_stats, "IMPORT_CONFIG_DIR", tmp_path / "nothing")
    with caplog.at_level(logging.WARNING):
        assert dataset_stats.importer_source_urls() == {}
    assert sum("No source address for" in record.getMessage() for record in caplog.records) == len(SOURCES)
    table = dataset_stats.source_table(published)
    assert table["source_url"].null_count() == 15
    assert table["samples"].sum() == 17_404_047
    quantities = dataset_stats.differences(published)["quantity"].to_list()
    assert not [quantity for quantity in quantities if "address" in quantity]


def test_the_headline_counts_of_the_published_composite(published, rows):
    plankton = [row for row in rows if row["plankton"]]
    ranked = [row for row in plankton if lineage_of(row)]
    total = sum(row["n"] for row in plankton)
    numbers = dataset_stats.headline(published)

    assert numbers["images"] == sum(row["n"] for row in rows) == 17_404_047
    assert numbers["source_datasets"] == 15
    assert numbers["imaging_systems"] == len({source.instrument for source in SOURCES}) == 12
    assert numbers["imaging_systems_hub_card"] == 13
    assert numbers["plankton_images"] == total == 3_749_405
    assert numbers["plankton_images_with_lineage"] == sum(row["n"] for row in ranked) == 3_748_889
    assert numbers["plankton_classes"] == len({lineage_of(row) for row in ranked}) == 597
    assert numbers["plankton_proposed_labels"] == len({row["proposed_label"] for row in plankton}) == 601
    assert numbers["plankton_images_without_lineage"] == total - 3_748_889 == 516
    assert numbers["plankton_labels_without_lineage"] == len(plankton) - len(ranked) == 4
    species = {lineage_of(row) for row in ranked if len(lineage_of(row)) == 7}
    assert numbers["species_level_classes"] == len(species) == 198
    at_species = sum(row["n"] for row in ranked if len(lineage_of(row)) == 7)
    at_genus = sum(row["n"] for row in ranked if len(lineage_of(row)) == 6)
    assert numbers["species_level_share"] == pytest.approx(at_species / total)
    assert numbers["genus_level_share"] == pytest.approx(at_genus / total)
    assert numbers["genus_reached_share"] == pytest.approx((at_genus + at_species) / total)
    # "about 6%" and "approximately 30%" of the paper.
    assert f"{numbers['species_level_share']:.2%}" == "5.61%"
    assert f"{numbers['genus_level_share']:.2%}" == "29.91%"
    assert f"{numbers['genus_reached_share']:.2%}" == "35.52%"
    assert numbers["non_plankton_images"] == 17_404_047 - 3_749_405


def test_the_taxa_per_rank_of_the_published_composite(published, rows):
    plankton = [row for row in rows if row["plankton"]]
    total = sum(row["n"] for row in plankton)
    table = dataset_stats.taxa_per_rank(published)
    for depth, measured in enumerate(table.iter_rows(named=True), start=1):
        reaching = [row for row in plankton if len(lineage_of(row)) >= depth]
        assert measured["taxa"] == len({lineage_of(row)[:depth] for row in reaching}), measured["rank"]
        assert measured["values"] == len({lineage_of(row)[depth - 1] for row in reaching}), measured["rank"]
        assert measured["samples"] == sum(row["n"] for row in reaching), measured["rank"]
        assert measured["deepest_samples"] == sum(row["n"] for row in plankton if len(lineage_of(row)) == depth)
        assert measured["share"] == pytest.approx(measured["samples"] / total)
    # Where the paper says 5, 29, 62, 155, 242, 289 and 201.
    assert table["taxa"].to_list() == [5, 29, 61, 151, 235, 284, 198]
    assert table["values"].to_list()[-1] == 190
    assert int(table["deepest_samples"].sum()) == 3_748_889  # every plankton image with a lineage stops at one rank


def test_no_lineage_of_the_published_composite_skips_a_rank(rows):
    """What lets a lineage be read as "the ranks a row has": no row has a rank below one it lacks."""
    for row in rows:
        values = [row[rank] for rank in RANKS]
        present = [value is not None for value in values]
        assert present == sorted(present, reverse=True), (row["dataset"], row["original_label"])
        assert all(value is None or value == value.strip() != "" for value in values)


def test_what_the_images_of_the_published_composite_are(published, rows):
    images = Counter()
    for row in rows:
        images[row["root_class"]] += row["n"]
    table = dataset_stats.root_classes(published)
    assert dict(zip(table["root_class"].to_list(), table["images"].to_list(), strict=True)) == dict(images)
    assert table.select("root_class", "images").rows() == [
        ("detritus", 10_581_554),
        ("living", 3_825_388),
        ("artefact", 2_973_472),
        ("inert", 23_633),
    ]
    assert table["share"].sum() == pytest.approx(1.0)
    living = table.row(1, named=True)
    assert (living["plankton_images"], living["non_plankton_images"]) == (3_749_405, 75_983)
    assert int(table["labels"].sum()) == len({(row["dataset"], row["original_label"]) for row in rows}) == 1_482


def test_the_plankton_labels_of_the_published_composite_that_have_no_rank(published):
    assert dataset_stats.plankton_labels_without_lineage(published).rows() == [
        ("global_uvp5", "Eukaryota", "Eukaryota", 1),
        ("whoi", "spore", "spore", 381),
        ("whoi", "zooplankton", "zooplankton", 63),
        ("zoolake", "unknown_plankton", "unknown", 71),
    ]


def test_the_proposed_label_of_the_published_composite_follows_the_first_half_of_the_rule(published):
    """A label with a lineage is named by its deepest rank, all of them; one without kept its annotation one time in four."""
    rule = {
        (plankton, name): (labels, images)
        for plankton, name, labels, images in dataset_stats.proposed_label_rule(published).rows()
    }
    assert rule[(True, "binomial")] == (239, 210_507)
    assert rule[(True, "deepest rank")] == (989, 3_538_382)
    assert (True, "other") not in rule and (False, "other") not in rule
    # "otherwise, the original annotation was retained, which only occurred for non-plankton samples".
    assert rule[(True, "no lineage, original label")] == (3, 445)
    assert rule[(True, "no lineage, another label")] == (1, 71)
    assert rule[(False, "no lineage, original label")] == (45, 8_868_759)
    assert rule[(False, "no lineage, another label")] == (143, 4_700_314)
    assert len(rule) == 8
    assert sum(images for _, images in rule.values()) == 17_404_047


def test_the_labels_of_the_published_composite_that_were_given_another_name_than_their_annotation(published, rows):
    """Counted here without the module: 144 labels of no rank, 4,700,385 images, under 21 other names."""
    by_name: dict[str, tuple[set, int, int]] = {}
    for row in rows:
        if lineage_of(row) or row["proposed_label"] == row["original_label"]:
            continue
        labels, images, plankton = by_name.get(row["proposed_label"], (set(), 0, 0))
        labels.add((row["dataset"], row["original_label"]))
        by_name[row["proposed_label"]] = (labels, images + row["n"], plankton + (row["n"] if row["plankton"] else 0))
    expected = sorted(
        ((name, len(labels), images, plankton) for name, (labels, images, plankton) in by_name.items()),
        key=lambda item: (-item[2], item[0]),
    )

    renamed = dataset_stats.renamed_without_lineage(published)

    assert renamed.rows() == expected
    assert (renamed.height, int(renamed["labels"].sum()), int(renamed["images"].sum())) == (21, 144, 4_700_385)
    assert renamed.rows()[:4] == [
        ("other", 34, 1_646_262, 0),
        ("bad focus", 6, 1_239_810, 0),
        ("detritus", 16, 902_104, 0),
        ("marine snow", 8, 636_841, 0),
    ]
    assert renamed.filter(pl.col("plankton_images") > 0).rows() == [("unknown", 22, 7_812, 71)]


# ----------------------------------------------------------------------------------------
# The differences from the paper
# ----------------------------------------------------------------------------------------


def test_every_difference_of_the_published_composite_from_the_paper(published):
    table = dataset_stats.differences(published)
    assert table.columns == ["element", "quantity", "paper", "measured", "note"]
    assert set(table.dtypes) == {pl.String}
    licences = [
        ("Table 8", f"{SOURCE_BY_KEY[key].name}: licence", reference.TABLE_1[key][2], DATASET_LICENSES[key]["license"])
        for key in (
            "global_uvp5",
            "zoocamnet",
            "medplanktonset",
            "syke_ifcb_2022",
            "planktonset1.0",
            "sykezooscan2024",
            "zoolake",
        )
    ]
    datasets = ", ".join(sorted(SOURCE_KEYS))
    assert table.select("element", "quantity", "paper", "measured").rows() == [
        ("Abstract, section 1", "imaging systems", "13", "12"),
        ("Abstract, section 2.1", "plankton images", "3.74M", "3,749,405 (3.75M)"),
        ("Abstract, section 2.1; contributions", "plankton classes", "602; 604", "597"),
        ("Abstract, section 2.1", "classes identified at species level", "201", "198"),
        (
            "Table 1, Table 8",
            "sum of the Images column",
            "17.2M (17,241,200, the printed values added up)",
            "17.4M (17,404,047)",
        ),
        *licences[:2],
        ("Table 1, Table 8", "FlowCAMNet: images", "141K", "301K (301,247)"),
        ("Table 1, Table 8", "FlowCAMNet: classes", "38", "93"),
        *licences[2:],
        (
            "Table 8",
            "Zoolake: address of the source",
            reference.TABLE_8_URLS["zoolake"],
            dataset_stats.importer_source_urls()["zoolake"],
        ),
        ("Appendix D", "licence of the aggregate", "CC-BY-NC-4.0", "other"),
        ("Section 2.2", "taxa at Class", "62", "61"),
        ("Section 2.2", "taxa at Order", "155", "151"),
        ("Section 2.2", "taxa at Family", "242", "235"),
        ("Section 2.2", "taxa at Genus", "289", "284"),
        ("Section 2.2", "taxa at Species", "201", "198"),
        ("Section 2.2", "JEDI System / OCEANS_CPICS: coverage at Species", "0", "0.0204 (4,827 of 236,945)"),
        ("Section 2.2", "ZooCAMNet: coverage at Species", "0", "0.0052 (4,515 of 861,441)"),
        ("Section 2.1", "labels without a lineage", "non-plankton samples only", "4 plankton labels, 516 images"),
        (
            "Section 2.1",
            "proposed label of the labels without a lineage",
            "the original annotation",
            "the original annotation for 48 of 192 labels (8,869,204 images); another label for 144 (4,700,385 images)",
        ),
        ("Section 2.1 (text), Table 4", "geo-environmental variables", "salinity", "Humidity"),
        (
            "Table 4",
            "what Temperature holds",
            "Water temperature at sampling location",
            "the temperature the IFCB instrument records for each sample bin",
        ),
        ("Table 4", "example values of dataset", "whoi-plankton", datasets),
        ("Table 4", "example values of root_class", "artifact", "artefact, detritus, inert, living"),
    ]
    assert table.height == 29
    for row in table.iter_rows(named=True):
        assert row["paper"] != row["measured"], row["quantity"]


def test_the_notes_of_the_differences_give_the_other_reading(published):
    notes = {row["quantity"]: row["note"] for row in dataset_stats.differences(published).iter_rows(named=True)}
    assert "The dataset card on the Hub names 13 distinct imaging systems" in notes["imaging systems"]
    assert "3,748,889 of them have a lineage" in notes["plankton images"]
    assert "distinct proposed labels are 601" in notes["plankton classes"]
    assert "516 plankton images without any rank are in no class" in notes["plankton classes"]
    assert "190 distinct values" in notes["classes identified at species level"]
    assert "190 distinct values" in notes["taxa at Species"]
    assert "distinct values" not in notes["taxa at Genus"]  # no genus name recurs under two families
    # FlowCAMNet is the eighth source by its real size, and Table 1, ordered by size, has it ninth.
    assert "8th source" in notes["FlowCAMNet: images"] and "has it 9th" in notes["FlowCAMNet: images"]
    assert notes["labels without a lineage"] == (
        "They are global_uvp5 'Eukaryota' (1); whoi 'spore' (381); whoi 'zooplankton' (63); zoolake 'unknown_plankton' (71)."
    )
    assert "Table 4 has no column for salinity" in notes["geo-environmental variables"]
    assert notes["proposed label of the labels without a lineage"] == (
        "Measured: the proposed label compared with the original label, character for character. The 144 labels were "
        "given 21 proposed labels; those with the most images are 'other' (34 labels, 1,646,262 images); 'bad focus' "
        "(6 labels, 1,239,810 images); 'detritus' (16 labels, 902,104 images); 'marine snow' (8 labels, 636,841 images)."
    )
    # Without a metadata copy the row on Temperature says where the column is filled from, and gives no value.
    assert notes["what Temperature holds"] == dataset_stats.IFCB_READINGS_NOTE
    assert "`Temp Humidity` line of the header of each IFCB sample bin" in dataset_stats.IFCB_READINGS_NOTE
    # What stands behind the one word of the card, and what the paper's own figure shows for the two coverages.
    assert notes["licence of the aggregate"] == (
        "Measured: the `license` field of the dataset card on the Hub. The card and the LICENSE.md beside it give the "
        "aggregate no single licence: every image keeps the licence of its source, the project's own contributions are "
        "under CC BY 4.0 and, by LICENSE.md, the compilation under CC0 1.0."
    )
    equation = "Measured: of the plankton images of the source that have a lineage, the share that has a species (equation 5). "
    shown = "Figure 2 of the paper does not show zero there either: the colour of its cell stands for "
    assert notes["JEDI System / OCEANS_CPICS: coverage at Species"] == equation + shown + "0.0195 to 0.0234."
    assert notes["ZooCAMNet: coverage at Species"] == equation + shown + "0.0039 to 0.0078."


def test_two_of_the_five_sources_said_to_have_no_species_have_some(published, rows):
    """Section 2.2: "their taxonomic coverage, which is zero at the species rank", counted in plain Python.

    Of the plankton images of each of the five sources that have a lineage, those whose lineage
    goes down to a species. Three have none; JEDI and ZooCAMNet have one species each, and the
    share of their images that carry it lies in the interval that the colour of their cell in
    the paper's own Figure 2 stands for.
    """
    counted = {}
    for key in reference.ZERO_SPECIES_COVERAGE:
        ranked = [row for row in rows if row["dataset"] == key and row["plankton"] and lineage_of(row)]
        at_species = [row for row in ranked if len(lineage_of(row)) == len(RANKS)]
        counted[key] = (sum(row["n"] for row in at_species), sum(row["n"] for row in ranked))
        assert len({lineage_of(row) for row in at_species}) <= 1, key
    assert counted == {
        "isiisnet": (0, 60_992),
        "jedioceans": (4_827, 236_945),
        "sykezooscan2024": (0, 21_898),
        "planktonset1.0": (0, 51_163),
        "zoocamnet": (4_515, 861_441),
    }

    table = dataset_stats.species_coverage(published)
    assert table.columns == ["dataset", "name", "samples", "samples_at_species", "coverage", "paper_low", "paper_high"]
    assert table["dataset"].to_list() == list(reference.ZERO_SPECIES_COVERAGE)
    assert table["name"].to_list() == [SOURCE_BY_KEY[key].name for key in reference.ZERO_SPECIES_COVERAGE]
    for row in table.iter_rows(named=True):
        at_species, samples = counted[row["dataset"]]
        assert (row["samples_at_species"], row["samples"]) == (at_species, samples), row["dataset"]
        assert row["coverage"] == pytest.approx(at_species / samples)
        # The reproduction and the paper's figure agree for all five: the measured share has the colour of the cell.
        assert row["paper_low"] <= row["coverage"] < row["paper_high"], row["dataset"]
    # Entries 0, 5, 0, 0 and 1 of the 256 of a bar that ends at 1.
    assert table["paper_low"].to_list() == [0.0, 5 / 256, 0.0, 0.0, 1 / 256]
    assert table["paper_high"].to_list() == [1 / 256, 6 / 256, 1 / 256, 1 / 256, 2 / 256]

    found = [row for row in dataset_stats.differences(published).iter_rows(named=True) if "coverage" in row["quantity"]]
    assert [(row["element"], row["quantity"], row["paper"], row["measured"]) for row in found] == [
        ("Section 2.2", "JEDI System / OCEANS_CPICS: coverage at Species", "0", f"{4_827 / 236_945:.4f} (4,827 of 236,945)"),
        ("Section 2.2", "ZooCAMNet: coverage at Species", "0", f"{4_515 / 861_441:.4f} (4,515 of 861,441)"),
    ]


DIATOMA_TENUIS = ("chromista", "ochrophyta", "bacillariophyceae", "fragilariales", "fragilariaceae", "diatoma", "tenuis")

# (dataset, original label, ranks, proposed label, plankton, root class, images)
COVERAGE_ROWS = (
    ("zoocamnet", "D. tenuis", DIATOMA_TENUIS, "diatoma tenuis", True, "living", 3),
    ("zoocamnet", "copepod", ARTHROPODA, "arthropoda", True, "living", 9),
    ("zoocamnet", "spore", NO_RANK, "spore", True, "living", 50),  # plankton without a lineage: not in the share
    ("zoocamnet", "fish", CALANUS_FINMARCHICUS, "calanus finmarchicus", False, "living", 30),  # a species, not plankton
    ("planktonset1.0", "C. fusus", CERATIUM_FUSUS, "ceratium fusus", True, "living", 1),
    ("planktonset1.0", "copepod", ARTHROPODA, "arthropoda", True, "living", 3),
    ("isiisnet", "calanus", CALANUS, "calanus", True, "living", 5),  # down to its genus: no species
    ("sykezooscan2024", "detritus", NO_RANK, "detritus", False, "detritus", 8),  # no plankton at all
    ("whoi", "C. fin", CALANUS_FINMARCHICUS, "calanus finmarchicus", True, "living", 4),  # not one of the five
)


def test_the_species_coverage_of_the_sources_of_section_2_2_on_a_table_counted_by_hand():
    counts = class_counts(COVERAGE_ROWS)
    table = dataset_stats.species_coverage(counts)
    # In the order of the paper's sentence; JEDI is not in the table and SYKE-ZooScan has no plankton with a lineage.
    assert table.select("dataset", "samples", "samples_at_species", "coverage").rows() == [
        ("isiisnet", 5, 0, 0.0),
        ("planktonset1.0", 4, 1, 0.25),
        ("zoocamnet", 12, 3, 0.25),
    ]
    rows = {row["quantity"]: row for row in dataset_stats.differences(counts).iter_rows(named=True)}
    coverage = [quantity for quantity in rows if "coverage" in quantity]
    assert coverage == ["PlanktonSet 1.0: coverage at Species", "ZooCAMNet: coverage at Species"]  # ISIISNet agrees: no row
    assert rows["ZooCAMNet: coverage at Species"]["measured"] == "0.2500 (3 of 12)"
    assert rows["PlanktonSet 1.0: coverage at Species"]["measured"] == "0.2500 (1 of 4)"
    assert {rows[quantity]["paper"] for quantity in coverage} == {"0"}
    # The note says what the paper's figure shows for the source: something for ZooCAMNet, nothing for PlanktonSet.
    assert rows["ZooCAMNet: coverage at Species"]["note"].endswith(
        "Figure 2 of the paper does not show zero there either: the colour of its cell stands for 0.0039 to 0.0078."
    )
    assert rows["PlanktonSet 1.0: coverage at Species"]["note"].endswith(
        "In Figure 2 of the paper, the colour of its cell stands for 0.0000 to 0.0039."
    )


def test_a_table_without_the_five_sources_has_no_species_coverage_to_compare(by_hand):
    table = dataset_stats.species_coverage(by_hand)
    assert table.height == 0
    assert table.columns == ["dataset", "name", "samples", "samples_at_species", "coverage", "paper_low", "paper_high"]
    assert table.dtypes == [pl.String, pl.String, pl.Int64, pl.Int64, pl.Float64, pl.Float64, pl.Float64]
    assert not [quantity for quantity in dataset_stats.differences(by_hand)["quantity"].to_list() if "coverage" in quantity]
    assert dataset_stats.species_coverage(by_hand.clear()).height == 0


def test_the_licence_of_the_aggregate_is_compared_between_the_paper_and_the_dataset_card(published, by_hand, monkeypatch):
    """Appendix D names one licence; the card on the Hub declares none of its own. Two declarations, whatever the table."""
    for counts in (published, by_hand, by_hand.clear()):
        rows = [row for row in dataset_stats.differences(counts).iter_rows(named=True) if row["element"] == "Appendix D"]
        assert [(row["quantity"], row["paper"], row["measured"]) for row in rows] == [
            ("licence of the aggregate", reference.AGGREGATE_LICENSE, reference.HUB_CARD_LICENSE)
        ]
    assert (reference.AGGREGATE_LICENSE, reference.HUB_CARD_LICENSE) == ("CC-BY-NC-4.0", "other")
    # A card that declared the paper's licence would be no difference, letter case aside as for the sources.
    monkeypatch.setattr(reference, "HUB_CARD_LICENSE", "cc-by-nc-4.0")
    assert "Appendix D" not in dataset_stats.differences(published)["element"].to_list()


def test_a_value_that_agrees_with_the_paper_is_not_a_difference(published, by_hand):
    quantities = dataset_stats.differences(published)["quantity"].to_list()
    # 17,404,047 images are the paper's 17.4M, and the sources are fifteen.
    assert "images" not in quantities and "source datasets" not in quantities
    assert "taxa at Kingdom" not in quantities and "taxa at Phylum" not in quantities
    assert "example values of qualifier" not in quantities
    assert [quantity for quantity in quantities if quantity.endswith(": images")] == ["FlowCAMNet: images"]

    # The same comparisons on a table that is not the paper's dataset find other differences.
    hand = {row["quantity"]: row for row in dataset_stats.differences(by_hand).iter_rows(named=True)}
    assert (hand["images"]["paper"], hand["images"]["measured"]) == ("17.4M", "169 (169)")
    assert (hand["source datasets"]["paper"], hand["source datasets"]["measured"]) == ("15", "3")
    assert hand["labels without a lineage"]["measured"] == "2 plankton labels, 9 images"
    assert hand["taxa at Kingdom"]["measured"] == "2"
    assert "1 distinct values" not in hand["taxa at Species"]["note"] and "2 distinct values" in hand["taxa at Species"]["note"]
    # Without its two rank-less plankton labels the table agrees with the rule of section 2.1.
    without = class_counts([row for row in HAND_ROWS if row[1] not in ("spore", "blank")])
    assert "labels without a lineage" not in dataset_stats.differences(without)["quantity"].to_list()


def test_the_ordinals_of_the_notes():
    assert [dataset_stats._ordinal(number) for number in (1, 2, 3, 4, 8, 9, 11, 12, 13, 21, 22, 23, 101, 111)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "8th",
        "9th",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
        "23rd",
        "101st",
        "111th",
    ]


# ----------------------------------------------------------------------------------------
# What needs the metadata itself: availability of the variables, Table 4
# ----------------------------------------------------------------------------------------

NAN = float("nan")

# (dataset, Latitude, Longitude, Depth_min, Temperature, timestamp): ten images of three sources.
IMAGES = (
    ("whoi", 41.5, -70.5, None, 12.0, "2014-01-01"),
    ("whoi", 41.5, -70.5, None, 13.0, "2014-01-02"),
    ("whoi", 41.5, -70.5, None, 14.0, ""),  # an empty string is not a date
    ("whoi", 41.5, -70.5, None, NAN, None),
    ("planktoscope", NAN, NAN, 1.0, None, None),  # coordinates stored as NaN: not positions
    ("planktoscope", NAN, NAN, 2.0, None, None),
    ("planktoscope", NAN, NAN, None, None, None),
    ("zooscan", 43.0, 7.0, None, None, None),
    ("zooscan", None, 7.1, None, None, None),  # and one stored as null
    ("zooscan", 43.2, NAN, None, None, None),
)


def tiny_metadata_copy(directory: Path, *, extra: tuple[str, ...] = ()) -> Path:
    """A metadata copy of ten images in two shards, made by the module that makes the real ones.

    Its columns are those of Table 4 without ``ObjID`` and with a ``timestamp``, and its
    ``Latitude`` is a 64-bit float where Table 4 prints float32.
    """
    fields = [("dataset", pa.string()), ("original_label", pa.string()), ("original_path", pa.string())]
    fields += [(rank, pa.string()) for rank in RANKS]
    fields += [
        ("proposed_label", pa.string()),
        ("plankton", pa.bool_()),
        ("root_class", pa.string()),
        ("qualifier", pa.string()),
    ]
    fields += [
        ("Latitude", pa.float64()),
        ("Longitude", pa.float32()),
        ("Depth_min", pa.float32()),
        ("Depth_max", pa.float32()),
    ]
    fields += [("Temperature", pa.float32()), ("Humidity", pa.float32()), ("timestamp", pa.string())]
    fields += [(name, pa.float32()) for name in extra]
    records = [
        {
            "dataset": dataset,
            "original_label": "copepod",
            "original_path": f"{dataset}/{index}.png",
            **dict(zip(RANKS, (*ARTHROPODA, None, None, None, None, None), strict=True)),
            "proposed_label": "arthropoda",
            "plankton": True,
            "root_class": "living",
            "qualifier": None,
            "Latitude": latitude,
            "Longitude": longitude,
            "Depth_min": depth,
            "Depth_max": depth,
            "Temperature": temperature,
            "Humidity": None,
            "timestamp": timestamp,
            **{name: 35.0 for name in extra},
        }
        for index, (dataset, latitude, longitude, depth, temperature, timestamp) in enumerate(IMAGES)
    ]
    shards = directory / "published" / "data"
    shards.mkdir(parents=True)
    for shard, part in enumerate((records[:6], records[6:])):
        pq.write_table(pa.Table.from_pylist(part, schema=pa.schema(fields)), shards / f"train-{shard:05d}-of-00002.parquet")
    return metadata.fetch_metadata(directory / "copy", source=str(directory / "published"), revision=None, workers=1)


@pytest.fixture
def copy(tmp_path) -> Path:
    return tiny_metadata_copy(tmp_path)


def test_a_usable_value_is_a_finite_number_or_a_non_empty_string(copy):
    table = dataset_stats.metadata_coverage(copy)
    assert table.columns == [
        "dataset",
        "samples",
        "Latitude",
        "Longitude",
        "Depth_min",
        "Depth_max",
        "Temperature",
        "Humidity",
        "timestamp",
    ]
    # The sources in the order of Table 1, then the composite.
    assert table["dataset"].to_list() == ["whoi", "zooscan", "planktoscope", "(all)"]
    assert table["samples"].to_list() == [4, 3, 3, 10]
    assert table["Latitude"].to_list() == pytest.approx([1.0, 2 / 3, 0.0, 0.6])
    assert table["Longitude"].to_list() == pytest.approx([1.0, 2 / 3, 0.0, 0.6])
    assert table["Depth_min"].to_list() == pytest.approx([0.0, 0.0, 2 / 3, 0.2])
    assert table["Temperature"].to_list() == pytest.approx([0.75, 0.0, 0.0, 0.3])
    assert table["Humidity"].to_list() == [0.0, 0.0, 0.0, 0.0]
    assert table["timestamp"].to_list() == pytest.approx([0.5, 0.0, 0.0, 0.2])


def test_the_availability_of_a_frame_is_that_of_its_copy(copy):
    frame = metadata.scan_metadata(copy)
    assert dataset_stats.metadata_coverage(frame).equals(dataset_stats.metadata_coverage(copy))
    # A count of the values that are not null would call PlanktoScope's NaN coordinates positions.
    not_null = (
        frame.filter(pl.col("dataset") == "planktoscope").select(pl.col("Latitude").is_not_null().mean()).collect().item()
    )
    assert not_null == 1.0


def test_table_4_is_checked_against_the_columns_of_the_copy(copy):
    table = dataset_stats.schema(copy)
    assert table.columns == ["feature", "paper_type", "published_type", "matches", "note"]
    listed = [feature for feature, _ in dataset_stats.TABLE_4]
    assert len(listed) == 22
    assert table["feature"].to_list() == [*listed, "timestamp"]
    by_feature = {row["feature"]: row for row in table.iter_rows(named=True)}
    assert (
        by_feature["image"]["published_type"] == "image (not in the metadata copy)" and by_feature["image"]["matches"] is None
    )
    assert (
        by_feature["Latitude"]["paper_type"],
        by_feature["Latitude"]["published_type"],
        by_feature["Latitude"]["matches"],
    ) == (
        "float32",
        "Float64",
        False,
    )
    assert (by_feature["Longitude"]["published_type"], by_feature["Longitude"]["matches"]) == ("Float32", True)
    assert (by_feature["plankton"]["published_type"], by_feature["plankton"]["matches"]) == ("Boolean", True)
    assert (by_feature["ObjID"]["published_type"], by_feature["ObjID"]["matches"]) == (None, None)
    assert by_feature["ObjID"]["note"] == "Not in the published dataset."
    assert "salinity" in by_feature["Humidity"]["note"]
    assert (by_feature["timestamp"]["paper_type"], by_feature["timestamp"]["note"]) == (None, "Not in Table 4.")
    # Nineteen features have the type Table 4 prints: all but the image, the 64-bit latitude and the missing ObjID.
    assert table["matches"].to_list().count(True) == 19


def test_the_differences_of_table_4_from_the_columns_of_the_copy(copy):
    counts = metadata.class_counts(copy)
    table = dataset_stats.differences(counts, metadata_dir=copy)
    rows = {row["quantity"]: row for row in table.iter_rows(named=True) if row["element"].endswith("Table 4")}
    # As many features on both sides, but not the same ones: the names are what differs.
    assert (rows["features"]["paper"], rows["features"]["measured"]) == ("22 (with ObjID)", "22 (with timestamp)")
    assert rows["features"]["note"] == "Not in Table 4: timestamp. Not in the published dataset: ObjID."
    assert (rows["type of Latitude"]["paper"], rows["type of Latitude"]["measured"]) == ("float32", "Float64")
    assert not [quantity for quantity in rows if quantity.startswith("type of") and quantity != "type of Latitude"]
    assert (rows["geo-environmental variables"]["paper"], rows["geo-environmental variables"]["measured"]) == (
        "salinity",
        "Humidity",
    )
    assert rows["geo-environmental variables"]["note"].startswith(
        "Table 4 and the published dataset have no column for salinity"
    )
    # The copy has three finite temperatures, all of WHOI: 12, 13 and 14 (its fourth WHOI image holds a NaN).
    assert (rows["what Temperature holds"]["paper"], rows["what Temperature holds"]["measured"]) == (
        "Water temperature at sampling location",
        "the temperature the IFCB instrument records for each sample bin",
    )
    assert rows["what Temperature holds"]["note"] == (
        f"{dataset_stats.IFCB_READINGS_NOTE} Its 3 finite values (whoi) run from 12.0 to 14.0."
    )
    for row in table.iter_rows(named=True):
        assert row["paper"] != row["measured"], row["quantity"]


def test_the_finite_temperatures_of_a_copy_their_sources_and_their_range(copy):
    """Null and NaN are both "no value": the composite stores a missing float as one or the other."""
    assert dataset_stats.temperature_values(copy) == {"images": 3, "sources": ["whoi"], "min": 12.0, "max": 14.0}
    schema = {"dataset": pl.String, "Temperature": pl.Float32}
    two = pl.LazyFrame({"dataset": ["b", "a", "b", "c"], "Temperature": [1.5, float("nan"), -3.0, None]}, schema=schema)
    assert dataset_stats.temperature_values(two) == {"images": 2, "sources": ["b"], "min": -3.0, "max": 1.5}
    more = pl.LazyFrame({"dataset": ["b", "a", "c"], "Temperature": [1.5, 0.25, None]}, schema=schema)
    assert dataset_stats.temperature_values(more) == {"images": 2, "sources": ["a", "b"], "min": 0.25, "max": 1.5}
    none = pl.LazyFrame({"dataset": ["a"], "Temperature": [float("nan")]}, schema=schema)
    assert dataset_stats.temperature_values(none) == {"images": 0, "sources": [], "min": None, "max": None}
    assert dataset_stats.temperature_values(pl.LazyFrame({"dataset": ["a"]})) == {
        "images": 0,
        "sources": [],
        "min": None,
        "max": None,
    }


def test_table_4_s_rows_for_the_two_readings_of_the_instrument_say_what_they_are(copy):
    notes = {row["feature"]: row["note"] for row in dataset_stats.schema(copy).iter_rows(named=True)}
    assert notes["Temperature"] == (
        f'Table 4 describes it as "Water temperature at sampling location". {dataset_stats.IFCB_READINGS_NOTE}'
    )
    assert notes["Humidity"] == (
        f"The sixth geo-environmental variable; the text of section 2.1 calls it salinity. {dataset_stats.IFCB_READINGS_NOTE}"
    )
    assert notes["Depth_max"] == ""


def test_a_dataset_with_a_salinity_column_has_the_variable_the_text_names(tmp_path):
    copy = tiny_metadata_copy(tmp_path, extra=("Salinity",))
    table = dataset_stats.differences(metadata.class_counts(copy), metadata_dir=copy)
    assert "geo-environmental variables" not in table["quantity"].to_list()
    features = table.filter(pl.col("quantity") == "features").row(0, named=True)
    assert (features["paper"], features["measured"]) == ("22", "23")
    assert features["note"] == "Not in Table 4: timestamp, Salinity. Not in the published dataset: ObjID."


def test_the_published_schema_as_the_real_copy_records_it(tmp_path):
    """The 28 columns of the pinned revision, written as a copy of one row: 22 are Table 4's with its types."""
    columns = {
        "dataset": pl.String,
        "original_label": pl.String,
        "original_path": pl.String,
        **{rank: pl.String for rank in RANKS},
        "proposed_label": pl.String,
        "plankton": pl.Boolean,
        "root_class": pl.String,
        "qualifier": pl.String,
        "wikidata_ID": pl.String,
        "ecotaxa_ID": pl.String,
        "aphia_ID": pl.String,
        "NCBI_ID": pl.String,
        "BOLD_ID": pl.String,
        "Latitude": pl.Float32,
        "Longitude": pl.Float32,
        "Depth_min": pl.Float32,
        "Depth_max": pl.Float32,
        "Temperature": pl.Float32,
        "Humidity": pl.Float32,
        "timestamp": pl.String,
        "ObjID": pl.String,
    }
    assert len(columns) == 27  # and the image, which a copy does not keep
    copy = tmp_path / "copy"
    copy.mkdir()
    pl.DataFrame({name: [None] for name in columns}, schema=columns).write_parquet(copy / "train-00000-of-00001.parquet")
    info = {
        "source": "somewhere",
        "revision": None,
        "num_rows": 1,
        "shards": [["train-00000-of-00001.parquet", 1]],
        "columns": list(columns),
    }
    (copy / metadata.INFO_FILE).write_text(json.dumps(info), encoding="utf-8")

    table = dataset_stats.schema(copy)
    assert table.filter(pl.col("paper_type").is_null())["feature"].to_list() == [
        "wikidata_ID",
        "ecotaxa_ID",
        "aphia_ID",
        "NCBI_ID",
        "BOLD_ID",
        "timestamp",
    ]
    assert table.filter(pl.col("matches").is_not_null())["matches"].to_list() == [True] * 21
    counts = class_counts(HAND_ROWS)
    features = dataset_stats.differences(counts, metadata_dir=copy).filter(pl.col("quantity") == "features").row(0, named=True)
    assert (features["paper"], features["measured"]) == ("22", "28")
    assert features["note"] == "Not in Table 4: wikidata_ID, ecotaxa_ID, aphia_ID, NCBI_ID, BOLD_ID, timestamp."


# ----------------------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------------------

FILES = {
    "table1_sources.csv",
    "headline.csv",
    "root_classes.csv",
    "taxa_per_rank.csv",
    "proposed_label_rule.csv",
    "differences.csv",
    "dataset_statistics.md",
}


def headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("#")]


def table_after(text: str, heading: str) -> list[list[str]]:
    """The cells of the first Markdown table after ``heading``, header and rule left out."""
    lines = text.split(heading, 1)[1].splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("| "))
    table = []
    for line in lines[start + 2 :]:
        if not line.startswith("| "):
            break
        table.append([cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]])
    return table


def test_the_report_of_the_published_composite(published, tmp_path):
    out = tmp_path / "a" / "new" / "directory"
    report = dataset_stats.write_report(published, out)
    assert report == out / "dataset_statistics.md"
    assert {path.name for path in out.iterdir()} == FILES
    text = report.read_text(encoding="utf-8")
    assert headings(text) == [
        "# Planktonzilla-17M: dataset statistics",
        "## Section 2.1: headline counts",
        "## Section 2.1: what the images are",
        "## Table 1: constituent datasets",
        "## Table 8: licences and origins",
        "## Section 2.2: taxa per rank (plankton images)",
        "## Section 2.1: the proposed label",
        "## Differences from the paper",
    ]
    # What is measured for "thirteen imaging systems", in words.
    assert (
        "Imaging systems: Table 1 gives the 15 sources 12 distinct instruments (IFCB for 3, ZooScan for 2); the text of "
        "the paper says 13. The dataset card on the Hub names 13 distinct imaging systems for the same sources."
    ) in text
    assert "Sum of `samples`: 17,404,047. Sum of the paper's printed column: 17,241,200 (17.2M)." in text
    assert (
        "7 of 15 licences differ: GlobalUVP5Net, ZooCAMNet, MedPlanktonSet, SykeIFCB2022, PlanktonSet 1.0, "
        "SykeZoosCan2024, Zoolake."
    ) in text
    # The paper's count of each rank beside the measured one, and shares that tell 5.61% from 6%.
    ranks = table_after(text, "## Section 2.2: taxa per rank (plankton images)")
    assert ranks[-1] == ["Species", "198", "190", "210,507", "0.0561", "210,507", "0.0561", "201"]
    assert [row[1] for row in ranks] == ["5", "29", "61", "151", "235", "284", "198"]
    assert [row[-1] for row in ranks] == ["5", "29", "62", "155", "242", "289", "201"]
    # Table 1: the count as the paper prints it beside the paper's.
    sources = table_after(text, "## Table 1: constituent datasets")
    assert sources[0][:6] == ["global_uvp5", "GlobalUVP5Net", "UVP5", "7,414,467", "7.41M", "7.41M"]
    printed = {row[0]: (row[4], row[5]) for row in sources}
    assert [key for key, (measured, paper) in printed.items() if measured != paper] == ["flowcamnet"]
    assert printed["flowcamnet"] == ("301K", "141K")
    licences = table_after(text, "## Table 8: licences and origins")
    assert licences[0] == [
        "global_uvp5",
        "GlobalUVP5Net",
        "cc-by-4.0",
        "CC-BY-NC-4.0",
        "no",
        "SEANOE",
        reference.TABLE_8_URLS["global_uvp5"],
        dataset_stats.importer_source_urls()["global_uvp5"],
    ]
    assert [row[4] for row in licences].count("no") == 7
    # The licences are declarations, and the two the Hub publishes are named with the side each takes.
    paragraph = " ".join(text.split("## Table 8: licences and origins", 1)[1].split("| dataset", 1)[0].split())
    assert paragraph == (
        "`license` is what the repository records for the source (`DATASET_LICENSES`, its importer config); "
        "`paper_license` is what Table 8 prints. Neither is measured: the published data has no licence column. The "
        "dataset repository on the Hub states a licence per source twice (as read at revision 7fd542ef): its LICENSE.md "
        "agrees with `DATASET_LICENSES` for the fifteen sources of the paper, and the table of its card still shows the "
        "values of Table 8. `paper_url` is the link of Table 8; `source_url` the address in the importer config."
    )
    assert (
        "The aggregate: Appendix D releases it under CC-BY-NC-4.0; the `license` field of its dataset card on the Hub is "
        "`other`. The card and the LICENSE.md beside it give the aggregate no single licence: every image keeps the "
        "licence of its source, the project's own contributions are under CC BY 4.0 and, by LICENSE.md, the compilation "
        "under CC0 1.0."
    ) in text
    # The five sources of the sentence of section 2.2, the three that agree with it included.
    assert (
        "Taxonomic coverage at Species (equation 5: of the plankton images of a source that have a lineage, the share "
        "that has a species) of the sources for which section 2.2 says it is zero: ISIISNet 0.0000 (0 of 60,992); "
        "JEDI System / OCEANS_CPICS 0.0204 (4,827 of 236,945); SykeZoosCan2024 0.0000 (0 of 21,898); "
        "PlanktonSet 1.0 0.0000 (0 of 51,163); ZooCAMNet 0.0052 (4,515 of 861,441)."
    ) in text
    # The rule of the proposed label, both halves: the labels of no rank that kept their annotation and those that did not.
    section = text.split("## Section 2.1: the proposed label", 1)[1].split("\n## ", 1)[0]
    rule = table_after(text, "## Section 2.1: the proposed label")
    assert ["no", "no lineage, another label", "143", "4,700,314"] in rule
    assert ["no", "no lineage, original label", "45", "8,868,759"] in rule
    assert ["yes", "no lineage, another label", "1", "71"] in rule
    assert (
        "`no lineage, original label`: a label without any rank whose proposed label is its original annotation, which is "
        "what the rule says of all of them. `no lineage, another label`: one whose proposed label is something else."
    ) in " ".join(section.split())
    given = table_after(section, "The proposed labels given to labels without any rank in place of their annotation:")
    assert len(given) == 21
    assert given[0] == ["other", "34", "1,646,262", "0"]
    assert ["unknown", "22", "7,812", "71"] in given
    # Every comparison of the list is made above it: the sentence that opens the list says so.
    closing = text.split("## Differences from the paper", 1)[1]
    assert closing.lstrip().startswith("Every comparison above in which the paper's value and the measured one disagree.")
    assert "by the dataset card on the Hub for the aggregate" in closing


def test_the_last_section_of_the_report_is_the_list_of_differences(published, tmp_path):
    report = dataset_stats.write_report(published, tmp_path)
    text = report.read_text(encoding="utf-8")
    expected = dataset_stats.differences(published)
    listed = table_after(text, "## Differences from the paper")
    assert [row[:4] for row in listed] == [list(row[:4]) for row in expected.rows()]
    # The same list as a file, with both numbers of each row.
    written = pl.read_csv(tmp_path / "differences.csv", infer_schema_length=0).fill_null("")
    assert written.equals(expected)
    assert text.rstrip().endswith(" |")


def test_the_files_of_the_report_hold_the_tables_of_the_module(published, tmp_path):
    dataset_stats.write_report(published, tmp_path)
    sources = pl.read_csv(tmp_path / "table1_sources.csv")
    assert sources.columns == dataset_stats.source_table(published).columns
    assert sources["samples"].to_list() == dataset_stats.source_table(published)["samples"].to_list()
    ranks = pl.read_csv(tmp_path / "taxa_per_rank.csv")
    assert ranks["taxa"].to_list() == [5, 29, 61, 151, 235, 284, 198]
    assert ranks["deepest_share"].to_list()[-1] == pytest.approx(210_507 / 3_749_405, abs=5e-7)
    composition = pl.read_csv(tmp_path / "root_classes.csv")
    assert composition["root_class"].to_list() == ["detritus", "living", "artefact", "inert"]
    cells = pl.read_csv(tmp_path / "headline.csv", infer_schema_length=0).fill_null("")
    headline = {quantity: (measured, paper) for quantity, measured, paper in cells.rows()}
    assert headline["images"] == ("17,404,047", "17.4M")
    assert headline["plankton images"] == ("3,749,405", "3.74M")
    assert headline["plankton classes (distinct lineages)"] == ("597", "602 (abstract), 604 (contributions)")
    assert headline["imaging systems (distinct instruments of Table 1)"] == ("12", "13")
    assert headline["imaging systems (distinct labels of the dataset card on the Hub)"] == ("13", "13")
    assert headline["plankton images without any rank"] == ("516 under 4 labels", "")
    assert headline["plankton images labelled to species"] == ("5.61%", "about 6%")
    assert headline["plankton images labelled to genus, not further"] == ("29.91%", "approximately 30%")
    assert headline["plankton images that have a genus, those labelled to species included"] == ("35.52%", "approximately 30%")
    rule = pl.read_csv(tmp_path / "proposed_label_rule.csv")
    assert rule.columns == ["plankton", "rule", "labels", "images"]


def test_the_report_of_a_metadata_copy_adds_the_availability_and_table_4(copy, tmp_path):
    counts = metadata.class_counts(copy)
    out = tmp_path / "statistics"
    report = dataset_stats.write_report(counts, out, metadata_dir=copy)
    assert {path.name for path in out.iterdir()} == FILES | {"metadata_coverage.csv", "table4_schema.csv"}
    text = report.read_text(encoding="utf-8")
    assert f"Computed from {metadata.read_info(copy).describe()}." in text
    assert "(10 rows in 2 shards)" in text
    assert headings(text)[-3:] == [
        "## Section 2.1: availability of the geo-environmental variables",
        "## Table 4: features",
        "## Differences from the paper",
    ]
    availability = table_after(text, "## Section 2.1: availability of the geo-environmental variables")
    assert [row[0] for row in availability] == ["whoi", "zooscan", "planktoscope", "(all)"]
    assert availability[0][1:4] == ["4", "1.000", "1.000"]
    assert availability[1][1:4] == ["3", "0.667", "0.667"]
    features = table_after(text, "## Table 4: features")
    assert ["Latitude", "float32", "Float64", "no", ""] in features
    assert ["ObjID", "string", "", "", "Not in the published dataset."] in features
    coverage = pl.read_csv(out / "metadata_coverage.csv")
    assert coverage["Temperature"].to_list() == pytest.approx([0.75, 0.0, 0.0, 0.3])
    assert pl.read_csv(out / "table4_schema.csv")["feature"].to_list()[-1] == "timestamp"


def test_a_table_that_agrees_with_nothing_still_gets_its_report(by_hand, tmp_path):
    report = dataset_stats.write_report(by_hand, tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "The plankton labels without any rank:" in text
    assert table_after(text, "The plankton labels without any rank:") == [
        ["whoi", "spore", "spore", "7"],
        ["zooscan", "blank", "blank", "2"],
    ]
    # A source the paper does not have is in Table 1 with empty cells beside it, and has no licence to compare:
    # two licences are compared, and both are the repository's, letter case aside.
    sources = table_after(text, "## Table 1: constituent datasets")
    assert sources[-1][:6] == ["newsource", "newsource", "", "2", "2", ""]
    assert "0 of 2 licences differ." in text
    # None of the five sources of the sentence on the species coverage is in the table: nothing is said of it.
    assert "Taxonomic coverage at Species" not in text
    # The licence of the aggregate is no matter of the table: the two declarations are there all the same.
    assert "The aggregate: Appendix D releases it under CC-BY-NC-4.0" in text
    listed = [row[:4] for row in table_after(text, "## Differences from the paper")]
    assert ["Appendix D", "licence of the aggregate", "CC-BY-NC-4.0", "other"] in listed


def test_a_cell_with_a_bar_does_not_break_a_table_of_the_report(tmp_path):
    rows = [("whoi", "a|b", ARTHROPODA, "arthropoda", True, "living", 1), ("whoi", "a|c", NO_RANK, "a|c", True, "living", 1)]
    text = dataset_stats.write_report(class_counts(rows), tmp_path).read_text(encoding="utf-8")
    assert table_after(text, "The plankton labels without any rank:") == [["whoi", "a\\|c", "a\\|c", "1"]]


# ----------------------------------------------------------------------------------------
# The interface the command line uses
# ----------------------------------------------------------------------------------------


def test_the_functions_the_command_line_calls_keep_their_parameters():
    parameters = inspect.signature(dataset_stats.write_report).parameters
    assert list(parameters) == ["counts", "out_dir", "metadata_dir"]
    assert parameters["metadata_dir"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["metadata_dir"].default is None
    for name in ("source_table", "taxa_per_rank", "species_coverage", "headline", "proposed_label_rule"):
        assert list(inspect.signature(getattr(dataset_stats, name)).parameters) == ["counts"], name
    assert list(inspect.signature(dataset_stats.humanize).parameters) == ["count"]
    assert list(inspect.signature(dataset_stats.metadata_coverage).parameters) == ["metadata"]
    assert list(inspect.signature(dataset_stats.schema).parameters) == ["metadata_dir"]
