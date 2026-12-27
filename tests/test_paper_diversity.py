"""
(c) Inria

Tests of planktonzilla.paper.diversity: equations 1 to 5 of section 2.2 and Figure 2.

The definitions are checked on tables small enough to work out by hand: the Shannon index and
the evenness of a few classes, what the population is, what a class at a rank is, what happens
to a sample that lacks the rank and to a dataset with one class. The values of the published
composite are checked on the class counts shipped with the package against a second
computation made here in plain Python, and the agreement with the paper's figure against the
counts of an independent audit. Nothing touches the network.
"""

from __future__ import annotations

import inspect
import itertools
import math
from collections import Counter

import matplotlib
import numpy as np
import polars as pl
import pytest
from PIL import Image

from planktonzilla.paper import diversity, metadata, reference
from planktonzilla.paper.constants import RANKS, SOURCE_BY_KEY, SOURCE_KEYS
from planktonzilla.paper.diversity import class_sizes, colour_bin, shannon_diversity, shannon_evenness

LN2 = math.log(2)
# Three samples in one class and one in another: -(3/4 ln 3/4 + 1/4 ln 1/4), and that over ln 2.
H_3_1 = 0.5623351446188083
E_3_1 = 0.8112781244591328
# Forty and twenty: -(2/3 ln 2/3 + 1/3 ln 1/3).
H_2_1 = 0.6365141682948128

DINOPHYCEAE = ("chromista", "myzozoa", "dinophyceae", "gonyaulacales", "ceratiaceae")
CERATIUM_FUSUS = (*DINOPHYCEAE, "ceratium", "fusus")
TRIPOS_FUSUS = (*DINOPHYCEAE, "tripos", "fusus")  # the same epithet under another genus

# (dataset, original label, ranks, plankton, images)
HAND_ROWS = (
    ("whoi", "a", ("animalia", "arthropoda"), True, 30),
    ("whoi", "b", ("animalia", "cnidaria"), True, 10),
    ("whoi", "c", ("chromista",), True, 20),  # a kingdom and nothing below
    ("whoi", "d", ("animalia", "chordata"), False, 1000),  # not plankton
    ("whoi", "e", (), True, 50),  # plankton, and no rank at all
    ("zooscan", "f", ("animalia", "arthropoda"), True, 5),
    ("zooscan", "g", ("plantae", "chlorophyta"), True, 5),
)


def class_counts(rows) -> pl.DataFrame:
    """A table in the shape of ``metadata.class_counts`` from rows like :data:`HAND_ROWS`."""
    records = [
        {
            "dataset": dataset,
            "original_label": label,
            **dict(zip(RANKS, (*ranks, *[None] * (len(RANKS) - len(ranks))), strict=True)),
            "plankton": plankton,
            "n": images,
        }
        for dataset, label, ranks, plankton, images in rows
    ]
    types = {name: pl.String for name in ("dataset", "original_label", *RANKS)}
    return pl.DataFrame(records, schema={**types, "plankton": pl.Boolean, "n": pl.UInt32})


@pytest.fixture
def by_hand() -> pl.DataFrame:
    return class_counts(HAND_ROWS)


@pytest.fixture(scope="module")
def published() -> pl.DataFrame:
    """The class counts of the pinned revision, shipped with the package."""
    return metadata.bundled_class_counts()


@pytest.fixture(scope="module")
def long(published) -> pl.DataFrame:
    return diversity.paper_diversity(published)


def cell(table: pl.DataFrame, dataset: str, rank: str) -> dict:
    return table.filter((pl.col("dataset") == dataset) & (pl.col("rank") == rank)).row(0, named=True)


# ----------------------------------------------------------------------------------------
# Equations 1 and 2
# ----------------------------------------------------------------------------------------


def test_the_shannon_index_of_two_classes_worked_out_by_hand():
    by_hand = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert by_hand == pytest.approx(H_3_1, abs=1e-15)
    assert shannon_diversity([3, 1]) == pytest.approx(H_3_1, abs=1e-15)
    assert shannon_evenness([3, 1]) == pytest.approx(H_3_1 / LN2, abs=1e-15)
    assert H_3_1 / LN2 == pytest.approx(E_3_1, abs=1e-15)
    # The natural logarithm: in bits the same two classes would give 0.811.
    assert shannon_diversity([3, 1]) != pytest.approx(E_3_1, abs=1e-3)


@pytest.mark.parametrize(
    ("sizes", "index", "evenness"),
    [
        ([2, 2, 2, 2], math.log(4), 1.0),  # equal classes: ln S, and an evenness of 1
        ([1, 1], LN2, 1.0),
        ([40, 20], H_2_1, H_2_1 / LN2),
        ([8, 1, 1], 0.639031859650177, 0.639031859650177 / math.log(3)),  # -(0.8 ln 0.8 + 2 x 0.1 ln 0.1)
        ([8, 2], 0.5004024235381879, 0.7219280948873623),
    ],
)
def test_the_shannon_index_and_the_evenness_of_a_few_classes(sizes, index, evenness):
    assert shannon_diversity(sizes) == pytest.approx(index, abs=1e-12)
    assert shannon_evenness(sizes) == pytest.approx(evenness, abs=1e-12)


@pytest.mark.parametrize("sizes", [[], [5], [0, 5], [None, 5, 0], [0, 0], [None]])
def test_one_class_or_none_has_no_diversity_and_an_evenness_of_zero(sizes):
    """ln S is 0 for one class and the ratio of equation 2 undefined: the paper's figure shows 0 there."""
    assert shannon_diversity(sizes) == 0.0
    assert shannon_evenness(sizes) == 0.0


def test_a_class_without_a_sample_is_not_a_class():
    assert class_sizes([3, None, 0, 1.0]) == [1.0, 3.0]
    assert shannon_diversity([3, 0, 1, None]) == shannon_diversity([3, 1])
    # With the empty class counted, S would be 3 and the evenness lower.
    assert shannon_evenness([3, 0, 1]) == pytest.approx(E_3_1, abs=1e-15)
    assert shannon_evenness([3, 0, 1]) != pytest.approx(H_3_1 / math.log(3), abs=1e-3)


def test_the_order_and_the_unit_of_the_counts_do_not_matter():
    sizes = [5, 1, 9, 2, 2]
    values = {shannon_diversity(order) for order in itertools.permutations(sizes)}
    assert len(values) == 1  # the same float, not a close one: a table's row order must not show in a file
    assert shannon_diversity([70 * size for size in sizes]) == pytest.approx(values.pop(), abs=1e-12)
    assert shannon_diversity(iter(sizes)) == shannon_diversity(sizes)


def test_the_evenness_is_the_index_over_ln_s_and_never_more_than_one():
    generator = np.random.default_rng(0)
    for _ in range(200):
        sizes = generator.integers(1, 1000, size=int(generator.integers(2, 40))).tolist()
        index, evenness = shannon_diversity(sizes), shannon_evenness(sizes)
        total = sum(sizes)
        assert index == pytest.approx(-sum(size / total * math.log(size / total) for size in sizes), abs=1e-12)
        assert evenness == pytest.approx(index / math.log(len(sizes)), abs=1e-12)
        assert 0.0 < evenness <= 1.0
    assert shannon_evenness([7] * 30) == 1.0


@pytest.mark.parametrize("sizes", [[3, -1], [float("nan"), 2], [float("inf"), 2], [2, float("-inf")]])
def test_a_size_that_is_not_a_number_of_samples_is_refused(sizes):
    """Dropped silently, such a size would leave a plausible number for a wrong table."""
    for function in (class_sizes, shannon_diversity, shannon_evenness):
        with pytest.raises(ValueError, match="finite and not negative"):
            function(sizes)


# ----------------------------------------------------------------------------------------
# The four metrics of a table worked out by hand
# ----------------------------------------------------------------------------------------


def test_the_population_is_the_plankton_that_has_a_kingdom(by_hand):
    kept = diversity.population(by_hand)
    assert sorted(kept["original_label"].to_list()) == ["a", "b", "c", "f", "g"]
    assert diversity.population(by_hand, plankton_only=False).height == by_hand.height
    # An empty cell of a taxonomy table is a missing rank, and a missing flag is not plankton.
    odd = class_counts([("whoi", "blank", ("", " "), True, 4), ("whoi", "kept", ("animalia", ""), True, 2)])
    odd = pl.concat([odd, class_counts([("whoi", "unflagged", ("animalia",), None, 9)])])
    assert diversity.population(odd)["original_label"].to_list() == ["kept"]
    assert diversity.population(odd)["Phylum"].to_list() == [None]


def test_the_four_metrics_of_a_table_worked_out_by_hand(by_hand):
    table = diversity.diversity_long(by_hand)
    assert table.columns == [
        "dataset",
        "rank",
        "samples",
        "samples_at_rank",
        "classes",
        "unique_classes",
        "global_classes",
        "shannon_diversity",
        "shannon_evenness",
        "novelty",
        "coverage",
    ]
    assert table.height == 2 * len(RANKS)
    assert table["dataset"].unique(maintain_order=True).to_list() == ["whoi", "zooscan"]
    assert table["rank"].to_list()[:4] == ["Kingdom", "Kingdom", "Phylum", "Phylum"]

    # Kingdom. whoi: 40 animalia and 20 chromista of its 60 plankton samples with a kingdom; only it has chromista,
    # one of the three kingdoms of the table.
    whoi = cell(table, "whoi", "Kingdom")
    assert (whoi["samples"], whoi["samples_at_rank"], whoi["classes"], whoi["unique_classes"], whoi["global_classes"]) == (
        60,
        60,
        2,
        1,
        3,
    )
    assert whoi["shannon_diversity"] == pytest.approx(H_2_1, abs=1e-12)
    assert whoi["shannon_evenness"] == pytest.approx(H_2_1 / LN2, abs=1e-12)
    assert whoi["novelty"] == pytest.approx(1 / 3)
    assert whoi["coverage"] == 1.0
    zooscan = cell(table, "zooscan", "Kingdom")
    assert (zooscan["samples"], zooscan["classes"], zooscan["unique_classes"]) == (10, 2, 1)
    assert zooscan["shannon_diversity"] == pytest.approx(LN2, abs=1e-12)
    assert zooscan["shannon_evenness"] == pytest.approx(1.0, abs=1e-12)

    # Phylum. The 20 chromista have none: they are not a class of their own, they lower the coverage.
    whoi = cell(table, "whoi", "Phylum")
    assert (whoi["samples"], whoi["samples_at_rank"], whoi["classes"], whoi["unique_classes"], whoi["global_classes"]) == (
        60,
        40,
        2,
        1,
        3,
    )
    assert whoi["shannon_diversity"] == pytest.approx(H_3_1, abs=1e-12)
    assert whoi["shannon_evenness"] == pytest.approx(E_3_1, abs=1e-12)
    assert whoi["novelty"] == pytest.approx(1 / 3)
    assert whoi["coverage"] == pytest.approx(40 / 60)
    assert cell(table, "zooscan", "Phylum")["coverage"] == 1.0

    # Below: nobody has a value, and nothing is divided by zero.
    for rank in RANKS[2:]:
        for dataset in ("whoi", "zooscan"):
            empty = cell(table, dataset, rank)
            assert (empty["samples_at_rank"], empty["classes"], empty["unique_classes"], empty["global_classes"]) == (
                0,
                0,
                0,
                0,
            )
            assert (empty["shannon_diversity"], empty["shannon_evenness"], empty["novelty"], empty["coverage"]) == (
                0.0,
                0.0,
                0.0,
                0.0,
            )


def test_every_sample_counts_when_the_population_is_not_the_plankton(by_hand):
    table = diversity.diversity_long(by_hand, plankton_only=False)
    kingdom, phylum = cell(table, "whoi", "Kingdom"), cell(table, "whoi", "Phylum")
    # 1,110 samples, 50 of them without a kingdom; the thousand chordata are a third phylum, the second only it has.
    assert (kingdom["samples"], kingdom["samples_at_rank"]) == (1110, 1060)
    assert kingdom["coverage"] == pytest.approx(1060 / 1110)
    assert (phylum["classes"], phylum["unique_classes"], phylum["global_classes"]) == (3, 2, 4)
    assert phylum["novelty"] == 0.5


def test_a_class_is_the_value_of_the_rank_or_the_lineage_down_to_it():
    table = class_counts(
        [("whoi", "x", CERATIUM_FUSUS, True, 3), ("whoi", "y", TRIPOS_FUSUS, True, 1), ("zooscan", "z", TRIPOS_FUSUS, True, 4)]
    )
    by_value = diversity.diversity_long(table, ranks=["Genus", "Species"])
    by_lineage = diversity.diversity_long(table, ranks=["Genus", "Species"], class_key="lineage")
    # By value, the two species named fusus are one class, which both datasets have.
    whoi = cell(by_value, "whoi", "Species")
    assert (whoi["classes"], whoi["unique_classes"], whoi["global_classes"], whoi["shannon_diversity"]) == (1, 0, 1, 0.0)
    # By lineage they are two, and Ceratium fusus is whoi's alone.
    whoi = cell(by_lineage, "whoi", "Species")
    assert (whoi["classes"], whoi["unique_classes"], whoi["global_classes"]) == (2, 1, 2)
    assert whoi["shannon_diversity"] == pytest.approx(H_3_1, abs=1e-12)
    assert whoi["novelty"] == 0.5
    # At Genus the two readings are the same thing.
    assert (
        by_value.filter(pl.col("rank") == "Genus")
        .drop("rank")
        .equals(by_lineage.filter(pl.col("rank") == "Genus").drop("rank"))
    )
    taxa = diversity.rank_class_counts(table, "Species", class_key="lineage")["taxon"].to_list()
    assert taxa == [" ".join(CERATIUM_FUSUS), " ".join(TRIPOS_FUSUS), " ".join(TRIPOS_FUSUS)]
    assert diversity.rank_class_counts(table, "Species").rows() == [("whoi", "fusus", 4), ("zooscan", "fusus", 4)]


def test_the_novelty_of_a_dataset_is_relative_to_all_of_them_whichever_are_reported(by_hand):
    table = diversity.diversity_long(by_hand, datasets=["zooscan", "nosuch"], ranks=["Phylum", "Kingdom"])
    assert table["dataset"].to_list() == ["zooscan", "nosuch", "zooscan", "nosuch"]
    assert table["rank"].to_list() == ["Phylum", "Phylum", "Kingdom", "Kingdom"]
    # plantae is zooscan's alone because whoi, which is not reported, does not have it; animalia is not, because it does.
    zooscan = cell(table, "zooscan", "Kingdom")
    assert (zooscan["unique_classes"], zooscan["global_classes"]) == (1, 3)
    absent = cell(table, "nosuch", "Kingdom")
    assert (absent["samples"], absent["classes"], absent["novelty"], absent["coverage"]) == (0, 0, 0.0, 0.0)


def test_a_rank_a_class_key_or_a_metric_that_does_not_exist_is_named_in_the_error(by_hand):
    with pytest.raises(ValueError, match="Unknown rank 'Tribe'"):
        diversity.rank_class_counts(by_hand, "Tribe")
    with pytest.raises(ValueError, match="Unknown class_key 'name'"):
        diversity.diversity_long(by_hand, class_key="name")
    with pytest.raises(ValueError, match="Unknown metric 'richness'"):
        diversity.metric_table(diversity.diversity_long(by_hand), "richness")


def test_one_metric_as_a_table_of_datasets_by_ranks(by_hand):
    table = diversity.diversity_long(by_hand, datasets=["zooscan", "whoi"])
    wide = diversity.metric_table(table, "coverage")
    assert wide.columns == ["dataset", *RANKS]
    assert wide["dataset"].to_list() == ["zooscan", "whoi"]  # the order of the long table, not the alphabet
    assert wide.row(1) == ("whoi", 1.0, pytest.approx(40 / 60), 0.0, 0.0, 0.0, 0.0, 0.0)
    assert diversity.metric_table(table, "coverage", ranks=["Phylum"]).columns == ["dataset", "Phylum"]


def test_a_table_with_nothing_to_report_has_the_columns_of_any_other_and_no_row(by_hand, published, tmp_path):
    """Without a row to infer them from, the columns and their types still have to be there.

    A table of counts without plankton (the 250 labels of the published composite that are not)
    used to give a frame without any column, which the pivot of ``metric_table`` and
    ``write_tables`` then could not take.
    """
    expected = diversity.diversity_long(by_hand).schema
    assert list(expected.values()) == [pl.String, pl.String, *[pl.Int64] * 5, *[pl.Float64] * 4]
    not_plankton = published.filter(~pl.col("plankton"))
    assert not_plankton.height == 250
    empty = diversity.diversity_long(not_plankton)
    assert empty.shape == (0, 11)
    assert empty.schema == expected
    # No rank asked for, or no dataset: the same empty table.
    assert diversity.diversity_long(by_hand, ranks=()).schema == expected
    assert diversity.diversity_long(by_hand, ranks=()).height == 0
    assert diversity.diversity_long(by_hand, datasets=()).schema == expected

    assert diversity.metric_table(empty, "coverage").shape == (0, 1)
    assert diversity.metric_table(empty, "coverage").columns == ["dataset"]
    written = diversity.write_tables(empty, tmp_path)
    assert [path.name for path in written] == ["diversity_long.csv", *(f"{metric}.csv" for metric in diversity.METRICS)]
    assert (tmp_path / "diversity_long.csv").read_text(encoding="utf-8").strip() == ",".join(expected)
    assert pl.read_csv(tmp_path / "novelty.csv").shape == (0, 1)


# ----------------------------------------------------------------------------------------
# The published composite
# ----------------------------------------------------------------------------------------


def test_the_table_of_the_paper_is_the_fifteen_sources_in_the_order_of_figure_2(published, long):
    assert long.height == 15 * 7
    assert long["dataset"].unique(maintain_order=True).to_list() == list(SOURCE_KEYS)
    assert long["rank"].to_list()[:15] == ["Kingdom"] * 15
    # A source added to the registry since the paper must not change a novelty score of the fifteen.
    fungi = class_counts([("newsource", "yeast", ("fungi", "ascomycota"), True, 12)]).select(
        [*published.columns[:1], "original_label", *RANKS, "plankton", "n"]
    )
    wider = pl.concat([published.select(fungi.columns), fungi])
    assert diversity.paper_diversity(wider).equals(long)
    assert cell(diversity.diversity_long(wider, datasets=SOURCE_KEYS), "whoi", "Kingdom")["global_classes"] == 6
    assert cell(long, "whoi", "Kingdom")["global_classes"] == 5


def test_the_metrics_of_the_published_composite_against_a_second_computation(published, long):
    """Every one of the 4 x 105 values, computed again here without polars and without the module."""
    rows = [row for row in published.iter_rows(named=True) if row["plankton"] and row["Kingdom"] is not None]
    samples = Counter()
    for row in rows:
        samples[row["dataset"]] += row["n"]
    assert sum(samples.values()) == 3_748_889  # of the 3,749,405 plankton images, those that have a lineage

    for rank in RANKS:
        sizes: dict[str, Counter] = {key: Counter() for key in SOURCE_KEYS}
        owners: dict[str, set] = {}
        for row in rows:
            if row[rank] is not None:
                sizes[row["dataset"]][row[rank]] += row["n"]
                owners.setdefault(row[rank], set()).add(row["dataset"])
        for key in SOURCE_KEYS:
            measured = cell(long, key, rank)
            at_rank = sum(sizes[key].values())
            index = -sum(n / at_rank * math.log(n / at_rank) for n in sizes[key].values()) if len(sizes[key]) > 1 else 0.0
            only_here = sum(1 for taxon in sizes[key] if owners[taxon] == {key})
            assert measured["samples"] == samples[key]
            assert measured["samples_at_rank"] == at_rank
            assert measured["classes"] == len(sizes[key])
            assert measured["global_classes"] == len(owners)
            assert measured["shannon_diversity"] == pytest.approx(index, abs=1e-9), (key, rank)
            evenness = index / math.log(len(sizes[key])) if len(sizes[key]) > 1 else 0.0
            assert measured["shannon_evenness"] == pytest.approx(evenness, abs=1e-9), (key, rank)
            assert measured["novelty"] == pytest.approx(only_here / len(owners), abs=1e-12), (key, rank)
            assert measured["coverage"] == pytest.approx(at_rank / samples[key], abs=1e-12), (key, rank)


def test_the_cells_the_definitions_were_settled_on(long):
    # Every source has a coverage of 1 at Kingdom, as in the paper's figure.
    assert long.filter(pl.col("rank") == "Kingdom")["coverage"].to_list() == [1.0] * 15
    # The largest Shannon index is PlanktoScope's at Genus, where the paper's colour bar ends (3.449).
    top = long.sort("shannon_diversity", descending=True).row(0, named=True)
    assert (top["dataset"], top["rank"]) == ("planktoscope", "Genus")
    assert top["shannon_diversity"] == pytest.approx(reference.FIGURE_2_UPPER["shannon_diversity"], abs=1e-3)
    # The largest novelty is MedPlanktonSet's at Species: 58 of the 190 species names are its alone (59 of 192 in the paper).
    top = long.sort("novelty", descending=True).row(0, named=True)
    assert (top["dataset"], top["rank"], top["unique_classes"], top["global_classes"]) == ("medplanktonset", "Species", 58, 190)
    # One class, or none: an evenness of 0.
    assert cell(long, "sykezooscan2024", "Kingdom")["classes"] == 1
    assert cell(long, "sykezooscan2024", "Kingdom")["shannon_evenness"] == 0.0
    for key in ("jedioceans", "zoocamnet"):
        assert cell(long, key, "Species")["classes"] == 1 and cell(long, key, "Species")["shannon_evenness"] == 0.0
    assert cell(long, "isiisnet", "Species")["classes"] == 0 and cell(long, "isiisnet", "Species")["coverage"] == 0.0
    # The five kingdoms are nobody's alone.
    assert long.filter(pl.col("rank") == "Kingdom")["novelty"].to_list() == [0.0] * 15


def test_seven_epithets_belong_to_species_of_more_than_one_genus(published):
    """Why there are 190 species values and 198 species, as the module's docstring says."""
    plankton = [row for row in published.iter_rows(named=True) if row["plankton"] and row["Species"] is not None]
    genera: dict[str, set] = {}
    for row in plankton:
        genera.setdefault(row["Species"], set()).add(row["Genus"])
    shared = {epithet: len(names) for epithet, names in genera.items() if len(names) > 1}
    assert shared == {"fusus": 3, "caudatum": 2, "closterium": 2, "cornuta": 2, "mobiliensis": 2, "socialis": 2, "variabile": 2}
    assert len(genera) == 190
    assert len({(row["Genus"], row["Species"]) for row in plankton}) == 198 == 190 + sum(count - 1 for count in shared.values())
    # Counted by lineage, the novelty panel would end at 65 of 198 and not at 58 of 190.
    by_lineage = cell(diversity.paper_diversity(published, class_key="lineage"), "medplanktonset", "Species")
    assert (by_lineage["unique_classes"], by_lineage["global_classes"]) == (65, 198)


# ----------------------------------------------------------------------------------------
# Agreement with the paper's figure
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "upper", "entry"),
    [
        (0.0, 1.0, 0),
        (0.5, 1.0, 128),
        (1.0, 1.0, 255),  # the top of the bar is in the last entry, not in a 257th
        (255 / 256, 1.0, 255),
        (255 / 256 - 1e-9, 1.0, 254),
        (1 / 256, 1.0, 1),
        (2.0, 1.0, 255),
        (-0.1, 1.0, 0),
        (1.7, 3.4, 128),
        (0.3, 0.0, 0),  # a panel whose values are all 0 has no bar to speak of
    ],
)
def test_the_entry_of_the_colour_table_a_value_gets(value, upper, entry):
    assert colour_bin(value, upper) == entry


def test_the_agreement_with_the_paper_figure_is_what_an_independent_audit_counted(long):
    """Counted by colour, which is all a raster holds.

    Counted by entry of the colour table the evenness panel would have 89 cells and not 91: two
    of its values are one entry above the one the paper's cell was read as, and have its colour.
    """
    agreement = diversity.figure2_agreement(long)
    assert agreement.height == 4 * 105
    summary = {row["metric"]: row for row in diversity.agreement_summary(agreement).iter_rows(named=True)}
    assert list(summary) == list(diversity.METRICS)
    assert {metric: row["cells"] for metric, row in summary.items()} == dict.fromkeys(diversity.METRICS, 105)
    assert [summary[metric]["same_bin"] for metric in diversity.METRICS] == [93, 91, 73, 95]
    assert [summary[metric]["within_one_bin"] for metric in diversity.METRICS] == [98, 96, 94, 98]
    assert [summary[metric]["largest_gap_bins"] for metric in diversity.METRICS] == [9, 13, 13, 6]
    assert summary["novelty"]["largest_gap_share_of_bar"] == pytest.approx(13 / 256)
    by_entry = agreement.filter(pl.col("metric") == "shannon_evenness").filter(pl.col("bin") == pl.col("paper_bin"))
    assert by_entry.height == 89


def test_the_species_names_of_the_published_figure_3_account_for_the_201_species_and_for_figure_2(published, long):
    """What "an earlier state of the taxonomy" was, at the rank of species.

    The Species column of the paper's Figure 3 has "karenia spp" and "pseudo-nitzschia chain",
    for labels the published table gives no species, and both "ceratium gravidum" and "tripos
    gravidum", for two labels of PlanktoScope the published table calls *Tripos gravidus*.
    """
    in_the_figure = {
        "Karenia_spp": ("karenia", "spp"),
        "Pseudo-Nitzschia chain": ("pseudo-nitzschia", "chain"),
        "Neoceratium gravidum": ("ceratium", "gravidum"),
        "Neoceratium praeolongum": ("tripos", "gravidum"),
    }
    changed = published.filter(pl.col("original_label").is_in(list(in_the_figure)))
    assert sorted(changed.select("dataset", "original_label", "Genus", "Species").rows()) == [
        ("flowcamnet", "Pseudo-Nitzschia chain", "pseudo-nitzschia", None),
        ("medplanktonset", "Karenia_spp", "karenia", None),
        ("planktoscope", "Neoceratium gravidum", "tripos", "gravidus"),
        ("planktoscope", "Neoceratium praeolongum", "tripos", "gravidus"),
        ("planktoscope", "Pseudo-Nitzschia chain", "pseudo-nitzschia", None),
    ]
    earlier = published.with_columns(
        pl.col("original_label")
        .replace_strict({label: names[position] for label, names in in_the_figure.items()}, default=pl.col(rank))
        .alias(rank)
        for position, rank in enumerate(("Genus", "Species"))
    )

    def species(counts: pl.DataFrame) -> tuple[int, int]:
        named = counts.filter(pl.col("plankton") & pl.col("Species").is_not_null())
        return named.select(RANKS).unique().height, named["Species"].n_unique()

    # The 201 species of section 2.1, and the 192 values the end of the novelty colour bar implies: 0.307 is 59 of 192.
    assert (species(published), species(earlier)) == ((198, 190), (201, 192))
    assert reference.HEADLINE["species_level_classes"] == 201
    earlier_long = diversity.paper_diversity(earlier)
    assert cell(earlier_long, "medplanktonset", "Species")["novelty"] == reference.FIGURE_2_UPPER["novelty"] == 59 / 192

    def species_cells(table: pl.DataFrame) -> tuple[int, int]:
        steps = diversity.figure2_agreement(table).filter(pl.col("rank") == "Species")["steps"]
        assert len(steps) == 4 * 15
        return int((steps == 0).sum()), int((steps.abs() <= 1).sum())

    assert species_cells(long) == (45, 56)
    assert species_cells(earlier_long) == (56, 60)


def test_the_agreement_counted_again_from_the_four_tables(long):
    """The same score without the module's comparison or its list of shared colours.

    The four tables are binned with numpy and the colours are matplotlib's own: the 256 entries
    of viridis as a raster holds them, in 8 bits. A value agrees with the paper when its entry
    has the colour of the paper's cell; otherwise it is as many steps away as there are entries
    to the nearest one of that colour.
    """
    colours = matplotlib.colormaps["viridis"](np.arange(256), bytes=True)
    agreement = diversity.figure2_agreement(long)
    for metric in diversity.METRICS:
        values = diversity.metric_table(long, metric).select(RANKS).to_numpy()
        upper = reference.FIGURE_2_UPPER[metric]
        bins = np.clip(np.floor(values / upper * 256), 0, 255).astype(int).ravel()
        paper = np.array(reference.FIGURE_2_BINS[metric]).ravel()
        measured = agreement.filter(pl.col("metric") == metric)
        assert measured["bin"].to_list() == bins.tolist()
        assert measured["paper_bin"].to_list() == paper.tolist()
        same_colour = (colours[bins] == colours[paper]).all(axis=1)
        assert (measured["steps"] == 0).to_list() == same_colour.tolist()
        steps, low, high = [], [], []
        for entry, paper_entry in zip(bins.tolist(), paper.tolist(), strict=True):
            of_the_colour = np.flatnonzero((colours == colours[paper_entry]).all(axis=1))
            first, last = int(of_the_colour.min()), int(of_the_colour.max())
            steps.append(entry - last if entry > last else min(0, entry - first))
            low.append(first * upper / 256)
            high.append((last + 1) * upper / 256)
        assert measured["steps"].to_list() == steps
        # The interval of values the paper's colour stands for.
        assert measured["paper_low"].to_list() == pytest.approx(low, abs=1e-12)
        assert measured["paper_high"].to_list() == pytest.approx(high, abs=1e-12)


def test_a_cell_of_the_figure_is_one_entry_of_the_colour_table_or_the_two_that_share_its_colour():
    # JediOceans at Species in the coverage panel: entry 5 of a bar that ends at 1.
    assert diversity.figure2_cell("coverage", "jedioceans", "Species") == (5, 5, 5 / 256, 6 / 256)
    # ISIISNet at Phylum in the Shannon panel has the colour of entries 104 and 105, on a bar that ends at 3.449.
    upper = reference.FIGURE_2_UPPER["shannon_diversity"]
    first, last, low, high = diversity.figure2_cell("shannon_diversity", "isiisnet", "Phylum")
    assert (first, last) == (104, 105)
    assert (low, high) == pytest.approx((104 * upper / 256, 106 * upper / 256), abs=1e-12)
    assert high - low == pytest.approx(2 * upper / 256)
    # The top entry: its interval ends where the bar does.
    top = diversity.figure2_cell("novelty", "medplanktonset", "Species")
    assert top == (255, 255, pytest.approx(255 * 59 / 192 / 256), 59 / 192)
    with pytest.raises(ValueError, match="Unknown metric 'richness'"):
        diversity.figure2_cell("richness", "whoi", "Kingdom")
    with pytest.raises(ValueError, match="Figure 2 has no cell for 'frepj' at 'Kingdom'"):
        diversity.figure2_cell("coverage", "frepj", "Kingdom")
    with pytest.raises(ValueError, match="Figure 2 has no cell for 'whoi' at 'Tribe'"):
        diversity.figure2_cell("coverage", "whoi", "Tribe")


def test_six_cells_of_the_figure_stand_for_two_entries_and_two_values_fall_in_the_upper_one(long):
    """The cells whose colour two entries of the 8-bit table share, and the two the old count by entry got wrong."""
    agreement = diversity.figure2_agreement(long)
    wide = agreement.filter(
        (pl.col("paper_high") - pl.col("paper_low")) > 1.5 * pl.col("metric").replace_strict(reference.FIGURE_2_UPPER) / 256
    )
    assert wide.select("metric", "dataset", "rank", "paper_bin").rows() == [
        ("shannon_diversity", "isiisnet", "Phylum", 104),
        ("shannon_diversity", "flowcamnet", "Species", 137),
        ("shannon_evenness", "global_uvp5", "Species", 137),
        ("shannon_evenness", "zooscan", "Phylum", 137),
        ("shannon_evenness", "uvp6net", "Phylum", 137),
        ("shannon_evenness", "flowcamnet", "Class", 137),
    ]
    # Every other cell stands for one entry: 1/256 of its bar.
    assert agreement.height - wide.height == 414
    for dataset, rank in (("global_uvp5", "Species"), ("uvp6net", "Phylum")):
        row = agreement.filter(
            (pl.col("metric") == "shannon_evenness") & (pl.col("dataset") == dataset) & (pl.col("rank") == rank)
        ).row(0, named=True)
        assert (row["bin"], row["paper_bin"], row["steps"]) == (138, 137, 0)
        assert (row["paper_low"], row["paper_high"]) == (137 / 256, 139 / 256)
        assert row["paper_low"] <= row["value"] < row["paper_high"]


def test_a_value_outside_the_colour_of_the_paper_is_counted_from_the_nearer_entry_of_that_colour(long):
    def steps(dataset: str, rank: str, entries: list[int]) -> list[int]:
        """The steps of ``dataset`` at ``rank`` in the evenness panel, were its value in each of ``entries``."""
        here = (pl.col("dataset") == dataset) & (pl.col("rank") == rank)
        found = []
        for entry in entries:
            moved = long.with_columns(
                pl.when(here).then((entry + 0.5) / 256).otherwise(pl.col("shannon_evenness")).alias("shannon_evenness")
            )
            agreement = diversity.figure2_agreement(moved)
            found += agreement.filter(here & (pl.col("metric") == "shannon_evenness"))["steps"].to_list()
        return found

    # FlowCAMNet at Class is the colour of entries 137 and 138 in the paper: no step in either, and one from the nearer.
    assert steps("flowcamnet", "Class", [135, 136, 137, 138, 139, 140]) == [-2, -1, 0, 0, 1, 2]
    # ZooScanNet at Kingdom is entry 97, a colour of its own.
    assert steps("zooscan", "Kingdom", [95, 96, 97, 98, 99]) == [-2, -1, 0, 1, 2]


def test_a_table_that_is_not_the_papers_cannot_be_scored_against_its_figure(long, by_hand):
    with pytest.raises(ValueError, match=r"No value for global_uvp5 at Kingdom: give the table of paper_diversity\(\)"):
        diversity.figure2_agreement(diversity.diversity_long(by_hand))
    with pytest.raises(ValueError, match="No value for lensless at Species"):
        diversity.figure2_agreement(long.filter(~((pl.col("dataset") == "lensless") & (pl.col("rank") == "Species"))))


# ----------------------------------------------------------------------------------------
# The files
# ----------------------------------------------------------------------------------------


def test_the_tables_of_the_paper_are_written_with_their_agreement(long, tmp_path):
    out = tmp_path / "not" / "there" / "yet"
    written = diversity.write_tables(long, out)
    assert [path.name for path in written] == [
        "diversity_long.csv",
        "shannon_diversity.csv",
        "shannon_evenness.csv",
        "novelty.csv",
        "coverage.csv",
        "figure2_agreement.csv",
        "figure2_agreement_summary.csv",
    ]
    assert {path.name for path in out.iterdir()} == {path.name for path in written}
    read = pl.read_csv(out / "diversity_long.csv")
    assert read.columns == long.columns and read.height == 105
    assert read["shannon_diversity"].to_list() == pytest.approx(long["shannon_diversity"].to_list(), abs=5e-7)
    coverage = pl.read_csv(out / "coverage.csv")
    assert coverage.columns == ["dataset", *RANKS] and coverage["dataset"].to_list() == list(SOURCE_KEYS)
    assert coverage["Kingdom"].to_list() == [1.0] * 15
    summary = pl.read_csv(out / "figure2_agreement_summary.csv")
    assert summary["metric"].to_list() == list(diversity.METRICS)
    assert summary["same_bin"].to_list() == [93, 91, 73, 95]


def test_a_table_of_other_datasets_is_written_without_an_agreement(by_hand, tmp_path):
    written = diversity.write_tables(diversity.diversity_long(by_hand), tmp_path)
    assert [path.name for path in written] == ["diversity_long.csv", *(f"{metric}.csv" for metric in diversity.METRICS)]
    assert pl.read_csv(tmp_path / "novelty.csv").row(0) == (
        "whoi",
        pytest.approx(1 / 3, abs=5e-7),
        pytest.approx(1 / 3, abs=5e-7),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


# ----------------------------------------------------------------------------------------
# Figure 2
# ----------------------------------------------------------------------------------------


@pytest.fixture
def another_backend():
    """A backend that is not Agg for the length of a test, to see that saving a figure does not change it."""
    previous = matplotlib.get_backend()
    matplotlib.use("svg")
    yield "svg"
    matplotlib.use(previous)


def test_figure_2_is_four_panels_with_a_colour_bar_as_tall_as_each(long, tmp_path):
    figure = diversity.plot_figure2(long, tmp_path / "figure2.png", dpi=50)
    assert figure.get_size_inches().tolist() == pytest.approx([9.6, 2.6 + 0.42 * 15])
    assert Image.open(tmp_path / "figure2.png").size == (480, 445)
    panels = figure.axes
    assert [panel.get_title() for panel in panels] == [title for _, title, _ in diversity.FIGURE_PANELS]
    assert [panel.get_title() for panel in panels] == [
        "Shannon Diversity ($H'$)",
        "Shannon Evenness ($E_H$)",
        "Novelty Score ($N$)",
        "Taxonomic Coverage ($C$)",
    ]
    figure.draw_without_rendering()
    for panel in panels:
        assert [label.get_text() for label in panel.get_yticklabels()] == [SOURCE_BY_KEY[key].short_name for key in SOURCE_KEYS]
        assert [label.get_text() for label in panel.get_xticklabels()] == list(RANKS)
        (bar,) = panel.child_axes
        box, bar_box = panel.get_window_extent(), bar.get_window_extent()
        assert (bar_box.y0, bar_box.height) == pytest.approx((box.y0, box.height))
        # A sixteenth of the panel's width, as far from it.
        assert bar_box.width == pytest.approx(box.width / 16)
        assert bar_box.x0 - box.x1 == pytest.approx(box.width / 16)


def test_the_colour_bars_of_figure_2_end_at_one_or_at_the_largest_value_of_the_panel(long, tmp_path):
    figure = diversity.plot_figure2(long, tmp_path / "figure2.png", dpi=30)
    limits = {panel.get_title(): panel.images[0].get_clim() for panel in figure.axes}
    assert limits["Shannon Diversity ($H'$)"] == (0.0, pytest.approx(float(long["shannon_diversity"].max())))
    assert limits["Shannon Evenness ($E_H$)"] == (0.0, 1.0)
    assert limits["Novelty Score ($N$)"] == (0.0, pytest.approx(58 / 190))
    assert limits["Taxonomic Coverage ($C$)"] == (0.0, 1.0)
    for panel in figure.axes:
        image = panel.images[0]
        assert image.get_cmap().name == "viridis"
        assert image.get_array().shape == (15, 7)
    coverage = figure.axes[3].images[0].get_array()
    assert coverage[:, 0].tolist() == [1.0] * 15  # datasets down, ranks across: the Kingdom column


def test_saving_figure_2_leaves_the_session_alone(long, tmp_path, another_backend):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    figure = diversity.plot_figure2(long, tmp_path / "deep" / "figure2.png", dpi=30)
    assert (tmp_path / "deep" / "figure2.png").stat().st_size > 0
    assert matplotlib.get_backend() == another_backend
    assert plt.get_fignums() == before
    assert not hasattr(figure, "number")  # not a figure of pyplot


def test_a_figure_that_is_not_saved_is_one_of_pyplot(by_hand):
    import matplotlib.pyplot as plt

    figure = diversity.plot_figure2(diversity.diversity_long(by_hand))
    try:
        assert figure.number in plt.get_fignums()
        assert figure.get_size_inches().tolist() == pytest.approx([9.6, 2.6 + 0.42 * 2])
        # A dataset that is not in the registry keeps its key as its name.
        other = diversity.plot_figure2(diversity.diversity_long(class_counts([("mine", "a", ("animalia",), True, 3)])))
        assert [label.get_text() for label in other.axes[0].get_yticklabels()] == ["mine"]
        plt.close(other)
    finally:
        plt.close(figure)


def test_figure_2_is_drawn_in_the_default_font_whatever_the_local_settings(by_hand, tmp_path):
    """The paper's figure is in DejaVu Sans; a matplotlibrc that names another family must not change the file."""
    with matplotlib.rc_context({"font.family": "serif"}):
        diversity.plot_figure2(diversity.diversity_long(by_hand), tmp_path / "figure2.pdf")
    data = (tmp_path / "figure2.pdf").read_bytes()
    assert b"DejaVuSans" in data
    assert b"DejaVuSerif" not in data


@pytest.mark.parametrize("suffix", [".png", ".pdf", ".svg"])
def test_figure_2_drawn_again_is_the_same_file(by_hand, tmp_path, monkeypatch, suffix):
    """A rerun gives the file again, byte for byte, in the three formats, whenever it is made.

    matplotlib reads the time it writes into a PDF or an SVG from SOURCE_DATE_EPOCH where it is
    set: two values stand for two runs at two different times. Under a local matplotlibrc the
    second time, which must not show either.
    """
    table = diversity.diversity_long(by_hand)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
    diversity.plot_figure2(table, tmp_path / "first" / f"figure2{suffix}", dpi=40)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    with matplotlib.rc_context({"font.family": "serif", "svg.hashsalt": "local", "savefig.facecolor": "black"}):
        diversity.plot_figure2(table, tmp_path / "second" / f"figure2{suffix}", dpi=40)
    first = (tmp_path / "first" / f"figure2{suffix}").read_bytes()
    assert len(first) > 1000
    assert first == (tmp_path / "second" / f"figure2{suffix}").read_bytes()


def test_figure_2_of_a_table_without_rows_is_refused_and_the_error_says_why(long, by_hand, tmp_path):
    """There is no panel to draw; the largest value of nothing used to end in an error of numpy's."""
    empty = long.clear()
    assert empty.columns == long.columns and empty.height == 0
    for table in (empty, diversity.diversity_long(by_hand, ranks=())):
        with pytest.raises(ValueError, match=r"this table has 0 datasets and 0 of the ranks .* there is nothing to draw"):
            diversity.plot_figure2(table, tmp_path / "figure2.png")
    # Rows of ranks the figure has no column for are no better.
    other_ranks = diversity.diversity_long(by_hand).with_columns(pl.lit("Tribe").alias("rank"))
    with pytest.raises(ValueError, match="this table has 2 datasets and 0 of the ranks"):
        diversity.plot_figure2(other_ranks, tmp_path / "figure2.png")
    assert not (tmp_path / "figure2.png").exists()


def test_the_functions_the_command_line_calls_keep_their_parameters():
    def parameters(function):
        return {name: parameter.kind for name, parameter in inspect.signature(function).parameters.items()}

    positional, keyword = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    assert parameters(diversity.diversity_long) == {
        "counts": positional,
        "datasets": keyword,
        "ranks": keyword,
        "plankton_only": keyword,
        "class_key": keyword,
    }
    assert parameters(diversity.paper_diversity) == {"counts": positional, "plankton_only": keyword, "class_key": keyword}
    assert parameters(diversity.figure2_agreement) == {"long": positional}
    assert parameters(diversity.agreement_summary) == {"agreement": positional}
    assert parameters(diversity.write_tables) == {"long": positional, "out_dir": positional}
    assert parameters(diversity.plot_figure2) == {"long": positional, "path": positional, "dpi": keyword}
    assert inspect.signature(diversity.plot_figure2).parameters["path"].default is None
