"""
(c) Inria

Tests of planktonzilla.paper.reference: the values the paper prints, kept as data.

A test cannot open the paper, so none of these checks that a value is the paper's. What they
check is that the tables are complete and keyed like the registry of sources and of models, and
that the facts the other modules and the reproduction guide cite from this module follow from
the values recorded here: the Images column of Table 1 adds up to 17.24 M where the text says
17.4 M, the dataset card names thirteen imaging systems where Table 1 has twelve instruments,
and the cells of Figure 2 that the definitions of the diversity metrics were settled on.
"""

from __future__ import annotations

import re
from decimal import Decimal
from urllib.parse import urlsplit

import numpy as np
import pytest

from planktonzilla.paper import constants, reference
from planktonzilla.paper.constants import RANKS, SOURCE_BY_KEY, SOURCE_KEYS, SOURCES

METRICS = ("shannon_diversity", "shannon_evenness", "novelty", "coverage")


def stands_for(printed: str) -> int:
    """The number a printed count stands for, read without the package: ``7.41M`` -> 7,410,000."""
    value = Decimal(printed[:-1]) * {"K": 1_000, "M": 1_000_000}[printed[-1]]
    assert value == value.to_integral_value(), printed
    return int(value)


# ----------------------------------------------------------------------------------------
# Table 1 and Table 8
# ----------------------------------------------------------------------------------------


def test_table_1_has_the_fifteen_sources_in_the_order_of_the_registry():
    assert list(reference.TABLE_1) == list(SOURCE_KEYS)
    assert len(reference.TABLE_1) == 15


def test_every_row_of_table_1_is_a_printed_count_a_number_of_classes_and_a_licence():
    for key, (samples, classes, licence) in reference.TABLE_1.items():
        assert re.fullmatch(r"\d{1,3}(\.\d{1,2})?[KM]", samples), (key, samples)
        assert isinstance(classes, int) and classes > 0, key
        assert licence in {"CC-BY-NC-4.0", "CC-BY-4.0", "CC-BY-SA-4.0", "MIT"}, (key, licence)


def test_table_1_is_ordered_by_size_as_printed():
    sizes = [stands_for(samples) for samples, _, _ in reference.TABLE_1.values()]
    assert sizes == sorted(sizes, reverse=True)


def test_the_printed_images_column_adds_up_to_17_24_million_and_not_to_the_17_4_million_of_the_text():
    millions = ["7.41M", "3.56M", "1.92M", "1.45M", "1.29M"]
    thousands = ["634K", "408K", "180K", "141K", "77.3K", "63.1K", "60.7K", "22.8K", "17.9K", "6.4K"]
    assert [samples for samples, _, _ in reference.TABLE_1.values()] == millions + thousands
    # 15.63 M in the five rows printed in millions, 1,611.2 K in the ten others.
    assert sum(stands_for(samples) for samples, _, _ in reference.TABLE_1.values()) == 15_630_000 + 1_611_200 == 17_241_200
    assert reference.HEADLINE["images"] == "17.4M"


def test_table_8_has_one_https_address_per_source():
    assert list(reference.TABLE_8_URLS) == list(reference.TABLE_1)
    assert len(set(reference.TABLE_8_URLS.values())) == 15
    for key, url in reference.TABLE_8_URLS.items():
        parts = urlsplit(url)
        assert parts.scheme == "https" and parts.netloc and url == url.strip(), (key, url)


def test_the_addresses_of_table_8_are_on_the_host_its_source_column_names():
    """Two sources have the same host in the registry exactly when their addresses share a domain.

    The registry's ``host`` is the text of the column "Source" of Table 8 and the address is
    the link behind it, recorded in two files: an address given to the wrong row breaks this.
    """
    domain = {key: urlsplit(url).netloc for key, url in reference.TABLE_8_URLS.items()}
    by_host: dict[str, set[str]] = {}
    by_domain: dict[str, set[str]] = {}
    for source in SOURCES:
        by_host.setdefault(source.host, set()).add(source.key)
        by_domain.setdefault(domain[source.key], set()).add(source.key)
    assert sorted(map(sorted, by_host.values())) == sorted(map(sorted, by_domain.values()))
    # The seven sources of the SEANOE archive are the largest group.
    assert len(by_domain["www.seanoe.org"]) == 7
    assert {SOURCE_BY_KEY[key].host for key in by_domain["www.seanoe.org"]} == {"SEANOE"}


def test_the_composite_is_released_under_the_licence_most_rows_of_table_8_print():
    licences = [licence for _, _, licence in reference.TABLE_1.values()]
    assert reference.AGGREGATE_LICENSE == "CC-BY-NC-4.0"
    assert licences.count(reference.AGGREGATE_LICENSE) == 11


def test_the_dataset_card_declares_no_licence_of_its_own_for_the_composite_where_appendix_d_names_one():
    """The two declarations that the list of differences lays side by side.

    ``other`` is the value the Hub has for a licence that is none of its list: the card gives
    the aggregate no single licence, which is what the row says against the CC-BY-NC-4.0 of
    Appendix D.
    """
    assert reference.HUB_CARD_LICENSE == "other"
    assert reference.HUB_CARD_LICENSE.lower() != reference.AGGREGATE_LICENSE.lower()


# ----------------------------------------------------------------------------------------
# The counts of the text
# ----------------------------------------------------------------------------------------


def test_the_dataset_card_names_thirteen_imaging_systems_and_table_1_twelve_instruments():
    assert list(reference.HUB_CARD_IMAGING_SYSTEMS) == list(SOURCE_KEYS)
    card = set(reference.HUB_CARD_IMAGING_SYSTEMS.values())
    instruments = {source.instrument for source in SOURCES}
    assert len(card) == 13 == reference.HEADLINE["imaging_systems"]
    assert len(instruments) == 12
    # The card and Table 1 pool the sources differently: IFCB is three sources in Table 1 (WHOI-plankton among
    # them) and two on the card, which calls WHOI-plankton "Microscopy".
    by_instrument = [key for key in SOURCE_KEYS if SOURCE_BY_KEY[key].instrument == "IFCB"]
    by_card = [key for key, system in reference.HUB_CARD_IMAGING_SYSTEMS.items() if system == "IFCB"]
    assert by_instrument == ["whoi", "medplanktonset", "syke_ifcb_2022"]
    assert by_card == ["medplanktonset", "syke_ifcb_2022"]


def test_the_headline_and_the_taxa_per_rank_say_the_same_where_the_paper_says_a_thing_twice():
    assert tuple(reference.TAXA_PER_RANK) == RANKS
    assert tuple(reference.TAXA_PER_RANK.values()) == (5, 29, 62, 155, 242, 289, 201)
    assert reference.HEADLINE["species_level_classes"] == reference.TAXA_PER_RANK["Species"]
    assert reference.HEADLINE["source_datasets"] == len(reference.TABLE_1)
    # The two counts of plankton classes that the paper gives are both kept.
    assert (reference.HEADLINE["plankton_classes"], reference.HEADLINE["plankton_classes_in_contributions"]) == (602, 604)


def test_the_text_gives_five_sources_no_species_coverage_and_figure_2_shows_some_for_two_of_them():
    """Section 2.2 against the paper's own figure, both as recorded here.

    "ISIISNet, Jedi System/Oceans_CPICS, SYKE ZooScan2024, PlanktonSet 1.0 and ZooCAMNet ...
    their taxonomic coverage, which is zero at the species rank": in the coverage panel of
    Figure 2 the cells of JEDI and ZooCAMNet at Species are not the lowest entry of the colour
    bar, and their novelty there is not zero either, which takes a species of their own.
    """
    five = ("isiisnet", "jedioceans", "sykezooscan2024", "planktonset1.0", "zoocamnet")
    assert reference.ZERO_SPECIES_COVERAGE == five
    assert set(five) <= set(SOURCE_KEYS)
    assert [cell("coverage", key, "Species") for key in five] == [0, 5, 0, 0, 1]
    assert [cell("novelty", key, "Species") for key in five] == [0, 4, 0, 0, 4]
    # "Little to no species-level diversity" does hold in the figure: none of the five has more than one species.
    assert {cell("shannon_diversity", key, "Species") for key in five} == {0}


def test_the_text_names_six_variables_and_salinity_is_the_one_table_4_does_not_have():
    assert len(reference.GEO_ENVIRONMENTAL_VARIABLES) == 6
    assert "salinity" in reference.GEO_ENVIRONMENTAL_VARIABLES
    assert "humidity" not in reference.GEO_ENVIRONMENTAL_VARIABLES
    assert set(reference.TABLE_4_EXAMPLES) == {"dataset", "root_class", "qualifier"}
    # The examples are the paper's spellings, kept as printed: neither is a value of the published dataset.
    assert "whoi-plankton" in reference.TABLE_4_EXAMPLES["dataset"]
    assert "artifact" in reference.TABLE_4_EXAMPLES["root_class"]


def test_the_unseen_classes_are_a_part_of_the_hold_out_set():
    assert reference.EXPERIMENT["unseen_classes"] == 220
    assert 0 < reference.EXPERIMENT["unseen_samples"] < reference.EXPERIMENT["holdout_samples"]


# ----------------------------------------------------------------------------------------
# Figure 2
# ----------------------------------------------------------------------------------------


def test_figure_2_is_four_panels_of_fifteen_sources_by_seven_ranks():
    assert tuple(reference.FIGURE_2_BINS) == METRICS
    assert tuple(reference.FIGURE_2_UPPER) == METRICS
    for metric, rows in reference.FIGURE_2_BINS.items():
        assert len(rows) == len(SOURCE_KEYS), metric
        for row in rows:
            assert len(row) == len(RANKS), metric
            assert all(isinstance(cell, int) and 0 <= cell <= 255 for cell in row), metric


def cell(metric: str, dataset: str, rank: str) -> int:
    return reference.FIGURE_2_BINS[metric][SOURCE_KEYS.index(dataset)][RANKS.index(rank)]


def test_six_cells_of_figure_2_have_a_colour_that_two_entries_share_and_are_recorded_as_the_lower_one():
    """A raster cannot tell the two entries of such a pair apart: the reading keeps the lower, and never the upper."""
    assert reference.FIGURE_2_SHARED_ENTRIES == {104: 105, 137: 138}
    shared = {
        (metric, SOURCE_KEYS[row], RANKS[column]): entry
        for metric, rows in reference.FIGURE_2_BINS.items()
        for row, cells in enumerate(rows)
        for column, entry in enumerate(cells)
        if entry in reference.FIGURE_2_SHARED_ENTRIES or entry in reference.FIGURE_2_SHARED_ENTRIES.values()
    }
    assert shared == {
        ("shannon_diversity", "isiisnet", "Phylum"): 104,
        ("shannon_diversity", "flowcamnet", "Species"): 137,
        ("shannon_evenness", "global_uvp5", "Species"): 137,
        ("shannon_evenness", "zooscan", "Phylum"): 137,
        ("shannon_evenness", "uvp6net", "Phylum"): 137,
        ("shannon_evenness", "flowcamnet", "Class"): 137,
    }
    assert sum(len(row) for rows in reference.FIGURE_2_BINS.values() for row in rows) - len(shared) == 414


def test_the_entries_that_share_a_colour_are_those_of_viridis_as_a_raster_holds_it():
    """The pairs are written down in the package so that scoring needs no matplotlib; here they are derived from it.

    A raster holds a colour in 8 bits a channel. matplotlib gets them from the 256 entries of
    the table by cutting off the fraction, which leaves 254 colours: two pairs of neighbours
    become one colour each.
    """
    matplotlib = pytest.importorskip("matplotlib")
    colours = [tuple(colour) for colour in matplotlib.colormaps["viridis"](np.arange(256), bytes=True).tolist()]
    assert len(set(colours)) == 254
    pairs = {lower: upper for lower in range(256) for upper in range(lower + 1, 256) if colours[lower] == colours[upper]}
    assert pairs == reference.FIGURE_2_SHARED_ENTRIES
    assert colours[104][:3] == colours[105][:3] == (40, 122, 142)
    assert colours[137][:3] == colours[138][:3] == (30, 153, 138)


def test_the_cells_of_figure_2_that_the_definitions_were_settled_on():
    # Every source has a coverage of 1 at Kingdom: the population is the plankton that has a lineage.
    assert {cell("coverage", key, "Kingdom") for key in SOURCE_KEYS} == {255}
    # No kingdom belongs to one source only.
    assert {cell("novelty", key, "Kingdom") for key in SOURCE_KEYS} == {0}
    # One class, or none, is an evenness of 0.
    assert cell("shannon_evenness", "sykezooscan2024", "Kingdom") == 0
    assert cell("shannon_evenness", "jedioceans", "Species") == 0
    assert cell("shannon_evenness", "zoocamnet", "Species") == 0


@pytest.mark.parametrize(
    ("metric", "dataset", "rank", "upper"),
    [("shannon_diversity", "planktoscope", "Genus", 3.44889), ("novelty", "medplanktonset", "Species", 59 / 192)],
)
def test_the_two_open_colour_bars_end_at_the_largest_cell_of_their_panel(metric, dataset, rank, upper):
    bins = reference.FIGURE_2_BINS[metric]
    assert cell(metric, dataset, rank) == 255
    assert sum(row.count(255) for row in bins) == 1
    assert reference.FIGURE_2_UPPER[metric] == pytest.approx(upper, abs=1e-12)


def test_the_two_bars_of_shares_end_at_one():
    assert reference.FIGURE_2_UPPER["shannon_evenness"] == 1.0
    assert reference.FIGURE_2_UPPER["coverage"] == 1.0


# ----------------------------------------------------------------------------------------
# Tables 2, 3 and 7; Tables 5 and 6
# ----------------------------------------------------------------------------------------


def test_the_score_tables_have_seven_values_per_registered_model():
    assert set(reference.TABLES) == {"table2", "table3", "table7"}
    for name, table in reference.TABLES.items():
        assert set(table) <= {"zero_shot", "one_shot", "five_shot", "standard"}, name
        for setting, rows in table.items():
            for model, scores in rows.items():
                assert model in constants.MODEL_BY_KEY, (name, setting, model)
                assert len(scores) == len(RANKS), (name, setting, model)
                assert all(0.0 <= score <= 1.0 for score in scores), (name, setting, model)


def test_table_7_is_table_3_and_not_a_second_copy_of_its_numbers():
    assert reference.TABLE_7 is reference.TABLE_3
    assert reference.TABLES["table7"] is reference.TABLES["table3"]
    assert "standard" in reference.TABLE_2 and "standard" not in reference.TABLE_3


def test_the_two_tables_of_hyperparameters_have_the_same_rows():
    assert set(reference.TABLE_5_CLIP) == set(reference.TABLE_6_SUPERVISED)
    assert reference.TABLE_5_CLIP["batch_size"] == 16_384
    assert reference.TABLE_6_SUPERVISED["batch_size"] == 64
    assert reference.TABLE_5_CLIP["max_epochs"] == 100
    assert reference.TABLE_6_SUPERVISED["max_epochs"] == 20
