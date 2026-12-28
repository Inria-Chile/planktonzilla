"""
(c) Inria

Tests of planktonzilla.paper.taxonomy_tree: the lineages of the plankton as a tree, its layout
and Figure 3.

What a bar weighs, where a lineage stops and in what order taxa come are checked on a table
small enough to work out by hand, layout included. The rules of the layout (one scale, order
kept, bars apart, a column never taller than the figure) are checked as invariants on that
tree, on trees built for the purpose and on the tree of the published composite. The counts of
the published composite and of the paper's taxonomy table are checked against counts made here
in plain Python, with the ``csv`` module for the table. Nothing touches the network.
"""

from __future__ import annotations

import csv
import inspect
import itertools
import math
import re
from collections import Counter

import matplotlib
import numpy as np
import polars as pl
import pytest
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patheffects import withStroke
from PIL import Image

from planktonzilla.paper import dataset_stats, metadata, taxonomy_tree
from planktonzilla.paper.constants import RANKS
from planktonzilla.paper.taxonomy_tree import Node, build_tree, layout, lineage_weights, node_colors

# The ten colours of Plasma10, as bokeh and plotly publish them.
PLASMA10 = ["#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"]
GREY = "#d3d3d3"

ANIMALIA = ("animalia",)
COPEPODA = ("animalia", "arthropoda", "copepoda")
CALANUS_FINMARCHICUS = (*COPEPODA, "calanoida", "calanidae", "calanus", "finmarchicus")
OCHROPHYTA = ("chromista", "ochrophyta")

# (dataset, original label, ranks, proposed label, plankton, images); all are "full_body" unless a test says otherwise
HAND_ROWS = (
    ("whoi", "copepod", COPEPODA, "copepoda", True, 10),
    ("zooscan", "Copepoda", COPEPODA, "copepoda", True, 5),  # the same lineage from another source: a second mapping
    ("whoi", "copepod", COPEPODA, "copepoda", True, 1),  # the same label twice (two qualifiers): one mapping, 11 images
    ("whoi", "diatom", OCHROPHYTA, "ochrophyta", True, 7),
    ("whoi", "animal", ANIMALIA, "animalia", True, 2),
    ("whoi", "gap", ("animalia", None, "ostracoda"), "ostracoda", True, 4),  # no phylum: it stops at its kingdom
    ("whoi", "C. fin", CALANUS_FINMARCHICUS, "calanus finmarchicus", True, 3),
    ("whoi", "detritus", (), "detritus", False, 100),
    ("whoi", "unknown", (), "unknown", True, 9),  # plankton without any rank: no place in a tree
    ("whoi", "fish", ("animalia", "chordata"), "chordata", False, 6),  # not plankton
    ("whoi", "blank", ("", " "), "blank", True, 8),  # empty cells are missing ranks
)


def class_counts(rows, qualifiers=()) -> pl.DataFrame:
    """A table in the shape of ``metadata.class_counts`` from rows like :data:`HAND_ROWS`.

    ``qualifiers`` gives those of the labels that are not "full_body", as (dataset, original label) -> qualifier.
    """
    qualifiers = dict(qualifiers)
    records = [
        {
            "dataset": dataset,
            "original_label": label,
            **dict(zip(RANKS, (*ranks, *[None] * (len(RANKS) - len(ranks))), strict=True)),
            "proposed_label": proposed,
            "plankton": plankton,
            "qualifier": qualifiers.get((dataset, label), "full_body"),
            "n": images,
        }
        for dataset, label, ranks, proposed, plankton, images in rows
    ]
    types = {name: pl.String for name in ("dataset", "original_label", *RANKS, "proposed_label")}
    return pl.DataFrame(records, schema={**types, "plankton": pl.Boolean, "qualifier": pl.String, "n": pl.UInt32})


@pytest.fixture
def by_hand() -> pl.DataFrame:
    return class_counts(HAND_ROWS)


@pytest.fixture(scope="module")
def published() -> pl.DataFrame:
    """The class counts of the pinned revision, shipped with the package."""
    return metadata.bundled_class_counts()


def lineage_of(row: dict) -> tuple[str, ...]:
    """The ranks of a row down to the first it lacks, read without polars and without the module."""
    lineage = []
    for rank in RANKS:
        if row[rank] is None or not row[rank].strip():
            break
        lineage.append(row[rank])
    return tuple(lineage)


def spans(column) -> list[tuple[str, float, float]]:
    return [(node.label, node.y0, node.y1) for node in column]


def count_bars(columns) -> list[int]:
    return [len(column) for column in columns]


def sum_weights(columns) -> list[float]:
    """The sum of the values of each column: what reaches the rank."""
    return [sum(node.value for node in column) for column in columns]


def count_leaves(columns) -> list[int]:
    """The bars of each column at which a lineage stops."""
    return [sum(not node.children for node in column) for column in columns]


# ----------------------------------------------------------------------------------------
# What a bar weighs
# ----------------------------------------------------------------------------------------


def test_a_bar_weighs_the_labels_of_the_sources_that_land_on_it(by_hand):
    assert lineage_weights(by_hand) == {ANIMALIA: 2.0, CALANUS_FINMARCHICUS: 1.0, COPEPODA: 2.0, OCHROPHYTA: 1.0}
    assert lineage_weights(by_hand) == lineage_weights(by_hand, weight="mappings")


def test_the_two_other_weights_count_lineages_or_images(by_hand):
    assert lineage_weights(by_hand, weight="classes") == dict.fromkeys(
        (ANIMALIA, CALANUS_FINMARCHICUS, COPEPODA, OCHROPHYTA), 1.0
    )
    # 2 + 4 images stop at animalia, 10 + 1 + 5 are copepoda.
    assert lineage_weights(by_hand, weight="samples") == {
        ANIMALIA: 6.0,
        CALANUS_FINMARCHICUS: 3.0,
        COPEPODA: 16.0,
        OCHROPHYTA: 7.0,
    }


def test_the_lineages_come_in_the_order_of_their_first_row_by_proposed_label(by_hand):
    """animalia, calanus finmarchicus, copepoda, ochrophyta: neither the order of the rows nor that of the weights."""
    assert list(lineage_weights(by_hand)) == [ANIMALIA, CALANUS_FINMARCHICUS, COPEPODA, OCHROPHYTA]
    reversed_rows = class_counts(HAND_ROWS[::-1])
    assert list(lineage_weights(reversed_rows)) == list(lineage_weights(by_hand))
    assert lineage_weights(reversed_rows, weight="samples") == lineage_weights(by_hand, weight="samples")


def test_the_rows_are_sorted_by_qualifier_before_the_proposed_label(by_hand):
    """An egg goes before every full body, and a label without a qualifier after every other."""
    table = class_counts(HAND_ROWS, {("whoi", "diatom"): "egg", ("whoi", "animal"): "larvae", ("whoi", "gap"): None})
    # ochrophyta is the egg; the finmarchicus and the copepods are full bodies; animalia is first named by a larva.
    assert list(lineage_weights(table)) == [OCHROPHYTA, CALANUS_FINMARCHICUS, COPEPODA, ANIMALIA]
    assert lineage_weights(table) == lineage_weights(by_hand)  # the order only: every lineage weighs the same
    # The larva and the label without a qualifier are one lineage. Of two labels, the one that has a qualifier is first.
    alone = class_counts([HAND_ROWS[4], HAND_ROWS[3]], {("whoi", "animal"): None})  # animalia, ochrophyta
    assert list(lineage_weights(alone)) == [OCHROPHYTA, ANIMALIA]
    # Labels that share both come by source, then by name, whatever the order of the rows.
    shared = [
        ("whoi", "b", ANIMALIA, "x", True, 1),
        ("whoi", "a", OCHROPHYTA, "x", True, 1),
        ("isiis", "c", COPEPODA, "x", True, 1),
    ]
    assert list(lineage_weights(class_counts(shared))) == [COPEPODA, OCHROPHYTA, ANIMALIA]
    assert list(lineage_weights(class_counts(shared[::-1]))) == [COPEPODA, OCHROPHYTA, ANIMALIA]
    # The kingdom of the egg is now the first bar, and takes the first colour.
    colors = node_colors(layout(build_tree(lineage_weights(table))))
    assert (colors[OCHROPHYTA], colors[COPEPODA[:2]]) == (PLASMA10[0], PLASMA10[1])


def test_the_labels_that_are_not_plankton_are_drawn_only_when_asked(by_hand):
    everything = lineage_weights(by_hand, plankton_only=False)
    # "chordata" sorts between "calanus finmarchicus" and "copepoda"; what has no rank is still left out.
    assert list(everything) == [ANIMALIA, CALANUS_FINMARCHICUS, ("animalia", "chordata"), COPEPODA, OCHROPHYTA]
    assert everything[("animalia", "chordata")] == 1.0
    assert sum(everything.values()) == sum(lineage_weights(by_hand).values()) + 1


def test_a_weight_that_does_not_exist_and_a_table_that_lacks_a_column_are_refused(by_hand):
    with pytest.raises(ValueError, match=r"Unknown weight 'images'; expected one of \('mappings', 'classes', 'samples'\)"):
        lineage_weights(by_hand, weight="images")
    with pytest.raises(ValueError, match=r"lacks the columns \['Species', 'proposed_label'\], needed for weight='mappings'"):
        lineage_weights(by_hand.drop("Species", "proposed_label"))
    with pytest.raises(ValueError, match=r"lacks the columns \['qualifier'\], needed for weight='mappings'"):
        lineage_weights(by_hand.drop("qualifier"))
    # The images are needed only to count images, and the flag only to keep the plankton.
    without_images = by_hand.drop("n")
    assert lineage_weights(without_images) == lineage_weights(by_hand)
    with pytest.raises(
        ValueError, match=r"lacks the columns \['n'\], needed for weight='samples'. A taxonomy table has no images"
    ):
        lineage_weights(without_images, weight="samples")
    assert sum(lineage_weights(by_hand.drop("plankton"), plankton_only=False).values()) == 7.0
    with pytest.raises(ValueError, match=r"lacks the columns \['plankton'\]"):
        lineage_weights(by_hand.drop("plankton"))


# ----------------------------------------------------------------------------------------
# The tree
# ----------------------------------------------------------------------------------------


def test_a_node_is_worth_every_lineage_at_or_below_it(by_hand):
    roots = build_tree(lineage_weights(by_hand))
    assert [(root.label, root.value) for root in roots] == [("animalia", 5.0), ("chromista", 1.0)]
    animalia, chromista = roots
    (arthropoda,) = animalia.children
    assert (arthropoda.lineage, arthropoda.value, arthropoda.depth) == (("animalia", "arthropoda"), 3.0, 1)
    (copepoda,) = arthropoda.children
    assert copepoda.value == 3.0  # two labels stop here and one goes on to the species
    chain = copepoda
    for depth in range(3, 7):
        (chain,) = chain.children
        assert (chain.depth, chain.value) == (depth, 1.0)
    assert chain.children == [] and chain.lineage == CALANUS_FINMARCHICUS
    assert [child.label for child in chromista.children] == ["ochrophyta"]


def test_a_species_is_named_by_its_genus_and_its_epithet():
    assert Node(CALANUS_FINMARCHICUS).label == "calanus finmarchicus"
    assert Node(CALANUS_FINMARCHICUS[:6]).label == "calanus"
    assert Node(ANIMALIA).label == "animalia"
    assert (Node(ANIMALIA).depth, Node(CALANUS_FINMARCHICUS).depth) == (0, 6)


def test_kingdoms_and_children_keep_the_order_in_which_they_are_first_named():
    weights = {("b", "z"): 1.0, ("a", "y"): 5.0, ("b", "x"): 9.0, ("a",): 2.0, ("b", "z", "k"): 1.0}
    roots = build_tree(weights)
    assert [root.label for root in roots] == ["b", "a"]  # not the alphabet, not the weight
    assert [child.label for child in roots[0].children] == ["z", "x"]
    assert [(root.label, root.value) for root in roots] == [("b", 11.0), ("a", 7.0)]
    assert build_tree({}) == []


def test_the_numbers_of_the_tree(by_hand):
    columns = layout(build_tree(lineage_weights(by_hand)))
    assert count_bars(columns) == [2, 2, 1, 1, 1, 1, 1]
    assert sum_weights(columns) == [6.0, 4.0, 3.0, 1.0, 1.0, 1.0, 1.0]  # what reaches each rank
    assert count_leaves(columns) == [0, 1, 0, 0, 0, 0, 1]  # ochrophyta and the species have nothing below
    assert layout([]) == [[] for _ in RANKS]


# ----------------------------------------------------------------------------------------
# The layout
# ----------------------------------------------------------------------------------------


def check_layout(columns, *, gap: float = 0.65, room: float | None = None) -> float:
    """The rules of the layout, for any tree. Returns the scale (height per unit of weight)."""
    filled = [column for column in columns if column]
    pad = gap / max(len(column) for column in filled)
    scales = [(node.y1 - node.y0) / node.value for column in filled for node in column]
    scale = scales[0]
    # One scale for the whole figure.
    assert scales == pytest.approx([scale] * len(scales), rel=1e-9)
    fullest = 0.0
    for column in filled:
        heights = sum(node.y1 - node.y0 for node in column)
        # Inside the figure.
        assert column[0].y0 >= -1e-12 and column[-1].y1 <= 1.0 + 1e-12
        # Bars apart: by the space wanted, or by what the column can give when it is less.
        if len(column) > 1:
            wanted = max(room or 0.0, pad)
            least = min(wanted, (1.0 - heights) / (len(column) - 1))
            assert least >= pad - 1e-12
            for upper, lower in itertools.pairwise(column):
                assert lower.y0 - upper.y1 >= least - 1e-9, (upper.label, lower.label)
        fullest = max(fullest, heights + (len(column) - 1) * pad)
    # The largest scale that lets every column fit: one column, with its smallest spaces, is exactly full.
    assert fullest == pytest.approx(1.0)
    # A column keeps the order of the tree: the parents of its bars come in the order of the column before.
    for before, column in itertools.pairwise(columns):
        position = {node.lineage: index for index, node in enumerate(before)}
        parents = [position[node.lineage[:-1]] for node in column]
        assert parents == sorted(parents)
    return scale


def test_the_layout_of_a_tree_worked_out_by_hand(by_hand):
    """Two bars at most in a column: 0.325 between them, and 0.1125 of the height per label."""
    columns = layout(build_tree(lineage_weights(by_hand)))
    assert check_layout(columns) == pytest.approx(0.1125)
    # The kingdom column is the full one: 5 and 1 labels, and the space between.
    assert spans(columns[0]) == [
        ("animalia", 0.0, pytest.approx(0.5625)),
        ("chromista", pytest.approx(0.8875), pytest.approx(1.0)),
    ]
    # In a tree without spaces stretched to the whole height, arthropoda would be centred at 1.5/6 and ochrophyta at
    # 5.5/6: both can be exactly there.
    assert spans(columns[1]) == [
        ("arthropoda", pytest.approx(0.25 - 0.16875), pytest.approx(0.25 + 0.16875)),
        ("ochrophyta", pytest.approx(5.5 / 6 - 0.05625), pytest.approx(5.5 / 6 + 0.05625)),
    ]
    assert spans(columns[2]) == [("copepoda", pytest.approx(0.08125), pytest.approx(0.41875))]
    # The species and its three ancestors are the third label of copepoda's three, after the two that stop there.
    for column in columns[3:]:
        ((_, top, bottom),) = spans(column)
        assert (top, bottom) == pytest.approx((0.5 / 6 - 0.05625, 0.5 / 6 + 0.05625))


def test_a_single_chain_fills_the_height():
    columns = layout(build_tree({("a", "b", "c"): 4.0}))
    assert [spans(column) for column in columns[:3]] == [[("a", 0.0, 1.0)], [("b", 0.0, 1.0)], [("c", 0.0, 1.0)]]
    assert columns[3:] == [[], [], [], []]


def test_a_tree_without_anything_has_seven_empty_columns():
    assert layout([]) == [[] for _ in RANKS]
    assert layout(build_tree({})) == [[] for _ in RANKS]


@pytest.mark.parametrize("gap", [0.0, 0.3, 0.65, 0.9])
def test_the_rules_of_the_layout_hold_whatever_the_share_of_space(by_hand, gap):
    columns = layout(build_tree(lineage_weights(by_hand, weight="samples")), gap=gap)
    scale = check_layout(columns, gap=gap)
    # Without space the kingdom bars are the whole height.
    assert sum(node.y1 - node.y0 for node in columns[0]) == pytest.approx(1.0 - gap / 2)
    assert scale == pytest.approx((1.0 - gap / 2) / 32)


def test_the_room_asked_for_labels_is_given_where_the_column_has_it():
    # Ten leaves of one label each under one kingdom, and a second kingdom of ten labels.
    weights = {("a", f"p{index}"): 1.0 for index in range(10)} | {("b",): 10.0}
    tight = layout(build_tree(weights))
    check_layout(tight)
    loose = layout(build_tree(weights), room=0.04)
    check_layout(loose, room=0.04)
    gaps = [lower.y0 - upper.y1 for upper, lower in itertools.pairwise(loose[1])]
    assert min(gaps) >= 0.04 - 1e-9
    # More than the column can hold is cut to what it holds: the bars are then spread evenly.
    spread = layout(build_tree(weights), room=5.0)
    check_layout(spread, room=5.0)
    gaps = [lower.y0 - upper.y1 for upper, lower in itertools.pairwise(spread[1])]
    assert gaps == pytest.approx([gaps[0]] * 9)
    assert spread[1][0].y0 == pytest.approx(0.0) and spread[1][-1].y1 == pytest.approx(1.0)


def test_a_bar_with_nothing_in_its_way_is_where_it_would_be_in_a_tree_without_spaces():
    """A column that is not full is not packed from the top: its bars are level with what they belong to."""
    # Three kingdoms of 1, 60 and 1 labels; the first and the last have a phylum, the 60 stop at their kingdom.
    columns = layout(build_tree({("c", "q"): 1.0, ("a",): 60.0, ("b", "p"): 1.0}))
    check_layout(columns)
    first, last = columns[1]
    # Without spaces and stretched to the height, q is the first of 62 labels and p the last.
    assert 0.5 * (first.y0 + first.y1) == pytest.approx(0.5 / 62)
    assert 0.5 * (last.y0 + last.y1) == pytest.approx(61.5 / 62)
    # A child is drawn from the top of its parent, before the labels that stop at the parent.
    columns = layout(build_tree({("a",): 60.0, ("a", "child"): 2.0}))
    (child,) = columns[1]
    assert 0.5 * (child.y0 + child.y1) == pytest.approx(1.0 / 62)
    # What belongs to the second child is below all that belongs to the first: the 41st and 42nd of 62 labels.
    columns = layout(build_tree({("a", "elder"): 40.0, ("a", "younger", "grandchild"): 2.0, ("a",): 20.0}))
    check_layout(columns)
    (grandchild,) = columns[2]
    assert 0.5 * (grandchild.y0 + grandchild.y1) == pytest.approx(41.0 / 62)


def test_bars_that_would_overlap_are_moved_as_little_as_their_weights_allow():
    """Two bars wanted at the same place: the heavy one hardly moves, the light one makes room."""
    # 50 labels stop at kingdom a after its phylum "big" (50); kingdom b has the phylum "small" (1).
    weights = {("a", "big"): 50.0, ("b", "small"): 1.0, ("c",): 49.0, ("c", "last"): 1.0}
    columns = layout(build_tree(weights))
    scale = check_layout(columns)
    big, small, last = columns[1]
    space = 0.65 / 3
    # The three are wanted within a hundredth of the height of each other's edge, and must be 0.217 apart.
    assert small.y0 - big.y1 == pytest.approx(space)
    assert last.y0 - small.y1 == pytest.approx(space)
    # They move together, by the mean of what each wants weighted by its 50, 1 and 1 labels.
    wanted = [25.0 / 101, 50.5 / 101, 51.5 / 101]
    heights = [50 * scale, scale, scale]
    packed = [0.0, heights[0] + space, heights[0] + heights[1] + 2 * space]
    shifts = [centre - 0.5 * height - top for centre, height, top in zip(wanted, heights, packed, strict=True)]
    together = (50 * shifts[0] + shifts[1] + shifts[2]) / 52
    assert [big.y0, small.y0, last.y0] == pytest.approx([top + together for top in packed])
    assert abs(0.5 * (big.y0 + big.y1) - wanted[0]) < 0.01  # the heavy bar is nearly where it wants to be


def test_the_fit_that_keeps_the_order_of_the_bars():
    fit = taxonomy_tree._non_decreasing_fit
    assert fit([1.0, 2.0, 4.0], [1.0, 1.0, 1.0]) == [1.0, 2.0, 4.0]  # already in order
    assert fit([1.0, 3.0, 2.0], [1.0, 1.0, 1.0]) == [1.0, 2.5, 2.5]  # the two out of order share their mean
    assert fit([3.0, 2.0, 1.0], [1.0, 1.0, 1.0]) == [2.0, 2.0, 2.0]
    assert fit([3.0, 1.0], [1.0, 3.0]) == [1.5, 1.5]  # the heavier bar moves less: (3 + 3 x 1) / 4
    assert fit([], []) == []
    with pytest.raises(ValueError):
        fit([1.0], [])


def test_a_share_of_space_or_a_room_that_makes_no_sense_is_refused(by_hand):
    roots = build_tree(lineage_weights(by_hand))
    for gap in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match=r"`gap` is a share of the height in \[0, 1\)"):
            layout(roots, gap=gap)
    with pytest.raises(ValueError, match="`room` is a share of the height and cannot be negative"):
        layout(roots, room=-0.01)


# ----------------------------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------------------------


def test_the_palette_is_plasma10_and_the_kingdoms_are_grey():
    assert list(taxonomy_tree.PHYLUM_COLORS) == PLASMA10
    assert taxonomy_tree.KINGDOM_COLOR == GREY
    assert taxonomy_tree.RIBBON_ALPHA == 0.7


def test_the_phyla_take_the_ten_colours_in_turn_across_kingdoms_and_their_descendants_inherit():
    weights = {("k1", f"p{index}"): 1.0 for index in range(7)} | {("k2", f"q{index}"): 1.0 for index in range(5)}
    weights[("k2", "q4", "class", "order")] = 1.0
    colors = node_colors(layout(build_tree(weights)))
    assert colors[("k1",)] == colors[("k2",)] == GREY
    assert [colors[("k1", f"p{index}")] for index in range(7)] == PLASMA10[:7]
    # The second kingdom goes on where the first stopped, and the eleventh phylum starts the palette again.
    assert [colors[("k2", f"q{index}")] for index in range(5)] == [*PLASMA10[7:], *PLASMA10[:2]]
    assert colors[("k2", "q4", "class")] == colors[("k2", "q4", "class", "order")] == PLASMA10[1]
    assert len(colors) == 2 + 12 + 2


# ----------------------------------------------------------------------------------------
# The published composite and the paper's taxonomy table
# ----------------------------------------------------------------------------------------


def test_the_tree_of_the_published_composite_against_counts_made_here(published):
    rows = [row for row in published.iter_rows(named=True) if row["plankton"] and lineage_of(row)]
    rows.sort(key=lambda row: (row["qualifier"], row["proposed_label"], row["dataset"], row["original_label"]))
    mappings = {(row["dataset"], row["original_label"], lineage_of(row)) for row in rows}
    by_kingdom = Counter(lineage[0] for _, _, lineage in mappings)
    first_seen = list(dict.fromkeys(lineage_of(row)[0] for row in rows))

    roots = build_tree(lineage_weights(published))
    assert {root.label: root.value for root in roots} == dict(by_kingdom)
    assert [root.label for root in roots] == first_seen == ["animalia", "chromista", "protozoa", "bacteria", "plantae"]
    assert [root.value for root in roots] == [543, 620, 10, 41, 14]
    assert sum(root.value for root in roots) == len(mappings) == 1_228

    columns = layout(roots)
    lineages = {lineage for _, _, lineage in mappings}
    for depth, (rank, taxa, weight, ends) in enumerate(
        zip(RANKS, count_bars(columns), sum_weights(columns), count_leaves(columns), strict=True), start=1
    ):
        expected = {lineage[:depth] for lineage in lineages if len(lineage) >= depth}
        assert taxa == len(expected), rank
        assert weight == sum(1 for _, _, lineage in mappings if len(lineage) >= depth), rank
        assert ends == len(expected & lineages) - sum(
            1 for taxon in expected & lineages if any(other[:depth] == taxon and len(other) > depth for other in lineages)
        )
    assert count_bars(columns) == [5, 29, 61, 151, 235, 284, 198]
    assert sum_weights(columns) == [1228, 1202, 1103, 928, 760, 632, 239]
    # The columns of the figure are the taxa per rank of the statistics.
    assert count_bars(columns) == dataset_stats.taxa_per_rank(published)["taxa"].to_list()


# The names of Figure 3 as they stand in the paper, from the top of a column to its bottom, read on its raster.
PAPER_PHYLA = (
    "arthropoda chordata mollusca cnidaria annelida rotifera echinodermata ctenophora bryozoa chaetognatha hemichordata "
    "nematoda phoronida platyhelminthes porifera myzozoa radiozoa ochrophyta ciliophora heterokontophyta cercozoa "
    "haptophyta cryptophyta foraminifera amoebozoa euglenozoa choanozoa cyanobacteria chlorophyta"
).split()
# Those of the classes and of the orders that no neighbour covers, but for a class "Bacillariophyceae" and an order
# "Lithodesmiales", which the dataset has without a capital only.
PAPER_CLASSES = (
    "copepoda malacostraca branchiopoda ostracoda thecostraca appendicularia ascidiacea thaliacea gastropoda bivalvia "
    "cephalopoda hydrozoa hexacorallia scyphozoa cubozoa polychaeta eurotatoria asteroidea crinoidea echinoidea tentaculata "
    "sagittoidea enteropneusta trematoda dinophyceae acantharia polycystina dictyochophyceae chrysophyceae xanthophyceae "
    "oligotrichea heterotrichea litostomatea spirotrichea oligohymenophorea prostomatea bacillariophyceae thecofilosea "
    "coccolithophyceae cryptophyceae euglenophyceae choanoflagellatea cyanophyceae chlorophyceae pyramimonadophyceae "
    "ulvophyceae trebouxiophyceae"
).split()
PAPER_ORDERS = (
    "calanoida cyclopoida harpacticoida monstrilloida amphipoda cumacea decapoda euphausiacea isopoda mysida stomatopoda "
    "anomopoda ctenopoda onychopoda trombidiformes copelata aplousobranchia doliolida pyrosomatida salpida littorinimorpha "
    "pteropoda stylommatophora thecosomata pteriida siphonophorae narcomedusae leptothecata trachymedusae anthoathecata "
    "limnomedusae semaeostomeae terebellida phyllodocida ploima flosculariaceae cestida cydippida lobata plagiorchiida "
    "noctilucales gymnodiniales gonyaulacales amphidiniales dinophysales dinophyceae peridiniales torodiniales prorocentrales "
    "thoracosphaerales symphyacanthida spumellaria nassellaria dictyochales chromulinales mischococcales choreotrichida "
    "oligotrichida heterotrichida haptorida cyclotrichiida pleuronematida prorodontida fragilariales asterolamprales "
    "bacillariales chaetocerotanae hemiaulales biddulphiales centrales corethrales coscinodiscales thalassiosirales "
    "rhizosoleniales rhaponeidales lithodesmiales ethmodiscales naviculales leptocylindrales licmophorales "
    "thalassionematales mastogloiales melosirales bacillariophyceae triceratiales paraliales pennales striatellales "
    "phaeocystida phaeosphaerida phaeocalpida phaeogromida phaeodendrida syracosphaerales acanthoecida nostocales "
    "chroococcales gomontiellales oscillatoriales synechococcales chlamydomonadales pyramimonadales oltmannsiellopsidales "
    "chlorellales"
).split()


@pytest.mark.parametrize("source", ["the published dataset", "the taxonomy table"])
def test_the_taxa_are_in_the_order_of_the_paper_figure(published, source):
    """Down to the orders every name that can be read in the figure is here, in its place, but for the two named above."""
    counts = published if source == "the published dataset" else taxonomy_tree.taxonomy_table()
    columns = layout(build_tree(lineage_weights(counts)))
    assert [node.label for node in columns[1]] == PAPER_PHYLA
    for column, printed in ((columns[2], PAPER_CLASSES), (columns[3], PAPER_ORDERS)):
        names = [node.label for node in column]
        assert set(printed) <= set(names)
        assert [name for name in names if name in set(printed)] == printed
    # The ten colours go round from the top: hemichordata starts them again, and myzozoa has the sixth.
    colors = node_colors(columns)
    assert colors[("animalia", "hemichordata")] == colors[("animalia", "arthropoda")] == PLASMA10[0]
    assert colors[("chromista", "myzozoa")] == PLASMA10[5]


def test_two_taxa_stand_elsewhere_in_the_paper_figure(published):
    """Oithonidae and Mediopyxis have the places they have there if two rows are written as the figure shows them.

    One label of eggs with the qualifier of the others; and a label with three of its ranks in capitals, which are
    then taxa of their own.
    """
    eggs = pl.col("original_label") == "copepod_cyclopoid_oithona_eggs"
    capitals = pl.col("original_label") == "Mediopyxis"
    earlier = published.with_columns(
        pl.when(eggs).then(pl.lit("egg")).otherwise("qualifier").alias("qualifier"),
        *(pl.when(capitals).then(pl.col(rank).str.to_titlecase()).otherwise(rank).alias(rank) for rank in RANKS[2:5]),
    )
    assert published.filter(pl.col("original_label") == "copepod_calanoid_eggs")["qualifier"].to_list() == ["egg"]
    assert published.filter(capitals)["dataset"].to_list() == ["planktoscope"]

    here, there = (
        [[node.label for node in column] for column in layout(build_tree(lineage_weights(counts)))]
        for counts in (published, earlier)
    )
    families = ["sapphirinidae", "corycaeidae", "cyclopidae", "oithonidae"]
    genera = ["copilia", "cyclops", "oithona"]
    for depth, names in ((4, families), (5, genera)):
        first = here[depth].index(names[0])
        assert here[depth][first : first + len(names)] == names
        here[depth][first : first + len(names)] = [names[-1], *names[:-1]]
    first = here[5].index("ditylum")
    assert here[5][first : first + 5] == ["ditylum", "helicotheca", "lithodesmium", "mediopyxis", "pauliella"]
    here[5].remove("mediopyxis")
    for depth, last, name in (
        (2, "bacillariophyceae", "Bacillariophyceae"),
        (3, "striatellales", "Lithodesmiales"),
        (4, "striatellaceae", "Lithodesmiaceae"),
        (5, "striatella", "mediopyxis"),
    ):
        here[depth].insert(here[depth].index(last) + 1, name)
    assert here == there  # no other bar moves


def test_the_two_other_weights_of_the_published_composite(published):
    rows = [row for row in published.iter_rows(named=True) if row["plankton"] and lineage_of(row)]
    images = Counter()
    for row in rows:
        images[lineage_of(row)] += row["n"]
    numbers = dataset_stats.headline(published)

    classes = lineage_weights(published, weight="classes")
    assert classes == dict.fromkeys(images, 1.0)
    assert len(classes) == numbers["plankton_classes"] == 597
    samples = lineage_weights(published, weight="samples")
    assert samples == dict(images)
    assert list(samples) == list(classes) == list(lineage_weights(published))
    assert sum(samples.values()) == numbers["plankton_images_with_lineage"] == 3_748_889

    by_kingdom = Counter()
    for lineage, count in images.items():
        by_kingdom[lineage[0]] += count
    kingdoms = {root.label: root.value for root in build_tree(samples)}
    assert kingdoms == dict(by_kingdom)
    assert kingdoms == {"animalia": 2_127_387, "chromista": 1_311_010, "protozoa": 6_932, "bacteria": 297_075, "plantae": 6_485}


def test_the_kingdom_bars_weigh_what_those_of_the_paper_figure_do(published):
    """45.2, 49.9, 0.7, 3.2 and 1.0% measured on the paper's raster: mappings fit, lineages and images do not."""
    paper = [0.452, 0.499, 0.007, 0.032, 0.010]

    def shares(weight: str) -> list[float]:
        roots = build_tree(lineage_weights(published, weight=weight))
        total = sum(root.value for root in roots)
        return [root.value / total for root in roots]

    assert max(abs(share - printed) for share, printed in zip(shares("mappings"), paper, strict=True)) < 0.011
    assert max(abs(share - printed) for share, printed in zip(shares("classes"), paper, strict=True)) > 0.08
    assert max(abs(share - printed) for share, printed in zip(shares("samples"), paper, strict=True)) > 0.10


def test_the_layout_of_the_published_composite(published):
    columns = layout(build_tree(lineage_weights(published)))
    scale = check_layout(columns)
    # The genus column, the one with the most bars, is the full one; the kingdom bars are 68% of the height, as in
    # the paper's figure (1017 of 1501 px).
    genus = columns[5]
    assert len(genus) == 284 == max(len(column) for column in columns)
    assert sum(node.y1 - node.y0 for node in genus) + 283 * 0.65 / 284 == pytest.approx(1.0)
    assert 1228 * scale == pytest.approx(0.6845, abs=5e-4)
    assert abs(1228 * scale - 1017 / 1501) < 0.01
    # Every node holds its children: what leaves a bar is never more than the bar.
    for column in columns:
        for node in column:
            assert sum(child.value for child in node.children) <= node.value
    # With room for a label of 5 points on every bar where the column has it.
    room = taxonomy_tree.LINE_HEIGHT * 5.0 / (15.83 * 72 * (1541 - 40) / 1583)
    check_layout(layout(build_tree(lineage_weights(published)), room=room), room=room)


def test_the_colours_of_the_published_tree(published):
    columns = layout(build_tree(lineage_weights(published)))
    colors = node_colors(columns)
    assert {colors[node.lineage] for node in columns[0]} == {GREY}
    assert [colors[node.lineage] for node in columns[1]] == [PLASMA10[index % 10] for index in range(29)]
    for column in columns[2:]:
        for node in column:
            assert colors[node.lineage] == colors[node.lineage[:2]]
    assert len(colors) == sum(map(len, columns)) == 963


def table_rows() -> list[dict]:
    with open(taxonomy_tree.TAXONOMY_TABLE, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_taxonomy_table_of_the_paper_in_the_shape_of_the_class_counts():
    table = taxonomy_tree.taxonomy_table()
    raw = table_rows()
    assert table.height == len(raw) == 1_485
    assert table.columns == ["dataset", "original_label", *RANKS, "proposed_label", "plankton", "qualifier"]
    assert table.schema["plankton"] == pl.Boolean and table.schema["Kingdom"] == pl.String
    assert table["dataset"].to_list() == [row["Dataset"] for row in raw]
    assert table["original_label"].to_list() == [row["Raw_Labels"] for row in raw]
    assert table["plankton"].to_list() == [row["plankton"] == "True" for row in raw]
    assert table["plankton"].sum() == sum(row["plankton"] == "True" for row in raw) > 1_200
    assert table["qualifier"].to_list() == [row["qualifier"] or None for row in raw]


def test_the_tree_of_the_table_weighs_its_1231_mappings(published):
    raw = [row for row in table_rows() if row["plankton"] == "True" and row["Kingdom"].strip()]
    assert len({(row["Dataset"], row["Raw_Labels"]) for row in raw}) == len(raw) == 1_231
    by_kingdom = Counter(row["Kingdom"] for row in raw)
    assert dict(by_kingdom) == {"animalia": 544, "chromista": 622, "protozoa": 10, "bacteria": 41, "plantae": 14}

    roots = build_tree(lineage_weights(taxonomy_tree.taxonomy_table()))
    assert {root.label: root.value for root in roots} == dict(by_kingdom)
    raw.sort(key=lambda row: (row["qualifier"], row["proposed_label"], row["Dataset"], row["Raw_Labels"]))
    assert [root.label for root in roots] == list(dict.fromkeys(row["Kingdom"] for row in raw))
    assert [root.label for root in roots] == ["animalia", "chromista", "protozoa", "bacteria", "plantae"]

    # Three labels of the table have no image in the published dataset: the tree of the class counts is 1,228.
    in_dataset = {
        (row["dataset"], row["original_label"]) for row in published.iter_rows(named=True) if row["plankton"] and row["Kingdom"]
    }
    in_table = {(row["Dataset"], row["Raw_Labels"]) for row in raw}
    assert in_table - in_dataset == {("planktoscope", "Dinobryon"), ("planktoscope", "Podon"), ("planktoscope", "Ptychocylis")}
    assert in_dataset - in_table == set()
    # They add a family and a genus that no image has.
    assert count_bars(layout(roots)) == [5, 29, 61, 151, 236, 285, 198]


def test_a_table_has_no_images_to_weigh_and_a_file_that_is_not_one_is_refused(tmp_path):
    table = taxonomy_tree.taxonomy_table()
    assert sum(lineage_weights(table, weight="classes").values()) == 598  # 597 lineages with an image and one without
    with pytest.raises(ValueError, match="A taxonomy table has no images: use weight='mappings' or 'classes'"):
        lineage_weights(table, weight="samples")
    other = tmp_path / "other.csv"
    other.write_text("Dataset,Raw_Labels,Kingdom\nwhoi,a,animalia\n", encoding="utf-8")
    absent = [*RANKS[1:], "proposed_label", "plankton", "qualifier"]
    with pytest.raises(ValueError, match=re.escape(f"other.csv is not a taxonomy table: it lacks the columns {absent}.")):
        taxonomy_tree.taxonomy_table(other)
    # Files polars cannot read at all: its own message does not say which file it was.
    (tmp_path / "empty.csv").write_bytes(b"")
    (tmp_path / "figure3.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff,\xfe\n\xff,\xfe,\xfd\n")
    for name in ("empty.csv", "figure3.png"):
        with pytest.raises(ValueError, match=rf"{re.escape(name)} is not a taxonomy table: ") as refused:
            taxonomy_tree.taxonomy_table(tmp_path / name)
        assert isinstance(refused.value.__cause__, pl.exceptions.PolarsError)


def test_a_taxonomy_table_from_a_file_keeps_its_cells_as_text(tmp_path):
    path = tmp_path / "table.csv"
    header = ["Dataset", "Raw_Labels", *RANKS, "proposed_label", "plankton", "qualifier", "aphia_ID"]
    lines = [
        ["whoi", "007", "animalia", "arthropoda", "", "", "", "", "", "arthropoda", "True", "full_body", "1065"],
        ["whoi", "detritus", "", "", "", "", "", "", "", "detritus", "False", "", ""],
        ["whoi", "maybe", "chromista", "", "", "", "", "", "", "chromista", " true ", "egg", ""],
        ["whoi", "unflagged", "plantae", "", "", "", "", "", "", "plantae", "", "", ""],
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([header, *lines])
    table = taxonomy_tree.taxonomy_table(path)
    assert table["original_label"].to_list() == ["007", "detritus", "maybe", "unflagged"]  # a label, not the number 7
    assert table["plankton"].to_list() == [True, False, True, False]
    assert table["qualifier"].to_list() == ["full_body", None, "egg", None]
    assert list(lineage_weights(table).items()) == [(("chromista",), 1.0), (("animalia", "arthropoda"), 1.0)]


# ----------------------------------------------------------------------------------------
# Figure 3
# ----------------------------------------------------------------------------------------


def bars(axis) -> list[Rectangle]:
    return [patch for patch in axis.patches if isinstance(patch, Rectangle)]


def ribbons(axis) -> list[PathPatch]:
    return [patch for patch in axis.patches if isinstance(patch, PathPatch)]


def outlined(text) -> bool:
    """Whether a label has the outline of the paper's figure: white, 80% opaque, a fifth of its size wide."""
    expected = withStroke(linewidth=0.2 * text.get_fontsize(), foreground="white", alpha=0.8)
    effects = text.get_path_effects()
    return len(effects) == 1 and type(effects[0]) is withStroke and vars(effects[0]) == vars(expected)


def test_figure_3_of_a_tree_worked_out_by_hand(by_hand, tmp_path):
    figure = taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.png")
    assert Image.open(tmp_path / "figure3.png").size == (1040, 1583)
    (axis,) = figure.axes
    # Nine taxa, each a bar; seven of them have a parent, each a ribbon.
    assert (len(bars(axis)), len(ribbons(axis)), len(axis.texts)) == (9, 7, 9 + 7)

    # The bars stand in the seven columns of the paper's figure, 11 px wide of its 1040.
    lefts = [round(bar.get_x() * 1040, 6) for bar in bars(axis)]
    assert lefts == [53, 53, 198, 198, 347, 496, 645, 795, 988]
    assert {round(bar.get_width() * 1040, 6) for bar in bars(axis)} == {11}
    # The full column, the kingdoms, goes from row 40 to row 1541 of its 1583.
    animalia, chromista = bars(axis)[:2]
    assert animalia.get_y() * 1583 == pytest.approx(40)
    assert (chromista.get_y() + chromista.get_height()) * 1583 == pytest.approx(1541)
    assert animalia.get_height() / chromista.get_height() == pytest.approx(5.0)

    colors = [matplotlib.colors.to_hex(bar.get_facecolor(), keep_alpha=True) for bar in bars(axis)]
    first, second = PLASMA10[0] + "ff", PLASMA10[1] + "ff"
    assert colors == [GREY + "ff", GREY + "ff", first, second, first, first, first, first, first]
    # A ribbon has the colour of the taxon it leads to, 70% opaque, and lies under the bars.
    assert sorted(matplotlib.colors.to_hex(ribbon.get_facecolor()) for ribbon in ribbons(axis)) == [PLASMA10[0]] * 6 + [
        PLASMA10[1]
    ]
    assert {ribbon.get_alpha() for ribbon in ribbons(axis)} == {0.7}
    assert {ribbon.get_zorder() for ribbon in ribbons(axis)} == {1} and {bar.get_zorder() for bar in bars(axis)} == {2}
    # A bar has the outline of the paper's: black, 0.27 px of its raster (a pixel is 0.72 points). A ribbon has none.
    assert {matplotlib.colors.to_hex(bar.get_edgecolor(), keep_alpha=True) for bar in bars(axis)} == {"#000000ff"}
    assert {round(bar.get_linewidth(), 6) for bar in bars(axis)} == {round(0.27 * 0.72, 6)}
    assert {ribbon.get_linewidth() for ribbon in ribbons(axis)} == {0}


def test_a_ribbon_leaves_its_parent_below_those_of_its_elder_siblings_and_arrives_at_its_child(tmp_path):
    """Where a ribbon starts and ends, on a tree in which a taxon has two children and a label of its own.

    In the tree worked out by hand above no taxon has two children with a ribbon of different
    height each, so a ribbon drawn from the wrong place of its parent would pass. Here one
    kingdom has four labels: two reach the phylum p1, one the phylum p2 and one stops at the
    kingdom. The rows below are worked out from the rules of ``layout``, in pixels of the
    paper's raster (1040 x 1583, the tree between rows 40 and 1541):

    - the phylum column is the fullest: two bars, so 0.65 / 2 of the height is the space between
      them and a label is worth (1 - 0.325) / 3 = 0.225 of the height, 337.725 px;
    - p1 (two labels) and p2 (one) fill their column: rows 40 to 715.45 and 1203.275 to 1541;
    - the kingdom (four labels, 1350.9 px) is centred on the middle of the tree: 115.05 to 1465.95.
    """
    rows = [
        ("whoi", "a1", ("k", "p1"), "p1", True, 1),
        ("whoi", "a2", ("k", "p1"), "p1", True, 1),
        ("whoi", "b", ("k", "p2"), "p2", True, 1),
        ("whoi", "c", ("k",), "k", True, 1),
    ]
    figure = taxonomy_tree.plot_figure3(class_counts(rows), tmp_path / "figure3.png", dpi=30)
    (axis,) = figure.axes
    # What makes a point of the axes a point of the page: the axes fill the figure, with row 0 at the top, and
    # no frame.
    assert axis.get_position().bounds == (0.0, 0.0, 1.0, 1.0)
    assert (axis.get_xlim(), axis.get_ylim()) == ((0.0, 1.0), (1.0, 0.0))
    assert not axis.axison

    def pixels(points) -> np.ndarray:
        """Points of the figure, as (column, row) of the paper's raster."""
        return np.asarray(points, dtype=float) * (1040, 1583)

    def corners(bar: Rectangle) -> np.ndarray:
        return pixels([(bar.get_x(), bar.get_y()), (bar.get_x() + bar.get_width(), bar.get_y() + bar.get_height())])

    def at(*points) -> object:
        return pytest.approx(np.array(points, dtype=float))

    kingdom, first, second = bars(axis)
    assert corners(kingdom) == at((53, 115.05), (64, 1465.95))
    assert corners(first) == at((198, 40), (209, 715.45))
    assert corners(second) == at((198, 1203.275), (209, 1541))

    to_first, to_second = ribbons(axis)
    # From the right edge of the kingdom's bar (53 + 11), from its top down in the order of the children, each as
    # tall as its child; to the left edge of the child's bar (198), over the whole of it. Half-way (131) the two
    # control points of each curve make the ribbon leave and arrive level.
    assert pixels(to_first.get_path().vertices) == at(
        (64, 115.05),
        (131, 115.05),
        (131, 40),
        (198, 40),
        (198, 715.45),
        (131, 715.45),
        (131, 790.5),
        (64, 790.5),  # 115.05 + 675.45, the height of p1
        (64, 115.05),
    )
    assert pixels(to_second.get_path().vertices) == at(
        (64, 790.5),  # where the ribbon of the elder child ends
        (131, 790.5),
        (131, 1203.275),
        (198, 1203.275),
        (198, 1541),
        (131, 1541),
        (131, 1128.225),
        (64, 1128.225),  # 790.5 + 337.725, the height of p2
        (64, 790.5),
    )
    curve = [MplPath.MOVETO, *[MplPath.CURVE4] * 3, MplPath.LINETO, *[MplPath.CURVE4] * 3, MplPath.CLOSEPOLY]
    assert to_first.get_path().codes.tolist() == to_second.get_path().codes.tolist() == curve
    # What is left of the kingdom's bar below its two ribbons is the label that stops there: 0.225 of the tree.
    bottom_of_the_bar, bottom_of_the_ribbons = corners(kingdom)[1, 1], pixels(to_second.get_path().vertices)[7, 1]
    assert bottom_of_the_bar - bottom_of_the_ribbons == pytest.approx(0.225 * 1501)
    assert matplotlib.colors.to_hex(to_first.get_facecolor()) == PLASMA10[0]
    assert matplotlib.colors.to_hex(to_second.get_facecolor()) == PLASMA10[1]


def test_the_labels_of_figure_3(by_hand, tmp_path):
    figure = taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.png", dpi=50)
    (axis,) = figure.axes
    labels, headers = axis.texts[:9], axis.texts[9:]
    assert [text.get_text() for text in headers] == list(RANKS)
    assert [round(text.get_position()[0] * 1040, 6) for text in headers] == [58.5, 203.5, 352.5, 501.5, 650.5, 800.5, 993.5]
    assert {text.get_ha() for text in headers} == {"center"}
    # In one row above the tree, row 28 of the paper's 1583, in the size and the colour of the paper's headers.
    assert {round(text.get_position()[1] * 1583, 6) for text in headers} == {28}
    assert {(text.get_va(), text.get_fontsize(), text.get_color()) for text in headers} == {("center", 10.5, "#2a3f5f")}
    assert [text.get_path_effects() for text in headers] == [[]] * 7  # nothing lies under a header: no outline
    assert [text.get_text() for text in labels] == [
        "animalia",
        "chromista",
        "arthropoda",
        "ochrophyta",
        "copepoda",
        "calanoida",
        "calanidae",
        "calanus",
        "calanus finmarchicus",  # a species is written genus and epithet
    ]
    # To the right of its bar, 4 px away; in the last column to its left, where the edge of the figure is near.
    placed = [(text.get_ha(), round(text.get_position()[0] * 1040, 6)) for text in labels]
    assert placed[:8] == [("left", left + 11 + 4) for left in (53, 53, 198, 198, 347, 496, 645, 795)]
    assert placed[8] == ("right", 988 - 4)
    # At the middle of its bar.
    for text, bar in zip(labels, bars(axis), strict=True):
        assert text.get_position()[1] == pytest.approx(bar.get_y() + 0.5 * bar.get_height())
        assert text.get_va() == "center"
    assert {text.get_fontsize() for text in labels} == {5.0}  # all have room
    # The dark blue of the paper's labels on a white outline, above the bars and the ribbons most of them lie on.
    assert {text.get_color() for text in labels} == {"#2a3f5f"}
    assert all(outlined(text) for text in labels)
    assert {text.get_zorder() for text in labels} == {3}


def test_figure_3_of_the_published_composite_is_the_size_of_the_paper_raster(published, tmp_path):
    parameters = inspect.signature(taxonomy_tree.plot_figure3).parameters
    assert (parameters["weight"].default, parameters["plankton_only"].default) == ("mappings", True)
    assert (parameters["figsize"].default, parameters["dpi"].default) == ((10.4, 15.83), 100)
    figure = taxonomy_tree.plot_figure3(published, tmp_path / "figure3.png")
    assert Image.open(tmp_path / "figure3.png").size == (1040, 1583) == taxonomy_tree.PAPER_SIZE
    (axis,) = figure.axes
    assert (len(bars(axis)), len(ribbons(axis))) == (963, 963 - 5)
    kingdoms = bars(axis)[:5]
    assert {matplotlib.colors.to_hex(bar.get_facecolor()) for bar in kingdoms} == {GREY}
    heights = [bar.get_height() for bar in kingdoms]
    assert [height / sum(heights) for height in heights] == pytest.approx(
        [543 / 1228, 620 / 1228, 10 / 1228, 41 / 1228, 14 / 1228]
    )
    # A label is never taller than the room of its bar allows, down to the smallest size.
    sizes = [text.get_fontsize() for text in axis.texts[:963]]
    assert min(sizes) >= 1.2 and max(sizes) == 5.0
    assert sum(1 for size in sizes if size < 5.0) > 100  # the crowded columns do have smaller labels
    # Every bar is on the raster, also those of one label, 0.8 px high: a row of the middle of the bar is far from
    # white in one of the three colours. (No label and no ribbon reaches there.)
    raster = 255 - np.asarray(Image.open(tmp_path / "figure3.png").convert("RGB"), dtype=int)
    lowest = min(height for height in (bar.get_height() * 1583 for bar in bars(axis)))
    assert 0.8 < lowest < 0.9
    missing = []
    for bar, text in zip(bars(axis), axis.texts, strict=False):
        middle = round(bar.get_x() * 1040) + 5
        first, last = bar.get_y() * 1583, (bar.get_y() + bar.get_height()) * 1583
        if raster[int(first) : math.ceil(last), middle].max() < 80:
            missing.append(text.get_text())
    assert missing == []


def test_another_size_keeps_the_proportions(by_hand, tmp_path):
    figure = taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.png", figsize=(5.2, 7.9), dpi=200)
    assert Image.open(tmp_path / "figure3.png").size == (1040, 1580)
    assert [round(bar.get_x() * 1040, 6) for bar in bars(figure.axes[0])][:3] == [53, 53, 198]
    assert bars(figure.axes[0])[0].get_linewidth() == pytest.approx(0.27 * 0.36)  # a pixel of the raster is 0.36 points


def test_the_table_of_the_paper_can_be_drawn_and_images_can_weigh(published, tmp_path):
    import matplotlib.pyplot as plt

    figure = taxonomy_tree.plot_figure3(taxonomy_tree.taxonomy_table())  # not saved: only its bars are looked at
    try:
        assert len(bars(figure.axes[0])) == 963 + 2  # the family and the genus of the labels without an image
    finally:
        plt.close(figure)
    figure = taxonomy_tree.plot_figure3(published, weight="samples")
    try:
        heights = [bar.get_height() for bar in bars(figure.axes[0])[:5]]
        assert heights[0] / heights[1] == pytest.approx(2_127_387 / 1_311_010)
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="A taxonomy table has no images"):
        taxonomy_tree.plot_figure3(taxonomy_tree.taxonomy_table(), tmp_path / "no.png", weight="samples")
    assert not (tmp_path / "no.png").exists()


def test_label_sizes_that_cannot_be_are_refused(by_hand, tmp_path):
    with pytest.raises(ValueError, match=r"`min_font_size` \(6.0\) is larger than `max_font_size` \(5.0\)"):
        taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.png", min_font_size=6.0)
    with pytest.raises(ValueError, match="Unknown weight"):
        taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.png", weight="labels")
    assert not (tmp_path / "figure3.png").exists()


def test_labels_are_as_tall_as_the_room_of_their_bar(tmp_path):
    # Sixty leaves of one label each: 1,501 px of the paper's raster for sixty bars is 25 px a bar at 100 dpi.
    weights = class_counts(
        [
            ("whoi", f"label {index:02d}", ("animalia", f"phylum{index:02d}"), f"phylum{index:02d}", True, 1)
            for index in range(60)
        ]
    )
    figure = taxonomy_tree.plot_figure3(weights, tmp_path / "wide.png", dpi=30)
    sizes = {round(text.get_fontsize(), 6) for text in figure.axes[0].texts[1:61]}
    assert sizes == {5.0}
    # A tenth of the height, and the same sixty labels have a tenth of the room: smaller than 5 points, and equal.
    figure = taxonomy_tree.plot_figure3(weights, tmp_path / "small.png", figsize=(10.4, 1.583), dpi=30)
    sizes = {round(text.get_fontsize(), 3) for text in figure.axes[0].texts[1:61]}
    assert len(sizes) == 1
    (size,) = sizes
    assert 1.2 <= size < 2.0
    middles = sorted(text.get_position()[1] for text in figure.axes[0].texts[1:61])
    line = (middles[1] - middles[0]) * 1.583 * 72  # the distance between two labels, in points
    assert size * taxonomy_tree.LINE_HEIGHT == pytest.approx(line, rel=1e-3)
    # The outline of a label shrinks with it: a fifth of its size, whatever the size.
    assert all(outlined(text) for text in figure.axes[0].texts[:61])


@pytest.fixture
def another_backend():
    """A backend that is not Agg for the length of a test, to see that saving a figure does not change it."""
    previous = matplotlib.get_backend()
    matplotlib.use("svg")
    yield "svg"
    matplotlib.use(previous)


def test_saving_figure_3_leaves_the_session_alone(by_hand, tmp_path, another_backend):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    figure = taxonomy_tree.plot_figure3(by_hand, tmp_path / "new" / "directory" / "figure3.png", dpi=30)
    assert (tmp_path / "new" / "directory" / "figure3.png").stat().st_size > 0
    assert matplotlib.get_backend() == another_backend
    assert plt.get_fignums() == before
    assert not hasattr(figure, "number")
    shown = taxonomy_tree.plot_figure3(by_hand)
    try:
        assert shown.number in plt.get_fignums()  # a figure that is not saved is one of pyplot, to be shown
    finally:
        plt.close(shown)


def test_figure_3_is_drawn_in_the_default_font_whatever_the_local_settings(by_hand, tmp_path):
    with matplotlib.rc_context({"font.family": "serif", "font.size": 30}):
        taxonomy_tree.plot_figure3(by_hand, tmp_path / "figure3.pdf")
    data = (tmp_path / "figure3.pdf").read_bytes()
    assert b"DejaVuSans" in data and b"DejaVuSerif" not in data


@pytest.mark.parametrize("suffix", [".png", ".pdf", ".svg"])
def test_figure_3_drawn_again_is_the_same_file(by_hand, tmp_path, monkeypatch, suffix):
    """A rerun gives the file again, byte for byte, in the three formats, whenever it is made.

    matplotlib reads the time it writes into a PDF or an SVG from SOURCE_DATE_EPOCH where it is
    set: two values stand for two runs at two different times. The second run is under a local
    matplotlibrc, which must not show either.
    """
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
    taxonomy_tree.plot_figure3(by_hand, tmp_path / "first" / f"figure3{suffix}", dpi=40)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    with matplotlib.rc_context({"font.family": "serif", "svg.hashsalt": "local", "savefig.facecolor": "black"}):
        taxonomy_tree.plot_figure3(by_hand, tmp_path / "second" / f"figure3{suffix}", dpi=40)
    first = (tmp_path / "first" / f"figure3{suffix}").read_bytes()
    assert len(first) > 1000
    assert first == (tmp_path / "second" / f"figure3{suffix}").read_bytes()


def test_the_functions_the_command_line_calls_keep_their_parameters():
    def parameters(function):
        return {name: parameter.kind for name, parameter in inspect.signature(function).parameters.items()}

    positional, keyword = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    assert parameters(lineage_weights) == {"counts": positional, "weight": keyword, "plankton_only": keyword}
    assert parameters(build_tree) == {"weights": positional}
    assert parameters(layout) == {"roots": positional, "gap": keyword, "room": keyword}
    assert parameters(taxonomy_tree.plot_figure3) == {
        "counts": positional,
        "path": positional,
        "weight": keyword,
        "plankton_only": keyword,
        "figsize": keyword,
        "max_font_size": keyword,
        "min_font_size": keyword,
        "dpi": keyword,
    }
    assert taxonomy_tree.WEIGHTS == ("mappings", "classes", "samples")
    assert math.isclose(taxonomy_tree.PAPER_SIZE[0] / 100, 10.4) and math.isclose(taxonomy_tree.PAPER_SIZE[1] / 100, 15.83)
