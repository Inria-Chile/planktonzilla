"""
(c) Inria

Figure 3 of the paper: the taxonomy tree of the plankton of the composite, as a seven-column
flow diagram (Kingdom, Phylum, Class, Order, Family, Genus, Species).

Every label of a source that names plankton and has a lineage enters at its kingdom and flows
right, rank by rank, to the last rank it has, where it stops. The diagram therefore thins
towards the right, and what reaches the last column is the species.

No script of the figure is published; the following was measured on its image (a 1040 x 1583
raster, appendix B) and is what :func:`plot_figure3` reproduces by default.

- **What a bar weighs.** The five kingdom bars are 45.2%, 49.9%, 0.7%, 3.2% and 1.0% of their
  sum (animalia, chromista, protozoa, bacteria, plantae). The mappings of the taxonomy table,
  one per (dataset, original label), are 44.2%, 50.5%, 0.8%, 3.3% and 1.1%; the distinct
  lineages are 35.3%, 58.8%, 1.3%, 2.7% and 1.8% and the images 56.7%, 35.0%, 0.2%, 7.9% and
  0.2%. The figure therefore counts mappings (``weight="mappings"``): it shows how much of the
  label space of the sources lands on each taxon. ``weight="classes"`` counts each distinct
  lineage once and ``weight="samples"`` counts images.
- **Order.** The taxa come neither by name nor by size but as the rows of the taxonomy table
  first name them, once the rows are sorted by ``qualifier`` and, within one, by proposed label
  (as they are stored). The qualifier shows: ``egg`` sorts first, its 13 rows are of arthropoda,
  chordata, mollusca and myzozoa, and those stand before cnidaria and radiozoa. In this order
  the 29 phyla of the figure, and the names of its classes and orders wherever they can be read,
  are the ones drawn here, place by place. The names of the families and genera run together, but
  their bars follow in the same order by colour and height, except for two taxa.
- **An earlier table.** The figure was drawn from one: it has 200 species and names ("karenia
  spp") where the published dataset has 198 species and no such name, and two of its rows put
  taxa elsewhere. Oithonidae with its genus Oithona is the first of the Cyclopoida there and the
  fourth here: it comes first if the label ``copepod_cyclopoid_oithona_eggs`` has the qualifier
  ``egg``, as ``copepod_calanoid_eggs`` of the same source has. The genus Mediopyxis is the last of
  the diatoms there and the fourth of the Lithodesmiaceae here: it comes last if its one row has
  the class, the order and the family with a capital, and the figure does show a second class
  "Bacillariophyceae", order "Lithodesmiales" and family "Lithodesmiaceae", of one label.
- **Colour.** Kingdom bars are ``#d3d3d3``. The phyla take the ten colours of ``Plasma10``
  (:data:`PHYLUM_COLORS`) in turn from the top of their column, across kingdoms, and every
  taxon and ribbon below a phylum has its colour; ribbons are 70% opaque.
- **Outline.** Every bar has a black outline 0.27 px wide, measured on the bars that stand alone
  on white. A label is worth 0.8 px of a bar: the outline is most of what shows a taxon that
  only one label lands on.
- **Layout.** Bars of one column keep their order and never touch; each is drawn as near as
  possible to where it would be in a tree without any space, stretched to the height of the
  figure (see :func:`layout`). The seven columns stand where the paper's do, the last one
  further away to leave room for the names of the species, which are written to its left.

The rest differs on purpose. The gaps between the bars are not the paper's: they leave room for
the names. A name is at most as tall as that room, so those of a crowded column do not run into
each other as they do in the paper's figure (they are small: a vector format keeps them readable).
And a bar is a taxon of the *published* dataset, not of the earlier table the figure was drawn
from: :func:`plot_figure3` on the class counts draws 1,228 mappings, while the taxonomy table has
1,231, three labels of PlanktoScope having no image. ``plot_figure3(taxonomy_table())`` draws
the table.

``pz_sankey`` (planktonzilla.planktonzilla_dataset.sankey) is a different diagram: an
interactive page over the whole label table, all sources and non-living labels included, read
from the working taxonomy CSV. This module draws the paper's static figure with matplotlib only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from planktonzilla.paper.constants import RANKS
from planktonzilla.paper.figures import save_figure
from planktonzilla.paper.metadata import rank_value
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

WEIGHTS = ("mappings", "classes", "samples")
KINGDOM_COLOR = "#d3d3d3"
# Plasma10, the ten-colour plasma palette of bokeh and plotly: the colours of the phyla.
PHYLUM_COLORS = (
    "#0d0887",
    "#46039f",
    "#7201a8",
    "#9c179e",
    "#bd3786",
    "#d8576b",
    "#ed7953",
    "#fb9f3a",
    "#fdca26",
    "#f0f921",
)
TEXT_COLOR = "#2a3f5f"
OUTLINE_COLOR = "black"
RIBBON_ALPHA = 0.7

# The paper's figure, in pixels: its size, the left edge of the bars of each column, the width
# of a bar and of its outline, and the rows between which the tree lies. The drawing uses them as
# shares of the figure, so another ``figsize`` keeps the proportions.
PAPER_SIZE = (1040, 1583)
COLUMN_LEFT = (53, 198, 347, 496, 645, 795, 988)
BAR_WIDTH = 11
OUTLINE_WIDTH = 0.27
TREE_ROWS = (40, 1541)
HEADER_ROW = 28
HEADER_FONT_SIZE = 10.5
# Height of a line of text, in font sizes.
LINE_HEIGHT = 1.15

# The table the paper's dataset was built from, shipped with the package.
TAXONOMY_TABLE = Path(__file__).parent / "data" / "planktonzilla_taxonomy_paper.csv"


@dataclass
class Node:
    """One taxon of the tree: a lineage down to some rank."""

    lineage: tuple[str, ...]
    value: float = 0.0
    children: list[Node] = field(default_factory=list)
    y0: float = 0.0
    y1: float = 0.0

    @property
    def depth(self) -> int:
        """Index of its rank: 0 for a kingdom, 6 for a species."""
        return len(self.lineage) - 1

    @property
    def label(self) -> str:
        """Its name: the rank's value, and genus + epithet for a species."""
        if self.depth == len(RANKS) - 1 and len(self.lineage) >= 2:
            return f"{self.lineage[-2]} {self.lineage[-1]}"
        return self.lineage[-1]


def taxonomy_table(path: str | os.PathLike | None = None) -> pl.DataFrame:
    """The taxonomy table of the paper, in the shape of the class counts but without images.

    One row per (dataset, original label) with its ranks, proposed label, ``plankton`` flag and
    ``qualifier``: what :func:`lineage_weights` needs for ``weight="mappings"`` or ``"classes"``.
    It has no column ``n``; the images of a label are in the published dataset only
    (:func:`planktonzilla.paper.metadata.class_counts`).

    Args:
        path: The table. ``None`` -> the one shipped with the package, which lists three
            labels of PlanktoScope (Dinobryon, Podon, Ptychocylis) of which the published
            dataset has no image.
    """
    path = Path(path) if path is not None else TAXONOMY_TABLE
    try:
        table = pl.read_csv(path, infer_schema_length=0)  # every column as text: an identifier must not become a float
    except pl.exceptions.PolarsError as error:  # nothing in it, or a file of another kind; its message names no file
        raise ValueError(f"{path} is not a taxonomy table: {error}") from error
    required = ["Dataset", "Raw_Labels", *RANKS, "proposed_label", "plankton", "qualifier"]
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError(f"{path} is not a taxonomy table: it lacks the columns {missing}.")
    return table.select(
        pl.col("Dataset").alias("dataset"),
        pl.col("Raw_Labels").alias("original_label"),
        *RANKS,
        "proposed_label",
        (pl.col("plankton").str.strip_chars().str.to_lowercase() == "true").fill_null(False).alias("plankton"),
        "qualifier",
    )


def lineage_weights(
    counts: pl.DataFrame, *, weight: str = "mappings", plankton_only: bool = True
) -> dict[tuple[str, ...], float]:
    """The lineages of the tree, in the order they are drawn, and what each weighs.

    Args:
        counts: The table of :func:`planktonzilla.paper.metadata.class_counts`, or
            :func:`taxonomy_table`.
        weight: ``mappings`` (the distinct (dataset, original label) pairs that have the
            lineage, as in the paper's figure), ``classes`` (each distinct lineage weighs 1)
            or ``samples`` (its images, the column ``n``).
        plankton_only: Keep the plankton labels only, as the paper's figure does.

    Returns:
        Lineage (the values of the ranks it has, Kingdom first, up to the first rank it
        lacks) -> weight. Labels with no rank at all have no place in a taxonomy tree and are
        left out. The lineages come in the order of their first row when the rows are sorted
        by ``qualifier``, then by proposed label (then dataset and original label), which gives
        the taxa of the paper's figure in their order; :func:`build_tree` keeps it.
    """
    if weight not in WEIGHTS:
        raise ValueError(f"Unknown weight {weight!r}; expected one of {WEIGHTS}.")
    required = ["dataset", "original_label", *RANKS, "proposed_label", "qualifier"]
    required += ["plankton"] if plankton_only else []
    required += ["n"] if weight == "samples" else []
    missing = [name for name in required if name not in counts.columns]
    if missing:
        hint = " A taxonomy table has no images: use weight='mappings' or 'classes'." if missing == ["n"] else ""
        raise ValueError(f"The table lacks the columns {missing}, needed for weight={weight!r}.{hint}")

    frame = counts.with_columns([rank_value(rank) for rank in RANKS])
    if plankton_only:
        frame = frame.filter(pl.col("plankton").fill_null(False))
    order = ["qualifier", "proposed_label", "dataset", "original_label"]
    frame = frame.filter(pl.col(RANKS[0]).is_not_null()).sort(order, nulls_last=True)
    images = pl.col("n") if weight == "samples" else pl.lit(0)

    weights: dict[tuple[str, ...], float] = {}
    mappings: set[tuple[str, str, tuple[str, ...]]] = set()
    for dataset, label, n, *ranks in frame.select("dataset", "original_label", images, *RANKS).iter_rows():
        lineage = []
        for value in ranks:  # a lineage stops at its first missing rank
            if value is None:
                break
            lineage.append(value)
        key = tuple(lineage)
        if weight == "samples":
            added = float(n or 0)
        elif weight == "classes":
            added = 0.0 if key in weights else 1.0
        else:
            added = 0.0 if (dataset, label, key) in mappings else 1.0
            mappings.add((dataset, label, key))
        weights[key] = weights.get(key, 0.0) + added
    return weights


def build_tree(weights: dict[tuple[str, ...], float]) -> list[Node]:
    """Turn lineages into a forest: one root per kingdom.

    A node's value is the weight of every lineage at or below it. Kingdoms, and the children
    of every node, are in the order in which ``weights`` first names them, so the tree is the
    same on every run and its order is the one :func:`lineage_weights` documents.
    """
    nodes: dict[tuple[str, ...], Node] = {}
    for lineage, weight in weights.items():
        for depth in range(1, len(lineage) + 1):
            prefix = lineage[:depth]
            node = nodes.get(prefix)
            if node is None:
                node = nodes[prefix] = Node(prefix)
                if depth > 1:
                    nodes[prefix[:-1]].children.append(node)
            node.value += weight
    return [node for node in nodes.values() if node.depth == 0]


def _non_decreasing_fit(targets: list[float], weights: list[float]) -> list[float]:
    """The non-decreasing sequence closest to ``targets`` in weighted least squares.

    Pool adjacent violators: neighbours that are out of order are replaced by their weighted
    mean until none is left.
    """
    blocks: list[list[float]] = []  # mean, weight, number of targets pooled
    for target, weight in zip(targets, weights, strict=True):
        blocks.append([target, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean, pooled, count = blocks.pop()
            previous = blocks[-1]
            previous[0] = (previous[0] * previous[1] + mean * pooled) / (previous[1] + pooled)
            previous[1] += pooled
            previous[2] += count
    fitted: list[float] = []
    for mean, _, count in blocks:
        fitted += [mean] * int(count)
    return fitted


def layout(roots: list[Node], *, gap: float = 0.65, room: float | None = None) -> list[list[Node]]:
    """Give every node its vertical span and return the nodes of each column, top to bottom.

    Spans are in [0, 1], 0 being the top. The rules:

    - One scale for the whole figure: a bar's height is its value times the same factor in
      every column, the largest factor that lets the fullest column fit with ``gap`` of the
      height left as space between its bars. With the default the kingdom column of the
      published dataset is 68% of the height, as in the paper's figure.
    - A column keeps the order of the tree, so ribbons between two columns never cross.
    - The bars of a column are at least a fixed distance apart: ``room`` if given, and never
      less than the space of the fullest column, but no more than the column can hold.
    - Subject to that, every bar is as near as possible (in least squares, a bar counting as
      much as its value) to its place in a tree drawn without any space, stretched to the
      whole height: there a node covers the span of its parent that its value is worth, below
      its elder siblings, and what stops at the parent is at the bottom of the parent's span.
      A column that is full is simply spread evenly; in the others, large bars stand apart
      and small ones gather next to them.

    Args:
        roots: The forest of :func:`build_tree`.
        gap: Share of the height that is space in the column with the most nodes, in [0, 1).
        room: Space wanted between two bars of a column, as a share of the height: the height
            of a line of text when every bar carries a label. ``None`` -> only the space
            that ``gap`` gives.
    """
    if not 0.0 <= gap < 1.0:
        raise ValueError(f"`gap` is a share of the height in [0, 1), got {gap}.")
    if room is not None and room < 0.0:
        raise ValueError(f"`room` is a share of the height and cannot be negative, got {room}.")
    columns: list[list[Node]] = [[] for _ in RANKS]
    wanted: dict[int, float] = {}
    total = sum(root.value for root in roots)

    def collect(node: Node, start: float) -> None:
        columns[node.depth].append(node)
        wanted[id(node)] = (start + 0.5 * node.value) / total if total > 0 else 0.0
        for child in node.children:
            collect(child, start)
            start += child.value

    start = 0.0
    for root in roots:
        collect(root, start)
        start += root.value
    if total <= 0:
        return columns

    filled = [column for column in columns if column]
    pad = gap / max(len(column) for column in filled)
    scale = min((1.0 - (len(column) - 1) * pad) / sum(node.value for node in column) for column in filled)
    for column in filled:
        heights = [node.value * scale for node in column]
        space = max(room or 0.0, pad)
        if len(column) > 1:
            space = min(space, (1.0 - sum(heights)) / (len(column) - 1))
        # With every bar pushed up against the one above, bar i starts at packed[i]. Moving the
        # bars down by amounts that never decrease keeps order and distance, so the amounts
        # are a non-decreasing fit to the distances between the packed and the wanted places.
        packed, cursor = [], 0.0
        for height in heights:
            packed.append(cursor)
            cursor += height + space
        slack = max(0.0, 1.0 - (cursor - space))
        targets = [wanted[id(node)] - 0.5 * height - top for node, height, top in zip(column, heights, packed, strict=True)]
        shifts = _non_decreasing_fit(targets, [max(node.value, 1e-12) for node in column])
        for node, height, top, shift in zip(column, heights, packed, shifts, strict=True):
            node.y0 = top + min(max(shift, 0.0), slack)
            node.y1 = node.y0 + height
    return columns


def tree_summary(columns: list[list[Node]]) -> pl.DataFrame:
    """Nodes per column: what the figure shows, as numbers.

    ``taxa`` are the bars of the column, ``weight`` the sum of their values (what reaches the
    rank) and ``leaves`` the bars at which a lineage stops.
    """
    return pl.DataFrame(
        [
            {
                "rank": rank,
                "taxa": len(column),
                "weight": sum(node.value for node in column),
                "leaves": sum(1 for node in column if not node.children),
            }
            for rank, column in zip(RANKS, columns, strict=True)
        ],
        schema={"rank": pl.String, "taxa": pl.Int64, "weight": pl.Float64, "leaves": pl.Int64},
    )


def node_colors(columns: list[list[Node]]) -> dict[tuple[str, ...], str]:
    """The colour of every node of :func:`layout`, by lineage.

    A kingdom is :data:`KINGDOM_COLOR`. The phyla take :data:`PHYLUM_COLORS` in turn from the
    top of their column, starting again after the tenth, whatever their kingdom; a taxon below
    a phylum has the colour of its phylum.
    """
    colors = {node.lineage: KINGDOM_COLOR for node in columns[0]}
    phyla = {node.lineage: PHYLUM_COLORS[index % len(PHYLUM_COLORS)] for index, node in enumerate(columns[1])}
    for column in columns[1:]:
        for node in column:
            colors[node.lineage] = phyla[node.lineage[:2]]
    return colors


def _label_sizes(columns: list[list[Node]], points: float, smallest: float, largest: float) -> dict[tuple[str, ...], float]:
    """Font size of every label: as tall as the room of its bar, within the two limits.

    The room of a bar is the distance from its middle to the nearer middle of its neighbours;
    two labels sized by it cannot overlap. ``points`` is the height of the tree in points.
    """
    sizes = {}
    for column in columns:
        middles = [0.5 * (node.y0 + node.y1) for node in column]
        for index, node in enumerate(column):
            around = [abs(middles[index] - middles[other]) for other in (index - 1, index + 1) if 0 <= other < len(column)]
            room = min(around) * points / LINE_HEIGHT if around else largest
            sizes[node.lineage] = min(largest, max(smallest, room))
    return sizes


def plot_figure3(
    counts: pl.DataFrame,
    path: str | os.PathLike | None = None,
    *,
    weight: str = "mappings",
    plankton_only: bool = True,
    figsize: tuple[float, float] = (10.4, 15.83),
    max_font_size: float = 5.0,
    min_font_size: float = 1.2,
    dpi: int = 100,
):
    """Draw Figure 3.

    Args:
        counts: The table of :func:`planktonzilla.paper.metadata.class_counts`, or
            :func:`taxonomy_table`.
        path: Where to save it. A vector format (``.pdf``, ``.svg``) keeps the smallest
            labels readable; ``None`` -> not saved.
        weight: ``mappings`` (the paper's), ``classes`` or ``samples``; see
            :func:`lineage_weights`.
        plankton_only: Draw the plankton labels only.
        figsize: Size in inches. The default at the default ``dpi`` is the paper's raster,
            1040 x 1583 px.
        max_font_size: Size of a label that has room, in points (the paper's are 7 px, which
            is 5 points at 100 dpi).
        min_font_size: Smallest label, in points. A label is no taller than the room its bar
            has, down to this size.
        dpi: Resolution of a raster output.

    Returns:
        The matplotlib figure.
    """
    from matplotlib import style
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MplPath
    from matplotlib.patheffects import withStroke

    if min_font_size > max_font_size:
        raise ValueError(f"`min_font_size` ({min_font_size}) is larger than `max_font_size` ({max_font_size}).")
    top, bottom = (row / PAPER_SIZE[1] for row in TREE_ROWS)
    points = figsize[1] * 72.0 * (bottom - top)
    weights = lineage_weights(counts, weight=weight, plankton_only=plankton_only)
    columns = layout(build_tree(weights), room=LINE_HEIGHT * max_font_size / points)
    colors = node_colors(columns)
    sizes = _label_sizes(columns, points, min_font_size, max_font_size)
    lefts = [left / PAPER_SIZE[0] for left in COLUMN_LEFT]
    bar = BAR_WIDTH / PAPER_SIZE[0]
    outline = OUTLINE_WIDTH / PAPER_SIZE[0] * figsize[0] * 72.0  # in points, as matplotlib takes the width of a line
    margin = 4 / PAPER_SIZE[0]

    def row(y: float) -> float:
        return top + y * (bottom - top)

    # matplotlib's own defaults, whatever the local matplotlibrc says, so the picture is the same under any
    # local settings. save_figure then keeps the time of the call out of a .png, .pdf or .svg: a rerun in
    # the same environment gives the file again, byte for byte.
    with style.context("default"):
        if path is None:
            import matplotlib.pyplot as plt

            figure = plt.figure(figsize=figsize)
        else:
            from matplotlib.figure import Figure

            figure = Figure(figsize=figsize)  # not a pyplot figure: saving a file leaves the caller's session alone
        axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(1.0, 0.0)  # 0 at the top
        axis.axis("off")

        for column in columns:
            for node in column:
                x0 = lefts[node.depth] + bar
                offset = node.y0
                for child in node.children:  # ribbons leave a bar in the order of its children, from its top
                    height = child.y1 - child.y0
                    x1 = lefts[child.depth]
                    middle = 0.5 * (x0 + x1)
                    vertices = [
                        (x0, row(offset)),
                        (middle, row(offset)),
                        (middle, row(child.y0)),
                        (x1, row(child.y0)),
                        (x1, row(child.y1)),
                        (middle, row(child.y1)),
                        (middle, row(offset + height)),
                        (x0, row(offset + height)),
                        (x0, row(offset)),
                    ]
                    codes = [
                        MplPath.MOVETO,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.LINETO,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CLOSEPOLY,
                    ]
                    ribbon = PathPatch(
                        MplPath(vertices, codes), facecolor=colors[child.lineage], alpha=RIBBON_ALPHA, linewidth=0, zorder=1
                    )
                    axis.add_patch(ribbon)
                    offset += height

        last = len(RANKS) - 1
        for column in columns:
            for node in column:
                left = lefts[node.depth]
                height = row(node.y1) - row(node.y0)
                # Not snapped to the pixels: the two edges of a bar less than a pixel high would often be rounded
                # to one row, and the bar would not be there.
                axis.add_patch(
                    Rectangle(
                        (left, row(node.y0)),
                        bar,
                        height,
                        facecolor=colors[node.lineage],
                        edgecolor=OUTLINE_COLOR,
                        linewidth=outline,
                        snap=False,
                        zorder=2,
                    )
                )
                axis.text(
                    left - margin if node.depth == last else left + bar + margin,
                    row(0.5 * (node.y0 + node.y1)),
                    node.label,
                    fontsize=sizes[node.lineage],
                    va="center",
                    ha="right" if node.depth == last else "left",  # the last column has the edge of the figure to its right
                    color=TEXT_COLOR,
                    # A white outline, as in the paper's figure: most labels lie on a ribbon.
                    path_effects=[withStroke(linewidth=0.2 * sizes[node.lineage], foreground="white", alpha=0.8)],
                    zorder=3,
                )

        for depth, rank in enumerate(RANKS):
            axis.text(
                lefts[depth] + 0.5 * bar,
                HEADER_ROW / PAPER_SIZE[1],
                rank,
                fontsize=HEADER_FONT_SIZE,
                ha="center",
                va="center",
                color=TEXT_COLOR,
            )

        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_figure(figure, path, dpi=dpi)
    kingdoms = ", ".join(f"{node.label} {node.value:,.0f}" for node in columns[0])
    logger.info(
        f"Figure 3: {sum(node.value for node in columns[0]):,.0f} {weight} in {sum(map(len, columns))} taxa ({kingdoms})."
    )
    return figure
