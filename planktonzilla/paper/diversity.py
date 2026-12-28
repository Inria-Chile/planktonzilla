"""
(c) Inria

Section 2.2 of the paper: the four diversity metrics of every constituent dataset at every
taxonomic rank (equations 1 to 5), and Figure 2.

For a dataset *d* and a rank *r*, over the plankton samples of *d*:

- Shannon diversity (eq. 1)   ``H' = - sum_i p_i ln p_i``, the ``p_i`` being the relative
  frequencies of the classes of *d* at rank *r*;
- Shannon evenness (eq. 2)    ``E_H = H' / ln S``, ``S`` being the number of those classes;
- novelty score (eq. 3 and 4) ``N_d = |C_d \\ C_-d| / |C_global|``: the classes at rank *r* that
  only *d* has, over all the classes at rank *r* of the composite;
- taxonomic coverage (eq. 5)  ``C_d = N_d^tax / N_d``: the share of the samples of *d* that
  have a value at rank *r*.

The equations leave five things open. They were settled against the paper's own figure: the
four panels of Figure 2 are lossless rasters in the PDF and every cell has the colour of an
entry of the viridis table, so each of the 4 x 105 values can be read to 1/256 of its colour
bar (:data:`planktonzilla.paper.reference.FIGURE_2_BINS`). Six of them can be read to 2/256
only: the table has 256 entries and 254 colours, and their colour is one that two neighbouring
entries share (:data:`planktonzilla.paper.reference.FIGURE_2_SHARED_ENTRIES`).
:func:`figure2_agreement` scores a table against that reading. With the choices below, the
published dataset falls in the same colour bin as the paper in 93 (H'), 91 (E_H), 73 (N) and
95 (C) of the 105 cells, and within one bin in 98, 96, 94 and 98. What is left is not a matter
of definition: the figure was drawn from a slightly earlier state of the taxonomy (its novelty
panel implies 192 species where the published data has 190). The species names of the paper's
Figure 3 give the 192, and take the cells of the Species column that have the paper's colour
from 45 to 56 of 60.

- **Plankton samples that have a lineage.** The population is the one of the experiments:
  ``plankton`` is true and Kingdom has a value. Figure 2 gives every dataset a coverage of 1 at
  Kingdom; over all samples it would be 0.08 for GlobalUVP5Net, 92% of whose images are
  detritus and artefacts. Keeping the few plankton images that have no rank at all (516 of
  3.75M, e.g. Zoolake's ``unknown_plankton``) moves four cells of the coverage panel out of
  their bin.
- **A class at rank r is the value of that rank's column.** Two datasets share a class when
  they use the same name. It differs from the lineage down to *r* at Species only, whose column
  holds the epithet alone: seven epithets belong to species of more than one genus (``fusus``
  of three; ``caudatum``, ``closterium``, ``cornuta``, ``mobiliensis``, ``socialis`` and
  ``variabile`` of two), so there are 190 species values and 198 species. The figure settles it: its
  novelty colour bar ends at 0.307, i.e. 59 of 192, the share of species values that only
  MedPlanktonSet has (58 of 190 in the published data); counted by lineage it would end at
  0.328. ``class_key="lineage"`` computes the alternative.
- **A sample counts at rank r only if it has a value there**, so the ``p_i`` of a rank are
  frequencies among the samples that reach it (the same rule as the evaluation: "evaluated
  only at ranks for which a valid annotation is available").
- **Natural logarithm.** The Shannon colour bar ends at 3.449 and its largest cell is
  PlanktoScope at Genus; with ``ln`` that cell is 3.449 here, with ``log2`` it would be 4.98.
- **One class, or none.** ``ln S`` is 0 for a single class and the ratio of eq. 2 is then
  undefined. Figure 2 shows 0 in those cells (SykeZooScan2024 at Kingdom, where every plankton
  sample is an animal; JediOceans and ZooCAMNet at Species, one species each) as it does where
  a dataset has no sample at the rank, so: ``E_H = 0`` when ``S <= 1``.

``pz_paper diversity`` writes the four tables as CSV, draws the figure and reports the
agreement with the paper's.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl

from planktonzilla.paper.constants import RANKS, SOURCE_BY_KEY, SOURCE_KEYS
from planktonzilla.paper.figures import save_figure
from planktonzilla.paper.metadata import rank_value
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

METRICS = ("shannon_diversity", "shannon_evenness", "novelty", "coverage")

# What a class at a rank is: the value of the rank's column (the paper's figure), or the
# lineage down to the rank.
CLASS_KEYS = ("value", "lineage")

# Panel titles and colour-bar upper limits of Figure 2 (None: the largest value of the panel).
FIGURE_PANELS = (
    ("shannon_diversity", "Shannon Diversity ($H'$)", None),
    ("shannon_evenness", "Shannon Evenness ($E_H$)", 1.0),
    ("novelty", "Novelty Score ($N$)", None),
    ("coverage", "Taxonomic Coverage ($C$)", 1.0),
)


def class_sizes(counts: Iterable[float | None]) -> list[float]:
    """The sizes of the classes that have a sample, smallest first.

    A class without a sample (a size of 0, or ``None``) is not a class of the dataset. A
    negative or non-finite size is an error of the caller's table and is refused, because
    leaving it out would give a plausible number for a wrong input.
    """
    sizes = []
    for count in counts:
        if count is None:
            continue
        size = float(count)
        if not math.isfinite(size) or size < 0:
            raise ValueError(f"A class size is a number of samples, finite and not negative; got {count!r}.")
        if size > 0:
            sizes.append(size)
    return sorted(sizes)


def shannon_diversity(counts: Iterable[float | None]) -> float:
    """Equation 1: ``H' = - sum_i p_i ln p_i`` over the classes with at least one sample.

    Returns 0.0 for no class or a single one.
    """
    positive = class_sizes(counts)
    if len(positive) <= 1:
        return 0.0
    total = math.fsum(positive)
    # fsum over sorted counts: the result does not depend on the order the classes come in.
    return max(0.0, -math.fsum((count / total) * math.log(count / total) for count in positive))


def shannon_evenness(counts: Iterable[float | None]) -> float:
    """Equation 2: ``E_H = H' / ln S``.

    ``ln S`` is 0 when there is one class, where the ratio is undefined: 0.0 is returned then,
    and when there is no class at all, which is what the paper's Figure 2 shows in those cells
    (see the module docstring).
    """
    positive = class_sizes(counts)
    if len(positive) <= 1:
        return 0.0
    return min(1.0, shannon_diversity(positive) / math.log(len(positive)))


def population(counts: pl.DataFrame, *, plankton_only: bool = True) -> pl.DataFrame:
    """The samples the metrics are computed over, with blank rank values turned into nulls.

    Args:
        counts: A table with ``dataset``, the seven rank columns, ``plankton`` and ``n``
            (:func:`planktonzilla.paper.metadata.class_counts`, or any table of that shape).
        plankton_only: Keep the plankton samples that have a Kingdom (the paper's population).
            ``False`` keeps every sample.
    """
    frame = counts.with_columns([rank_value(name) for name in RANKS])
    if plankton_only:
        frame = frame.filter(pl.col("plankton").fill_null(False) & pl.col(RANKS[0]).is_not_null())
    return frame


def rank_class_counts(counts: pl.DataFrame, rank: str, *, plankton_only: bool = True, class_key: str = "value") -> pl.DataFrame:
    """Samples of each dataset per class at ``rank``.

    Args:
        counts: See :func:`population`.
        rank: One of :data:`~planktonzilla.paper.constants.RANKS`.
        plankton_only: See :func:`population`.
        class_key: ``value`` -> a class is the value of the rank's column (the paper's figure);
            ``lineage`` -> the lineage down to ``rank``, ranks joined by a space.

    Returns:
        Columns ``dataset``, ``taxon`` and ``n``; only samples that have a value at ``rank``.
    """
    if rank not in RANKS:
        raise ValueError(f"Unknown rank {rank!r}; expected one of {RANKS}.")
    if class_key not in CLASS_KEYS:
        raise ValueError(f"Unknown class_key {class_key!r}; expected one of {CLASS_KEYS}.")
    if class_key == "value":
        taxon = pl.col(rank)
    else:
        lineage = RANKS[: RANKS.index(rank) + 1]
        taxon = pl.concat_str([pl.col(name) for name in lineage], separator=" ", ignore_nulls=True)
    return (
        population(counts, plankton_only=plankton_only)
        .filter(pl.col(rank).is_not_null())
        .with_columns(taxon.alias("taxon"))
        .group_by("dataset", "taxon")
        .agg(pl.col("n").sum())
        .sort("dataset", "taxon")
    )


def diversity_long(
    counts: pl.DataFrame,
    *,
    datasets: Sequence[str] | None = None,
    ranks: Sequence[str] = RANKS,
    plankton_only: bool = True,
    class_key: str = "value",
) -> pl.DataFrame:
    """The four metrics for every dataset and rank, one row per pair.

    Args:
        counts: See :func:`population`.
        datasets: The datasets to report, in order. ``None`` -> those present, sorted. The
            novelty score of a dataset is always relative to *every* dataset of ``counts``,
            whichever are reported.
        ranks: The ranks to report, in order.
        plankton_only: See :func:`population`.
        class_key: See :func:`rank_class_counts`.

    Returns:
        Columns ``dataset``, ``rank``, ``samples`` (of the dataset, in the population),
        ``samples_at_rank``, ``classes`` (S), ``unique_classes`` (|C_d \\ C_-d|),
        ``global_classes`` (|C_global|) and the four :data:`METRICS`. A table with nothing to
        report (no sample in the population, no rank asked for) has these columns and no row.
    """
    totals = dict(population(counts, plankton_only=plankton_only).group_by("dataset").agg(pl.col("n").sum()).iter_rows())
    datasets = list(datasets) if datasets is not None else sorted(totals)

    rows = []
    for rank in ranks:
        per_class = rank_class_counts(counts, rank, plankton_only=plankton_only, class_key=class_key)
        owners = dict(per_class.group_by("taxon").agg(pl.col("dataset").n_unique()).iter_rows())
        global_classes = len(owners)
        by_dataset: dict[str, list[tuple[str, int]]] = {}
        for dataset, taxon, n in per_class.iter_rows():
            by_dataset.setdefault(dataset, []).append((taxon, n))

        for dataset in datasets:
            classes = by_dataset.get(dataset, [])
            sizes = [n for _, n in classes]
            unique = sum(1 for taxon, _ in classes if owners[taxon] == 1)
            samples = int(totals.get(dataset, 0))
            at_rank = int(sum(sizes))
            rows.append(
                {
                    "dataset": dataset,
                    "rank": rank,
                    "samples": samples,
                    "samples_at_rank": at_rank,
                    "classes": len(classes),
                    "unique_classes": unique,
                    "global_classes": global_classes,
                    "shannon_diversity": shannon_diversity(sizes),
                    "shannon_evenness": shannon_evenness(sizes),
                    "novelty": unique / global_classes if global_classes else 0.0,
                    "coverage": at_rank / samples if samples else 0.0,
                }
            )
    # The types are stated, not inferred from the rows: without a row there would be no column
    # either, and nothing downstream (a pivot, a CSV with its header) could take the table.
    schema = {
        "dataset": pl.String,
        "rank": pl.String,
        **dict.fromkeys(("samples", "samples_at_rank", "classes", "unique_classes", "global_classes"), pl.Int64),
        **dict.fromkeys(METRICS, pl.Float64),
    }
    return pl.DataFrame(rows, schema=schema)


def metric_table(long: pl.DataFrame, metric: str, *, ranks: Sequence[str] = RANKS) -> pl.DataFrame:
    """One metric as a datasets x ranks table, in the row order of ``long``."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {METRICS}.")
    order = long["dataset"].unique(maintain_order=True).to_list()
    wide = long.pivot(on="rank", index="dataset", values=metric)
    wide = wide.select("dataset", *[rank for rank in ranks if rank in wide.columns])
    position = {name: index for index, name in enumerate(order)}
    return wide.sort(pl.col("dataset").replace_strict(position, return_dtype=pl.Int64))


def paper_diversity(counts: pl.DataFrame, *, plankton_only: bool = True, class_key: str = "value") -> pl.DataFrame:
    """:func:`diversity_long` for the fifteen sources of the paper, in the order of Figure 2.

    Sources that are not among the paper's fifteen (the ones added to the registry since) are
    left out of the computation altogether, so that they do not change a novelty score.
    """
    paper_only = counts.filter(pl.col("dataset").is_in(list(SOURCE_KEYS)))
    return diversity_long(paper_only, datasets=SOURCE_KEYS, plankton_only=plankton_only, class_key=class_key)


def colour_bin(value: float, upper: float) -> int:
    """The entry of a colour table of 256 entries that matplotlib gives ``value`` on a bar from 0 to ``upper``."""
    if upper <= 0:
        return 0
    return min(255, max(0, math.floor(value / upper * 256)))


def figure2_cell(metric: str, dataset: str, rank: str) -> tuple[int, int, float, float]:
    """One cell of the paper's Figure 2, as its colour reads.

    Returns:
        ``(first, last, low, high)``. The cell has the colour of the entries ``first`` to
        ``last`` of the viridis table: one entry, or the two neighbours that share the colour
        (:data:`planktonzilla.paper.reference.FIGURE_2_SHARED_ENTRIES`). ``low`` and ``high``
        are the ends of the values matplotlib gives that colour on the panel's bar: from
        ``low`` up to ``high``, which belongs to the next entry unless it is the end of the bar.
    """
    from planktonzilla.paper.reference import FIGURE_2_BINS, FIGURE_2_SHARED_ENTRIES, FIGURE_2_UPPER

    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {METRICS}.")
    if dataset not in SOURCE_KEYS or rank not in RANKS:
        raise ValueError(f"Figure 2 has no cell for {dataset!r} at {rank!r}: its rows are {SOURCE_KEYS}, its columns {RANKS}.")
    first = FIGURE_2_BINS[metric][SOURCE_KEYS.index(dataset)][RANKS.index(rank)]
    last = FIGURE_2_SHARED_ENTRIES.get(first, first)
    upper = FIGURE_2_UPPER[metric]
    return first, last, first * upper / 256, (last + 1) * upper / 256


def figure2_agreement(long: pl.DataFrame) -> pl.DataFrame:
    """Score a diversity table against the values read from the paper's Figure 2.

    Every cell of the paper's four panels has the colour of one entry of the 256 of the viridis
    table, or of two where neighbours share a colour (:func:`figure2_cell`); the table's value
    is put on the same colour bar and its entry compared with the paper's.

    Args:
        long: The table of :func:`paper_diversity` (the fifteen sources, the seven ranks).

    Returns:
        One row per dataset, rank and metric: ``value``, ``bin`` (the entry of the value),
        ``paper_bin`` (the entry the paper's cell was read as; the lower one of two that share
        its colour), ``paper_low`` and ``paper_high`` (the interval of values the paper's
        colour stands for) and ``steps``: 0 when the value has the paper's colour, otherwise
        how many entries ``bin`` is above (positive) or below (negative) the nearest entry
        that has it.
    """
    from planktonzilla.paper.reference import FIGURE_2_UPPER

    values = {(row["dataset"], row["rank"]): row for row in long.iter_rows(named=True)}
    rows = []
    for metric in METRICS:
        upper = FIGURE_2_UPPER[metric]
        for dataset in SOURCE_KEYS:
            for rank in RANKS:
                if (dataset, rank) not in values:
                    raise ValueError(f"No value for {dataset} at {rank}: give the table of paper_diversity().")
                value = float(values[(dataset, rank)][metric])
                entry = colour_bin(value, upper)
                first, last, low, high = figure2_cell(metric, dataset, rank)
                rows.append(
                    {
                        "dataset": dataset,
                        "rank": rank,
                        "metric": metric,
                        "value": value,
                        "bin": entry,
                        "paper_bin": first,
                        "paper_low": low,
                        "paper_high": high,
                        "steps": entry - last if entry > last else min(0, entry - first),
                    }
                )
    return pl.DataFrame(rows)


def agreement_summary(agreement: pl.DataFrame) -> pl.DataFrame:
    """Per metric: cells, cells in the paper's colour bin, cells within one bin, largest gap."""
    return (
        agreement.group_by("metric", maintain_order=True)
        .agg(
            pl.len().alias("cells"),
            (pl.col("steps") == 0).sum().alias("same_bin"),
            (pl.col("steps").abs() <= 1).sum().alias("within_one_bin"),
            pl.col("steps").abs().max().alias("largest_gap_bins"),
        )
        .with_columns((pl.col("largest_gap_bins") / 256).alias("largest_gap_share_of_bar"))
    )


def write_tables(long: pl.DataFrame, out_dir: str | os.PathLike) -> list[Path]:
    """Write the long table and one CSV per metric; return the files written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "diversity_long.csv"]
    long.write_csv(written[0], float_precision=6)
    for metric in METRICS:
        path = out_dir / f"{metric}.csv"
        metric_table(long, metric).write_csv(path, float_precision=6)
        written.append(path)
    if set(long["dataset"].to_list()) >= set(SOURCE_KEYS) and set(long["rank"].to_list()) >= set(RANKS):
        agreement = figure2_agreement(long)
        for name, frame in (
            ("figure2_agreement.csv", agreement),
            ("figure2_agreement_summary.csv", agreement_summary(agreement)),
        ):
            frame.write_csv(out_dir / name, float_precision=6)
            written.append(out_dir / name)
    return written


def plot_figure2(long: pl.DataFrame, path: str | os.PathLike | None = None, *, dpi: int = 200):
    """Draw Figure 2: the four metrics as datasets x ranks heat maps.

    Same layout as the paper's figure — two rows of two panels, datasets down, ranks across,
    viridis, one colour bar per panel as tall as the panel — with the datasets under the names
    the paper gives them. The bar of the two metrics that are shares of 1 ends at 1; the bar
    of the two others ends at the largest value of the panel, as in the paper.

    Args:
        long: The table of :func:`diversity_long`, with at least one dataset and one rank: a
            table without rows is refused, there being no panel to draw.
        path: Where to save it (the extension picks the format). ``None`` -> not saved.
        dpi: Resolution of a raster output.

    Returns:
        The matplotlib figure.
    """
    import numpy as np
    from matplotlib import style

    datasets = long["dataset"].unique(maintain_order=True).to_list()
    ranks = [rank for rank in RANKS if rank in set(long["rank"].to_list())]
    if not datasets or not ranks:
        raise ValueError(
            f"Figure 2 is one cell per dataset and rank, and this table has {len(datasets)} datasets and {len(ranks)} of the "
            f"ranks {RANKS}: there is nothing to draw. A table of diversity_long() is empty when no sample is in its "
            "population (plankton that has a Kingdom, unless plankton_only=False)."
        )
    names = [SOURCE_BY_KEY[key].short_name if key in SOURCE_BY_KEY else key for key in datasets]
    figsize = (9.6, 2.6 + 0.42 * len(datasets))

    # matplotlib's own defaults, whatever the local matplotlibrc says: the paper's figure has them
    # (DejaVu Sans), so the picture is the same under any local settings. save_figure then keeps the
    # time of the call out of a .png, .pdf or .svg: a rerun in the same environment gives the file
    # again, byte for byte.
    with style.context("default"):
        if path is None:
            import matplotlib.pyplot as plt

            figure = plt.figure(figsize=figsize, layout="constrained")
        else:
            from matplotlib.figure import Figure

            # Not a pyplot figure: saving a file leaves the caller's session and its backend alone.
            figure = Figure(figsize=figsize, layout="constrained")
        axes = figure.subplots(2, 2)
        for axis, (metric, title, upper) in zip(axes.ravel(), FIGURE_PANELS, strict=True):
            values = metric_table(long, metric, ranks=ranks).select(ranks).to_numpy().astype(float)
            vmax = upper if upper is not None else max(float(np.nanmax(values)), 1e-9)
            image = axis.imshow(values, cmap="viridis", vmin=0.0, vmax=vmax, aspect="auto")
            axis.set_title(title, fontsize=11)
            axis.set_yticks(range(len(datasets)), labels=names, fontsize=8)
            axis.set_xticks(range(len(ranks)), labels=ranks, fontsize=8, rotation=45, ha="right", rotation_mode="anchor")
            # An axis of its own beside the panel, so that the bar is as tall as the panel whatever
            # the number of datasets; a sixteenth of the panel's width, as far away, as in the paper.
            colorbar = figure.colorbar(image, cax=axis.inset_axes((1.0625, 0.0, 0.0625, 1.0)))
            colorbar.ax.tick_params(labelsize=7)

        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_figure(figure, path, dpi=dpi)
    return figure
