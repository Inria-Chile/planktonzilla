"""
(c) Inria

Figure 4 of the paper: a t-SNE map of the features of the supervised ViT-B/16 classifier on the
in-domain test split, shown three times at increasing depth of the taxonomy ("Phylum of
Chromista", "Order of Bacillariophyceae", "Species of Chaetoceros").

It follows ``hierarchical_tsne_plot`` of notebooks/01. Metrics_paper.ipynb:

- *one* embedding is computed, on the samples of the first taxon of the walk (the root:
  kingdom Chromista); the later panels show nested subsets of the same map, with the same axes
  (a t-SNE of a subset is not a subset of the t-SNE);
- a panel selects the samples of its taxon and colours them by the next rank down (the last
  rank is coloured by itself); samples that do not have that rank are not drawn;
- colours are the ``tab20`` cycle in order of first appearance in the data, points have size 5
  and opacity 0.7, the legend sits under each panel in at most three columns, and the default
  20 x 10 inch figure at 100 dpi has the dimensions of the published picture.

Ranks
-----
The notebook reads the rank of a word from its position in the class name, as the evaluation
does (:mod:`planktonzilla.paper.taxonomic_metrics`). That is exact when no lineage skips a rank,
which holds for every class of the published revision. :func:`ranks_from_columns` takes the
ranks from the rank columns of a class-count table instead, for a dataset whose lineages have
gaps; :func:`positional_mismatches` lists the classes for which the two readings differ.

t-SNE itself
------------
The notebook calls openTSNE (``TSNE(n_components=2, perplexity=5, initialization="pca")``) with
no random state; this module fixes a seed. With the PCA initialisation the seed matters little:
drawn with openTSNE from the features the authors stored for the figure, the map of this module
shows the islands of the published picture at the same places and in the same colours.
The seed alone does not fix the positions: they depend on the number of threads as well (the
notebook's function takes 96 by default). A run with the same seed and the same number of threads
gives the same positions again, on the same type of processor and with the same versions of the
libraries. With another number of threads the islands are the same and the points move, far with
openTSNE. With scikit-learn that depends on the number of samples: from ten per feature on they
move by a thousandth of the map or not at all (measured at 20,000 synthetic points of 64 and of 768
features); with fewer its PCA uses random projections, and they move far (7,000 points of 768
features by 10 units at the median, on a map 176 units wide). On another type of processor, whose
sums differ in the last digits, they move with both libraries. The number of threads is in the
summary of a run and in the embedding it stores.
openTSNE is used when it is installed (it is in the ``dev`` dependency group, next to
matplotlib) and scikit-learn's implementation otherwise: the same method, another map, and many
times slower on the 2 x 10^5 samples of the figure.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from planktonzilla.paper.constants import RANK_NAMES, RANKS
from planktonzilla.paper.figures import save_figure
from planktonzilla.paper.inference import UNREADABLE, open_archive
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# The walk of the published figure: one panel per entry, in rank order.
FIGURE_4_HIERARCHY: dict[str, str] = {"kingdom": "chromista", "class": "bacillariophyceae", "genus": "chaetoceros"}
FIGURE_4_PERPLEXITY = 5.0
FIGURE_4_SEED = 42
FIGURE_4_FIGSIZE = (20.0, 10.0)
FIGURE_4_DPI = 100
BACKENDS = ("auto", "opentsne", "sklearn")
CATEGORY_ORDERS = ("appearance", "name", "count")

Ranks = Sequence[Sequence[str | None]]


@dataclass(frozen=True)
class Panel:
    """One panel of the figure.

    Attributes:
        level: The rank of the taxon the panel shows.
        target: That taxon.
        child_level: The rank the points are coloured by.
        title: The panel's title, as in the paper.
        positions: Indices, into the embedded samples, of the samples of the taxon.
        categories: The values of ``child_level`` among the samples of the taxon, in legend
            order.
        codes: For each of ``positions``, the index of its category, ``-1`` when the sample has
            no value at ``child_level`` (it is not drawn).
        counts: Number of samples of each category among *all* samples of the root taxon,
            whatever subset of them is embedded.
        selected: Number of samples of the taxon among all samples of the root taxon.
    """

    level: str
    target: str
    child_level: str
    title: str
    positions: np.ndarray
    categories: tuple[str, ...]
    codes: np.ndarray
    counts: tuple[int, ...]
    selected: int

    @property
    def drawn(self) -> int:
        """Number of points the panel draws."""
        return int((self.codes >= 0).sum())


def _clean(value) -> str | None:
    """A rank value, or ``None`` for a blank one (null, NaN, empty or white space)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value).strip() or None


def ranks_by_position(class_names: Sequence[str]) -> list[tuple[str | None, ...]]:
    """The seven ranks of every class, by position in its name (``None`` where it stops).

    Raises:
        ValueError: A name has more words than there are ranks.
    """
    table = []
    for name in class_names:
        parts = name.split()
        if len(parts) > len(RANK_NAMES):
            raise ValueError(f"«{name}» has {len(parts)} words for {len(RANK_NAMES)} ranks: it is not a lineage.")
        table.append(tuple(parts + [None] * (len(RANK_NAMES) - len(parts))))
    return table


def ranks_from_columns(class_names: Sequence[str], class_counts) -> list[tuple[str | None, ...]]:
    """The seven ranks of every class, from the rank columns of a class-count table.

    Args:
        class_names: Lineages, as :func:`planktonzilla.paper.metadata.with_lineage` writes them.
        class_counts: The table of :func:`planktonzilla.paper.metadata.class_counts` (or the one
            shipped with the package) for the dataset the classes come from.

    Returns:
        One tuple per class. A class that the table does not have, or that it has with two
        different rank readings, is read by position.
    """
    from planktonzilla.paper.metadata import with_lineage

    columns: dict[str, set[tuple[str | None, ...]]] = {}
    for row in with_lineage(class_counts).select("lineage", *RANKS).unique().iter_rows():
        columns.setdefault(row[0], set()).add(tuple(_clean(value) for value in row[1:]))
    by_position = ranks_by_position(class_names)
    fallback = [name for name in class_names if len(columns.get(name, ())) != 1]
    if fallback:
        logger.info(
            f"{len(fallback)} of {len(class_names)} classes read by position (not in the class table, or ambiguous there)."
        )
    return [
        next(iter(columns[name])) if len(columns.get(name, ())) == 1 else by_position[index]
        for index, name in enumerate(class_names)
    ]


def positional_mismatches(class_names: Sequence[str], ranks: Ranks) -> list[str]:
    """The classes whose rank columns differ from the reading of their name by position."""
    return [
        name
        for name, positional, given in zip(class_names, ranks_by_position(class_names), ranks, strict=True)
        if positional != tuple(given)
    ]


def _selected_levels(hierarchy: Mapping[str, str]) -> list[str]:
    unknown = sorted(set(hierarchy) - set(RANK_NAMES))
    if unknown:
        raise ValueError(f"Unknown rank(s) {unknown}; expected some of {RANK_NAMES}.")
    if not hierarchy:
        raise ValueError("The hierarchy is empty: give at least the root taxon, e.g. {'kingdom': 'chromista'}.")
    return [level for level in RANK_NAMES if level in hierarchy]


def _target(hierarchy: Mapping[str, str], level: str) -> str:
    return str(hierarchy[level]).strip().lower()


def _of_taxon(ranks: Ranks, column: int, target: str) -> np.ndarray:
    """Which classes have ``target`` at a rank (compared without regard to case)."""
    return np.array([(row[column] or "").lower() == target for row in ranks], dtype=bool)


def root_mask(labels: np.ndarray, ranks: Ranks, hierarchy: Mapping[str, str] = FIGURE_4_HIERARCHY) -> np.ndarray:
    """The samples of the first taxon of the walk: those the embedding is computed on."""
    level = _selected_levels(hierarchy)[0]
    is_root = _of_taxon(ranks, RANK_NAMES.index(level), _target(hierarchy, level))
    return is_root[np.asarray(labels, dtype=np.int64)]


def build_panels(
    root_labels: np.ndarray,
    ranks: Ranks,
    hierarchy: Mapping[str, str] = FIGURE_4_HIERARCHY,
    *,
    category_order: str = "appearance",
    sample_order: np.ndarray | None = None,
) -> list[Panel]:
    """The panels of the walk, for the class indices of the root samples (in their order).

    Args:
        root_labels: Class index of every sample of the root taxon.
        ranks: The seven ranks of every class (:func:`ranks_by_position` or
            :func:`ranks_from_columns`).
        hierarchy: ``{rank: taxon}`` of the walk.
        category_order: Legend (and colour) order: ``appearance`` (first appearance among the
            root samples, as the notebook), ``name`` or ``count`` (largest first, then by name).
        sample_order: For ``appearance``: the place of every root sample in the order the
            categories are met in. ``None`` -> the order of ``root_labels``. The notebook meets
            them in the order of the published split, which is not the order a materialised
            split is stored in.
    """
    if category_order not in CATEGORY_ORDERS:
        raise ValueError(f"category_order must be one of {CATEGORY_ORDERS}; got {category_order!r}.")
    root_labels = np.asarray(root_labels, dtype=np.int64)
    if sample_order is not None and len(sample_order) != len(root_labels):
        raise ValueError(f"{len(sample_order):,} order values for {len(root_labels):,} samples.")
    mask = np.ones(len(root_labels), dtype=bool)
    panels = []
    for level in _selected_levels(hierarchy):
        column = RANK_NAMES.index(level)
        target = _target(hierarchy, level)
        mask = mask & _of_taxon(ranks, column, target)[root_labels]
        child_column = min(column + 1, len(RANK_NAMES) - 1)
        positions = np.flatnonzero(mask)
        values = [ranks[label][child_column] for label in root_labels[positions]]
        met = range(len(values)) if sample_order is None else np.argsort(np.asarray(sample_order)[positions], kind="stable")
        seen: dict[str, int] = {}
        for position in met:
            value = values[position]
            if value is not None:
                seen[value] = seen.get(value, 0) + 1
        if category_order == "name":
            categories = tuple(sorted(seen))
        elif category_order == "count":
            categories = tuple(sorted(seen, key=lambda category: (-seen[category], category)))
        else:
            categories = tuple(seen)
        index = {category: code for code, category in enumerate(categories)}
        panels.append(
            Panel(
                level=level,
                target=target,
                child_level=RANK_NAMES[child_column],
                title=f"{RANK_NAMES[child_column].capitalize()} of {target.capitalize()}",
                positions=positions,
                categories=categories,
                codes=np.array([index.get(value, -1) for value in values], dtype=np.int64),
                counts=tuple(seen[category] for category in categories),
                selected=int(positions.size),
            )
        )
    return panels


def restrict(panel: Panel, kept: np.ndarray, total: int) -> Panel:
    """A panel over a subset of the root samples.

    Args:
        panel: A panel over all ``total`` root samples.
        kept: Increasing positions, among the root samples, of those that are embedded.
        total: Number of root samples.

    Returns:
        The panel with ``positions`` indexing the embedded samples; categories, colours and
        counts are unchanged, so that a subsample is coloured as the whole would be.
    """
    lookup = np.full(total, -1, dtype=np.int64)
    lookup[np.asarray(kept, dtype=np.int64)] = np.arange(len(kept))
    moved = lookup[panel.positions]
    present = moved >= 0
    return replace(panel, positions=moved[present], codes=panel.codes[present])


def subsample(strata: np.ndarray, max_samples: int | None, seed: int = FIGURE_4_SEED, *, min_per_class: int = 20) -> np.ndarray:
    """Positions of a stratified subset of at most about ``max_samples`` samples, increasing.

    Every class keeps its share of ``max_samples`` and at least ``min_per_class`` samples (all
    of them when it has fewer), so that the rare classes of the deepest panel stay visible; the
    result can therefore exceed ``max_samples`` by these floors.

    Args:
        strata: Class index of every sample.
        max_samples: Target size. ``None``, or at least the number of samples -> all of them.
        seed: Seed of the draw.
        min_per_class: Floor per class.
    """
    strata = np.asarray(strata)
    total = len(strata)
    if max_samples is None or max_samples >= total:
        return np.arange(total)
    if max_samples < 1:
        raise ValueError(f"max_samples must be positive; got {max_samples}.")
    rng = np.random.default_rng(seed)
    kept = []
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        size = min(members.size, max(min_per_class, members.size * max_samples // total))
        kept.append(members if size == members.size else rng.choice(members, size=size, replace=False))
    return np.sort(np.concatenate(kept))


def resolve_backend(backend: str = "auto") -> str:
    """``opentsne`` when asked for or installed, else ``sklearn``."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}; got {backend!r}.")
    if backend == "sklearn":
        return backend
    try:
        import openTSNE  # noqa: F401
    except ImportError:
        if backend == "opentsne":
            raise ImportError(
                "openTSNE is not installed: `uv sync` (it is in the dev group) or `pip install openTSNE`."
            ) from None
        return "sklearn"
    return "opentsne"


def backend_version(backend: str) -> str | None:
    """The installed version of the library behind a backend (``None`` when it is not installed)."""
    from importlib.metadata import PackageNotFoundError, version

    package = {"opentsne": "openTSNE", "sklearn": "scikit-learn"}.get(backend)
    try:
        return version(package) if package else None
    except PackageNotFoundError:
        return None


def effective_perplexity(samples: int, perplexity: float = FIGURE_4_PERPLEXITY) -> float:
    """The perplexity a t-SNE of ``samples`` points can use: at most ``(samples - 1) / 3``."""
    return float(min(perplexity, (samples - 1) / 3))


def resolve_jobs(n_jobs: int | None) -> int:
    """The number of threads an embedding runs on: ``n_jobs``, or every core when it is ``None``.

    A negative number counts from the cores, as openTSNE and scikit-learn read it (``-1``: every
    core, ``-2``: all but one). The number returned is the one a run records, and the positions
    depend on it: it is always a number of threads, never ``-1``.
    """
    cores = os.cpu_count() or 1
    if n_jobs is None:
        return cores
    if n_jobs == 0:
        raise ValueError("n_jobs is a number of threads: it cannot be 0.")
    return n_jobs if n_jobs > 0 else max(1, cores + 1 + n_jobs)


def embed(
    features: np.ndarray,
    *,
    perplexity: float = FIGURE_4_PERPLEXITY,
    seed: int = FIGURE_4_SEED,
    backend: str = "auto",
    n_jobs: int | None = None,
) -> np.ndarray:
    """Two-dimensional t-SNE of ``features`` (PCA initialisation, as in the notebook).

    Args:
        features: ``(samples, dimensions)``; cast to float32 (the stored CLIP features are
            float16).
        perplexity: Lowered to ``(samples - 1) / 3`` when there are too few samples for it.
        seed: Random state.
        backend: ``auto``, ``opentsne`` or ``sklearn``.
        n_jobs: Threads (:func:`resolve_jobs`). ``None`` -> all cores. The positions depend on
            it as they do on the seed (with scikit-learn hardly, from ten samples per feature on):
            on the same type of processor the same map comes out of the same two numbers.

    Returns:
        ``(samples, 2)`` float64 coordinates.
    """
    features = np.ascontiguousarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) < 4:
        raise ValueError(f"t-SNE needs a (samples, dimensions) array of at least four samples; got {features.shape}.")
    if not np.isfinite(features).all():
        raise ValueError("The features hold NaN or infinite values.")
    used = effective_perplexity(len(features), perplexity)
    if used < perplexity:
        logger.warning(f"Perplexity lowered from {perplexity:g} to {used:g}: only {len(features)} samples.")
    backend = resolve_backend(backend)
    jobs = resolve_jobs(n_jobs)
    logger.info(
        f"t-SNE of {len(features):,} samples ({features.shape[1]} dimensions), perplexity {used:g}, seed {seed}, "
        f"{jobs} thread(s), {backend}."
    )
    from threadpoolctl import threadpool_limits  # a dependency of scikit-learn, which both libraries need

    if backend == "opentsne":
        from openTSNE import TSNE

        fit = TSNE(n_components=2, perplexity=used, initialization="pca", random_state=seed, n_jobs=jobs).fit
    else:
        from sklearn.manifold import TSNE

        model = TSNE(n_components=2, perplexity=used, init="pca", learning_rate="auto", random_state=seed, n_jobs=jobs)
        fit = model.fit_transform
    # Neither library's n_jobs covers the whole computation. The PCA start is the BLAS library's,
    # which takes a thread per core of the machine and whose sums can differ in the last digits
    # with their number: the same seed and n_jobs then give other positions on a machine with more
    # cores. scikit-learn's gradient takes every core as well, through OpenMP. The limit reaches the
    # libraries that are loaded when it is set, and no other: hence the imports above, and not here.
    with threadpool_limits(limits=jobs):
        return np.asarray(fit(features), dtype=np.float64)


def plot_panels(
    embedding: np.ndarray,
    panels: Sequence[Panel],
    out: str | os.PathLike | Sequence[str | os.PathLike] | None = None,
    *,
    figsize: tuple[float, float] = FIGURE_4_FIGSIZE,
    point_size: float = 5,
    alpha: float = 0.7,
    dpi: int = FIGURE_4_DPI,
    colormap: str = "tab20",
    margin: float = 5.0,
    rasterized: bool = True,
    show_unlabelled: bool = False,
):
    """Draw the panels of a walk over one embedding.

    Args:
        embedding: ``(embedded samples, 2)`` coordinates.
        panels: From :func:`build_panels` (and :func:`restrict`), for the same samples.
        out: Where to save the figure (``.png``, ``.pdf``, ...): one path or several. ``None``
            -> not saved.
        figsize: Figure size in inches.
        point_size: Marker area.
        alpha: Marker opacity.
        dpi: Resolution of a raster output.
        colormap: Qualitative colour map the categories cycle through.
        margin: Space around the embedding, in its units (the notebook's 5).
        rasterized: Draw the points as an image inside a vector output (a PDF of 3 x 10^5
            markers is otherwise unusable).
        show_unlabelled: Also draw, in grey, the samples of a panel's taxon that have no value
            at the rank it is coloured by. The published figure leaves them out.

    Returns:
        The matplotlib figure: a pyplot figure when ``out`` is ``None``, otherwise a figure that
        pyplot does not know (saving a file leaves the caller's session and its backend alone).
    """
    from matplotlib import colormaps, style

    # The published picture has matplotlib's own fonts and frames; a local matplotlibrc must not
    # change what a rerun draws.
    with style.context("default"):
        return _draw_panels(
            np.asarray(embedding),
            panels,
            out,
            figsize=figsize,
            point_size=point_size,
            alpha=alpha,
            dpi=dpi,
            colours=colormaps[colormap],
            margin=margin,
            rasterized=rasterized,
            show_unlabelled=show_unlabelled,
        )


def _draw_panels(embedding, panels, out, *, figsize, point_size, alpha, dpi, colours, margin, rasterized, show_unlabelled):
    """:func:`plot_panels`, under the style it has set."""
    x_min, x_max = embedding[:, 0].min() - margin, embedding[:, 0].max() + margin
    y_min, y_max = embedding[:, 1].min() - margin, embedding[:, 1].max() + margin

    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    if out is None:
        import matplotlib.pyplot as plt

        figure = plt.figure(figsize=figsize)
    else:
        from matplotlib.figure import Figure

        figure = Figure(figsize=figsize)
    axes = figure.subplots(rows, columns, squeeze=False).reshape(-1)

    legend_rows = 1
    for axis, panel in zip(axes, panels, strict=False):
        points = embedding[panel.positions]
        if show_unlabelled and (panel.codes < 0).any():
            blank = panel.codes < 0
            axis.scatter(
                points[blank, 0], points[blank, 1], s=point_size, alpha=0.3, color="#c8c8c8", zorder=0, rasterized=rasterized
            )
        for code, category in enumerate(panel.categories):
            selected = panel.codes == code
            axis.scatter(
                points[selected, 0],
                points[selected, 1],
                s=point_size,
                alpha=alpha,
                color=colours(code % colours.N),
                label=category,
                rasterized=rasterized,
            )
        axis.set_xlim(x_min, x_max)
        axis.set_ylim(y_min, y_max)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(panel.title, fontsize=16)
        if panel.categories:
            legend_columns = min(3, len(panel.categories))
            legend_rows = max(legend_rows, int(np.ceil(len(panel.categories) / legend_columns)))
            axis.legend(
                markerscale=2,
                loc="upper center",
                bbox_to_anchor=(0, -0.1, 1, 0),
                ncol=legend_columns,
                fontsize="small",
                frameon=True,
            )
    for axis in axes[len(panels) :]:
        axis.axis("off")
    figure.subplots_adjust(hspace=0.15, wspace=0.1, bottom=min(0.9, 0.1 + 0.05 * legend_rows))

    if out is not None:
        for path in [out] if isinstance(out, (str, os.PathLike)) else list(out):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_figure(figure, path, dpi=dpi, bbox_inches="tight")
            logger.info(f"Figure 4 written to {path}")
    return figure


def plot_figure4(
    features: np.ndarray | None,
    labels: np.ndarray,
    class_names: Sequence[str],
    out: str | os.PathLike | Sequence[str | os.PathLike] | None = None,
    *,
    ranks: Ranks | None = None,
    hierarchy: Mapping[str, str] = FIGURE_4_HIERARCHY,
    perplexity: float = FIGURE_4_PERPLEXITY,
    seed: int = FIGURE_4_SEED,
    backend: str = "auto",
    max_samples: int | None = None,
    min_per_class: int = 20,
    category_order: str = "appearance",
    sample_order: np.ndarray | None = None,
    n_jobs: int | None = None,
    reuse: Mapping[str, np.ndarray] | None = None,
    **figure_options,
) -> dict:
    """Embed the samples of the root taxon and draw the figure.

    Args:
        features: Features of the evaluated samples, one row each (not read when ``reuse`` is
            given, and may then be ``None``).
        labels: Their class indices.
        class_names: The lineage of each class index.
        out: Where to save the figure (one path or several).
        ranks: The seven ranks of every class. ``None`` -> read from the position of the words
            of the class names, as the notebook does.
        hierarchy: ``{rank: taxon}`` of the walk; the first rank is the root.
        perplexity: t-SNE perplexity (the notebook's default is 5).
        seed: Seed of the embedding and of the subsample.
        backend: ``auto``, ``opentsne`` or ``sklearn``.
        max_samples: Embed a stratified subset of the root samples of about this size
            (:func:`subsample`). ``None`` -> all of them, as in the paper.
        min_per_class: Floor per class of that subset.
        category_order: Legend order (:func:`build_panels`).
        sample_order: The place of every sample in the order ``appearance`` refers to
            (:func:`build_panels`). ``None`` -> the order of the arrays.
        n_jobs: Threads. ``None`` -> all cores. Recorded in the summary: the positions depend
            on it (:func:`embed`).
        reuse: The ``embedding`` and ``positions`` of an earlier call (:func:`load_embedding`),
            to draw again without computing the t-SNE.
        **figure_options: Passed to :func:`plot_panels`.

    Returns:
        ``{"embedding", "positions" (of the embedded samples in the input), "labels" (theirs),
        "panels", "summary"}``; ``summary`` holds the settings and the counts of each panel.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if features is not None and len(features) != len(labels):
        raise ValueError(f"{len(features):,} feature rows for {len(labels):,} labels.")
    if labels.size and (labels.min() < 0 or labels.max() >= len(class_names)):
        raise ValueError(f"Labels range over {labels.min()}..{labels.max()} for {len(class_names)} class names.")
    ranks = ranks_by_position(class_names) if ranks is None else ranks
    if len(ranks) != len(class_names):
        raise ValueError(f"{len(ranks)} rank rows for {len(class_names)} class names.")
    root = np.flatnonzero(root_mask(labels, ranks, hierarchy))
    root_level = _selected_levels(hierarchy)[0]
    if root.size == 0:
        raise ValueError(f"No sample has {root_level} «{_target(hierarchy, root_level)}».")
    if sample_order is not None and len(sample_order) != len(labels):
        raise ValueError(f"{len(sample_order):,} order values for {len(labels):,} labels.")
    root_order = None if sample_order is None else np.asarray(sample_order)[root]
    full_panels = build_panels(labels[root], ranks, hierarchy, category_order=category_order, sample_order=root_order)

    started = time.perf_counter()
    if reuse is not None:
        kept_positions = np.asarray(reuse["positions"], dtype=np.int64)
        embedding = np.asarray(reuse["embedding"], dtype=np.float64)
        increasing = kept_positions.size < 2 or bool((np.diff(kept_positions) > 0).all())
        if len(embedding) != len(kept_positions) or not increasing or not np.isin(kept_positions, root).all():
            raise ValueError("The stored embedding does not belong to these samples and this root taxon.")
        if "labels" in reuse and not np.array_equal(np.asarray(reuse["labels"]), labels[kept_positions]):
            raise ValueError("The stored embedding was computed for other labels.")
        kept = np.searchsorted(root, kept_positions)
        resolved = str(reuse.get("backend", "stored"))
        used_perplexity = float(reuse.get("perplexity", perplexity))
        used_seed = int(reuse.get("seed", seed))
        # Of the run that computed it, not of this one; an embedding stored before they were kept has none.
        used_jobs = int(reuse["n_jobs"]) if "n_jobs" in reuse else None
        used_version = str(reuse["backend_version"]) if "backend_version" in reuse else None
    else:
        if features is None:
            raise ValueError("features are needed unless a stored embedding is reused.")
        kept = subsample(labels[root], max_samples, seed, min_per_class=min_per_class)
        kept_positions = root[kept]
        resolved = resolve_backend(backend)
        used_perplexity = effective_perplexity(len(kept), perplexity)
        used_seed = seed
        used_jobs = resolve_jobs(n_jobs)
        used_version = backend_version(resolved)
        # Sorted positions, one read: `features` may be a memory-mapped file of every sample.
        embedding = embed(
            np.asarray(features[kept_positions]), perplexity=perplexity, seed=seed, backend=resolved, n_jobs=used_jobs
        )
    seconds = time.perf_counter() - started

    panels = [restrict(panel, kept, root.size) for panel in full_panels]
    plot_panels(embedding, panels, out, **figure_options)
    summary = {
        "hierarchy": {level: _target(hierarchy, level) for level in _selected_levels(hierarchy)},
        "samples": int(labels.size),
        "root_samples": int(root.size),
        "embedded_samples": len(kept),
        "perplexity": used_perplexity,
        "seed": used_seed,
        "n_jobs": used_jobs,
        "backend": resolved,
        "backend_version": used_version,
        "reused_embedding": reuse is not None,
        "seconds": round(seconds, 1),
        "category_order": category_order,
        "panels": [
            {
                "title": panel.title,
                "taxon": {panel.level: panel.target},
                "coloured_by": panel.child_level,
                "samples": panel.selected,
                "samples_with_that_rank": int(sum(panel.counts)),
                "drawn": panel.drawn,
                "categories": dict(zip(panel.categories, panel.counts, strict=True)),
            }
            for panel in panels
        ],
    }
    return {
        "embedding": embedding,
        "positions": kept_positions,
        "labels": labels[kept_positions],
        "panels": panels,
        "summary": summary,
    }


def save_embedding(result: Mapping, path: str | os.PathLike) -> Path:
    """Store the embedding of a :func:`plot_figure4` result, to draw it again later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    # What the positions are a function of, beside the features: kept with them.
    settings = {
        "perplexity": np.float64(summary["perplexity"]),
        "seed": np.int64(summary["seed"]),
        "backend": np.array(summary["backend"]),
    }
    if summary.get("n_jobs") is not None:
        settings["n_jobs"] = np.int64(summary["n_jobs"])
    if summary.get("backend_version") is not None:
        settings["backend_version"] = np.array(summary["backend_version"])
    np.savez(
        path,
        embedding=np.asarray(result["embedding"], dtype=np.float32),
        positions=np.asarray(result["positions"], dtype=np.int64),
        labels=np.asarray(result["labels"], dtype=np.int64),
        **settings,
    )
    return path


def load_embedding(path: str | os.PathLike) -> dict:
    """Read a file of :func:`save_embedding`, for the ``reuse`` argument of :func:`plot_figure4`."""
    with open_archive(path) as data:
        stored = {name: data[name] for name in data.files}
    if not {"embedding", "positions"} <= set(stored):
        raise ValueError(f"{path} is not an embedding that `pz_paper figure4` stored: it holds {sorted(stored)}.")
    for name in ("perplexity", "seed", "backend", "n_jobs", "backend_version"):
        if name in stored:
            stored[name] = stored[name].item()
    return stored


def category_table(panels: Sequence[Panel]) -> list[dict]:
    """One row per legend entry: ``panel`` (1-based), ``title``, ``category`` and ``samples``."""
    return [
        {"panel": number, "title": panel.title, "category": category, "samples": count}
        for number, panel in enumerate(panels, start=1)
        for category, count in zip(panel.categories, panel.counts, strict=True)
    ]


def load_features(archive: str | os.PathLike, *, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of an ``.npz``: this package's embeddings, or the notebook's arrays.

    Args:
        archive: A file holding ``features`` and ``labels`` (this package) or ``y_true`` (the
            notebook).
        mmap: Map the features instead of reading them: the features of every test sample are
            1.8 GB and the figure needs a third of them. Only an uncompressed archive (what
            ``np.savez`` writes) can be mapped; any other is read. Mapped features are not
            compared with the checksum the archive keeps of them, as read ones are.
    """
    with open_archive(archive) as data:
        label_key = "labels" if "labels" in data.files else "y_true"
        if "features" not in data.files or label_key not in data.files:
            raise ValueError(f"{archive} must hold «features» and «labels» (or «y_true»); it holds {data.files}.")
        labels = np.asarray(data[label_key], dtype=np.int64).reshape(-1)
        mapped = _map_member(archive, "features.npy") if mmap else None
        return (mapped if mapped is not None else data["features"]), labels


def _map_member(archive: str | os.PathLike, member: str) -> np.ndarray | None:
    """Memory-map a ``.npy`` member of an ``.npz``; ``None`` when it cannot be (it is then read)."""
    import zipfile

    with zipfile.ZipFile(archive) as bundle:
        info = bundle.getinfo(member)
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(archive, "rb") as handle:
        # A local file header is 30 bytes, then the name and the extra field, then the data.
        handle.seek(info.header_offset)
        local = handle.read(30)
        start = info.header_offset + 30 + int.from_bytes(local[26:28], "little") + int.from_bytes(local[28:30], "little")
        handle.seek(start)
        try:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                return None
        except UNREADABLE:  # a damaged file: reading the member says so and names it
            return None
        offset = handle.tell()
    size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if dtype.hasobject or offset + size != start + info.file_size:  # the header and the array must fill the member exactly
        return None
    return np.memmap(archive, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")
