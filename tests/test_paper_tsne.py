"""
(c) Inria

Tests of ``planktonzilla.paper.tsne``: the selection, the embedding and the drawing of Figure 4
of the paper. Synthetic features, no network, no model.
"""

import logging
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from planktonzilla.paper import metadata, tsne
from planktonzilla.paper.constants import RANKS, REFERENCE_SPLIT

CHAETOCEROS = "chromista heterokontophyta bacillariophyceae chaetocerotanae chaetocerotaceae chaetoceros"
NAMES = [
    f"{CHAETOCEROS} danicus",  # 0
    f"{CHAETOCEROS} socialis",  # 1
    CHAETOCEROS,  # 2: a genus without a species
    "chromista heterokontophyta bacillariophyceae rhizosoleniales",  # 3
    "chromista heterokontophyta bacillariophyceae",  # 4: a class without an order
    "chromista myzozoa dinophyceae gonyaulacales",  # 5
    "chromista ciliophora",  # 6
    "chromista",  # 7: a kingdom without a phylum
    "animalia arthropoda copepoda",  # 8: outside the root
]
PER_CLASS = 12


def blobs(names=NAMES, per_class=PER_CLASS, dimensions=8, seed=0):
    """``per_class`` samples of every class around its own centre, classes interleaved."""
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(len(names)), per_class)
    centres = rng.normal(size=(len(names), dimensions)) * 8
    return (centres[labels] + rng.normal(size=(len(labels), dimensions))).astype(np.float32), labels


def panels_of(labels, names=NAMES, **options):
    ranks = tsne.ranks_by_position(names)
    root = np.flatnonzero(tsne.root_mask(labels, ranks))
    return root, tsne.build_panels(labels[root], ranks, **options)


# ----------------------------------------------------------------------------------------
# Ranks
# ----------------------------------------------------------------------------------------


def test_ranks_by_position_pads_a_short_lineage():
    assert tsne.ranks_by_position(["chromista ciliophora", ""]) == [
        ("chromista", "ciliophora", None, None, None, None, None),
        (None,) * 7,
    ]


def test_ranks_by_position_refuses_a_name_that_is_not_a_lineage():
    with pytest.raises(ValueError, match="8 words"):
        tsne.ranks_by_position(["a b c d e f g h"])


def test_every_published_class_reads_the_same_by_position_and_by_column():
    """The premise of reading a rank from the position of a word: no published lineage skips a rank."""
    counts = metadata.bundled_class_counts()
    plankton = metadata.with_lineage(counts.filter(pl.col("plankton").fill_null(False))).filter(pl.col("lineage") != "")
    names = sorted(set(plankton["lineage"].to_list()))
    assert len(names) == REFERENCE_SPLIT["classes"]["all"]
    ranks = tsne.ranks_from_columns(names, counts)
    assert tsne.positional_mismatches(names, ranks) == []
    assert ranks == tsne.ranks_by_position(names)


def class_table(rows):
    """A class-count table with the given rank rows (one image each)."""
    return pl.DataFrame(
        [dict(zip(RANKS, row, strict=True)) | {"n": 1} for row in rows],
        schema={**dict.fromkeys(RANKS, pl.String), "n": pl.Int64},
    )


def test_rank_columns_are_used_where_a_lineage_skips_a_rank():
    gap = ("chromista", "heterokontophyta", "bacillariophyceae", "", "chaetocerotaceae", "chaetoceros", "danicus")
    name = " ".join(value for value in gap if value)
    table = class_table([gap])
    ranks = tsne.ranks_from_columns([name], table)
    assert ranks == [("chromista", "heterokontophyta", "bacillariophyceae", None, "chaetocerotaceae", "chaetoceros", "danicus")]
    assert tsne.positional_mismatches([name], ranks) == [name]

    labels = np.zeros(6, dtype=np.int64)
    by_column = tsne.build_panels(labels, ranks)
    assert [panel.selected for panel in by_column] == [6, 6, 6]
    assert by_column[1].categories == ()  # no order to colour by
    assert by_column[2].categories == ("danicus",)
    # By position the genus is read one rank too high: the genus panel finds nothing.
    by_position = tsne.build_panels(labels, tsne.ranks_by_position([name]))
    assert [panel.selected for panel in by_position] == [6, 6, 0]


def test_rank_columns_fall_back_to_position_for_unknown_and_ambiguous_classes(caplog):
    ambiguous = "a b c"
    table = class_table([("a", "b", "c", "", "", "", ""), ("a", "b", "", "c", "", "", "")])
    with caplog.at_level(logging.INFO, logger="planktonzilla.paper.tsne"):
        ranks = tsne.ranks_from_columns([ambiguous, "x y"], table)
    assert ranks == tsne.ranks_by_position([ambiguous, "x y"])
    assert "2 of 2 classes read by position" in caplog.text


# ----------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------


def test_panels_walk_the_taxonomy():
    _, labels = blobs()
    root, panels = panels_of(labels)
    assert len(root) == 8 * PER_CLASS
    assert [panel.title for panel in panels] == ["Phylum of Chromista", "Order of Bacillariophyceae", "Species of Chaetoceros"]
    assert [(panel.level, panel.child_level) for panel in panels] == [
        ("kingdom", "phylum"),
        ("class", "order"),
        ("genus", "species"),
    ]
    assert [panel.selected for panel in panels] == [8 * PER_CLASS, 5 * PER_CLASS, 3 * PER_CLASS]
    assert [panel.drawn for panel in panels] == [7 * PER_CLASS, 4 * PER_CLASS, 2 * PER_CLASS]
    # First appearance in the data: classes are interleaved 0, 1, 2, ...
    assert panels[0].categories == ("heterokontophyta", "myzozoa", "ciliophora")
    assert panels[0].counts == (5 * PER_CLASS, PER_CLASS, PER_CLASS)
    assert panels[1].categories == ("chaetocerotanae", "rhizosoleniales")
    assert panels[2].categories == ("danicus", "socialis")
    # Each panel is a subset of the one before, over the same samples.
    assert set(panels[1].positions) <= set(panels[0].positions)
    assert set(panels[2].positions) <= set(panels[1].positions)
    for panel in panels:
        assert len(panel.codes) == len(panel.positions)
        assert sum(panel.counts) == panel.drawn


def test_the_last_rank_is_coloured_by_itself():
    labels = np.array([0, 0, 1, 2])
    ranks = tsne.ranks_by_position(NAMES)
    (panel,) = tsne.build_panels(labels, ranks, {"species": "danicus"})
    assert (panel.title, panel.child_level, panel.categories, panel.selected) == (
        "Species of Danicus",
        "species",
        ("danicus",),
        2,
    )


@pytest.mark.parametrize(
    ("order", "expected"),
    [("name", ("ciliophora", "heterokontophyta", "myzozoa")), ("count", ("heterokontophyta", "ciliophora", "myzozoa"))],
)
def test_category_order(order, expected):
    _, labels = blobs()
    _, panels = panels_of(labels, category_order=order)
    assert panels[0].categories == expected
    assert dict(zip(panels[0].categories, panels[0].counts, strict=True))["heterokontophyta"] == 5 * PER_CLASS


def test_appearance_follows_the_given_sample_order():
    _, labels = blobs()
    root, _ = panels_of(labels)
    reversed_order = np.arange(len(root))[::-1]  # the last sample is met first
    _, panels = panels_of(labels, sample_order=reversed_order)
    assert panels[0].categories == ("ciliophora", "myzozoa", "heterokontophyta")
    with pytest.raises(ValueError, match="order values"):
        panels_of(labels, sample_order=reversed_order[:-1])


def test_taxa_are_matched_without_regard_to_case():
    names = ["Chromista Ciliophora", "Animalia"]
    ranks = tsne.ranks_by_position(names)
    labels = np.array([0, 1, 0])
    assert tsne.root_mask(labels, ranks, {"kingdom": " CHROMISTA "}).tolist() == [True, False, True]
    (panel,) = tsne.build_panels(labels[[0, 2]], ranks, {"kingdom": "chromista"})
    assert panel.title == "Phylum of Chromista"
    assert panel.categories == ("Ciliophora",)


def test_invalid_walks_are_refused():
    ranks = tsne.ranks_by_position(NAMES)
    labels = np.zeros(3, dtype=np.int64)
    with pytest.raises(ValueError, match="Unknown rank"):
        tsne.build_panels(labels, ranks, {"tribe": "x"})
    with pytest.raises(ValueError, match="empty"):
        tsne.build_panels(labels, ranks, {})
    with pytest.raises(ValueError, match="category_order"):
        tsne.build_panels(labels, ranks, category_order="size")


# ----------------------------------------------------------------------------------------
# Subsampling
# ----------------------------------------------------------------------------------------


def test_subsample_is_stratified_with_a_floor():
    sizes = [5000, 300, 30, 3, 1]
    strata = np.repeat(np.arange(len(sizes)), sizes)
    kept = tsne.subsample(strata, 500, seed=42, min_per_class=20)
    assert np.bincount(strata[kept]).tolist() == [468, 28, 20, 3, 1]
    assert (np.diff(kept) > 0).all()
    assert np.array_equal(kept, tsne.subsample(strata, 500, seed=42, min_per_class=20))
    assert not np.array_equal(kept, tsne.subsample(strata, 500, seed=7, min_per_class=20))


def test_subsample_keeps_everything_when_not_asked_for_less():
    strata = np.array([0, 0, 1])
    assert tsne.subsample(strata, None).tolist() == [0, 1, 2]
    assert tsne.subsample(strata, 3).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="positive"):
        tsne.subsample(strata, 0)


def test_restrict_keeps_categories_colours_and_counts():
    _, labels = blobs()
    root, panels = panels_of(labels)
    kept = np.arange(0, len(root), 3)
    for panel in panels:
        small = tsne.restrict(panel, kept, len(root))
        assert (small.categories, small.counts, small.selected) == (panel.categories, panel.counts, panel.selected)
        # The same samples, now indexed within the subset, with the codes they had.
        assert np.array_equal(kept[small.positions], np.intersect1d(panel.positions, kept))
        codes = dict(zip(panel.positions.tolist(), panel.codes.tolist(), strict=True))
        assert small.codes.tolist() == [codes[position] for position in kept[small.positions].tolist()]


# ----------------------------------------------------------------------------------------
# Embedding
# ----------------------------------------------------------------------------------------


@pytest.fixture(params=["sklearn", "opentsne"])
def backend(request):
    if request.param == "opentsne":
        pytest.importorskip("openTSNE")
    return request.param


def test_embed_is_two_dimensional_and_repeatable(backend):
    features, _ = blobs(per_class=6)
    first = tsne.embed(features, seed=3, backend=backend, n_jobs=1)
    assert first.shape == (len(features), 2)
    assert first.dtype == np.float64
    assert np.isfinite(first).all()
    assert np.array_equal(first, tsne.embed(features, seed=3, backend=backend, n_jobs=1))


def test_embed_accepts_half_precision_features(backend):
    features, _ = blobs(per_class=6)
    assert tsne.embed(features.astype(np.float16), backend=backend, n_jobs=1).shape == (len(features), 2)


def test_embed_refuses_what_it_cannot_embed():
    features, _ = blobs(per_class=4)
    with pytest.raises(ValueError, match="at least four samples"):
        tsne.embed(features[:3], backend="sklearn")
    with pytest.raises(ValueError, match="at least four samples"):
        tsne.embed(features[:, 0], backend="sklearn")
    broken = features.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        tsne.embed(broken, backend="sklearn")
    with pytest.raises(ValueError, match="backend must be one of"):
        tsne.embed(features, backend="umap")


def test_perplexity_is_lowered_for_a_handful_of_samples(caplog):
    assert tsne.effective_perplexity(200_000) == 5.0
    assert tsne.effective_perplexity(10) == 3.0
    features, _ = blobs(per_class=1)  # nine samples
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.tsne"):
        assert tsne.embed(features, backend="sklearn", n_jobs=1).shape == (9, 2)
    assert "Perplexity lowered from 5 to" in caplog.text


def test_resolve_backend(monkeypatch):
    assert tsne.resolve_backend("sklearn") == "sklearn"
    assert tsne.backend_version("sklearn")
    assert tsne.backend_version("stored") is None
    # Without openTSNE, `auto` falls back and an explicit request says how to install it.
    import builtins

    real_import = builtins.__import__

    def without_opentsne(name, *args, **kwargs):
        if name == "openTSNE":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_opentsne)
    assert tsne.resolve_backend("auto") == "sklearn"
    with pytest.raises(ImportError, match="openTSNE is not installed"):
        tsne.resolve_backend("opentsne")


# ----------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------


def synthetic_embedding(count, seed=1):
    return np.random.default_rng(seed).normal(size=(count, 2)) * 30


def test_plot_panels_draws_the_notebook_layout(tmp_path):
    pytest.importorskip("matplotlib")
    _, labels = blobs()
    root, panels = panels_of(labels)
    embedding = synthetic_embedding(len(root))
    outputs = [tmp_path / "figure4.png", tmp_path / "nested" / "figure4.pdf"]
    figure = tsne.plot_panels(embedding, panels, outputs)
    assert all(path.stat().st_size > 0 for path in outputs)

    axes = figure.axes
    assert [axis.get_title() for axis in axes] == [panel.title for panel in panels]
    limits = {(axis.get_xlim(), axis.get_ylim()) for axis in axes}
    assert len(limits) == 1  # the panels share one frame: a deeper panel is a part of the first
    (x_limits, y_limits) = next(iter(limits))
    assert x_limits == pytest.approx((embedding[:, 0].min() - 5, embedding[:, 0].max() + 5))
    assert y_limits == pytest.approx((embedding[:, 1].min() - 5, embedding[:, 1].max() + 5))
    for axis, panel in zip(axes, panels, strict=True):
        assert [text.get_text() for text in axis.get_legend().get_texts()] == list(panel.categories)
        assert [len(collection.get_offsets()) for collection in axis.collections] == list(panel.counts)
        assert axis.get_xticks().size == 0
    # tab20, in legend order.
    import matplotlib.pyplot as plt

    assert np.allclose(axes[0].collections[1].get_facecolor()[0][:3], plt.get_cmap("tab20")(1)[:3])


def test_the_picture_does_not_depend_on_the_local_matplotlib_settings(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    _, labels = blobs()
    root, panels = panels_of(labels)
    embedding = synthetic_embedding(len(root))
    plt.close("all")
    plain, restyled = tmp_path / "plain.png", tmp_path / "restyled.png"
    tsne.plot_panels(embedding, panels, plain)
    with matplotlib.rc_context(
        {"font.size": 21, "axes.facecolor": "black", "figure.facecolor": "red", "legend.frameon": False}
    ):
        tsne.plot_panels(embedding, panels, restyled)
        assert matplotlib.rcParams["font.size"] == 21  # and the caller's settings are left as they were
    assert plain.read_bytes() == restyled.read_bytes()
    # A figure that is saved is not a pyplot figure: nothing is left open, no backend is chosen.
    assert plt.get_fignums() == []
    shown = tsne.plot_panels(embedding, panels)
    assert plt.get_fignums() == [shown.number]
    plt.close(shown)


def test_the_panels_drawn_again_are_the_same_file_as_a_raster_a_pdf_and_an_svg(tmp_path, monkeypatch):
    """A rerun on the same embedding gives the file again, byte for byte, whenever it is made.

    matplotlib reads the time it writes into a PDF or an SVG from SOURCE_DATE_EPOCH where it is
    set: two values stand for two runs at two different times.
    """
    pytest.importorskip("matplotlib")
    _, labels = blobs()
    root, panels = panels_of(labels)
    embedding = synthetic_embedding(len(root))
    names = ("figure4.png", "figure4.pdf", "figure4.svg")
    moments = ("86400", "1700000000")
    for moment in moments:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", moment)
        tsne.plot_panels(embedding, panels, [tmp_path / moment / name for name in names])
    for name in names:
        first, second = ((tmp_path / moment / name).read_bytes() for moment in moments)
        assert len(first) > 1000
        assert first == second, name


def test_plot_panels_can_show_the_samples_without_the_rank(tmp_path):
    pytest.importorskip("matplotlib")
    _, labels = blobs()
    root, panels = panels_of(labels)
    figure = tsne.plot_panels(synthetic_embedding(len(root)), panels, tmp_path / "figure4.png", show_unlabelled=True)
    for axis, panel in zip(figure.axes, panels, strict=True):
        assert sum(len(collection.get_offsets()) for collection in axis.collections) == panel.selected
        assert len(axis.get_legend().get_texts()) == len(panel.categories)  # the grey points have no entry


def test_spare_axes_are_switched_off(tmp_path):
    pytest.importorskip("matplotlib")
    labels = np.repeat(np.arange(len(NAMES)), 2)
    ranks = tsne.ranks_by_position(NAMES)
    walk = {"kingdom": "chromista", "phylum": "heterokontophyta", "class": "bacillariophyceae", "genus": "chaetoceros"}
    root = np.flatnonzero(tsne.root_mask(labels, ranks, walk))
    panels = tsne.build_panels(labels[root], ranks, walk)
    figure = tsne.plot_panels(synthetic_embedding(len(root)), panels, tmp_path / "walk.png")
    assert len(figure.axes) == 6  # two rows of three for four panels
    assert [axis.axison for axis in figure.axes] == [True] * 4 + [False] * 2


# ----------------------------------------------------------------------------------------
# The whole figure
# ----------------------------------------------------------------------------------------


def test_plot_figure4_embeds_the_root_and_reports_the_counts(tmp_path):
    pytest.importorskip("matplotlib")
    features, labels = blobs()
    out = tmp_path / "figure4.png"
    result = tsne.plot_figure4(features, labels, NAMES, out, backend="sklearn", n_jobs=1)
    assert out.stat().st_size > 0

    root = np.flatnonzero(labels != 8)
    assert np.array_equal(result["positions"], root)
    assert np.array_equal(result["labels"], labels[root])
    assert result["embedding"].shape == (len(root), 2)
    summary = result["summary"]
    assert summary["hierarchy"] == tsne.FIGURE_4_HIERARCHY
    assert (summary["samples"], summary["root_samples"], summary["embedded_samples"]) == (len(labels), len(root), len(root))
    assert (summary["backend"], summary["perplexity"], summary["seed"], summary["reused_embedding"]) == (
        "sklearn",
        5.0,
        42,
        False,
    )
    assert summary["n_jobs"] == 1  # the positions depend on it as on the seed
    assert [panel["title"] for panel in summary["panels"]] == [
        "Phylum of Chromista",
        "Order of Bacillariophyceae",
        "Species of Chaetoceros",
    ]
    assert [panel["samples"] for panel in summary["panels"]] == [8 * PER_CLASS, 5 * PER_CLASS, 3 * PER_CLASS]
    assert [panel["drawn"] for panel in summary["panels"]] == [7 * PER_CLASS, 4 * PER_CLASS, 2 * PER_CLASS]
    assert summary["panels"][2]["categories"] == {"danicus": PER_CLASS, "socialis": PER_CLASS}
    assert summary["panels"][2]["coloured_by"] == "species"
    assert tsne.category_table(result["panels"])[0] == {
        "panel": 1,
        "title": "Phylum of Chromista",
        "category": "heterokontophyta",
        "samples": 5 * PER_CLASS,
    }


def test_a_subsample_is_coloured_as_the_whole(tmp_path):
    pytest.importorskip("matplotlib")
    features, labels = blobs()
    result = tsne.plot_figure4(
        features, labels, NAMES, tmp_path / "small.png", backend="sklearn", n_jobs=1, max_samples=40, min_per_class=3
    )
    summary = result["summary"]
    assert summary["embedded_samples"] == 8 * 5  # 12 * 40 // 96 = 5 samples of each of the eight root classes
    assert summary["root_samples"] == 8 * PER_CLASS
    assert [panel["samples"] for panel in summary["panels"]] == [
        8 * PER_CLASS,
        5 * PER_CLASS,
        3 * PER_CLASS,
    ]  # counts of the whole root
    assert [panel["drawn"] for panel in summary["panels"]] == [35, 20, 10]
    assert summary["panels"][0]["categories"] == {
        "heterokontophyta": 5 * PER_CLASS,
        "myzozoa": PER_CLASS,
        "ciliophora": PER_CLASS,
    }


def test_the_threads_of_an_embedding_are_every_core_unless_given_and_are_recorded(tmp_path, monkeypatch):
    """With openTSNE the same seed on another number of threads puts the points elsewhere: the number is part of a run.

    Left at its default it is the number of cores, so the default command drew another map on another machine,
    and nothing a run wrote said on how many threads it had run.
    """
    pytest.importorskip("matplotlib")
    features, labels = blobs()
    asked: list[int | None] = []

    def embed(features, *, n_jobs, **options):
        asked.append(n_jobs)
        return np.zeros((len(features), 2))

    monkeypatch.setattr(tsne, "embed", embed)
    monkeypatch.setattr(tsne.os, "cpu_count", lambda: 6)
    assert (tsne.resolve_jobs(None), tsne.resolve_jobs(3)) == (6, 3)
    # Counted from the cores, as both libraries read a negative number: what is recorded is the number it stands for.
    assert [tsne.resolve_jobs(number) for number in (-1, -2, -6, -9)] == [6, 5, 1, 1]
    with pytest.raises(ValueError, match="cannot be 0"):
        tsne.resolve_jobs(0)
    default = tsne.plot_figure4(features, labels, NAMES, tmp_path / "default.png", backend="sklearn")
    given = tsne.plot_figure4(features, labels, NAMES, tmp_path / "given.png", backend="sklearn", n_jobs=2)
    counted = tsne.plot_figure4(features, labels, NAMES, tmp_path / "counted.png", backend="sklearn", n_jobs=-1)
    assert asked == [6, 2, 6]
    assert [run["summary"]["n_jobs"] for run in (default, given, counted)] == [6, 2, 6]
    assert tsne.load_embedding(tsne.save_embedding(default, tmp_path / "default.npz"))["n_jobs"] == 6
    monkeypatch.setattr(tsne.os, "cpu_count", lambda: None)  # a platform that cannot say
    assert tsne.resolve_jobs(None) == 1


def thread_pools() -> dict[str, set[int]]:
    """The number of threads of every pool of the process, by the kind of library it belongs to."""
    from threadpoolctl import threadpool_info

    pools: dict[str, set[int]] = {}
    for pool in threadpool_info():
        pools.setdefault(pool["user_api"], set()).add(pool["num_threads"])
    return pools


def another_number_of_threads() -> int:
    """The smallest one that no pool has unless it is asked for, whatever the machine and OMP_NUM_THREADS are.

    Not one more than the largest: the BLAS library of the numpy and scipy wheels takes 64 threads at most.
    """
    taken = set().union(*thread_pools().values())
    return next(number for number in range(1, len(taken) + 2) if number not in taken)


def test_opentsne_is_given_the_seed_and_the_threads(monkeypatch, caplog):
    """What is recorded as the settings of the positions is what the library was called with.

    Its `n_jobs` does not reach the PCA start, which is BLAS's: on one type of processor the same seed and
    `n_jobs` gave other positions with two cores than with four.
    """
    library = pytest.importorskip("openTSNE")
    given = {}

    class Recorder:
        def __init__(self, **options):
            given.update(options)

        def fit(self, features):
            given["pools"] = thread_pools()
            return np.zeros((len(features), 2))

    monkeypatch.setattr(library, "TSNE", Recorder)
    asked = another_number_of_threads()
    with caplog.at_level(logging.INFO, logger="planktonzilla.paper.tsne"):
        tsne.embed(blobs()[0], seed=3, perplexity=7.0, backend="opentsne", n_jobs=asked)
    assert [given[name] for name in ("random_state", "perplexity", "n_jobs")] == [3, 7.0, asked]
    assert given["pools"]["blas"] == {asked}
    assert f"perplexity 7, seed 3, {asked} thread(s), opentsne." in caplog.text


def test_scikit_learn_computes_on_the_threads_it_is_given(monkeypatch):
    """Its `n_jobs` covers the neighbour search: the gradient takes every core through OpenMP, the PCA start through BLAS."""
    import sklearn.manifold

    seen = {}

    def fit_transform(self, features):
        seen["pools"] = thread_pools()
        seen["settings"] = (self.random_state, self.perplexity, self.n_jobs)
        return np.zeros((len(features), 2))

    monkeypatch.setattr(sklearn.manifold.TSNE, "fit_transform", fit_transform)
    asked = another_number_of_threads()
    tsne.embed(blobs()[0], seed=3, perplexity=7.0, backend="sklearn", n_jobs=asked)
    assert seen["settings"] == (3, 7.0, asked)
    assert (seen["pools"]["openmp"], seen["pools"]["blas"]) == ({asked}, {asked})


@pytest.mark.parametrize(("backend", "package"), [("sklearn", "sklearn"), ("opentsne", "openTSNE")])
def test_the_libraries_an_embedding_loads_are_limited_as_well(backend, package):
    """In a process of its own, as a command is: here the other tests have loaded every library.

    A limit reaches the pools that are there when it is set. With scikit-learn imported under it, its gradient
    and a part of its PCA start ran on every core, whatever `--n-jobs` said and the run recorded.
    """
    pytest.importorskip(package)
    script = f"""
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from planktonzilla.paper import tsne

def pools():
    return [pool["num_threads"] for pool in threadpool_info()]

loaded, seen = pools(), []
asked = next(number for number in range(1, len(loaded) + 2) if number not in loaded)
leave = threadpool_limits.__exit__

def at_the_end_of_the_fit(self, *exception):
    seen.extend(pools())
    return leave(self, *exception)

threadpool_limits.__exit__ = at_the_end_of_the_fit
tsne.embed(np.random.default_rng(0).normal(size=(60, 5)), perplexity=5.0, backend="{backend}", n_jobs=asked)
print(len(seen) > len(loaded), set(seen) == {{asked}}, seen)
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.startswith("True True ["), run.stdout


def test_an_embedding_leaves_the_threads_of_the_process_as_they_were():
    """Figure 4 is one step of a process: what runs after it has the pools it had before."""
    before = thread_pools()
    tsne.embed(blobs()[0], backend="sklearn", n_jobs=1)
    assert thread_pools() == before


def test_a_file_that_is_not_a_stored_embedding_is_refused_by_name(tmp_path):
    """The archive of the features given for the embedding ended in «KeyError: 'positions'»."""
    features, labels = blobs()
    np.savez(tmp_path / "features.npz", features=features, labels=labels)
    with pytest.raises(ValueError, match=r"features\.npz is not an embedding .* it holds \['features', 'labels'\]"):
        tsne.load_embedding(tmp_path / "features.npz")
    # The features are mapped, not read, when they can be: without the header that says where, they are read, and named.
    whole = (tmp_path / "features.npz").read_bytes()
    first = whole.index(b"\x93NUMPY")
    for start in range(first, first + 128, 2):
        (tmp_path / "damaged.npz").write_bytes(whole[:start] + bytes(20) + whole[start + 20 :])
        with pytest.raises(ValueError, match=r"damaged\.npz is not a whole \.npz file"):
            tsne.load_features(tmp_path / "damaged.npz")
    (tmp_path / "cut.npz").write_bytes((tmp_path / "features.npz").read_bytes()[:-30])
    for read in (tsne.load_embedding, tsne.load_features):
        with pytest.raises(ValueError, match=r"cut\.npz is not a whole \.npz file"):
            read(tmp_path / "cut.npz")


def test_a_stored_embedding_is_drawn_again_without_computing_it(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    features, labels = blobs()
    first = tsne.plot_figure4(features, labels, NAMES, tmp_path / "first.png", backend="sklearn", n_jobs=1)
    stored = tsne.load_embedding(tsne.save_embedding(first, tmp_path / "embedding.npz"))
    assert (stored["backend"], stored["perplexity"], stored["seed"], stored["n_jobs"]) == ("sklearn", 5.0, 42, 1)
    assert all(isinstance(stored[name], str | int | float) for name in set(stored) - {"embedding", "positions", "labels"})

    def no_embedding(*args, **kwargs):
        raise AssertionError("the embedding must be reused")

    monkeypatch.setattr(tsne, "embed", no_embedding)
    computed_with = first["summary"]["backend_version"]
    monkeypatch.setattr(tsne, "backend_version", lambda backend: "another")  # installed since
    asked = {"seed": 9, "perplexity": 11.0, "n_jobs": 3}  # of the call that draws it again: the positions owe them nothing
    again = tsne.plot_figure4(None, labels, NAMES, tmp_path / "again.png", reuse=stored, category_order="count", **asked)
    assert (tmp_path / "again.png").stat().st_size > 0
    assert np.allclose(again["embedding"], first["embedding"], atol=1e-4)  # stored as float32
    assert np.array_equal(again["positions"], first["positions"])
    assert again["summary"]["reused_embedding"] is True
    # Of the run that computed it, also when what draws it again is another version of the library.
    assert [again["summary"][name] for name in ("backend", "seed", "perplexity", "n_jobs")] == ["sklearn", 42, 5.0, 1]
    assert again["summary"]["backend_version"] == stored["backend_version"] == computed_with != "another"
    # An embedding stored before they were kept: unknown, and not made up when it is stored again.
    older = {name: value for name, value in stored.items() if name not in ("n_jobs", "backend_version")}
    unknown = tsne.plot_figure4(None, labels, NAMES, tmp_path / "older.png", reuse=older, n_jobs=3)
    assert unknown["summary"]["n_jobs"] is None and unknown["summary"]["backend_version"] is None
    assert not {"n_jobs", "backend_version"} & set(tsne.load_embedding(tsne.save_embedding(unknown, tmp_path / "older.npz")))
    assert [panel.selected for panel in again["panels"]] == [panel.selected for panel in first["panels"]]

    # An embedding of other samples, or of other labels, is refused.
    swapped = np.where(labels == 0, 1, np.where(labels == 1, 0, labels))  # the same root samples, two classes exchanged
    with pytest.raises(ValueError, match="other labels"):
        tsne.plot_figure4(None, swapped, NAMES, reuse=stored)
    with pytest.raises(ValueError, match="does not belong"):
        tsne.plot_figure4(None, labels, NAMES, reuse={**stored, "positions": stored["positions"] * 0 + 8})
    with pytest.raises(ValueError, match="features are needed"):
        tsne.plot_figure4(None, labels, NAMES)


def test_plot_figure4_refuses_inconsistent_inputs():
    features, labels = blobs()
    with pytest.raises(ValueError, match="feature rows"):
        tsne.plot_figure4(features[:-1], labels, NAMES)
    with pytest.raises(ValueError, match="class names"):
        tsne.plot_figure4(features, labels, NAMES[:-1])
    with pytest.raises(ValueError, match="rank rows"):
        tsne.plot_figure4(features, labels, NAMES, ranks=tsne.ranks_by_position(NAMES[:-1]))
    with pytest.raises(ValueError, match="No sample has kingdom «plantae»"):
        tsne.plot_figure4(features, labels, NAMES, hierarchy={"kingdom": "plantae"})
    with pytest.raises(ValueError, match="order values"):
        tsne.plot_figure4(features, labels, NAMES, sample_order=np.arange(3))


# ----------------------------------------------------------------------------------------
# Stored features
# ----------------------------------------------------------------------------------------


def test_load_features_reads_this_package_layout_and_the_notebooks(tmp_path):
    features, labels = blobs()
    ours, theirs = tmp_path / "test.npz", tmp_path / "ViT-B-16-CLF.npz"
    np.savez(ours, features=features, labels=labels, row_idx=np.arange(len(labels)))
    np.savez(theirs, y_true=labels.astype(np.int32), y_pred=labels, features=features.astype(np.float16))
    for path, dtype in ((ours, np.float32), (theirs, np.float16)):
        loaded, loaded_labels = tsne.load_features(path)
        assert isinstance(loaded, np.memmap)  # np.savez stores the arrays as they are: mapped, not read
        assert loaded.dtype == dtype
        assert np.array_equal(loaded, features.astype(dtype))
        assert loaded_labels.dtype == np.int64
        assert np.array_equal(loaded_labels, labels)
    read, _ = tsne.load_features(ours, mmap=False)
    assert not isinstance(read, np.memmap)
    assert np.array_equal(read, features)


def test_load_features_reads_a_compressed_archive(tmp_path):
    features, labels = blobs()
    path = tmp_path / "compressed.npz"
    np.savez_compressed(path, features=features, labels=labels)
    loaded, _ = tsne.load_features(path)
    assert not isinstance(loaded, np.memmap)
    assert np.array_equal(loaded, features)


def test_load_features_names_what_is_missing(tmp_path):
    path = tmp_path / "predictions.npz"
    np.savez(path, y_true=np.arange(3), y_pred=np.arange(3))
    with pytest.raises(ValueError, match="must hold «features»"):
        tsne.load_features(path)
