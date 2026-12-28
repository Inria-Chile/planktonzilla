"""
(c) Inria

Section 3.1 of the paper: which image goes to which split of the experiments.

The paper's protocol, on the plankton images of the composite:

1. the class of an image is its lineage — the ranks it has, Kingdom to Species, joined;
2. four sources (GlobalUVP5, PlanktoScope, PlanktonSet 1.0, SYKE-IFCB-2022) are set aside whole
   for the external evaluation: the *hold-out* set (Appendix C, Table 7), and within it the
   images of the classes that no training image has, the *unseen* set (Table 3);
3. the other eleven sources are split 60/20/20 into training, validation and test, stratified
   by source and by class.

Steps 1 and 3 are what ``gen_planktonzilla_only_plankton.py`` does; no published script does
step 2. This module does all three and writes the result as a *manifest*: one row per plankton
image with its position in the published dataset, its class and its split. Computing it needs the
metadata only (:mod:`planktonzilla.paper.metadata`), so the split can be inspected, counted and
compared with the paper before a single image is downloaded;
:mod:`planktonzilla.paper.experiment_data` turns it into the datasets the training and the
evaluation read.

Same assignment as the published script
---------------------------------------
:func:`split_source` reproduces ``stratified_split_by_dataset`` of that script decision for
decision: classes of a source with fewer than five images stay whole in training, the two cuts
are ``datasets.Dataset.train_test_split`` calls with the script's sizes and seed, and a cut
that cannot be stratified falls back to an unstratified one. Those calls depend on the number
of rows, their labels in order and the seed, never on the images, so running them on the
metadata gives the rows the script would give on the full dataset at the same revision (with
the same ``datasets`` and ``numpy``, which the manifest records). tests/test_paper_splits.py
checks the equivalence against the script's own function.

Where this module departs from running the published script on the whole dataset
---------------------------------------------------------------------------------
- The four held-out sources are removed before the split (the script, run as it is on the
  published dataset, splits all fifteen and sends about 495,000 of their images to training).
- A plankton image that has no rank at all is left out. The script's filter
  (``plankton is True and Kingdom != ""``) lets through the rows whose Kingdom is missing
  rather than empty: 516 images at the pinned revision, which would form a class named by the
  empty string, be captioned with an empty text and be prompted as "a photo of a " (KI-37 in
  utils/KNOWN_ISSUES.md). The label space of the paper's experiments has no such class.
  ``SplitConfig(drop_unlabelled=False)`` keeps them, as the script does.
- The classes of the in-domain sources come first in the label space, sorted: these are the
  indices the script gives when it is run on the in-domain sources alone, and the outputs of
  the supervised classifiers. The classes that only the held-out sources have follow, sorted,
  so that one list of names serves every split.
"""

from __future__ import annotations

import json
import os
import platform
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from planktonzilla.paper import reference
from planktonzilla.paper.constants import (
    HELD_OUT_DATASETS,
    IN_DOMAIN_SPLITS,
    RANKS,
    REFERENCE_SPLIT,
    SPLIT_HOLDOUT,
    SPLIT_HOLDOUT_UNSEEN,
    SPLIT_SEED,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    TEST_FRACTION,
    VALIDATION_FRACTION,
)
from planktonzilla.paper.files import not_whole, read_json, write_whole
from planktonzilla.paper.metadata import ROW_INDEX, read_info, scan_metadata, with_lineage
from planktonzilla.planktonzilla_dataset.gen_planktonzilla_only_plankton import MIN_CLASS_FREQ
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

SPLITS_FILE = "splits.parquet"
LABELS_FILE = "labels.json"
MANIFEST_FILE = "manifest.json"
CLASSES_FILE = "classes.csv"

# The values of the manifest's `split` column, then the part of the hold-out split that
# SplitManifest.rows() also answers to.
ASSIGNED_SPLITS = (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST, SPLIT_HOLDOUT)
ALL_SPLITS = (*ASSIGNED_SPLITS, SPLIT_HOLDOUT_UNSEEN)

# The two cuts of a source, as the manifest names one that could not be stratified.
FIRST_CUT = "training against validation and test"
SECOND_CUT = "test against validation"


@dataclass(frozen=True)
class SplitConfig:
    """The parameters of the protocol. The defaults are the paper's.

    Attributes:
        held_out: Sources kept out of training, validation and test.
        seed: Seed of the two cuts.
        test_fraction: Share of a source that goes to test.
        validation_fraction: Share of a source that goes to validation.
        drop_unlabelled: Leave out the plankton images that have no rank at all. ``False`` keeps
            them as a class named by the empty string, which is what the published script does.
    """

    held_out: tuple[str, ...] = HELD_OUT_DATASETS
    seed: int = SPLIT_SEED
    test_fraction: float = TEST_FRACTION
    validation_fraction: float = VALIDATION_FRACTION
    drop_unlabelled: bool = True


@dataclass
class SplitManifest:
    """The split of every plankton image.

    Attributes:
        table: One row per plankton image: ``row_idx`` (its position in the published
            dataset), ``dataset``, ``label`` (index into ``label_names``), ``split``
            (``train``, ``validation``, ``test`` or ``holdout``), ``order`` (its position
            within the split, the order the published script would give it) and ``unseen``
            (a hold-out image whose class has no training image).
        label_names: The classes; ``label`` indexes this list. The classes of the in-domain
            sources come first, sorted (:attr:`in_domain_label_names`), then those only the
            held-out sources have, sorted.
        summary: Counts and provenance, as written to ``manifest.json``.
    """

    table: pl.DataFrame
    label_names: list[str]
    summary: dict = field(default_factory=dict)

    @property
    def in_domain_label_names(self) -> list[str]:
        """The classes of training, validation and test: the label space of the supervised models."""
        in_domain = self.table.filter(pl.col("split") != SPLIT_HOLDOUT)
        return self.label_names[: int(in_domain["label"].max()) + 1] if in_domain.height else []

    def rows(self, split: str) -> pl.DataFrame:
        """The rows of one split, in order. ``holdout_unseen`` is the unseen part of ``holdout``."""
        if split not in ALL_SPLITS:
            # A misspelt name would otherwise select nothing and read as an empty split.
            raise ValueError(f"Unknown split {split!r}; expected one of {ALL_SPLITS}.")
        if split == SPLIT_HOLDOUT_UNSEEN:
            selected = self.table.filter((pl.col("split") == SPLIT_HOLDOUT) & pl.col("unseen"))
        else:
            selected = self.table.filter(pl.col("split") == split)
        return selected.sort("order")

    @property
    def split_names(self) -> list[str]:
        """The splits that have rows, ``holdout_unseen`` included when it does."""
        present = set(self.table["split"].unique().to_list())
        names = [name for name in (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST, SPLIT_HOLDOUT) if name in present]
        if SPLIT_HOLDOUT in present and self.table["unseen"].any():
            names.append(SPLIT_HOLDOUT_UNSEEN)
        return names


def plankton_rows(metadata: str | os.PathLike | pl.LazyFrame, *, drop_unlabelled: bool = True) -> pl.DataFrame:
    """The plankton images, in dataset order, with their lineage.

    The filter is the published script's (``plankton is True and Kingdom != ""``), which lets
    through an image whose Kingdom is missing; ``drop_unlabelled`` removes the images that have
    no rank at all.

    Returns:
        ``row_idx``, ``dataset`` and ``lineage``.
    """
    frame = scan_metadata(metadata) if not isinstance(metadata, pl.LazyFrame) else metadata
    frame = frame.filter(_is_plankton())
    table = with_lineage(frame.select(ROW_INDEX, "dataset", *RANKS)).select(ROW_INDEX, "dataset", "lineage").collect()
    if drop_unlabelled:
        table = table.filter(pl.col("lineage") != "")
    return table.sort(ROW_INDEX)


def _is_plankton() -> pl.Expr:
    """The published script's filter: flagged as plankton, and a Kingdom that is not the empty string (a missing one passes)."""
    kingdom = pl.col(RANKS[0])
    return pl.col("plankton").fill_null(False) & (kingdom.is_null() | (kingdom != ""))


def _cut_with_datasets(
    labels: np.ndarray, num_classes: int, test_size: int, seed: int, on_fallback: Callable[[ValueError], None] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One cut through ``datasets.Dataset.train_test_split``, exactly as the published script calls it."""
    from datasets import ClassLabel, Dataset, Features, Value

    features = Features({"position": Value("int64"), "label": ClassLabel(num_classes=num_classes)})
    dataset = Dataset.from_dict({"position": np.arange(len(labels)), "label": labels}, features=features)
    try:
        parts = dataset.train_test_split(test_size=test_size, shuffle=True, seed=seed, stratify_by_column="label")
    except ValueError as error:
        logger.warning(f"Stratified split failed, falling back to unstratified: {error}")
        if on_fallback is not None:
            on_fallback(error)
        parts = dataset.train_test_split(test_size=test_size, shuffle=True, seed=seed)

    def positions(part) -> np.ndarray:
        return np.asarray(part.with_format("numpy")[:]["position"], dtype=np.int64).reshape(-1)

    return positions(parts["train"]), positions(parts["test"])


def cut(
    labels: np.ndarray,
    num_classes: int,
    test_size: int,
    seed: int,
    *,
    through_datasets: bool = False,
    on_fallback: Callable[[ValueError], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut rows in two, stratified by label when that is possible, as ``train_test_split`` does.

    ``datasets.Dataset.train_test_split(test_size=<int>, shuffle=True, seed=seed,
    stratify_by_column="label")`` draws its indices from
    ``datasets.utils.stratify.stratified_shuffle_split_generate_indices`` with
    ``numpy.random.default_rng(seed)``; the published script retries without stratification
    when that raises ``ValueError`` (a class with one row, or fewer rows than classes on one
    side), which is a plain permutation from a fresh generator of the same seed. This function
    makes the same draws on the labels directly: the library reads a label column row by row
    (27 s for one cut of 300,000 rows, which makes about six minutes for the two cuts of the
    2.9 million rows of the split), the index generator alone takes seconds.

    Args:
        labels: Class index per row.
        num_classes: Size of the label space (only the library path needs it).
        test_size: Rows of the second part.
        seed: Seed of the generator.
        through_datasets: Go through ``Dataset.train_test_split`` itself. Slow; it is what the
            tests compare the direct path with, and what is used if the library's index
            generator is no longer where this module expects it.
        on_fallback: Called with the library's error when the cut could not be stratified.

    Returns:
        Positions of the first part ("train") and of the second ("test").
    """
    labels = np.asarray(labels, dtype=np.int64)
    count = len(labels)
    # The library accepts a Python int only: it rejects a NumPy integer as an invalid size.
    test_size = int(test_size)
    if not 0 < test_size < count:
        raise ValueError(f"Cannot take {test_size} of {count} rows: both parts of a cut need at least one row.")
    if not through_datasets:
        try:
            from datasets.utils.stratify import stratified_shuffle_split_generate_indices
        except ImportError:
            logger.warning(
                "datasets.utils.stratify has no stratified_shuffle_split_generate_indices in this version of datasets: "
                "cutting through Dataset.train_test_split instead, which takes minutes for a large source."
            )
            through_datasets = True
    if through_datasets:
        return _cut_with_datasets(labels, num_classes, test_size, seed, on_fallback)

    try:
        generator = np.random.default_rng(seed)
        first, second = next(stratified_shuffle_split_generate_indices(labels, count - test_size, test_size, rng=generator))
    except TypeError as error:
        # The helper is private to the library: if it no longer takes these arguments, the
        # public method that calls it still does the same job.
        logger.warning(
            f"datasets' index generator could not be called directly ({error}): cutting through Dataset.train_test_split."
        )
        return _cut_with_datasets(labels, num_classes, test_size, seed, on_fallback)
    except ValueError as error:
        logger.warning(f"Stratified split failed, falling back to unstratified: {error}")
        if on_fallback is not None:
            on_fallback(error)
        permutation = np.random.default_rng(seed).permutation(count)
        second, first = permutation[:test_size], permutation[test_size:count]
    return np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)


def split_source(
    labels: np.ndarray,
    num_classes: int,
    *,
    seed: int = SPLIT_SEED,
    test_fraction: float = TEST_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
    through_datasets: bool = False,
    unstratified: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the rows of one source into training, validation and test.

    The algorithm of ``stratified_split_by_dataset`` (gen_planktonzilla_only_plankton.py) for
    one source, on labels alone.

    Args:
        labels: The class index of each row of the source, in dataset order.
        num_classes: Size of the label space the indices belong to.
        seed: Seed of both cuts.
        test_fraction: Share for test.
        validation_fraction: Share for validation.
        through_datasets: See :func:`cut`.
        unstratified: A list that receives :data:`FIRST_CUT` or :data:`SECOND_CUT` for each
            cut that could not be stratified and was drawn as a plain permutation instead.

    Returns:
        Three arrays of positions into ``labels`` (training, validation, test), each in the
        order the script produces: the shuffled training rows followed by the rows of the
        classes too small to split.
    """
    labels = np.asarray(labels, dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)
    counts = Counter(labels.tolist())
    minority = [label for label, count in counts.items() if count < MIN_CLASS_FREQ]
    is_minority = np.isin(labels, minority) if minority else np.zeros(len(labels), dtype=bool)
    minority_positions = np.flatnonzero(is_minority)
    remaining_positions = np.flatnonzero(~is_minority)
    if len(remaining_positions) == 0:
        return np.arange(len(labels), dtype=np.int64), empty, empty

    count = len(remaining_positions)
    remaining_labels = labels[remaining_positions]

    def note(name: str) -> Callable[[ValueError], None] | None:
        return None if unstratified is None else (lambda _error: unstratified.append(name))

    # First cut: training against the block reserved for validation and test.
    train, block = cut(
        remaining_labels,
        num_classes,
        int(count * (test_fraction + validation_fraction)),
        seed,
        through_datasets=through_datasets,
        on_fallback=note(FIRST_CUT),
    )
    # Second cut, inside that block: its first part is the test split, its second validation.
    test, validation = cut(
        remaining_labels[block],
        num_classes,
        int(count * validation_fraction),
        seed,
        through_datasets=through_datasets,
        on_fallback=note(SECOND_CUT),
    )
    return (
        np.concatenate([remaining_positions[train], minority_positions]),
        remaining_positions[block[validation]],
        remaining_positions[block[test]],
    )


def _library_versions() -> dict[str, str]:
    import datasets

    return {"python": platform.python_version(), "datasets": datasets.__version__, "numpy": np.__version__}


def build_manifest(metadata_dir: str | os.PathLike, config: SplitConfig | None = None) -> SplitManifest:
    """Assign every plankton image of a metadata copy to its split.

    Args:
        metadata_dir: A metadata copy (``pz_paper metadata``).
        config: The protocol's parameters. ``None`` -> the paper's.

    Returns:
        The manifest. Nothing is written; see :func:`save_manifest`.
    """
    config = config or SplitConfig()
    rows = plankton_rows(metadata_dir, drop_unlabelled=config.drop_unlabelled)
    if rows.is_empty():
        raise ValueError(f"No plankton image in {metadata_dir}: there is nothing to split.")
    held_out = set(config.held_out)
    sources = sorted(set(rows["dataset"].to_list()))
    _check_held_out(held_out, sources, str(metadata_dir))

    # In-domain classes first: the indices the published script gives on the in-domain sources.
    in_domain_names = sorted(set(rows.filter(~pl.col("dataset").is_in(list(held_out)))["lineage"].to_list()))
    label_names = in_domain_names + sorted(set(rows["lineage"].to_list()) - set(in_domain_names))
    index = {name: position for position, name in enumerate(label_names)}
    rows = rows.with_columns(pl.col("lineage").replace_strict(index, return_dtype=pl.Int64).alias("label"))

    parts: dict[str, list[pl.DataFrame]] = {SPLIT_TRAIN: [], SPLIT_VALIDATION: [], SPLIT_TEST: [], SPLIT_HOLDOUT: []}
    unstratified: dict[str, list[str]] = {}
    for source in sources:  # sorted, as in the published script
        of_source = rows.filter(pl.col("dataset") == source)
        if source in held_out:
            parts[SPLIT_HOLDOUT].append(of_source)
            continue
        fallbacks: list[str] = []
        try:
            train, validation, test = split_source(
                of_source["label"].to_numpy(),
                len(label_names),
                seed=config.seed,
                test_fraction=config.test_fraction,
                validation_fraction=config.validation_fraction,
                unstratified=fallbacks,
            )
        except ValueError as error:
            raise ValueError(f"Cannot split the source «{source}» ({of_source.height:,} plankton images): {error}") from error
        if fallbacks:
            unstratified[source] = fallbacks
        for split, positions in ((SPLIT_TRAIN, train), (SPLIT_VALIDATION, validation), (SPLIT_TEST, test)):
            if len(positions):
                parts[split].append(of_source[positions])
        logger.info(f"  {source}: {len(train):,} train, {len(validation):,} validation, {len(test):,} test")

    tables = []
    for split, frames in parts.items():
        if frames:
            table = pl.concat(frames).with_columns(pl.lit(split).alias("split"))
            tables.append(table.with_row_index("order").with_columns(pl.col("order").cast(pl.Int64)))
    table = pl.concat(tables)

    seen = set(table.filter(pl.col("split") == SPLIT_TRAIN)["label"].to_list())
    table = table.with_columns(
        ((pl.col("split") == SPLIT_HOLDOUT) & ~pl.col("label").is_in(list(seen))).alias("unseen")
    ).select(ROW_INDEX, "dataset", "label", "split", "order", "unseen")

    manifest = SplitManifest(table=table, label_names=label_names)
    info = read_info(metadata_dir)
    counts = summarize(manifest)
    _check_assignment(manifest, rows, counts, config)
    manifest.summary = counts | {
        # Per source, the cuts that could not be stratified and were drawn as a plain
        # permutation, as the published script does. None with the paper's fractions, whatever
        # the data (see expected_sizes).
        "unstratified_cuts": unstratified,
        "sha256": digest(manifest),
        "source": info.source,
        "revision": info.revision,
        "source_rows": info.num_rows,
        "shards": info.shards,
        "config": asdict(config) | {"held_out": list(config.held_out), "min_class_frequency": MIN_CLASS_FREQ},
        "versions": _library_versions(),
        "paper": reference.EXPERIMENT,
    }
    return manifest


def _check_held_out(held_out: set[str], sources: list[str], where: str) -> None:
    missing = sorted(held_out - set(sources))
    if missing:
        raise ValueError(f"Held-out source(s) {missing} have no plankton image in {where}; present: {sources}.")


def _check_assignment(manifest: SplitManifest, rows: pl.DataFrame, counts: dict, config: SplitConfig) -> None:
    """Fail unless every plankton image has one split and every source the sizes the protocol fixes.

    Which rows a cut draws depends on the random streams of NumPy and of ``datasets``; how many
    it draws does not (:func:`expected_sizes`). An image assigned twice or not at all, or a
    source of another size, is therefore an error of this module or of the library's index
    generator, never a property of the data, and no manifest is returned for it.
    """
    table = manifest.table
    if table.height != rows.height or table[ROW_INDEX].n_unique() != rows.height:
        raise RuntimeError(
            f"The split assigns {table.height:,} rows, {table[ROW_INDEX].n_unique():,} of them distinct, "
            f"for {rows.height:,} plankton images: it is not a partition of them."
        )
    expected = _sizes(rows.group_by("dataset", "lineage").agg(pl.len().alias("n")), config)["samples_per_source"]
    if counts["samples_per_source"] != expected:
        wrong = sorted(source for source in expected if counts["samples_per_source"].get(source) != expected[source])
        raise RuntimeError(
            f"The split of {wrong} does not have the sizes the protocol fixes "
            f"({ {source: counts['samples_per_source'].get(source) for source in wrong} } instead of "
            f"{ {source: expected[source] for source in wrong} }): numpy or datasets no longer cut as this module expects."
        )


def _source_sizes(splittable: int, minority: int, config: SplitConfig) -> tuple[int, int, int]:
    """Training, validation and test images of one source, from two counts.

    The ``splittable`` images are those of the classes with at least :data:`MIN_CLASS_FREQ`
    images in the source; they are cut twice, with the sizes :func:`split_source` asks for.
    The ``minority`` images of the smaller classes stay in training.
    """
    if splittable == 0:
        return minority, 0, 0
    block = int(splittable * (config.test_fraction + config.validation_fraction))
    validation = int(splittable * config.validation_fraction)
    for taken, available in ((block, splittable), (validation, block)):
        if not 0 < taken < available:
            raise ValueError(f"Cannot take {taken} of {available} rows: both parts of a cut need at least one row.")
    return splittable - block + minority, validation, block - validation


def _sizes(per_class: pl.DataFrame, config: SplitConfig) -> dict:
    """:func:`expected_sizes` for a table with one row per source and class: ``dataset``, ``lineage``, ``n``."""
    held_out = set(config.held_out)
    samples = dict.fromkeys(ALL_SPLITS, 0)
    per_source: dict[str, dict[str, int]] = {}
    in_domain: set[str] = set()
    cut_classes: set[str] = set()
    held_out_images: Counter[str] = Counter()
    kept_whole = {"samples": 0, "classes_of_a_source": 0}
    for (source,), group in per_class.sort("dataset", "lineage").group_by("dataset", maintain_order=True):
        images = dict(zip(group["lineage"].to_list(), (int(count) for count in group["n"].to_list()), strict=True))
        if source in held_out:
            per_source[source] = {SPLIT_HOLDOUT: sum(images.values())}
            held_out_images.update(images)
            continue
        small = {name: count for name, count in images.items() if count < MIN_CLASS_FREQ}
        splittable = sum(images.values()) - sum(small.values())
        try:
            sizes = _source_sizes(splittable, sum(small.values()), config)
        except ValueError as error:
            raise ValueError(
                f"Cannot split the source «{source}» ({sum(images.values()):,} plankton images): {error}"
            ) from error
        per_source[source] = {split: size for split, size in zip(IN_DOMAIN_SPLITS, sizes, strict=True) if size}
        in_domain.update(images)
        cut_classes.update(set(images) - set(small))
        kept_whole["samples"] += sum(small.values())
        kept_whole["classes_of_a_source"] += len(small)
    for sizes in per_source.values():
        for split, size in sizes.items():
            samples[split] += size
    unseen = set(held_out_images) - in_domain
    samples[SPLIT_HOLDOUT_UNSEEN] = sum(held_out_images[name] for name in unseen)
    return {
        "samples": samples,
        "classes": {
            "all": len(in_domain | set(held_out_images)),
            "in_domain": len(in_domain),
            SPLIT_TRAIN: len(in_domain),
            SPLIT_VALIDATION: len(cut_classes),
            SPLIT_TEST: len(cut_classes),
            SPLIT_HOLDOUT: len(held_out_images),
            SPLIT_HOLDOUT_UNSEEN: len(unseen),
        },
        "samples_per_source": per_source,
        "kept_whole": kept_whole,
    }


def expected_sizes(class_counts: pl.DataFrame, config: SplitConfig | None = None) -> dict:
    """The sizes of the splits from a class-count table alone: no row is read, nothing is drawn.

    For one in-domain source, let ``n`` be the images of its classes that have at least
    :data:`MIN_CLASS_FREQ` (five) images in that source, and ``m`` the images of its smaller
    classes. The protocol cuts ``int(n * (test + validation))`` images off for validation and
    test, then ``int(n * validation)`` of those for validation, and leaves the ``m`` images in
    training. With the paper's fractions::

        validation = n // 5      test = 2 * n // 5 - n // 5      train = n - 2 * n // 5 + m

    These sizes hold whichever rows the cuts draw, stratified or not, with any version of NumPy
    and of ``datasets``; :func:`build_manifest` returns no assignment that lacks them. They
    are how the sizes of the reference split are derived from the 1,482 rows of
    :func:`~planktonzilla.paper.metadata.bundled_class_counts`, with no access to the dataset.

    The numbers of classes are exact for the label space (``all``, ``in_domain``, ``holdout``).
    The others state what stratified cuts give: every in-domain class has a training image,
    hence ``holdout_unseen`` is the held-out classes outside the in-domain label space, and
    validation and test have the classes that reach five images in one source.

    With the paper's fractions these are exact too, for any data: neither cut can fail to be
    stratified, and a class with ``c >= 5`` images in a source gets at least ``3 * c // 5`` of
    them in training, one in validation and one in test. The reason is how a stratified cut
    rounds: a class gets the floor of its share, and the images left over go to the classes
    whose shares have the largest fractional parts. In the first cut a class of five has a
    share of ``3 + (2 * n % 5) / n`` training images, a fractional part that is served only
    when ``classes * (2 * n % 5) > n``, which ``n >= 5 * classes`` rules out; it therefore
    leaves exactly two images in the validation-and-test block, a larger class at least two,
    and two is what the second cut needs. There a class's share of the test images is half of
    what it has in the block, or just above; a class of two has again the smallest fractional
    part, and one image goes each way. With other fractions a cut can fall back to a plain
    permutation, which promises none of this; the manifest's summary names the cuts that did
    (``unstratified_cuts``).
    tests/test_paper_splits.py checks both statements against splits that are actually drawn.

    Args:
        class_counts: The table of :func:`~planktonzilla.paper.metadata.class_counts`; it needs
            ``dataset``, ``plankton``, the seven ranks and ``n``.
        config: The protocol's parameters. ``None`` -> the paper's.

    Returns:
        ``samples`` and ``classes``, keyed like
        :data:`~planktonzilla.paper.constants.REFERENCE_SPLIT`; ``samples_per_source``, keyed
        like the manifest's summary; and ``kept_whole``, the images and the (source, class)
        pairs too small to cut.

    Raises:
        ValueError: A held-out source has no plankton image, or the fractions leave one part of
            a cut empty for some source; :func:`build_manifest` fails on the same.
    """
    config = config or SplitConfig()
    table = with_lineage(class_counts.lazy().filter(_is_plankton()).select("dataset", *RANKS, "n"))
    if config.drop_unlabelled:
        table = table.filter(pl.col("lineage") != "")
    per_class = table.group_by("dataset", "lineage").agg(pl.col("n").cast(pl.Int64).sum()).collect()
    _check_held_out(set(config.held_out), sorted(set(per_class["dataset"].to_list())), "the class-count table")
    return _sizes(per_class, config)


def digest(manifest: SplitManifest) -> str:
    """SHA-256 of a manifest: the class names, and the split, class and position of every row.

    Two manifests have the same digest exactly when they assign the same rows of the dataset to
    the same splits, in the same order, with the same classes. It is how a run is checked
    against the reference split of the pinned revision
    (:data:`planktonzilla.paper.constants.REFERENCE_SPLIT`): the assignment depends on the
    random streams of NumPy and of ``datasets``, which a new version of either could change.
    """
    import hashlib

    table = manifest.table.sort(ROW_INDEX)
    codes = {name: code for code, name in enumerate((SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST, SPLIT_HOLDOUT))}
    state = hashlib.sha256()
    state.update(json.dumps(manifest.label_names, ensure_ascii=False).encode("utf-8"))
    for column in (ROW_INDEX, "label", "order"):
        # Little-endian whatever the machine, so that the digest names the assignment and not
        # the processor it was computed on.
        state.update(table[column].cast(pl.Int64).to_numpy().astype("<i8", copy=False).tobytes())
    state.update(table["split"].replace_strict(codes, return_dtype=pl.Int8).to_numpy().tobytes())
    return state.hexdigest()


def check_reference(manifest: SplitManifest) -> tuple[bool | None, str]:
    """Compare a manifest with the reference split of the pinned revision.

    What is compared is the assignment itself: :func:`digest` of the table, computed here and
    not read from the summary. A manifest that has the reference digest is the reference split
    wherever its metadata came from, a local copy of the dataset that records no revision
    included. One that has not is an error only if it should have had it: computed with the
    paper's parameters from the pinned revision, or from data with exactly that revision's
    plankton images per source and class
    (:func:`~planktonzilla.paper.metadata.bundled_class_counts`), which is how a local copy and
    a later commit of the same data are recognised.

    Returns:
        ``(verdict, sentence)``: ``True`` when the manifest is the reference split, ``False``
        when it should be and is not, ``None`` when it is not comparable (other parameters, or
        other data).
    """
    summary = manifest.summary or {}
    found = digest(manifest)
    pinned = f"revision {REFERENCE_SPLIT['revision'][:12]}"
    if found == REFERENCE_SPLIT["sha256"]:
        return True, f"Identical to the reference split of {pinned} (sha256 {REFERENCE_SPLIT['sha256'][:16]}…)."

    config = summary.get("config", {})
    other = [
        key
        for key, value in asdict(SplitConfig()).items()
        if config.get(key) != (list(value) if isinstance(value, tuple) else value)
    ]
    if other:
        return None, f"Not compared with the reference split: other parameters than the paper's ({', '.join(other)})."
    if summary.get("revision") != REFERENCE_SPLIT["revision"] and not _has_pinned_composition(manifest):
        return None, (
            f"Not compared with the reference split: computed from other data than {pinned} of the dataset "
            "(its plankton images per source and class are not that revision's)."
        )
    return False, (
        f"DIFFERENT from the reference split of {pinned} "
        f"(sha256 {found[:16]}… instead of {REFERENCE_SPLIT['sha256'][:16]}…): the row assignment depends "
        f"on the random streams of numpy and datasets, and the reference was computed with {REFERENCE_SPLIT['versions']}; "
        f"this run used {summary.get('versions')}."
    )


def _has_pinned_composition(manifest: SplitManifest) -> bool:
    """Whether a manifest has, per source and class, the plankton images of the pinned revision."""
    from planktonzilla.paper.metadata import bundled_class_counts

    pinned = with_lineage(bundled_class_counts().filter(_is_plankton())).filter(pl.col("lineage") != "")
    pinned = pinned.group_by("dataset", "lineage").agg(pl.col("n").cast(pl.Int64).sum())
    names = pl.DataFrame(
        {"label": list(range(len(manifest.label_names))), "lineage": manifest.label_names}, schema_overrides={"label": pl.Int64}
    )
    found = (
        manifest.table.group_by("dataset", "label").agg(pl.len().cast(pl.Int64).alias("n")).join(names, on="label", how="left")
    )
    columns = ["dataset", "lineage", "n"]
    return found.select(columns).sort(columns).equals(pinned.select(columns).sort(columns))


def summarize(manifest: SplitManifest) -> dict:
    """Counts of a manifest: per split, per source and split, and the unseen classes."""
    table = manifest.table
    by_split = {}
    for split in manifest.split_names:
        rows = manifest.rows(split)
        by_split[split] = {"samples": rows.height, "classes": rows["label"].n_unique()}
    per_source = table.group_by("dataset", "split").agg(pl.len().alias("samples")).sort("dataset", "split")
    in_domain = table.filter(pl.col("split") != SPLIT_HOLDOUT)
    unseen = table.filter(pl.col("unseen"))
    # A class can be in validation or test and not in training only when an unstratified cut
    # was needed, which other fractions than the paper's can cause; counted so that it shows.
    seen_in_training = set(table.filter(pl.col("split") == SPLIT_TRAIN)["label"].to_list())
    return {
        "plankton_samples": table.height,
        "classes": len(manifest.label_names),
        "has_empty_class": "" in manifest.label_names,
        "splits": by_split,
        "in_domain_samples": in_domain.height,
        "in_domain_classes": in_domain["label"].n_unique(),
        "in_domain_classes_not_in_training": len(set(in_domain["label"].to_list()) - seen_in_training),
        "holdout_samples": table.filter(pl.col("split") == SPLIT_HOLDOUT).height,
        "unseen_classes": unseen["label"].n_unique(),
        "unseen_samples": unseen.height,
        "samples_per_source": {
            source: dict(zip(group["split"].to_list(), group["samples"].to_list(), strict=True))
            for (source,), group in per_source.group_by("dataset", maintain_order=True)
        },
    }


def kept_whole(manifest: SplitManifest) -> dict[str, int]:
    """The classes of a source that were too small to split, and their images.

    A class with fewer than :data:`MIN_CLASS_FREQ` images in a source is left out of the two
    stratified cuts and stays whole in training, as in the published script. The paper does
    not state the rule; it is why training has more classes than validation and test.

    Returns:
        ``classes_of_a_source`` (pairs of an in-domain source and a class) and ``samples``,
        counted on the manifest's rows; the keys of ``kept_whole`` in :func:`expected_sizes`.
    """
    in_domain = manifest.table.filter(pl.col("split") != SPLIT_HOLDOUT)
    small = in_domain.group_by("dataset", "label").agg(pl.len().alias("n")).filter(pl.col("n") < MIN_CLASS_FREQ)
    return {"samples": int(small["n"].sum()), "classes_of_a_source": small.height}


def class_table(manifest: SplitManifest) -> pl.DataFrame:
    """Per class: its images in each split, and whether it is one of the unseen classes."""
    counts = (
        manifest.table.group_by("label", "split")
        .agg(pl.len().alias("n"))
        .pivot(on="split", index="label", values="n")
        .fill_null(0)
    )
    for split in (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST, SPLIT_HOLDOUT):
        if split not in counts.columns:
            counts = counts.with_columns(pl.lit(0).alias(split))
    names = pl.DataFrame({"label": list(range(len(manifest.label_names))), "name": manifest.label_names})
    return (
        names.join(counts, on="label", how="left")
        .fill_null(0)
        .with_columns(((pl.col(SPLIT_TRAIN) == 0) & (pl.col(SPLIT_HOLDOUT) > 0)).alias("unseen"))
        .select("label", "name", SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST, SPLIT_HOLDOUT, "unseen")
        .sort("label")
    )


def save_manifest(manifest: SplitManifest, out_dir: str | os.PathLike) -> Path:
    """Write a manifest: ``splits.parquet``, ``labels.json``, ``classes.csv`` and ``manifest.json``.

    ``manifest.json`` carries the digest of the table and the class names as they are written,
    which :func:`load_manifest` checks. It is removed first and written last, so that a save
    that was interrupted leaves a directory that is refused, not the table of one manifest
    beside the summary of another.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MANIFEST_FILE).unlink(missing_ok=True)
    manifest.table.write_parquet(out_dir / SPLITS_FILE, compression="zstd")
    (out_dir / LABELS_FILE).write_text(json.dumps(manifest.label_names, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    class_table(manifest).write_csv(out_dir / CLASSES_FILE)
    summary = manifest.summary | {"sha256": digest(manifest)}
    write_whole(out_dir / MANIFEST_FILE, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return out_dir


def load_manifest(directory: str | os.PathLike, *, verify: bool = True) -> SplitManifest:
    """Read a manifest written by :func:`save_manifest`.

    Args:
        directory: Where it was written.
        verify: Check that the table and the class names are the ones ``manifest.json`` was
            written with (their digest). A fraction of a second for the paper's split; it is
            what catches files of two manifests in one directory.
    """
    directory = Path(directory)
    if not (directory / SPLITS_FILE).exists():
        raise FileNotFoundError(f"{directory} holds no split manifest ({SPLITS_FILE}). Create one with `pz_paper splits`.")
    absent = [name for name in (LABELS_FILE, MANIFEST_FILE) if not (directory / name).exists()]
    if absent:
        raise FileNotFoundError(
            f"The split manifest in {directory} is incomplete (no {', '.join(absent)}): writing it was interrupted. "
            "Create it again with `pz_paper splits`."
        )
    try:
        table = pl.read_parquet(directory / SPLITS_FILE)
    except pl.exceptions.PolarsError as error:
        raise not_whole(directory / SPLITS_FILE, "Parquet", error) from error
    manifest = SplitManifest(
        table=table, label_names=read_json(directory / LABELS_FILE), summary=read_json(directory / MANIFEST_FILE)
    )
    recorded = manifest.summary.get("sha256")
    if verify and recorded is not None and (found := digest(manifest)) != recorded:
        raise ValueError(
            f"The files of the split manifest in {directory} do not belong together: {SPLITS_FILE} and {LABELS_FILE} "
            f"have sha256 {found[:16]}…, {MANIFEST_FILE} records {recorded[:16]}…. "
            "Create the manifest again with `pz_paper splits`."
        )
    return manifest


def describe(manifest: SplitManifest) -> str:
    """The manifest's counts beside the paper's, as text for a log or a report."""
    summary = manifest.summary if "plankton_samples" in manifest.summary else summarize(manifest)
    paper = reference.EXPERIMENT
    lines = [
        f"Plankton images: {summary['plankton_samples']:,} in {summary['classes']} classes"
        + (" (one of them the empty class)" if summary["has_empty_class"] else ""),
        f"In-domain (training + validation + test): {summary['in_domain_samples']:,} images, "
        f"{summary['in_domain_classes']} classes",
    ]
    for split, numbers in summary["splits"].items():
        lines.append(f"  {split:<15} {numbers['samples']:>10,} images  {numbers['classes']:>4} classes")
    whole = kept_whole(manifest)
    if whole["classes_of_a_source"]:
        lines.append(
            f"Not split, whole in training (fewer than {MIN_CLASS_FREQ} images of the class in the source, as in the "
            f"published script): {whole['classes_of_a_source']} classes of a source, {whole['samples']:,} images"
        )
    lines += [
        f"Hold-out (Table 7): {summary['holdout_samples']:,} images; the paper reports {paper['holdout_samples']:,}",
        f"Unseen classes (Table 3): {summary['unseen_classes']} classes, {summary['unseen_samples']:,} images; "
        f"the paper reports {paper['unseen_classes']} and {paper['unseen_samples']:,}",
    ]
    for source, cuts in summary.get("unstratified_cuts", {}).items():
        lines.append(
            f"Not stratified, drawn as a plain permutation (as the published script does): {source}, {' and '.join(cuts)}"
        )
    lines.append(check_reference(manifest)[1])
    return "\n".join(lines)
