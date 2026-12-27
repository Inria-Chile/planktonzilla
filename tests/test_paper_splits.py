"""
(c) Inria

Tests of planktonzilla.paper.splits: which image goes to which split of the experiments.

What a split must be is taken from places that share no code with the module:

- the published script: ``build_only_plankton`` and ``stratified_split_by_dataset`` of
  gen_planktonzilla_only_plankton.py are run on an in-memory dataset, and the module must give
  the same rows, in the same order, with the same class indices;
- integer arithmetic written here for the sizes of the splits, applied to the class counts
  shipped with the package, which must give the reference split of the pinned revision;
- counts made by hand on the miniature of the published dataset that
  tests/test_paper_metadata.py builds.

Nothing here touches the network. One test reads a real metadata copy when the environment
variable ``PZ_PAPER_METADATA`` names one, and is skipped otherwise.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import datasets
import numpy as np
import polars as pl
import pytest
from datasets import ClassLabel, Dataset, Features, Value

from planktonzilla.paper import constants, metadata, splits
from planktonzilla.paper.constants import RANKS
from planktonzilla.paper.splits import SplitConfig, SplitManifest
from planktonzilla.planktonzilla_dataset import gen_planktonzilla_only_plankton as script
from tests.test_paper_metadata import (
    ACANTHARIA,
    ANIMALIA,
    ARTHROPODA,
    CALANIDAE,
    CALANUS,
    CHAETOCEROS,
    CLASSES,
    COPEPODA,
    CYANOBACTERIA,
    HELD_OUT,
    OCHROPHYTA,
    PLANTAE,
    SIPHONOPHORAE,
    Published,
    lineage_of,
    published_rows,
    write_published,
)

MINIATURE = SplitConfig(held_out=(HELD_OUT,))

# The classes of the miniature's in-domain sources, sorted, then those only its held-out source has.
IN_DOMAIN_NAMES = [
    "animalia",
    "animalia arthropoda",
    "animalia arthropoda copepoda",
    "animalia arthropoda copepoda calanoida calanidae",
    "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus",
    "animalia cnidaria siphonophorae",
    "chromista ochrophyta",
    "chromista ochrophyta bacillariophyceae chaetocerotales",
    "plantae",
]
HELD_OUT_ONLY_NAMES = ["bacteria cyanobacteria", "chromista radiozoa acantharia"]

# Counted by hand on tests.test_paper_metadata.CLASSES, plankton images that have a rank:
#   whoi      56 images in classes of five or more (23, 12, 9, 7, 5) and 3 in a smaller one:
#             validation 56 // 5 = 11, test 2 * 56 // 5 - 11 = 11, training 56 - 22 + 3 = 37
#   zooscan   38 (14, 10, 8, 6) and 2: validation 7, test 15 - 7 = 8, training 38 - 15 + 2 = 25
#   lensless  no class of five (4, 3, 1): 8 in training
#   planktoscope, held out: 9 + 11 + 3 + 4 = 27, of which 11 + 3 in classes no other source has
MINIATURE_PER_SOURCE = {
    "lensless": {"train": 8},
    "planktoscope": {"holdout": 27},
    "whoi": {"train": 37, "validation": 11, "test": 11},
    "zooscan": {"train": 25, "validation": 7, "test": 8},
}
MINIATURE_SAMPLES = {"train": 70, "validation": 18, "test": 19, "holdout": 27, "holdout_unseen": 14}
MINIATURE_CLASSES = {"all": 11, "in_domain": 9, "train": 9, "validation": 8, "test": 8, "holdout": 4, "holdout_unseen": 2}

PAPER_HELD_OUT = ("global_uvp5", "planktoscope", "planktonset1.0", "syke_ifcb_2022")

# The ``num_proc`` the published script's functions are given here. With 1, its default,
# ``datasets`` forks a worker for every ``map`` and ``filter``; ``None`` runs the same calls in
# this process, which a test run with threads can do safely.
IN_THIS_PROCESS = None


@pytest.fixture(autouse=True)
def quiet_datasets():
    """No progress bar for the few rows the published script's functions are run on."""
    were_disabled = datasets.are_progress_bars_disabled()
    datasets.disable_progress_bars()
    yield
    if not were_disabled:
        datasets.enable_progress_bars()


@pytest.fixture()
def published(tmp_path) -> Published:
    return write_published(tmp_path / "published")


@pytest.fixture()
def copy(published, tmp_path) -> Path:
    return metadata.fetch_metadata(tmp_path / "metadata", str(published.root))


def copy_of(tmp_path: Path, rows: list[dict], name: str = "other") -> Path:
    """A metadata copy of other rows than the miniature's (no image is needed to split)."""
    written = write_published(tmp_path / name, rows, images=[b""] * len(rows))
    return metadata.fetch_metadata(tmp_path / f"{name}-metadata", str(written.root))


def rows_of(classes: list[tuple[str, tuple, int]], seed: int = 3) -> list[dict]:
    """Rows of plankton images: ``(source, ranks, images)`` per class, shuffled."""
    return published_rows(tuple((source, ranks, True, count) for source, ranks, count in classes), seed=seed)


def shuffled_labels(counts, seed: int = 0, spacing: int = 1) -> np.ndarray:
    """Labels of one source: class ``i * spacing`` has ``counts[i]`` rows, in a shuffled order."""
    return np.random.default_rng(seed).permutation(np.repeat(np.arange(len(counts)) * spacing, counts))


def script_split(labels, num_classes: int, **options) -> tuple[list[int], list[int], list[int]]:
    """Positions of the training, validation and test rows the published script gives one source."""
    features = Features({"position": Value("int64"), "label": ClassLabel(num_classes=num_classes), "dataset": Value("string")})
    data = Dataset.from_dict(
        {"position": list(range(len(labels))), "label": [int(label) for label in labels], "dataset": ["one"] * len(labels)},
        features=features,
    )
    parts = script.stratified_split_by_dataset(data, num_proc=IN_THIS_PROCESS, **options)
    return tuple([] if part is None else list(part["position"]) for part in parts)


def as_lists(parts) -> tuple[list[int], ...]:
    return tuple([int(position) for position in part] for part in parts)


def script_on(published: Published, keep=lambda row: True, **options):
    """Run the published script's two steps on the miniature; the row number stands for the image.

    Returns:
        The class names the script gives, and its training, validation and test rows as
        ``(row numbers, class indices, sources)``.
    """
    numbered = [(number, row) for number, row in enumerate(published.rows) if keep(row)]
    features = Features(
        {"image": Value("int64"), "dataset": Value("string"), "plankton": Value("bool")} | dict.fromkeys(RANKS, Value("string"))
    )
    data = Dataset.from_dict(
        {
            "image": [number for number, _ in numbered],
            "dataset": [row["dataset"] for _, row in numbered],
            "plankton": [row["plankton"] for _, row in numbered],
            **{rank: [row[rank] for _, row in numbered] for rank in RANKS},
        },
        features=features,
    )
    plankton = script.build_only_plankton(data, num_proc=IN_THIS_PROCESS)
    parts = script.stratified_split_by_dataset(plankton, num_proc=IN_THIS_PROCESS, **options)
    return plankton.features["label"].names, [
        ([], [], []) if part is None else (list(part["image"]), list(part["label"]), list(part["dataset"])) for part in parts
    ]


def split_rows(manifest: SplitManifest, split: str) -> tuple[list[int], list[int], list[str]]:
    rows = manifest.rows(split)
    return rows[metadata.ROW_INDEX].to_list(), rows["label"].to_list(), rows["dataset"].to_list()


# ----------------------------------------------------------------------------------------
# split_source and cut against the published script
# ----------------------------------------------------------------------------------------

LAYOUTS = [
    (23, 12, 9, 7, 5, 3),  # the first source of the miniature: a class of exactly five, one below
    (5,),
    (5, 5),
    (40, 1, 1, 2),
    (6, 6, 6, 6, 6, 6, 6),
    (100, 37, 5, 5, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1),
    (5, 5, 5, 5, 6, 6, 6),  # an odd validation-and-test block, every class with two or three rows in it
]


@pytest.mark.parametrize("counts", LAYOUTS)
@pytest.mark.parametrize("seed", [42, 7])
def test_split_source_gives_the_rows_of_the_published_script(counts, seed):
    """Same rows in the same order: shuffled training rows, then the classes too small to cut."""
    labels = shuffled_labels(counts, seed=sum(counts), spacing=3)
    num_classes = 3 * len(counts)
    expected = script_split(labels, num_classes, seed=seed)
    assert as_lists(splits.split_source(labels, num_classes, seed=seed)) == expected

    total = sum(count for count in counts if count >= 5)
    small = sum(count for count in counts if count < 5)
    assert [len(part) for part in expected] == [total - 2 * total // 5 + small, total // 5, 2 * total // 5 - total // 5]
    assert sorted(itertools.chain(*expected)) == list(range(len(labels)))
    # The rows of the small classes close the training split, in dataset order.
    is_small = np.isin(labels, [3 * label for label, count in enumerate(counts) if count < 5])
    assert expected[0][len(expected[0]) - small :] == np.flatnonzero(is_small).tolist()


@pytest.mark.parametrize("counts", [(23, 12, 9, 7, 5, 3), (5,), (40, 1, 1, 2), (5, 5, 5, 5, 6, 6, 6)])
def test_the_library_path_gives_the_same_rows(counts):
    """``through_datasets`` calls ``Dataset.train_test_split`` itself: the slow path, and the reference one."""
    labels = shuffled_labels(counts, seed=1)
    through = splits.split_source(labels, len(counts), through_datasets=True)
    assert as_lists(through) == script_split(labels, len(counts))
    assert as_lists(through) == as_lists(splits.split_source(labels, len(counts)))


def test_labels_in_dataset_order_are_split_as_the_script_does():
    """Not shuffled: the blocks of equal labels a source can come in."""
    labels = np.repeat(np.arange(4), (11, 7, 5, 2))
    assert as_lists(splits.split_source(labels, 4)) == script_split(labels, 4)


def test_a_source_of_small_classes_only_goes_whole_to_training():
    labels = shuffled_labels((4, 3, 1), seed=2)
    train, validation, test = splits.split_source(labels, 3)
    assert train.tolist() == list(range(8))  # dataset order, as the script appends the source
    assert validation.tolist() == [] == test.tolist()
    assert as_lists((train, validation, test)) == script_split(labels, 3)
    noted: list[str] = []
    splits.split_source(labels, 3, through_datasets=True, unstratified=noted)
    assert noted == []


@pytest.mark.parametrize(
    ("counts", "test_fraction", "validation_fraction", "fallbacks"),
    [
        # Two validation rows for four classes: the second cut cannot be stratified.
        ((10, 10, 10, 10), 0.3, 0.05, [splits.SECOND_CUT]),
        # Five rows cut off for ten classes, then a block with classes of one row: neither can.
        ((5,) * 10, 0.05, 0.05, [splits.FIRST_CUT, splits.SECOND_CUT]),
        # The first cut leaves one row of a class in the block.
        ((6, 6, 6), 0.2, 0.1, [splits.SECOND_CUT]),
        ((10, 10, 10, 10), 0.3, 0.2, []),
    ],
)
@pytest.mark.parametrize("through_datasets", [False, True])
def test_a_cut_that_cannot_be_stratified_falls_back_as_the_script_does(
    counts, test_fraction, validation_fraction, fallbacks, through_datasets, caplog
):
    labels = shuffled_labels(counts, seed=5)
    noted: list[str] = []
    found = splits.split_source(
        labels,
        len(counts),
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        through_datasets=through_datasets,
        unstratified=noted,
    )
    assert as_lists(found) == script_split(labels, len(counts), test_frac=test_fraction, val_frac=validation_fraction)
    assert noted == fallbacks
    said = [record.message for record in caplog.records if record.name == splits.__name__ and "falling back" in record.message]
    assert len(said) == len(fallbacks)


def test_the_unstratified_cut_is_a_plain_permutation_of_a_fresh_generator():
    """What ``train_test_split`` does without ``stratify_by_column``, written out."""
    labels = np.array([0] * 9 + [1])  # a class of one row cannot be stratified
    noted = []
    first, second = splits.cut(labels, 2, 4, seed=42, on_fallback=noted.append)
    permutation = np.random.default_rng(42).permutation(10)
    assert second.tolist() == permutation[:4].tolist()
    assert first.tolist() == permutation[4:].tolist()
    assert len(noted) == 1 and isinstance(noted[0], ValueError)
    slow = splits.cut(labels, 2, 4, seed=42, through_datasets=True)
    assert (slow[0].tolist(), slow[1].tolist()) == (first.tolist(), second.tolist())


def test_the_split_depends_on_the_seed_and_on_nothing_else():
    labels = shuffled_labels((30, 20, 10, 3), seed=9)
    first = as_lists(splits.split_source(labels, 4, seed=42))
    assert as_lists(splits.split_source(labels.copy(), 4, seed=42)) == first
    assert as_lists(splits.split_source(labels.astype(np.int32), 4, seed=42)) == first
    assert as_lists(splits.split_source(labels.tolist(), 9, seed=42)) == first  # the size of the label space plays no part
    other = as_lists(splits.split_source(labels, 4, seed=43))
    assert other != first
    assert [len(part) for part in other] == [len(part) for part in first]


def test_cut_refuses_a_part_without_rows():
    labels = np.zeros(10, dtype=np.int64)
    for size in (0, 10, 11, -1):
        with pytest.raises(ValueError, match="both parts of a cut need at least one row"):
            splits.cut(labels, 1, size, seed=0)


@pytest.mark.parametrize("through_datasets", [False, True])
def test_cut_takes_a_numpy_integer_as_a_size(through_datasets):
    """``train_test_split`` rejects ``numpy.int64(4)`` as a size; sizes computed with NumPy must still work."""
    labels = shuffled_labels((12, 8), seed=4)
    expected = splits.cut(labels, 2, 4, seed=1, through_datasets=through_datasets)
    found = splits.cut(labels, 2, np.int64(4), seed=1, through_datasets=through_datasets)
    assert (found[0].tolist(), found[1].tolist()) == (expected[0].tolist(), expected[1].tolist())
    assert len(found[1]) == 4


def test_cut_survives_the_librarys_private_helper_moving(monkeypatch, caplog):
    """The index generator is private to ``datasets``; without it the public method does the same job."""
    labels = shuffled_labels((23, 12, 9, 7, 5, 3), seed=1)
    expected = as_lists(splits.split_source(labels, 6))
    monkeypatch.setitem(sys.modules, "datasets.utils.stratify", None)  # the import now fails
    assert as_lists(splits.split_source(labels, 6)) == expected
    assert any("cutting through Dataset.train_test_split" in record.message for record in caplog.records)


def test_cut_survives_the_librarys_private_helper_changing_its_arguments(monkeypatch, caplog):
    import datasets.utils.stratify as stratify

    labels = shuffled_labels((23, 12, 9, 7, 5, 3), seed=1)
    expected = as_lists(splits.split_source(labels, 6))

    def renamed(y, n_train):  # no longer the signature the module calls
        raise AssertionError("not reached: the call itself fails")

    monkeypatch.setattr(stratify, "stratified_shuffle_split_generate_indices", renamed)
    assert as_lists(splits.split_source(labels, 6)) == expected
    assert any("could not be called directly" in record.message for record in caplog.records)


def test_the_floor_below_which_a_class_is_not_cut_is_the_scripts():
    assert script.MIN_CLASS_FREQ == 5 == constants.MIN_CLASS_FREQUENCY
    assert (script.SEED, script.TEST_FRAC, script.VAL_FRAC) == (42, 0.2, 0.2)
    assert (constants.SPLIT_SEED, constants.TEST_FRACTION, constants.VALIDATION_FRACTION) == (42, 0.2, 0.2)
    assert SplitConfig() == SplitConfig(PAPER_HELD_OUT, 42, 0.2, 0.2, True)


# ----------------------------------------------------------------------------------------
# The sizes of the splits in closed form
# ----------------------------------------------------------------------------------------


def sizes_by_hand(class_counts: pl.DataFrame, held_out, drop_unlabelled: bool = True) -> tuple[dict, dict, dict, dict]:
    """The sizes of the paper's split from a class-count table, in integer arithmetic.

    A second implementation, on purpose: plain Python over the rows of the table, the label
    rule of the published script (:func:`lineage_of`) and ``n // 5`` where the module multiplies
    by 0.2.

    Returns:
        Images per split, classes per split, images per source and split, and what stays whole
        in training (images, and classes of a source below five images).
    """
    images: dict[str, Counter] = defaultdict(Counter)
    for row in class_counts.iter_rows(named=True):
        if row["plankton"] is not True or row["Kingdom"] == "":
            continue
        name = lineage_of(row[rank] for rank in RANKS)
        if name or not drop_unlabelled:
            images[row["dataset"]][name] += row["n"]

    samples = dict.fromkeys(("train", "validation", "test", "holdout", "holdout_unseen"), 0)
    per_source: dict[str, dict[str, int]] = {}
    in_domain, cut, held = set(), set(), Counter()
    kept_whole = {"samples": 0, "classes_of_a_source": 0}
    for source, classes in images.items():
        if source in held_out:
            per_source[source] = {"holdout": sum(classes.values())}
            held.update(classes)
            continue
        n = sum(count for count in classes.values() if count >= 5)
        m = sum(count for count in classes.values() if count < 5)
        sizes = {"train": n - 2 * n // 5 + m, "validation": n // 5, "test": 2 * n // 5 - n // 5}
        per_source[source] = {split: size for split, size in sizes.items() if size}
        in_domain |= set(classes)
        cut |= {name for name, count in classes.items() if count >= 5}
        kept_whole["samples"] += m
        kept_whole["classes_of_a_source"] += sum(count < 5 for count in classes.values())
    for sizes in per_source.values():
        for split, size in sizes.items():
            samples[split] += size
    unseen = set(held) - in_domain
    samples["holdout_unseen"] = sum(held[name] for name in unseen)
    classes = {
        "all": len(in_domain | set(held)),
        "in_domain": len(in_domain),
        "train": len(in_domain),
        "validation": len(cut),
        "test": len(cut),
        "holdout": len(held),
        "holdout_unseen": len(unseen),
    }
    return samples, classes, per_source, kept_whole


def test_the_fractions_of_the_paper_are_fifths_in_floating_point_too():
    """``int(n * 0.4)`` and ``int(n * 0.2)``, as the script computes them, are ``2n // 5`` and ``n // 5``."""
    n = np.arange(0, 5_000_001, dtype=np.int64)
    assert 0.2 + 0.2 == 0.4
    assert np.array_equal((n * (0.2 + 0.2)).astype(np.int64), 2 * n // 5)
    assert np.array_equal((n * 0.2).astype(np.int64), n // 5)
    for count in (5, 6, 7, 8, 9, 56, 38, 993_092, 3_748_889):
        assert (int(count * (0.2 + 0.2)), int(count * 0.2)) == (2 * count // 5, count // 5)


# The split of the pinned revision per source (training, validation, test), measured on the
# manifest built from a metadata copy of the published dataset; the four held-out sources whole.
PINNED_IN_DOMAIN = {
    "flowcamnet": (62_024, 20_674, 20_674),
    "isiisnet": (36_596, 12_198, 12_198),
    "jedioceans": (142_170, 47_387, 47_388),
    "lensless": (3_840, 1_280, 1_280),
    "medplanktonset": (46_379, 15_446, 15_446),
    "sykezooscan2024": (13_139, 4_379, 4_380),
    "uvp6net": (29_376, 9_791, 9_792),
    "whoi": (297_876, 99_290, 99_290),
    "zoocamnet": (516_865, 172_288, 172_288),
    "zoolake": (10_317, 3_438, 3_439),
    "zooscan": (595_856, 198_618, 198_618),
}
PINNED_HELD_OUT = {"global_uvp5": 576_302, "planktonset1.0": 51_163, "planktoscope": 134_455, "syke_ifcb_2022": 62_949}
# What the published script, which holds nothing out, would send to training from those four:
# 345,801 + 30,698 + 80,692 + 37,770 (three fifths of each, by the same arithmetic).
HELD_OUT_IMAGES_THE_SCRIPT_TRAINS_ON = 494_961


def test_the_reference_split_follows_from_the_bundled_class_counts():
    """No row-level data, no random draw: 1,482 rows of counts give every size of the reference split."""
    counts = metadata.bundled_class_counts()
    samples, classes, per_source, kept_whole = sizes_by_hand(counts, PAPER_HELD_OUT)

    assert samples == constants.REFERENCE_SPLIT["samples"]
    assert classes == constants.REFERENCE_SPLIT["classes"]
    assert samples == {
        "train": 1_754_438,
        "validation": 584_789,
        "test": 584_793,
        "holdout": 824_869,
        "holdout_unseen": 111_490,
    }
    assert classes == {
        "all": 597,
        "in_domain": 381,
        "train": 381,
        "validation": 356,
        "test": 356,
        "holdout": 379,
        "holdout_unseen": 216,
    }
    assert per_source == {
        source: dict(zip(("train", "validation", "test"), sizes, strict=True)) for source, sizes in PINNED_IN_DOMAIN.items()
    } | {source: {"holdout": size} for source, size in PINNED_HELD_OUT.items()}
    assert sum(samples[split] for split in ("train", "validation", "test", "holdout")) == 3_748_889

    found = splits.expected_sizes(counts)
    assert found["samples"] == samples
    assert found["classes"] == classes
    assert found["samples_per_source"] == per_source
    assert found["kept_whole"] == kept_whole == {"samples": 50, "classes_of_a_source": 28}
    assert list(found["samples"]) == list(constants.REFERENCE_SPLIT["samples"])
    assert list(found["classes"]) == list(constants.REFERENCE_SPLIT["classes"])


def test_the_published_script_run_as_it_is_gives_other_sizes():
    """No source held out, the 516 images without a rank kept: what the script does on the whole dataset."""
    counts = metadata.bundled_class_counts()
    legacy = SplitConfig(held_out=(), drop_unlabelled=False)
    samples, classes, per_source, kept_whole = sizes_by_hand(counts, (), drop_unlabelled=False)
    assert samples == {"train": 2_249_707, "validation": 749_846, "test": 749_852, "holdout": 0, "holdout_unseen": 0}
    assert classes["all"] == classes["in_domain"] == 598  # the 597, and the class named by the empty string
    found = splits.expected_sizes(counts, legacy)
    assert (found["samples"], found["classes"], found["samples_per_source"], found["kept_whole"]) == (
        samples,
        classes,
        per_source,
        kept_whole,
    )
    assert samples["train"] + samples["validation"] + samples["test"] == 3_749_405 == 3_748_889 + 516
    # The images of the four held-out sources that the script would train on (the module's docstring: "about 495,000").
    assert sum(per_source[source]["train"] for source in PAPER_HELD_OUT) == HELD_OUT_IMAGES_THE_SCRIPT_TRAINS_ON


def test_expected_sizes_of_the_miniature_are_the_hand_count(copy):
    kept_whole = {"samples": 13, "classes_of_a_source": 5}  # 3 + 2 + 4 + 3 + 1 images
    found = splits.expected_sizes(metadata.class_counts(copy), MINIATURE)
    assert found == {
        "samples": MINIATURE_SAMPLES,
        "classes": MINIATURE_CLASSES,
        "samples_per_source": MINIATURE_PER_SOURCE,
        "kept_whole": kept_whole,
    }
    by_hand = sizes_by_hand(metadata.class_counts(copy), (HELD_OUT,))
    assert by_hand == (MINIATURE_SAMPLES, MINIATURE_CLASSES, MINIATURE_PER_SOURCE, kept_whole)


def test_expected_sizes_fails_where_the_split_would(copy):
    counts = metadata.class_counts(copy)
    with pytest.raises(
        ValueError, match=r"Held-out source\(s\) \['global_uvp5', 'planktonset1.0', 'syke_ifcb_2022'\] have no plankton image"
    ):
        splits.expected_sizes(counts)
    tiny = SplitConfig(held_out=(HELD_OUT,), test_fraction=0.01, validation_fraction=0.01)
    # 56 images to cut: int(56 * 0.02) = 1 for validation and test together, int(56 * 0.01) = 0 for validation.
    message = r"Cannot split the source «whoi» \(59 plankton images\): Cannot take 0 of 1 rows: both parts of a cut need"
    with pytest.raises(ValueError, match=message):
        splits.expected_sizes(counts, tiny)
    with pytest.raises(ValueError, match=message):
        splits.build_manifest(copy, tiny)


@pytest.mark.parametrize("trial", range(3))
def test_real_splits_have_the_sizes_of_the_closed_form(tmp_path, trial):
    """Random sources, classes and fractions: what is drawn has the sizes that are predicted."""
    generator = np.random.default_rng(100 + trial)
    lineages = [COPEPODA, CALANIDAE, CALANUS, ANIMALIA, ARTHROPODA, OCHROPHYTA, CHAETOCEROS, PLANTAE, SIPHONOPHORAE, ACANTHARIA]
    classes = []
    for source in ("alpha", "beta", "gamma", "delta"):
        chosen = generator.choice(len(lineages), size=int(generator.integers(2, 9)), replace=False)
        classes += [(source, lineages[index], int(generator.integers(1, 30))) for index in chosen[1:]]
        classes.append((source, lineages[chosen[0]], 20 + int(generator.integers(0, 30))))  # enough rows for every cut
    directory = copy_of(tmp_path, rows_of(classes, seed=trial))
    fractions = [(0.2, 0.2), (0.1, 0.3), (0.25, 0.15)][trial]
    config = SplitConfig(held_out=("delta",), seed=trial, test_fraction=fractions[0], validation_fraction=fractions[1])

    manifest = splits.build_manifest(directory, config)
    predicted = splits.expected_sizes(metadata.class_counts(directory), config)
    summary = manifest.summary
    assert summary["samples_per_source"] == predicted["samples_per_source"]
    assert {split: numbers["samples"] for split, numbers in summary["splits"].items()} == {
        split: size for split, size in predicted["samples"].items() if size
    }
    assert (summary["classes"], summary["in_domain_classes"]) == (
        predicted["classes"]["all"],
        predicted["classes"]["in_domain"],
    )
    assert summary["splits"]["holdout"]["classes"] == predicted["classes"]["holdout"]
    if trial == 0:  # the paper's fractions: integer arithmetic, and the numbers of classes are exact
        samples, by_class, per_source, kept_whole = sizes_by_hand(metadata.class_counts(directory), ("delta",))
        assert predicted == {
            "samples": samples,
            "classes": by_class,
            "samples_per_source": per_source,
            "kept_whole": kept_whole,
        }
        assert {split: numbers["classes"] for split, numbers in summary["splits"].items()} == {
            split: count for split, count in by_class.items() if split in summary["splits"]
        }
        assert summary["unstratified_cuts"] == {}


def test_the_fractions_of_the_paper_never_need_an_unstratified_cut():
    """Every class of five or more gets three fifths in training and a row in validation and in test.

    The docstring of ``expected_sizes`` argues it; this draws the splits. The layouts are the
    ones that could break it: many classes of exactly five rows, sources whose size is not a
    multiple of five, blocks where every class has two or three rows.
    """
    generator = np.random.default_rng(2026)
    layouts = [counts for size in (1, 2, 3) for counts in itertools.combinations_with_replacement(range(5, 12), size)]
    for trial in range(600):
        classes = int(generator.integers(1, 40))
        kind = trial % 3
        if kind == 0:
            counts = generator.integers(5, 8, size=classes)
        elif kind == 1:
            counts = np.full(classes, 5)
            counts[: int(generator.integers(0, classes + 1))] = 6
        else:
            counts = np.concatenate([np.full(classes, 5), generator.integers(5, 400, size=int(generator.integers(0, 4)))])
        layouts.append(tuple(int(count) for count in counts))

    for number, counts in enumerate(layouts):
        labels = shuffled_labels(counts, seed=number)
        noted: list[str] = []
        train, validation, test = splits.split_source(labels, len(counts), seed=number, unstratified=noted)
        assert noted == [], counts
        n = len(labels)
        assert (len(train), len(validation), len(test)) == (n - 2 * n // 5, n // 5, 2 * n // 5 - n // 5), counts
        per_class = [np.bincount(labels[part], minlength=len(counts)) for part in (train, validation, test)]
        assert (per_class[0] >= 3 * np.asarray(counts) // 5).all(), counts
        assert (per_class[1] >= 1).all() and (per_class[2] >= 1).all(), counts


# ----------------------------------------------------------------------------------------
# plankton_rows
# ----------------------------------------------------------------------------------------


def test_plankton_rows_keeps_what_the_scripts_filter_keeps():
    """``plankton is True and Kingdom != ""``: a missing Kingdom passes, an empty one does not."""
    cases = [
        # plankton, Kingdom, Phylum
        (True, "animalia", "arthropoda"),
        (True, None, "radiozoa"),  # kept, and named by the ranks it has
        (True, "", "ochrophyta"),  # dropped: the empty string
        (False, "animalia", None),
        (None, "animalia", None),
        (True, None, None),  # kept by the script, with no rank at all
        (True, "plantae", None),
    ]
    frame = pl.DataFrame(
        {
            metadata.ROW_INDEX: list(range(len(cases))),
            "dataset": ["one"] * len(cases),
            "plankton": [case[0] for case in cases],
            "Kingdom": [case[1] for case in cases],
            "Phylum": [case[2] for case in cases],
            **{rank: [None] * len(cases) for rank in RANKS[2:]},
        },
        schema_overrides=dict.fromkeys(RANKS, pl.String),
    )
    kept = splits.plankton_rows(frame.lazy(), drop_unlabelled=False)
    assert kept.columns == [metadata.ROW_INDEX, "dataset", "lineage"]
    assert kept.rows() == [(0, "one", "animalia arthropoda"), (1, "one", "radiozoa"), (5, "one", ""), (6, "one", "plantae")]
    assert splits.plankton_rows(frame.lazy())[metadata.ROW_INDEX].to_list() == [0, 1, 6]

    # The script's own filter and label, on the same rows.
    features = Features(
        {"image": Value("int64"), "dataset": Value("string"), "plankton": Value("bool")} | dict.fromkeys(RANKS, Value("string"))
    )
    data = Dataset.from_dict(
        {
            "image": frame[metadata.ROW_INDEX].to_list(),
            **{name: frame[name].to_list() for name in ("dataset", "plankton", *RANKS)},
        },
        features=features,
    )
    only_plankton = script.build_only_plankton(data, num_proc=IN_THIS_PROCESS)
    names = only_plankton.features["label"].names
    assert [
        (row, "one", names[label]) for row, label in zip(only_plankton["image"], only_plankton["label"], strict=True)
    ] == kept.rows()


def test_plankton_rows_of_the_miniature(published, copy):
    expected = [row for row in range(len(published.rows)) if published.is_plankton(row)]
    everything = splits.plankton_rows(copy, drop_unlabelled=False)
    assert everything[metadata.ROW_INDEX].to_list() == expected
    assert everything["lineage"].to_list() == [published.lineage(row) for row in expected]
    assert everything["dataset"].to_list() == [published.rows[row]["dataset"] for row in expected]
    labelled = [row for row in expected if published.lineage(row)]
    assert splits.plankton_rows(copy)[metadata.ROW_INDEX].to_list() == labelled
    assert (len(expected), len(labelled)) == (139, 134)


# ----------------------------------------------------------------------------------------
# build_manifest
# ----------------------------------------------------------------------------------------


def test_the_manifest_of_the_miniature_has_the_sizes_counted_by_hand(copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    summary = manifest.summary
    assert summary["samples_per_source"] == MINIATURE_PER_SOURCE
    assert {split: numbers["samples"] for split, numbers in summary["splits"].items()} == MINIATURE_SAMPLES
    assert {split: numbers["classes"] for split, numbers in summary["splits"].items()} == {
        split: MINIATURE_CLASSES[split] for split in MINIATURE_SAMPLES
    }
    assert summary["plankton_samples"] == 134
    assert (summary["classes"], summary["in_domain_classes"], summary["in_domain_samples"]) == (11, 9, 107)
    assert (summary["holdout_samples"], summary["unseen_classes"], summary["unseen_samples"]) == (27, 2, 14)
    assert summary["in_domain_classes_not_in_training"] == 0
    assert summary["has_empty_class"] is False
    assert summary["unstratified_cuts"] == {}
    assert manifest.split_names == ["train", "validation", "test", "holdout", "holdout_unseen"]
    assert manifest.table.columns == [metadata.ROW_INDEX, "dataset", "label", "split", "order", "unseen"]


def test_the_label_space_has_the_in_domain_classes_first(copy):
    """Sorted within each block; a plain sort would put a held-out class in the middle."""
    manifest = splits.build_manifest(copy, MINIATURE)
    assert manifest.label_names == IN_DOMAIN_NAMES + HELD_OUT_ONLY_NAMES
    assert manifest.in_domain_label_names == IN_DOMAIN_NAMES
    assert manifest.label_names != sorted(manifest.label_names)
    assert IN_DOMAIN_NAMES == sorted(
        lineage_of(ranks)
        for ranks in (ANIMALIA, ARTHROPODA, COPEPODA, CALANIDAE, CALANUS, SIPHONOPHORAE, OCHROPHYTA, CHAETOCEROS, PLANTAE)
    )
    assert HELD_OUT_ONLY_NAMES == sorted(lineage_of(ranks) for ranks in (ACANTHARIA, CYANOBACTERIA))


def test_every_row_has_the_class_and_the_source_of_its_image(published, copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    table = manifest.table.sort(metadata.ROW_INDEX)
    rows = table[metadata.ROW_INDEX].to_list()
    assert rows == [row for row in range(len(published.rows)) if published.is_plankton(row) and published.lineage(row)]
    assert [manifest.label_names[label] for label in table["label"].to_list()] == [published.lineage(row) for row in rows]
    assert table["dataset"].to_list() == [published.rows[row]["dataset"] for row in rows]
    for split in ("train", "validation", "test", "holdout"):
        assert manifest.rows(split)["order"].to_list() == list(range(MINIATURE_SAMPLES[split]))


def test_the_in_domain_splits_are_those_of_the_script_run_on_the_in_domain_sources(published, copy):
    """Rows, order and class indices: the script, given the eleven sources alone, would write this."""
    manifest = splits.build_manifest(copy, MINIATURE)
    names, parts = script_on(published, keep=lambda row: row["dataset"] != HELD_OUT and any(row[rank] for rank in RANKS))
    assert names == manifest.in_domain_label_names == IN_DOMAIN_NAMES
    for split, expected in zip(("train", "validation", "test"), parts, strict=True):
        assert split_rows(manifest, split) == expected, split
    assert [len(part[0]) for part in parts] == [70, 18, 19]


def test_the_held_out_source_is_whole_in_holdout_and_nowhere_else(published, copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    held_out = [
        row
        for row in range(len(published.rows))
        if published.rows[row]["dataset"] == HELD_OUT and published.is_plankton(row) and published.lineage(row)
    ]
    holdout = manifest.rows("holdout")
    assert holdout[metadata.ROW_INDEX].to_list() == held_out  # dataset order
    assert set(holdout["dataset"].to_list()) == {HELD_OUT}
    in_domain = manifest.table.filter(pl.col("split") != "holdout")
    assert HELD_OUT not in set(in_domain["dataset"].to_list())
    assert not in_domain["unseen"].any()
    assert in_domain["label"].max() == len(IN_DOMAIN_NAMES) - 1


def test_unseen_is_a_held_out_image_whose_class_has_no_training_image(published, copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    trained = {published.lineage(row) for row in manifest.rows("train")[metadata.ROW_INDEX].to_list()}
    holdout = manifest.rows("holdout")
    expected = [published.lineage(row) not in trained for row in holdout[metadata.ROW_INDEX].to_list()]
    assert holdout["unseen"].to_list() == expected
    unseen = manifest.rows("holdout_unseen")
    assert unseen[metadata.ROW_INDEX].to_list() == [
        row for row, flag in zip(holdout[metadata.ROW_INDEX].to_list(), expected, strict=True) if flag
    ]
    assert Counter(published.lineage(row) for row in unseen[metadata.ROW_INDEX].to_list()) == {
        lineage_of(ACANTHARIA): 11,
        lineage_of(CYANOBACTERIA): 3,
    }
    # A class the held-out source shares with a class too small to cut is seen: it is in training.
    assert lineage_of(CALANUS) in trained
    assert not unseen.filter(pl.col("label") == manifest.label_names.index(lineage_of(CALANUS))).height


def test_without_held_out_sources_the_manifest_is_the_scripts_output(published, copy):
    """``held_out=()`` and ``drop_unlabelled=False``: the published script, row for row."""
    manifest = splits.build_manifest(copy, SplitConfig(held_out=(), drop_unlabelled=False))
    names, parts = script_on(published)
    assert manifest.label_names == names == manifest.in_domain_label_names
    assert names[0] == ""  # the class the script makes of the images without a rank
    for split, expected in zip(("train", "validation", "test"), parts, strict=True):
        assert split_rows(manifest, split) == expected, split
    assert manifest.split_names == ["train", "validation", "test"]
    assert manifest.summary["has_empty_class"] is True
    assert not manifest.table["unseen"].any()
    assert manifest.table.height == 139


def test_images_without_a_rank_are_dropped_unless_asked_for(published, copy):
    dropped = splits.build_manifest(copy, MINIATURE)
    kept = splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), drop_unlabelled=False))
    unlabelled = [row for row in range(len(published.rows)) if published.is_plankton(row) and not published.lineage(row)]
    assert len(unlabelled) == 5
    assert not set(dropped.table[metadata.ROW_INDEX].to_list()) & set(unlabelled)
    assert "" not in dropped.label_names

    assert kept.label_names == ["", *IN_DOMAIN_NAMES, *HELD_OUT_ONLY_NAMES]
    of_empty_class = kept.table.filter(pl.col("label") == 0).sort(metadata.ROW_INDEX)
    assert of_empty_class[metadata.ROW_INDEX].to_list() == unlabelled
    # Four of them in a source where they are a class too small to cut, one in the held-out source.
    assert Counter(of_empty_class["split"].to_list()) == {"train": 4, "holdout": 1}
    assert not of_empty_class["unseen"].any()
    assert kept.summary["samples_per_source"] == MINIATURE_PER_SOURCE | {
        "whoi": {"train": 41, "validation": 11, "test": 11},
        "planktoscope": {"holdout": 28},
    }
    assert kept.summary["has_empty_class"] is True
    names, parts = script_on(published, keep=lambda row: row["dataset"] != HELD_OUT)
    assert names == kept.in_domain_label_names
    for split, expected in zip(("train", "validation", "test"), parts, strict=True):
        assert split_rows(kept, split) == expected, split


def test_the_paper_configuration_needs_its_four_held_out_sources(copy):
    with pytest.raises(
        ValueError, match=r"Held-out source\(s\) \['global_uvp5', 'planktonset1.0', 'syke_ifcb_2022'\] have no plankton image"
    ):
        splits.build_manifest(copy)
    with pytest.raises(ValueError, match=r"present: \['lensless', 'planktoscope', 'whoi', 'zooscan'\]"):
        splits.build_manifest(copy, SplitConfig(held_out=("planktoscope", "nowhere")))


def paper_like_rows() -> list[dict]:
    """The miniature with its held-out rows spread over the four sources the paper holds out."""
    names = itertools.cycle(PAPER_HELD_OUT)
    return published_rows(
        tuple(
            (next(names) if source == HELD_OUT else source, ranks, plankton, count)
            for source, ranks, plankton, count in CLASSES
        )
    )


def test_the_paper_configuration_holds_four_sources_out(tmp_path, copy):
    rows = paper_like_rows()
    manifest = splits.build_manifest(copy_of(tmp_path, rows))  # the defaults: the paper's protocol
    assert manifest.summary["config"] == {
        "held_out": list(PAPER_HELD_OUT),
        "seed": 42,
        "test_fraction": 0.2,
        "validation_fraction": 0.2,
        "drop_unlabelled": True,
        "min_class_frequency": 5,
    }
    assert {split: numbers["samples"] for split, numbers in manifest.summary["splits"].items()} == MINIATURE_SAMPLES
    holdout = manifest.rows("holdout")
    # Source after source in the order of their names, each in dataset order.
    assert [source for source, _ in itertools.groupby(holdout["dataset"].to_list())] == [
        "global_uvp5",
        "planktonset1.0",
        "planktoscope",
        "syke_ifcb_2022",
    ]
    assert Counter(holdout["dataset"].to_list()) == {
        "global_uvp5": 9,
        "planktonset1.0": 3,
        "planktoscope": 11,
        "syke_ifcb_2022": 4,
    }
    for _, block in holdout.group_by("dataset", maintain_order=True):
        assert block[metadata.ROW_INDEX].is_sorted()
    # The in-domain rows are the miniature's: holding other sources out changes nothing for them.
    miniature = splits.build_manifest(copy, MINIATURE)
    for split in ("train", "validation", "test"):
        assert split_rows(manifest, split) == split_rows(miniature, split)


def test_a_dataset_whose_in_domain_classes_are_all_small_has_training_images_only(tmp_path):
    rows = rows_of(
        [("lensless", ARTHROPODA, 4), ("lensless", PLANTAE, 2), ("planktoscope", ACANTHARIA, 6), ("planktoscope", PLANTAE, 1)]
    )
    directory = copy_of(tmp_path, rows)
    manifest = splits.build_manifest(directory, MINIATURE)
    assert manifest.split_names == ["train", "holdout", "holdout_unseen"]
    assert manifest.rows("validation").height == 0 == manifest.rows("test").height
    assert manifest.summary["samples_per_source"] == {"lensless": {"train": 6}, "planktoscope": {"holdout": 7}}
    assert (manifest.summary["unseen_classes"], manifest.summary["unseen_samples"]) == (1, 6)
    predicted = splits.expected_sizes(metadata.class_counts(directory), MINIATURE)
    assert predicted["samples"] == {"train": 6, "validation": 0, "test": 0, "holdout": 7, "holdout_unseen": 6}
    assert [line.split()[0] for line in splits.describe(manifest).splitlines() if line.startswith("  ")] == [
        "train",
        "holdout",
        "holdout_unseen",
    ]


def test_a_dataset_with_every_source_held_out_has_no_training_image(tmp_path):
    rows = rows_of([("planktoscope", ACANTHARIA, 6), ("planktoscope", PLANTAE, 1)])
    manifest = splits.build_manifest(copy_of(tmp_path, rows), MINIATURE)
    assert manifest.split_names == ["holdout", "holdout_unseen"]
    assert manifest.in_domain_label_names == []
    assert manifest.label_names == ["chromista radiozoa acantharia", "plantae"]
    assert manifest.table["unseen"].all()


def test_a_copy_without_plankton_cannot_be_split(tmp_path):
    rows = published_rows((("whoi", COPEPODA, False, 6), ("whoi", (), None, 2)))
    with pytest.raises(ValueError, match=r"No plankton image in .*: there is nothing to split"):
        splits.build_manifest(copy_of(tmp_path, rows), MINIATURE)


def test_a_cut_that_fell_back_is_named_in_the_summary(tmp_path):
    rows = rows_of([("whoi", ranks, 10) for ranks in (COPEPODA, CALANIDAE, OCHROPHYTA, PLANTAE)] + [("zooscan", ANIMALIA, 40)])
    config = SplitConfig(held_out=(), test_fraction=0.3, validation_fraction=0.05)
    manifest = splits.build_manifest(copy_of(tmp_path, rows), config)
    assert manifest.summary["unstratified_cuts"] == {"whoi": [splits.SECOND_CUT]}
    assert manifest.summary["samples_per_source"] == {
        "whoi": {"train": 26, "validation": 2, "test": 12},
        "zooscan": {"train": 26, "validation": 2, "test": 12},
    }
    text = splits.describe(manifest)
    assert "Not stratified, drawn as a plain permutation (as the published script does): whoi, test against validation" in text


def test_a_class_that_only_validation_and_test_have_is_unseen(tmp_path):
    """Unseen means "no training image", which is not "no in-domain image" once a cut was not stratified.

    These fractions leave the training split of «whoi» two images for four classes: the first cut
    is a plain permutation, and at least two classes have no training image whichever rows it
    draws. Their held-out images are unseen, although validation or test hold the class.
    """
    ranks = (COPEPODA, CALANIDAE, OCHROPHYTA, PLANTAE)
    rows = rows_of([("whoi", rank, 5) for rank in ranks] + [(HELD_OUT, rank, 3) for rank in (*ranks, ACANTHARIA)])
    config = SplitConfig(held_out=(HELD_OUT,), test_fraction=0.5, validation_fraction=0.4)
    manifest = splits.build_manifest(copy_of(tmp_path, rows), config)
    summary = manifest.summary
    assert summary["unstratified_cuts"] == {"whoi": [splits.FIRST_CUT]}
    assert summary["samples_per_source"] == {HELD_OUT: {"holdout": 15}, "whoi": {"train": 2, "validation": 8, "test": 10}}

    names = manifest.label_names
    trained = {names[label] for label in manifest.rows("train")["label"].to_list()}
    untrained = {lineage_of(rank) for rank in ranks} - trained
    assert len(untrained) >= 2
    assert untrained <= {names[label] for split in ("validation", "test") for label in manifest.rows(split)["label"].to_list()}

    holdout = manifest.rows("holdout")
    assert holdout["unseen"].to_list() == [names[label] not in trained for label in holdout["label"].to_list()]
    unseen = untrained | {lineage_of(ACANTHARIA)}
    assert Counter(names[label] for label in manifest.rows("holdout_unseen")["label"].to_list()) == dict.fromkeys(unseen, 3)
    assert (summary["unseen_classes"], summary["unseen_samples"]) == (len(unseen), 3 * len(unseen))
    assert summary["in_domain_classes_not_in_training"] == len(untrained)
    table = splits.class_table(manifest)
    assert set(table.filter(pl.col("unseen"))["name"].to_list()) == unseen


def test_the_manifest_records_where_it_comes_from(published, copy):
    summary = splits.build_manifest(copy, MINIATURE).summary
    assert summary["source"] == str(published.root)
    assert summary["revision"] is None
    assert summary["source_rows"] == 156
    assert summary["shards"] == published.shards
    assert summary["config"] == {
        "held_out": [HELD_OUT],
        "seed": 42,
        "test_fraction": 0.2,
        "validation_fraction": 0.2,
        "drop_unlabelled": True,
        "min_class_frequency": 5,
    }
    assert summary["versions"] == {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "datasets": datasets.__version__,
        "numpy": np.__version__,
    }
    assert summary["paper"] == {"unseen_classes": 220, "unseen_samples": 113_089, "holdout_samples": 821_211}
    json.dumps(summary)  # what save_manifest writes


def test_an_assignment_that_is_not_a_partition_is_never_returned(copy, monkeypatch):
    """The guard against a library that no longer cuts as expected: rows lost, repeated or miscounted."""
    split_source = splits.split_source

    def losing_a_row(labels, num_classes, **options):
        train, validation, test = split_source(labels, num_classes, **options)
        return train[:-1], validation, test

    monkeypatch.setattr(splits, "split_source", losing_a_row)
    with pytest.raises(RuntimeError, match=r"131 rows, 131 of them distinct, for 134 plankton images"):
        splits.build_manifest(copy, MINIATURE)

    def repeating_a_row(labels, num_classes, **options):
        train, validation, test = split_source(labels, num_classes, **options)
        return np.concatenate([train[:-1], validation[:1]]), validation, test

    monkeypatch.setattr(splits, "split_source", repeating_a_row)
    with pytest.raises(RuntimeError, match="it is not a partition"):
        splits.build_manifest(copy, MINIATURE)

    def moving_a_row(labels, num_classes, **options):
        train, validation, test = split_source(labels, num_classes, **options)
        return (
            (train, validation, test)
            if len(validation) == 0
            else (np.concatenate([train, validation[:1]]), validation[1:], test)
        )

    monkeypatch.setattr(splits, "split_source", moving_a_row)
    with pytest.raises(RuntimeError, match=r"The split of \['whoi', 'zooscan'\] does not have the sizes the protocol fixes"):
        splits.build_manifest(copy, MINIATURE)


def test_rows_of_an_unknown_split_is_an_error(copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    with pytest.raises(ValueError, match="Unknown split 'val'"):
        manifest.rows("val")
    assert splits.ALL_SPLITS == ("train", "validation", "test", "holdout", "holdout_unseen")
    assert splits.ASSIGNED_SPLITS == ("train", "validation", "test", "holdout")


def test_rows_come_in_the_order_of_the_split_whatever_the_order_of_the_table(copy):
    """The order of a split is the column ``order``, not where the rows happen to be in the table."""
    manifest = splits.build_manifest(copy, MINIATURE)
    shuffled = SplitManifest(table=manifest.table.sample(fraction=1.0, shuffle=True, seed=1), label_names=manifest.label_names)
    assert not shuffled.table.equals(manifest.table)
    assert splits.digest(shuffled) == splits.digest(manifest)
    for split in splits.ALL_SPLITS:
        assert shuffled.rows(split).equals(manifest.rows(split))
    for split in splits.ASSIGNED_SPLITS:
        assert shuffled.rows(split)["order"].to_list() == list(range(MINIATURE_SAMPLES[split]))
    assert shuffled.rows("holdout_unseen")["order"].is_sorted()


# ----------------------------------------------------------------------------------------
# digest, save and load
# ----------------------------------------------------------------------------------------


def test_the_digest_is_the_documented_hash():
    """SHA-256 of the names as JSON, then row, class and order as little-endian int64 by row, then the split codes."""
    names = ["a b", "c", "é"]
    table = pl.DataFrame(
        {
            metadata.ROW_INDEX: [9, 2, 5, 7],
            "dataset": ["x", "y", "x", "x"],
            "label": [0, 2, 1, 2],
            "split": ["train", "holdout", "validation", "test"],
            "order": [0, 3, 1, 2],
            "unseen": [False, True, False, False],
        },
        schema_overrides={metadata.ROW_INDEX: pl.UInt32, "label": pl.Int64, "order": pl.Int64},
    )
    state = hashlib.sha256(json.dumps(names, ensure_ascii=False).encode("utf-8"))
    state.update(struct.pack("<4q", 2, 5, 7, 9))  # the rows, sorted
    state.update(struct.pack("<4q", 2, 1, 2, 0))  # their classes
    state.update(struct.pack("<4q", 3, 1, 2, 0))  # their positions in their split
    state.update(struct.pack("<4b", 3, 1, 2, 0))  # holdout, validation, test, train
    assert splits.digest(SplitManifest(table, names)) == state.hexdigest()
    assert splits.digest(SplitManifest(table.sort("order"), names)) == state.hexdigest()  # the order of the table plays no part
    narrow = table.with_columns(pl.col("label").cast(pl.Int32), pl.col(metadata.ROW_INDEX).cast(pl.Int64))
    assert splits.digest(SplitManifest(narrow, names)) == state.hexdigest()  # nor do the integer types


def test_the_digest_changes_with_any_row_any_class_and_any_name(copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    reference = splits.digest(manifest)
    assert reference == manifest.summary["sha256"]
    assert reference == splits.digest(splits.build_manifest(copy, MINIATURE))  # the same run twice

    def changed(expression) -> str:
        return splits.digest(SplitManifest(manifest.table.with_columns(expression), manifest.label_names))

    row = manifest.rows("train")[metadata.ROW_INDEX][0]
    here = pl.col(metadata.ROW_INDEX) == row
    found = {
        "one row to another split": changed(pl.when(here).then(pl.lit("validation")).otherwise(pl.col("split")).alias("split")),
        "one row to another class": changed(pl.when(here).then(pl.col("label") + 1).otherwise(pl.col("label")).alias("label")),
        "one row to another position": changed(pl.when(here).then(pl.lit(1_000)).otherwise(pl.col("order")).alias("order")),
        "another row of the dataset": changed(
            pl.when(here).then(pl.lit(100_000)).otherwise(pl.col(metadata.ROW_INDEX)).alias(metadata.ROW_INDEX)
        ),
        "one class renamed": splits.digest(SplitManifest(manifest.table, [*manifest.label_names[:-1], "other"])),
        "another seed": splits.digest(splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), seed=43))),
        "one row less": splits.digest(SplitManifest(manifest.table.filter(~here), manifest.label_names)),
    }
    assert len({reference, *found.values()}) == len(found) + 1, found


def test_a_manifest_is_read_back_as_it_was_written(copy, tmp_path):
    manifest = splits.build_manifest(copy, MINIATURE)
    directory = splits.save_manifest(manifest, tmp_path / "manifest")
    assert sorted(path.name for path in directory.iterdir()) == [
        "classes.csv",
        "labels.json",
        "manifest.json",
        "splits.parquet",
    ]

    loaded = splits.load_manifest(directory)
    assert loaded.table.equals(manifest.table)
    assert loaded.table.schema == manifest.table.schema
    assert loaded.label_names == manifest.label_names
    assert loaded.summary == json.loads(json.dumps(manifest.summary))
    assert splits.digest(loaded) == manifest.summary["sha256"]
    assert loaded.in_domain_label_names == IN_DOMAIN_NAMES
    assert json.loads((directory / "labels.json").read_text(encoding="utf-8")) == manifest.label_names
    written = pl.read_csv(directory / "classes.csv")
    assert (written.columns, written.rows()) == (splits.class_table(manifest).columns, splits.class_table(manifest).rows())


def test_the_class_table_counts_the_images_of_a_class_per_split(copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    table = splits.class_table(manifest)
    assert table.columns == ["label", "name", "train", "validation", "test", "holdout", "unseen"]
    assert table["name"].to_list() == manifest.label_names
    assert table["label"].to_list() == list(range(11))
    in_domain = (table["train"] + table["validation"] + table["test"]).to_list()
    #                 animalia, arthropoda, copepoda, calanidae, calanus, siphonophorae, ochrophyta, chaetocerotales, plantae
    assert in_domain == [14, 10 + 4, 23 + 8, 12, 3 + 2, 7, 9 + 3, 6, 5 + 1, 0, 0]
    assert table["holdout"].to_list() == [0, 0, 9, 0, 4, 0, 0, 0, 0, 3, 11]
    assert table["unseen"].to_list() == [False] * 9 + [True, True]
    calanus = table.row(4, named=True)
    assert (calanus["train"], calanus["validation"], calanus["test"]) == (5, 0, 0)  # too small to cut in both its sources
    assert {split: table[split].sum() for split in ("train", "validation", "test", "holdout")} == {
        split: MINIATURE_SAMPLES[split] for split in ("train", "validation", "test", "holdout")
    }


def test_a_directory_that_is_not_a_whole_manifest_is_refused(copy, tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no split manifest"):
        splits.load_manifest(tmp_path)
    manifest = splits.build_manifest(copy, MINIATURE)
    directory = splits.save_manifest(manifest, tmp_path / "manifest")
    (directory / "manifest.json").unlink()  # what a save interrupted before its last file leaves
    with pytest.raises(FileNotFoundError, match=r"is incomplete \(no manifest.json\): writing it was interrupted"):
        splits.load_manifest(directory)


@pytest.mark.parametrize("name", ["splits.parquet", "labels.json", "manifest.json"])
def test_a_file_of_a_manifest_that_was_not_copied_whole_is_named(copy, tmp_path, name):
    directory = splits.save_manifest(splits.build_manifest(copy, MINIATURE), tmp_path / "manifest")
    cut = directory / name
    cut.write_bytes(cut.read_bytes()[:-20])
    with pytest.raises(
        ValueError, match=rf"^{re.escape(str(cut))} is not a whole (JSON|Parquet) file \(.+\): a copy that did not finish"
    ):
        splits.load_manifest(directory)


def test_files_of_two_manifests_in_one_directory_are_refused(copy, tmp_path):
    first = splits.save_manifest(splits.build_manifest(copy, MINIATURE), tmp_path / "first")
    other = splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), seed=43))
    second = splits.save_manifest(other, tmp_path / "second")
    (second / "splits.parquet").replace(first / "splits.parquet")
    with pytest.raises(ValueError, match="do not belong together"):
        splits.load_manifest(first)
    assert splits.load_manifest(first, verify=False).table.equals(other.table)
    # Saving over a directory replaces every file, the summary last.
    splits.save_manifest(other, first)
    assert splits.load_manifest(first).summary["sha256"] == splits.digest(other)


@pytest.mark.parametrize("stopped_at", ["classes.csv", "manifest.json"])
def test_a_save_that_fails_leaves_no_summary_of_the_manifest_it_was_replacing(copy, tmp_path, monkeypatch, stopped_at):
    """``manifest.json`` is what says a directory holds a whole manifest: it goes first and comes back last, or not."""
    directory = splits.save_manifest(splits.build_manifest(copy, MINIATURE), tmp_path / "manifest")
    other = splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), seed=43))
    write_text = Path.write_text

    def failing(_manifest):
        raise OSError("No space left on device")

    def full_disk(self, data, *args, **kwargs):
        write_text(self, data[:30] if self.name.startswith("manifest.json") else data, *args, **kwargs)
        if self.name.startswith("manifest.json"):
            raise OSError("No space left on device")

    if stopped_at == "classes.csv":  # after the table and the class names, before the summary
        monkeypatch.setattr(splits, "class_table", failing)
    else:
        monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space left on device"):
        splits.save_manifest(other, directory)
    assert not (directory / "manifest.json").exists()
    assert pl.read_parquet(directory / "splits.parquet").equals(other.table)
    for verify in (True, False):
        with pytest.raises(FileNotFoundError, match=r"is incomplete \(no manifest\.json\): writing it was interrupted"):
            splits.load_manifest(directory, verify=verify)
    monkeypatch.undo()
    splits.save_manifest(other, directory)
    assert splits.load_manifest(directory).summary["sha256"] == splits.digest(other)


def test_the_stored_digest_is_always_the_tables(copy, tmp_path):
    """A summary that carries the digest of another table is not written as it is."""
    manifest = splits.build_manifest(copy, MINIATURE)
    manifest.summary["sha256"] = "0" * 64
    loaded = splits.load_manifest(splits.save_manifest(manifest, tmp_path / "manifest"))
    assert loaded.summary["sha256"] == splits.digest(manifest) != "0" * 64


# ----------------------------------------------------------------------------------------
# check_reference, describe
# ----------------------------------------------------------------------------------------


def pinned_reference(**changes) -> dict:
    return constants.REFERENCE_SPLIT | changes


def test_a_manifest_with_the_reference_digest_is_the_reference_split(copy, monkeypatch):
    """Whatever it records of its origin: a local copy of the dataset has no revision."""
    manifest = splits.build_manifest(copy, MINIATURE)
    monkeypatch.setattr(
        splits, "REFERENCE_SPLIT", pinned_reference(sha256=splits.digest(manifest), revision="c0ffee" * 6 + "abcd")
    )
    verdict, sentence = splits.check_reference(manifest)
    assert verdict is True
    assert sentence == f"Identical to the reference split of revision c0ffeec0ffee (sha256 {splits.digest(manifest)[:16]}…)."
    # The verdict is about the table, not about what the summary claims.
    manifest.summary["sha256"] = "0" * 64
    assert splits.check_reference(manifest)[0] is True
    changed = SplitManifest(manifest.table.with_columns(pl.col("order") + 1), manifest.label_names, dict(manifest.summary))
    changed.summary["sha256"] = splits.digest(manifest)
    assert splits.check_reference(changed)[0] is not True


def test_other_parameters_than_the_papers_are_not_compared(copy):
    manifest = splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), seed=1, drop_unlabelled=False))
    assert splits.check_reference(manifest) == (
        None,
        "Not compared with the reference split: other parameters than the paper's (held_out, seed, drop_unlabelled).",
    )
    assert splits.check_reference(SplitManifest(manifest.table, manifest.label_names))[0] is None  # no summary at all


def test_other_data_than_the_pinned_revision_is_not_compared(tmp_path):
    manifest = splits.build_manifest(copy_of(tmp_path, paper_like_rows()))
    verdict, sentence = splits.check_reference(manifest)
    assert verdict is None
    assert sentence == (
        "Not compared with the reference split: computed from other data than revision 7fd542ef9fc9 of the dataset "
        "(its plankton images per source and class are not that revision's)."
    )


def test_the_pinned_revision_split_differently_is_an_error(tmp_path, monkeypatch):
    """The paper's parameters, the pinned revision, another assignment: a random stream changed."""
    manifest = splits.build_manifest(copy_of(tmp_path, paper_like_rows()))
    manifest.summary["revision"] = "f" * 40
    monkeypatch.setattr(splits, "REFERENCE_SPLIT", pinned_reference(revision="f" * 40, sha256="a" * 64))
    verdict, sentence = splits.check_reference(manifest)
    assert verdict is False
    assert sentence == (
        f"DIFFERENT from the reference split of revision ffffffffffff (sha256 {splits.digest(manifest)[:16]}… instead of "
        "aaaaaaaaaaaaaaaa…): the row assignment depends on the random streams of numpy and datasets, and the reference "
        f"was computed with {{'numpy': '2.5.5', 'datasets': '5.2.0'}}; this run used {manifest.summary['versions']}."
    )


def manifest_with_the_pinned_composition() -> SplitManifest:
    """One row per plankton image of the pinned revision, with its source and class and nothing drawn."""
    counts = metadata.with_lineage(metadata.bundled_class_counts().filter(pl.col("plankton"))).filter(pl.col("lineage") != "")
    counts = counts.group_by("dataset", "lineage").agg(pl.col("n").sum()).sort("dataset", "lineage")
    names = sorted(set(counts["lineage"].to_list()))
    counts = counts.with_columns(
        pl.col("lineage")
        .replace_strict({name: index for index, name in enumerate(names)}, return_dtype=pl.Int64)
        .alias("label")
    )
    table = (
        counts[np.repeat(np.arange(counts.height), counts["n"].to_numpy())]
        .with_row_index(metadata.ROW_INDEX)
        .with_columns(
            pl.lit("train").alias("split"),
            pl.col(metadata.ROW_INDEX).cast(pl.Int64).alias("order"),
            pl.lit(False).alias("unseen"),
        )
        .select(metadata.ROW_INDEX, "dataset", "label", "split", "order", "unseen")
    )
    paper = {key: list(value) if isinstance(value, tuple) else value for key, value in vars(SplitConfig()).items()}
    return SplitManifest(table, names, {"config": paper, "revision": None, "versions": {"numpy": "0", "datasets": "0"}})


def test_a_local_copy_of_the_pinned_data_is_recognised_by_its_composition():
    """No revision is recorded for a local directory; the images per source and class say what it is."""
    manifest = manifest_with_the_pinned_composition()
    assert manifest.table.height == 3_748_889
    assert splits._has_pinned_composition(manifest) is True
    verdict, sentence = splits.check_reference(manifest)
    assert verdict is False  # the pinned data, the paper's parameters, and not the reference assignment
    assert sentence.startswith("DIFFERENT from the reference split of revision 7fd542ef9fc9")

    one_less = SplitManifest(manifest.table[1:], manifest.label_names, manifest.summary)
    assert splits._has_pinned_composition(one_less) is False
    assert splits.check_reference(one_less)[0] is None
    moved = manifest.table.with_columns(
        pl.when(pl.col(metadata.ROW_INDEX) == 0).then(pl.lit("zzz")).otherwise(pl.col("dataset")).alias("dataset")
    )
    assert splits._has_pinned_composition(SplitManifest(moved, manifest.label_names, manifest.summary)) is False


def test_describe_sets_the_counts_beside_the_papers(copy):
    manifest = splits.build_manifest(copy, MINIATURE)
    assert splits.describe(manifest).splitlines() == [
        "Plankton images: 134 in 11 classes",
        "In-domain (training + validation + test): 107 images, 9 classes",
        "  train                   70 images     9 classes",
        "  validation              18 images     8 classes",
        "  test                    19 images     8 classes",
        "  holdout                 27 images     4 classes",
        "  holdout_unseen          14 images     2 classes",
        "Not split, whole in training (fewer than 5 images of the class in the source, as in the published script): "
        "5 classes of a source, 13 images",
        "Hold-out (Table 7): 27 images; the paper reports 821,211",
        "Unseen classes (Table 3): 2 classes, 14 images; the paper reports 220 and 113,089",
        "Not compared with the reference split: other parameters than the paper's (held_out).",
    ]
    # A manifest without its summary is counted again.
    assert (
        splits.describe(SplitManifest(manifest.table, manifest.label_names)).splitlines()[:9]
        == splits.describe(manifest).splitlines()[:9]
    )
    kept = splits.build_manifest(copy, SplitConfig(held_out=(HELD_OUT,), drop_unlabelled=False))
    assert splits.describe(kept).splitlines()[0] == "Plankton images: 139 in 12 classes (one of them the empty class)"


def test_the_classes_too_small_to_split_are_counted_on_the_rows_and_are_all_in_training(copy):
    """The rule the paper does not state: fewer than five images of a class in a source, and the class is not split."""
    manifest = splits.build_manifest(copy, MINIATURE)
    in_domain = [row for row in manifest.table.iter_rows(named=True) if row["split"] != "holdout"]
    sizes = Counter((row["dataset"], row["label"]) for row in in_domain)
    small = {pair for pair, size in sizes.items() if size < 5}

    found = splits.kept_whole(manifest)

    assert found == {"samples": sum(sizes[pair] for pair in small), "classes_of_a_source": len(small)}
    assert found == splits.expected_sizes(metadata.class_counts(copy), MINIATURE)["kept_whole"]
    assert found == {"samples": 13, "classes_of_a_source": 5}
    assert {row["split"] for row in in_domain if (row["dataset"], row["label"]) in small} == {"train"}
    # A held-out source is never split: its small classes are not counted.
    held = Counter((row["dataset"], row["label"]) for row in manifest.table.iter_rows(named=True) if row["split"] == "holdout")
    assert any(size < 5 for size in held.values())
    # Nothing to say when every class is large enough.
    large = manifest.table.filter(
        pl.struct("dataset", "label").is_in([{"dataset": d, "label": c} for d, c in sizes if (d, c) not in small])
    )
    whole = SplitManifest(large, manifest.label_names)
    assert splits.kept_whole(whole) == {"samples": 0, "classes_of_a_source": 0}
    assert not [line for line in splits.describe(whole).splitlines() if line.startswith("Not split")]


# ----------------------------------------------------------------------------------------
# The published dataset itself, when a metadata copy of it is at hand
# ----------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("PZ_PAPER_METADATA"), reason="set PZ_PAPER_METADATA to a metadata copy of the pinned revision"
)
def test_the_published_dataset_gives_the_reference_split():
    """``pz_paper metadata`` then this test: the split of the paper's experiments, to the row."""
    directory = Path(os.environ["PZ_PAPER_METADATA"])
    info = metadata.read_info(directory)
    assert info.num_rows == 17_404_047
    assert len(info.shards) == 189

    manifest = splits.build_manifest(directory)
    assert splits.digest(manifest) == constants.REFERENCE_SPLIT["sha256"]
    verdict, sentence = splits.check_reference(manifest)
    assert verdict is True, sentence
    summary = manifest.summary
    found = {split: numbers["samples"] for split, numbers in summary["splits"].items()}
    assert found == constants.REFERENCE_SPLIT["samples"]
    by_class = {split: numbers["classes"] for split, numbers in summary["splits"].items()}
    assert by_class == {split: constants.REFERENCE_SPLIT["classes"][split] for split in by_class}
    assert (summary["classes"], summary["in_domain_classes"]) == (597, 381)
    assert summary["in_domain_classes_not_in_training"] == 0
    assert summary["unstratified_cuts"] == {}
    assert summary["samples_per_source"] == splits.expected_sizes(metadata.bundled_class_counts())["samples_per_source"]
    assert metadata.class_counts(directory).equals(metadata.bundled_class_counts())
