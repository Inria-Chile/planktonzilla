"""
(c) Inria

Tests of the per-rank Macro-F1 of the paper (planktonzilla.paper.taxonomic_metrics).

The numbers of Tables 2, 3 and 7 come from one function of notebooks/01. Metrics_paper.ipynb. It
is kept here word for word as the reference of the ``published`` mode; the ``strict`` mode,
which no published code implements, is checked against values worked out by hand and against a
second implementation that counts instead of calling scikit-learn.
"""

from fractions import Fraction

import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from planktonzilla.paper import taxonomic_metrics
from planktonzilla.paper.constants import RANK_NAMES
from planktonzilla.paper.taxonomic_metrics import (
    MODES,
    check_class_names,
    f1_row,
    macro_f1,
    mean_scores,
    per_rank_scores,
    truncation_table,
)

# --------------------------------------------------------------------------------------
# The reference: `evaluate_taxonomic_metrics`, copied verbatim (comments and all, trailing
# spaces aside) from notebooks/01. Metrics_paper.ipynb. Do not tidy it.
# --------------------------------------------------------------------------------------


# fmt: off
def evaluate_taxonomic_metrics(y_true, y_pred, class_names):
    """
    Retorna precision / recall / f1 macro por nivel taxonómico.
    Maneja clases con taxonomías incompletas evaluando la ruta disponible.

    Además calcula 'outside_parent_rate': el porcentaje de errores en un
    nivel que son consecuencia de un error en el nivel taxonómico superior.
    """

    TAXONOMIC_LEVELS = [
        "kingdom", "phylum", "class", "order",
        "family", "genus", "species"
    ]

    results = {}

    for level_idx, level_name in enumerate(TAXONOMIC_LEVELS):
        y_true_bin = []
        y_pred_bin = []

        # n_incorrect = 0
        # n_outside_parent = 0

        for yt, yp in zip(y_true, y_pred):
            true_tokens = class_names[yt].split()
            pred_tokens = class_names[yp].split()

            # Tomamos la taxonomía concatenada HASTA el nivel actual.
            # Si los tokens son más cortos que el nivel, Python maneja
            # el slice [:level_idx + 1] sin arrojar error, trayendo todo lo disponible.
            true_label = " ".join(true_tokens[:level_idx + 1])
            pred_label = " ".join(pred_tokens[:level_idx + 1])

            y_true_bin.append(true_label)
            y_pred_bin.append(pred_label)

        #     # -------- MÉTRICA: outside_parent_rate --------
        #     if pred_label != true_label:
        #         n_incorrect += 1

        #         # Comparamos el "padre" (el string concatenado hasta el nivel anterior)
        #         if level_idx > 0:
        #             true_parent = " ".join(true_tokens[:level_idx])
        #             pred_parent = " ".join(pred_tokens[:level_idx])

        #             if pred_parent != true_parent:
        #                 n_outside_parent += 1

        # # Cálculo de la tasa de error por padre incorrecto
        # outside_parent_rate = (
        #     n_outside_parent / n_incorrect if n_incorrect > 0 else 0.0
        # )

        results[level_name] = {
            "precision": precision_score(
                y_true_bin, y_pred_bin, zero_division=0, average='macro'
            ),
            "recall": recall_score(
                y_true_bin, y_pred_bin, zero_division=0, average='macro'
            ),
            "f1": f1_score(
                y_true_bin, y_pred_bin, zero_division=0, average='macro'
            ),
            # "n_incorrect": n_incorrect,
            # "n_outside_parent": n_outside_parent,
            # "outside_parent_rate": outside_parent_rate,
        }

    return results
# fmt: on


# --------------------------------------------------------------------------------------
# A second implementation, by counting: no scikit-learn, no integer codes.
# --------------------------------------------------------------------------------------


def counted_scores(y_true, y_pred, class_names, *, strict: bool) -> dict:
    """Macro precision, recall and F1 per rank from true/false positive counts of strings."""
    scores = {}
    for rank, rank_name in enumerate(RANK_NAMES):
        pairs = []
        for true_index, predicted_index in zip(y_true, y_pred, strict=True):
            true_parts, predicted_parts = class_names[true_index].split(), class_names[predicted_index].split()
            if strict and len(true_parts) <= rank:
                continue
            pairs.append((" ".join(true_parts[: rank + 1]), " ".join(predicted_parts[: rank + 1])))
        labels = {true for true, _ in pairs} if strict else {label for pair in pairs for label in pair}
        precisions, recalls, f1s = [], [], []
        for label in labels:
            true_positive = sum(true == label and predicted == label for true, predicted in pairs)
            false_positive = sum(true != label and predicted == label for true, predicted in pairs)
            false_negative = sum(true == label and predicted != label for true, predicted in pairs)
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        scores[rank_name] = {
            "precision": float(np.mean(precisions)) if pairs else 0.0,
            "recall": float(np.mean(recalls)) if pairs else 0.0,
            "f1": float(np.mean(f1s)) if pairs else 0.0,
            "support": len(pairs),
        }
    return scores


def random_label_space(seed: int, classes: int = 24) -> list[str]:
    """Distinct lineages of one to seven ranks that share prefixes, as a taxonomy does."""
    rng = np.random.default_rng(seed)
    names: set[str] = set()
    while len(names) < classes:
        depth = int(rng.integers(1, len(RANK_NAMES) + 1))
        names.add(" ".join(f"{RANK_NAMES[rank][:2]}{int(rng.integers(0, 2))}" for rank in range(depth)))
    return sorted(names)


def random_predictions(seed: int, classes: int, samples: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """True classes and predictions that are right about half of the time."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, classes, size=samples)
    y_pred = np.where(rng.random(samples) < 0.5, y_true, rng.integers(0, classes, size=samples))
    return y_true, y_pred


# --------------------------------------------------------------------------------------
# Published mode: the notebook
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_published_mode_is_the_notebook_function(seed):
    names = random_label_space(seed)
    y_true, y_pred = random_predictions(seed + 100, len(names))

    measured = per_rank_scores(y_true, y_pred, names)
    reference = evaluate_taxonomic_metrics(y_true.tolist(), y_pred.tolist(), names)

    assert list(measured) == list(reference) == list(RANK_NAMES)
    for rank in RANK_NAMES:
        for metric in ("precision", "recall", "f1"):
            assert measured[rank][metric] == pytest.approx(reference[rank][metric], abs=1e-12), (rank, metric)
        assert measured[rank]["support"] == len(y_true)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("mode", MODES)
def test_both_modes_agree_with_counting(seed, mode):
    names = random_label_space(seed + 10)
    y_true, y_pred = random_predictions(seed + 200, len(names))

    measured = per_rank_scores(y_true, y_pred, names, mode=mode)
    counted = counted_scores(y_true.tolist(), y_pred.tolist(), names, strict=mode == "strict")

    for rank in RANK_NAMES:
        assert measured[rank]["support"] == counted[rank]["support"], rank
        for metric in ("precision", "recall", "f1"):
            assert measured[rank][metric] == pytest.approx(counted[rank][metric], abs=1e-12), (rank, metric)


def test_the_default_mode_is_the_published_one():
    names = random_label_space(5)
    y_true, y_pred = random_predictions(6, len(names))
    assert per_rank_scores(y_true, y_pred, names) == per_rank_scores(y_true, y_pred, names, mode="published")
    assert MODES == ("published", "strict")


@pytest.mark.parametrize("seed", [0, 1])
def test_published_species_score_is_the_macro_f1_over_the_classes(seed):
    """At the last rank nothing is cut, so the classes themselves are scored."""
    names = random_label_space(seed + 20)
    y_true, y_pred = random_predictions(seed + 300, len(names))
    assert per_rank_scores(y_true, y_pred, names)["species"]["f1"] == pytest.approx(macro_f1(y_true, y_pred), abs=1e-12)


def test_macro_f1_by_hand():
    # Class 0: precision 1, recall 1/2, F1 2/3. Class 1: precision 1/2, recall 1, F1 2/3.
    assert macro_f1([0, 0, 1], [0, 1, 1]) == pytest.approx(2 / 3, abs=1e-12)
    # A class that is predicted and never true counts, with an F1 of zero: (1 + 0) / 2.
    assert macro_f1([0, 0], [0, 1]) == pytest.approx((2 / 3 + 0) / 2, abs=1e-12)


# --------------------------------------------------------------------------------------
# Hand-computed cases
# --------------------------------------------------------------------------------------

LINEAGES = [
    "animalia",
    "animalia arthropoda",
    "animalia arthropoda copepoda",
    "animalia arthropoda copepoda calanoida calanidae calanus",
    "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus",
    "chromista myzozoa dinophyceae",
]
PER_CLASS = 100


def _one_hundred_of_each() -> np.ndarray:
    return np.repeat(np.arange(len(LINEAGES)), PER_CLASS)


def test_a_species_taken_for_its_genus_by_hand():
    """Half of the images of the species are given the class of its genus.

    Published mode. Down to Genus the two classes are cut to the same label, so every rank is
    perfect. At Species, of six labels: the genus class has precision 100/150 and recall 1
    (F1 4/5), the species class precision 1 and recall 1/2 (F1 2/3), the other four are perfect.
    Macro F1 (4 + 4/5 + 2/3) / 6 = 41/45; precision (5 + 2/3) / 6 = 17/18; recall 5.5/6 = 11/12.

    Strict mode. A rank keeps the classes that reach it: 600, 500, 400, 200, 200, 200 and 100
    images. At Species only the species is scored and it is the one taxon of the rank: precision
    1, recall 1/2, F1 2/3. The genus class is not a taxon of that rank, so it adds no class
    (averaged in with an F1 of zero it would give 1/3).
    """
    y_true = _one_hundred_of_each()
    y_pred = y_true.copy()
    y_pred[4 * PER_CLASS : 4 * PER_CLASS + 50] = 3

    published = per_rank_scores(y_true, y_pred, LINEAGES, mode="published")
    for rank in RANK_NAMES[:-1]:
        assert published[rank] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 600}, rank
    assert published["species"]["f1"] == pytest.approx(float(Fraction(41, 45)), abs=1e-12)
    assert published["species"]["precision"] == pytest.approx(float(Fraction(17, 18)), abs=1e-12)
    assert published["species"]["recall"] == pytest.approx(float(Fraction(11, 12)), abs=1e-12)
    assert published["species"]["support"] == 600

    strict = per_rank_scores(y_true, y_pred, LINEAGES, mode="strict")
    assert [strict[rank]["support"] for rank in RANK_NAMES] == [600, 500, 400, 200, 200, 200, 100]
    for rank in RANK_NAMES[:-1]:
        assert (strict[rank]["precision"], strict[rank]["recall"], strict[rank]["f1"]) == (1.0, 1.0, 1.0), rank
    assert strict["species"]["precision"] == pytest.approx(1.0, abs=1e-12)
    assert strict["species"]["recall"] == pytest.approx(0.5, abs=1e-12)
    assert strict["species"]["f1"] == pytest.approx(2 / 3, abs=1e-12)


def test_a_phylum_level_class_taken_for_a_deeper_one_by_hand():
    """Every image labelled to phylum is given the class one rank below it.

    Published mode. Kingdom and Phylum: the two classes are cut to the same label, perfect.
    Class: four labels; the phylum-level one is never predicted (F1 0) and the class-level one,
    which three classes are cut to, takes its 100 images (precision 300/400, recall 1, F1 6/7):
    (1 + 0 + 6/7 + 1) / 4 = 5/7. Order, Family and Genus: five labels; the class that received
    them has precision 1/2, recall 1, F1 2/3: (3 + 0 + 2/3) / 5 = 11/15. Species: six labels,
    (4 + 0 + 2/3) / 6 = 7/9.

    Strict mode. Those images are scored at Kingdom and Phylum only, where they are right, and
    no other image is wrong: 1 at every rank.
    """
    y_true = _one_hundred_of_each()
    y_pred = y_true.copy()
    y_pred[y_true == 1] = 2

    published = f1_row(per_rank_scores(y_true, y_pred, LINEAGES, mode="published"))
    expected = [1, 1, Fraction(5, 7), Fraction(11, 15), Fraction(11, 15), Fraction(11, 15), Fraction(7, 9)]
    assert published == pytest.approx([float(value) for value in expected], abs=1e-12)

    strict = per_rank_scores(y_true, y_pred, LINEAGES, mode="strict")
    assert f1_row(strict) == (1.0,) * 7
    assert [strict[rank]["support"] for rank in RANK_NAMES] == [600, 500, 400, 200, 200, 200, 100]


def test_a_rank_no_sample_reaches():
    """Three classes of at most two ranks, five images.

    true  a b | a b | a c | a c | a          predicted  a b | a c | a c | a c | a b

    Kingdom: every label is cut to «a»: 1 in both modes.
    Phylum, published (5 images, labels «a b», «a c», «a»): «a b» has one true positive, one
    false positive (the last image) and one false negative, F1 1/2; «a c» precision 2/3, recall
    1, F1 4/5; «a» is never predicted, 0. Macro F1 13/30, precision (1/2 + 2/3 + 0) / 3 = 7/18,
    recall (1/2 + 1 + 0) / 3 = 1/2. Nothing is cut below Phylum, so the five deeper ranks repeat it.
    Phylum, strict (4 images, taxa «a b», «a c»): «a b» precision 1, recall 1/2, F1 2/3; «a c»
    precision 2/3, recall 1, F1 4/5. Macro F1 11/15, precision 5/6, recall 3/4.
    Below Phylum, strict: no image has the rank, so there is nothing to score.
    """
    names = ["a b", "a c", "a"]
    y_true, y_pred = [0, 0, 1, 1, 2], [0, 1, 1, 1, 0]

    published = per_rank_scores(y_true, y_pred, names)
    assert published["kingdom"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 5}
    for rank in RANK_NAMES[1:]:
        assert published[rank]["f1"] == pytest.approx(13 / 30, abs=1e-12), rank
        assert published[rank]["precision"] == pytest.approx(7 / 18, abs=1e-12), rank
        assert published[rank]["recall"] == pytest.approx(1 / 2, abs=1e-12), rank
        assert published[rank]["support"] == 5

    strict = per_rank_scores(y_true, y_pred, names, mode="strict")
    assert strict["kingdom"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 5}
    assert strict["phylum"]["f1"] == pytest.approx(11 / 15, abs=1e-12)
    assert strict["phylum"]["precision"] == pytest.approx(5 / 6, abs=1e-12)
    assert strict["phylum"]["recall"] == pytest.approx(3 / 4, abs=1e-12)
    assert strict["phylum"]["support"] == 4
    for rank in RANK_NAMES[2:]:
        assert strict[rank] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}, rank


def test_strict_mode_does_not_count_a_predicted_taxon_that_no_scored_sample_has():
    """Two images of «a b»; one is given «a c», a taxon of the rank that none of them has.

    Strict, Phylum: the one taxon scored is «a b», precision 1, recall 1/2, F1 2/3. Published,
    Phylum: «a c» is a label too, with an F1 of zero: (2/3 + 0) / 2 = 1/3.
    """
    names = ["a b", "a c"]
    assert per_rank_scores([0, 0], [0, 1], names, mode="strict")["phylum"]["f1"] == pytest.approx(2 / 3, abs=1e-12)
    assert per_rank_scores([0, 0], [0, 1], names, mode="published")["phylum"]["f1"] == pytest.approx(1 / 3, abs=1e-12)


def test_the_class_without_any_rank_is_scored_in_published_mode_only():
    """The empty lineage has no rank: its own class when every sample is scored, absent otherwise."""
    names = ["", "a"]
    published = per_rank_scores([0, 1], [0, 1], names)
    strict = per_rank_scores([0, 1], [0, 1], names, mode="strict")
    assert published["kingdom"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
    assert strict["kingdom"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
    assert strict["phylum"]["support"] == 0


def test_no_sample_gives_zeros():
    scores = per_rank_scores([], [], ["a b"])
    assert all(scores[rank] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0} for rank in RANK_NAMES)


# --------------------------------------------------------------------------------------
# The label space
# --------------------------------------------------------------------------------------


def test_truncation_table_tells_equal_prefixes():
    codes, depth = truncation_table(LINEAGES)

    assert depth.tolist() == [1, 2, 3, 6, 7, 3]
    assert codes.shape == (7, 6)
    for rank in range(7):
        for first in range(len(LINEAGES)):
            for second in range(len(LINEAGES)):
                same_prefix = LINEAGES[first].split()[: rank + 1] == LINEAGES[second].split()[: rank + 1]
                assert (codes[rank, first] == codes[rank, second]) == same_prefix, (rank, first, second)


def test_class_names_of_fewer_than_seven_parts_are_accepted():
    check_class_names(["", "animalia", "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus"])


def test_a_class_name_of_more_than_seven_parts_is_refused():
    """A rank value with a space in it shifts every rank after it; eight parts is how it shows."""
    names = [
        "animalia arthropoda",
        "chromista ochrophyta bacillariophyceae incertae sedis fragilariaceae fragilaria crotonensis",
    ]
    with pytest.raises(ValueError, match="more than 7 space-separated parts"):
        check_class_names(names)
    with pytest.raises(ValueError, match="more than 7 space-separated parts"):
        per_rank_scores([0], [0], names)


@pytest.mark.parametrize(("y_true", "y_pred"), [([0, 3], [0, 0]), ([0, 1], [2, 3]), ([0, -1], [0, 0]), ([0, 1], [-1, 0])])
def test_a_class_index_outside_the_label_space_is_refused(y_true, y_pred):
    """Negative indices included: numpy would read them from the end of the list."""
    with pytest.raises(IndexError, match=r"Class indices must be in \[0, 3\)"):
        per_rank_scores(y_true, y_pred, ["a", "a b", "c"])


def test_inputs_are_validated():
    with pytest.raises(ValueError, match="Unknown mode"):
        per_rank_scores([0], [0], ["a"], mode="lenient")
    with pytest.raises(ValueError, match="2 samples and y_pred 1"):
        per_rank_scores([0, 0], [0], ["a"])


# --------------------------------------------------------------------------------------
# Rows and averages
# --------------------------------------------------------------------------------------


def _run(f1: float, support: int) -> dict:
    return {
        rank: {"precision": f1 / 2, "recall": f1 / 4, "f1": f1 + index, "support": support}
        for index, rank in enumerate(RANK_NAMES)
    }


def test_f1_row_follows_the_ranks_from_kingdom_to_species():
    assert f1_row(_run(0.25, 3)) == (0.25, 1.25, 2.25, 3.25, 4.25, 5.25, 6.25)


def test_mean_scores_averages_each_metric_over_the_runs():
    averaged = mean_scores([_run(0.2, 10), _run(0.4, 20)])

    assert list(averaged) == list(RANK_NAMES)
    for index, rank in enumerate(RANK_NAMES):
        assert averaged[rank]["f1"] == pytest.approx(0.3 + index)
        assert averaged[rank]["precision"] == pytest.approx(0.15)
        assert averaged[rank]["recall"] == pytest.approx(0.075)
        assert averaged[rank]["support"] == pytest.approx(15.0)
        # The spread over the runs, as numpy's population standard deviation: |0.4 - 0.2| / 2.
        assert averaged[rank]["f1_std"] == pytest.approx(0.1)


def test_mean_scores_of_one_run_is_that_run():
    averaged = mean_scores([_run(0.5, 7)])
    assert f1_row(averaged) == f1_row(_run(0.5, 7))
    assert all(averaged[rank]["f1_std"] == 0.0 for rank in RANK_NAMES)


def test_mean_scores_needs_a_run():
    with pytest.raises(ValueError, match="No run to average"):
        mean_scores([])


def test_rank_names_are_the_seven_of_the_paper():
    assert taxonomic_metrics.RANK_NAMES == ("kingdom", "phylum", "class", "order", "family", "genus", "species")
