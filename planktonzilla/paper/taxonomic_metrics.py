"""
(c) Inria

The evaluation protocol of section 3.1: Macro-F1 at each taxonomic rank.

"Performance is measured using Macro-F1 at each taxonomic rank. Labels are truncated at each
level (kingdom to species), and samples are evaluated only at ranks for which a valid
annotation is available."

A class is a lineage: its ranks, Kingdom first, joined by a space. At rank *r* the true and the
predicted lineage are both cut after their *r*-th rank and compared, and precision, recall and
F1 are macro-averaged (scikit-learn's ``average="macro"`` with ``zero_division=0``).

The sentence above leaves one thing open — what happens to a sample whose label stops before
rank *r* — and the two readings give different numbers, so both are here:

``published`` (the default)
    What ``evaluate_taxonomic_metrics`` of notebooks/01. Metrics_paper.ipynb does, i.e. what
    the numbers of Table 2 were computed with; the hold-out of Tables 3 and 7, which the
    notebook does not score, is scored the same way here. Cutting a lineage that has fewer than
    *r* ranks leaves it whole, so the sample stays in the evaluation with its full label: an
    image labelled to genus is still scored at the species rank, as right when the prediction
    is its genus and nothing below. The average is over every truncated label that occurs
    among the true or the predicted ones, which is scikit-learn's default.

``strict``
    The sentence read literally: a sample is scored at rank *r* only if its true label reaches
    that rank, and the average is over the taxa of rank *r* those samples have. The predicted
    label is cut the same way, so a prediction that stops short of *r*, or names a taxon none
    of the scored samples has, is an error for the true taxon. It is not a class of its own:
    scikit-learn's default would add one class of F1 zero to the average for every such
    label, so that a handful of predictions could halve the score of a rank.

The two differ at the deep ranks, where most plankton images of the published dataset have no
annotation (6% reach Species, by the class counts shipped in ``planktonzilla/paper/data``):
there the published mode scores the shallower labels as classes of their own, and the strict
mode leaves their samples out. ``pz_paper score`` computes the published mode, or the strict one
with ``--mode strict``; ``pz_paper tables`` prints either.

Lineages are split on white space, as the notebook does. That is exact as long as no rank value
contains a space and no rank is skipped, both true of the published dataset
(:func:`check_class_names` refuses the case it can tell: a lineage of more than seven parts).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from planktonzilla.paper.constants import RANK_NAMES

MODES = ("published", "strict")
METRIC_NAMES = ("precision", "recall", "f1")


def rank_tokens(class_name: str) -> list[str]:
    """The ranks of a lineage, Kingdom first (``[]`` for the empty class)."""
    return class_name.split()


def check_class_names(class_names: Sequence[str]) -> None:
    """Refuse a label space this protocol cannot read: a lineage longer than seven ranks.

    A rank value that contains a space would shift every rank after it, which shows as a
    lineage with more tokens than there are ranks.
    """
    too_long = [name for name in class_names if len(rank_tokens(name)) > len(RANK_NAMES)]
    if too_long:
        raise ValueError(
            f"{len(too_long)} class name(s) have more than {len(RANK_NAMES)} space-separated parts, e.g. "
            f"{too_long[0]!r}: a rank value contains a space, and the rank of each part cannot be told."
        )


def truncation_table(class_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """For every class and rank, the identity of its truncated lineage and its depth.

    Returns:
        ``codes`` of shape (ranks, classes): two classes have the same code at rank *r* exactly
        when their lineages cut after *r* ranks are the same string; and ``depth`` of shape
        (classes,), the number of ranks of each class.
    """
    tokens = [rank_tokens(name) for name in class_names]
    depth = np.array([len(parts) for parts in tokens], dtype=np.int64)
    codes = np.empty((len(RANK_NAMES), len(tokens)), dtype=np.int64)
    for rank in range(len(RANK_NAMES)):
        seen: dict[str, int] = {}
        for index, parts in enumerate(tokens):
            codes[rank, index] = seen.setdefault(" ".join(parts[: rank + 1]), len(seen))
    return codes, depth


def per_rank_scores(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    *,
    mode: str = "published",
) -> dict[str, dict[str, float]]:
    """Macro precision, recall and F1 at each rank.

    Args:
        y_true: True class index per sample.
        y_pred: Predicted class index per sample.
        class_names: The lineage of each class index.
        mode: ``published`` or ``strict`` (see the module docstring).

    Returns:
        ``{rank: {"precision", "recall", "f1", "support"}}`` for the seven ranks, lower-cased
        (``kingdom`` ... ``species``); ``support`` is the number of samples scored at the rank.
        A rank with no sample to score has zeros.

    Raises:
        IndexError: A class index is negative or not smaller than ``len(class_names)``.
    """
    from sklearn.metrics import precision_recall_fscore_support

    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true has {y_true.size} samples and y_pred {y_pred.size}.")
    check_class_names(class_names)
    if y_true.size:
        # Checked here because numpy would read a negative index from the end of the class
        # list, and score the sample as that other class without a word.
        lowest = min(int(y_true.min()), int(y_pred.min()))
        highest = max(int(y_true.max()), int(y_pred.max()))
        if lowest < 0 or highest >= len(class_names):
            raise IndexError(
                f"Class indices must be in [0, {len(class_names)}), the number of class names; got {lowest}..{highest}."
            )
    codes, depth = truncation_table(class_names)

    scores: dict[str, dict[str, float]] = {}
    for rank, name in enumerate(RANK_NAMES):
        if mode == "strict":
            keep = depth[y_true] > rank
            true_codes, pred_codes = codes[rank][y_true[keep]], codes[rank][y_pred[keep]]
            labels = np.unique(true_codes)
        else:
            true_codes, pred_codes = codes[rank][y_true], codes[rank][y_pred]
            labels = None  # scikit-learn's default: the labels of the true and of the predicted
        if true_codes.size == 0:
            scores[name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            continue
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_codes, pred_codes, labels=labels, average="macro", zero_division=0
        )
        scores[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(true_codes.size),
        }
    return scores


def macro_f1(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> float:
    """Macro-F1 over the classes themselves, no truncation (the notebook's "Original F1")."""
    from sklearn.metrics import f1_score

    return float(f1_score(np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1), average="macro", zero_division=0))


def f1_row(scores: dict[str, dict[str, float]]) -> tuple[float, ...]:
    """The seven F1 values of :func:`per_rank_scores`, Kingdom to Species: one row of a table."""
    return tuple(scores[name]["f1"] for name in RANK_NAMES)


def mean_scores(runs: Sequence[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Average the per-rank scores of several runs (the five seeds of a few-shot evaluation).

    Each metric is averaged over the runs, rank by rank, which is how the paper's few-shot
    numbers are obtained; ``support`` is averaged too, and ``f1_std`` gives the spread of the
    F1 over the runs.
    """
    if not runs:
        raise ValueError("No run to average.")
    averaged: dict[str, dict[str, float]] = {}
    for name in RANK_NAMES:
        averaged[name] = {metric: float(np.mean([run[name][metric] for run in runs])) for metric in (*METRIC_NAMES, "support")}
        averaged[name]["f1_std"] = float(np.std([run[name]["f1"] for run in runs]))
    return averaged
