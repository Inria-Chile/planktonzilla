"""
(c) Inria

The few-shot evaluation of the paper: SimpleShot (Wang et al., 2019) on frozen image features.

"All one-shot and five-shot results are reported as the average Macro-F1 score across five
random seeds." The procedure is the one of notebooks/01. Metrics_paper.ipynb
(``apply_simpleshot`` and ``benchmark_simpleshot``), which the published numbers come from:

1. every feature of the evaluated split is centred on the mean feature of the *training* split
   and L2-normalised (SimpleShot's CL2N);
2. for each class of the split, ``k`` of its samples are drawn at random, without replacement,
   as the support set (all of them when the class has fewer than ``k``);
3. the prototype of a class is the mean of its centred, normalised supports;
4. every sample that is not a support is a query, and is given the class of the nearest
   prototype in Euclidean distance;
5. queries are scored with the per-rank Macro-F1 of
   :mod:`planktonzilla.paper.taxonomic_metrics`, and the scores are averaged over the seeds.

Two consequences worth knowing when reading the numbers: the supports come from the evaluated
split itself, so a class with ``k`` samples or fewer has a prototype and no query; and the
training split contributes one vector, its mean, so no label of it is used.

The features are the raw output of the image tower (``encode_image``), not normalised and, for
a CLIP model, after its projection.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np

from planktonzilla.paper.constants import SIMPLESHOT_SEEDS
from planktonzilla.paper.taxonomic_metrics import mean_scores, per_rank_scores


def center_and_normalize(features: np.ndarray, mean_feature: np.ndarray) -> np.ndarray:
    """SimpleShot's CL2N transform: subtract the training mean, then scale each row to unit length."""
    centered = np.asarray(features, dtype=np.float32) - np.asarray(mean_feature, dtype=np.float32)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    centered /= norm + 1e-10  # in place: `centered` is this function's own array, as large as the features
    return centered


def choose_supports(labels: np.ndarray, shots: int, seed: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Draw the support samples of every class.

    One generator seeded with ``seed`` serves all the classes, visited in increasing order of
    their index, each with ``Generator.choice(..., replace=False)``: the same draws as the
    notebook's.

    Returns:
        The classes of the split, sorted, and for each the positions of its supports.
    """
    generator = np.random.default_rng(seed)
    classes = np.unique(labels)
    supports = []
    for class_index in classes:
        members = np.where(labels == class_index)[0]
        supports.append(generator.choice(members, size=min(len(members), shots), replace=False))
    return classes, supports


def simpleshot_episode(
    features: np.ndarray,
    labels: np.ndarray,
    shots: int,
    seed: int,
    *,
    mean_feature: np.ndarray | None = None,
    prepared: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """One SimpleShot run: draw supports, build prototypes, classify the rest.

    Args:
        features: Image features of the evaluated split, one row per sample.
        labels: Class index per sample.
        shots: Supports per class (``k``).
        seed: Seed of the draw.
        mean_feature: Mean feature of the training split. Required unless ``prepared``.
        prepared: ``features`` are already centred and normalised
            (:func:`center_and_normalize`); used to do that once for several runs.

    Returns:
        True and predicted class index of every query, in dataset order.
    """
    from sklearn.neighbors import KNeighborsClassifier

    labels = np.asarray(labels).reshape(-1)
    if len(labels) != len(features):
        raise ValueError(f"{len(features)} feature rows for {len(labels)} labels.")
    if not prepared:
        if mean_feature is None:
            raise ValueError("SimpleShot centres the features on the training mean: give mean_feature.")
        features = center_and_normalize(features, mean_feature)

    classes, supports = choose_supports(labels, shots, seed)
    is_support = np.zeros(len(labels), dtype=bool)
    prototypes = np.empty((len(classes), features.shape[1]), dtype=features.dtype)
    for index, chosen in enumerate(supports):
        is_support[chosen] = True
        prototypes[index] = features[chosen].mean(axis=0)

    queries = ~is_support
    if not queries.any():
        return labels[queries], labels[queries]
    nearest = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    with warnings.catch_warnings():
        # One prototype per class is the point here, not a regression target mistaken for labels.
        warnings.filterwarnings("ignore", message="The number of unique classes", category=UserWarning)
        nearest.fit(prototypes, classes)
    return labels[queries], nearest.predict(features[queries])


def simpleshot_scores(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    mean_feature: np.ndarray,
    *,
    shots: int,
    seeds: Sequence[int] = SIMPLESHOT_SEEDS,
    mode: str = "published",
) -> dict:
    """Per-rank scores of a ``shots``-shot SimpleShot evaluation, averaged over ``seeds``.

    Args:
        features: Image features of the evaluated split.
        labels: Class index per sample.
        class_names: The lineage of each class index.
        mean_feature: Mean feature of the training split.
        shots: Supports per class.
        seeds: One run per seed.
        mode: How samples without the rank are scored (see ``taxonomic_metrics``).

    Returns:
        ``{"scores": averaged per-rank scores, "runs": the per-rank scores of each seed,
        "seeds", "shots", "queries": queries of each run}``.
    """
    prepared = center_and_normalize(features, mean_feature)
    runs, queries = [], []
    for seed in seeds:
        y_true, y_pred = simpleshot_episode(prepared, labels, shots, seed, prepared=True)
        runs.append(per_rank_scores(y_true, y_pred, class_names, mode=mode))
        queries.append(len(y_true))
    return {"scores": mean_scores(runs), "runs": runs, "seeds": list(seeds), "shots": shots, "queries": queries}
