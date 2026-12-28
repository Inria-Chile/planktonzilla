"""
(c) Inria

Tests of the few-shot evaluation of the paper (planktonzilla.paper.simpleshot).

The one- and five-shot rows of Tables 2, 3 and 7 come from ``apply_simpleshot`` of
notebooks/01. Metrics_paper.ipynb, scored with its ``evaluate_taxonomic_metrics`` and averaged
over five seeds. Both functions are kept here word for word as the reference: the package must
draw the same supports from the same random stream, and classify the same queries.
"""

import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier

from planktonzilla.paper.constants import RANK_NAMES, SIMPLESHOT_SEEDS, SIMPLESHOT_SHOTS
from planktonzilla.paper.simpleshot import center_and_normalize, choose_supports, simpleshot_episode, simpleshot_scores
from planktonzilla.paper.taxonomic_metrics import per_rank_scores

# --------------------------------------------------------------------------------------
# The reference: `apply_simpleshot` and `evaluate_taxonomic_metrics`, copied verbatim
# (comments and all, trailing spaces aside) from notebooks/01. Metrics_paper.ipynb. Do not
# tidy them. The one addition is the `noqa` on the variable the notebook computes and never
# reads: removing the line would no longer be the notebook's code.
# --------------------------------------------------------------------------------------


# fmt: off
def apply_simpleshot(train_feats, test_feats, test_labels, k=1, seed=42):
    rng = np.random.default_rng(seed)

    mean_train = np.mean(train_feats, axis=0)

    def preprocess(x):
        x = x - mean_train
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / (norm + 1e-10)

    train_feats_proc = preprocess(train_feats)  # noqa: F841
    test_feats_proc = preprocess(test_feats)

    unique_classes = np.unique(test_labels)
    prototypes, proto_labels = [], []
    mask_prototypes = np.zeros(len(test_labels), dtype=bool)

    for cls in unique_classes:
        cls_indices = np.where(test_labels == cls)[0]
        if len(cls_indices) > 0:
            n_take = min(len(cls_indices), k)
            selected = rng.choice(cls_indices, size=n_take, replace=False)
            mask_prototypes[selected] = True

            proto = np.mean(test_feats_proc[selected], axis=0)
            prototypes.append(proto)
            proto_labels.append(cls)

    X_proto, y_proto = np.array(prototypes), np.array(proto_labels)
    X_query, y_query = test_feats_proc[~mask_prototypes], test_labels[~mask_prototypes]

    knn = KNeighborsClassifier(n_neighbors=1, metric='euclidean', n_jobs=32)
    knn.fit(X_proto, y_proto)
    y_pred = knn.predict(X_query)

    return y_query, y_pred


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
# Data: clustered features, so that the nearest prototype is not a coin toss
# --------------------------------------------------------------------------------------

CLASS_NAMES = [
    "animalia arthropoda copepoda",
    "animalia arthropoda copepoda calanoida",
    "animalia chaetognatha",
    "chromista myzozoa dinophyceae gonyaulacales ceratiaceae tripos fusus",
    "chromista ochrophyta",
    "chromista ochrophyta bacillariophyceae",
    "plantae",
]
# Samples per class: one, three and five samples are the cases at or below one and five shots.
CLASS_SIZES = [40, 1, 3, 25, 5, 12, 6]


def make_split(seed: int, dtype=np.float32, dim: int = 12):
    """Features of a training split and of an evaluated split with shuffled, unbalanced labels."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(len(CLASS_SIZES), dim)) * 2.0
    labels = rng.permutation(np.repeat(np.arange(len(CLASS_SIZES)), CLASS_SIZES))
    features = centres[labels] + rng.normal(size=(len(labels), dim)) + 5.0
    train = rng.normal(size=(64, dim)) + 5.0
    return train.astype(dtype), features.astype(dtype), labels


# --------------------------------------------------------------------------------------
# The same supports, the same queries, the same predictions as the notebook
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("shots", [1, 5])
@pytest.mark.parametrize("seed", SIMPLESHOT_SEEDS)
def test_an_episode_is_the_notebook_function(seed, shots):
    train, features, labels = make_split(seed=11)

    reference_true, reference_predicted = apply_simpleshot(train, features, labels, k=shots, seed=seed)
    y_true, y_pred = simpleshot_episode(features, labels, shots, seed, mean_feature=np.mean(train, axis=0))

    np.testing.assert_array_equal(y_true, reference_true)
    np.testing.assert_array_equal(y_pred, reference_predicted)
    # Not a degenerate comparison: there are queries, and the classifier is neither perfect nor blind.
    assert len(y_true) == len(labels) - sum(min(size, shots) for size in CLASS_SIZES)
    assert 0.3 < float(np.mean(y_true == y_pred)) < 1.0


@pytest.mark.parametrize("shots", [1, 5])
@pytest.mark.parametrize("seed", [0, 7, 25])
def test_supports_are_drawn_from_the_notebook_s_random_stream(seed, shots):
    """One generator for all the classes, visited in increasing order: the draws of the notebook."""
    _, _, labels = make_split(seed=3)

    classes, supports = choose_supports(labels, shots, seed)

    rng = np.random.default_rng(seed)
    assert classes.tolist() == sorted(set(labels.tolist()))
    for class_index, chosen in zip(classes, supports, strict=True):
        members = np.where(labels == class_index)[0]
        expected = rng.choice(members, size=min(len(members), shots), replace=False)
        np.testing.assert_array_equal(chosen, expected)


@pytest.mark.parametrize("shots", [1, 5])
def test_a_class_with_at_most_k_samples_has_a_prototype_and_no_query(shots):
    train, features, labels = make_split(seed=5)

    y_true, y_pred = simpleshot_episode(features, labels, shots, 42, mean_feature=train.mean(axis=0))

    small = {index for index, size in enumerate(CLASS_SIZES) if size <= shots}
    large = {index for index, size in enumerate(CLASS_SIZES) if size > shots}
    assert small, "the fixture must have classes at or below the number of shots"
    assert set(y_true.tolist()) == large
    # Such a class can still be predicted: it has a prototype.
    _, supports = choose_supports(labels, shots, 42)
    assert [len(chosen) for chosen in supports] == [min(size, shots) for size in CLASS_SIZES]
    assert set(y_pred.tolist()) <= set(range(len(CLASS_SIZES)))


def test_queries_keep_the_order_of_the_split():
    train, features, labels = make_split(seed=8)
    _, supports = choose_supports(labels, 5, 7)
    is_support = np.zeros(len(labels), dtype=bool)
    is_support[np.concatenate(supports)] = True

    y_true, _ = simpleshot_episode(features, labels, 5, 7, mean_feature=train.mean(axis=0))

    np.testing.assert_array_equal(y_true, labels[~is_support])


def test_an_episode_is_deterministic_and_depends_on_the_seed():
    train, features, labels = make_split(seed=2)
    mean = train.mean(axis=0)

    first = simpleshot_episode(features, labels, 1, 25, mean_feature=mean)
    again = simpleshot_episode(features, labels, 1, 25, mean_feature=mean)
    other = choose_supports(labels, 1, 100)[1]

    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    # The class of 40 samples: two seeds that drew the same support for it would be a coincidence of 1 in 40.
    assert choose_supports(labels, 1, 25)[1][0].tolist() != other[0].tolist()


def test_every_sample_a_support_leaves_nothing_to_classify():
    features = np.eye(3, dtype=np.float32)
    y_true, y_pred = simpleshot_episode(features, np.array([0, 1, 2]), 1, 0, mean_feature=np.zeros(3))
    assert y_true.size == 0 and y_pred.size == 0


# --------------------------------------------------------------------------------------
# Centring and normalisation
# --------------------------------------------------------------------------------------


def test_centering_leaves_the_features_and_the_mean_as_they_were():
    """The division is made in place, in the array the subtraction made: never in the caller's."""
    rng = np.random.default_rng(3)
    features, mean = rng.normal(size=(20, 6)).astype(np.float32), rng.normal(size=6).astype(np.float32)
    given, given_mean = features.copy(), mean.copy()

    out = center_and_normalize(features, mean)

    np.testing.assert_array_equal(features, given)
    np.testing.assert_array_equal(mean, given_mean)
    assert not np.shares_memory(out, features)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)
    # A row of zeros, which is its own transform, is where a division in place of the input would show.
    zeros = np.zeros((2, 6), dtype=np.float32)
    assert not np.shares_memory(center_and_normalize(zeros, zeros[0]), zeros)


def test_center_and_normalize_by_hand():
    """(3, 4) - (1, 0) = (2, 4), of length sqrt(20); a feature equal to the mean stays at zero."""
    out = center_and_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]), np.array([1.0, 0.0]))

    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[2 / np.sqrt(20), 4 / np.sqrt(20)], [0.0, 0.0]], rtol=1e-6)


def test_the_mean_is_the_one_given_not_the_split_s_own():
    """SimpleShot centres on the training mean; centring on the evaluated split would be another method."""
    train, features, _ = make_split(seed=4)
    centred = center_and_normalize(features, train.mean(axis=0))

    expected = features - train.mean(axis=0)
    expected = expected / np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(centred, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(centred, axis=1), 1.0, rtol=1e-5)
    own = center_and_normalize(features, features.mean(axis=0))
    assert not np.allclose(centred, own, atol=1e-3)


def test_half_precision_features_are_computed_in_single_precision():
    """The notebook stored float16 features; here they are widened first, which is exact."""
    train, features, labels = make_split(seed=6, dtype=np.float16)
    mean = np.mean(train, axis=0)
    assert features.dtype == np.float16 and mean.dtype == np.float16

    centred = center_and_normalize(features, mean)
    assert centred.dtype == np.float32
    np.testing.assert_array_equal(centred, center_and_normalize(features.astype(np.float32), mean.astype(np.float32)))

    half = simpleshot_episode(features, labels, 5, 42, mean_feature=mean)
    single = simpleshot_episode(features.astype(np.float32), labels, 5, 42, mean_feature=mean.astype(np.float32))
    np.testing.assert_array_equal(half[0], single[0])
    np.testing.assert_array_equal(half[1], single[1])


def test_prepared_features_are_not_centred_again():
    train, features, labels = make_split(seed=9)
    mean = train.mean(axis=0)
    prepared = center_and_normalize(features, mean)

    direct = simpleshot_episode(features, labels, 5, 0, mean_feature=mean)
    reused = simpleshot_episode(prepared, labels, 5, 0, prepared=True)

    np.testing.assert_array_equal(direct[0], reused[0])
    np.testing.assert_array_equal(direct[1], reused[1])


def test_inputs_are_validated():
    train, features, labels = make_split(seed=1)
    with pytest.raises(ValueError, match="centres the features on the training mean"):
        simpleshot_episode(features, labels, 1, 0)
    with pytest.raises(ValueError, match="feature rows for"):
        simpleshot_episode(features[:-1], labels, 1, 0, mean_feature=train.mean(axis=0))


# --------------------------------------------------------------------------------------
# Scores averaged over the seeds
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("shots", SIMPLESHOT_SHOTS)
def test_scores_are_the_notebook_s_average_over_the_five_seeds(shots):
    """`benchmark_simpleshot`: for each seed an episode and its per-rank scores, then the mean F1."""
    train, features, labels = make_split(seed=21)

    result = simpleshot_scores(features, labels, CLASS_NAMES, np.mean(train, axis=0), shots=shots)

    per_seed = []
    for seed in (0, 7, 25, 42, 100):
        y_true, y_pred = apply_simpleshot(train, features, labels, k=shots, seed=seed)
        per_seed.append(evaluate_taxonomic_metrics(y_true, y_pred, CLASS_NAMES))
    assert result["seeds"] == [0, 7, 25, 42, 100]
    assert result["shots"] == shots
    assert result["queries"] == [len(labels) - sum(min(size, shots) for size in CLASS_SIZES)] * 5
    for rank in RANK_NAMES:
        values = [run[rank]["f1"] for run in per_seed]
        assert result["scores"][rank]["f1"] == pytest.approx(np.mean(values), abs=1e-12), rank
        assert result["scores"][rank]["f1_std"] == pytest.approx(np.std(values), abs=1e-12), rank
        for metric in ("precision", "recall"):
            expected = np.mean([run[rank][metric] for run in per_seed])
            assert result["scores"][rank][metric] == pytest.approx(expected, abs=1e-12), (rank, metric)
        for run, reference in zip(result["runs"], per_seed, strict=True):
            assert run[rank]["f1"] == pytest.approx(reference[rank]["f1"], abs=1e-12)
    # The seeds do differ, or the average would hide nothing.
    assert len({round(run["species"]["f1"], 12) for run in result["runs"]}) > 1


def test_scores_take_the_seeds_and_the_mode_they_are_given():
    train, features, labels = make_split(seed=13)
    mean = train.mean(axis=0)

    result = simpleshot_scores(features, labels, CLASS_NAMES, mean, shots=1, seeds=(3, 4), mode="strict")

    assert result["seeds"] == [3, 4] and len(result["runs"]) == 2
    for seed, run in zip((3, 4), result["runs"], strict=True):
        y_true, y_pred = simpleshot_episode(features, labels, 1, seed, mean_feature=mean)
        assert run == per_rank_scores(y_true, y_pred, CLASS_NAMES, mode="strict")
    # Strict: the class of one rank has no sample at Phylum, so fewer queries are scored there.
    assert result["runs"][0]["phylum"]["support"] < result["runs"][0]["kingdom"]["support"]


def test_the_seeds_and_shots_of_the_paper():
    assert SIMPLESHOT_SEEDS == (0, 7, 25, 42, 100)
    assert SIMPLESHOT_SHOTS == (1, 5)
