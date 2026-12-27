"""
(c) Inria

Section 3.1 for one model, end to end: its image features over the evaluated splits, then the
scores that Tables 2, 3 and 7 print.

Two steps, so that the second, which needs no GPU, can be repeated:

:func:`embed_model`
    One pass of the model over each split it is evaluated on, written to ``<out>/<model>/``:

    ``train_mean.npy``     mean image feature of the training split (CLIP models), the one
                           thing SimpleShot takes from it;
    ``text_features.npy``  embedding of the prompt of every class (CLIP models);
    ``test.npz``           features, labels and predictions over the in-domain test split;
    ``holdout.npz``        the same over the four held-out sources (CLIP models);
    ``embed.json``         what was run. Written before the first of the files above, so that
                           a run that stopped can only be continued with the settings and the
                           data it started with.

:func:`score_model`
    From those files, precision, recall and Macro-F1 per taxonomic rank, in ``scores.json``:

    ``test``            Table 2. CLIP: zero-shot among the classes of the test split, and one-
                        and five-shot SimpleShot. Classifier: the largest logit ("standard").
    ``holdout``         Table 7 (Appendix C): the same three over every held-out image.
    ``holdout_unseen``  Table 3: over the held-out images whose class has no training image,
                        zero-shot among those classes.

What the paper leaves open is a parameter here, with the published code's choice as default:

``mode``
    ``published`` scores every sample at every rank, as notebooks/01. Metrics_paper.ipynb
    does; ``strict`` leaves a sample out of the ranks its label does not reach, as the text of
    section 3.1 says (:mod:`planktonzilla.paper.taxonomic_metrics`).
``average``
    ``pooled`` computes one score over all the images of a set, as the notebook does;
    ``per_dataset`` computes it per source and averages the sources, which is how the caption of
    Table 3 ("Average taxonomic classification performance (Macro-F1 score) evaluated on unseen
    plankton classes across test datasets") can also be read. Zero-shot candidates are then the
    classes of each source.

Samples are scored in the order the published split has (the manifest's ``order``), whatever
order they were embedded in: the supports SimpleShot draws depend on it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from planktonzilla.paper.constants import (
    MODEL_BY_KEY,
    SIMPLESHOT_SEEDS,
    SIMPLESHOT_SHOTS,
    SPLIT_HOLDOUT,
    SPLIT_HOLDOUT_UNSEEN,
    SPLIT_TEST,
    SPLIT_TRAIN,
    ZERO_SHOT_PROMPT,
    PaperModel,
)
from planktonzilla.paper.experiment_data import (
    DEFAULT_DATA_DIR,
    column_values,
    data_manifest,
    load_split,
    read_summary,
)
from planktonzilla.paper.files import read_json, write_whole
from planktonzilla.paper.inference import (
    BATCH_SIZE,
    NUM_WORKERS,
    Embeddings,
    classifier_embed,
    clip_embed,
    encode_classes,
    load_clip,
    load_state,
    mean_feature,
    open_archive,
    read_array,
    resolve_device,
    save_array,
    zero_shot_from_features,
)
from planktonzilla.paper.metadata import DEFAULT_ROOT, ROW_INDEX
from planktonzilla.paper.simpleshot import simpleshot_scores
from planktonzilla.paper.splits import SplitManifest
from planktonzilla.paper.taxonomic_metrics import MODES, mean_scores, per_rank_scores
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

DEFAULT_EVALUATION_DIR = DEFAULT_ROOT / "evaluation"

TRAIN_MEAN_FILE = "train_mean.npy"
TEXT_FEATURES_FILE = "text_features.npy"
EMBED_FILE = "embed.json"
SCORES_FILE = "scores.json"

AVERAGES = ("pooled", "per_dataset")
SHOT_NAMES = {1: "one_shot", 5: "five_shot"}
# Candidate sets of the zero-shot predictions made during the model pass.
PRESENT = "present"  # the classes that occur in the evaluated split (the notebook's allowed_indices)
UNSEEN = "unseen"  # of the hold-out: its classes without a training image


def model_dir(out_dir: str | os.PathLike, key: str) -> Path:
    """Where the files of one model go."""
    return Path(out_dir) / key


def resolve_model(key: str, *, source: str | None = None, kind: str | None = None) -> PaperModel:
    """The model a key stands for.

    Args:
        key: A key of :data:`planktonzilla.paper.constants.MODELS`, or any name for a model of
            your own (then ``source`` and ``kind`` are required).
        source: Replaces the model's source: another ``open_clip`` name (``hf-hub:...``,
            ``local-dir:...``, ``<architecture>@<checkpoint>``) for a CLIP model, another
            experiment for a classifier. This is how a re-trained model is evaluated in the
            place of a published one.
        kind: ``clip`` or ``classifier``, for a key that is not one of the paper's.
    """
    known = MODEL_BY_KEY.get(key)
    if known is None:
        if not source or kind not in ("clip", "classifier"):
            raise ValueError(
                f"«{key}» is not a model of the paper ({', '.join(MODEL_BY_KEY)}); to evaluate another model "
                "give its source and its kind (clip or classifier)."
            )
        return PaperModel(key, key, "", kind, source, True)
    if kind and kind != known.kind:
        raise ValueError(f"«{key}» is a {known.kind} model, not a {kind}.")
    return (
        known
        if not source
        else PaperModel(known.key, known.label, known.backbone, known.kind, source, known.trained_on_planktonzilla)
    )


def load_classifier(
    experiment: str, checkpoint: str | os.PathLike, class_names: Sequence[str], *, overrides: Sequence[str] = ()
):
    """Rebuild a supervised classifier as ``pz_train experiment=<experiment>`` builds it, and load its weights.

    The model is built by the training code from the training configuration, so that
    architecture, activation and head are those of the run; only then are the fine-tuned
    weights loaded, strictly. (Building it downloads the pretrained weights the run started
    from, as training did; they are then replaced.)

    Args:
        experiment: Member of ``configs/experiment`` the model was trained with.
        checkpoint: The run's output directory, one of its ``checkpoint-N`` directories, or a
            weights file. ``pz_train`` leaves no weights in the output directory itself, only
            in its ``checkpoint-N`` directories; given the output directory, the checkpoint
            the run recorded as its best is read (:func:`best_trainer_checkpoint`).
        class_names: The label space of the data, in order.
        overrides: Further Hydra overrides the run was started with, if they change the model
            or the images it is given (``img_size``, the dataset's transform). The run's
            output directory lists them in ``.hydra/overrides.yaml``.

    Returns:
        ``(model, transform)``: the model with its weights, and the evaluation transform of
        the run (RGB image -> tensor).
    """
    import hydra
    import pyrootutils
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from planktonzilla.train import build_model
    from planktonzilla.utils import resolvers  # noqa: F401  (registers the config resolvers)

    root = pyrootutils.setup_root(search_from=__file__, indicator=[".git", "pyproject.toml"], pythonpath=False, dotenv=False)
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs"), job_name="pz_paper_evaluate"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}", *overrides])

    names = list(class_names)
    model = build_model(cfg, dict(enumerate(names)), {name: index for index, name in enumerate(names)})
    load_state(model, _weights_location(checkpoint))
    transform = hydra.utils.instantiate(cfg.dataset.transform)
    return model, transform


def _weights_location(checkpoint: str | os.PathLike) -> Path:
    """The directory or file to read weights from; a run directory without final weights -> its best checkpoint."""
    path = Path(checkpoint)
    if not path.is_dir() or any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        return path
    best = best_trainer_checkpoint(path)
    if best is None:
        raise FileNotFoundError(
            f"{path} holds neither weights nor a checkpoint-N directory whose trainer_state.json names the best "
            "checkpoint of the run; give one of its checkpoint-N directories, or a weights file."
        )
    return best


def best_trainer_checkpoint(run_dir: str | os.PathLike) -> Path | None:
    """The checkpoint a Hugging Face ``Trainer`` run recorded as its best (highest validation Macro-F1).

    Read from the ``trainer_state.json`` of the run's last checkpoint. The recorded path is
    that of the training machine; only its last component is used.
    """
    run_dir = Path(run_dir)
    states = sorted(run_dir.glob("checkpoint-*/trainer_state.json"), key=lambda path: int(path.parent.name.split("-")[-1]))
    if not states:
        return None
    best = read_json(states[-1]).get("best_model_checkpoint")
    if not best:
        return None
    candidate = run_dir / Path(best).name
    return candidate if candidate.is_dir() else None


def _unseen_classes(manifest: SplitManifest) -> np.ndarray:
    return np.unique(manifest.rows(SPLIT_HOLDOUT_UNSEEN)["label"].to_numpy())


def _outputs(kind: str) -> tuple[str, ...]:
    """The files :func:`embed_model` writes for a model of that kind, and :func:`score_model` reads: all of them."""
    if kind == "clip":
        return (TRAIN_MEAN_FILE, TEXT_FEATURES_FILE, f"{SPLIT_TEST}.npz", f"{SPLIT_HOLDOUT}.npz")
    return (f"{SPLIT_TEST}.npz",)


def embed_model(
    key: str,
    *,
    data_dir: str | os.PathLike = DEFAULT_DATA_DIR,
    out_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR,
    source: str | None = None,
    kind: str | None = None,
    checkpoint: str | os.PathLike | None = None,
    prompt_template: str | None = ZERO_SHOT_PROMPT,
    image_mean: Sequence[float] | None = None,
    image_std: Sequence[float] | None = None,
    overrides: Sequence[str] = (),
    device: str | None = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    limit: int | None = None,
    overwrite: bool = False,
    progress: bool = True,
) -> Path:
    """Run one model over the splits it is evaluated on and store what scoring needs.

    Args:
        key: The model (see :func:`resolve_model`).
        data_dir: The materialised splits (``pz_paper materialize``).
        out_dir: Where results go; one sub-directory per model.
        source: Replaces the model's source (see :func:`resolve_model`).
        kind: ``clip`` or ``classifier``, for a model that is not one of the paper's.
        checkpoint: Weights of a supervised classifier (see :func:`load_classifier`). Required
            for one: the paper's supervised checkpoints are not published.
        prompt_template: The zero-shot prompt; ``{label}`` is the lineage.
        image_mean: Normalisation mean of a CLIP checkpoint trained with other statistics than
            its architecture's default.
        image_std: The matching standard deviation.
        overrides: Hydra overrides the classifier's run was started with.
        device: Where the model is run.
        batch_size: Images per batch.
        num_workers: Data-loading processes.
        limit: Use the first ``limit`` images of each split only. For a smoke test: the scores
            are then not the paper's and are marked partial.
        overwrite: Recompute files that exist. They are deleted first, with the scores that
            were computed from them.
        progress: Show progress bars.

    Returns:
        The model's directory.

    Raises:
        ValueError: The directory holds files computed with other settings or from other data
            (another manifest, or a copy of the splits that has since been completed), or
            files whose settings were not recorded. Files are never mixed: use another
            directory, or ``overwrite``.
        FileNotFoundError: ``data_dir`` holds no materialised splits. Nothing is written then.
    """
    model_info = resolve_model(key, source=source, kind=kind)
    # The summary first: without it the directory is not a materialised one, and its message
    # names the command that writes one. Nothing is created before the data is known to be there.
    summary = read_summary(data_dir)
    manifest = data_manifest(data_dir)
    class_names = manifest.label_names
    target = model_dir(out_dir, model_info.key)
    target.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    options = {"batch_size": batch_size, "num_workers": num_workers, "device": device, "limit": limit, "progress": progress}
    is_clip = model_info.kind == "clip"
    outputs = _outputs(model_info.kind)
    splits_read = (SPLIT_TRAIN, SPLIT_TEST, SPLIT_HOLDOUT) if is_clip else (SPLIT_TEST,)

    record = {
        "model": model_info.key,
        "label": model_info.label,
        "kind": model_info.kind,
        "source": model_info.source,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "prompt_template": prompt_template if model_info.kind == "clip" else None,
        "image_mean": None if image_mean is None else list(image_mean),
        "image_std": None if image_std is None else list(image_std),
        "overrides": list(overrides),
        "limit": limit,
        "data": {key: summary.get(key) for key in ("source", "revision", "manifest_sha256", "complete")}
        | {"written": {split: summary.get("written", {}).get(split) for split in splits_read}},
        "classes": len(class_names),
    }
    previous = None if overwrite else read_json(target / EMBED_FILE, missing_ok=True)
    existing = [name for name in outputs if (target / name).exists()]
    if existing and not overwrite:
        if previous is None:
            raise ValueError(
                f"{target} holds {', '.join(existing)} and no {EMBED_FILE}: what they were computed with is not known; "
                "use another output directory or overwrite=True."
            )
        changed = [name for name in record if name != "data" and previous.get(name) != record[name]]
        # Which images the files were computed from is a setting too: the same directory of
        # splits can first be a part of them (materialize --max-shards) and later all of them.
        # Where the images were copied from is not compared: it does not change them.
        before = previous.get("data", {})
        if any(name in before and before[name] != record["data"][name] for name in ("manifest_sha256", "complete", "written")):
            changed.append("data")
        if changed:
            raise ValueError(
                f"{target} holds results computed with other settings ({', '.join(changed)}); "
                "use another output directory or overwrite=True."
            )
        if previous.get("train_mean_samples") is not None:
            record["train_mean_samples"] = previous["train_mean_samples"]
    if not is_clip and checkpoint is None and (overwrite or not existing):
        raise ValueError(
            f"«{model_info.key}» is a supervised classifier and its checkpoint is not published: train it with "
            f"`pz_train experiment={model_info.source}` and give the run's output directory as the checkpoint."
        )
    if overwrite:
        # Removed now, not replaced one by one: if this run stops half-way, what is left must
        # not be old files under the new record. The scores computed from them go with them.
        for path in [target / name for name in existing] + sorted(target.glob("scores*.json")):
            path.unlink()

    def write_record(finished: bool) -> None:
        content = json.dumps(record | {"finished": finished}, indent=2) + "\n"
        write_whole(target / EMBED_FILE, content)

    def missing(name: str) -> bool:
        return overwrite or not (target / name).exists()

    # Recorded before anything is computed: files left by a run that stopped are then known by
    # their settings, and the next run continues it or refuses, instead of adopting them.
    write_record(finished=False)
    if is_clip:
        needed = [name for name in outputs if missing(name)]
        if needed:
            model, preprocess, tokenizer = load_clip(
                model_info.source, device=device, image_mean=image_mean, image_std=image_std
            )
            text_features = encode_classes(model, tokenizer, class_names, prompt_template=prompt_template, device=device)
            save_array(target / TEXT_FEATURES_FILE, text_features.cpu().numpy())
            if TRAIN_MEAN_FILE in needed:
                mean, count = mean_feature(model, preprocess, load_split(data_dir, SPLIT_TRAIN), **options)
                save_array(target / TRAIN_MEAN_FILE, mean)
                record["train_mean_samples"] = count
                # The longest step by far: its count is recorded now, for a run that stops later.
                write_record(finished=False)
            if f"{SPLIT_TEST}.npz" in needed:
                dataset = load_split(data_dir, SPLIT_TEST)
                candidates = {PRESENT: np.unique(column_values(_first(dataset, limit), "label"))}
                clip_embed(model, preprocess, dataset, text_features=text_features, candidates=candidates, **options).save(
                    target / f"{SPLIT_TEST}.npz"
                )
            if f"{SPLIT_HOLDOUT}.npz" in needed:
                dataset = load_split(data_dir, SPLIT_HOLDOUT)
                labels = column_values(_first(dataset, limit), "label")
                unseen = np.intersect1d(np.unique(labels), _unseen_classes(manifest))
                candidates = {PRESENT: np.unique(labels)} | ({UNSEEN: unseen} if unseen.size else {})
                clip_embed(model, preprocess, dataset, text_features=text_features, candidates=candidates, **options).save(
                    target / f"{SPLIT_HOLDOUT}.npz"
                )
    elif missing(f"{SPLIT_TEST}.npz"):
        # The classifier's outputs are the classes of the in-domain splits, the head of the list.
        model, transform = load_classifier(model_info.source, checkpoint, manifest.in_domain_label_names, overrides=overrides)
        classifier_embed(model, transform, load_split(data_dir, SPLIT_TEST), **options).save(target / f"{SPLIT_TEST}.npz")

    write_record(finished=True)
    return target


def _first(dataset, limit: int | None):
    return dataset if limit is None or limit >= len(dataset) else dataset.select(range(limit))


def in_published_order(embeddings: Embeddings, manifest: SplitManifest, split: str) -> tuple[Embeddings, pl.DataFrame]:
    """Reorder the samples of a split as the published procedure orders them.

    Returns:
        The reordered embeddings, and the manifest rows of those samples (``dataset``,
        ``unseen``, ...), aligned with them.
    """
    if embeddings.row_idx is None:
        raise ValueError("These embeddings do not carry row_idx: they were not computed from a materialised split.")
    rows = manifest.rows(split)
    found = pl.DataFrame({ROW_INDEX: embeddings.row_idx, "_position": np.arange(len(embeddings))}).join(
        rows, on=ROW_INDEX, how="left"
    )
    if found["order"].null_count():
        raise ValueError(
            f"{found['order'].null_count():,} embedded samples are not rows of the «{split}» split of this manifest."
        )
    if not np.array_equal(found["label"].to_numpy(), embeddings.labels[found["_position"].to_numpy()]):
        raise ValueError(f"The labels of the embedded «{split}» samples are not those of the manifest.")
    found = found.sort("order")
    return embeddings.take(found["_position"].to_numpy()), found.drop("_position")


def _groups(rows: pl.DataFrame, average: str) -> list[np.ndarray]:
    """Index sets a score is computed over: everything, or one set per source."""
    if average == "pooled":
        return [np.arange(rows.height)]
    datasets = rows["dataset"].to_numpy()
    return [np.where(datasets == name)[0] for name in sorted(set(datasets.tolist()))]


def _zero_shot(
    embeddings: Embeddings, rows: pl.DataFrame, class_names, text_features, candidate_set: str, mode: str, average: str
):
    """Zero-shot scores of a set of samples."""
    if average == "pooled":
        return per_rank_scores(embeddings.labels, embeddings.predictions[candidate_set], class_names, mode=mode)
    # Per source, the candidates are the classes of that source, so the predictions are
    # recomputed from the stored features.
    runs = []
    for positions in _groups(rows, average):
        labels = embeddings.labels[positions]
        predictions = zero_shot_from_features(embeddings.features[positions], text_features, np.unique(labels))
        runs.append(per_rank_scores(labels, predictions, class_names, mode=mode))
    return _without_spread(mean_scores(runs))


def _standard(embeddings: Embeddings, rows: pl.DataFrame, class_names, mode: str, average: str) -> dict:
    """Scores of a classifier's own predictions (the largest logit)."""
    runs = [
        per_rank_scores(embeddings.labels[positions], embeddings.predictions["all"][positions], class_names, mode=mode)
        for positions in _groups(rows, average)
    ]
    return runs[0] if len(runs) == 1 else _without_spread(mean_scores(runs))


def _few_shot(
    embeddings: Embeddings, rows: pl.DataFrame, class_names, mean, shots: int, seeds, mode: str, average: str
) -> dict:
    if average == "pooled":  # the one group is every sample: indexing with it would copy the features
        return simpleshot_scores(embeddings.features, embeddings.labels, class_names, mean, shots=shots, seeds=seeds, mode=mode)
    results = [
        simpleshot_scores(
            embeddings.features[positions], embeddings.labels[positions], class_names, mean, shots=shots, seeds=seeds, mode=mode
        )
        for positions in _groups(rows, average)
    ]
    if len(results) == 1:
        return results[0]
    return {
        "scores": _without_spread(mean_scores([result["scores"] for result in results])),
        "seeds": list(seeds),
        "shots": shots,
        "queries": [result["queries"] for result in results],
    }


def _without_spread(scores: dict) -> dict:
    """Drop the standard deviation ``mean_scores`` adds: over sources it is not a spread over seeds."""
    return {rank: {name: value for name, value in values.items() if name != "f1_std"} for rank, values in scores.items()}


def _set_summary(embeddings: Embeddings, rows: pl.DataFrame) -> dict:
    return {
        "samples": len(embeddings),
        "classes": len(np.unique(embeddings.labels)),
        "datasets": {name: count for name, count in rows.group_by("dataset").len().sort("dataset").iter_rows()},
    }


def score_model(
    key: str,
    *,
    data_dir: str | os.PathLike = DEFAULT_DATA_DIR,
    out_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR,
    mode: str = "published",
    average: str = "pooled",
    shots: Sequence[int] = SIMPLESHOT_SHOTS,
    seeds: Sequence[int] = SIMPLESHOT_SEEDS,
) -> dict:
    """Compute the scores of one model from the files :func:`embed_model` wrote.

    Args:
        key: The model.
        data_dir: The materialised splits the model was run on.
        out_dir: Where :func:`embed_model` wrote.
        mode: ``published`` or ``strict`` (see the module docstring).
        average: ``pooled`` or ``per_dataset`` (see the module docstring).
        shots: Supports per class of the few-shot settings.
        seeds: Seeds of the few-shot runs, averaged.

    Returns:
        The scores, also written to ``scores.json`` (``scores_<mode>_<average>.json`` for a
        combination other than the default).

    Raises:
        FileNotFoundError: The model has no embeddings in ``out_dir``, or a part of them, of a
            run that did not finish or of a directory that was not copied whole (they are never
            scored: a table would show them as a result), or ``data_dir`` holds no materialised
            splits.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if average not in AVERAGES:
        raise ValueError(f"average must be one of {AVERAGES}; got {average!r}.")
    target = model_dir(out_dir, key)
    record = read_json(target / EMBED_FILE, missing_ok=True)
    if record is None:
        raise FileNotFoundError(f"No embeddings of «{key}» in {target}: run `pz_paper embed --model {key}` first.")
    is_clip = record["kind"] == "clip"
    absent = [name for name in _outputs(record["kind"]) if not (target / name).exists()]
    if record.get("finished") is False or absent:
        raise FileNotFoundError(
            f"The embeddings of «{key}» in {target} are not complete"
            + (f" ({', '.join(absent)} missing)" if absent else "")
            + f": run `pz_paper embed --model {key}` again, with the same options; it continues where it stopped."
        )
    read_summary(data_dir)  # refuses, with the command to run, a directory that holds no materialised splits
    manifest = data_manifest(data_dir)
    class_names = manifest.label_names

    scores: dict = {
        "model": record["model"],
        "label": record["label"],
        "kind": record["kind"],
        "source": record["source"],
        "mode": mode,
        "average": average,
        "seeds": list(seeds),
        "partial": record.get("limit") is not None or not record.get("data", {}).get("complete", True),
        "sets": {},
    }
    text_features = read_array(target / TEXT_FEATURES_FILE) if is_clip else None
    mean = read_array(target / TRAIN_MEAN_FILE) if is_clip else None

    test, test_rows = in_published_order(Embeddings.load(target / f"{SPLIT_TEST}.npz"), manifest, SPLIT_TEST)
    entry = _set_summary(test, test_rows)
    if is_clip:
        entry["zero_shot"] = _zero_shot(test, test_rows, class_names, text_features, PRESENT, mode, average)
        for k in shots:
            entry[SHOT_NAMES.get(k, f"{k}_shot")] = _few_shot(test, test_rows, class_names, mean, k, seeds, mode, average)
    else:
        entry["standard"] = _standard(test, test_rows, class_names, mode, average)
    scores["sets"][SPLIT_TEST] = entry
    del test, test_rows  # not held while the hold-out, which is larger, is scored

    if is_clip:
        holdout, holdout_rows = in_published_order(Embeddings.load(target / f"{SPLIT_HOLDOUT}.npz"), manifest, SPLIT_HOLDOUT)
        parts = {SPLIT_HOLDOUT: (holdout, holdout_rows, PRESENT)}
        unseen = holdout_rows["unseen"].to_numpy()
        if unseen.any() and UNSEEN in holdout.predictions:
            parts[SPLIT_HOLDOUT_UNSEEN] = (holdout.take(unseen), holdout_rows.filter(pl.col("unseen")), UNSEEN)
        for name, (embeddings, rows, candidate_set) in parts.items():
            entry = _set_summary(embeddings, rows)
            entry["zero_shot"] = _zero_shot(embeddings, rows, class_names, text_features, candidate_set, mode, average)
            for k in shots:
                entry[SHOT_NAMES.get(k, f"{k}_shot")] = _few_shot(embeddings, rows, class_names, mean, k, seeds, mode, average)
            scores["sets"][name] = entry

    write_whole(target / scores_file(mode, average), json.dumps(scores, indent=2) + "\n")
    return scores


def scores_file(mode: str = "published", average: str = "pooled") -> str:
    """Name of the scores file of a (mode, average) combination; the default one is ``scores.json``."""
    return SCORES_FILE if (mode, average) == ("published", "pooled") else f"scores_{mode}_{average}.json"


def evaluate_model(key: str, *, mode: str = "published", average: str = "pooled", **options) -> dict:
    """:func:`embed_model` then :func:`score_model`.

    ``options`` are those of :func:`embed_model`.
    """
    embed_model(key, **options)
    return score_model(
        resolve_model(key, source=options.get("source"), kind=options.get("kind")).key,
        data_dir=options.get("data_dir", DEFAULT_DATA_DIR),
        out_dir=options.get("out_dir", DEFAULT_EVALUATION_DIR),
        mode=mode,
        average=average,
    )


# ----------------------------------------------------------------------------------------
# Scores from arrays stored by the paper's notebook
# ----------------------------------------------------------------------------------------

# The arrays the notebook stored hold class indices, and the list those indices point into is
# not in this repository: it is the label space of a model on the Hugging Face Hub that is
# gated (its owners grant access on its page), so who reads the list is theirs to decide. It
# is fetched when it is needed, at a pinned commit (:func:`experiment_class_names`).
CLASS_NAMES_REPO_ID = "project-oceania/timm-eva02-large-m38m-ft-planktonzilla"
CLASS_NAMES_REVISION = "74a7b77cc9f4596ade56be6ab5c6e04fa12f8a1d"
CLASS_NAMES_FILE = "config.json"  # its ``label_names`` are the list
# A file to read the list from instead of the Hub, in any form `read_class_names` accepts.
CLASS_NAMES_ENV = "PZ_PAPER_CLASS_NAMES"

# The files the authors stored for each model, by the names they gave them. Those of the CLIP
# models are read by notebooks/01. Metrics_paper.ipynb, which writes them for the models of a list
# (two as committed); its function for the supervised classifiers is not called there.
# ``predictions`` holds ``y_true`` and the model's predictions on the in-domain test split,
# ``features`` the image features of that split, ``train_features`` those of the training split,
# from which SimpleShot takes its mean. Table 2 uses the few-shot settings for the two baselines
# only.
CACHED_ARRAYS: dict[str, dict[str, str]] = {
    "bioclip": {
        "predictions": "ViT-B-16 BioCLIP_with_promp_test_results.npz",
        "features": "ViT-B-16 BioCLIP_test_results.npz",
        "train_features": "ViT-B-16 BioCLIP_train_features.npy",
    },
    "bioclip2": {
        "predictions": "ViT-L-14 BioCLIP2_with_promp_test_results.npz",
        "features": "ViT-L-14 BioCLIP2_test_results.npz",
        "train_features": "ViT-L-14 BioCLIP2_train_features.npy",
    },
    "pz-vit-b-16-bioclip": {"predictions": "ViT-B-16 BioCLIP-Planktonzilla_with_promp_test_results.npz"},
    "pz-vit-b-16-openai": {"predictions": "ViT-B-16 OpenAI-Planktonzilla_with_promp_test_results.npz"},
    "pz-vit-l-14-bioclip2": {"predictions": "ViT-L-14 BioCLIP2-Planktonzilla_with_promp_test_results.npz"},
    "pz-vit-l-14-laion2b": {"predictions": "ViT-L-14 Laion2b-Planktonzilla_with_promp_test_results.npz"},
    "supervised-vit-b-16": {"predictions": "ViT-B-16-CLF.npz"},
    "supervised-vit-l-14": {"predictions": "ViT-L-14-CLF.npz"},
}
PREDICTION_MEMBERS = ("y_pred", "y_preds")


def read_class_names(path: str | os.PathLike) -> list[str]:
    """Class names from a file, the name of class 0 first.

    Three forms are read:

    - a JSON list of names;
    - a JSON object that holds the list under ``label_names`` or, without that key, under
      ``names``. The ``config.json`` of a classifier on the Hugging Face Hub is such an
      object, so a downloaded copy is read as it is;
    - text with one name per line. Blank lines are ignored, and so is the white space
      around a name.

    A file whose first character is ``[`` or ``{`` is read as JSON, any other as text: no
    lineage begins with a bracket, and a JSON file that was cut short is then reported as
    such instead of being read line by line.

    Raises:
        ValueError: The file is not in one of these forms, holds no name, holds something
            that is not a name (not a string, or an empty one), or holds a name twice (the
            scores of two classes of one name could not be told apart). The message names
            the file and what is wrong in it.
    """
    path = Path(path)
    # utf-8-sig: a byte-order mark, which some editors write, is not part of the first name.
    text = path.read_text(encoding="utf-8-sig")
    forms = "a JSON list, a JSON object with a `label_names` or `names` list, or text with one name per line"
    if text.lstrip()[:1] in ("[", "{"):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} begins like JSON and is not valid JSON ({error}). Class names are {forms}.") from error
        if isinstance(loaded, dict):
            key = next((key for key in ("label_names", "names") if key in loaded), None)
            if key is None:
                raise ValueError(f"{path} is a JSON object without `label_names` or `names`. Class names are {forms}.")
            names = loaded[key]
            if not isinstance(names, list):
                raise ValueError(f"{path}: `{key}` is not a list. Class names are {forms}.")
        else:
            names = loaded
    else:
        names = [line.strip() for line in text.splitlines() if line.strip()]
    if not names:
        raise ValueError(f"{path} holds no class name.")
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: entry {index} is {name!r}; a class name is a non-empty string.")
    first: dict[str, int] = {}
    for index, name in enumerate(names):
        if name in first:
            raise ValueError(f"{path} holds «{name}» twice (entries {first[name]} and {index}): a name is one class.")
        first[name] = index
    return names


def experiment_class_names(path: str | os.PathLike | None = None) -> list[str]:
    """The class names that the arrays stored by the paper's notebook index, in index order.

    They are the label names of a classifier that has the label space of the dataset the
    paper's experiments were run on: 385 lineages, in lower case, the ranks joined by a space.
    The list is not in this repository. It is taken from the first of:

    1. ``path``, when one is given;
    2. the file named by the environment variable ``PZ_PAPER_CLASS_NAMES``, when it is set;
    3. the Hugging Face Hub: ``label_names`` in the ``config.json`` of the model
       :data:`CLASS_NAMES_REPO_ID`, at the commit :data:`CLASS_NAMES_REVISION`. The model is
       gated: its owners grant access on its page, and the request is made with the token
       the Hub's client finds (``HF_TOKEN``, or a saved login). The file stays in the Hub's
       cache, from which later calls are served without a request.

    A file is read by :func:`read_class_names`, in any of its forms. Nothing is asked of the
    network when a file is given.

    Args:
        path: A file holding the names. ``None`` -> the environment variable, then the Hub.

    Raises:
        OSError: No file was given and the list could not be fetched: no token, access not
            granted, no network, or any other failure of the Hub. One message for all of
            them, which names the model and the two ways to give a file instead.
        FileNotFoundError: The environment variable names something that is not a file.
        ValueError: The file is not a list of names (:func:`read_class_names`).
    """
    if path is not None:
        return read_class_names(path)
    named = os.environ.get(CLASS_NAMES_ENV)
    if named:
        if not Path(named).is_file():
            raise FileNotFoundError(f"The environment variable {CLASS_NAMES_ENV} names {named}, which is not a file.")
        logger.info(f"Class names: read from {named} (${CLASS_NAMES_ENV}).")
        return read_class_names(named)
    try:
        # Imported here: this fetch is the one thing in this module that needs the Hub's client.
        from huggingface_hub import hf_hub_download

        config = hf_hub_download(CLASS_NAMES_REPO_ID, CLASS_NAMES_FILE, revision=CLASS_NAMES_REVISION)
    except Exception as error:
        # One message whatever failed: what to do next is the same, and the cause stays attached.
        raise OSError(
            f"The class names of the paper's experiments could not be fetched ({type(error).__name__}). They are the "
            f"label names of the model {CLASS_NAMES_REPO_ID} on the Hugging Face Hub, which is gated: its owners grant "
            f"access on its page, https://huggingface.co/{CLASS_NAMES_REPO_ID}, and the token of an account that has "
            "that access must be in HF_TOKEN or saved with `hf auth login`. Or give the names in a file: with "
            f"--class-names of the pz_paper commands, or with the environment variable {CLASS_NAMES_ENV}."
        ) from error
    logger.info(f"Class names: label_names of {CLASS_NAMES_REPO_ID}@{CLASS_NAMES_REVISION[:12]} (Hugging Face Hub).")
    return read_class_names(config)


def _member(archive: str | os.PathLike, names: Sequence[str]) -> np.ndarray:
    """One array of an ``.npz`` archive, under the first of ``names`` it has."""
    with open_archive(archive) as data:
        for name in names:
            if name in data.files:
                return data[name]
        raise ValueError(f"{archive} has none of {list(names)}; it holds {data.files}.")


def score_arrays(
    key: str,
    predictions: str | os.PathLike,
    *,
    out_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR,
    features: str | os.PathLike | None = None,
    train_mean: str | os.PathLike | None = None,
    train_features: str | os.PathLike | None = None,
    class_names: Sequence[str] | None = None,
    mode: str = "published",
    shots: Sequence[int] = SIMPLESHOT_SHOTS,
    seeds: Sequence[int] = SIMPLESHOT_SEEDS,
    source: str | None = None,
    kind: str | None = None,
) -> dict:
    """Score predictions and features that were computed elsewhere: the notebook's ``.npz`` files.

    The paper's numbers were obtained from arrays the notebook stored (true and predicted class
    of every test image, image features). Given those files this function recomputes the rows
    of Table 2 with the code of this package, which is the one check of the published numbers
    that needs neither the experimental dataset nor a GPU.

    Args:
        key: The model the arrays belong to.
        predictions: An ``.npz`` holding ``y_true`` and ``y_pred`` (or ``y_preds``).
        out_dir: Where the scores go (``<out_dir>/<key>/scores.json``). Use a directory of its
            own: the scores of :func:`score_model` have the same name.
        features: An ``.npz`` holding ``y_true`` and ``features`` of the same images, for the
            one- and five-shot settings. ``None`` -> no few-shot setting.
        train_mean: A ``.npy`` holding the mean feature of the training split.
        train_features: A ``.npy`` holding the features of the training split; their mean is
            taken (the file is memory-mapped). One of the two is needed with ``features``.
        class_names: The lineage of each class index. ``None`` -> the classes of the paper's
            experiments (:func:`experiment_class_names`): read from the file that the
            environment variable ``PZ_PAPER_CLASS_NAMES`` names, else fetched from the
            Hugging Face Hub, which needs access to a gated model.
        mode: ``published`` or ``strict``.
        shots: Supports per class of the few-shot settings.
        seeds: Seeds of the few-shot runs.
        source: See :func:`resolve_model`.
        kind: See :func:`resolve_model`.

    Returns:
        The scores, also written to the model's scores file.

    Raises:
        ValueError: The arrays do not fit each other, the class names or the model.
        OSError: ``class_names`` is ``None`` and the names of the paper's experiments could
            not be obtained (:func:`experiment_class_names`).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if key not in MODEL_BY_KEY and kind is None:
        raise ValueError(
            f"«{key}» is not a model of the paper ({', '.join(MODEL_BY_KEY)}); to score the arrays of another model, say "
            "what it is with its kind (clip or classifier)."
        )
    # For a model that is not one of the paper's, the arrays are all there is to name as its source.
    model_info = resolve_model(key, source=source or (None if key in MODEL_BY_KEY else str(predictions)), kind=kind)
    y_true = np.asarray(_member(predictions, ("y_true",)), dtype=np.int64).reshape(-1)
    y_pred = np.asarray(_member(predictions, PREDICTION_MEMBERS), dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"{predictions}: y_true has {y_true.size:,} samples and the predictions {y_pred.size:,}.")
    if y_true.size == 0:
        raise ValueError(f"{predictions} holds no sample.")
    # After the arrays were read: the default names may be fetched, and arrays that cannot be scored need none.
    names = list(class_names) if class_names is not None else experiment_class_names()
    lowest = min(int(y_true.min()), int(y_pred.min()))
    highest = max(int(y_true.max()), int(y_pred.max()))
    if lowest < 0 or highest >= len(names):
        raise ValueError(
            f"{predictions} has class indices from {lowest} to {highest} and there are {len(names)} class names: "
            "these arrays index another label space; give its names (class_names)."
        )

    is_clip = model_info.kind == "clip"
    entry: dict = {"samples": int(y_true.size), "classes": int(np.unique(y_true).size)}
    entry["zero_shot" if is_clip else "standard"] = per_rank_scores(y_true, y_pred, names, mode=mode)
    record = {"predictions": str(predictions), "classes": len(names)}

    if features is not None:
        if not is_clip:
            raise ValueError("The few-shot settings are those of the CLIP models; a classifier has none.")
        if (train_mean is None) == (train_features is None):
            raise ValueError(
                "The few-shot settings need the mean training feature: give train_mean or train_features (one of them)."
            )
        if train_mean is not None:
            mean = read_array(train_mean)
        else:
            # As the notebook does: numpy's mean of the stored array, in its own precision.
            mean = np.mean(read_array(train_features, mmap_mode="r"), axis=0)
        feature_labels = np.asarray(_member(features, ("y_true",)), dtype=np.int64).reshape(-1)
        vectors = _member(features, ("features",))
        if vectors.shape != (feature_labels.size, np.asarray(mean).size):
            raise ValueError(
                f"{features}: {vectors.shape} features for {feature_labels.size:,} labels "
                f"and a mean of size {np.asarray(mean).size}."
            )
        # The notebook stored y_true in both files, for the same images in the same order.
        # Features of other images would give few-shot rows that are not about this test set.
        if not np.array_equal(feature_labels, y_true):
            raise ValueError(
                f"{features} and {predictions} do not hold the same y_true: not the same images in the same order."
            )
        for k in shots:
            entry[SHOT_NAMES.get(k, f"{k}_shot")] = simpleshot_scores(
                vectors, feature_labels, names, mean, shots=k, seeds=seeds, mode=mode
            )
        record |= {"features": str(features), "train_mean": None if train_mean is None else str(train_mean)}
        record |= {"train_features": None if train_features is None else str(train_features)}

    scores = {
        "model": model_info.key,
        "label": model_info.label,
        "kind": model_info.kind,
        "source": model_info.source,
        "mode": mode,
        "average": "pooled",
        "seeds": list(seeds),
        "partial": False,
        "arrays": record,
        "sets": {SPLIT_TEST: entry},
    }
    target = model_dir(out_dir, model_info.key)
    target.mkdir(parents=True, exist_ok=True)
    write_whole(target / scores_file(mode, "pooled"), json.dumps(scores, indent=2) + "\n")
    return scores


def score_cache(
    cache_dir: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    models: Sequence[str] | None = None,
    mode: str = "published",
    class_names: Sequence[str] | None = None,
) -> dict[str, dict]:
    """Score every model whose stored arrays are in a directory (:data:`CACHED_ARRAYS`).

    Args:
        cache_dir: A directory holding the notebook's files under their names. For the mean
            training feature of a model, ``<name>_train_mean.npy`` is accepted in place of
            ``<name>_train_features.npy``.
        out_dir: Where the scores go.
        models: Keys to score. ``None`` -> every model of the paper whose files are there.
        mode: ``published`` or ``strict``.
        class_names: See :func:`score_arrays`. The default list is obtained once, and only
            when the directory holds the arrays of a model to score.

    Returns:
        ``{key: scores}`` of the models that were scored. A model with no predictions file is
        skipped; a baseline without its feature files gets its zero-shot row only.
    """
    cache_dir = Path(cache_dir)
    names = None if class_names is None else list(class_names)
    scored = {}
    for key in models or CACHED_ARRAYS:
        files = CACHED_ARRAYS.get(key)
        if files is None:
            raise ValueError(f"No stored arrays are known for «{key}»; known: {', '.join(CACHED_ARRAYS)}.")
        predictions = cache_dir / files["predictions"]
        if not predictions.exists():
            logger.warning(f"«{key}»: {predictions.name} is not in {cache_dir}; skipped.")
            continue
        options: dict = {}
        if "features" in files:
            features = cache_dir / files["features"]
            train_features = cache_dir / files["train_features"]
            train_mean = cache_dir / files["train_features"].replace("_train_features.npy", "_train_mean.npy")
            if features.exists() and train_mean.exists():
                options = {"features": features, "train_mean": train_mean}
            elif features.exists() and train_features.exists():
                options = {"features": features, "train_features": train_features}
            else:
                logger.warning(f"«{key}»: the feature files are not in {cache_dir}; zero-shot row only.")
        if names is None:
            names = experiment_class_names()
        scored[key] = score_arrays(key, predictions, out_dir=out_dir, mode=mode, class_names=names, **options)
        logger.info(f"«{key}» scored from {predictions.name}" + (" and its features" if options else "") + ".")
    return scored
