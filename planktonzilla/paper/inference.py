"""
(c) Inria

Predictions and image features of the paper's models (section 3.1).

"For CLIP-based models, zero-shot predictions are obtained via similarity between image and
text embeddings. For supervised models, predictions are obtained via softmax over class
logits."

This is ``clip_preds_and_features`` and ``clf_preds_and_features`` of
notebooks/01. Metrics_paper.ipynb, the code Table 2 comes from, made runnable outside a
notebook:

CLIP models (:func:`clip_embed`)
    Every class name (a lineage, e.g. ``Animalia Arthropoda Copepoda``) is put in the prompt
    ``a photo of a {label}`` and encoded by the text tower; text and image embeddings are
    L2-normalised and an image is given the class of the most similar text. The candidates are
    restricted to the classes that occur in the evaluated set (the notebook's
    ``allowed_indices``): the logits of every other class are set to minus infinity. One pass
    can serve several sets of candidates, which is what the hold-out needs (all its classes for
    Table 7, the unseen ones for Table 3).

Supervised classifiers (:func:`classifier_embed`)
    The prediction is the largest logit, over the whole label space. The feature is the output
    of the visual tower before the classification head, which
    :class:`planktonzilla.clip_model.ClipClassifier` returns as ``hidden_states[0]``.

The image features returned are those the few-shot evaluation and Figure 4 use: the raw output
of the image tower (for a CLIP model, after its projection), not normalised.

Differences from the notebook, none of which changes what is computed:

- Mixed precision is used on a GPU only. The notebook also asked for it on a CPU, where it
  means bfloat16.
- Features are kept as float32. The notebook stored what autocast returned (float16 on a GPU).
- The notebook normalised the image features in place after storing them, which on a CPU
  normalises the stored copy too; here the stored features are never normalised.
"""

from __future__ import annotations

import contextlib
import json
import os
import tokenize
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from planktonzilla.paper.constants import ZERO_SHOT_PROMPT
from planktonzilla.paper.files import not_whole, whole_file
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

BATCH_SIZE = 128  # the notebook's
NUM_WORKERS = 8  # the notebook's
ROW_COLUMN = "row_idx"
# open_clip model names that are a whole identifier by themselves (a Hub repo, a directory).
SCHEMA_PREFIXES = ("hf-hub:", "local-dir:")
# What numpy raises for bytes that are not the file, or the array, that they should be.
UNREADABLE = (EOFError, SyntaxError, ValueError, tokenize.TokenError, zipfile.BadZipFile, zlib.error)


class Archive:
    """The arrays of an open ``.npz`` file: their names in ``files``, each read when it is asked for.

    An array that is not what was written (the file keeps a checksum of each), or that holds Python
    objects, is a ``ValueError`` that names the file and says what numpy said of it.
    """

    def __init__(self, path: str | os.PathLike, data: np.lib.npyio.NpzFile):
        self.files = data.files
        self._path, self._data = path, data

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self._data[name]
        except UNREADABLE as error:
            raise not_whole(self._path, ".npz", error) from error


@contextlib.contextmanager
def open_archive(path: str | os.PathLike) -> Iterator[Archive]:
    """An ``.npz`` file, open for a ``with`` statement. One that is not whole is a ``ValueError`` that names it."""
    with _load(path, np.lib.npyio.NpzFile, ".npz") as data:
        yield Archive(path, data)


def save_array(path: str | os.PathLike, array: np.ndarray) -> None:
    """Write a ``.npy`` file, whole or not at all."""
    with whole_file(path) as partial, open(partial, "wb") as handle:  # opened here: np.save adds .npy to other names
        np.save(handle, array)


def read_array(path: str | os.PathLike, *, mmap_mode: str | None = None) -> np.ndarray:
    """The array of a ``.npy`` file. A file that is not a whole one is a ``ValueError`` that names it."""
    return _load(path, np.ndarray, ".npy", mmap_mode=mmap_mode)


def _load(path: str | os.PathLike, kind: type, suffix: str, **options):
    """``np.load`` of one of the two kinds of file.

    The files are gigabytes that get copied between machines. What numpy raises for one that was
    cut does not say which file it is, and is a ``ValueError`` in some cases only.
    """
    cause = None
    try:
        found = np.load(path, allow_pickle=False, **options)
    except UNREADABLE as error:
        found, cause = None, error
    if not isinstance(found, kind):
        raise not_whole(path, suffix) from cause  # numpy's words are not repeated: it takes a cut file for a pickle
    return found


@dataclass
class Embeddings:
    """What one pass of a model over a split produces.

    Attributes:
        features: Image features, one row per sample, float32.
        labels: True class index per sample.
        predictions: Predicted class index per sample, by name of the candidate set
            (``{}`` when only features were asked for).
        row_idx: Position of each sample in the published dataset, when the split carries it
            (the materialised splits do); ``None`` otherwise.
        info: Free-form provenance (model, split, prompt, candidate sets, ...).
    """

    features: np.ndarray
    labels: np.ndarray
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    row_idx: np.ndarray | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, positions: np.ndarray) -> Embeddings:
        """The samples at ``positions`` (indices or a boolean mask), in that order."""
        positions = np.asarray(positions)
        return Embeddings(
            features=self.features[positions],
            labels=self.labels[positions],
            predictions={name: values[positions] for name, values in self.predictions.items()},
            row_idx=None if self.row_idx is None else self.row_idx[positions],
            info=dict(self.info),
        )

    def save(self, path: str | os.PathLike) -> Path:
        """Write to a ``.npz`` file, whole or not at all."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"features": self.features, "labels": self.labels, "info": np.array(json.dumps(self.info))}
        if self.row_idx is not None:
            arrays[ROW_COLUMN] = self.row_idx
        for name, values in self.predictions.items():
            arrays[f"predictions__{name}"] = values
        with whole_file(path) as partial, open(partial, "wb") as handle:
            np.savez(handle, **arrays)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> Embeddings:
        """Read a file written by :meth:`save`."""
        with open_archive(path) as data:
            predictions = {name.split("__", 1)[1]: data[name] for name in data.files if name.startswith("predictions__")}
            return cls(
                features=data["features"],
                labels=data["labels"],
                predictions=predictions,
                row_idx=data[ROW_COLUMN] if ROW_COLUMN in data.files else None,
                info=json.loads(str(data["info"])) if "info" in data.files else {},
            )


def resolve_device(device: str | None = None) -> str:
    """``device`` if given, else ``cuda`` when there is one, else ``cpu``."""
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_clip(
    source: str,
    *,
    device: str | None = None,
    image_mean: Sequence[float] | None = None,
    image_std: Sequence[float] | None = None,
) -> tuple[Any, Callable, Callable]:
    """Create an ``open_clip`` model with its evaluation transform and tokenizer.

    Args:
        source: An ``open_clip`` model name: ``hf-hub:<org>/<repo>`` for a model on the Hub
            (the paper's models and baselines), ``local-dir:<directory>`` for a folder in the
            Hub layout (``pz_export_clip``), or ``<architecture>@<pretrained tag or checkpoint
            file>``, e.g. ``ViT-B-16@logs/run/checkpoints/epoch_95.pt`` for a checkpoint of
            ``pz_train_clip``. Only a name of the last form is cut at its first ``@``; the
            other two are passed whole, so a directory may have an ``@`` in its path.
        device: Where to put the model.
        image_mean: Normalisation mean of the evaluation transform. ``None`` -> the model's
            own: what its config or tag says, and for a bare checkpoint file the OpenAI
            statistics, which is what the paper's training configs pin. Give the statistics of
            the training run when it used others.
        image_std: The matching standard deviation.

    Returns:
        ``(model, preprocess, tokenizer)``; the model is in evaluation mode.

    Raises:
        ValueError: ``source`` is an architecture name without weights.
        RuntimeError: The weights of ``source`` could not be loaded: a Hub repo whose weights
            file is not in an offline cache, a folder that holds a configuration alone, a
            checkpoint of another architecture.
    """
    import open_clip

    from planktonzilla import open_clip_ext

    if source.startswith(SCHEMA_PREFIXES):
        # open_clip ignores `pretrained` for these names and gives "@" no meaning in them.
        # Cutting one at an "@" would load whatever the shortened name designates.
        name, pretrained = source, ""
    else:
        name, _, pretrained = source.partition("@")
        if not pretrained:
            # open_clip would build the architecture with random weights and say so in a
            # warning only; the scores of such a model would look like any others.
            raise ValueError(
                f"«{source}» names an architecture and no weights: write <architecture>@<pretrained tag or "
                "checkpoint file>, hf-hub:<org>/<repo> or local-dir:<directory>."
            )
    # Every name accepted here stands for trained weights. For a Hub repo or a folder whose
    # weights file is missing (an offline cache that holds the configuration alone, an export
    # that was interrupted) open_clip warns and returns the architecture with random weights;
    # `require_pretrained` makes it an error, for the reason given above.
    options: dict[str, Any] = {"require_pretrained": True}
    if pretrained == "openai":
        # OpenAI's own weights were trained with QuickGELU, which the plain model configs do
        # not have (planktonzilla.clip_model.ClipClassifier does the same). Only the tag asks
        # for it: a checkpoint file is loaded into the architecture named before the "@", as
        # it was trained, even when "openai" is part of its path.
        options["force_quick_gelu"] = True
    if image_mean is not None:
        options["image_mean"] = tuple(image_mean)
    if image_std is not None:
        options["image_std"] = tuple(image_std)
    try:
        model, _, preprocess = open_clip_ext.create_model_and_transforms(name, pretrained or None, **options)
    except RuntimeError as error:
        raise RuntimeError(
            f"«{source}» was not loaded: {str(error).strip()} Nothing is evaluated with a model that has no trained weights. "
            "For a model of the Hub, its weights file has to be in the Hugging Face cache or downloadable "
            "(HF_HUB_OFFLINE=1 forbids the download); for a folder, it has to hold the weights beside the configuration."
        ) from error
    tokenizer = open_clip.get_tokenizer(name)
    model = model.to(resolve_device(device)).eval()
    return model, preprocess, tokenizer


def class_prompts(class_names: Sequence[str], prompt_template: str | None = ZERO_SHOT_PROMPT) -> list[str]:
    """The text given to the text tower for each class (``None`` -> the bare class name)."""
    if not prompt_template:
        return list(class_names)
    return [prompt_template.format(label=name) for name in class_names]


def encode_classes(
    model,
    tokenizer,
    class_names: Sequence[str],
    *,
    prompt_template: str | None = ZERO_SHOT_PROMPT,
    device: str | None = None,
    batch_size: int = 256,
):
    """L2-normalised text embedding of every class, as a float32 tensor on ``device``.

    Encoded in full precision, outside mixed precision, as in the notebook.
    """
    import torch

    device = resolve_device(device)
    prompts = class_prompts(class_names, prompt_template)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            tokens = tokenizer(prompts[start : start + batch_size]).to(device)
            chunks.append(model.encode_text(tokens).float())
    text_features = torch.cat(chunks, dim=0)
    return text_features / text_features.norm(dim=-1, keepdim=True)


def _candidate_classes(num_classes: int, allowed: Sequence[int] | np.ndarray) -> np.ndarray:
    """A candidate set as sorted, distinct class indices, checked against the label space.

    An empty set would leave every logit at minus infinity, whose argmax is class 0, and a
    negative index would be read from the end of the class list: both would give predictions
    that look like any others.
    """
    allowed = np.unique(np.asarray(allowed, dtype=np.int64))
    if allowed.size == 0:
        raise ValueError("An empty candidate set: no class could be predicted.")
    if allowed.min() < 0 or allowed.max() >= num_classes:
        raise ValueError(f"Candidate classes must be in [0, {num_classes}); got {allowed.min()}..{allowed.max()}.")
    return allowed


def candidate_mask(num_classes: int, allowed: Sequence[int] | np.ndarray | None):
    """Additive logit mask: 0 for the allowed classes, minus infinity for the others.

    ``None`` allows every class.
    """
    import torch

    if allowed is None:
        return torch.zeros(num_classes)
    mask = torch.full((num_classes,), float("-inf"))
    mask[torch.from_numpy(_candidate_classes(num_classes, allowed))] = 0.0
    return mask


def _loader(dataset, collate, batch_size: int, num_workers: int, device: str):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=device.startswith("cuda"),
    )


def _progress(iterable, description: str, enabled: bool):
    if not enabled:
        return iterable
    from tqdm.auto import tqdm

    return tqdm(iterable, desc=description, unit="batch")


def _limited(dataset, limit: int | None):
    """The first ``limit`` samples of ``dataset`` (all of them when ``limit`` is ``None``)."""
    if limit is None or limit >= len(dataset):
        return dataset
    if hasattr(dataset, "select"):
        return dataset.select(range(limit))
    from torch.utils.data import Subset

    return Subset(dataset, range(limit))


def _collate(transform: Callable, image_column: str, label_column: str, to_rgb: bool):
    """Batch builder shared by both kinds of model: transformed images, labels, row positions."""
    import torch

    def collate(batch):
        images = [sample[image_column] for sample in batch]
        if to_rgb:
            images = [image.convert("RGB") for image in images]
        out = {
            "pixel_values": torch.stack([transform(image) for image in images]),
            "labels": torch.tensor([int(sample[label_column]) for sample in batch], dtype=torch.long),
        }
        if all(ROW_COLUMN in sample for sample in batch):
            out[ROW_COLUMN] = torch.tensor([int(sample[ROW_COLUMN]) for sample in batch], dtype=torch.long)
        return out

    return collate


def _autocast(device: str, enabled: bool | None):
    import torch

    use = device.startswith("cuda") if enabled is None else enabled
    return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use)


def clip_embed(
    model,
    preprocess: Callable,
    dataset,
    *,
    text_features=None,
    candidates: Mapping[str, Sequence[int] | np.ndarray | None] | None = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    device: str | None = None,
    autocast: bool | None = None,
    limit: int | None = None,
    progress: bool = True,
    image_column: str = "image",
    label_column: str = "label",
) -> Embeddings:
    """Image features of a split and, optionally, its zero-shot predictions.

    Args:
        model: An ``open_clip`` model (anything with ``encode_image``).
        preprocess: Its evaluation transform (PIL image -> tensor).
        dataset: Map-style dataset of dicts with an image and an integer label, and
            optionally ``row_idx``.
        text_features: L2-normalised text embedding of every class (:func:`encode_classes`).
            ``None`` -> features only.
        candidates: Named sets of classes a prediction may be chosen from; one prediction per
            sample is returned for each. ``None`` as a set means every class. Defaults to one
            set, ``all``, of every class. Ignored without ``text_features``.
        batch_size: Images per batch.
        num_workers: Data-loading processes.
        device: Where the model is run.
        autocast: Mixed precision; ``None`` -> on a GPU only.
        limit: Use the first ``limit`` samples only (smoke tests).
        progress: Show a progress bar.
        image_column: Name of the image column.
        label_column: Name of the label column.

    Returns:
        The :class:`Embeddings` of the split, samples in dataset order.
    """
    import torch

    device = resolve_device(device)
    model = model.to(device).eval()
    dataset = _limited(dataset, limit)

    masks: dict[str, Any] = {}
    if text_features is not None:
        text_features = text_features.to(device)
        named = candidates if candidates is not None else {"all": None}
        masks = {name: candidate_mask(text_features.shape[0], allowed).to(device) for name, allowed in named.items()}

    collate = _collate(preprocess, image_column, label_column, to_rgb=False)
    features, labels, rows = [], [], []
    predictions: dict[str, list] = {name: [] for name in masks}
    with torch.no_grad(), _autocast(device, autocast):
        for batch in _progress(_loader(dataset, collate, batch_size, num_workers, device), "CLIP inference", progress):
            image_features = model.encode_image(batch["pixel_values"].to(device))
            features.append(image_features.float().cpu())
            labels.append(batch["labels"])
            if ROW_COLUMN in batch:
                rows.append(batch[ROW_COLUMN])
            if masks:
                normalised = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = 100.0 * normalised @ text_features.T.to(normalised.dtype)
                for name, mask in masks.items():
                    predictions[name].append((logits + mask).argmax(dim=1).cpu())

    return _gather(features, labels, rows, predictions, len(dataset))


def clip_predictions(
    model,
    dataset,
    tokenizer,
    preprocess: Callable,
    class_names: Sequence[str],
    prompt_template: str | None = None,
    allowed_indices: Sequence[int] | np.ndarray | None = None,
    **options,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The notebook's ``clip_preds_and_features``, with its signature and return value.

    Returns:
        ``(labels, predictions, features)``.
    """
    text_features = encode_classes(model, tokenizer, class_names, prompt_template=prompt_template, device=options.get("device"))
    result = clip_embed(model, preprocess, dataset, text_features=text_features, candidates={"all": allowed_indices}, **options)
    return result.labels, result.predictions["all"], result.features


def classifier_embed(
    model,
    transform: Callable,
    dataset,
    *,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    device: str | None = None,
    autocast: bool | None = False,
    limit: int | None = None,
    progress: bool = True,
    image_column: str = "image",
    label_column: str = "label",
) -> Embeddings:
    """Predictions and pre-head features of a supervised classifier over a split.

    Args:
        model: A classifier whose output has ``logits`` and, when called with
            ``output_hidden_states=True``, ``hidden_states`` whose first element is the feature
            fed to the classification head (:class:`planktonzilla.clip_model.ClipClassifier`).
        transform: The evaluation transform of the training run (tensor from an RGB image).
        dataset: See :func:`clip_embed`. Images are converted to RGB first, as in training.
        batch_size: Images per batch.
        num_workers: Data-loading processes.
        device: Where the model is run.
        autocast: Mixed precision; off by default, as in the notebook.
        limit: Use the first ``limit`` samples only (smoke tests).
        progress: Show a progress bar.
        image_column: Name of the image column.
        label_column: Name of the label column.

    Returns:
        The :class:`Embeddings` of the split; ``predictions["all"]`` is the largest logit over
        the whole label space.
    """
    import torch

    device = resolve_device(device)
    model = model.to(device).eval()
    dataset = _limited(dataset, limit)

    collate = _collate(transform, image_column, label_column, to_rgb=True)
    features, labels, rows = [], [], []
    predictions: dict[str, list] = {"all": []}
    with torch.no_grad(), _autocast(device, autocast):
        for batch in _progress(_loader(dataset, collate, batch_size, num_workers, device), "Classifier inference", progress):
            outputs = model(batch["pixel_values"].to(device), output_hidden_states=True)
            if outputs.hidden_states is None:
                raise ValueError(
                    f"{type(model).__name__} returned no hidden_states: the feature before the classification head "
                    "is what Figure 4 and the few-shot evaluation need."
                )
            features.append(outputs.hidden_states[0].float().cpu())
            predictions["all"].append(outputs.logits.softmax(dim=1).argmax(dim=1).cpu())
            labels.append(batch["labels"])
            if ROW_COLUMN in batch:
                rows.append(batch[ROW_COLUMN])

    return _gather(features, labels, rows, predictions, len(dataset))


def _gather(features: list, labels: list, rows: list, predictions: dict[str, list], expected: int) -> Embeddings:
    import torch

    if not features:
        raise ValueError("The split is empty: nothing to embed.")
    result = Embeddings(
        features=torch.cat(features, dim=0).numpy().astype(np.float32, copy=False),
        labels=torch.cat(labels, dim=0).numpy().astype(np.int64, copy=False),
        predictions={
            name: torch.cat(values, dim=0).numpy().astype(np.int64, copy=False) for name, values in predictions.items()
        },
        row_idx=torch.cat(rows, dim=0).numpy().astype(np.int64, copy=False) if len(rows) == len(features) else None,
    )
    if len(result) != expected:
        raise RuntimeError(f"{len(result)} samples came out of a split of {expected}.")
    return result


def mean_feature(
    model,
    preprocess: Callable,
    dataset,
    *,
    classifier: bool = False,
    chunk: int = 50_000,
    **options,
) -> tuple[np.ndarray, int]:
    """Mean image feature of a split, without holding the features of the whole split.

    SimpleShot centres every feature on the mean feature of the training split, the only thing
    it takes from that split; the notebook stored the 1.75M training features to compute it.

    Args:
        model: The model.
        preprocess: Its transform.
        dataset: The (training) split.
        classifier: The model is a supervised classifier (:func:`classifier_embed`) rather than
            a CLIP model.
        chunk: Samples embedded at a time.
        **options: Passed to :func:`clip_embed` / :func:`classifier_embed`.

    Returns:
        The mean feature (float32) and the number of samples it is the mean of.
    """
    limit = options.pop("limit", None)
    total = len(dataset) if limit is None else min(limit, len(dataset))
    embed = classifier_embed if classifier else clip_embed
    running = None
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        part = dataset.select(range(start, stop)) if hasattr(dataset, "select") else _slice(dataset, start, stop)
        features = embed(model, preprocess, part, **options).features
        block = features.sum(axis=0, dtype=np.float64)
        running = block if running is None else running + block
        logger.info(f"Mean feature: {stop:,} of {total:,} samples.")
    if running is None:
        raise ValueError("The split is empty: no mean feature.")
    return (running / total).astype(np.float32), total


def _slice(dataset, start: int, stop: int):
    from torch.utils.data import Subset

    return Subset(dataset, range(start, stop))


def zero_shot_from_features(
    features: np.ndarray,
    text_features: np.ndarray,
    allowed: Sequence[int] | np.ndarray | None = None,
    *,
    chunk: int = 65_536,
) -> np.ndarray:
    """Zero-shot predictions recomputed from stored image features.

    The same rule as :func:`clip_embed` — most similar class text among the candidates — in
    float32 on the CPU, for a candidate set that was not asked for at inference time. A
    prediction can differ from the model pass where two classes are within the rounding of
    half precision.

    Args:
        features: Image features, not normalised.
        text_features: L2-normalised text embedding of every class.
        allowed: The candidate classes (``None`` -> all).
        chunk: Samples per block.

    Returns:
        Predicted class index per sample.
    """
    text = np.asarray(text_features, dtype=np.float32)
    mask = np.zeros(text.shape[0], dtype=np.float32)
    if allowed is not None:
        mask[:] = -np.inf
        mask[_candidate_classes(text.shape[0], allowed)] = 0.0
    predictions = np.empty(len(features), dtype=np.int64)
    for start in range(0, len(features), chunk):
        block = np.asarray(features[start : start + chunk], dtype=np.float32)
        block = block / np.linalg.norm(block, axis=1, keepdims=True)
        predictions[start : start + chunk] = (100.0 * block @ text.T + mask).argmax(axis=1)
    return predictions


def load_state(model, checkpoint: str | os.PathLike) -> None:
    """Load fine-tuned weights into ``model``.

    Args:
        model: A freshly built model of the same architecture.
        checkpoint: A weights file (``.safetensors``, or a ``torch.save`` state dict), or a
            directory holding ``model.safetensors`` / ``pytorch_model.bin`` — a checkpoint
            directory of the Hugging Face ``Trainer``.

    The keys must be the model's own, all of them (``strict``): the ``Trainer`` saves a
    :class:`planktonzilla.clip_model.ClipClassifier` under the names its ``state_dict`` has
    (``model.0.*`` for the visual tower, ``model.1.*`` for the head). The one prefix removed is
    the ``module.`` that ``DataParallel`` adds.
    """
    import torch

    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}: give a weights file, or a directory that holds one.")
    if path.is_dir():
        candidates = [path / "model.safetensors", path / "pytorch_model.bin"]
        found = [candidate for candidate in candidates if candidate.is_file()]
        if not found:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {path}.")
        path = found[0]
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
    # A model saved from DataParallel / DistributedDataParallel has every key under "module.".
    wrapped = bool(state) and all(key.startswith("module.") for key in state)
    if wrapped and not all(key.startswith("module.") for key in model.state_dict()):
        state = {key[len("module.") :]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
