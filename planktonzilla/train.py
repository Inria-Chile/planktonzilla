"""
(c) Inria

Hydra entry point for plankton image-classification training and evaluation.

Composes the full experiment from the ``configs/`` tree, instantiates the dataset wrapper,
model (Hugging Face ``AutoModelForImageClassification`` or the CLIP-based
:class:`~planktonzilla.clip_model.ClipClassifier`), optional PEFT/LoRA adapters, and an
optional imbalance-aware loss, then drives the Hugging Face ``Trainer`` through training,
validation, test evaluation, and optional push-to-hub. ``main`` is the ``pz_train`` console
script; it returns the optimized metric so Hydra hyperparameter sweeps can read it.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_system")

import json
import os
from pathlib import Path

import hydra
import numpy as np
import peft
import torch
from accelerate.utils import patch_environment
from huggingface_hub import DatasetCard, login
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision.transforms import InterpolationMode, v2
from transformers import AutoModelForImageClassification, Trainer, TrainingArguments, ViTImageProcessor, set_seed

from planktonzilla.clip_model import ClipClassifier
from planktonzilla.dataset import DatasetWrapper
from planktonzilla.heads import fold_cosine_head, replace_head_with_cosine
from planktonzilla.resume import (
    MoveScheduleToResumedStep,
    check_adapter,
    check_resume_checkpoint,
    check_scaler_state,
    holds_scaler_state,
    holds_training_state,
    load_checkpoint_weights,
)
from planktonzilla.utils import resolvers as _resolvers  # noqa: F401  -- side-effect: registers strip_yaml_suffix
from planktonzilla.utils.hydra import (
    get_metric_value,
    task_wrapper,
)
from planktonzilla.utils.logger import get_pylogger
from planktonzilla.utils.saved_names import translate_saved_names

log = get_pylogger(__name__)


def validate_environment(cfg: DictConfig | None = None):
    """Check and log important external service environment variables.

    Warns when Hugging Face hub or tracking services are likely unavailable
    and logs presence of common environment variables such as `HF_TOKEN`,
    `WANDB_API_KEY` and `MLFLOW_TRACKING_URI`.

    Per ABSORB-02 / audit Q6: also applies the planktonzilla-specific
    `torch.backends.cuda.matmul.allow_tf32` setting when `cfg.tf32` is True.
    This reproduces the throughput characteristic the vendored
    `open_clip_train.main` had by default; opt-in to preserve strict
    reproducibility with pre-Phase-4 runs. `cfg` is optional for backward
    compat with call sites that don't have a Hydra config in scope.
    """
    if cfg is not None and bool(cfg.get("tf32", False)):
        import torch as _torch  # local import keeps top-level torch state untouched if disabled

        _torch.backends.cuda.matmul.allow_tf32 = True
        log.info("✅ TF32 matmul enabled (cfg.tf32=true; reproduces vendored open_clip_train default).")

    if "HF_HUB_OFFLINE" in os.environ and os.environ["HF_HUB_OFFLINE"] == "1":
        log.warning("⚠️ Environment variable HF_HUB_OFFLINE=1. Hugging Face hub will be offline.")
    else:
        if "HF_TOKEN" in os.environ:
            log.info("✅ HF_TOKEN environment variable is set.")
            try:
                login()
                log.info("✅ Login to Hugging Face hub verified.")
            except ValueError as e:
                log.error(f"🛑 Login to Hugging Face hub failed: {e}.")
            except ImportError:  # If running in a notebook but ipywidgets is not installed.
                log.error("🛑 Running in a notebook but ipywidgets is not installed.")
        else:
            log.warning("⚠️ HF_TOKEN environment variable is not set. Access to private models and datasets will be limited.")

    if "WANDB_MODE" in os.environ and os.environ["WANDB_MODE"] == "offline":
        log.warning("⚠️ Environment variable WANDB_MODE=offline. WandB will be offline. Remember to sync results later on.")
    elif "WANDB_API_KEY" in os.environ:
        log.info("✅ WANDB_API_KEY environment variable is set.")
    else:
        log.warning("⚠️ WANDB_API_KEY environment variable is not set. WandB logging will be disabled.")

    if "MLFLOW_TRACKING_URI" in os.environ:
        log.info("✅ MLFLOW_TRACKING_URI environment variable is set.")
        if "MLFLOW_TRACKING_USERNAME" in os.environ:
            log.info("✅ MLFLOW_TRACKING_USERNAME environment variable is set.")
        if "MLFLOW_TRACKING_PASSWORD" in os.environ:
            log.info("✅ MLFLOW_TRACKING_PASSWORD environment variable is set.")
    else:
        log.warning("⚠️ MLFLOW_TRACKING_URI environment variable is not set, if mlflow is enabled will log to local folder.")


# def compute_metrics(eval_pred):
#     """requires training_args.eval_do_concat_batches = True"""
#     metrics = combine([load("f1"), load("precision"), load("recall")])
#     predictions = np.argmax(eval_pred.predictions, axis=-1)
#     res = metrics.compute(predictions=predictions, references=eval_pred.label_ids, average="macro")
#     acc = load("accuracy").compute(predictions=predictions, references=eval_pred.label_ids)
#     return {**res, **acc}


def build_preprocess_logits_for_metrics(top_k: int = 5):
    """Reduce each eval batch's logits to its top-k class indices before they accumulate.

    `Trainer` concatenates whatever `prediction_step` returns across the whole evaluation
    set before handing it to `compute_metrics`, so without this hook it holds an
    ``(n_eval, n_classes)`` float array in memory — for a million validation images over a
    few thousand plankton classes that is gigabytes, and it grows with the class space
    every time a source is added. Only the ranking is needed downstream, so keeping the
    top-k indices bounds the accumulation at ``(n_eval, k)`` int64.

    This does not change any metric: the top-1 index is the same argmax `compute_metrics`
    used to take itself.
    """

    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return logits.topk(min(top_k, logits.shape[-1]), dim=-1).indices

    return preprocess_logits_for_metrics


def shot_group_recall(labels, predictions, cls_num_list, few_shot_max: int, many_shot_min: int) -> dict:
    """Per-class recall averaged within each long-tail shot group.

    A single macro-F1 cannot distinguish "helped the tail, cost a little head accuracy"
    from noise, which is the comparison every imbalance-learning change in this repo is
    actually trying to make. Classes are bucketed by how many *training* images they have
    — the standard many/medium/few-shot split from the long-tail literature — and each
    bucket reports the mean of its per-class recalls.

    Classes absent from the evaluation split contribute nothing (they have no recall to
    measure), and a bucket with no such classes is omitted rather than reported as 0.0.
    """
    counts = np.asarray(cls_num_list)
    buckets: dict[str, list[float]] = {"many_shot": [], "medium_shot": [], "few_shot": []}

    for class_id in np.unique(labels):
        mask = labels == class_id
        recall = float((predictions[mask] == class_id).mean())
        n_train = int(counts[class_id]) if class_id < len(counts) else 0
        if n_train < few_shot_max:
            buckets["few_shot"].append(recall)
        elif n_train <= many_shot_min:
            buckets["medium_shot"].append(recall)
        else:
            buckets["many_shot"].append(recall)

    metrics = {}
    for name, recalls in buckets.items():
        metrics[f"n_classes_{name}"] = len(recalls)
        if recalls:
            metrics[f"recall_{name}"] = float(np.mean(recalls))
    return metrics


def build_compute_metrics(cls_num_list=None, top_k: int = 5, shot_thresholds: tuple[int, int] = (20, 100)):
    """Build the `Trainer`'s `compute_metrics`, optionally with long-tail shot groups.

    Always reports ``accuracy`` plus macro ``f1`` / ``precision`` / ``recall`` (macro recall
    is balanced accuracy, so it is not reported twice under another name). Adds
    ``top{k}_accuracy`` and, when `cls_num_list` is supplied, the per-shot-group recalls
    from :func:`shot_group_recall`.

    Accepts either the top-k index array produced by
    :func:`build_preprocess_logits_for_metrics` (integer dtype) or raw logits (floating
    dtype), so the metrics stay computable if that hook is ever unwired.

    Note:
        requires training_args.eval_do_concat_batches = True
    """
    few_shot_max, many_shot_min = shot_thresholds

    def compute_metrics(eval_pred):
        predictions = np.asarray(eval_pred.predictions)
        labels = np.asarray(eval_pred.label_ids)

        if np.issubdtype(predictions.dtype, np.floating):
            # Raw logits: rank them here instead. Same result, more memory.
            ranked = np.argsort(-predictions, axis=-1)[:, :top_k]
        else:
            ranked = predictions if predictions.ndim == 2 else predictions[:, None]

        top1 = ranked[:, 0]
        metrics = {
            "accuracy": accuracy_score(labels, top1),
            "f1": f1_score(labels, top1, average="macro", zero_division=0),
            "precision": precision_score(labels, top1, average="macro", zero_division=0),
            "recall": recall_score(labels, top1, average="macro", zero_division=0),
        }

        k = ranked.shape[1]
        if k > 1:
            metrics[f"top{k}_accuracy"] = float((ranked == labels[:, None]).any(axis=1).mean())

        if cls_num_list is not None:
            metrics.update(shot_group_recall(labels, top1, cls_num_list, few_shot_max, many_shot_min))

        return metrics

    return compute_metrics


# Module-level default for callers that just want the metric set with no long-tail groups.
compute_metrics = build_compute_metrics()


def gpu_has_bf16() -> bool:
    """Whether the GPU computes in bf16 itself, as Ampere and newer do.

    `torch.cuda.is_bf16_supported()` counts emulation unless told not to, and so answers True on
    a V100 or a T4 as well: the GPUs that `precision=auto` is there to keep on fp16.
    """
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # a stand-in for that function, in a test, that takes no argument
        return torch.cuda.is_bf16_supported()


def resolve_precision(precision, training_arguments) -> str:
    """Set `bf16` / `fp16` of `training_arguments` from a single `precision` knob, and say what won.

    `training_arguments` is the config a `TrainingArguments` is about to be created from. On one
    that exists already the flags change nothing: see `build_training_arguments`.

    The shipped default was `fp16: true`. Every loss in `planktonzilla.loss` is built from
    `log`, `exp` and `pow` — the operations where fp16's narrow exponent range produces inf
    and NaN — and bf16 keeps fp32's exponent range at the same memory cost, so it is the
    better choice wherever the hardware has it. But bf16 needs Ampere or newer, and this
    project also targets V100/T4 boxes, so flipping the default outright would break them.

    `auto` therefore picks bf16 when the GPU supports it, fp16 when it does not, and fp32
    when there is no GPU at all (mixed precision on CPU buys nothing). An explicit
    `bf16`/`fp16`/`fp32` forces that choice — `precision=fp16` reproduces the old default
    exactly — and `null` leaves whatever `training_arguments` set, for full manual control.

    Returns:
        The resolved mode, or "unchanged" for `null`.
    """
    if precision is None:
        return "unchanged"

    choice = str(precision).lower()
    if choice == "auto":
        if not torch.cuda.is_available():
            choice = "fp32"
        else:
            choice = "bf16" if gpu_has_bf16() else "fp16"

    if choice not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"precision must be one of auto/bf16/fp16/fp32 or null, got {precision!r}")

    training_arguments.bf16 = choice == "bf16"
    training_arguments.fp16 = choice == "fp16"
    return choice


def build_training_arguments(cfg: DictConfig) -> TrainingArguments:
    """Instantiate `cfg.training_arguments` in the precision `cfg.precision` asks for, and log it.

    The precision is settled before the object exists, because afterwards is too late:
    `TrainingArguments.__post_init__` reads `fp16` / `bf16` once, to derive the `mixed_precision`
    that the `Trainer` hands accelerate, and to refuse bf16 on hardware without it. This project
    used to flip the two flags on the finished object. The log then named the resolved mode, and
    the run trained in the one `training_arguments` had set.

    With neither flag set, `__post_init__` takes the mode from `ACCELERATE_MIXED_PRECISION`, which
    `accelerate launch` exports. The variable is hidden from it, so that the configuration alone
    decides, `precision=null` included, and it is reported when it asked for another mode.

    Returns:
        The arguments. Their `mixed_precision` is the mode that was logged, "no" standing for fp32.
    """
    precision = cfg.get("precision")
    training_arguments = cfg.training_arguments.copy()
    with open_dict(training_arguments):  # a config that sets neither flag has no key to assign to
        resolve_precision(precision, training_arguments)

    in_environment = os.environ.get("ACCELERATE_MIXED_PRECISION") or "no"
    with patch_environment(ACCELERATE_MIXED_PRECISION="no"):
        training_args: TrainingArguments = hydra.utils.instantiate(training_arguments, _convert_="all")

    mode = training_args.mixed_precision
    log.info(f"Mixed precision: {'fp32' if mode == 'no' else mode} (precision={'null' if precision is None else precision}).")
    if in_environment not in ("no", mode):
        log.warning(
            f"⚠️ ACCELERATE_MIXED_PRECISION={in_environment} has NO effect: the configuration decides the precision "
            f"of a run, not the environment. Use the `precision` key instead (auto, bf16, fp16 or fp32)."
        )
    return training_args


def warn_if_label_smoothing_is_ignored(cfg, training_args) -> bool:
    """Report that `TrainingArguments.label_smoothing_factor` cannot take effect here.

    `Trainer.compute_loss` reads ``if self.compute_loss_func is not None: ... elif labels is
    not None: <label smoothing>``, so the smoother is skipped outright whenever a custom loss
    is set — and this project always sets one, because `configs/custom_loss/default.yaml`
    selects `CrossEntropyLossHF`. Setting the `TrainingArguments` field would therefore be a
    silent no-op in *every* configuration.

    The working knob is the loss's own: `custom_loss.label_smoothing` on the cross-entropy
    family, or `custom_loss.eps` on ASL/RAL, which already smooth internally.

    Returns:
        True when a warning was emitted, so callers (and tests) can assert on it.
    """
    factor = getattr(training_args, "label_smoothing_factor", 0.0) or 0.0
    if factor > 0 and cfg.get("custom_loss"):
        log.warning(
            f"⚠️ training_arguments.label_smoothing_factor={factor} has NO effect: the HF Trainer skips its "
            f"label smoother whenever compute_loss_func is set, and a custom loss is always configured here. "
            f"Use custom_loss.label_smoothing instead (cross-entropy, LDAM, balanced-meta-softmax, "
            f"max-margin), or custom_loss.eps for the asymmetric losses, which smooth internally."
        )
        return True
    return False


def should_evaluate_test_split(cfg, training_args) -> bool:
    """Whether this run may read the TEST split. Defaults to False.

    The test split used to share `do_eval` with the validation pass, so every run — every
    hyperparameter sweep, every debugging iteration — read it. A split read on every iteration
    is not held out: the number it reports stops being an unbiased estimate of generalisation
    the moment anyone tunes against it.

    So `do_eval` still governs validation, which is what you tune on, and the test split needs
    `eval_test=true` asked for deliberately, once, on a final configuration. `eval_test` lives on
    `cfg` rather than in the `training_arguments` group precisely so it does not read as one of
    Hugging Face's own `do_*` flags — `TrainingArguments` has no such field.

    Returns:
        True only when evaluation is on *and* the test split was explicitly requested.
    """
    return bool(training_args.do_eval) and bool(cfg.get("eval_test", False))


def check_upload(cfg) -> None:
    """Refuse to start a run that is to upload a CLIP classifier, which nobody could open on the Hub.

    The README has users load a model with `AutoModelForImageClassification.from_pretrained`, which builds it from its
    config.json. A `ClipClassifier` is not a model of transformers, and has no config to save. `Trainer` fails on that
    when it writes the model card, so the run would stop at the upload, after the whole training.

    Raises:
        ValueError: if `model_push_to_hub` is true for a model of `model.type: clip`.
    """
    if cfg.get("model_push_to_hub") and cfg.model.get("type") == "clip":
        raise ValueError(
            "model_push_to_hub=true cannot be used with a CLIP classifier (model.type: clip): it has no config.json, so "
            "nobody could open the uploaded model with `from_pretrained`. Use model_push_to_hub=false, which keeps the "
            "checkpoints in the output directory, or train another model: those of model.type: hf can be uploaded."
        )


def check_images_per_step(cfg, training_args) -> int | None:
    """Refuse a launch whose optimizer step would not see the number of images the configuration fixes.

    `per_device_train_batch_size` does not say how many images a step sees. The `Trainer`
    multiplies it by the GPUs one process sees (it wraps the model in `torch.nn.DataParallel`),
    every process of a distributed launch draws a batch of its own, and gradient accumulation
    adds several batches into one step. So the same command trains another recipe on another
    allocation, without a word: a preset written for one GPU sees four times its batch on a
    machine with four, and as many times its batch as `scripts/train.sh` starts processes.

    A configuration that sets `images_per_step` fixes the number. The two presets of the paper
    set it to 64, the batch size of its Table 6. The number of this launch is computed as the
    `Trainer` will compute it, from the properties of `TrainingArguments` it reads::

        train_batch_size x world_size x gradient_accumulation_steps
        train_batch_size = per_device_train_batch_size x max(1, n_gpu)

    `Trainer.__init__` takes `args.train_batch_size`, and `Trainer.get_total_train_batch_size`
    multiplies it by `args.gradient_accumulation_steps` and `args.world_size`. A launch that
    gives another number is refused, with each factor and the per-device batch that fits this
    allocation, or the numbers of devices that can give it when this one cannot.

    What is said here of the `Trainer` was read in transformers 5.27.1, and of accelerate in
    1.16.0. The product was compared with `Trainer.get_total_train_batch_size` on simulated
    allocations (tests/test_paper_supervised_batch.py), and with the total train batch size the
    `Trainer` logs in a `torchrun` of two processes on a CPU.

    Not checked: a configuration without the key (`images_per_step=null` takes it away), and a
    run that does not train (`training_arguments.do_train=false`).

    Counted:

    * the batch of a device, and the steps of gradient accumulation;
    * the devices of one process: `n_gpu`, the CUDA devices a process sees when the launch is
      not distributed, and one in each process of a distributed launch. On a CPU it is zero,
      which counts as one device: the `Trainer` uses `DataParallel` above one GPU only;
    * the processes of the launch: `world_size`, the number accelerate found (`torchrun`,
      `accelerate launch`). On a machine without a GPU, the processes of a `torchrun` are one
      launch for the `Trainer` only with `training_arguments.use_cpu=true`: without it each
      of them trains alone, and is counted alone.

    Refused, because each takes the number out of what can be read before the run:

    * `auto_find_batch_size`: the `Trainer` starts again with a smaller batch each time a step
      runs out of memory, and a run resumed with it takes the batch its checkpoint recorded;
    * `accelerator_config.split_batches`: the processes then share one batch instead of
      drawing one each;
    * `accelerator_config.gradient_accumulation_kwargs` with `num_steps`: the `Trainer` copies
      it over `gradient_accumulation_steps` when it is created, after this check.

    Not covered, the check being of a full step:

    * the last step of an epoch. With `dataloader_drop_last` false, the default, which the
      paper's presets leave, a single process ends an epoch on the images that remain, fewer
      than a batch unless the batch divides the split. Several processes each get a full last
      batch, completed with images from the start of the epoch (`even_batches` of
      `accelerator_config`, true by default; seen with accelerate 1.16.0). With gradient
      accumulation the last step of an epoch can also add fewer batches than the others;
    * a model spread over the GPUs of a process by a device map: the `Trainer` then sets
      `n_gpu` to one when it is created, and this check, which comes before, counts them all.
      `build_model` loads no model that way;
    * tensor, context or sequence parallelism (`parallelism_config`, DeepSpeed's AutoTP), where
      several processes work on one batch and the `Trainer` divides `world_size` by their
      number: this check counts every process. No model of this entry point is split that way.

    Returns:
        The images of an optimizer step when the launch was checked, None when it was not.

    Raises:
        ValueError: the launch gives another number than `images_per_step`, sets one of the
            three options above, or `images_per_step` is not a positive whole number.
    """
    declared = cfg.get("images_per_step")
    if declared is None:
        return None
    if not training_args.do_train:
        log.info("The images per optimizer step are not checked: this run does not train (training_arguments.do_train=false).")
        return None
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise ValueError(f"images_per_step is a positive whole number of images, or null for no check: got {declared!r}.")

    fixed = f"The configuration fixes the images per optimizer step at {declared:,} (images_per_step)"
    unchecked = "images_per_step=null removes the check, and trains another recipe."
    accelerator = training_args.accelerator_config
    if training_args.auto_find_batch_size:
        raise ValueError(
            f"{fixed}, and training_arguments.auto_find_batch_size=true lets the Trainer lower the batch each time "
            f"a step runs out of memory, without stopping: the number is then not known before the run. Use "
            f"training_arguments.auto_find_batch_size=false. {unchecked}"
        )
    if accelerator.split_batches:
        raise ValueError(
            f"{fixed}, and training_arguments.accelerator_config.split_batches=true makes the processes of a launch "
            f"share one batch instead of drawing one each, which this check does not count. Leave it false, and give "
            f"each process its part with training_arguments.per_device_train_batch_size. {unchecked}"
        )
    if "num_steps" in (accelerator.gradient_accumulation_kwargs or {}):
        raise ValueError(
            f"{fixed}, and training_arguments.accelerator_config.gradient_accumulation_kwargs.num_steps replaces "
            f"gradient_accumulation_steps when the Trainer is created, after this check. Give the accumulation as "
            f"training_arguments.gradient_accumulation_steps. {unchecked}"
        )

    per_device = training_args.per_device_train_batch_size
    devices = max(1, training_args.n_gpu)
    processes = training_args.world_size
    accumulation = training_args.gradient_accumulation_steps
    images = training_args.train_batch_size * processes * accumulation
    allocation = f"{devices} device(s) per process x {processes} process(es)"
    factors = f"per_device_train_batch_size {per_device} x {allocation} x gradient_accumulation_steps {accumulation}"
    if images == declared:
        log.info(f"Images per optimizer step: {images:,} ({factors}), as the configuration fixes it (images_per_step).")
        return images

    everywhere = devices * processes
    if accumulation >= 1 and declared % (everywhere * accumulation) == 0:
        fit = (
            f"On {allocation} with gradient_accumulation_steps {accumulation}, use "
            f"training_arguments.per_device_train_batch_size={declared // (everywhere * accumulation)}."
        )
    elif declared % everywhere == 0:
        fit = (
            f"No per-device batch gives it with gradient_accumulation_steps {accumulation} on {allocation}. Without "
            f"accumulation, use training_arguments.per_device_train_batch_size={declared // everywhere} "
            f"training_arguments.gradient_accumulation_steps=1."
        )
    else:
        counts = [str(count) for count in range(1, declared + 1) if declared % count == 0]
        fit = (
            f"No per-device batch gives it on {allocation}: the number of devices over all processes, {everywhere} "
            f"here, has to divide it ({' or '.join(filter(None, (', '.join(counts[:-1]), counts[-1])))} do)."
        )
    raise ValueError(
        f"This launch would train with {images:,} images per optimizer step ({factors}), and the configuration fixes "
        f"it at {declared:,} (images_per_step; the paper's presets declare the batch size of Table 6 there). {fit} "
        f"{unchecked}"
    )


def freeze_backbone_except_head(model) -> list[str]:
    """Freeze every parameter except the classification head's, and say which survived.

    The head is resolved by identity where the model exposes one (`ClipClassifier.head`),
    falling back to the name match that is correct for Hugging Face image-classification
    models, whose head is named `classifier`. The previous name-only version matched
    `"classifier" in name or "head" in name` against *every* model: on `ClipClassifier`'s
    ViT path the head is `nn.Sequential(visual, nn.Linear(...))`, so its parameters are
    named `1.weight` / `1.bias`, nothing matched, and `freeze_backbone=true` froze the
    freshly-initialised head along with the backbone — leaving no trainable parameter at
    all. `freeze_backbone` is set true in five shipped model configs.

    Raises:
        ValueError: if the selection leaves nothing trainable, which is never a usable
            training run and is exactly how the previous defect stayed silent.

    Returns:
        The names of the parameters left trainable.
    """
    head = getattr(model, "head", None)
    if isinstance(head, torch.nn.Module):
        keep = {id(param) for param in head.parameters()}
        selected = [name for name, param in model.named_parameters() if id(param) in keep]
    else:
        selected = [name for name, _ in model.named_parameters() if "classifier" in name or "head" in name]

    # Checked before anything is mutated, so a caller that handles the error is not left
    # holding a fully-frozen model.
    if not selected:
        raise ValueError(
            f"freeze_backbone=true left no trainable parameters on {type(model).__name__}: no "
            f"classification head could be identified. Expose a `head` module on the model, or "
            f"name the head's parameters so they contain 'classifier' or 'head'."
        )

    selected_set = set(selected)
    for name, param in model.named_parameters():
        param.requires_grad = name in selected_set

    return selected


def dataset_slug(name: str) -> str:
    """A dataset's name as a piece of a run name or of a repository id.

    A Hub id keeps its owner (``org/name`` -> ``org_name``); a local directory gives its last
    two components (``.../data/paper/experiment`` -> ``paper_experiment``) instead of its whole
    path.
    """
    if os.path.isdir(name):
        return "_".join(Path(name).resolve().parts[-2:])
    return name.replace("/", "_")


def _is_partial_copy(directory: str) -> bool:
    """Whether a directory holds a part only of the splits ``pz_paper materialize`` writes.

    Read from the summary that command leaves (``materialize.json``, the ``SUMMARY_FILE`` of
    ``planktonzilla.paper.experiment_data``), whose ``complete`` is false after a run limited
    to some shards. Any other directory, or a summary that cannot be read, is not one.
    """
    try:
        summary = json.loads((Path(directory) / "materialize.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(summary, dict) and summary.get("complete") is False


def describe_dataset(name: str) -> str:
    """One log line naming the dataset a run trains on.

    ``name`` is a Hub dataset id or a local directory that ``datasets.load_dataset`` reads,
    e.g. the splits of the paper written by ``pz_paper materialize``. For a Hub dataset the
    line carries the name its card gives it and its URL; a local directory, which
    ``DatasetCard.load`` would take for a repo id and look up on the Hub, is named by its path.

    The card is read for this line only, after the data has been loaded, so a card that cannot
    be read (no network with a cached dataset, a repository without one, a card without
    ``dataset_info``) leaves the title out instead of stopping the run.

    A directory that ``pz_paper materialize`` was told to fill in part (``--max-shards``, for
    a smoke test) is named as such, with a warning: the run goes on, on fewer images than the
    split has, and nothing else in its log or its checkpoints would say so.
    """
    if os.path.isdir(name):
        if _is_partial_copy(name):
            log.warning(
                f"«{name}» holds a part of the images of its splits (`pz_paper materialize --max-shards`): "
                "a model trained on it is not one trained on the paper's training split."
            )
            return f"Dataset «{name}» (local directory, a part of its splits only)."
        return f"Dataset «{name}» (local directory)."
    title = ""
    try:
        info = DatasetCard.load(name).data.to_dict().get("dataset_info") or {}
        title = info.get("dataset_name", "") if isinstance(info, dict) else ""
    except Exception as error:
        log.warning(f"The card of the dataset «{name}» could not be read ({type(error).__name__}); its title is left out.")
    return f"Dataset «{name}»" + (f" {title}" if title else "") + f" <https://huggingface.co/datasets/{name}>."


def build_model(cfg: DictConfig, id2label: dict, label2id: dict):
    """Instantiate the classifier a config describes, with its classification head.

    Shared by training and by the evaluation of a trained checkpoint
    (``planktonzilla.paper.evaluation``), so that both build the same module.

    Args:
        cfg: The composed training config; reads ``model``, ``num_features`` and the
            ``head_*`` keys. ``cfg.model.type`` is removed from it (see below).
        id2label: Class index -> name.
        label2id: Class name -> index.

    Returns:
        The model, on the CPU, with pretrained weights and a freshly initialised head.
    """
    # FIX-02: explicit cfg.model.type dispatch replaces the broad `except Exception:`
    # pattern that silently misrouted real dispatch failures into the CLIP branch.
    # Pop the dispatch field before instantiate() (Hydra would pass it as a kwarg
    # to the model constructor otherwise — neither HF nor ClipClassifier accept `type=`).
    OmegaConf.set_struct(cfg.model, False)
    model_type = cfg.model.pop("type")
    OmegaConf.set_struct(cfg.model, True)

    if model_type == "hf":
        model: AutoModelForImageClassification = hydra.utils.instantiate(
            cfg.model,
            id2label=id2label,
            label2id=label2id,
            num_labels=len(label2id),
            _convert_="all",
        )
    elif model_type == "clip":
        model: ClipClassifier = hydra.utils.instantiate(
            cfg.model,
            num_features=cfg.num_features,
            id2label=id2label,
            label2id=label2id,
            num_labels=len(label2id),
            _convert_="all",
        )
    else:
        raise ValueError(
            f"Unknown cfg.model.type: {model_type!r} (expected 'hf' or 'clip'). "
            f"Add the `type:` field to your model config; see configs/model/default.yaml "
            f"or configs/model/default_clip.yaml for examples."
        )

    head_type = str(cfg.get("head_type", "linear")).lower()
    if head_type == "cosine":
        head = replace_head_with_cosine(
            model,
            scale=cfg.get("head_scale", None),
            learnable_scale=bool(cfg.get("head_scale_learnable", True)),
        )
        log.info(f"Replaced the linear classification head with a cosine head: {head}.")
    elif head_type != "linear":
        raise ValueError(f"head_type must be 'linear' or 'cosine', got {head_type!r}")

    return model


def build_image_processor(transform, model) -> ViTImageProcessor | None:
    """Describe how a run prepares its images, so that `AutoImageProcessor` does the same for the users of its model.

    `Trainer` saves the description beside the model, in every checkpoint and in the folder it uploads. That of a timm model
    belongs in the config of the model, where timm reads it too. The one found there is that of the base model, with another
    normalisation and often another crop. Left as it is, it gives users wrong predictions without any error.

    The pixels are those of the run, except that a resized image is rounded to whole grey levels.

    Args:
        transform: What the dataset does with an RGB image.
        model: The classifier. The config of a timm model is changed in place.

    Returns:
        The image processor for `Trainer` to save. None for a timm model, and for a `transform` that no image processor
        can describe. A timm model then loses the description of its base model, because an error is better than wrong
        predictions.
    """
    config = getattr(model, "config", None)  # A `ClipClassifier` has none.
    pretrained_cfg = getattr(config, "pretrained_cfg", None)  # Only a timm model has one.

    match getattr(transform, "transforms", None):
        case [
            v2.ToTensor(),
            # torchvision has either as its default, depending on the version.
            v2.Resize(size=[height, width], interpolation="bilinear" | InterpolationMode.BILINEAR, antialias=True),
            v2.Normalize(mean=mean, std=std),
        ]:
            if pretrained_cfg is None:
                size = {"height": height, "width": width}
                return ViTImageProcessor(size=size, image_mean=mean, image_std=std, do_convert_rgb=True)
            config.pretrained_cfg = {
                # Without the larger size at which timm recommends testing some base models.
                **{key: value for key, value in pretrained_cfg.items() if not key.startswith("test_")},
                "input_size": [3, height, width],
                "interpolation": "bilinear",
                "crop_mode": "squash",  # Resizes both sides, whatever the proportions. At 1.0, nothing is cut off.
                "crop_pct": 1.0,
                "mean": mean,
                "std": std,
            }
        case _:
            log.warning(
                "The model is saved without an image processor, so its users must be told how to prepare their images. An "
                "image processor can only describe a `transform` that converts an image to a tensor, resizes it to a fixed "
                "height and width (bilinear, antialiased) and normalises it. That of the dataset does something else."
            )
            if pretrained_cfg is not None:
                del config.pretrained_cfg
    return None


def build_compute_loss_func(loss_module):
    """Adapt one of the `planktonzilla.loss` modules to the `Trainer.compute_loss_func` contract.

    Hugging Face hands a custom loss function `(outputs, labels, num_items_in_batch=...)`
    and, when one is set, *skips* its own gradient-accumulation normalisation —
    `Trainer.training_step` divides by `current_gradient_accumulation_steps` only
    `if (not self.model_accepts_loss_kwargs or num_items_in_batch is None) and
    self.compute_loss_func is None`. The loss is expected to normalise by
    `num_items_in_batch` itself, which counts items across the whole accumulation group.

    Every loss in `planktonzilla.loss` takes `**kwargs` and ignores `num_items_in_batch`,
    returning a mean over the micro-batch. With `gradient_accumulation_steps > 1` the
    micro-batch losses were therefore summed without being divided by the number of
    accumulation steps, inflating the gradient — and so the effective learning rate — by
    that factor, silently. The default config uses 1 step, so this only bites when
    someone raises it to fit a larger backbone.

    Rescaling `mean * micro_batch_size / num_items_in_batch` yields
    `sum / num_items_in_batch`, which is exactly the mean again when accumulation is 1,
    so single-step runs are bit-for-bit unchanged.
    """

    def compute_loss(outputs, labels, num_items_in_batch=None, **kwargs):
        loss = loss_module(outputs, labels)
        if labels is not None and num_items_in_batch is not None:
            total = num_items_in_batch
            if torch.is_tensor(total):
                total = total.to(loss.device, dtype=loss.dtype)
            if total > 0:
                loss = loss * labels.numel() / total
        return loss

    return compute_loss


def add_adapter(model, adapters: DictConfig) -> peft.PeftModel:
    """Add the adapter that the `peft` config describes to `model`, to be trained with the classification head.

    The result is a `PeftModel`, because `Trainer` loads the adapter of a checkpoint into nothing else, be it the
    best one at the end of a run or the one a run resumes from. `model.add_adapter`, of transformers, adds the
    same layers without making one, and `load_best_model_at_end` then failed after the last step.

    Two things are settled here, whatever the config says:

    * PEFT knows the adapter as "default". It saves an adapter of any other name in a subfolder of the checkpoint,
      where `Trainer` does not look for the best one: it logs a warning and keeps the weights of the last step.
    * The head is trained, and saved with the adapter. PEFT freezes everything else, and the head of a run is
      new: it would keep its random weights, and no checkpoint would hold them.

    Args:
        model: The classifier. It is changed in place.
        adapters: The `peft` group of the config: one PEFT config, under a name that only the log uses.

    Raises:
        ValueError: if there are several adapters, of which `Trainer` would load only the first from the best
            checkpoint, or if `model` has no classification head that can be identified.
    """
    if len(adapters) != 1:
        raise ValueError(f"A run trains one adapter, but `peft` describes {len(adapters)}: {', '.join(adapters)}.")
    [(name, config)] = adapters.items()
    adapter = hydra.utils.instantiate(config, _convert_="all")

    head = {parameter.rpartition(".")[0] for parameter in freeze_backbone_except_head(model)}
    adapter.modules_to_save = sorted(head.union(adapter.modules_to_save or []))

    model = peft.get_peft_model(model, adapter)
    trained, total = model.get_nb_trainable_parameters()
    log.info(f"Added the adapter «{name}»: {config}.")
    log.info(f"Training {trained:,} of {total:,} parameters: the adapter and {', '.join(adapter.modules_to_save)}.")
    return model


@task_wrapper
def train(cfg: DictConfig) -> tuple[dict, dict]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator which applies extra utilities
    before and after the call.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.

    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    # First, so that a path that holds no checkpoint to resume is refused before anything is prepared. Its weights are
    # compared with those of the model further down, once there is one.
    resume_checkpoint = check_resume_checkpoint(cfg)

    # Before anything is prepared as well: the upload comes last, and would fail after the whole training.
    check_upload(cfg)

    # set seed for random number generators in pytorch, numpy and python.random

    validate_environment(cfg)

    if cfg.get("seed"):
        set_seed(cfg.seed, cfg.get("deterministic", False))

    # A configuration that fixes its images per optimizer step is checked here, before the
    # dataset is prepared and the model built: neither can change the answer, and a launch
    # that is refused should not first have every rank convert the splits and load the starting
    # weights. The numbers of devices and of processes have to be the Trainer's own, which only
    # a TrainingArguments holds, so one is created for the check and dropped. The run's own is
    # created further down, where it always was: what a run did before, it does in the same
    # order, and a configuration without the key does not come through here at all.
    # Creating a TrainingArguments sets up the devices: the state of accelerate (emptied and
    # filled again at each creation), the process group of a distributed launch
    # (initialised once: accelerate asks torch.distributed.is_initialized first) and CUDA.
    # Nothing between here and the last creation reads any of them. It draws no random
    # number (the states of the python, numpy and torch generators were compared before and
    # after, on a CPU, in one process and in two under torchrun), and it comes after set_seed,
    # as it always did.
    if cfg.get("images_per_step") is not None:
        log.info(
            f"Counting the images per optimizer step of this launch, which the configuration fixes: "
            f"images_per_step={cfg.images_per_step}."
        )
        check_images_per_step(cfg, hydra.utils.instantiate(cfg.training_arguments, _convert_="all"))

    # A checkpoint with the state of a gradient scaler is checked here for the same reason, and with a TrainingArguments
    # that is dropped as well. That one is created like the run's own further down, because the precision decides the
    # answer. A run that resumes from another checkpoint, or from none, does not come through here.
    if resume_checkpoint and holds_scaler_state(resume_checkpoint):
        log.info("The checkpoint holds the state of a gradient scaler: checking that this run will have a scaler too.")
        check_scaler_state(resume_checkpoint, build_training_arguments(cfg))

    # set proper matmul precision
    # hydra.utils.instantiate(cfg.torch_matmul_precision)

    log.info(f"Instantiating dataset wrapper for «{cfg.dataset.name}».")
    dataset_wrapper: DatasetWrapper = hydra.utils.instantiate(cfg.dataset)

    log.info("Instantiating data augmentation(s).")
    augmentation = hydra.utils.instantiate(cfg.augmentation)

    log.info(f"Preparing data splits for «{cfg.dataset.name}».")
    dataset_wrapper.prepare_datasets(augmentation)

    log.info(describe_dataset(cfg.dataset.name))

    log.info(f"Instantiating base model «{cfg.model._args_[0]}».")
    model = build_model(cfg, dataset_wrapper.id2label, dataset_wrapper.label2id)
    image_processor = build_image_processor(dataset_wrapper.transform, model)

    if cfg.get("peft"):
        # Instead of `freeze_backbone`, not before it: PEFT freezes the backbone itself, and `freeze_backbone`
        # would freeze the adapter as well.
        model = add_adapter(model, cfg.peft)
    # freeze backbone
    elif cfg.freeze_backbone:
        log.info("Model backbone will not be trained.")
        trainable = freeze_backbone_except_head(model)
        log.info(f"Trainable head parameters: {trainable}.")

    log.info("Instantiating training arguments.")
    training_args = build_training_arguments(cfg)
    warn_if_label_smoothing_is_ignored(cfg, training_args)

    if cfg.model_push_to_hub:
        training_args.push_to_hub = False
        training_args.hub_model_id = (
            cfg.model_push_to_hub_org_name
            + "/"
            + cfg.model_push_to_hub_repo_name_prefix
            + "_"
            + model.name_or_path.replace("/", "_")
            + "_"
            + dataset_slug(cfg.dataset.name)
        )
        # training_args.hub_token = cfg.hf_token
        training_args.hub_private_repo = cfg.model_push_as_private
    else:
        training_args.push_to_hub = False

    if resume_checkpoint:
        # For the record: trackers log the training arguments. `Trainer` itself does not read this field, it
        # resumes from the argument of `train()` below.
        training_args.resume_from_checkpoint = resume_checkpoint
        # With `peft` the checkpoint holds an adapter and a head, which are for `Trainer` to load.
        if cfg.get("peft"):
            check_adapter(model, resume_checkpoint)
        else:
            load_checkpoint_weights(model, resume_checkpoint)

    # Loss function
    custom_loss = None
    if cfg.custom_loss:
        cfg_loss = cfg.custom_loss.get("custom_loss", cfg.custom_loss)
        log.info(f"Instantiating custom loss function «{cfg_loss._target_}».")
        try:
            loss_instance = hydra.utils.instantiate(cfg_loss, _convert_="all")
        except Exception:
            loss_instance = hydra.utils.instantiate(cfg_loss, cls_num_list=dataset_wrapper.cls_num_list, _convert_="all")
        custom_loss = build_compute_loss_func(loss_instance)
    else:
        log.info("Using default loss function.")

    report_to = []
    # setting up wandb for logging
    if cfg.tracking.get("use_wandb", False):
        report_to += ["wandb"]
        os.environ["WANDB_PROJECT"] = cfg.tracking.wandb_project
        os.environ["WANDB_ENTITY"] = cfg.tracking.wandb_entity
        os.environ["WANDB_LOG_MODEL"] = cfg.tracking.wandb_log_model
        os.environ["WANDB_WATCH"] = cfg.tracking.wandb_watch
        os.environ["WANDB_DIR"] = cfg.tracking.wandb_dir

    if cfg.tracking.get("use_mlflow", False):
        report_to += ["mlflow"]
        os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = str(cfg.tracking.mlflow_log_artifacts).upper()
        os.environ["MLFLOW_TRACKING_URI"] = cfg.tracking.mlflow_tracking_uri
        os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg.tracking.mlflow_experiment_name
        os.environ["MLFLOW_TAGS"] = str(cfg.tracking.get("mlflow_tags", ""))

    if cfg.tracking.get("use_trackio", False):
        report_to += ["trackio"]
        os.environ["TRACKIO_DIR"] = cfg.tracking.trackio_dir
        os.environ["TRACKIO_DATASET_ID"] = cfg.tracking.trackio_dataset_id

    log.info(f"Logging metrics and/or models to: {report_to}.")
    training_args.report_to = report_to or "none"
    training_args.run_name = model.name_or_path.replace("/", "_") + "__" + dataset_slug(cfg.dataset.name)

    log.info("Instantiating trainer.")
    top_k = int(cfg.get("eval_top_k", 5))
    shot_thresholds = tuple(cfg.get("eval_shot_thresholds", [20, 100]))
    log.info(
        f"Evaluating with top-{top_k} accuracy and shot groups "
        f"few<{shot_thresholds[0]} <=medium<= {shot_thresholds[1]}<many training images per class."
    )
    # Without it, `Trainer` loads only a part of the best checkpoint of a ViT and of some other models.
    translate_saved_names(model)
    trainer: Trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset_wrapper.dataset["train"],
        eval_dataset=dataset_wrapper.dataset[dataset_wrapper.val_split_name],
        compute_metrics=build_compute_metrics(
            cls_num_list=dataset_wrapper.cls_num_list,
            top_k=top_k,
            shot_thresholds=shot_thresholds,
        ),
        preprocess_logits_for_metrics=build_preprocess_logits_for_metrics(top_k),
        compute_loss_func=custom_loss,
        processing_class=image_processor,
    )

    object_dict = {
        "cfg": cfg,
        "data_wrapper": dataset_wrapper,
        "model": model,
        "trainer": trainer,
    }

    train_metrics = {}
    val_metrics = {}
    test_metrics = {}

    if resume_checkpoint and not holds_training_state(resume_checkpoint):
        trainer.add_callback(MoveScheduleToResumedStep())

    if training_args.do_train:
        log.info("Training start.")
        train_results = trainer.train(resume_from_checkpoint=resume_checkpoint) if resume_checkpoint else trainer.train()
        train_metrics = train_results.metrics
        log.info("Done training.")
        if training_args.do_eval:
            log.info("Evaluating on validation set.")
            val_metrics = trainer.evaluate(dataset_wrapper.dataset[dataset_wrapper.val_split_name], metric_key_prefix="val")
            # Written to the log because the Trainer prints evaluation metrics only while its
            # training progress bar is open: without a tracker these would be shown nowhere.
            log.info(f"Validation metrics of the model kept at the end of training: {val_metrics}")
    else:
        log.info("Training skipped as per training arguments, set training_arguments.do_train=true to change this.")

    # Validation is gated by do_eval; the TEST split needs eval_test as well, and defaults to
    # off. See should_evaluate_test_split for why.
    if not training_args.do_eval:
        log.info("Evaluation skipped as per training arguments, set training_arguments.do_eval=true to change this.")
    elif should_evaluate_test_split(cfg, training_args):
        log.warning(
            "⚠️ Evaluating on the TEST set. Do this once, on a final configuration — tuning against "
            "these numbers is what makes them stop meaning anything. Use the validation split to iterate."
        )
        # With persistent workers, `Trainer` keeps the loader of its first evaluation, which reads the validation split,
        # and would use it here again, whatever dataset it is given.
        training_args.dataloader_persistent_workers = False
        test_metrics = trainer.evaluate(dataset_wrapper.dataset[dataset_wrapper.test_split_name], metric_key_prefix="test")
        log.info(f"Test metrics: {test_metrics}")
    else:
        log.info("Test-set evaluation skipped (eval_test=false). Set eval_test=true for a final run.")

    if cfg.model_push_to_hub:
        if resume_checkpoint:
            # The table of the model card has the headings of its first row, and takes the values of each row in the order of
            # its keys. The rows read from the checkpoint have their keys in another order than those of this run. They can
            # have other metrics too, from another version or another `eval_top_k`. So each row gets the keys of the last one.
            rows = trainer.state.log_history
            last = next((row for row in reversed(rows) if "eval_loss" in row), {})
            trainer.state.log_history = [{key: row.get(key, "") for key in last} if "eval_loss" in row else row for row in rows]
        if cfg.get("peft"):
            # The Hub gets a whole model, as from any other run. Given the adapter alone, `from_pretrained` builds the
            # base model with the classes of the base model, and fails to load the head of this one.
            log.info("Merging the adapter into the model, which is published whole.")
            object_dict["model"] = trainer.model = trainer.model.merge_and_unload()
        # After the merge, which puts the trained head into the model.
        if fold_cosine_head(trainer.model, trainer.eval_dataset, training_args.per_device_eval_batch_size):
            log.info("The cosine head is published as a linear one: the same classes, nearly the same probabilities.")
        log.info(f"Pushing trained model to HuggingFace hub as «{training_args.hub_model_id}».")
        url = trainer.push_to_hub(dataset=dataset_wrapper.name, license="mit")
        log.info(f"Pushed model is available at: {url}.")
    else:
        log.info("Model push to HuggingFace hub skipped, set model_push_to_hub=true to change this.")

    # merge train and test metrics
    metric_dict = {**train_metrics, **val_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path=str(root / "configs"), config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    """``pz_train`` entry point: run training/eval and return the optimized metric.

    Hydra composes ``cfg`` from ``configs/train.yaml`` (plus CLI overrides), then this delegates
    to :func:`train`. Returns the value of ``cfg.optimized_metric`` (or ``None`` if unset) so
    Hydra hyperparameter-optimization sweeps have a scalar objective to optimize.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.

    Returns:
        float | None: The selected optimized metric value, or ``None`` when no metric is configured.
    """
    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    return metric_value


if __name__ == "__main__":
    main()  # type: ignore
