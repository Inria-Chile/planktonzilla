"""
(c) Inria

Resuming a training run from the checkpoint that `resume_from_ckpt_path` names.

`Trainer` does most of it. This module does the rest:

* `Trainer` opens the checkpoint only after the dataset has been prepared. :func:`check_resume_checkpoint` is called
  before that. It refuses a path the run cannot be resumed from, and logs what the checkpoint does not hold.
* `Trainer` fails on the state of a gradient scaler, which a run in fp16 saves, when the resumed run has no scaler.
  :func:`check_scaler_state` refuses such a checkpoint first, and says what to do.
* `Trainer` finds the weights by the names of the layers, and leaves a layer it does not find as it is.
  :func:`load_checkpoint_weights` loads all of them, or refuses the checkpoint. :func:`check_adapter` refuses
  one too, for a run with `peft`.
* `Trainer` leaves the learning-rate schedule at its first step when the checkpoint does not hold it.
  :class:`MoveScheduleToResumedStep` moves it on.
"""

from pathlib import Path

import torch
from peft import PeftConfig, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageClassification, TrainerCallback, TrainerState
from transformers.trainer_utils import get_last_checkpoint

from planktonzilla.utils.logger import get_pylogger

log = get_pylogger(__name__)


def check_resume_checkpoint(cfg) -> str | None:
    """Check the checkpoint `resume_from_ckpt_path` names, and log what a run resumed from it goes on with.

    With `save_only_model: true`, the default here, a checkpoint is the weights and `trainer_state.json`, without
    optimizer, scheduler or RNG state. `Trainer` then carries on the step count with a fresh optimizer, silently.

    Returns:
        The absolute path of the checkpoint, or None when nothing is resumed: no key, or no training.

    Raises:
        FileNotFoundError: if the directory does not exist.
        ValueError: if it holds no checkpoint that this run can be resumed from.
    """
    if not cfg.get("resume_from_ckpt_path"):
        return None

    checkpoint = Path(str(cfg.resume_from_ckpt_path)).absolute()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"resume_from_ckpt_path: there is no directory «{checkpoint}».")

    state_file = checkpoint / "trainer_state.json"
    if not state_file.is_file():
        if last_checkpoint := get_last_checkpoint(checkpoint):
            raise ValueError(
                f"resume_from_ckpt_path: «{checkpoint}» holds checkpoints but is not one. Name the one to resume "
                f"from, for example «{last_checkpoint}»."
            )
        raise ValueError(
            f"resume_from_ckpt_path: «{checkpoint}» holds no complete checkpoint: trainer_state.json, which is "
            f"written last, is missing."
        )
    try:
        state = TrainerState.load_from_json(str(state_file))
    except (TypeError, ValueError) as error:
        raise ValueError(f"resume_from_ckpt_path: «{state_file}» cannot be read: {error}") from error

    # What a run saves: the weights of the whole model, or with `peft` those of its adapter and of its head.
    weights = "adapter_model.safetensors" if cfg.get("peft") else "model.safetensors"
    if not (checkpoint / weights).is_file():
        raise ValueError(
            f"resume_from_ckpt_path: «{checkpoint}» holds no {weights}, the weights that a run "
            f"{'with' if cfg.get('peft') else 'without'} `peft` is resumed from."
        )

    if not cfg.training_arguments.get("do_train", False):
        log.warning(
            f"⚠️ resume_from_ckpt_path has NO effect with training_arguments.do_train=false: only training loads "
            f"the checkpoint, so this run works on the base model, not on «{checkpoint}»."
        )
        return None

    log.info(f"Resuming from «{checkpoint}», written at step {state.global_step} of {state.max_steps}.")
    if holds_training_state(checkpoint):
        log.info("The checkpoint holds the optimizer and scheduler state as well: both go on from there.")
    else:
        log.warning(
            f"⚠️ The checkpoint holds the weights and the step count, but no optimizer, scheduler or RNG state "
            f"(save_only_model=true leaves them out). Training goes on from step {state.global_step} with a fresh "
            f"optimizer, so the result will differ from that of an uninterrupted run; only checkpoints written "
            f"with training_arguments.save_only_model=false resume in full."
        )
    return str(checkpoint)


def holds_training_state(checkpoint) -> bool:
    """Whether `Trainer` restores the optimizer and the learning-rate schedule: it does only when it finds both."""
    return any(Path(checkpoint).glob("optimizer*")) and Path(checkpoint, "scheduler.pt").is_file()


def holds_scaler_state(checkpoint) -> bool:
    """Whether the run that wrote the checkpoint had a gradient scaler, as only a run in fp16 on a GPU does."""
    return Path(checkpoint, "scaler.pt").is_file()


def check_scaler_state(checkpoint, training_args) -> None:
    """Refuse `checkpoint`, which holds the state of a gradient scaler, for a run without a scaler to load it into.

    `Trainer` does not ask whether there is one. It fails just before the first step, once the dataset and the model
    have been prepared, with an `AttributeError` that names neither the checkpoint nor the precision.

    Args:
        checkpoint: The checkpoint. :func:`holds_scaler_state` is true of it.
        training_args: The `TrainingArguments` of this run, which know its precision and its device.

    Raises:
        ValueError: if this run does not train in fp16 on a GPU.
    """
    on_cpu = training_args.device.type == "cpu"
    if training_args.mixed_precision == "fp16" and not on_cpu:
        return
    # On a CPU, fp16 is fp32: accelerate leaves out autocast as well as the scaler.
    here = ("bf16" if training_args.mixed_precision == "bf16" else "fp32") + (" on a CPU" if on_cpu else "")
    raise ValueError(
        f"resume_from_ckpt_path: «{checkpoint}» holds the state of a gradient scaler (scaler.pt), so the run that wrote "
        f"it trained in fp16, whatever its log says. This run trains in {here}, without a scaler. Resume it with "
        f"precision=fp16{' on a GPU' if on_cpu else ''}, or remove scaler.pt from the checkpoint to go on in {here}."
    )


def load_checkpoint_weights(model, checkpoint) -> None:
    """Load the weights of `checkpoint` into `model`, or refuse a checkpoint that does not hold exactly its weights.

    `Trainer` looks for the weights by the names of the layers. A layer it does not find keeps the weights it has, the
    pretrained ones, and there is no more than a warning. That happens when a run is resumed with another model.

    `save_pretrained` writes the blocks of a ViT, BEiT, DINOv2 or Swin of transformers, or a part of each, under the names
    of earlier versions. `from_pretrained` translates them here, and `translate_saved_names` does it for `Trainer`, which
    still loads the checkpoint after this.

    Raises:
        ValueError: if a weight is in only one of the two, or has another shape.
    """
    checkpoint = Path(checkpoint)
    weights = load_file(checkpoint / "model.safetensors")

    renamed = model.state_dict().keys() - weights.keys()
    # A `ClipClassifier` is saved without a config.json, and under the names its layers have.
    if renamed and (checkpoint / "config.json").is_file():
        saved, report = AutoModelForImageClassification.from_pretrained(checkpoint, output_loading_info=True)
        # It makes up the weights it does not find, and leaves out those it does not know. With a cosine head, these
        # are a bias and the scale.
        weights = {name: weight for name, weight in weights.items() if name in report["unexpected_keys"]}
        weights |= {name: weight for name, weight in saved.state_dict().items() if name not in report["missing_keys"]}

    check_same_weights(checkpoint, weights, model.state_dict())
    model.load_state_dict(weights)
    if renamed:
        log.info(
            f"{len(renamed)} weights have other names in the checkpoint, those of earlier versions of transformers. "
            f"All of them are loaded, and so is the head, whatever transformers reports above."
        )


def check_adapter(model, checkpoint) -> None:
    """Refuse a `checkpoint` that does not hold exactly what a run with `peft` trains: its adapter and its head.

    `Trainer` loads them. PEFT loads the weights that both have and leaves the others as they are, with a warning at
    most, which `extras.ignore_warnings` hides. That happens when the overrides of the adapter are not repeated, and with
    a checkpoint of a version of transformers that gave the layers other names.

    Raises:
        ValueError: if a weight is in only one of the two, or has another shape, or if the scale of the adapter is
            another one.
    """
    weights = load_file(Path(checkpoint) / "adapter_model.safetensors")
    check_same_weights(checkpoint, weights, get_peft_model_state_dict(model, save_embedding_layers=False))

    # These options set the scale, by which the output of the adapter is multiplied. No weight shows them.
    written, here = PeftConfig.from_pretrained(checkpoint), model.peft_config["default"]
    for option in ("lora_alpha", "alpha_pattern", "use_rslora"):
        if getattr(written, option, None) != getattr(here, option, None):
            raise ValueError(
                f"resume_from_ckpt_path: the adapter of «{checkpoint}» was trained with {option}="
                f"{getattr(written, option, None)}, and this run has {getattr(here, option, None)}. Repeat the overrides of "
                f"the run that wrote it, those of `peft` above all."
            )
    # Nor does a weight show which model the adapter was trained on. Only a warning: one model can have two names.
    if written.base_model_name_or_path != here.base_model_name_or_path:
        log.warning(
            f"⚠️ The adapter of «{checkpoint}» was trained on «{written.base_model_name_or_path}», and this run puts it on "
            f"«{here.base_model_name_or_path}». The checkpoint does not hold that model. If the two are not the same, "
            f"repeat the `model=...` of the run that wrote it."
        )


def check_same_weights(checkpoint, held: dict, expected: dict) -> None:
    """Refuse the `checkpoint` that held these weights, unless they are the expected ones by name and shape."""
    held = {(name, weight.shape) for name, weight in held.items()}
    expected = {(name, weight.shape) for name, weight in expected.items()}
    if different := sorted({name for name, _ in expected ^ held}):
        raise ValueError(
            f"resume_from_ckpt_path: «{checkpoint}» does not hold the weights of this model: {len(different)} are in "
            f"only one of the two or have another shape, {different[0]} for example. Repeat the overrides of the run "
            f"that wrote it, with the same versions of transformers and peft: `dataset=...`, `model=...` and those of "
            f"`peft` above all."
        )


class MoveScheduleToResumedStep(TrainerCallback):
    """Move the learning-rate schedule to the step training goes on from, when the checkpoint does not hold it.

    `Trainer` leaves the schedule at its first step then, while it carries on the step count. The schedule would
    start again, warmup included, and training would end before it does: the last steps of a cosine, those with
    the low learning rates, would never be taken.
    """

    def on_train_begin(self, args, state, control, lr_scheduler, **kwargs):
        step = state.global_step
        if isinstance(lr_scheduler, torch.optim.lr_scheduler.LambdaLR):
            # The rate of these schedules depends on the step alone. So: the state of the step before, and then
            # one step, which also gives the rate to the optimizer.
            lr_scheduler.load_state_dict({**lr_scheduler.state_dict(), "last_epoch": step - 1, "_step_count": step})
            lr_scheduler.step()
            log.info(f"The learning-rate schedule goes on from step {step} too, at {lr_scheduler.get_last_lr()[0]:.3g}.")
        else:
            log.warning(
                f"⚠️ The learning-rate schedule starts again: {type(lr_scheduler).__name__} does not compute the rate "
                f"from the step alone, so without its state it cannot go on from step {step}."
            )
