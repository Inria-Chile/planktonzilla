"""
(c) Inria

Tests of resuming a run: `resume_from_ckpt_path` names a checkpoint, and `train` checks it before it prepares
anything, gives it to `Trainer.train` and logs what the checkpoint does not restore.

The key used to be copied to `TrainingArguments.resume_from_checkpoint` and nowhere else. `Trainer` does not read
that field, so a run that was given a checkpoint started again from step 0, without an error or a warning.

The runs below are real ones, of a ResNet of a few hundred random weights on images made up here. They need
no network, and they stay on the CPU.
"""

import logging
import random
from functools import partial

import numpy as np
import pytest
import torch
from accelerate.state import AcceleratorState
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from huggingface_hub import DatasetCard
from hydra import compose, initialize
from omegaconf import OmegaConf
from PIL import Image as PILImage
from safetensors.torch import load_file
from transformers import ResNetConfig, ResNetForImageClassification, Trainer, TrainerCallback, TrainerState
from transformers.trainer_utils import TrainOutput

from planktonzilla import train
from planktonzilla.dataset import DatasetWrapper

# The files of a checkpoint that matter here, as `save_only_model` true and false leave them.
MODEL_ONLY = ("model.safetensors", "trainer_state.json")
COMPLETE = (*MODEL_ONLY, "optimizer.pt", "scheduler.pt", "rng_state.pth")


# --------------------------------------------------------------------------------------
# Whole runs
# --------------------------------------------------------------------------------------


class Observer(TrainerCallback):
    """Notes what training starts from, the steps it takes and the learning rate of each."""

    def __init__(self):
        self.steps = []
        self.learning_rates = []

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        self.weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        self.optimizer_state = optimizer.state_dict()["state"]

    def on_step_begin(self, args, state, control, optimizer, **kwargs):
        self.learning_rates.append(optimizer.param_groups[0]["lr"])

    def on_step_end(self, args, state, control, **kwargs):
        self.steps.append(state.global_step)


@pytest.fixture(scope="module")
def base_model(tmp_path_factory):
    """A tiny model with random weights, saved where `from_pretrained` can read it."""
    path = tmp_path_factory.mktemp("base_model")
    config = ResNetConfig(embedding_size=4, hidden_sizes=[4], depths=[1], layer_type="basic", num_labels=2)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        ResNetForImageClassification(config).save_pretrained(path)
    return path


def made_up_images(per_class: int) -> Dataset:
    """`per_class` dark images of one class and as many bright ones of another."""
    rng = np.random.default_rng(0)
    pixels = [rng.integers(low, low + 128, (16, 16, 3), dtype=np.uint8) for low in (0, 128) for _ in range(per_class)]
    return Dataset.from_dict(
        {"image": [PILImage.fromarray(p) for p in pixels], "label": [0] * per_class + [1] * per_class},
        features=Features({"image": Image(), "label": ClassLabel(names=["copepod", "diatom"])}),
    )


@pytest.fixture
def run(monkeypatch, tmp_path, base_model):
    """`run(name, *overrides)`: what `pz_train` does with these overrides, 2 epochs of 4 steps, as an `Observer` saw it."""
    splits = {"train": made_up_images(8), "validation": made_up_images(2), "test": made_up_images(2)}
    card = DatasetCard("---\ndataset_info:\n  dataset_name: made up\n---\n")
    monkeypatch.setattr("planktonzilla.dataset.load_dataset", lambda *args, **kwargs: DatasetDict(splits))
    monkeypatch.setattr(DatasetCard, "load", lambda name: card)
    monkeypatch.setattr(train, "validate_environment", lambda cfg=None: None)

    def launch(name, *overrides):
        observer = Observer()
        monkeypatch.setattr(train, "Trainer", partial(Trainer, callbacks=[observer]))
        observer.output_dir = tmp_path / name
        observer.output_dir.mkdir()
        with initialize(config_path="../configs", version_base="1.3"):
            cfg = compose(
                "train",
                overrides=[
                    f"model._args_=[{base_model}]",
                    "img_size=16",
                    f"paths.output_dir={observer.output_dir}",
                    "extras.print_config=false",
                    "extras.ignore_warnings=false",
                    # The same run on a machine with GPUs, where `Trainer` would multiply the batch by their number.
                    "+training_arguments.use_cpu=true",
                    "training_arguments.fp16=false",
                    "precision=fp32",
                    "training_arguments.num_train_epochs=2",
                    "training_arguments.per_device_train_batch_size=4",
                    "training_arguments.warmup_steps=1",
                    "training_arguments.learning_rate=1e-2",
                    "training_arguments.dataloader_num_workers=0",
                    "training_arguments.dataloader_persistent_workers=false",
                    *overrides,
                ],
            )
        _, objects = train.train(cfg)
        observer.trainer = objects["trainer"]
        return observer

    generators = (random.getstate(), np.random.get_state(), torch.get_rng_state())  # noqa: NPY002
    yield launch
    # A run seeds the global generators and fills the state accelerate keeps for the process. Both are put back, so
    # that no later test depends on having run after these.
    random.setstate(generators[0])
    np.random.set_state(generators[1])  # noqa: NPY002
    torch.set_rng_state(generators[2])
    AcceleratorState._reset_state(reset_partial_state=True)


def logged(caplog, level: int = logging.INFO) -> list[str]:
    """What `planktonzilla.train` logged at this level or above."""
    return [r.getMessage() for r in caplog.records if r.name == "planktonzilla.train" and r.levelno >= level]


def test_a_resumed_run_goes_on_from_the_step_and_the_weights_of_the_checkpoint(run):
    first = run("first")
    checkpoint = first.output_dir / "checkpoint-4"

    resumed = run("resumed", f"resume_from_ckpt_path={checkpoint}")

    assert first.steps == [1, 2, 3, 4, 5, 6, 7, 8]
    assert resumed.steps == [5, 6, 7, 8]
    saved = load_file(checkpoint / "model.safetensors")
    assert resumed.weights.keys() == saved.keys()
    assert all(torch.equal(resumed.weights[name], tensor) for name, tensor in saved.items())
    assert not all(torch.equal(first.weights[name], tensor) for name, tensor in saved.items())


def test_a_model_only_checkpoint_is_resumed_with_a_fresh_optimizer_and_the_log_says_so(run, caplog):
    """What `Trainer` does with the checkpoints of the default configuration, and does not report."""
    checkpoint = run("first").output_dir / "checkpoint-4"
    assert not (checkpoint / "optimizer.pt").exists()
    caplog.clear()

    resumed = run("resumed", f"resume_from_ckpt_path={checkpoint}")

    assert resumed.optimizer_state == {}
    assert f"Resuming from «{checkpoint}», written at step 4 of 8." in logged(caplog)
    [warning] = logged(caplog, logging.WARNING)
    for words in (
        "no optimizer, scheduler or RNG state",
        "goes on from step 4 with a fresh optimizer",
        "training_arguments.save_only_model=false",
    ):
        assert words in warning


def test_a_complete_checkpoint_is_resumed_with_its_optimizer_and_without_a_warning(run, caplog):
    checkpoint = run("first", "training_arguments.save_only_model=false").output_dir / "checkpoint-4"
    caplog.clear()

    resumed = run("resumed", f"resume_from_ckpt_path={checkpoint}")

    assert resumed.steps == [5, 6, 7, 8]
    assert resumed.optimizer_state
    assert f"Resuming from «{checkpoint}», written at step 4 of 8." in logged(caplog)
    assert logged(caplog, logging.WARNING) == []


@pytest.mark.parametrize("save_only_model", ["true", "false"])
def test_a_resumed_run_takes_every_step_at_the_learning_rate_of_an_uninterrupted_one(run, caplog, save_only_model):
    """`Trainer` restores the schedule of a complete checkpoint only. For the others `train` moves it to the step."""
    first = run("first", f"training_arguments.save_only_model={save_only_model}")
    caplog.clear()

    resumed = run("resumed", f"resume_from_ckpt_path={first.output_dir / 'checkpoint-4'}")

    assert len(set(first.learning_rates)) == 8, "a schedule on which every step has a rate of its own"
    assert resumed.learning_rates == first.learning_rates[4:]
    moved = [line for line in logged(caplog) if line.startswith("The learning-rate schedule goes on from step 4 too")]
    assert len(moved) == (1 if save_only_model == "true" else 0)


def test_a_schedule_that_follows_the_metrics_starts_again_and_the_log_says_so(run, caplog):
    """Its rate cannot be worked out from the step, and a model-only checkpoint does not hold it."""
    plateau = "training_arguments.lr_scheduler_type=reduce_lr_on_plateau"
    checkpoint = run("first", plateau).output_dir / "checkpoint-4"
    caplog.clear()

    resumed = run("resumed", plateau, f"resume_from_ckpt_path={checkpoint}")

    assert resumed.steps == [5, 6, 7, 8]
    assert "schedule starts again: ReduceLROnPlateau" in logged(caplog, logging.WARNING)[-1]


def test_the_checkpoint_is_given_to_trainer_train(run, monkeypatch, tmp_path):
    """As the argument of `train()`, which is what `Trainer` resumes from, and in the arguments trackers log."""
    calls = []
    monkeypatch.setattr(Trainer, "train", lambda self, *args, **kwargs: calls.append((args, kwargs)) or TrainOutput(8, 0.0, {}))
    checkpoint = made_up_checkpoint(tmp_path / "earlier" / "checkpoint-4", *MODEL_ONLY)

    resumed = run("resumed", f"resume_from_ckpt_path={checkpoint}")

    assert calls == [((), {"resume_from_checkpoint": str(checkpoint)})]
    assert resumed.trainer.args.resume_from_checkpoint == str(checkpoint)


def test_without_the_key_a_run_starts_from_step_0(run, monkeypatch, caplog):
    calls = []
    trainer_train = Trainer.train
    monkeypatch.setattr(
        Trainer, "train", lambda self, *args, **kwargs: calls.append((args, kwargs)) or trainer_train(self, *args, **kwargs)
    )

    fresh = run("fresh")

    assert calls == [((), {})]
    assert fresh.steps == [1, 2, 3, 4, 5, 6, 7, 8]
    assert fresh.trainer.args.resume_from_checkpoint is None
    assert not [line for line in logged(caplog) if "resum" in line.lower() or "checkpoint" in line.lower()]


def test_a_missing_directory_is_refused_before_the_dataset_is_prepared(run, monkeypatch, tmp_path):
    monkeypatch.setattr(DatasetWrapper, "prepare_datasets", lambda *args: pytest.fail("the dataset was prepared"))
    missing = tmp_path / "earlier" / "checkpoint-7"

    with pytest.raises(FileNotFoundError) as refusal:
        run("resumed", f"resume_from_ckpt_path={missing}")

    assert "resume_from_ckpt_path" in str(refusal.value) and str(missing) in str(refusal.value)


# --------------------------------------------------------------------------------------
# The check of the checkpoint
# --------------------------------------------------------------------------------------


def made_up_checkpoint(path, *names: str):
    """A directory with these files, empty but for the state of a run stopped at step 4 of 8."""
    path.mkdir(parents=True)
    for name in names:
        (path / name).touch()
    if "trainer_state.json" in names:
        TrainerState(global_step=4, max_steps=8).save_to_json(str(path / "trainer_state.json"))
    return path


def key(value, do_train: bool = True):
    return OmegaConf.create({"resume_from_ckpt_path": value, "training_arguments": {"do_train": do_train}})


@pytest.mark.parametrize("cfg", [OmegaConf.create({}), key(None), key("")], ids=["no key", "null", "empty"])
def test_no_path_means_nothing_to_resume_and_nothing_to_log(cfg, caplog):
    assert train.check_resume_checkpoint(cfg) is None
    assert logged(caplog) == []


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        ((), "trainer_state.json, which is written last, is missing"),
        (("config.json", "model.safetensors"), "trainer_state.json, which is written last, is missing"),
        (("trainer_state.json",), "holds no model weights"),
        (("trainer_state.json", "adapter_config.json", "adapter_model.safetensors"), "saves its adapters alone"),
    ],
    ids=["empty directory", "exported model or interrupted save", "weights deleted", "LoRA adapters"],
)
def test_a_directory_without_a_checkpoint_to_resume_is_refused(tmp_path, names, reason):
    directory = made_up_checkpoint(tmp_path / "checkpoint-4", *names)

    with pytest.raises(ValueError, match=reason) as refusal:
        train.check_resume_checkpoint(key(str(directory)))

    assert str(directory) in str(refusal.value)


def test_a_state_that_cannot_be_read_is_refused(tmp_path):
    """What a disk that fills up while the state is written leaves behind."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *MODEL_ONLY)
    state_file = checkpoint / "trainer_state.json"
    state_file.write_text(state_file.read_text()[:40])

    with pytest.raises(ValueError, match="cannot be read") as refusal:
        train.check_resume_checkpoint(key(str(checkpoint)))

    assert str(state_file) in str(refusal.value)


def test_the_directory_of_a_run_is_refused_and_its_last_checkpoint_named(tmp_path):
    for step in (8, 12, 4):
        made_up_checkpoint(tmp_path / f"checkpoint-{step}", *MODEL_ONLY)

    with pytest.raises(ValueError, match="holds checkpoints but is not one") as refusal:
        train.check_resume_checkpoint(key(str(tmp_path)))

    assert f"«{tmp_path / 'checkpoint-12'}»" in str(refusal.value)


@pytest.mark.parametrize("weights", ["model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"])
def test_weights_in_shards_or_in_the_older_format_are_accepted(tmp_path, monkeypatch, weights):
    """`Trainer` resumes from these too. A relative path is read from the directory of the launch."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", "trainer_state.json", weights)
    monkeypatch.chdir(tmp_path)

    assert train.check_resume_checkpoint(key("checkpoint-4")) == str(checkpoint)


def test_without_training_the_checkpoint_is_reported_as_unused(tmp_path, caplog):
    """Only `trainer.train` loads it, so a run with `do_train=false` must not claim to have resumed."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *COMPLETE)

    assert train.check_resume_checkpoint(key(str(checkpoint), do_train=False)) is None

    [warning] = logged(caplog)
    assert "NO effect" in warning and "training_arguments.do_train=false" in warning
