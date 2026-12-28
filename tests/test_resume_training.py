"""
(c) Inria

Tests of resuming a run: `resume_from_ckpt_path` names a checkpoint, and `train` checks it before it prepares
anything, loads all its weights, gives it to `Trainer.train` and logs what it does not restore.

The key used to be copied to `TrainingArguments.resume_from_checkpoint` and nowhere else. `Trainer` does not read
that field, so a run that was given a checkpoint started again from step 0, without an error or a warning.

The runs below are real ones, of tiny models with random weights on images made up here. They need no network,
and they stay on the CPU.
"""

import logging
import random
import shutil
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate.state import AcceleratorState
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from huggingface_hub import DatasetCard
from hydra import compose, initialize
from omegaconf import OmegaConf
from PIL import Image as PILImage
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForImageClassification,
    ResNetConfig,
    Trainer,
    TrainerCallback,
    TrainerState,
    ViTConfig,
)
from transformers.trainer_utils import TrainOutput

from planktonzilla import resume, train
from planktonzilla.dataset import DatasetWrapper
from planktonzilla.heads import replace_head_with_cosine

# The files of a checkpoint that matter here, as `save_only_model` true and false leave them.
MODEL_ONLY = ("model.safetensors", "trainer_state.json")
COMPLETE = (*MODEL_ONLY, "optimizer.pt", "scheduler.pt", "rng_state.pth")
# Those of a run with `peft`, which saves its adapter and its head in place of the whole model.
ADAPTER = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")


@pytest.fixture(scope="module")
def base_models(tmp_path_factory):
    """Tiny models with random weights, saved where `from_pretrained` can read them."""
    configs = {
        "resnet": ResNetConfig(embedding_size=4, hidden_sizes=[4], depths=[1], layer_type="basic", num_labels=2),
        # One of the models whose layers transformers saves under other names than they have.
        "vit": ViTConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=8,
            image_size=16,
            patch_size=8,
            num_labels=2,
        ),
    }
    paths = {name: tmp_path_factory.mktemp(name) for name in configs}
    with torch.random.fork_rng():
        torch.manual_seed(0)
        for name, config in configs.items():
            AutoModelForImageClassification.from_config(config).save_pretrained(paths[name])
    return paths


def copied(weights: dict) -> dict:
    """The weights as they are now: a state dict follows the model."""
    return {name: tensor.clone() for name, tensor in weights.items()}


def same(weights: dict, others: dict) -> bool:
    return weights.keys() == others.keys() and all(torch.equal(tensor, others[name]) for name, tensor in weights.items())


# --------------------------------------------------------------------------------------
# Whole runs
# --------------------------------------------------------------------------------------


class Observer(TrainerCallback):
    """Notes what training starts from, the steps it takes, the learning rate of each, and the weights it saves."""

    def __init__(self):
        self.steps = []
        self.learning_rates = []
        self.saved = {}

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        self.weights = copied(model.state_dict())
        self.optimizer_state = optimizer.state_dict()["state"]

    def on_step_begin(self, args, state, control, optimizer, **kwargs):
        self.learning_rates.append(optimizer.param_groups[0]["lr"])

    def on_step_end(self, args, state, control, **kwargs):
        self.steps.append(state.global_step)

    def on_save(self, args, state, control, model, **kwargs):
        self.saved[state.global_step] = copied(model.state_dict())


def made_up_images(per_class: int) -> Dataset:
    """`per_class` dark images of one class and as many bright ones of another."""
    rng = np.random.default_rng(0)
    pixels = [rng.integers(low, low + 128, (16, 16, 3), dtype=np.uint8) for low in (0, 128) for _ in range(per_class)]
    return Dataset.from_dict(
        {"image": [PILImage.fromarray(p) for p in pixels], "label": [0] * per_class + [1] * per_class},
        features=Features({"image": Image(), "label": ClassLabel(names=["copepod", "diatom"])}),
    )


@pytest.fixture
def run(monkeypatch, tmp_path, base_models):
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
                    f"model._args_=[{base_models['resnet']}]",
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
    """What `train` and the module it resumes with logged at this level or above."""
    loggers = {train.log.name, resume.log.name}
    return [r.getMessage() for r in caplog.records if r.name in loggers and r.levelno >= level]


@pytest.mark.parametrize("architecture", ["resnet", "vit"])
def test_a_resumed_run_goes_on_from_the_step_and_the_weights_of_the_checkpoint(run, base_models, architecture):
    base_model = f"model._args_=[{base_models[architecture]}]"
    first = run("first", base_model)

    resumed = run("resumed", base_model, f"resume_from_ckpt_path={first.output_dir / 'checkpoint-4'}")

    assert first.steps == [1, 2, 3, 4, 5, 6, 7, 8]
    assert resumed.steps == [5, 6, 7, 8]
    assert same(resumed.weights, first.saved[4])
    assert not same(first.weights, first.saved[4])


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


def test_the_checkpoint_is_given_to_trainer_train(run, base_models, monkeypatch, tmp_path):
    """As the argument of `train()`, which is what `Trainer` resumes from, and in the arguments trackers log."""
    calls = []
    monkeypatch.setattr(Trainer, "train", lambda self, *args, **kwargs: calls.append((args, kwargs)) or TrainOutput(8, 0.0, {}))
    checkpoint = made_up_checkpoint(tmp_path / "earlier" / "checkpoint-4", *MODEL_ONLY)
    shutil.copy(base_models["resnet"] / "model.safetensors", checkpoint)

    resumed = run("resumed", f"resume_from_ckpt_path={checkpoint}")

    assert calls == [((), {"resume_from_checkpoint": str(checkpoint)})]
    assert resumed.trainer.args.resume_from_checkpoint == str(checkpoint)


def test_the_checkpoint_of_another_model_is_refused_before_training(run, base_models, monkeypatch, tmp_path):
    """`model=...` was not repeated. `Trainer` would train the wrong model to the end, with no more than a warning."""
    monkeypatch.setattr(Trainer, "train", lambda *args, **kwargs: pytest.fail("the model was trained"))
    checkpoint = made_up_checkpoint(tmp_path / "earlier" / "checkpoint-4", *MODEL_ONLY)
    shutil.copy(base_models["vit"] / "model.safetensors", checkpoint)

    with pytest.raises(ValueError, match="does not hold the weights of this model"):
        run("resumed", f"resume_from_ckpt_path={checkpoint}")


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


@pytest.mark.parametrize(("precision", "trains_in"), [("bf16", "bf16"), ("fp32", "fp32"), ("fp16", "fp32")])
def test_the_state_of_a_gradient_scaler_is_refused_before_the_dataset_is_prepared(
    run, monkeypatch, tmp_path, precision, trains_in
):
    """What a run in fp16 on a GPU saves with `save_only_model=false`. On the CPU, no run has a scaler to load it into."""
    monkeypatch.setattr(DatasetWrapper, "prepare_datasets", lambda *args: pytest.fail("the dataset was prepared"))
    checkpoint = made_up_checkpoint(tmp_path / "earlier" / "checkpoint-4", *COMPLETE, "scaler.pt")

    with pytest.raises(ValueError, match="holds the state of a gradient scaler") as refusal:
        run("resumed", f"precision={precision}", f"resume_from_ckpt_path={checkpoint}")

    assert str(checkpoint) in str(refusal.value) and f"trains in {trains_in} on a CPU" in str(refusal.value)


def test_a_run_in_fp16_goes_on_with_the_state_of_its_gradient_scaler(run, monkeypatch):
    """As on a GPU: accelerate makes no scaler on the CPU, so `Trainer` is given one, and the check another device."""
    create_accelerator = Trainer.create_accelerator_and_postprocess

    def with_a_scaler(trainer):
        create_accelerator(trainer)
        trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=2)

    def check_as_on_a_gpu(checkpoint, args):
        on_a_gpu = SimpleNamespace(mixed_precision=args.mixed_precision, device=torch.device("cuda"))
        resume.check_scaler_state(checkpoint, on_a_gpu)

    monkeypatch.setattr(Trainer, "create_accelerator_and_postprocess", with_a_scaler)
    monkeypatch.setattr(train, "check_scaler_state", check_as_on_a_gpu)
    fp16 = ("precision=fp16", "training_arguments.save_only_model=false")
    first = run("first", *fp16)

    resumed = run("resumed", *fp16, f"resume_from_ckpt_path={first.output_dir / 'checkpoint-4'}")

    assert resumed.steps == [5, 6, 7, 8]
    assert same(resumed.saved[8], first.saved[8])
    assert resumed.trainer.accelerator.scaler.state_dict() == first.trainer.accelerator.scaler.state_dict()


def test_a_complete_checkpoint_without_that_state_is_resumed_in_another_precision(run):
    """The way out that the refusal offers: nothing else that is loaded from a checkpoint depends on the precision."""
    checkpoint = run("first", "precision=fp32", "training_arguments.save_only_model=false").output_dir / "checkpoint-4"

    resumed = run("resumed", "precision=bf16", f"resume_from_ckpt_path={checkpoint}")

    assert resumed.trainer.accelerator.mixed_precision == "bf16"
    assert resumed.steps == [5, 6, 7, 8]
    assert resumed.optimizer_state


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


def key(value, do_train: bool = True, **others):
    return OmegaConf.create({"resume_from_ckpt_path": value, "training_arguments": {"do_train": do_train}, **others})


@pytest.mark.parametrize("cfg", [OmegaConf.create({}), key(None), key("")], ids=["no key", "null", "empty"])
def test_no_path_means_nothing_to_resume_and_nothing_to_log(cfg, caplog):
    assert resume.check_resume_checkpoint(cfg) is None
    assert logged(caplog) == []


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        ((), "trainer_state.json, which is written last, is missing"),
        (("config.json", "model.safetensors"), "trainer_state.json, which is written last, is missing"),
        (("trainer_state.json",), "holds no model.safetensors"),
        (ADAPTER, "holds no model.safetensors, the weights that a run without `peft` is resumed from"),
    ],
    ids=["empty directory", "exported model or interrupted save", "weights deleted", "LoRA adapter"],
)
def test_a_directory_without_a_checkpoint_to_resume_is_refused(tmp_path, names, reason):
    directory = made_up_checkpoint(tmp_path / "checkpoint-4", *names)

    with pytest.raises(ValueError, match=reason) as refusal:
        resume.check_resume_checkpoint(key(str(directory)))

    assert str(directory) in str(refusal.value)


def test_a_run_with_peft_is_resumed_from_an_adapter_alone(tmp_path):
    """`Trainer` loads no weight of a whole model into a model with an adapter, and does not fail."""
    adapter = made_up_checkpoint(tmp_path / "checkpoint-4", *ADAPTER)
    whole_model = made_up_checkpoint(tmp_path / "checkpoint-8", *MODEL_ONLY)
    peft = {"lora-1": {"_target_": "peft.LoraConfig"}}

    assert resume.check_resume_checkpoint(key(str(adapter), peft=peft)) == str(adapter)
    with pytest.raises(ValueError, match=r"holds no adapter_model.safetensors, the weights that a run with `peft`"):
        resume.check_resume_checkpoint(key(str(whole_model), peft=peft))


def test_a_state_that_cannot_be_read_is_refused(tmp_path):
    """What a disk that fills up while the state is written leaves behind."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *MODEL_ONLY)
    state_file = checkpoint / "trainer_state.json"
    state_file.write_text(state_file.read_text()[:40])

    with pytest.raises(ValueError, match="cannot be read") as refusal:
        resume.check_resume_checkpoint(key(str(checkpoint)))

    assert str(state_file) in str(refusal.value)


def test_the_directory_of_a_run_is_refused_and_its_last_checkpoint_named(tmp_path):
    for step in (8, 12, 4):
        made_up_checkpoint(tmp_path / f"checkpoint-{step}", *MODEL_ONLY)

    with pytest.raises(ValueError, match="holds checkpoints but is not one") as refusal:
        resume.check_resume_checkpoint(key(str(tmp_path)))

    assert f"«{tmp_path / 'checkpoint-12'}»" in str(refusal.value)


def test_a_relative_path_is_read_from_the_directory_of_the_launch(tmp_path, monkeypatch):
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *MODEL_ONLY)
    monkeypatch.chdir(tmp_path)

    assert resume.check_resume_checkpoint(key("checkpoint-4")) == str(checkpoint)


@pytest.mark.parametrize(("missing", "restored"), [(None, True), ("optimizer.pt", False), ("scheduler.pt", False)])
def test_the_optimizer_and_the_schedule_are_restored_together_or_not_at_all(tmp_path, missing, restored):
    """`Trainer` loads neither of the two when the file of one is missing."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *(name for name in COMPLETE if name != missing))

    assert resume.holds_training_state(checkpoint) is restored


@pytest.mark.parametrize(
    ("mixed_precision", "device", "trains_in"),
    [("fp16", "cuda", None), ("bf16", "cuda", "bf16"), ("no", "cuda", "fp32"), ("fp16", "cpu", "fp32 on a CPU")],
)
def test_only_a_run_in_fp16_on_a_gpu_has_a_gradient_scaler(tmp_path, mixed_precision, device, trains_in):
    """Whether accelerate makes one depends on the precision and the device."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *COMPLETE, "scaler.pt")
    training_args = SimpleNamespace(mixed_precision=mixed_precision, device=torch.device(device))
    assert resume.holds_scaler_state(checkpoint)

    if trains_in is None:
        resume.check_scaler_state(checkpoint, training_args)
        return
    with pytest.raises(ValueError, match="precision=fp16") as refusal:
        resume.check_scaler_state(checkpoint, training_args)
    assert f"This run trains in {trains_in}, without a scaler." in str(refusal.value)


def test_without_training_the_checkpoint_is_reported_as_unused(tmp_path, caplog):
    """Only a run that trains loads it, so one with `do_train=false` must not claim to have resumed."""
    checkpoint = made_up_checkpoint(tmp_path / "checkpoint-4", *COMPLETE)

    assert resume.check_resume_checkpoint(key(str(checkpoint), do_train=False)) is None

    [warning] = logged(caplog)
    assert "NO effect" in warning and "training_arguments.do_train=false" in warning


# --------------------------------------------------------------------------------------
# The weights
# --------------------------------------------------------------------------------------


def vit(base_models, head: str = "linear"):
    model = AutoModelForImageClassification.from_pretrained(base_models["vit"])
    if head == "cosine":
        replace_head_with_cosine(model)
    return model


@pytest.mark.parametrize("head", ["linear", "cosine"])
def test_every_weight_of_a_vit_is_loaded(base_models, tmp_path, head):
    """`from_pretrained` finds the layers with other names in the checkpoint, but not the cosine head."""
    trained = vit(base_models, head)
    with torch.no_grad():
        for weight in trained.parameters():
            weight += 1
    trained.save_pretrained(tmp_path)

    model = vit(base_models, head)
    resume.load_checkpoint_weights(model, tmp_path)

    assert same(model.state_dict(), trained.state_dict())


def test_a_checkpoint_that_lacks_a_weight_is_refused(base_models, tmp_path):
    """`from_pretrained` puts random numbers in its place."""
    file = shutil.copytree(base_models["vit"], tmp_path / "checkpoint-4") / "model.safetensors"
    weights = load_file(file)
    del weights[next(name for name in weights if ".0." in name)]
    save_file(weights, file, metadata={"format": "pt"})

    with pytest.raises(ValueError, match=r"does not hold the weights of this model: 1 are .*, vit\.\S+ for example"):
        resume.load_checkpoint_weights(vit(base_models), file.parent)


@pytest.mark.parametrize("config", [True, False], ids=["of transformers", "of a ClipClassifier"])
def test_the_checkpoint_of_another_model_is_refused(base_models, tmp_path, config):
    """What a forgotten `model=...` leads to. A `ClipClassifier` is saved without a config.json."""
    checkpoint = shutil.copytree(base_models["resnet"], tmp_path / "checkpoint-4")
    if not config:
        (checkpoint / "config.json").unlink()

    with pytest.raises(ValueError, match="does not hold the weights of this model") as refusal:
        resume.load_checkpoint_weights(vit(base_models), checkpoint)

    assert str(checkpoint) in str(refusal.value)


@pytest.mark.parametrize("other", [{"num_hidden_layers": 2}, {"num_labels": 3}], ids=["more layers", "more classes"])
def test_the_checkpoint_of_a_larger_model_of_the_same_kind_is_refused(base_models, tmp_path, other):
    """It has a weight for every name in the model."""
    config = AutoConfig.from_pretrained(base_models["vit"], **other)
    AutoModelForImageClassification.from_config(config).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="does not hold the weights of this model"):
        resume.load_checkpoint_weights(vit(base_models), tmp_path)
