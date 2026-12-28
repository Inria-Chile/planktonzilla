"""
(c) Inria

Tests of reading a checkpoint back into the model that wrote it, whatever names its weights were saved under.

transformers saves a ViT, a BEiT and others under the names their weights had in an older release, and `Trainer` loads
the best checkpoint of a run with `load_state_dict`, which knows only the names of today. It took the few weights whose
names had not changed and left the others as the last step had made them, with no more than a warning.

The models here are tiny, with random weights, and the images are made up. Nothing needs a network, and the run stays
on the CPU. With a version of transformers that has not renamed anything yet, all of this holds without the fix.
"""

import random

import numpy as np
import pytest
import torch
import transformers
from accelerate.state import AcceleratorState
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from huggingface_hub import DatasetCard
from hydra import compose, initialize
from PIL import Image as PILImage
from safetensors.torch import load_file
from transformers import (
    AutoModelForImageClassification,
    BeitConfig,
    ConvNextV2Config,
    Dinov2Config,
    SwinConfig,
    ViTConfig,
)

from planktonzilla import train
from planktonzilla.heads import replace_head_with_cosine
from planktonzilla.utils.saved_names import translate_saved_names

TRANSFORMER = {
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "image_size": 16,
    "patch_size": 8,
}

CONFIGS = {
    "vit": ViTConfig(**TRANSFORMER),
    "beit": BeitConfig(**TRANSFORMER, out_indices=[1], use_relative_position_bias=True),
    "swin": SwinConfig(image_size=16, patch_size=2, embed_dim=8, depths=[1, 1], num_heads=[1, 2], window_size=4),
    # The one with more than new names: a layer of its checkpoints is two layers of the model.
    "dinov2": Dinov2Config(**TRANSFORMER, use_swiglu_ffn=True),
    "convnextv2, whose names are the same": ConvNextV2Config(hidden_sizes=[8, 8], depths=[1, 1], num_stages=2),
}


@pytest.fixture(autouse=True)
def same_state_before_and_after():
    """The same random weights every time, and nothing left of them, or of the run, for the tests after these."""
    generators = (random.getstate(), np.random.get_state(), torch.get_rng_state())  # noqa: NPY002
    transformers.set_seed(0)
    yield
    random.setstate(generators[0])
    np.random.set_state(generators[1])  # noqa: NPY002
    torch.set_rng_state(generators[2])
    AcceleratorState._reset_state(reset_partial_state=True)


def build(config, head: str = "linear"):
    """A model with random weights, other ones at every call, that reads checkpoints as `train` makes it."""
    model = AutoModelForImageClassification.from_config(config)
    if head == "cosine":
        replace_head_with_cosine(model, scale=random.uniform(1, 30))
    translate_saved_names(model)
    return model


def saved_weights(model, folder) -> dict:
    model.save_pretrained(folder)
    return load_file(folder / "model.safetensors")


def same_weights(model, other) -> bool:
    expected = other.state_dict()
    return all(torch.equal(weight, expected[name]) for name, weight in model.state_dict().items())


@pytest.fixture
def transformers_log(caplog):
    """`caplog`, with what transformers logs."""
    transformers.logging.enable_propagation()
    yield caplog
    transformers.logging.disable_propagation()


@pytest.mark.parametrize("head", ["linear", "cosine"])
@pytest.mark.parametrize("kind", CONFIGS)
def test_a_model_reads_back_what_it_saves(kind, head, tmp_path, transformers_log):
    writer, reader = build(CONFIGS[kind], head), build(CONFIGS[kind], head)
    weights = saved_weights(writer, tmp_path)
    verbosity = transformers.logging.get_verbosity()
    transformers_log.clear()

    result = reader.load_state_dict(weights, strict=False)

    assert (result.missing_keys, result.unexpected_keys) == ([], [])
    assert same_weights(reader, writer)
    # Left to itself, `from_pretrained` reports a cosine head as one it had to make up in part.
    assert transformers_log.messages == []
    assert transformers.logging.get_verbosity() == verbosity


def test_a_model_inside_another_module_is_read_as_well(tmp_path):
    writer, reader = build(CONFIGS["vit"]), build(CONFIGS["vit"])
    weights = {f"inner.{name}": weight for name, weight in saved_weights(writer, tmp_path).items()}

    torch.nn.ModuleDict({"inner": reader}).load_state_dict(weights)

    assert same_weights(reader, writer)


def test_weights_are_not_rounded_to_the_dtype_the_config_names(tmp_path):
    writer = build(CONFIGS["vit"])
    # Like a base model that was published in half precision and is trained in full precision.
    reader = build(ViTConfig(**TRANSFORMER, dtype=torch.float16)).float()

    reader.load_state_dict(saved_weights(writer, tmp_path))

    assert same_weights(reader, writer)


def test_what_is_missing_or_unexpected_is_reported_and_nothing_is_made_up(tmp_path):
    writer, reader = build(ViTConfig(**TRANSFORMER | {"num_hidden_layers": 3})), build(CONFIGS["vit"])
    before = {name: weight.clone() for name, weight in reader.state_dict().items()}
    weights = {name: weight for name, weight in saved_weights(writer, tmp_path).items() if ".1." not in name}

    result = reader.load_state_dict(weights, strict=False)

    # The checkpoint lacks the second block, and has a third one that the model does not.
    assert set(result.missing_keys) == {name for name in before if ".1." in name}
    assert set(result.unexpected_keys) == {name for name in writer.state_dict() if ".2." in name}
    for name, weight in reader.state_dict().items():
        assert torch.equal(weight, before[name] if ".1." in name else writer.state_dict()[name]), name


@pytest.mark.parametrize(
    "other, weight",
    [
        pytest.param({"num_labels": 5}, r"classifier\.weight", id="a weight whose name is the same"),
        pytest.param({"intermediate_size": 8}, r"vit\.\S+(fc1|intermediate\.dense)\.weight", id="a weight with a new name"),
    ],
)
def test_a_weight_of_another_shape_is_refused(other, weight, tmp_path):
    weights = saved_weights(build(ViTConfig(**TRANSFORMER | other)), tmp_path)

    with pytest.raises(RuntimeError, match=f"size mismatch for {weight}"):
        build(CONFIGS["vit"]).load_state_dict(weights, strict=False)


@pytest.fixture
def made_up_data(monkeypatch):
    """Stands in for the dataset and its card: dark images of one class, bright ones of another."""

    def images(per_class: int) -> Dataset:
        rng = np.random.default_rng(0)
        pixels = [rng.integers(low, low + 128, (16, 16, 3), dtype=np.uint8) for low in (0, 128) for _ in range(per_class)]
        return Dataset.from_dict(
            {"image": [PILImage.fromarray(p) for p in pixels], "label": [0] * per_class + [1] * per_class},
            features=Features({"image": Image(), "label": ClassLabel(names=["copepod", "diatom"])}),
        )

    splits = DatasetDict(train=images(8), validation=images(2), test=images(2))
    card = DatasetCard("---\ndataset_info:\n  dataset_name: made up\n---\n")
    monkeypatch.setattr("planktonzilla.dataset.load_dataset", lambda *args, **kwargs: splits)
    monkeypatch.setattr(DatasetCard, "load", lambda name: card)
    monkeypatch.setattr(train, "validate_environment", lambda cfg=None: None)


def test_a_vit_trained_in_full_ends_on_its_best_checkpoint(made_up_data, monkeypatch, tmp_path, transformers_log):
    base_model, output_dir = tmp_path / "base_model", tmp_path / "run"
    AutoModelForImageClassification.from_config(CONFIGS["vit"]).save_pretrained(base_model)
    output_dir.mkdir()

    # The F1 score of each evaluation, whatever the model learned: the best of the 3 epochs of 4 steps is the second one.
    scores = iter([0.5, 0.9, 0.1, 0.0])
    build_compute_metrics = train.build_compute_metrics

    def with_scripted_f1(*args, **kwargs):
        compute_metrics = build_compute_metrics(*args, **kwargs)
        return lambda prediction: {**compute_metrics(prediction), "f1": next(scores)}

    monkeypatch.setattr(train, "build_compute_metrics", with_scripted_f1)
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(
            "train",
            overrides=[
                "model=vit-base",
                "freeze_backbone=false",
                f"model._args_=[{base_model}]",
                "img_size=16",
                f"paths.output_dir={output_dir}",
                "extras.print_config=false",
                "extras.ignore_warnings=false",
                # The same run on a machine with GPUs, where `Trainer` would multiply the batch by their number.
                "+training_arguments.use_cpu=true",
                "training_arguments.fp16=false",
                "precision=fp32",
                "training_arguments.num_train_epochs=3",
                "training_arguments.per_device_train_batch_size=4",
                "training_arguments.learning_rate=1e-2",
                "training_arguments.dataloader_num_workers=0",
                "training_arguments.dataloader_persistent_workers=false",
            ],
        )

    _, objects = train.train(cfg)

    assert objects["trainer"].state.best_model_checkpoint == str(output_dir / "checkpoint-8")
    best, last = (
        AutoModelForImageClassification.from_pretrained(output_dir / checkpoint).state_dict()
        for checkpoint in ("checkpoint-8", "checkpoint-12")
    )
    weights = objects["model"].state_dict()
    assert [name for name in weights if not torch.equal(weights[name], best[name])] == []
    assert not any(torch.equal(weights[name], last[name]) for name in weights)
    assert not [message for message in transformers_log.messages if "in the checkpoint model loaded" in message]
