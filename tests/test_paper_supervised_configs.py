"""
(c) Inria

Tests of the paper's two supervised runs (arXiv:2606.00080, Table 6): the experiment
configurations ``paper_supervised_vit_b16`` and ``paper_supervised_vit_l14``, and what
``planktonzilla.train`` does with them before the first batch (the model it builds, the name it
gives the dataset and the run).

The values of Table 6 are written out here as the paper prints them, so a change of the
configuration or of ``planktonzilla.paper.reference`` alone fails.
"""

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from transformers import TrainingArguments

from planktonzilla import open_clip_ext, train
from planktonzilla.clip_model import ClipClassifier
from planktonzilla.paper import reference
from planktonzilla.paper.constants import MODEL_BY_KEY

REPOSITORY = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPOSITORY / "configs"

# Experiment -> the weights its classifier starts from, as open_clip names them, the size of
# the feature its head reads, and the model of the paper it is.
EXPERIMENTS = {
    "paper_supervised_vit_b16": ("ViT-B-16", "openai", 768, "supervised-vit-b-16"),
    "paper_supervised_vit_l14": ("ViT-L-14", "laion2b_s32b_b82k", 1024, "supervised-vit-l-14"),
}
# Table 6 of the paper.
TABLE_6 = {
    "input_size": 224,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "warmup_steps": 1000,
    "scheduler": "cosine",
    "max_epochs": 20,
    "weight_decay": 0.2,
}


def composed(name: str, *overrides: str):
    """`train.yaml` with the experiment selected, every interpolation resolved."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="train", overrides=[f"experiment={name}", *overrides], return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        resolved = OmegaConf.create({key: value for key, value in cfg.items() if key != "hydra"})
        OmegaConf.resolve(resolved)
        return resolved


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """`paths.root_dir` is ${oc.env:PROJECT_ROOT}; the two variables that move the data are unset."""
    monkeypatch.setenv("PROJECT_ROOT", str(REPOSITORY))
    monkeypatch.delenv("PZ_PAPER_DATA", raising=False)
    monkeypatch.delenv("PZ_PAPER_ROOT", raising=False)


# ----------------------------------------------------------------------------------------
# Table 6
# ----------------------------------------------------------------------------------------


def test_the_reference_table_is_the_paper_s():
    assert reference.TABLE_6_SUPERVISED == TABLE_6


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_experiment_has_the_hyperparameters_of_table_6(name):
    cfg = composed(name)
    arguments = cfg.training_arguments

    assert cfg.img_size == TABLE_6["input_size"]
    # One GPU: the batch of an optimisation step is the per-device batch, not accumulated.
    assert arguments.per_device_train_batch_size == TABLE_6["batch_size"]
    assert arguments.gradient_accumulation_steps == 1
    assert arguments.learning_rate == TABLE_6["learning_rate"]
    assert arguments.warmup_steps == TABLE_6["warmup_steps"]
    assert arguments.lr_scheduler_type == TABLE_6["scheduler"]
    assert arguments.num_train_epochs == TABLE_6["max_epochs"]
    # A positive max_steps would end the run before its twenty epochs.
    assert arguments.max_steps == -1
    assert arguments.weight_decay == TABLE_6["weight_decay"]


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_hyperparameters_reach_the_trainer_s_arguments(name, tmp_path):
    """The names in the YAML are fields of `TrainingArguments`, and hold the values of Table 6 there."""
    cfg = composed(name, f"paths.output_dir={tmp_path}/run")

    arguments = hydra.utils.instantiate(cfg.training_arguments)

    assert isinstance(arguments, TrainingArguments)
    assert arguments.output_dir == f"{tmp_path}/run"
    assert arguments.train_batch_size == 64 and arguments.eval_batch_size == 64
    assert arguments.learning_rate == 1e-4
    assert arguments.lr_scheduler_type.value == "cosine"
    assert arguments.warmup_steps == 1000
    assert arguments.num_train_epochs == 20 and arguments.max_steps == -1
    assert arguments.weight_decay == 0.2
    assert not (tmp_path / "run").exists(), "composing a run must not write"


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_precision_is_pinned(name, tmp_path):
    """`auto`, the default of train.yaml, picks by hardware: the record of the paper's run must not."""
    cfg = composed(name, f"paths.output_dir={tmp_path}")
    arguments = hydra.utils.instantiate(cfg.training_arguments)

    assert cfg.precision == "fp16"
    assert train.resolve_precision(cfg.precision, arguments) == "fp16"
    assert arguments.fp16 is True and arguments.bf16 is False
    assert cfg.experiment_metadata.precision == "fp16"


# ----------------------------------------------------------------------------------------
# "Model selection is based on the highest Macro-F1 score on the validation set"
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_best_epoch_by_validation_macro_f1_is_kept(name, tmp_path):
    cfg = composed(name, f"paths.output_dir={tmp_path}")
    arguments = hydra.utils.instantiate(cfg.training_arguments)

    assert arguments.metric_for_best_model == "eval_f1"
    assert arguments.greater_is_better is True
    assert arguments.load_best_model_at_end is True
    # Every epoch is evaluated and saved, so that any of the twenty can be the one kept.
    assert arguments.eval_strategy.value == "epoch" and arguments.save_strategy.value == "epoch"
    assert cfg.dataset.val_split_name == "validation" and arguments.do_eval is True
    # The best checkpoint survives the limit on saved checkpoints.
    assert arguments.save_total_limit == 2


def test_the_trainer_s_f1_is_the_macro_f1():
    """`eval_f1` is the `f1` of `compute_metrics`: the mean of the per-class F1, each class weighing the same.

    Five validation images of three classes, predicted 0, 1, 1, 1, 0: the F1 of the classes is
    1/2, 4/5 and 0. The accuracy is 3/5 and the F1 weighted by support 13/25.
    """
    predictions = SimpleNamespace(predictions=np.array([[0], [1], [1], [1], [0]]), label_ids=np.array([0, 0, 1, 1, 2]))

    metrics = train.build_compute_metrics()(predictions)

    assert metrics["f1"] == pytest.approx((1 / 2 + 4 / 5 + 0) / 3)
    assert metrics["accuracy"] == pytest.approx(3 / 5)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_test_split_is_not_read_unless_asked(name, tmp_path):
    cfg = composed(name, f"paths.output_dir={tmp_path}")
    arguments = hydra.utils.instantiate(cfg.training_arguments)
    assert cfg.eval_test is False and train.should_evaluate_test_split(cfg, arguments) is False

    final = composed(name, f"paths.output_dir={tmp_path}", "eval_test=true")
    assert train.should_evaluate_test_split(final, arguments) is True
    assert final.dataset.test_split_name == "test"


# ----------------------------------------------------------------------------------------
# The data
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_dataset_is_the_materialised_directory(name):
    cfg = composed(name)

    assert cfg.dataset._target_ == "planktonzilla.dataset.DatasetWrapper"
    assert cfg.dataset.name == f"{REPOSITORY}/data/paper/experiment"
    assert (cfg.dataset.input_column_name, cfg.dataset.label_column_name) == ("image", "label")
    assert cfg.experiment_metadata.dataset == "planktonzilla_paper"


def test_the_dataset_follows_the_directories_of_pz_paper(monkeypatch):
    """`pz_paper materialize` writes to $PZ_PAPER_DATA, else to `experiment` under $PZ_PAPER_ROOT."""
    monkeypatch.setenv("PZ_PAPER_ROOT", "/scratch/paper")
    assert composed("paper_supervised_vit_b16").dataset.name == "/scratch/paper/experiment"
    assert composed("paper_supervised_vit_l14").dataset.name == "/scratch/paper/experiment"

    monkeypatch.setenv("PZ_PAPER_DATA", "/copies/splits")
    assert composed("paper_supervised_vit_b16").dataset.name == "/copies/splits"

    monkeypatch.delenv("PZ_PAPER_ROOT")
    assert composed("paper_supervised_vit_l14").dataset.name == "/copies/splits"


def test_the_training_configuration_and_the_command_line_agree_on_the_directory(monkeypatch, tmp_path):
    from planktonzilla.paper import cli

    assert (cli.ROOT_ENV, cli.DATA_ENV) == ("PZ_PAPER_ROOT", "PZ_PAPER_DATA")
    root, data = str(tmp_path / "root"), str(tmp_path / "data")
    cases = (
        {},
        {"PZ_PAPER_ROOT": root},
        {"PZ_PAPER_DATA": data},
        {"PZ_PAPER_ROOT": root, "PZ_PAPER_DATA": data},
        # Set to nothing, as `PZ_PAPER_DATA=${SCRATCH:-}` leaves it in a job script: unset, for both.
        {"PZ_PAPER_ROOT": ""},
        {"PZ_PAPER_DATA": ""},
        {"PZ_PAPER_ROOT": "", "PZ_PAPER_DATA": ""},
        {"PZ_PAPER_ROOT": root, "PZ_PAPER_DATA": ""},
        {"PZ_PAPER_ROOT": "", "PZ_PAPER_DATA": data},
    )
    seen = set()
    for variables in cases:
        with monkeypatch.context() as patch:
            for variable, value in variables.items():
                patch.setenv(variable, value)
            written = cli.Layout(cli.default_root()).experiment
            assert Path(composed("paper_supervised_vit_b16").dataset.name) == written, variables
            seen.add(written)
    assert seen == {REPOSITORY / "data" / "paper" / "experiment", tmp_path / "root" / "experiment", tmp_path / "data"}


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_images_are_resized_and_normalised_with_the_statistics_of_clip(name):
    cfg = composed(name)

    transform = hydra.utils.instantiate(cfg.dataset.transform)
    steps = transform.transforms

    assert [type(step).__name__ for step in steps] == ["ToTensor", "Resize", "Normalize"]
    assert list(steps[1].size) == [224, 224]
    assert list(steps[2].mean) == [0.481, 0.458, 0.408] and list(steps[2].std) == [0.269, 0.261, 0.276]
    assert cfg.augmentation is None, "the paper describes no augmentation"
    # A white image: every pixel becomes (1 - mean) / std of its channel.
    from PIL import Image

    pixels = transform(Image.new("RGB", (30, 12), (255, 255, 255)))
    assert tuple(pixels.shape) == (3, 224, 224)
    expected = [(1 - 0.481) / 0.269, (1 - 0.458) / 0.261, (1 - 0.408) / 0.276]
    assert pixels.amax(dim=(1, 2)).tolist() == pytest.approx(expected, rel=1e-5)
    assert pixels.amin(dim=(1, 2)).tolist() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_loss_is_the_plain_cross_entropy(name):
    cfg = composed(name)

    assert cfg.custom_loss._target_ == "planktonzilla.loss.CrossEntropyLossHF"
    assert cfg.custom_loss.weight is None and cfg.custom_loss.label_smoothing == 0.0
    assert cfg.head_type == "linear" and cfg.freeze_backbone is False
    assert OmegaConf.to_container(cfg.peft) == {}


# ----------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "expected"), EXPERIMENTS.items())
def test_the_model_is_the_visual_tower_of_the_clip_model_the_paper_names(name, expected):
    architecture, pretrained, features, key = expected
    cfg = composed(name)

    assert cfg.model._target_ == "planktonzilla.clip_model.ClipClassifier"
    assert list(cfg.model._args_) == [architecture, pretrained]
    assert cfg.model.type == "clip"
    assert cfg.num_features == features
    assert set(cfg.model) == {"_target_", "_args_", "type"}, "every other key would be passed to the constructor"
    # The evaluation finds the experiment of a model of the paper by this name.
    assert MODEL_BY_KEY[key].source == name and MODEL_BY_KEY[key].kind == "classifier"


def test_the_feature_sizes_are_those_of_the_two_towers():
    """The head reads the tower's output without its projection: the width of the transformer."""
    import open_clip

    assert open_clip.get_model_config("ViT-B-16")["vision_cfg"]["width"] == 768
    assert open_clip.get_model_config("ViT-L-14")["vision_cfg"]["width"] == 1024
    assert open_clip.get_model_config("ViT-B-16")["vision_cfg"]["image_size"] == 224
    assert open_clip.get_model_config("ViT-L-14")["vision_cfg"]["image_size"] == 224
    # Both pairs are weights open_clip knows; the first is the one trained with QuickGELU.
    assert open_clip.get_pretrained_cfg("ViT-B-16", "openai")["quick_gelu"] is True
    assert not open_clip.get_pretrained_cfg("ViT-L-14", "laion2b_s32b_b82k").get("quick_gelu", False)


@pytest.fixture
def tiny_tower(monkeypatch):
    """open_clip's factory replaced by one that builds a one-layer ViT: nothing is downloaded."""
    from open_clip.transformer import VisionTransformer

    calls: list[tuple] = []

    def create_model_and_transforms(name, pretrained=None, **options):
        # Whether a model whose weights are missing is refused is not what these tests are about.
        options.pop("require_pretrained", None)
        calls.append((name, pretrained, options))
        visual = VisionTransformer(image_size=32, patch_size=16, width=32, layers=1, heads=2, mlp_ratio=2.0, output_dim=16)
        return SimpleNamespace(visual=visual), None, None

    monkeypatch.setattr(open_clip_ext, "create_model_and_transforms", create_model_and_transforms)
    return calls


LABELS = {0: "animalia", 1: "animalia arthropoda", 2: "chromista"}


@pytest.mark.parametrize(("name", "expected"), EXPERIMENTS.items())
def test_build_model_builds_the_classifier_of_the_experiment(name, expected, tiny_tower):
    architecture, pretrained, _, _ = expected
    cfg = composed(name, "num_features=32")

    model = train.build_model(cfg, LABELS, {label: index for index, label in LABELS.items()})

    # The OpenAI weights get the activation they were trained with; LAION's are left as they are.
    assert tiny_tower == [(architecture, pretrained, {"force_quick_gelu": True} if pretrained == "openai" else {})]
    assert isinstance(model, ClipClassifier)
    assert isinstance(model.head, torch.nn.Linear)
    assert (model.head.in_features, model.head.out_features) == (32, 3)
    assert model.num_labels == 3 and model.id2label == LABELS
    assert model.label2id == {"animalia": 0, "animalia arthropoda": 1, "chromista": 2}
    assert all(parameter.requires_grad for parameter in model.parameters()), "the backbone is fine-tuned, not frozen"
    with torch.no_grad():
        assert tuple(model(torch.zeros(2, 3, 32, 32)).logits.shape) == (2, 3)


def test_build_model_routes_a_hub_classifier_to_transformers(monkeypatch):
    import transformers

    calls: list[tuple] = []

    def from_pretrained(*arguments, **options):
        calls.append((arguments, options))
        return "the model"

    monkeypatch.setattr(transformers.AutoModelForImageClassification, "from_pretrained", staticmethod(from_pretrained))
    cfg = composed("default")
    assert cfg.model.type == "hf"

    model = train.build_model(cfg, LABELS, {label: index for index, label in LABELS.items()})

    assert model == "the model"
    ((arguments, options),) = calls
    assert arguments == ("microsoft/resnet-18",)
    assert options == {
        "ignore_mismatched_sizes": True,
        "id2label": LABELS,
        "label2id": {"animalia": 0, "animalia arthropoda": 1, "chromista": 2},
        "num_labels": 3,
    }


def test_build_model_refuses_what_it_cannot_route(tiny_tower):
    labels = {label: index for index, label in LABELS.items()}

    with pytest.raises(ValueError, match=r"Unknown cfg\.model\.type: 'timm'"):
        train.build_model(composed("paper_supervised_vit_b16", "num_features=32", "model.type=timm"), LABELS, labels)
    assert tiny_tower == []
    with pytest.raises(ValueError, match="head_type must be 'linear' or 'cosine'"):
        train.build_model(composed("paper_supervised_vit_b16", "num_features=32", "head_type=mlp"), LABELS, labels)


# ----------------------------------------------------------------------------------------
# Naming the dataset and the run
# ----------------------------------------------------------------------------------------


class Card:
    """Stands in for `huggingface_hub.DatasetCard`: a card with the metadata given, or none."""

    def __init__(self, metadata):
        self.metadata = metadata
        self.asked: list[str] = []

    def load(self, name):
        self.asked.append(name)
        if isinstance(self.metadata, Exception):
            raise self.metadata
        return SimpleNamespace(data=SimpleNamespace(to_dict=lambda: self.metadata))


def test_a_local_directory_is_named_by_its_path_and_not_looked_up(tmp_path, monkeypatch):
    """`DatasetCard.load` takes a string for a repository of the Hub and asks the Hub for it."""
    card = Card(OSError("no network"))
    monkeypatch.setattr(train, "DatasetCard", card)
    directory = tmp_path / "paper" / "experiment"
    directory.mkdir(parents=True)

    assert train.describe_dataset(str(directory)) == f"Dataset «{directory}» (local directory)."
    assert card.asked == []


def test_a_partial_copy_of_the_splits_is_named_as_such(tmp_path, caplog):
    """`pz_paper materialize --max-shards` leaves a part of every split: fine for a smoke test, and
    said in the log of a run that trains on it."""
    from planktonzilla.paper import experiment_data

    assert experiment_data.SUMMARY_FILE == "materialize.json"
    directory = tmp_path / "experiment"
    directory.mkdir()
    summary = directory / "materialize.json"

    summary.write_text(json.dumps({"written": {"train": 12}, "expected": {"train": 130}, "complete": False}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="planktonzilla.train"):
        line = train.describe_dataset(str(directory))
    assert line == f"Dataset «{directory}» (local directory, a part of its splits only)."
    (warning,) = [record.getMessage() for record in caplog.records if record.name == "planktonzilla.train"]
    assert warning.startswith(f"«{directory}» holds a part of the images of its splits")

    caplog.clear()
    for content in (json.dumps({"written": {"train": 130}, "complete": True}), "not json", json.dumps(["complete", False])):
        summary.write_text(content, encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="planktonzilla.train"):
            assert train.describe_dataset(str(directory)) == f"Dataset «{directory}» (local directory)."
    assert not [record for record in caplog.records if record.name == "planktonzilla.train"]


def test_a_hub_dataset_is_named_with_the_title_of_its_card(monkeypatch):
    card = Card({"dataset_info": {"dataset_name": "Planktonzilla"}, "license": "cc-by-nc-4.0"})
    monkeypatch.setattr(train, "DatasetCard", card)

    line = train.describe_dataset("project-oceania/planktonzilla-17M")

    assert (
        line
        == "Dataset «project-oceania/planktonzilla-17M» Planktonzilla <https://huggingface.co/datasets/project-oceania/planktonzilla-17M>."
    )
    assert card.asked == ["project-oceania/planktonzilla-17M"]


@pytest.mark.parametrize(
    "metadata",
    [
        OSError("no network"),
        ValueError("a card that cannot be parsed"),
        {},
        {"dataset_info": None},
        {"dataset_info": {"features": []}},
        # A dataset with several configurations has a list here.
        {"dataset_info": [{"config_name": "default"}, {"config_name": "holdout"}]},
    ],
)
def test_a_card_that_cannot_be_read_or_has_no_title_does_not_stop_the_run(monkeypatch, caplog, metadata):
    monkeypatch.setattr(train, "DatasetCard", Card(metadata))

    with caplog.at_level(logging.WARNING, logger="planktonzilla.train"):
        line = train.describe_dataset("org/name")

    assert line == "Dataset «org/name» <https://huggingface.co/datasets/org/name>."
    warned = [record.getMessage() for record in caplog.records if record.name == "planktonzilla.train"]
    if isinstance(metadata, Exception):
        assert warned == [
            f"The card of the dataset «org/name» could not be read ({type(metadata).__name__}); its title is left out."
        ]
    else:
        assert warned == []


def test_dataset_slug_of_a_hub_dataset_and_of_a_directory(tmp_path, monkeypatch):
    assert train.dataset_slug("project-oceania/planktonzilla_only_plankton") == "project-oceania_planktonzilla_only_plankton"
    assert train.dataset_slug("cifar10") == "cifar10"

    directory = tmp_path / "data" / "paper" / "experiment"
    directory.mkdir(parents=True)
    # Not the whole path, which would put the user's directories in the name of every run.
    assert train.dataset_slug(str(directory)) == "paper_experiment"
    assert train.dataset_slug(f"{directory}{os.sep}") == "paper_experiment"
    monkeypatch.chdir(directory.parent)
    assert train.dataset_slug("experiment") == "paper_experiment"
    assert "/" not in train.dataset_slug(str(directory)) and os.sep not in train.dataset_slug(str(directory))
