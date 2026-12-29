"""
(c) Inria

Tests of training with LoRA: what `pz_train model=vit-base peft=vit-base` does, from the first step to the upload.

Such a run failed in three places, each of which hid the next one. The config named layers that the ViT of recent
versions of transformers does not have. The first checkpoint could not be saved, because the config of the adapter
held a list of OmegaConf's own type. And the best checkpoint could not be loaded after the last step, because the
model was not a `PeftModel`. So most of what follows are whole runs.

They train a ViT of a few thousand random weights on images made up here. They need no network, and they stay on
the CPU.
"""

import json
import random
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import timm
import torch
import transformers
from accelerate.state import AcceleratorState
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from huggingface_hub import DatasetCard, HfApi, RepoUrl
from hydra import compose, initialize
from hydra.utils import instantiate
from omegaconf import OmegaConf
from peft import PeftModel, get_peft_model_state_dict
from PIL import Image as PILImage
from safetensors.torch import load_file, save_file
from timm.data import create_transform, resolve_data_config
from torch import nn
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.functional import to_tensor
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TimmWrapperConfig,
    Trainer,
    TrainerCallback,
    ViTConfig,
    ViTForImageClassification,
)

from planktonzilla import train
from planktonzilla.clip_model import ClipClassifier
from planktonzilla.heads import replace_head_with_cosine
from planktonzilla.resume import load_checkpoint_weights

# What the ViT calls the query and value layers: the first two in transformers 5.3 to 5.8, the others since 5.9.
QUERY_AND_VALUE = ("query", "value", "q_proj", "v_proj")

# The F1 score each evaluation of a run reports, whatever the model learned: one after each of 3 epochs, then one on
# the validation split and one on the test split. The best checkpoint is neither the first one nor the last.
F1_SCORES = (0.5, 0.9, 0.1, 0.0, 0.0)


# --------------------------------------------------------------------------------------
# Whole runs
# --------------------------------------------------------------------------------------


class Observer(TrainerCallback):
    """Notes the weights that training starts from, and the names of those it trains."""

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.start = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        self.trained = {name for name, parameter in model.named_parameters() if parameter.requires_grad}


@pytest.fixture(scope="module")
def base_model(tmp_path_factory):
    """A tiny ViT with random weights, saved where `from_pretrained` can read it.

    It has 5 classes and the images below have 2, so every run gives it a new head, as it does a real backbone.
    """
    path = tmp_path_factory.mktemp("base_model")
    config = ViTConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=16,
        patch_size=8,
        num_labels=5,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        ViTForImageClassification(config).save_pretrained(path)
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
    """`run(*overrides)`: what `pz_train model=vit-base peft=vit-base` does with these overrides, 3 epochs of 4 steps."""
    splits = {"train": made_up_images(8), "validation": made_up_images(2), "test": made_up_images(2)}
    card = DatasetCard("---\ndataset_info:\n  dataset_name: made up\n---\n")
    monkeypatch.setattr("planktonzilla.dataset.load_dataset", lambda *args, **kwargs: DatasetDict(splits))
    monkeypatch.setattr(DatasetCard, "load", lambda name: card)
    monkeypatch.setattr(train, "validate_environment", lambda cfg=None: None)

    build_compute_metrics = train.build_compute_metrics

    def with_scripted_f1(*args, **kwargs):
        compute_metrics, scores = build_compute_metrics(*args, **kwargs), iter(F1_SCORES)
        return lambda prediction: {**compute_metrics(prediction), "f1": next(scores)}

    monkeypatch.setattr(train, "build_compute_metrics", with_scripted_f1)

    def launch(*overrides):
        observer = Observer()
        monkeypatch.setattr(train, "Trainer", partial(Trainer, callbacks=[observer]))
        with initialize(config_path="../configs", version_base="1.3"):
            cfg = compose(
                "train",
                overrides=[
                    "model=vit-base",
                    "peft=vit-base",
                    f"model._args_=[{base_model}]",
                    "img_size=16",
                    f"paths.output_dir={tmp_path}",
                    "extras.print_config=false",
                    "extras.ignore_warnings=false",
                    # The same run on a machine with GPUs, where `Trainer` would multiply the batch by their number.
                    "+training_arguments.use_cpu=true",
                    "training_arguments.fp16=false",
                    "precision=fp32",
                    "training_arguments.num_train_epochs=3",
                    "training_arguments.per_device_train_batch_size=4",
                    "training_arguments.warmup_steps=1",
                    "training_arguments.learning_rate=1e-2",
                    "training_arguments.dataloader_num_workers=0",
                    "training_arguments.dataloader_persistent_workers=false",
                    *overrides,
                ],
            )
        observer.metrics, objects = train.train(cfg)
        observer.trainer = objects["trainer"]
        observer.transform = objects["data_wrapper"].transform
        return observer

    generators = (random.getstate(), np.random.get_state(), torch.get_rng_state())  # noqa: NPY002
    yield launch
    # A run seeds the global generators and fills the state accelerate keeps for the process. Both are put back, so
    # that no later test depends on having run after these.
    random.setstate(generators[0])
    np.random.set_state(generators[1])  # noqa: NPY002
    torch.set_rng_state(generators[2])
    AcceleratorState._reset_state(reset_partial_state=True)


def assert_ends_on_its_best_checkpoint(lora):
    """The adapter and the head have the weights the best checkpoint holds, not those of the last step."""
    best = Path(lora.trainer.state.best_model_checkpoint)
    assert (best.name, lora.trainer.state.global_step) == ("checkpoint-8", 12)

    weights = get_peft_model_state_dict(lora.trainer.model)
    in_the_best = load_file(best / "adapter_model.safetensors")
    in_the_last = load_file(best.with_name("checkpoint-12") / "adapter_model.safetensors")
    assert weights.keys() == in_the_best.keys() == in_the_last.keys()
    assert {"base_model.model.classifier.weight", "base_model.model.classifier.bias"} <= weights.keys()
    assert all(torch.equal(weights[name], tensor) for name, tensor in in_the_best.items())
    assert not any(torch.equal(weights[name], tensor) for name, tensor in in_the_last.items())


# `configs/model/vit-base.yaml` sets it to true. It must not freeze the adapter with the rest.
@pytest.mark.parametrize("freeze_backbone", ["true", "false"])
def test_a_run_trains_the_adapter_and_the_head_and_ends_on_its_best_checkpoint(run, base_model, freeze_backbone):
    lora = run(f"freeze_backbone={freeze_backbone}", "eval_test=true")

    model = lora.trainer.model
    assert isinstance(model, PeftModel)
    assert_ends_on_its_best_checkpoint(lora)

    layers = [name for name, _ in ViTForImageClassification.from_pretrained(base_model).named_modules()]
    adapted = [name for name in layers if name.endswith(QUERY_AND_VALUE)]
    assert len(adapted) == 4, "the query and the value of 2 blocks"
    assert lora.trained == {
        *(f"base_model.model.{layer}.lora_{half}.default.weight" for layer in adapted for half in "AB"),
        *(f"base_model.model.classifier.modules_to_save.default.{name}" for name in ("weight", "bias")),
    }
    moved = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, lora.start[name])}
    assert moved == lora.trained

    assert {"train_loss", "val_loss", "test_loss"} <= lora.metrics.keys()


def test_the_layers_can_be_chosen_on_the_command_line(run):
    """`all-linear` is every linear layer but the head, which is trained as a whole."""
    lora = run("peft.lora-1.target_modules=all-linear")

    assert_ends_on_its_best_checkpoint(lora)
    # 4 of the attention and 2 of the MLP in each of 2 blocks, with 2 matrices each. And the head: weight and bias.
    assert len(lora.trained) == 6 * 2 * 2 + 2


def test_a_run_resumes_from_the_adapter_and_the_head_of_a_checkpoint(run, tmp_path):
    run()
    checkpoint = tmp_path / "checkpoint-8"
    (tmp_path / "resumed").mkdir()

    resumed = run(f"resume_from_ckpt_path={checkpoint}", f"paths.output_dir={tmp_path / 'resumed'}")

    saved = load_file(checkpoint / "adapter_model.safetensors")
    # The file has the names of the layers without those of the wrapper and of the adapter.
    start = {name.replace(".modules_to_save", "").replace(".default", ""): resumed.start[name] for name in resumed.trained}
    assert start.keys() == saved.keys()
    assert all(torch.equal(start[name], tensor) for name, tensor in saved.items())
    # It takes only the 4 steps that were left, and trains all of the adapter and the head in them.
    assert [path.name for path in (tmp_path / "resumed").glob("checkpoint-*")] == ["checkpoint-12"]
    last = load_file(tmp_path / "resumed" / "checkpoint-12" / "adapter_model.safetensors")
    assert not any(torch.equal(last[name], tensor) for name, tensor in saved.items())
    # The checkpoint that was resumed is still the best one of the two runs.
    assert resumed.trainer.state.best_model_checkpoint == str(checkpoint)
    assert_ends_on_its_best_checkpoint(resumed)


@pytest.mark.parametrize(
    ("first", "resumed"),
    [
        ("target_modules=all-linear", "target_modules=[q_proj,query]"),
        ("target_modules=[q_proj,query]", "target_modules=all-linear"),
        # The weights have the same names and shapes, but the output of the adapter would be scaled by another factor.
        ("lora_alpha=64", "lora_alpha=16"),
        ("use_rslora=true", "use_rslora=false"),
        ("alpha_pattern={query:64,q_proj:64}", "alpha_pattern={}"),
    ],
)
def test_the_checkpoint_of_another_adapter_is_refused(run, monkeypatch, tmp_path, first, resumed):
    """An override of `peft` was not repeated. PEFT would load the weights that fit, and train on."""
    run(f"++peft.lora-1.{first}")
    monkeypatch.setattr(Trainer, "train", lambda *args, **kwargs: pytest.fail("the model was trained"))

    with pytest.raises(ValueError, match="Repeat the overrides of the run that wrote it"):
        run(f"++peft.lora-1.{resumed}", f"resume_from_ckpt_path={tmp_path / 'checkpoint-8'}")


def test_an_adapter_put_on_another_model_is_reported(run, base_model, caplog, tmp_path):
    """The checkpoint does not hold the model under the adapter, and no weight shows which it was."""
    run()
    resume = f"resume_from_ckpt_path={tmp_path / 'checkpoint-8'}"
    run(resume)
    assert "was trained on" not in caplog.text

    another = shutil.copytree(base_model, tmp_path / "another")
    run(resume, f"model._args_=[{another}]")
    assert f"was trained on «{base_model}», and this run puts it on «{another}»" in caplog.text


def test_a_run_without_an_adapter_still_freezes_the_backbone(run):
    assert run("peft=default", "freeze_backbone=true").trained == {"classifier.weight", "classifier.bias"}


@pytest.fixture
def uploaded(monkeypatch):
    """The folders that `Trainer.push_to_hub` would have sent to the Hub."""
    folders = []

    def upload_folder(*args, folder_path, **kwargs):
        folders.append(folder_path)

    # Methods of `HfApi`, which older versions of transformers import into the module of `Trainer` as functions.
    for owner in (HfApi, transformers.trainer):
        url = RepoUrl("https://huggingface.co/project-oceania/made-up")
        monkeypatch.setattr(owner, "create_repo", lambda *args, **kwargs: url, raising=False)
        monkeypatch.setattr(owner, "upload_folder", upload_folder, raising=False)
    return folders


def test_the_hub_gets_a_whole_model_with_the_weights_of_the_best_checkpoint(run, uploaded, base_model):
    """The README has users load a published model with `from_pretrained`, however it was trained."""
    lora = run("model_push_to_hub=true")

    [folder] = uploaded
    published = AutoModelForImageClassification.from_pretrained(folder)
    assert published.config.id2label == {0: "copepod", 1: "diatom"}

    def with_the_adapter_of(checkpoint):
        base = AutoModelForImageClassification.from_pretrained(base_model, num_labels=2, ignore_mismatched_sizes=True)
        return PeftModel.from_pretrained(base, Path(folder) / checkpoint)

    images = torch.rand(4, 3, 16, 16)
    with torch.no_grad():
        logits, best, last = (
            model.eval()(images).logits
            for model in (published, with_the_adapter_of("checkpoint-8"), with_the_adapter_of("checkpoint-12"))
        )
    assert Path(lora.trainer.state.best_model_checkpoint).name == "checkpoint-8"
    torch.testing.assert_close(logits, best)
    assert not torch.allclose(logits, last)


@pytest.mark.parametrize("peft", ["vit-base", "default"])
def test_the_hub_gets_a_linear_head_that_predicts_what_the_cosine_head_of_the_run_does(run, uploaded, base_model, peft):
    """`from_pretrained` builds no other. With an adapter, the trained head is in its place only after the merge."""
    # A low temperature, so that the probabilities are not all 0 or 1.
    run("head_type=cosine", "head_scale=2", f"peft={peft}", "freeze_backbone=false", "model_push_to_hub=true")

    [folder] = uploaded
    published, report = AutoModelForImageClassification.from_pretrained(folder, output_loading_info=True)
    assert not any(report.values()), report

    trained = AutoModelForImageClassification.from_pretrained(base_model, num_labels=2, ignore_mismatched_sizes=True)
    replace_head_with_cosine(trained)
    if peft == "default":
        load_checkpoint_weights(trained, Path(folder) / "checkpoint-8")
    else:
        trained = PeftModel.from_pretrained(trained, Path(folder) / "checkpoint-8")

    # From dark to bright, as the two classes are.
    images = torch.linspace(-1, 1, 512)[:, None, None, None] + torch.randn(512, 3, 16, 16) / 2
    with torch.no_grad():
        probabilities, expected = (model.eval()(images).logits.softmax(-1) for model in (published, trained))
    assert expected.argmax(-1).unique().tolist() == [0, 1]
    assert torch.equal(probabilities.argmax(-1), expected.argmax(-1))
    torch.testing.assert_close(probabilities, expected, atol=0.05, rtol=0)


# How to prepare an image for timm/convnext_tiny.fb_in1k, as the config of that model says.
OF_A_BASE_MODEL = {
    "input_size": [3, 224, 224],
    "test_input_size": [3, 288, 288],
    "interpolation": "bicubic",
    "crop_pct": 0.875,
    "test_crop_pct": 1.0,
    "crop_mode": "center",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


@pytest.fixture
def timm_model(tmp_path):
    """A tiny ViT of timm for the same images as `base_model`, in the form that such models have on the Hub."""
    path = tmp_path / "timm_model"
    path.mkdir()
    size = {"img_size": 16, "patch_size": 8, "embed_dim": 16, "depth": 2, "num_heads": 2}
    model = timm.create_model("vit_tiny_patch16_224", num_classes=5, **size)
    save_file(model.state_dict(), path / "model.safetensors")
    config = {"architecture": "vit_tiny_patch16_224", "num_classes": 5, "model_args": size, "pretrained_cfg": OF_A_BASE_MODEL}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def assert_same_pixels(prepare, transform, mode="RGB"):
    """`prepare` makes the same of an image as a run does, but for the rounding of its pixels to whole grey levels."""
    noise = np.random.default_rng(0).integers(0, 256, (50, 90, 3), dtype=np.uint8)
    picture = PILImage.fromarray(noise).convert(mode)
    grey_level = 1 / 255 / min(transform.transforms[-1].std)
    torch.testing.assert_close(prepare(picture), transform(picture.convert("RGB")), atol=1.1 * grey_level, rtol=0)


def as_the_readme_says(path):
    processor = AutoImageProcessor.from_pretrained(path)
    return lambda picture: processor(images=picture, return_tensors="pt")["pixel_values"][0]


@pytest.mark.parametrize("library", ["transformers", "timm"])
def test_the_hub_gets_the_preprocessing_of_the_run(run, uploaded, base_model, timm_model, library):
    """In a timm model, `AutoImageProcessor` found that of the base model, and in any other it found none."""
    model = {"transformers": base_model, "timm": timm_model}[library]
    plain = run("peft=default", "freeze_backbone=false", f"model._args_=[{model}]", "model_push_to_hub=true")

    [folder] = uploaded
    for path in (folder, plain.trainer.state.best_model_checkpoint):
        assert_same_pixels(as_the_readme_says(path), plain.transform)


SHIPPED_DATASETS = sorted(path.stem for path in Path(__file__).parents[1].glob("configs/dataset/*.yaml"))


@pytest.mark.parametrize("dataset", [name for name in SHIPPED_DATASETS if name != "default"])
def test_an_image_processor_describes_the_transform_of_every_shipped_dataset(dataset, tmp_path):
    with initialize(config_path="../configs", version_base="1.3"):
        transform = instantiate(compose("train", overrides=[f"dataset={dataset}", "img_size=40"]).dataset.transform)

    train.build_image_processor(transform, model=None).save_pretrained(tmp_path)

    # A run converts every image to RGB. The pixels of the second are indices into a palette.
    for mode in ("RGB", "P"):
        assert_same_pixels(as_the_readme_says(tmp_path), transform, mode)


CONVERT, RESIZE, NORMALIZE = v2.ToTensor(), v2.Resize([16, 16]), v2.Normalize([0.9] * 3, [0.2] * 3)


def test_timm_finds_the_preprocessing_of_the_run_too():
    """Also with `use_test_size=True`, as its own scripts ask. It is then a larger one for many models."""
    transform = v2.Compose([CONVERT, RESIZE, NORMALIZE])
    model = SimpleNamespace(config=TimmWrapperConfig(pretrained_cfg=OF_A_BASE_MODEL))

    assert train.build_image_processor(transform, model) is None

    for use_test_size in (False, True):
        options = resolve_data_config(pretrained_cfg=model.config.pretrained_cfg, use_test_size=use_test_size)
        assert_same_pixels(create_transform(**options), transform)


def test_a_timm_model_rounds_no_pixels_of_a_tensor(tmp_path):
    """The README recommends it, because the rounding costs some models accuracy."""
    transform = v2.Compose([CONVERT, RESIZE, NORMALIZE])
    config = TimmWrapperConfig(pretrained_cfg=OF_A_BASE_MODEL)
    train.build_image_processor(transform, SimpleNamespace(config=config))
    config.save_pretrained(tmp_path)

    noise = np.random.default_rng(0).integers(0, 256, (50, 90, 3), dtype=np.uint8)
    prepared = as_the_readme_says(tmp_path)(to_tensor(noise))

    torch.testing.assert_close(prepared, transform(PILImage.fromarray(noise)), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "steps",
    [
        [CONVERT, v2.Resize([16]), v2.CenterCrop(16), NORMALIZE],
        [CONVERT, v2.Resize([16, 16], interpolation=InterpolationMode.BICUBIC), NORMALIZE],
        [CONVERT, v2.Resize([16, 16], antialias=False), NORMALIZE],
        [CONVERT, RESIZE],
        [CONVERT, RESIZE, NORMALIZE, v2.RandomErasing()],
    ],
    ids=["crop", "bicubic", "not-antialiased", "not-normalised", "erased"],
)
def test_no_image_processor_is_better_than_one_that_does_something_else(caplog, steps):
    """`AutoImageProcessor` then fails. It would go on without a word with what a timm model has from its base model."""
    model = SimpleNamespace(config=TimmWrapperConfig(pretrained_cfg=OF_A_BASE_MODEL))

    assert train.build_image_processor(v2.Compose(steps), model) is None
    assert "pretrained_cfg" not in model.config.to_dict()
    assert train.build_image_processor(v2.Compose(steps), model=None) is None
    assert caplog.text.count("The model is saved without an image processor") == 2


@pytest.mark.parametrize(("first", "resumed"), [(5, 5), (1, 5), (5, 1)])
def test_the_model_card_of_a_resumed_run_has_each_result_under_its_heading(run, uploaded, tmp_path, first, resumed):
    """Also if the two runs report different metrics: with `eval_top_k=1` there is no top-k accuracy."""
    run(f"eval_top_k={first}")
    run(f"eval_top_k={resumed}", "model_push_to_hub=true", f"resume_from_ckpt_path={tmp_path / 'checkpoint-8'}")

    [folder] = uploaded
    lines = (Path(folder) / "README.md").read_text(encoding="utf-8").splitlines()
    headings, _, *rows = [[cell.strip() for cell in line.split("|")] for line in lines if line.startswith("|")]
    # The headings are the metrics of the resumed run.
    assert ("Top2 Accuracy" in headings) is (resumed == 5)
    assert {len(row) for row in rows} == {len(headings)}
    # Two evaluations of the first run, and one of the second, which starts `F1_SCORES` again.
    assert [row[headings.index("F1")] for row in rows] == ["0.5", "0.9", "0.5"]


# A CLIP classifier with random weights, of the smallest ViT that open_clip ships. It is trained without an adapter.
CLIP = ("model=vit-base-clip-224-openai", "model._args_=[ViT-S-32-alt,'']", "num_features=384", "img_size=224", "peft=default")


def test_a_clip_classifier_to_be_uploaded_is_refused_before_anything_is_prepared(run, monkeypatch):
    """`Trainer.push_to_hub` reads the config of the model, and this one has none: the run failed after all its training."""
    monkeypatch.setattr("planktonzilla.dataset.load_dataset", lambda *args, **kwargs: pytest.fail("the dataset was loaded"))

    with pytest.raises(ValueError, match=r"model_push_to_hub=true cannot be used with a CLIP classifier \(model.type: clip\)"):
        run(*CLIP, "model_push_to_hub=true")


def test_a_clip_classifier_that_is_not_uploaded_is_trained_and_its_checkpoints_are_kept(run, uploaded, tmp_path):
    clip = run(*CLIP)

    model = clip.trainer.model
    assert isinstance(model, ClipClassifier)
    assert (clip.trainer.state.global_step, clip.trainer.state.best_model_checkpoint) == (12, str(tmp_path / "checkpoint-8"))
    best = load_file(tmp_path / "checkpoint-8" / "model.safetensors")
    assert best.keys() == model.state_dict().keys()
    assert all(torch.equal(model.state_dict()[name], tensor) for name, tensor in best.items())
    assert uploaded == []


# --------------------------------------------------------------------------------------
# The adapter alone
# --------------------------------------------------------------------------------------


@pytest.fixture
def adapters():
    """The `peft` group of the config, as `peft=vit-base` sets it."""
    with initialize(config_path="../configs", version_base="1.3"):
        return compose("train", overrides=["peft=vit-base"]).peft


def attention(*names: str) -> nn.Module:
    """The layers of one attention block, under these names."""
    block = nn.Module()
    for name in names:
        block.add_module(name, nn.Linear(8, 8))
    return block


def hugging_face_model(*names: str) -> nn.Module:
    model = nn.Module()
    model.attention = attention(*names)
    model.classifier = nn.Linear(8, 2)
    return model


def clip_model(sequential: bool) -> ClipClassifier:
    """A `ClipClassifier` in either of its two shapes, without the weights of a CLIP."""
    model = object.__new__(ClipClassifier)
    nn.Module.__init__(model)
    visual = attention("q_proj", "k_proj", "v_proj")
    if sequential:
        model.model = nn.Sequential(visual, nn.Linear(8, 2))
    else:
        visual.head = nn.Linear(8, 2)
        model.model = visual
    return model


@pytest.mark.parametrize(
    ("build", "adapted", "head"),
    [
        (lambda: hugging_face_model("query", "key", "value"), ("attention.query", "attention.value"), "classifier"),
        (lambda: hugging_face_model("q_proj", "k_proj", "v_proj"), ("attention.q_proj", "attention.v_proj"), "classifier"),
        (lambda: clip_model(sequential=True), ("model.0.q_proj", "model.0.v_proj"), "model.1"),
        (lambda: clip_model(sequential=False), ("model.q_proj", "model.v_proj"), "model.head"),
    ],
    ids=["transformers-5.3-to-5.8", "transformers-from-5.9", "clip-open_clip-path", "clip-timm-path"],
)
def test_the_shipped_adapter_fits_every_model_shape(adapters, build, adapted, head):
    """Query and value are adapted under either name, and the head is found, trained and saved with them."""
    model = train.add_adapter(build(), adapters)

    trained = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trained == {
        *(f"base_model.model.{layer}.lora_{half}.default.weight" for layer in adapted for half in "AB"),
        *(f"base_model.model.{head}.modules_to_save.default.{name}" for name in ("weight", "bias")),
    }
    assert {f"base_model.model.{head}.weight", f"base_model.model.{head}.bias"} <= get_peft_model_state_dict(model).keys()


def test_several_adapters_are_refused(adapters):
    """`Trainer` would load only the first of them from the best checkpoint."""
    two = OmegaConf.create({"lora-1": adapters["lora-1"], "lora-2": adapters["lora-1"]})

    with pytest.raises(ValueError, match="trains one adapter, but `peft` describes 2: lora-1, lora-2"):
        train.add_adapter(hugging_face_model("q_proj", "v_proj"), two)
