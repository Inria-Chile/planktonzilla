"""
(c) Inria

Tests for the validation of the contrastive CLIP pretraining path.

``planktonzilla.clip_train.train.evaluate`` replaces upstream's retrieval scores by a
classification over the distinct captions of the validation set. Its ``val_f1`` is "the
validation Macro-F1" the paper selects each of its four checkpoints by (arXiv:2606.00080,
section 3.1), so these tests pin what that number is, on a model without weights whose every
prediction is known, and what the launch installs of this project in upstream's training.
"""

import json
import logging
import runpy
import sys
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

import open_clip.transform
import open_clip_train.main
import open_clip_train.train
import pytest
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torchvision.transforms import TrivialAugmentWide

from planktonzilla.clip_train import train as clip_train
from planktonzilla.clip_train.main import _patch_upstream

# Imported here, and not by the first launch a test makes: the module keeps upstream's own transform as it
# finds it when it is imported, which has to be before any test writes in upstream.
from planktonzilla.open_clip_ext.transform import image_transform as planktonzilla_image_transform

VAL_DATA = "/data/clip/validation/shard_{00000..00002}.tar"
# The places of upstream a launch writes in.
REPLACED = (
    (open_clip_train.main, "evaluate"),
    (open_clip_train.train, "evaluate"),
    (open_clip.transform, "image_transform"),
)


class BagOfTokensClip(torch.nn.Module):
    """A CLIP with nothing to learn: a caption is the sum of the vectors of its tokens, an image its own features."""

    def __init__(self, token_vectors):
        super().__init__()
        self.token_vectors = token_vectors

    def encode_text(self, tokens):
        return self.token_vectors[tokens].sum(dim=1)

    def forward(self, images, texts):
        return {"image_features": images, "text_features": self.encode_text(texts), "logit_scale": torch.tensor(1.0)}


class Wrapped(torch.nn.Module):
    """What DistributedDataParallel is to evaluate: a module that holds the model, and must not be called."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, images, texts):
        raise AssertionError("the wrapped model was called: on rank 0 alone it waits for the other ranks")


@dataclass
class Loader:
    """What evaluate reads of a loader: its batches, and the number of samples it announces."""

    batches: list
    num_samples: int

    def __iter__(self):
        return iter(self.batches)


def _args(checkpoint_path, **changes):
    """The arguments of upstream evaluate reads, for the master rank of a run that keeps its logs."""
    values = {
        "device": "cpu",
        "precision": "fp32",
        "val_frequency": 1,
        "epochs": 2,
        "rank": 0,
        "save_logs": True,
        "checkpoint_path": str(checkpoint_path),
        "wandb": False,
        "val_data": VAL_DATA,
    }
    return SimpleNamespace(**{**values, **changes})


def _batches(images, captions, batch_size):
    return [
        (images[start : start + batch_size], captions[start : start + batch_size])
        for start in range(0, len(captions), batch_size)
    ]


def _three_class_validation(announced=10, batch_size=4):
    """Ten samples of three captions, of which the model gets seven right.

    Token 0 pads and counts for nothing; the three captions are the tokens 1, 2 and 3, each
    with its own axis. An image is given the vector of the caption the model is to take it
    for, so the confusion is the one written here: of the four images of caption 1 one is
    taken for 2 and one for 3, and of the three of caption 2 one is taken for 1.
    """
    model = BagOfTokensClip(torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    truth = torch.tensor([3, 1, 2, 1, 3, 2, 1, 2, 1, 3])
    taken_for = torch.tensor([3, 1, 2, 2, 3, 1, 3, 2, 1, 3])
    captions = torch.stack([truth, torch.zeros_like(truth)], dim=1)
    images = model.encode_text(torch.stack([taken_for, torch.zeros_like(taken_for)], dim=1))
    return model, {"val": SimpleNamespace(dataloader=Loader(_batches(images, captions, batch_size), announced))}


@pytest.fixture()
def launch_overrides(monkeypatch):
    """Install this project's overrides in upstream as a launch does, and take them out after the test."""
    for module, name in REPLACED:
        monkeypatch.setattr(module, name, getattr(module, name))
    _patch_upstream()


# --------------------------------------------------------------------------------------
# The scores
# --------------------------------------------------------------------------------------


def test_the_scores_are_macro_averages_over_the_distinct_captions(tmp_path):
    """The selection score is a macro average: a micro one, or one over samples, would rank the epochs otherwise."""
    model, data = _three_class_validation()

    metrics = clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))

    # Per caption: precision 2/3, 2/3, 3/4; recall 2/4, 2/3, 3/3; F1 4/7, 2/3, 6/7.
    assert metrics["val_precision"] == pytest.approx(float(Fraction(25, 36)))
    assert metrics["val_recall"] == pytest.approx(float(Fraction(13, 18)))
    assert metrics["val_f1"] == pytest.approx(float(Fraction(44, 63)))
    assert metrics["num_samples"] == 10
    assert metrics["epoch"] == 1


@pytest.mark.parametrize("batch_size", [1, 3, 10])
def test_the_scores_do_not_depend_on_how_the_samples_are_batched(tmp_path, batch_size):
    """A class is a caption of the whole split: scores computed per batch would change with the batch size."""
    model, data = _three_class_validation(batch_size=batch_size)

    metrics = clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))

    assert metrics["val_f1"] == pytest.approx(float(Fraction(44, 63)))


def test_the_scores_are_those_of_comparing_every_sample_with_every_caption(tmp_path):
    """The classes are now found without the samples x captions x tokens comparison: the scores must not have moved."""
    generator = torch.Generator().manual_seed(0)
    # 23 lineages of up to six names, padded to the context length, some sharing all but their last name.
    lineages = torch.zeros(23, 77, dtype=torch.int64)
    for row, length in enumerate(torch.randint(1, 7, (23,), generator=generator)):
        lineages[row, :length] = torch.randint(1, 50, (int(length),), generator=generator)
    lineages[1] = lineages[0]
    lineages[1, 6] = 7
    captions = lineages[torch.randint(0, 23, (300,), generator=generator)]
    images = torch.randn(300, 16, generator=generator)
    model = BagOfTokensClip(torch.randn(50, 16, generator=generator))
    data = {"val": SimpleNamespace(dataloader=Loader(_batches(images, captions, 64), 300))}

    metrics = clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))

    classes = torch.unique(captions, dim=0)
    # How evaluate found the class of a sample before: 16 GB for the validation split of the paper.
    targets = (captions.unsqueeze(1) == classes.unsqueeze(0)).all(dim=-1).to(torch.int64).argmax(dim=1)
    class_features = model.encode_text(classes)
    similarities = (images / images.norm(dim=-1, keepdim=True)) @ (class_features / class_features.norm(dim=-1, keepdim=True)).T
    predictions = similarities.argmax(dim=1)
    assert len(classes) > 2, "the captions drawn make a classification"
    assert 0 < f1_score(targets, predictions, average="macro", zero_division=0) < 1, "neither all right nor all wrong"
    for name, score in (("val_precision", precision_score), ("val_recall", recall_score), ("val_f1", f1_score)):
        assert metrics[name] == pytest.approx(score(targets, predictions, average="macro", zero_division=0), abs=1e-12)


def test_the_model_is_evaluated_without_its_distributed_wrapper(tmp_path):
    """Only rank 0 validates: a forward through DistributedDataParallel there blocks the job after the first epoch."""
    model, data = _three_class_validation()

    metrics = clip_train.evaluate(Wrapped(model), data, epoch=1, args=_args(tmp_path))

    assert metrics["val_f1"] == pytest.approx(float(Fraction(44, 63)))


# --------------------------------------------------------------------------------------
# results.jsonl
# --------------------------------------------------------------------------------------


def test_each_validated_epoch_adds_one_line_of_scores_to_results_jsonl(tmp_path):
    """results.jsonl is all the selection of a checkpoint reads: a line overwritten or a key renamed breaks it."""
    model, data = _three_class_validation()

    clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))
    clip_train.evaluate(model, data, epoch=2, args=_args(tmp_path))

    lines = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["epoch"] for line in lines] == [1, 2]
    assert set(lines[0]) == {"clip_val_loss", "val_precision", "val_recall", "val_f1", "epoch", "num_samples"}
    assert lines[0]["val_f1"] == pytest.approx(float(Fraction(44, 63)))


@pytest.mark.parametrize(
    ("val_frequency", "epoch", "validated"),
    [(1, 1, True), (2, 1, False), (2, 2, True), (2, 5, True), (0, 5, False)],
)
def test_validation_runs_every_val_frequency_epochs_and_after_the_last_one(tmp_path, val_frequency, epoch, validated):
    """An epoch that is saved and not validated cannot be selected: the last one is always validated."""
    model, data = _three_class_validation()

    metrics = clip_train.evaluate(model, data, epoch=epoch, args=_args(tmp_path, val_frequency=val_frequency, epochs=5))

    assert bool(metrics) is validated
    assert (tmp_path / "results.jsonl").exists() is validated


def test_only_the_master_rank_validates(tmp_path):
    """Every rank calls evaluate: 64 of them reading the split and appending to one file would spoil the scores."""
    data = {"val": SimpleNamespace(dataloader=Loader(batches=None, num_samples=10))}

    metrics = clip_train.evaluate(BagOfTokensClip(torch.eye(4)), data, epoch=1, args=_args(tmp_path, rank=1))

    assert metrics == {}
    assert not (tmp_path / "results.jsonl").exists()


# --------------------------------------------------------------------------------------
# Shards that cannot be read
# --------------------------------------------------------------------------------------


def test_a_validation_that_reads_no_sample_says_which_shards_it_looked_for(tmp_path):
    """The authors' launcher named a directory no exporter writes; the job then died on an empty torch.cat."""
    data = {"val": SimpleNamespace(dataloader=Loader(batches=[], num_samples=10))}

    with pytest.raises(RuntimeError, match="No validation sample") as failure:
        clip_train.evaluate(BagOfTokensClip(torch.eye(4)), data, epoch=1, args=_args(tmp_path))

    assert VAL_DATA in str(failure.value)
    assert not (tmp_path / "results.jsonl").exists()


def test_a_validation_over_fewer_samples_than_announced_is_reported(tmp_path, caplog):
    """Upstream skips a shard it cannot read: the scores of that epoch are over another set, and must say so."""
    model, data = _three_class_validation(announced=12)

    with caplog.at_level(logging.WARNING, logger=clip_train.__name__):
        clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))

    (warning,) = [record.getMessage() for record in caplog.records if record.name == clip_train.__name__]
    assert "Read 10 validation samples where 12 are announced" in warning


@pytest.mark.parametrize("announced", [10, 0])
def test_a_complete_validation_is_not_reported(tmp_path, caplog, announced):
    """A warning at every epoch of every run would hide the one that matters; 0 is upstream's "not announced"."""
    model, data = _three_class_validation(announced=announced)

    with caplog.at_level(logging.WARNING, logger=clip_train.__name__):
        clip_train.evaluate(model, data, epoch=1, args=_args(tmp_path))

    assert not [record for record in caplog.records if record.name == clip_train.__name__]


# --------------------------------------------------------------------------------------
# What a launch replaces of upstream
# --------------------------------------------------------------------------------------


def test_a_launch_replaces_the_validation_and_the_training_transform_and_nothing_else(monkeypatch):
    """The training loop has to stay upstream's: a replaced step would be a recipe the paper did not run."""
    modules = (open_clip_train.main, open_clip_train.train, open_clip.transform)
    for module, name in REPLACED:
        monkeypatch.setattr(module, name, None)
    before = {module: dict(vars(module)) for module in modules}

    _patch_upstream()

    changed = {
        (module.__name__, name)
        for module in modules
        for name, value in vars(module).items()
        if before[module].get(name) is not value
    }
    assert changed == {(module.__name__, name) for module, name in REPLACED}
    assert open_clip_train.main.evaluate is clip_train.evaluate
    assert open_clip_train.train.evaluate is clip_train.evaluate
    assert open_clip.transform.image_transform is planktonzilla_image_transform


@pytest.mark.parametrize(("returned", "status"), [(-1, 1), (None, 0)])
def test_the_module_run_as_a_script_exits_with_what_upstream_made_of_the_run(launch_overrides, monkeypatch, returned, status):
    """Upstream returns -1 for a run it refuses, e.g. one that exists: exit 0 there tells SLURM the model is trained."""
    monkeypatch.setattr(open_clip_train.main, "main", lambda args=None: returned)
    # Run as `python -m planktonzilla.clip_train.main` runs it: not yet imported.
    monkeypatch.delitem(sys.modules, "planktonzilla.clip_train.main")

    with pytest.raises(SystemExit) as finished:
        runpy.run_module("planktonzilla.clip_train.main", run_name="__main__")

    assert finished.value.code == status


def test_the_training_images_are_not_augmented_unless_asked(launch_overrides):
    """The paper names no augmentation: TrivialAugment on by default would train another recipe than Table 5."""
    transform = open_clip.transform.image_transform_v2(open_clip.transform.PreprocessCfg(), is_train=True, aug_cfg={})

    assert not [step for step in transform.transforms if isinstance(step, TrivialAugmentWide)]


def test_trivial_augment_is_applied_to_the_training_images_when_asked(launch_overrides):
    """`clip_pretrain.aug_cfg={trivial_augment:true}` has to reach the training transform, and it alone."""
    asked = {"trivial_augment": True}

    training = open_clip.transform.image_transform_v2(open_clip.transform.PreprocessCfg(), is_train=True, aug_cfg=asked)
    validation = open_clip.transform.image_transform_v2(open_clip.transform.PreprocessCfg(), is_train=False, aug_cfg=asked)

    assert [step for step in training.transforms if isinstance(step, TrivialAugmentWide)]
    assert not [step for step in validation.transforms if isinstance(step, TrivialAugmentWide)]
