"""
(c) Inria

Tests for the cosine classification head, mixed-precision resolution, and label smoothing.

These are the three levers of the "cheap, low-risk, independently ablatable" tier of the
training-architecture work. Each defaults to the previous behaviour, so the tests pin both
that the new path works and that the old one is untouched.
"""

import copy
import logging
import os
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from hydra import compose, initialize
from hydra.errors import InstantiationException
from omegaconf import OmegaConf
from transformers import AutoModelForImageClassification, ViTConfig
from transformers.modeling_outputs import ImageClassifierOutputWithNoAttention

from planktonzilla.clip_model import ClipClassifier
from planktonzilla.heads import DEFAULT_SCALE, MAX_SCALE, CosineClassifier, fold_cosine_head, replace_head_with_cosine
from planktonzilla.train import resolve_precision, train, warn_if_label_smoothing_is_ignored

# --------------------------------------------------------------------------------------
# Cosine head
# --------------------------------------------------------------------------------------


def test_logits_are_scaled_cosine_similarity():
    """The whole point: a logit is bounded by the temperature, not by the feature norm."""
    torch.manual_seed(0)
    head = CosineClassifier(16, 5)

    small = head(torch.randn(32, 16) * 0.01)
    huge = head(torch.randn(32, 16) * 1000.0)

    for logits in (small, huge):
        assert logits.abs().max() <= head.scale + 1e-4, (
            f"a cosine logit must be bounded by the scale ({head.scale.item():.3f}), got {logits.abs().max():.3f}"
        )


def test_logits_match_the_explicit_cosine_formula():
    torch.manual_seed(0)
    head = CosineClassifier(8, 4)
    features = torch.randn(6, 8)

    expected = head.scale * F.normalize(features, dim=-1) @ F.normalize(head.weight, dim=-1).T

    torch.testing.assert_close(head(features), expected)


def test_feature_magnitude_does_not_change_the_ranking():
    """Scaling a feature vector cannot change which class wins — that is the invariance."""
    torch.manual_seed(0)
    head = CosineClassifier(16, 7)
    features = torch.randn(10, 16)

    torch.testing.assert_close(head(features).argmax(-1), head(features * 37.0).argmax(-1))


def test_head_has_no_bias():
    """A per-class bias would reintroduce the frequency-dependent offset."""
    head = CosineClassifier(8, 3)
    assert not any(name == "bias" for name, _ in head.named_parameters()), dict(head.named_parameters()).keys()


def test_scale_defaults_to_clip_temperature_and_is_learnable():
    head = CosineClassifier(8, 3)
    assert head.scale.item() == pytest.approx(DEFAULT_SCALE, rel=1e-5)
    assert head.log_scale.requires_grad


def test_scale_can_be_frozen_and_set():
    head = CosineClassifier(8, 3, scale=20.0, learnable_scale=False)
    assert head.scale.item() == pytest.approx(20.0, rel=1e-5)
    assert not head.log_scale.requires_grad


def test_scale_is_clamped():
    """CLIP clamps its learned temperature so a runaway cannot saturate the softmax."""
    head = CosineClassifier(8, 3, scale=10.0)
    with torch.no_grad():
        head.log_scale.fill_(torch.tensor(1e4).log())
    assert head.scale.item() == pytest.approx(MAX_SCALE)


def test_a_non_positive_scale_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        CosineClassifier(8, 3, scale=0.0)


def _clip_model(sequential: bool):
    """A ClipClassifier in either dispatch shape, without downloading CLIP weights."""
    model = object.__new__(ClipClassifier)
    nn.Module.__init__(model)
    if sequential:
        model.model = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 5))
    else:
        trunk = nn.Module()
        trunk.head = nn.Linear(16, 5)
        model.model = trunk
    return model


class _HFStyleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 16)
        self.classifier = nn.Linear(16, 5)


@pytest.mark.parametrize(
    ("build", "attribute"),
    [
        (lambda: _clip_model(sequential=True), "head"),
        (lambda: _clip_model(sequential=False), "head"),
        (_HFStyleModel, "classifier"),
    ],
    ids=["clip-open_clip-path", "clip-timm-path", "huggingface"],
)
def test_swap_installs_the_head_on_every_model_shape(build, attribute):
    model = build()
    head = replace_head_with_cosine(model)

    assert getattr(model, attribute) is head
    assert head.in_features == 16
    assert head.out_features == 5


def test_swap_does_not_leave_a_dead_submodule_behind():
    """`nn.Module.__setattr__` never reaches a property setter.

    Assigning to `ClipClassifier.head` would register a dead `head.*` entry in
    `state_dict()` while `.head` kept returning the original Linear — the real head
    silently left in place. `set_head` exists to avoid exactly that.
    """
    model = _clip_model(sequential=True)
    head = replace_head_with_cosine(model)

    keys = sorted(model.state_dict())
    assert not any(key.startswith("head.") for key in keys), f"stray head.* entries: {keys}"
    assert keys == ["model.0.bias", "model.0.weight", "model.1.log_scale", "model.1.weight"]
    assert model.model[1] is head, "the head inside the Sequential must be the new one"


def test_swap_keeps_the_model_runnable_and_the_label_space_intact():
    model = _clip_model(sequential=True)
    replace_head_with_cosine(model)
    assert model.model(torch.randn(4, 8)).shape == (4, 5)


def test_swap_refuses_a_model_with_no_linear_head():
    class Headless(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(8, 16)

    with pytest.raises(TypeError, match="head_type=linear"):
        replace_head_with_cosine(Headless())


def test_frozen_head_still_trains_its_weight():
    """`learnable_scale=False` freezes the temperature only, not the class weights."""
    head = CosineClassifier(8, 3, learnable_scale=False)
    head(torch.randn(4, 8)).sum().backward()

    assert head.weight.grad is not None
    assert head.log_scale.grad is None


# `from_pretrained` builds a model from its config, which says nothing of a cosine head: it puts the class weights into a
# linear head as they are. So a model is published with a linear head, which holds the normalisation and the temperature.


def _tiny_vit():
    config = ViTConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=16,
        patch_size=8,
        num_labels=50,
    )
    return AutoModelForImageClassification.from_config(config)


@pytest.mark.parametrize("scale", [2.0, 10 * MAX_SCALE], ids=["free", "clamped"])
def test_a_folded_head_predicts_the_same_classes_when_from_pretrained_has_loaded_it(tmp_path, scale):
    torch.manual_seed(0)
    trained = _tiny_vit()
    head = replace_head_with_cosine(trained, scale=scale)
    with torch.no_grad():
        # The norm of the weights differs between classes after training, and that of the features between images.
        head.weight *= torch.logspace(-1, 1, 50)[:, None]
        trained.vit.layernorm.weight.uniform_(0, 2)
        # The images of one class have similar norms, and a split can be sorted by class.
        images = torch.randn(2000, 3, 16, 16)
        images = images[trained.vit(images).last_hidden_state[:, 0].norm(dim=-1).argsort()]

    model = copy.deepcopy(trained)
    assert fold_cosine_head(model, [{"pixel_values": image, "labels": 0} for image in images], batch_size=64)
    model.save_pretrained(tmp_path)
    published, report = AutoModelForImageClassification.from_pretrained(tmp_path, output_loading_info=True)

    assert not any(report.values()), report
    with torch.no_grad():
        logits, expected = (model.eval()(images).logits for model in (published, trained))
    assert torch.equal(logits.argmax(-1), expected.argmax(-1))
    # A linear head cannot divide by the norm of the features of an image. So its logits are those of the cosine head
    # times a factor, which is the same for all classes of an image, and has the mean 1 over the images.
    factors = (logits * expected).sum(-1) / expected.square().sum(-1)
    torch.testing.assert_close(logits, factors[:, None] * expected)
    assert factors.mean().item() == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize(
    ("build", "head_type"),
    [
        (lambda: _clip_model(sequential=True), "cosine"),
        (lambda: _clip_model(sequential=False), "cosine"),
        (_tiny_vit, "linear"),
    ],
    ids=["clip-open_clip-path", "clip-timm-path", "linear-head"],
)
def test_other_models_keep_their_head(build, head_type):
    """`from_pretrained` cannot open a `ClipClassifier` with any head, and opens a linear head as it is."""
    model = build()
    if head_type == "cosine":
        replace_head_with_cosine(model)
    before = copy.deepcopy(model.state_dict())

    assert not fold_cosine_head(model, images=[], batch_size=1)

    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], weight) for name, weight in before.items())


# --------------------------------------------------------------------------------------
# Precision
# --------------------------------------------------------------------------------------


class _Args:
    def __init__(self, fp16=True, bf16=False, label_smoothing_factor=0.0):
        self.fp16 = fp16
        self.bf16 = bf16
        self.label_smoothing_factor = label_smoothing_factor


@pytest.mark.parametrize(
    ("precision", "expect_bf16", "expect_fp16"),
    [("bf16", True, False), ("fp16", False, True), ("fp32", False, False)],
)
def test_explicit_precision_wins(precision, expect_bf16, expect_fp16):
    args = _Args()
    assert resolve_precision(precision, args) == precision
    assert args.bf16 is expect_bf16
    assert args.fp16 is expect_fp16


def test_null_precision_leaves_training_arguments_untouched():
    """Full manual control: whatever training_arguments set, stands."""
    args = _Args(fp16=True, bf16=False)
    assert resolve_precision(None, args) == "unchanged"
    assert args.fp16 is True and args.bf16 is False


def test_auto_falls_back_to_fp32_without_a_gpu(monkeypatch):
    """Mixed precision on CPU buys nothing, so `auto` must not request it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = _Args()

    assert resolve_precision("auto", args) == "fp32"
    assert args.fp16 is False and args.bf16 is False


def test_auto_picks_bf16_when_the_gpu_supports_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    args = _Args()

    assert resolve_precision("auto", args) == "bf16"
    assert args.bf16 is True and args.fp16 is False


def test_auto_stays_on_fp16_for_pre_ampere_hardware(monkeypatch):
    """V100/T4 have no bf16; flipping the default outright would have broken them."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    args = _Args()

    assert resolve_precision("auto", args) == "fp16"
    assert args.fp16 is True and args.bf16 is False


def test_an_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="auto/bf16/fp16/fp32"):
        resolve_precision("float8", _Args())


# The tests above read two flags off a stand-in. A run does not train in the flags but in the mode
# its accelerator is given, so the tests below go through `train()`: the shipped configuration, the
# real `TrainingArguments` and the real `Trainer`, with a dataset and a model small enough for a CPU.


class _TwoClasses:
    """What `train()` reads of a dataset wrapper."""

    id2label, label2id, cls_num_list = {0: "a", 1: "b"}, {"a": 0, "b": 1}, [2, 2]
    val_split_name, transform = "validation", None

    def __init__(self, **config):
        rows = [{"pixel_values": torch.full((4,), float(label)), "labels": label} for label in (0, 1, 0, 1)]
        self.dataset = {"train": rows, "validation": rows}

    def prepare_datasets(self, augmentation):
        pass


class _OneLayer(nn.Module):
    """A model that notes what its forward pass computes in."""

    name_or_path = "one-layer"

    def __init__(self, *args, **config):
        super().__init__()
        self.classifier = nn.Linear(4, 2)
        self.computed_in = set()

    def forward(self, pixel_values, labels=None):
        logits = self.classifier(pixel_values)
        self.computed_in.add(logits.dtype)
        return ImageClassifierOutputWithNoAttention(logits=logits)


@pytest.fixture()
def run(tmp_path, monkeypatch, caplog):
    """Call `train()` on the CPU, and return its `Trainer` and the mode it logged.

    Unless a test says otherwise there is no GPU, the environment names no precision, and nothing
    is trained: the accelerator exists as soon as the `Trainer` does.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("ACCELERATE_MIXED_PRECISION", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    card = SimpleNamespace(data=SimpleNamespace(dataset_info={}))
    monkeypatch.setattr("planktonzilla.train.DatasetCard.load", lambda name: card)

    def run(*overrides):
        with initialize(config_path="../configs", version_base="1.3"):
            cfg = compose(
                "train",
                overrides=[
                    f"dataset._target_={__name__}._TwoClasses",
                    f"model._target_={__name__}._OneLayer",
                    "training_arguments=test_minirun",
                    "+training_arguments.use_cpu=true",
                    "training_arguments.do_train=false",
                    "training_arguments.dataloader_num_workers=0",
                    "training_arguments.dataloader_persistent_workers=false",
                    f"paths.output_dir={tmp_path}",
                    "extras.print_config=false",
                    "extras.ignore_warnings=false",
                    *overrides,
                ],
            )
        with caplog.at_level(logging.INFO):
            _, objects = train(cfg)
        return objects["trainer"], re.search(r"Mixed precision: (\w+)", caplog.text)[1]

    return run


@pytest.mark.parametrize(
    ("precision", "mode"),
    [("auto", "no"), ("bf16", "bf16"), ("fp16", "fp16"), ("fp32", "no"), ("null", "fp16")],
)
def test_a_run_trains_in_the_precision_it_logs(run, precision, mode):
    """The shipped `fp16: true` used to win over every value of the key, whatever the log said.

    With `null` it is meant to: that value leaves `training_arguments` in charge. "no" is what
    accelerate calls fp32.
    """
    trainer, logged = run(f"precision={precision}", "training_arguments.do_train=true")

    assert trainer.accelerator.mixed_precision == mode
    assert logged == ("fp32" if mode == "no" else mode)
    if mode != "fp16":  # which accelerate does not autocast on a CPU, so that the forward pass cannot show it
        assert trainer.model.computed_in == {torch.bfloat16 if mode == "bf16" else torch.float32}


@pytest.mark.parametrize(("native", "mode"), [(True, "bf16"), (False, "fp16")], ids=["ampere", "v100-or-t4"])
def test_auto_trains_in_bf16_only_where_the_gpu_has_it(run, monkeypatch, native, mode):
    """Asked without arguments, torch says that a V100 and a T4 support bf16, which they only emulate."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: native or including_emulation)

    trainer, logged = run("precision=auto")

    assert trainer.accelerator.mixed_precision == logged == mode


@pytest.mark.parametrize(("bf16", "mode"), [("true", "bf16"), ("false", "no")])
def test_null_trains_in_what_training_arguments_says(run, bf16, mode):
    """The shipped `fp16: true` is a case of `test_a_run_trains_in_the_precision_it_logs`."""
    trainer, logged = run("precision=null", "training_arguments.fp16=false", f"training_arguments.bf16={bf16}")

    assert trainer.accelerator.mixed_precision == mode
    assert logged == ("fp32" if mode == "no" else mode)


def test_training_arguments_that_set_neither_flag_take_a_precision(run):
    """A composed config refuses a key it does not have, unless it is opened."""
    trainer, logged = run("precision=bf16", "~training_arguments.fp16", "~training_arguments.bf16")

    assert trainer.accelerator.mixed_precision == logged == "bf16"


@pytest.mark.parametrize(
    ("precision", "in_environment", "mode"),
    [
        ("auto", "bf16", "no"),
        ("bf16", "fp16", "bf16"),
        ("fp16", "bf16", "fp16"),
        ("fp32", "bf16", "no"),
        ("null", "bf16", "no"),
    ],
)
def test_the_environment_does_not_decide_the_precision(run, monkeypatch, caplog, precision, in_environment, mode):
    """`TrainingArguments` goes by this variable when neither flag is set, and `accelerate launch` sets it."""
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", in_environment)

    trainer, _ = run(f"precision={precision}", "training_arguments.fp16=false")

    assert trainer.accelerator.mixed_precision == mode
    assert f"ACCELERATE_MIXED_PRECISION={in_environment} has NO effect" in caplog.text
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == in_environment, "hidden from TrainingArguments, not changed"


@pytest.mark.parametrize("in_environment", ["", "no", "bf16"])
def test_an_environment_that_asks_for_no_other_precision_is_not_reported(run, monkeypatch, caplog, in_environment):
    """`accelerate launch` sets "no" when it is not told a precision."""
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", in_environment)

    trainer, _ = run("precision=bf16")

    assert trainer.accelerator.mixed_precision == "bf16"
    assert "ACCELERATE_MIXED_PRECISION" not in caplog.text


def test_bf16_is_refused_where_there_is_none(run, monkeypatch):
    """`TrainingArguments` checks the hardware for the flags it is given. Set afterwards, bf16 went unchecked."""
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: False)

    with pytest.raises(InstantiationException, match="doesn't support bf16"):
        run("precision=bf16", "training_arguments.use_cpu=false")


# --------------------------------------------------------------------------------------
# Label smoothing
# --------------------------------------------------------------------------------------


def _out(logits):
    return ImageClassifierOutputWithNoAttention(loss=None, logits=logits, hidden_states=None)


def _losses(cls_num_list, label_smoothing):
    from planktonzilla.loss import BalancedMetaSoftmaxLoss, CrossEntropyLossHF, LDAMLoss, MaximumMarginLoss

    return {
        "cross_entropy": CrossEntropyLossHF(label_smoothing=label_smoothing),
        "ldam": LDAMLoss(cls_num_list=cls_num_list, s=1, label_smoothing=label_smoothing),
        "balanced_meta_softmax": BalancedMetaSoftmaxLoss(cls_num_list=cls_num_list, label_smoothing=label_smoothing),
        "max_margin": MaximumMarginLoss(cls_num_list=cls_num_list, s=1, label_smoothing=label_smoothing),
    }


def _default_losses(cls_num_list):
    """The same four losses built the way every existing config builds them: no smoothing kwarg."""
    from planktonzilla.loss import BalancedMetaSoftmaxLoss, CrossEntropyLossHF, LDAMLoss, MaximumMarginLoss

    return {
        "cross_entropy": CrossEntropyLossHF(),
        "ldam": LDAMLoss(cls_num_list=cls_num_list, s=1),
        "balanced_meta_softmax": BalancedMetaSoftmaxLoss(cls_num_list=cls_num_list),
        "max_margin": MaximumMarginLoss(cls_num_list=cls_num_list, s=1),
    }


def test_label_smoothing_defaults_to_off_on_every_cross_entropy_loss():
    """Existing runs must be bit-for-bit unchanged: omitting the kwarg equals passing 0.0."""
    torch.manual_seed(0)
    logits = torch.randn(8, 3)
    target = torch.randint(0, 3, (8,))
    cls_num_list = [50, 20, 5]

    explicit_zero = _losses(cls_num_list, label_smoothing=0.0)
    for name, default_ctor in _default_losses(cls_num_list).items():
        torch.testing.assert_close(explicit_zero[name](_out(logits), target), default_ctor(_out(logits), target), msg=name)


@pytest.mark.parametrize("name", ["cross_entropy", "ldam", "balanced_meta_softmax", "max_margin"])
def test_label_smoothing_changes_the_loss_when_enabled(name):
    torch.manual_seed(0)
    logits = torch.randn(8, 3)
    target = torch.randint(0, 3, (8,))
    cls_num_list = [50, 20, 5]

    off = _losses(cls_num_list, 0.0)[name](_out(logits), target)
    on = _losses(cls_num_list, 0.1)[name](_out(logits), target)

    assert not torch.isclose(off, on), f"{name}: label_smoothing=0.1 had no effect ({off} vs {on})"
    assert torch.isfinite(on)


def test_cross_entropy_smoothing_matches_torch():
    torch.manual_seed(0)
    logits = torch.randn(8, 3)
    target = torch.randint(0, 3, (8,))

    from planktonzilla.loss import CrossEntropyLossHF

    actual = CrossEntropyLossHF(label_smoothing=0.15)(_out(logits), target)
    torch.testing.assert_close(actual, F.cross_entropy(logits, target, label_smoothing=0.15))


def test_training_arguments_label_smoothing_is_reported_as_ignored(caplog):
    """`Trainer` skips its label smoother whenever compute_loss_func is set — always, here.

    A silent no-op on a knob a user deliberately turned on is exactly the failure mode this
    whole tier of work is removing.
    """
    cfg = OmegaConf.create({"custom_loss": {"_target_": "planktonzilla.loss.CrossEntropyLossHF"}})

    with caplog.at_level(logging.WARNING):
        warned = warn_if_label_smoothing_is_ignored(cfg, _Args(label_smoothing_factor=0.1))

    assert warned
    assert any("custom_loss.label_smoothing" in record.message for record in caplog.records), (
        "the warning must name the knob that actually works"
    )


def test_no_warning_when_label_smoothing_is_left_off():
    cfg = OmegaConf.create({"custom_loss": {"_target_": "planktonzilla.loss.CrossEntropyLossHF"}})
    assert not warn_if_label_smoothing_is_ignored(cfg, _Args(label_smoothing_factor=0.0))
