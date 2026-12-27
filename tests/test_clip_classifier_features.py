"""
(c) Inria

Tests of the feature a ``ClipClassifier`` returns beside its logits (``output_hidden_states``):
the input of the classification head, which the paper's Figure 4 is drawn from and which
``planktonzilla.paper.inference.classifier_embed`` stores.

open_clip's model factory is replaced by one that builds a one-layer tower of each of the two
kinds the classifier dispatches on (open_clip's own ViT, a timm trunk), so nothing is downloaded
and the classifier is built by its own constructor.
"""

from types import SimpleNamespace

import pytest
import torch
from open_clip.timm_model import TimmModel
from open_clip.transformer import VisionTransformer
from timm.models.vision_transformer import VisionTransformer as TimmVisionTransformer
from torch import nn
from transformers.modeling_outputs import ImageClassifierOutput

from planktonzilla import open_clip_ext
from planktonzilla.clip_model import ClipClassifier

WIDTH = 32  # of both tiny towers: the size of the feature the head reads
PROJECTED = 16  # what open_clip's ViT projects to for the contrastive loss
CLASSES = 5


def vit_tower() -> nn.Module:
    return VisionTransformer(image_size=32, patch_size=16, width=WIDTH, layers=1, heads=2, mlp_ratio=2.0, output_dim=PROJECTED)


def timm_tower() -> nn.Module:
    """open_clip's wrapper of a timm model, around a one-layer ViT, without building the model it names."""
    tower = object.__new__(TimmModel)
    nn.Module.__init__(tower)
    tower.trunk = TimmVisionTransformer(img_size=32, patch_size=16, embed_dim=WIDTH, depth=1, num_heads=2, num_classes=0)
    return tower


@pytest.fixture
def factory(monkeypatch):
    """Stands in for `open_clip.create_model_and_transforms`; `factory.tower` chooses what it builds."""
    state = SimpleNamespace(tower=vit_tower, calls=[])

    def create_model_and_transforms(name, pretrained=None, **options):
        # Whether a model whose weights are missing is refused is not what these tests are about.
        options.pop("require_pretrained", None)
        state.calls.append((name, pretrained, options))
        return SimpleNamespace(visual=state.tower()), None, None

    monkeypatch.setattr(open_clip_ext, "create_model_and_transforms", create_model_and_transforms)
    return state


def classifier(factory, tower, pretrained: str = "laion2b_s32b_b82k") -> ClipClassifier:
    torch.manual_seed(0)
    factory.tower = tower
    model = ClipClassifier("ViT-B-16", pretrained, num_features=WIDTH, num_labels=CLASSES)
    return model.eval()


@pytest.fixture
def pixels() -> torch.Tensor:
    return torch.randn(3, 3, 32, 32, generator=torch.Generator().manual_seed(1))


# ----------------------------------------------------------------------------------------
# open_clip's ViT: tower, then head
# ----------------------------------------------------------------------------------------


def test_the_vit_path_returns_the_feature_the_head_reads(factory, pixels):
    model = classifier(factory, vit_tower)

    with torch.no_grad():
        output = model(pixels, output_hidden_states=True)
        tower = model.model[0](pixels)

    assert isinstance(output, ImageClassifierOutput)
    (features,) = output.hidden_states
    # The tower's output without its projection: the width of the transformer, not the size
    # of the space images and texts share.
    assert tuple(features.shape) == (3, WIDTH) and WIDTH != PROJECTED
    assert torch.equal(features, tower)
    expected = features @ model.head.weight.T + model.head.bias
    assert torch.allclose(output.logits, expected, atol=1e-6)
    assert tuple(output.logits.shape) == (3, CLASSES)
    assert output.loss is None and output.attentions is None
    assert features.std() > 0 and not torch.allclose(features[0], features[1])


def test_the_default_output_has_no_hidden_states_and_the_same_logits(factory, pixels):
    """What the `Trainer` calls: its batches carry `pixel_values` and `labels`, nothing else."""
    model = classifier(factory, vit_tower)

    with torch.no_grad():
        asked = model(pixels, output_hidden_states=True)
        default = model(pixels)
        as_the_trainer = model(pixel_values=pixels, labels=torch.tensor([0, 1, 2]))
        refused = model(pixels, output_hidden_states=False)

    for output in (default, as_the_trainer, refused):
        assert output.hidden_states is None
        assert torch.equal(output.logits, asked.logits)
        # A `ModelOutput` drops what is None: the Trainer takes its one remaining value for the logits.
        assert list(output.keys()) == ["logits"]
    assert list(asked.keys()) == ["logits", "hidden_states"]


def test_the_tuple_form(factory, pixels):
    model = classifier(factory, vit_tower)

    with torch.no_grad():
        output = model(pixels, output_hidden_states=True)
        with_features = model(pixels, output_hidden_states=True, return_dict=False)
        without = model(pixels, return_dict=False)

    assert isinstance(with_features, tuple) and len(with_features) == 4
    assert with_features[0] is None and with_features[3] is None
    assert torch.equal(with_features[1], output.logits)
    assert torch.equal(with_features[2][0], output.hidden_states[0])
    assert without[0] is None and without[2] is None and without[3] is None
    assert torch.equal(without[1], output.logits)


def test_the_feature_is_part_of_the_graph_the_logits_come_from(factory, pixels):
    """Not a second forward pass, nor a detached copy: the head is applied to this very tensor."""
    model = classifier(factory, vit_tower).train()

    output = model(pixels, output_hidden_states=True)
    (features,) = output.hidden_states
    features.retain_grad()
    output.logits.sum().backward()

    assert features.requires_grad
    # d(sum of logits)/d(feature) is the sum of the head's rows, for every image.
    assert torch.allclose(features.grad, model.head.weight.sum(dim=0).expand(3, WIDTH), atol=1e-6)


def test_the_vit_classifier_drops_the_projection_and_keeps_the_checkpoint_layout(factory):
    model = classifier(factory, vit_tower)

    assert isinstance(model.model, nn.Sequential) and model.model[0].proj is None
    assert model.head is model.model[1]
    assert (model.head.in_features, model.head.out_features) == (WIDTH, CLASSES)
    keys = list(model.state_dict())
    # What a `Trainer` checkpoint of the run holds and `load_state` reads back.
    assert keys[-2:] == ["model.1.weight", "model.1.bias"]
    assert all(key.startswith("model.0.") for key in keys[:-2])
    assert not any("proj" == key.split(".")[-1] for key in keys)


# ----------------------------------------------------------------------------------------
# A timm trunk: the head is inside it
# ----------------------------------------------------------------------------------------


def test_the_timm_path_returns_the_input_of_the_head_it_replaced(factory, pixels):
    model = classifier(factory, timm_tower)
    assert not isinstance(model.model, nn.Sequential) and isinstance(model.model, TimmVisionTransformer)

    with torch.no_grad():
        output = model(pixels, output_hidden_states=True)
        default = model(pixels)
        # The class token after the last norm: what this trunk pools to.
        pooled = model.model.forward_features(pixels)[:, 0]

    (features,) = output.hidden_states
    assert tuple(features.shape) == (3, WIDTH)
    assert torch.allclose(features, pooled, atol=1e-6)
    assert torch.allclose(output.logits, features @ model.head.weight.T + model.head.bias, atol=1e-6)
    # Asking for the feature splits the trunk's forward in two; the logits are the same.
    assert torch.allclose(output.logits, default.logits, atol=1e-6)
    assert default.hidden_states is None
    assert tuple(default.logits.shape) == (3, CLASSES)


def test_the_timm_classifier_keeps_its_head_inside_the_trunk(factory):
    model = classifier(factory, timm_tower)

    assert model.head is model.model.head
    assert (model.head.in_features, model.head.out_features) == (WIDTH, CLASSES)
    keys = list(model.state_dict())
    assert {"model.head.weight", "model.head.bias"} <= set(keys)
    assert all(key.startswith("model.") for key in keys)


# ----------------------------------------------------------------------------------------
# The weights the tower is created with
# ----------------------------------------------------------------------------------------


def test_the_tower_is_created_from_the_architecture_and_the_weights_given(factory):
    labels = {0: "a", 1: "b"}
    model = ClipClassifier(
        "ViT-L-14", "laion2b_s32b_b82k", num_features=WIDTH, num_labels=2, id2label=labels, label2id={"a": 0}
    )

    assert factory.calls == [("ViT-L-14", "laion2b_s32b_b82k", {})]
    assert (model.num_labels, model.id2label, model.label2id) == (2, labels, {"a": 0})
    assert model.name_or_path == "ViT-L-14laion2b_s32b_b82k"


def test_openai_s_weights_are_given_the_activation_they_were_trained_with(factory):
    """open_clip 3 builds the standard GELU unless told otherwise, and only warns for these weights."""
    ClipClassifier("ViT-B-16", "openai", num_features=WIDTH, num_labels=2)

    assert factory.calls == [("ViT-B-16", "openai", {"force_quick_gelu": True})]


def test_a_tower_of_an_unknown_kind_is_refused(factory):
    factory.tower = lambda: nn.Linear(4, 4)

    with pytest.raises(TypeError):
        ClipClassifier("RN50", "yfcc15m", num_features=WIDTH, num_labels=2)
