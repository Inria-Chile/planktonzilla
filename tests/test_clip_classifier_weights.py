"""
(c) Inria

Tests of the weights a ``ClipClassifier`` starts from.

When a Hub repo or a folder has a config and no weights file, open_clip logs a warning and
returns the architecture with random weights. A supervised run would train from those under the
name of a pretrained model, and nothing in its result would show it, so the classifier refuses
such a model. Random weights remain what an architecture with an empty ``pretrained`` asks for.

The models are small and built by the real open_clip. Nothing is downloaded.
"""

import json
import re

import huggingface_hub
import open_clip
import pytest
import torch
from safetensors.torch import save_file

from planktonzilla.clip_model import ClipClassifier

WIDTH = 32
CONFIG = {
    "model_cfg": {
        "embed_dim": 16,
        "vision_cfg": {"layers": 1, "width": WIDTH, "head_width": 16, "patch_size": 16, "image_size": 32},
        "text_cfg": {"context_length": 8, "vocab_size": 64, "width": 16, "heads": 2, "layers": 1},
    },
    "preprocess_cfg": {},
}


def write_config(folder):
    """Make ``folder`` a model in the layout of the Hub, with its config and no weights file."""
    folder.mkdir(parents=True)
    (folder / "open_clip_config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    return folder


@pytest.fixture(params=["repo_path", "name"])
def build(request):
    """Build a classifier from a model that comes with its weights, in each of the two ways to give one."""

    def build(source):
        if request.param == "repo_path":
            return ClipClassifier("ViT-B-16", "", repo_path=source, num_features=WIDTH, num_labels=3)
        return ClipClassifier(source, "", num_features=WIDTH, num_labels=3)

    return build


def test_a_folder_without_weights_is_refused(build, tmp_path):
    source = f"local-dir:{write_config(tmp_path / 'export')}"

    with pytest.raises(RuntimeError, match=re.escape(source)):
        build(source)


def test_a_hub_repo_without_weights_in_an_offline_cache_is_refused(build, tmp_path, monkeypatch):
    """What an interrupted download leaves for a compute node without network: the small config alone."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    repo, commit = tmp_path / "models--org--model", "0" * 40
    write_config(repo / "snapshots" / commit)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit, encoding="utf-8")

    with pytest.raises(RuntimeError, match="hf-hub:org/model"):
        build("hf-hub:org/model")


def test_a_folder_with_its_weights_is_built_from_them(build, tmp_path):
    folder = write_config(tmp_path / "export")
    trained = open_clip.create_model(f"local-dir:{folder}")
    save_file(trained.state_dict(), folder / "open_clip_model.safetensors")

    tower = build(f"local-dir:{folder}").model[0].state_dict()

    expected = trained.visual.state_dict()
    del expected["proj"]  # the classifier drops the projection
    assert tower.keys() == expected.keys()
    assert all(torch.equal(tower[name], tensor) for name, tensor in expected.items())


def test_a_tag_whose_weights_do_not_arrive_is_refused(monkeypatch):
    """open_clip raises for a tag it does not know or cannot download. For one that it lists without
    an address it gets an empty path, and goes on without weights; no tag of 3.3.0 is in that state."""
    monkeypatch.setattr(open_clip.factory, "download_pretrained", lambda cfg, **options: "")

    with pytest.raises(RuntimeError, match=r"ViT-B-16.*openai"):
        ClipClassifier("ViT-B-16", "openai", num_features=768, num_labels=3)


def test_an_architecture_without_a_tag_is_still_built():
    """How a smoke run asks for random weights: ``model._args_=[ViT-B-16,'']``."""
    # The smallest ViT that open_clip ships.
    model = ClipClassifier("ViT-S-32-alt", "", num_features=384, num_labels=3)

    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 224, 224)).logits
    assert logits.shape == (2, 3)
