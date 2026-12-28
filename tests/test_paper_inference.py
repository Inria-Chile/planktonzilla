"""
(c) Inria

Tests of the model passes of the paper's evaluation (planktonzilla.paper.inference).

No weights and no network: the CLIP model is a stub whose two towers are fixed random
projections, so that every feature and every prediction can be recomputed here with numpy, and
one test runs a real, randomly initialised ``open_clip`` model of a few thousand parameters to
check that the calls match the library's interface.
"""

import errno
import json
import zipfile
from pathlib import Path

import numpy as np
import open_clip
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from planktonzilla import open_clip_ext
from planktonzilla.clip_model import ClipClassifier
from planktonzilla.paper import inference
from planktonzilla.paper.constants import ZERO_SHOT_PROMPT
from planktonzilla.paper.inference import (
    Embeddings,
    candidate_mask,
    class_prompts,
    classifier_embed,
    clip_embed,
    encode_classes,
    load_clip,
    load_state,
    mean_feature,
    open_archive,
    read_array,
    resolve_device,
    save_array,
    zero_shot_from_features,
)

CLASS_NAMES = [
    "animalia arthropoda copepoda",
    "animalia arthropoda copepoda calanoida",
    "animalia chaetognatha",
    "chromista myzozoa dinophyceae",
    "chromista ochrophyta bacillariophyceae",
    "plantae chlorophyta",
]
SIDE = 8  # the stub transform resizes every image to SIDE x SIDE
TOKENS = 64


class StubClip(nn.Module):
    """A CLIP model reduced to two fixed random projections."""

    def __init__(self, dim: int = 16, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.image_proj = nn.Parameter(torch.randn(3 * SIDE * SIDE, dim, generator=generator), requires_grad=False)
        self.text_proj = nn.Parameter(torch.randn(TOKENS, dim, generator=generator), requires_grad=False)

    def encode_image(self, pixel_values):
        return pixel_values.flatten(1).to(self.image_proj.dtype) @ self.image_proj

    def encode_text(self, tokens):
        return tokens.to(self.text_proj.dtype) @ self.text_proj


def stub_preprocess(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB").resize((SIDE, SIDE)), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def stub_tokenizer(texts: list[str]) -> torch.Tensor:
    """A bag of bytes: different texts give different rows."""
    out = torch.zeros(len(texts), TOKENS)
    for row, text in enumerate(texts):
        for position, byte in enumerate(text.encode("utf-8")):
            out[row, (byte * 7 + position) % TOKENS] += 1.0
    return out


class RecordingTokenizer:
    """The stub tokenizer, remembering the texts it was given."""

    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts.extend(texts)
        return stub_tokenizer(texts)


def make_samples(count: int = 12, seed: int = 0, with_rows: bool = True) -> list[dict]:
    """Images of several sizes, in colour and in grey, with labels and positions that are not sorted."""
    rng = np.random.default_rng(seed)
    samples = []
    for index in range(count):
        height, width = (int(value) for value in rng.integers(9, 20, size=2))
        if index % 3 == 0:
            image = Image.fromarray(rng.integers(0, 256, size=(height, width), dtype=np.uint8), mode="L")
        else:
            image = Image.fromarray(rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8), mode="RGB")
        sample = {"image": image, "label": int(rng.integers(0, len(CLASS_NAMES)))}
        if with_rows:
            sample["row_idx"] = 1000 - 7 * index
        samples.append(sample)
    return samples


def direct_features(model: StubClip, samples: list[dict]) -> np.ndarray:
    pixels = np.stack([stub_preprocess(sample["image"]).numpy().reshape(-1) for sample in samples])
    return pixels @ model.image_proj.numpy()


def direct_text_features(model: StubClip, texts: list[str]) -> np.ndarray:
    text = stub_tokenizer(texts).numpy() @ model.text_proj.numpy()
    return text / np.linalg.norm(text, axis=1, keepdims=True)


def direct_predictions(features: np.ndarray, text: np.ndarray, allowed=None) -> np.ndarray:
    """Most similar class text among the allowed ones, in double precision."""
    unit = features.astype(np.float64) / np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)
    similarity = unit @ text.astype(np.float64).T
    if allowed is not None:
        forbidden = np.setdiff1d(np.arange(text.shape[0]), allowed)
        similarity[:, forbidden] = -np.inf
    return similarity.argmax(axis=1)


@pytest.fixture
def model() -> StubClip:
    return StubClip()


@pytest.fixture
def samples() -> list[dict]:
    return make_samples()


# --------------------------------------------------------------------------------------
# Class texts
# --------------------------------------------------------------------------------------


def test_the_prompt_of_the_published_numbers():
    assert ZERO_SHOT_PROMPT == "a photo of a {label}"
    assert class_prompts(["animalia arthropoda"]) == ["a photo of a animalia arthropoda"]


def test_no_template_gives_the_bare_class_name():
    assert class_prompts(CLASS_NAMES, None) == CLASS_NAMES
    assert class_prompts(CLASS_NAMES, "") == CLASS_NAMES
    assert class_prompts(["x y"], "an image of {label}.") == ["an image of x y."]


def test_encode_classes_tokenizes_the_prompts_and_normalises(model):
    tokenizer = RecordingTokenizer()

    text = encode_classes(model, tokenizer, CLASS_NAMES, device="cpu")

    assert tokenizer.texts == [f"a photo of a {name}" for name in CLASS_NAMES]
    assert text.dtype == torch.float32 and tuple(text.shape) == (len(CLASS_NAMES), 16)
    np.testing.assert_allclose(text.numpy(), direct_text_features(model, tokenizer.texts), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(text.numpy(), axis=1), 1.0, rtol=1e-6)


def test_encode_classes_without_a_template_encodes_the_lineage_itself(model):
    tokenizer = RecordingTokenizer()

    text = encode_classes(model, tokenizer, CLASS_NAMES, prompt_template=None, device="cpu")

    assert tokenizer.texts == CLASS_NAMES
    np.testing.assert_allclose(text.numpy(), direct_text_features(model, CLASS_NAMES), rtol=1e-5, atol=1e-6)
    with_prompt = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu").numpy()
    assert not np.allclose(text.numpy(), with_prompt, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 4, 5])
def test_encode_classes_in_batches_is_the_same(model, batch_size):
    """Batches of 5 leave one class for the last one."""
    whole = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu")
    tokenizer = RecordingTokenizer()
    in_batches = encode_classes(model, tokenizer, CLASS_NAMES, device="cpu", batch_size=batch_size)

    assert len(tokenizer.texts) == len(CLASS_NAMES)
    np.testing.assert_allclose(in_batches.numpy(), whole.numpy(), rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------------------
# Candidate sets
# --------------------------------------------------------------------------------------


def test_candidate_mask_allows_the_given_classes_only():
    mask = candidate_mask(6, [4, 1, 4])
    assert mask.tolist() == [float("-inf"), 0.0, float("-inf"), float("-inf"), 0.0, float("-inf")]
    assert candidate_mask(6, np.array([0, 5])).tolist() == [0.0] + [float("-inf")] * 4 + [0.0]


def test_candidate_mask_of_none_allows_every_class():
    assert candidate_mask(4, None).tolist() == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("allowed", "message"),
    [([], "empty candidate set"), ([0, 6], r"must be in \[0, 6\)"), ([-1, 2], r"must be in \[0, 6\)")],
)
def test_candidate_sets_are_validated(allowed, message):
    """An empty set would predict class 0 everywhere and a negative index would wrap around."""
    with pytest.raises(ValueError, match=message):
        candidate_mask(6, allowed)
    features = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        zero_shot_from_features(features, np.ones((6, 3), dtype=np.float32), allowed)


# --------------------------------------------------------------------------------------
# CLIP pass
# --------------------------------------------------------------------------------------


def test_clip_embed_returns_the_raw_image_features_in_dataset_order(model, samples):
    result = clip_embed(model, stub_preprocess, samples, batch_size=5, num_workers=0, device="cpu", progress=False)

    expected = direct_features(model, samples)
    assert result.features.dtype == np.float32 and result.features.shape == (12, 16)
    np.testing.assert_allclose(result.features, expected, rtol=1e-5, atol=1e-5)
    assert result.labels.tolist() == [sample["label"] for sample in samples]
    assert result.labels.dtype == np.int64
    assert result.row_idx.tolist() == [sample["row_idx"] for sample in samples]
    assert result.predictions == {}
    # Stored as the image tower returned them: the notebook's features are not unit vectors either.
    assert not np.allclose(np.linalg.norm(result.features, axis=1), 1.0, atol=0.1)


def test_clip_embed_predicts_the_most_similar_class_text(model, samples):
    text = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu")

    result = clip_embed(
        model, stub_preprocess, samples, text_features=text, batch_size=4, num_workers=0, device="cpu", progress=False
    )

    expected = direct_predictions(direct_features(model, samples), text.numpy())
    assert list(result.predictions) == ["all"]
    assert result.predictions["all"].tolist() == expected.tolist()
    assert result.predictions["all"].dtype == np.int64
    assert len(set(expected.tolist())) > 1, "a stub that always predicts the same class tests nothing"


def test_clip_embed_serves_several_candidate_sets_in_one_pass(model, samples):
    text = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu")
    features = direct_features(model, samples)
    unrestricted = direct_predictions(features, text.numpy())
    # A set that leaves out the class most samples are given: the mask must change predictions.
    favourite = int(np.bincount(unrestricted).argmax())
    others = [index for index in range(len(CLASS_NAMES)) if index != favourite]
    candidates = {"all": None, "others": others, "pair": np.array([favourite, others[0]])}

    result = clip_embed(
        model, stub_preprocess, samples, text_features=text, candidates=candidates, num_workers=0, device="cpu", progress=False
    )

    assert set(result.predictions) == {"all", "others", "pair"}
    assert result.predictions["all"].tolist() == unrestricted.tolist()
    assert result.predictions["others"].tolist() == direct_predictions(features, text.numpy(), others).tolist()
    assert result.predictions["pair"].tolist() == direct_predictions(features, text.numpy(), [favourite, others[0]]).tolist()
    assert favourite not in result.predictions["others"]
    assert set(result.predictions["pair"].tolist()) <= {favourite, others[0]}
    assert result.predictions["others"].tolist() != unrestricted.tolist()


def test_the_batch_size_does_not_change_the_result(model, samples):
    text = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu")
    options = {"text_features": text, "num_workers": 0, "device": "cpu", "progress": False}

    one_batch = clip_embed(model, stub_preprocess, samples, batch_size=64, **options)
    small_batches = clip_embed(model, stub_preprocess, samples, batch_size=5, **options)

    # Up to the rounding of single precision, which differs between batch sizes on some processors.
    np.testing.assert_allclose(small_batches.features, one_batch.features, rtol=1e-5, atol=1e-5)
    assert small_batches.predictions["all"].tolist() == one_batch.predictions["all"].tolist()
    assert small_batches.row_idx.tolist() == one_batch.row_idx.tolist()


def test_the_transform_of_a_clip_model_is_given_the_image_as_stored(model, samples):
    """It converts to RGB itself, after its resizing. A classifier's is given RGB images, as in training."""
    transform = RecordingTransform()

    clip_embed(model, transform, samples, batch_size=5, num_workers=0, device="cpu", progress=False)

    assert transform.modes == [sample["image"].mode for sample in samples]
    assert set(transform.modes) == {"L", "RGB"}


def test_a_clip_model_left_in_training_mode_is_run_as_for_evaluation(samples):
    class WithDropout(StubClip):
        def encode_image(self, pixel_values):
            return nn.functional.dropout(super().encode_image(pixel_values), 0.5, self.training)

    left_training = WithDropout().train()

    result = clip_embed(left_training, stub_preprocess, samples, num_workers=0, device="cpu", progress=False)

    np.testing.assert_allclose(result.features, direct_features(StubClip(), samples), rtol=1e-5, atol=1e-5)


def test_limit_keeps_the_first_samples(model, samples):
    result = clip_embed(model, stub_preprocess, samples, limit=5, num_workers=0, device="cpu", progress=False)

    assert len(result) == 5
    assert result.row_idx.tolist() == [sample["row_idx"] for sample in samples[:5]]
    np.testing.assert_allclose(result.features, direct_features(model, samples[:5]), rtol=1e-5, atol=1e-5)
    whole = clip_embed(model, stub_preprocess, samples, limit=99, num_workers=0, device="cpu", progress=False)
    assert len(whole) == len(samples)


def test_a_split_without_positions_has_no_row_idx(model):
    result = clip_embed(model, stub_preprocess, make_samples(4, with_rows=False), num_workers=0, device="cpu", progress=False)
    assert result.row_idx is None and len(result) == 4


def test_an_empty_split_is_refused(model):
    with pytest.raises(ValueError, match="The split is empty"):
        clip_embed(model, stub_preprocess, [], num_workers=0, device="cpu", progress=False)


def test_a_real_open_clip_model_runs_on_the_cpu_in_single_precision():
    """The notebook's helper fails here (it asks for mixed precision on the CPU, which is bfloat16)."""
    from open_clip.model import CLIP, CLIPTextCfg, CLIPVisionCfg

    torch.manual_seed(0)
    real = CLIP(
        embed_dim=16,
        vision_cfg=CLIPVisionCfg(layers=1, width=32, head_width=16, patch_size=16, image_size=32),
        text_cfg=CLIPTextCfg(context_length=77, vocab_size=49408, width=32, heads=2, layers=1),
    ).eval()
    preprocess = open_clip.image_transform(32, is_train=False)
    samples = make_samples(6, seed=3)

    text = encode_classes(real, open_clip.SimpleTokenizer(), CLASS_NAMES, device="cpu")
    result = clip_embed(real, preprocess, samples, text_features=text, num_workers=0, device="cpu", progress=False)

    with torch.no_grad():
        expected = real.encode_image(torch.stack([preprocess(sample["image"]) for sample in samples])).numpy()
    assert result.features.dtype == np.float32
    np.testing.assert_allclose(result.features, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(text.numpy(), axis=1), 1.0, rtol=1e-5)
    assert result.predictions["all"].tolist() == direct_predictions(expected, text.numpy()).tolist()


# --------------------------------------------------------------------------------------
# Predictions from stored features
# --------------------------------------------------------------------------------------


def test_predictions_from_stored_features_are_those_of_the_pass(model, samples):
    text = encode_classes(model, stub_tokenizer, CLASS_NAMES, device="cpu")
    present = np.unique([sample["label"] for sample in samples])
    candidates = {"all": None, "present": present, "two": [1, 3]}
    result = clip_embed(
        model, stub_preprocess, samples, text_features=text, candidates=candidates, num_workers=0, device="cpu", progress=False
    )

    for name, allowed in candidates.items():
        recomputed = zero_shot_from_features(result.features, text.numpy(), allowed)
        assert recomputed.tolist() == result.predictions[name].tolist(), name
        assert recomputed.dtype == np.int64
    in_blocks = zero_shot_from_features(result.features, text.numpy(), present, chunk=5)
    assert in_blocks.tolist() == result.predictions["present"].tolist()


def test_half_precision_features_are_scored_in_single_precision(model, samples):
    """The notebook stored float16 features; widening them is exact, so nothing else may change."""
    text = direct_text_features(model, CLASS_NAMES).astype(np.float32)
    half = direct_features(model, samples).astype(np.float16)

    predictions = zero_shot_from_features(half, text, [0, 2, 5])

    assert predictions.tolist() == direct_predictions(half.astype(np.float32), text, [0, 2, 5]).tolist()


# --------------------------------------------------------------------------------------
# Mean feature of the training split
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [5, 50])
def test_mean_feature_is_the_mean_of_the_features(model, samples, chunk):
    mean, count = mean_feature(
        model, stub_preprocess, samples, chunk=chunk, batch_size=4, num_workers=0, device="cpu", progress=False
    )

    expected = direct_features(model, samples).astype(np.float64).mean(axis=0)
    assert count == 12
    assert mean.dtype == np.float32 and mean.shape == (16,)
    np.testing.assert_allclose(mean, expected, rtol=1e-5, atol=1e-5)


def test_mean_feature_of_a_hub_dataset_and_of_its_first_samples(model, samples):
    """A `datasets.Dataset` is cut with `select`; `limit` shortens what the mean is taken over."""
    import datasets

    dataset = datasets.Dataset.from_list(samples)

    mean, count = mean_feature(model, stub_preprocess, dataset, chunk=5, num_workers=0, device="cpu", progress=False)
    np.testing.assert_allclose(mean, direct_features(model, samples).astype(np.float64).mean(axis=0), rtol=1e-5, atol=1e-5)
    assert count == 12

    mean, count = mean_feature(model, stub_preprocess, dataset, chunk=5, limit=7, num_workers=0, device="cpu", progress=False)
    np.testing.assert_allclose(mean, direct_features(model, samples[:7]).astype(np.float64).mean(axis=0), rtol=1e-5, atol=1e-5)
    assert count == 7


def test_mean_feature_of_nothing_is_refused(model):
    with pytest.raises(ValueError, match="The split is empty"):
        mean_feature(model, stub_preprocess, [], num_workers=0, device="cpu", progress=False)


# --------------------------------------------------------------------------------------
# Supervised classifier pass
# --------------------------------------------------------------------------------------


def tiny_classifier(seed: int = 0, features: int = 6, classes: int = 4) -> ClipClassifier:
    """A `ClipClassifier` on its ViT path (backbone, then head) without building a CLIP model."""
    torch.manual_seed(seed)
    model = object.__new__(ClipClassifier)
    nn.Module.__init__(model)
    backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * SIDE * SIDE, features), nn.Tanh())
    model.model = nn.Sequential(backbone, nn.Linear(features, classes))
    model.num_labels = classes
    # Wide enough for the features, and so the predicted class, to differ from image to image.
    nn.init.normal_(backbone[1].weight, std=0.25)
    nn.init.normal_(model.model[1].weight, std=1.0)
    return model


def centred_preprocess(image: Image.Image) -> torch.Tensor:
    return stub_preprocess(image) - 0.5


class RecordingTransform:
    """The stub transform, remembering the mode of the images it was given."""

    def __init__(self):
        self.modes: list[str] = []

    def __call__(self, image):
        self.modes.append(image.mode)
        return centred_preprocess(image)


def test_classifier_embed_returns_the_input_of_the_head_and_the_largest_logit(samples):
    classifier = tiny_classifier()
    transform = RecordingTransform()

    result = classifier_embed(classifier, transform, samples, batch_size=5, num_workers=0, device="cpu", progress=False)

    pixels = torch.stack([centred_preprocess(sample["image"]) for sample in samples])
    with torch.no_grad():
        expected_features = classifier.model[0](pixels)
        expected_logits = classifier.model[1](expected_features)
    assert result.features.dtype == np.float32 and result.features.shape == (12, 6)
    np.testing.assert_allclose(result.features, expected_features.numpy(), rtol=1e-5, atol=1e-6)
    assert list(result.predictions) == ["all"]
    assert result.predictions["all"].tolist() == expected_logits.argmax(dim=1).tolist()
    assert len(set(result.predictions["all"].tolist())) > 1
    assert result.labels.tolist() == [sample["label"] for sample in samples]
    assert result.row_idx.tolist() == [sample["row_idx"] for sample in samples]
    # As in training (`image.convert("RGB")`), whatever the mode of the stored image.
    assert {sample["image"].mode for sample in samples} == {"L", "RGB"}
    assert set(transform.modes) == {"RGB"}


def test_a_classifier_left_in_training_mode_is_run_as_for_evaluation(samples):
    classifier = tiny_classifier()
    options = {"num_workers": 0, "device": "cpu", "progress": False}
    expected = classifier_embed(classifier, centred_preprocess, samples, **options)
    classifier.model[0].append(nn.Dropout(0.5))

    result = classifier_embed(classifier.train(), centred_preprocess, samples, **options)

    np.testing.assert_allclose(result.features, expected.features, rtol=1e-5, atol=1e-6)
    assert result.predictions["all"].tolist() == expected.predictions["all"].tolist()


def test_classifier_embed_needs_the_feature_before_the_head(samples):
    class NoHiddenStates(nn.Module):
        def forward(self, pixel_values, output_hidden_states=None):
            return ClipClassifier.forward(tiny_classifier(), pixel_values, output_hidden_states=False)

    with pytest.raises(ValueError, match="returned no hidden_states"):
        classifier_embed(NoHiddenStates(), centred_preprocess, samples, num_workers=0, device="cpu", progress=False)


def test_mean_feature_of_a_classifier_uses_its_pre_head_feature(samples):
    classifier = tiny_classifier(seed=2)

    mean, count = mean_feature(
        classifier, centred_preprocess, samples, classifier=True, chunk=5, num_workers=0, device="cpu", progress=False
    )

    with torch.no_grad():
        expected = classifier.model[0](torch.stack([centred_preprocess(sample["image"]) for sample in samples]))
    np.testing.assert_allclose(mean, expected.numpy().astype(np.float64).mean(axis=0), rtol=1e-5, atol=1e-6)
    assert count == 12


# --------------------------------------------------------------------------------------
# Embeddings on disk
# --------------------------------------------------------------------------------------


def make_embeddings(with_rows: bool = True) -> Embeddings:
    rng = np.random.default_rng(5)
    return Embeddings(
        features=rng.normal(size=(6, 4)).astype(np.float32),
        labels=np.array([3, 1, 2, 0, 1, 3]),
        predictions={"present": np.array([3, 1, 0, 0, 2, 3]), "unseen": np.array([1, 1, 1, 0, 0, 0])},
        row_idx=np.array([50, 10, 40, 20, 60, 30]) if with_rows else None,
        info={"model": "stub", "candidates": {"present": [0, 1, 2, 3]}, "limit": None},
    )


def test_embeddings_round_trip(tmp_path):
    embeddings = make_embeddings()

    path = embeddings.save(tmp_path / "model" / "test.npz")
    loaded = Embeddings.load(path)

    assert path == tmp_path / "model" / "test.npz"
    assert [item.name for item in path.parent.iterdir()] == ["test.npz"], "no partial file may be left"
    np.testing.assert_array_equal(loaded.features, embeddings.features)
    assert loaded.features.dtype == np.float32
    np.testing.assert_array_equal(loaded.labels, embeddings.labels)
    np.testing.assert_array_equal(loaded.row_idx, embeddings.row_idx)
    assert set(loaded.predictions) == {"present", "unseen"}
    for name, values in embeddings.predictions.items():
        np.testing.assert_array_equal(loaded.predictions[name], values)
    assert loaded.info == embeddings.info
    assert len(loaded) == 6


def test_embeddings_without_positions_or_predictions_round_trip(tmp_path):
    embeddings = make_embeddings(with_rows=False)
    embeddings.predictions = {}

    loaded = Embeddings.load(embeddings.save(tmp_path / "features.npz"))

    assert loaded.row_idx is None and loaded.predictions == {}
    np.testing.assert_array_equal(loaded.features, embeddings.features)


def test_saving_replaces_an_existing_file(tmp_path):
    path = tmp_path / "test.npz"
    make_embeddings().save(path)
    shorter = make_embeddings().take(np.array([0, 1]))

    shorter.save(path)

    assert len(Embeddings.load(path)) == 2
    assert [item.name for item in tmp_path.iterdir()] == ["test.npz"]


def test_arrays_that_cannot_be_written_leave_the_file_as_it_was(tmp_path, monkeypatch):
    """A file that is there is not computed again: half of one, left by a full disk, would be used as it is."""
    save_array(tmp_path / "train_mean.npy", np.arange(3.0))
    make_embeddings().save(tmp_path / "test.npz")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert sorted(before) == ["test.npz", "train_mean.npy"]

    def full_disk(handle, *arrays, **named):
        handle.write(b"the first bytes")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(inference.np, "save", full_disk)
    monkeypatch.setattr(inference.np, "savez", full_disk)
    for name in ("train_mean.npy", "text_features.npy"):
        with pytest.raises(OSError, match="No space left on device"):
            save_array(tmp_path / name, np.ones(3))
    for name in ("test.npz", "holdout.npz"):
        with pytest.raises(OSError, match="No space left on device"):
            make_embeddings().save(tmp_path / name)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_an_array_is_saved_under_the_name_given(tmp_path):
    for name in ("mean.npy", "mean"):  # np.save would write mean.npy for the second
        save_array(tmp_path / name, np.arange(3, dtype=np.float32))
        read = read_array(tmp_path / name)
        assert read.tolist() == [0, 1, 2] and read.dtype == np.float32
    assert sorted(path.name for path in tmp_path.iterdir()) == ["mean", "mean.npy"]


def test_the_file_is_plain_arrays(tmp_path):
    """Readable without pickle, by numpy alone: the provenance is a JSON string."""
    path = make_embeddings().save(tmp_path / "test.npz")
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ["features", "info", "labels", "predictions__present", "predictions__unseen", "row_idx"]
        assert json.loads(str(data["info"]))["model"] == "stub"


def damaged_files(directory):
    """Files that cannot be read as arrays: name -> what is in it."""
    make_embeddings().save(directory / "whole.npz")
    np.save(directory / "whole.npy", np.ones((40, 8)))
    (directory / "cut.npz").write_bytes((directory / "whole.npz").read_bytes()[:-30])  # its index is at the end
    (directory / "cut.npy").write_bytes((directory / "whole.npy").read_bytes()[:900])
    (directory / "empty").write_bytes(b"")
    (directory / "text").write_text("not an array\n", encoding="utf-8")
    return ["cut.npz", "empty", "text"], ["cut.npy", "empty", "text"]


def test_a_file_of_arrays_that_is_not_whole_is_named(tmp_path):
    """numpy says «File is not a zip file» or «No data left in file» of a cut copy, and not of which file."""
    archives, arrays = damaged_files(tmp_path)

    for name in [*archives, "whole.npy"]:  # an array alone is not an archive of named arrays
        with pytest.raises(ValueError, match=rf"{name} is not a whole \.npz file: a copy that did not finish, or a file of "):
            with open_archive(tmp_path / name):
                pass
        with pytest.raises(ValueError, match=rf"{name} is not a whole \.npz file"):
            Embeddings.load(tmp_path / name)
    for name in [*arrays, "whole.npz"]:
        for mode in (None, "r"):
            with pytest.raises(ValueError, match=rf"{name} is not a whole \.npy file"):
                read_array(tmp_path / name, mmap_mode=mode)

    with pytest.raises(ValueError, match=r"cut\.npz") as refused, open_archive(tmp_path / "cut.npz"):
        pass
    assert isinstance(refused.value.__cause__, zipfile.BadZipFile)  # what numpy found stays in the traceback
    with open_archive(tmp_path / "whole.npz") as data:
        assert "features" in data.files
    assert read_array(tmp_path / "whole.npy").shape == (40, 8)
    assert isinstance(read_array(tmp_path / "whole.npy", mmap_mode="r"), np.memmap)
    # What is not there is said to be missing, not damaged.
    with pytest.raises(FileNotFoundError, match=r"absent\.npz"), open_archive(tmp_path / "absent.npz"):
        pass


@pytest.mark.parametrize("write", [np.savez, np.savez_compressed])
def test_an_array_that_is_not_what_was_written_is_named_with_its_archive(tmp_path, write):
    """A download that reserves the file first and stops: the size and the index are right, and a block is zeros."""
    archive = tmp_path / "features.npz"
    write(archive, labels=np.arange(8), features=np.random.default_rng(0).normal(size=(60, 50)))
    whole = archive.read_bytes()
    first = whole.index(b"features.npy") + len("features.npy")
    for start in [*range(first, first + 200, 2), len(whole) // 2]:  # what numpy raises depends on where the zeros are
        archive.write_bytes(whole[:start] + bytes(100) + whole[start + 100 :])
        with open_archive(archive) as data:
            assert data.files == ["labels", "features"]
            assert data["labels"].tolist() == list(range(8))  # an array before the block is read
            with pytest.raises(ValueError, match=r"features\.npz is not a whole \.npz file \(\S.*\): a copy that ") as refused:
                data["features"]
        assert refused.value.__cause__ is not None  # it stays in the traceback

    with pytest.raises(AttributeError):  # closed with the statement
        data["labels"]
    with pytest.raises(KeyError, match="absent"), open_archive(archive) as data:  # an error of the caller is the caller's
        data["absent"]


def test_an_array_of_python_objects_is_refused_with_the_reason(tmp_path):
    """The labels of a pandas column: the file is whole, and copying it again, as the message alone asks, does not help."""
    np.savez(tmp_path / "labels.npz", y_true=np.arange(3).astype(object))
    with pytest.raises(ValueError, match=r"labels\.npz is not a whole \.npz file \(Object arrays cannot be loaded "):
        with open_archive(tmp_path / "labels.npz") as data:
            data["y_true"]


def test_an_array_file_without_its_header_is_named(tmp_path):
    np.save(tmp_path / "mean.npy", np.ones((40, 8)))
    whole = (tmp_path / "mean.npy").read_bytes()
    for start in range(0, 128, 2):
        (tmp_path / "mean.npy").write_bytes(whole[:start] + bytes(128 - start) + whole[128:])
        for mode in (None, "r"):
            with pytest.raises(ValueError, match=r"mean\.npy is not a whole \.npy file"):
                read_array(tmp_path / "mean.npy", mmap_mode=mode)


def test_take_selects_and_reorders_every_array():
    embeddings = make_embeddings()

    taken = embeddings.take(np.array([4, 0, 2]))
    assert taken.labels.tolist() == [1, 3, 2]
    assert taken.row_idx.tolist() == [60, 50, 40]
    assert taken.predictions["present"].tolist() == [2, 3, 0]
    assert taken.predictions["unseen"].tolist() == [0, 1, 1]
    np.testing.assert_array_equal(taken.features, embeddings.features[[4, 0, 2]])
    assert taken.info == embeddings.info and taken.info is not embeddings.info

    masked = embeddings.take(np.array([True, False, False, True, False, False]))
    assert masked.row_idx.tolist() == [50, 20]
    assert make_embeddings(with_rows=False).take(np.array([1])).row_idx is None


# --------------------------------------------------------------------------------------
# Loading a CLIP model: what is asked of open_clip
# --------------------------------------------------------------------------------------


@pytest.fixture
def factory(monkeypatch):
    """Replace open_clip's model factory and tokenizer lookup by recorders: nothing is downloaded."""
    calls: dict = {"models": [], "tokenizers": []}
    module = nn.Linear(2, 2).train()

    def create_model_and_transforms(name, pretrained=None, **options):
        calls["models"].append((name, pretrained, options))
        return module, "train transform", "evaluation transform"

    def get_tokenizer(name):
        calls["tokenizers"].append(name)
        return f"tokenizer of {name}"

    monkeypatch.setattr(open_clip_ext, "create_model_and_transforms", create_model_and_transforms)
    monkeypatch.setattr(open_clip, "get_tokenizer", get_tokenizer)
    calls["module"] = module
    return calls


@pytest.mark.parametrize(
    "source",
    [
        "hf-hub:imageomics/bioclip",
        "local-dir:/data/exports/pz-vit-b-16",
        # "@" has no meaning in these names: a directory may have one in its path.
        "local-dir:/data/runs/lr@1e-4/export",
        "hf-hub:project-oceania/planktonzilla-openai@main",
    ],
)
def test_a_hub_or_directory_name_is_passed_whole(factory, source):
    model, preprocess, tokenizer = load_clip(source, device="cpu")

    assert factory["models"] == [(source, None, {"require_pretrained": True})]
    assert factory["tokenizers"] == [source]
    assert model is factory["module"] and model.training is False
    assert preprocess == "evaluation transform"
    assert tokenizer == f"tokenizer of {source}"


def test_the_openai_tag_asks_for_quick_gelu(factory):
    """OpenAI's weights were trained with QuickGELU, which the plain architecture config does not have."""
    load_clip("ViT-B-16@openai", device="cpu")

    assert factory["models"] == [("ViT-B-16", "openai", {"require_pretrained": True, "force_quick_gelu": True})]
    assert factory["tokenizers"] == ["ViT-B-16"]


@pytest.mark.parametrize(
    ("source", "pretrained"),
    [
        ("ViT-B-16@/logs/pz-openai/checkpoints/epoch_95.pt", "/logs/pz-openai/checkpoints/epoch_95.pt"),
        ("ViT-B-16@openai_run/epoch_1.pt", "openai_run/epoch_1.pt"),
        ("ViT-L-14@laion2b_s32b_b82k", "laion2b_s32b_b82k"),
        # Cut at the first "@" only: the checkpoint path keeps its own.
        ("ViT-B-16@/logs/lr@1e-4/epoch_3.pt", "/logs/lr@1e-4/epoch_3.pt"),
    ],
)
def test_a_checkpoint_is_loaded_into_the_architecture_as_named(factory, source, pretrained):
    """Also when «openai» is part of its path: only the tag itself stands for OpenAI's weights."""
    load_clip(source, device="cpu")

    assert factory["models"] == [(source.split("@")[0], pretrained, {"require_pretrained": True})]
    assert factory["tokenizers"] == [source.split("@")[0]]


def test_image_statistics_are_passed_to_the_transform(factory):
    load_clip("ViT-B-16@/run/epoch_1.pt", device="cpu", image_mean=[0.1, 0.2, 0.3], image_std=[0.4, 0.5, 0.6])
    load_clip("hf-hub:org/model", device="cpu", image_mean=(0.5, 0.5, 0.5))

    assert factory["models"][0][2] == {
        "require_pretrained": True,
        "image_mean": (0.1, 0.2, 0.3),
        "image_std": (0.4, 0.5, 0.6),
    }
    assert factory["models"][1][2] == {"require_pretrained": True, "image_mean": (0.5, 0.5, 0.5)}


@pytest.mark.parametrize("source", ["ViT-B-16", "ViT-B-16@"])
def test_an_architecture_without_weights_is_refused(factory, source):
    """open_clip would build it with random weights, and its scores would look like any others."""
    with pytest.raises(ValueError, match="names an architecture and no weights"):
        load_clip(source, device="cpu")
    assert factory["models"] == []


TINY_CLIP = {
    "embed_dim": 16,
    "vision_cfg": {"layers": 1, "width": 32, "head_width": 16, "patch_size": 16, "image_size": 32},
    "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 32, "heads": 2, "layers": 1},
}


def tiny_clip_folder(directory: Path) -> Path:
    """A folder in the layout of a model on the Hub, with its configuration and no weights file yet."""
    directory.mkdir()
    config = {"model_cfg": TINY_CLIP, "preprocess_cfg": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}}
    (directory / "open_clip_config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def test_a_model_whose_weights_file_is_missing_is_refused(tmp_path, caplog):
    """Through the real open_clip, which for such a folder only warns and builds the model with random weights.

    It is the state of an offline cache that received the configuration of a Hub model and not its
    weights, and of an export that was interrupted. The tables of a model evaluated in that state
    would be those of random weights, and nothing in them would say so.
    """
    folder = tiny_clip_folder(tmp_path / "export")

    with pytest.raises(RuntimeError, match="was not loaded") as raised:
        load_clip(f"local-dir:{folder}", device="cpu")

    message = str(raised.value)
    assert str(folder) in message and "could not be loaded" in message, "upstream's own words are kept"
    assert "no trained weights" in message and "HF_HUB_OFFLINE" in message
    assert "  " not in message, "upstream's sentence ends with a blank"
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_a_folder_with_its_weights_is_loaded_with_them(tmp_path):
    """The other half: the check refuses nothing that has weights, and they are the ones evaluated."""
    from open_clip.model import CLIP, CLIPTextCfg, CLIPVisionCfg

    folder = tiny_clip_folder(tmp_path / "export")
    torch.manual_seed(0)
    trained = CLIP(
        embed_dim=TINY_CLIP["embed_dim"],
        vision_cfg=CLIPVisionCfg(**TINY_CLIP["vision_cfg"]),
        text_cfg=CLIPTextCfg(**TINY_CLIP["text_cfg"]),
    )
    save_file(trained.state_dict(), str(folder / "open_clip_model.safetensors"))

    model, preprocess, tokenizer = load_clip(f"local-dir:{folder}", device="cpu")

    assert model.training is False
    loaded = model.state_dict()
    assert loaded.keys() == trained.state_dict().keys()
    assert all(torch.equal(loaded[name], tensor) for name, tensor in trained.state_dict().items())
    assert preprocess(Image.new("RGB", (40, 40))).shape == (3, 32, 32)
    assert tokenizer(["a photo of a diatom"]).shape == (1, 77)


def test_resolve_device(monkeypatch):
    assert resolve_device("cuda:1") == "cuda:1"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == "cpu" and resolve_device(None) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device() == "cuda"


# --------------------------------------------------------------------------------------
# Loading fine-tuned weights
# --------------------------------------------------------------------------------------


def assert_same_weights(model: nn.Module, reference: nn.Module) -> None:
    for (name, value), expected in zip(model.state_dict().items(), reference.state_dict().values(), strict=True):
        assert torch.equal(value, expected), name


def test_a_trainer_checkpoint_directory_is_loaded_under_the_model_s_own_keys(tmp_path):
    """The `Trainer` writes `model.safetensors` with the keys of `state_dict()`: `model.0...`, `model.1...`."""
    trained, fresh = tiny_classifier(seed=1), tiny_classifier(seed=2)
    checkpoint = tmp_path / "checkpoint-17"
    checkpoint.mkdir()
    save_file(trained.state_dict(), str(checkpoint / "model.safetensors"))
    assert sorted(trained.state_dict()) == ["model.0.1.bias", "model.0.1.weight", "model.1.bias", "model.1.weight"]
    assert not torch.equal(fresh.model[1].weight, trained.model[1].weight)

    load_state(fresh, checkpoint)

    assert_same_weights(fresh, trained)


def test_weights_files_of_both_formats(tmp_path):
    trained = tiny_classifier(seed=3)
    save_file(trained.state_dict(), str(tmp_path / "weights.safetensors"))
    torch.save(trained.state_dict(), tmp_path / "weights.bin")
    torch.save({"state_dict": trained.state_dict()}, tmp_path / "wrapped.pt")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    torch.save(trained.state_dict(), legacy / "pytorch_model.bin")

    for location in (tmp_path / "weights.safetensors", tmp_path / "weights.bin", tmp_path / "wrapped.pt", legacy):
        fresh = tiny_classifier(seed=4)
        load_state(fresh, location)
        assert_same_weights(fresh, trained)


def test_safetensors_is_preferred_in_a_directory_that_has_both(tmp_path):
    current, stale = tiny_classifier(seed=5), tiny_classifier(seed=6)
    save_file(current.state_dict(), str(tmp_path / "model.safetensors"))
    torch.save(stale.state_dict(), tmp_path / "pytorch_model.bin")

    fresh = tiny_classifier(seed=7)
    load_state(fresh, tmp_path)

    assert_same_weights(fresh, current)


def test_the_data_parallel_prefix_is_removed(tmp_path):
    trained, fresh = tiny_classifier(seed=8), tiny_classifier(seed=9)
    torch.save({f"module.{key}": value for key, value in trained.state_dict().items()}, tmp_path / "parallel.pt")

    load_state(fresh, tmp_path / "parallel.pt")

    assert_same_weights(fresh, trained)


def test_a_model_whose_own_keys_start_with_module_keeps_them(tmp_path):
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.module = nn.Linear(3, 2)

    torch.manual_seed(0)
    trained, fresh = Wrapper(), Wrapper()
    save_file(trained.state_dict(), str(tmp_path / "model.safetensors"))

    load_state(fresh, tmp_path)

    assert_same_weights(fresh, trained)


def test_weights_of_another_architecture_are_refused(tmp_path):
    """Strictly: a key that is missing or unknown is an error, not a layer left at its initial value."""
    state = tiny_classifier().state_dict()
    missing = {key: value for key, value in state.items() if key != "model.1.bias"}
    save_file(missing, str(tmp_path / "missing.safetensors"))
    save_file(state | {"model.2.weight": torch.zeros(1)}, str(tmp_path / "unexpected.safetensors"))
    save_file({f"backbone.{key}": value for key, value in state.items()}, str(tmp_path / "prefixed.safetensors"))

    for name, message in (("missing", "Missing key"), ("unexpected", "Unexpected key"), ("prefixed", "Missing key")):
        with pytest.raises(RuntimeError, match=message):
            load_state(tiny_classifier(), tmp_path / f"{name}.safetensors")


def test_a_missing_checkpoint_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="No checkpoint at"):
        load_state(tiny_classifier(), tmp_path / "nowhere")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match=r"No model\.safetensors or pytorch_model\.bin"):
        load_state(tiny_classifier(), tmp_path / "empty")


def test_the_defaults_of_the_notebook():
    assert (inference.BATCH_SIZE, inference.NUM_WORKERS) == (128, 8)
    assert inference.SCHEMA_PREFIXES == ("hf-hub:", "local-dir:")
