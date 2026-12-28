"""
(c) Inria

Tests of the evaluation of one model (planktonzilla.paper.evaluation): the model pass over the
materialised splits, then the scores of Tables 2, 3 and 7.

A miniature of the published dataset (three sources, eight classes, 268 plankton images) is
split and materialised with the package's own commands. The CLIP model is a stub of two fixed
random projections, so every stored feature and prediction is recomputed here with numpy; the
scores are compared with the metric and few-shot functions applied to those arrays, which have
their own tests against the paper's notebook.

The class names that the notebook's stored arrays index are not in the repository: they are read
from a file or fetched from the Hugging Face Hub. Here the Hub is a stand-in and the names are
invented.
"""

import errno
import io
import json
import re
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from planktonzilla import open_clip_ext
from planktonzilla.clip_model import ClipClassifier
from planktonzilla.paper import evaluation, experiment_data, metadata, splits
from planktonzilla.paper.constants import MODEL_BY_KEY, RANK_NAMES, RANKS
from planktonzilla.paper.inference import Embeddings
from planktonzilla.paper.simpleshot import simpleshot_scores
from planktonzilla.paper.taxonomic_metrics import f1_row, per_rank_scores

REPOSITORY = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------------------
# A miniature of the published dataset
# ----------------------------------------------------------------------------------------

# Images of each class in the two in-domain sources, «zooscan» and «whoi»; 60 % go to training,
# 20 % to validation and 20 % to test, so the test split has classes above and below five
# samples. Only «zooscan» has the last class: scored apart, «whoi» has one candidate fewer.
IN_DOMAIN = {
    ("animalia", "arthropoda", "copepoda", "calanoida", "calanidae", "calanus", "finmarchicus"): (30, 30),
    ("animalia", "arthropoda", "copepoda", "calanoida", "calanidae", "calanus", None): (10, 10),
    ("animalia", "arthropoda", "copepoda", None, None, None, None): (40, 40),
    ("animalia", "chaetognatha", None, None, None, None, None): (10, 10),
    ("chromista", "myzozoa", "dinophyceae", "gonyaulacales", None, None, None): (20, 20),
    ("chromista", None, None, None, None, None, None): (10, 0),
}
# The held-out source: two classes the training split has, two it does not (the unseen ones).
HELD_OUT = {
    ("animalia", "arthropoda", "copepoda", None, None, None, None): 12,
    ("chromista", "myzozoa", "dinophyceae", "gonyaulacales", None, None, None): 9,
    ("animalia", "cnidaria", "hydrozoa", None, None, None, None): 10,
    ("plantae", "chlorophyta", None, None, None, None, None): 7,
}
UNSEEN_NAMES = ["animalia cnidaria hydrozoa", "plantae chlorophyta"]


def png(rng: np.random.Generator, grey: bool) -> bytes:
    shape = (int(rng.integers(8, 14)), int(rng.integers(8, 14)), *(() if grey else (3,)))
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def miniature(directory: Path, shards: int = 3) -> Path:
    """The layout and columns of the published dataset, with noise for images."""
    rng = np.random.default_rng(0)
    rows = []
    for column, source in enumerate(("zooscan", "whoi")):
        for lineage, counts in IN_DOMAIN.items():
            rows.extend((source, lineage, True) for _ in range(counts[column]))
        rows.extend((source, (None,) * 7, False) for _ in range(6))  # detritus: not in any split
    for lineage, count in HELD_OUT.items():
        rows.extend(("planktoscope", lineage, True) for _ in range(count))
    rows = [rows[position] for position in rng.permutation(len(rows))]

    data = directory / "data"
    data.mkdir(parents=True)
    for shard, part in enumerate(np.array_split(np.arange(len(rows)), shards)):
        chunk = [rows[position] for position in part]
        label = [" ".join(value for value in lineage if value) or "detritus" for _, lineage, _ in chunk]
        columns = {
            "image": pa.array(
                [{"bytes": png(rng, position % 4 == 0), "path": None} for position in part],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "dataset": pa.array([source for source, _, _ in chunk]),
            "original_label": pa.array(label),
            **{
                rank: pa.array([lineage[index] for _, lineage, _ in chunk], type=pa.string())
                for index, rank in enumerate(RANKS)
            },
            "proposed_label": pa.array([name.split()[-1] for name in label]),
            "plankton": pa.array([plankton for _, _, plankton in chunk]),
            "root_class": pa.array(["living" if plankton else "non_living" for _, _, plankton in chunk]),
            "qualifier": pa.array([None] * len(chunk), type=pa.string()),
            "Latitude": pa.array([float("nan")] * len(chunk)),
            "Longitude": pa.array([float("nan")] * len(chunk)),
            "license": pa.array(["cc-by-4.0"] * len(chunk)),
        }
        pq.write_table(pa.table(columns), data / f"train-{shard:05d}-of-{shards:05d}.parquet")
    return directory


# ----------------------------------------------------------------------------------------
# A stub CLIP model, and the same computations in numpy
# ----------------------------------------------------------------------------------------

SIDE = 8
TOKENS = 64
DIM = 16


class StubClip(nn.Module):
    """A CLIP model reduced to two fixed random projections."""

    def __init__(self, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.image_proj = nn.Parameter(torch.randn(3 * SIDE * SIDE, DIM, generator=generator), requires_grad=False)
        self.text_proj = nn.Parameter(torch.randn(TOKENS, DIM, generator=generator), requires_grad=False)

    def encode_image(self, pixel_values):
        return pixel_values.flatten(1).to(self.image_proj.dtype) @ self.image_proj

    def encode_text(self, tokens):
        return tokens.to(self.text_proj.dtype) @ self.text_proj


def stub_preprocess(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB").resize((SIDE, SIDE)), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1) - 0.5


def stub_tokenizer(texts: list[str]) -> torch.Tensor:
    out = torch.zeros(len(texts), TOKENS)
    for row, text in enumerate(texts):
        for position, byte in enumerate(text.encode("utf-8")):
            out[row, (byte * 7 + position) % TOKENS] += 1.0
    return out


class StubLoader:
    """Stands in for `load_clip`: returns the stub and remembers what it was asked for."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, source, *, device=None, image_mean=None, image_std=None):
        self.calls.append({"source": source, "device": device, "image_mean": image_mean, "image_std": image_std})
        return StubClip(), stub_preprocess, stub_tokenizer


def direct_features(images: list[Image.Image]) -> np.ndarray:
    pixels = np.stack([stub_preprocess(image).numpy().reshape(-1) for image in images])
    return pixels @ StubClip().image_proj.numpy()


def direct_text_features(texts: list[str]) -> np.ndarray:
    text = stub_tokenizer(texts).numpy() @ StubClip().text_proj.numpy()
    return text / np.linalg.norm(text, axis=1, keepdims=True)


def direct_predictions(features: np.ndarray, text: np.ndarray, allowed) -> np.ndarray:
    """Most similar class text among the allowed classes, in double precision."""
    unit = features.astype(np.float64) / np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)
    similarity = unit @ text.astype(np.float64).T
    similarity[:, np.setdiff1d(np.arange(text.shape[0]), allowed)] = -np.inf
    return similarity.argmax(axis=1)


def assert_scores_equal(measured: dict, expected: dict) -> None:
    assert list(measured) == list(RANK_NAMES)
    for rank in RANK_NAMES:
        for metric in ("precision", "recall", "f1", "support"):
            assert measured[rank][metric] == pytest.approx(expected[rank][metric], abs=1e-12), (rank, metric)


# ----------------------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------------------

OPTIONS = {"device": "cpu", "batch_size": 16, "num_workers": 0, "progress": False}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """The miniature, split with «planktoscope» held out and materialised."""
    root = tmp_path_factory.mktemp("paper")
    published = miniature(root / "published")
    meta = metadata.fetch_metadata(root / "metadata", str(published))
    manifest = splits.build_manifest(meta, splits.SplitConfig(held_out=("planktoscope",)))
    splits.save_manifest(manifest, root / "splits")
    data = experiment_data.materialize(root / "splits", root / "experiment", source=str(published))
    return SimpleNamespace(root=root, data=Path(data), manifest=experiment_data.data_manifest(data))


@pytest.fixture(autouse=True)
def datasets_cache(workspace, monkeypatch):
    """`datasets` converts the parquet files to Arrow in its cache: keep that out of the user's."""
    import datasets

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", workspace.root / "hf_datasets")


@pytest.fixture
def loader(monkeypatch) -> StubLoader:
    stub = StubLoader()
    monkeypatch.setattr(evaluation, "load_clip", stub)
    return stub


@pytest.fixture(scope="module")
def embedded_once(workspace):
    """The stub model run once over the miniature, for the tests that only read the result."""
    import datasets

    out = workspace.root / "evaluation"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets.config, "HF_DATASETS_CACHE", workspace.root / "hf_datasets")
        patch.setattr(evaluation, "load_clip", StubLoader())
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=out, **OPTIONS)
    return out


@pytest.fixture
def embedded(embedded_once, tmp_path) -> Path:
    """A private copy of that run, for the tests that change it."""
    return Path(shutil.copytree(embedded_once, tmp_path / "evaluation"))


def split_images(workspace, split: str) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
    """Images, labels and positions of a materialised split, in the order it is stored."""
    dataset = experiment_data.load_split(workspace.data, split)
    return [sample["image"] for sample in dataset], np.array(dataset["label"]), np.array(dataset["row_idx"])


def in_manifest_order(embeddings: Embeddings, rows) -> np.ndarray:
    """Positions that put embedded samples in the order of manifest rows."""
    position = {int(row): index for index, row in enumerate(embeddings.row_idx)}
    return np.array([position[int(row)] for row in rows["row_idx"].to_list()])


# ----------------------------------------------------------------------------------------
# The fixture is the case the tests need
# ----------------------------------------------------------------------------------------


def test_scoring_holds_one_split_and_makes_no_copy_of_its_features(workspace, embedded, monkeypatch):
    """What the memory the guide states for `score` rests on, and no score shows.

    The features of the test split are let go before those of the hold-out are scored, and the pooled
    few-shot runs are given the features of the split themselves.
    """
    ordered, few_shot = evaluation.in_published_order, evaluation.simpleshot_scores
    held, given = {}, []

    def in_published_order(embeddings, manifest, split):
        result = ordered(embeddings, manifest, split)
        held[split] = weakref.ref(result[0].features)
        return result

    def simpleshot_scores(features, *arguments, **options):
        alive = {split: found() for split, found in held.items() if found() is not None}
        given.append((sorted(alive), any(features is found for found in alive.values())))
        return few_shot(features, *arguments, **options)

    monkeypatch.setattr(evaluation, "in_published_order", in_published_order)
    monkeypatch.setattr(evaluation, "simpleshot_scores", simpleshot_scores)

    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)

    # One and five shots on each set; the unseen classes of the hold-out are a part of it, and a copy of its own.
    assert given == [(["test"], True)] * 2 + [(["holdout"], True)] * 2 + [(["holdout"], False)] * 2


def test_the_miniature_has_the_cases_the_protocol_distinguishes(workspace):
    manifest = workspace.manifest
    assert len(manifest.label_names) == 8 and len(manifest.in_domain_label_names) == 6
    assert manifest.label_names[6:] == UNSEEN_NAMES
    per_class = dict(sorted(manifest.rows("test").group_by("label").len().iter_rows()))
    assert per_class == {0: 16, 1: 4, 2: 12, 3: 4, 4: 2, 5: 8}
    of_whoi = manifest.rows("test").filter(pl.col("dataset") == "whoi")
    assert sorted(set(of_whoi["label"].to_list())) == [0, 1, 2, 3, 5], "the two sources must differ in their classes"
    assert manifest.rows("train").height == 138
    assert manifest.rows("holdout").height == 38 and manifest.rows("holdout_unseen").height == 17
    assert set(manifest.rows("test")["dataset"].to_list()) == {"zooscan", "whoi"}
    # The stored order of a split is not the published one, so the reordering is exercised.
    _, _, rows = split_images(workspace, "test")
    assert rows.tolist() != manifest.rows("test")["row_idx"].to_list()
    assert rows.tolist() == sorted(rows.tolist())


# ----------------------------------------------------------------------------------------
# The model pass of a CLIP model
# ----------------------------------------------------------------------------------------


def test_embed_model_writes_what_scoring_needs(workspace, embedded_once):
    target = embedded_once / "bioclip"
    names = workspace.manifest.label_names

    assert sorted(path.name for path in target.iterdir()) == [
        "embed.json",
        "holdout.npz",
        "test.npz",
        "text_features.npy",
        "train_mean.npy",
    ]
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    summary = experiment_data.read_summary(workspace.data)
    assert record == {
        "model": "bioclip",
        "label": "ViT-B/16 (BioCLIP)",
        "kind": "clip",
        "source": "hf-hub:imageomics/bioclip",
        "checkpoint": None,
        "prompt_template": "a photo of a {label}",
        "image_mean": None,
        "image_std": None,
        "overrides": [],
        "limit": None,
        "data": {
            "source": summary["source"],
            "revision": summary["revision"],
            "manifest_sha256": summary["manifest_sha256"],
            "complete": True,
            "written": {"train": 138, "test": 46, "holdout": 38},
        },
        "classes": 8,
        "train_mean_samples": 138,
        "finished": True,
    }

    text = np.load(target / "text_features.npy")
    assert text.dtype == np.float32
    np.testing.assert_allclose(text, direct_text_features([f"a photo of a {name}" for name in names]), rtol=1e-5, atol=1e-6)

    images, _, _ = split_images(workspace, "train")
    mean = np.load(target / "train_mean.npy")
    assert mean.dtype == np.float32
    np.testing.assert_allclose(mean, direct_features(images).astype(np.float64).mean(axis=0), rtol=1e-4, atol=1e-5)


def test_the_test_split_is_predicted_among_its_own_classes(workspace, embedded_once):
    images, labels, rows = split_images(workspace, "test")
    text = np.load(embedded_once / "bioclip" / "text_features.npy")

    test = Embeddings.load(embedded_once / "bioclip" / "test.npz")

    features = direct_features(images)
    np.testing.assert_allclose(test.features, features, rtol=1e-4, atol=1e-5)
    assert test.features.dtype == np.float32
    assert test.labels.tolist() == labels.tolist()
    assert test.row_idx.tolist() == rows.tolist()
    assert list(test.predictions) == ["present"]
    present = np.unique(labels)
    assert present.tolist() == [0, 1, 2, 3, 4, 5]
    assert test.predictions["present"].tolist() == direct_predictions(features, text, present).tolist()
    # The two classes only the hold-out has are among the texts and would be chosen for some
    # images: leaving them out, as the notebook does, changes predictions.
    unrestricted = direct_predictions(features, text, np.arange(8))
    assert set(unrestricted.tolist()) & {6, 7}
    assert set(test.predictions["present"].tolist()) <= set(present.tolist())


def test_the_hold_out_is_predicted_among_its_classes_and_among_the_unseen_ones(workspace, embedded_once):
    images, labels, rows = split_images(workspace, "holdout")
    text = np.load(embedded_once / "bioclip" / "text_features.npy")

    holdout = Embeddings.load(embedded_once / "bioclip" / "holdout.npz")

    features = direct_features(images)
    np.testing.assert_allclose(holdout.features, features, rtol=1e-4, atol=1e-5)
    assert holdout.row_idx.tolist() == rows.tolist()
    assert sorted(holdout.predictions) == ["present", "unseen"]
    assert np.unique(labels).tolist() == [0, 5, 6, 7]
    assert holdout.predictions["present"].tolist() == direct_predictions(features, text, [0, 5, 6, 7]).tolist()
    assert holdout.predictions["unseen"].tolist() == direct_predictions(features, text, [6, 7]).tolist()
    assert holdout.predictions["present"].tolist() != holdout.predictions["unseen"].tolist()


def test_the_model_is_loaded_from_its_source_with_the_statistics_given(workspace, loader, tmp_path):
    evaluation.embed_model(
        "pz-vit-b-16-openai",
        data_dir=workspace.data,
        out_dir=tmp_path,
        source="ViT-B-16@/runs/pz/epoch_95.pt",
        image_mean=(0.1, 0.2, 0.3),
        image_std=(0.4, 0.5, 0.6),
        limit=6,
        **OPTIONS,
    )

    assert loader.calls == [
        {
            "source": "ViT-B-16@/runs/pz/epoch_95.pt",
            "device": "cpu",
            "image_mean": (0.1, 0.2, 0.3),
            "image_std": (0.4, 0.5, 0.6),
        }
    ]
    record = json.loads((tmp_path / "pz-vit-b-16-openai" / "embed.json").read_text(encoding="utf-8"))
    assert record["source"] == "ViT-B-16@/runs/pz/epoch_95.pt"
    assert record["label"] == "ViT-B/16 (OpenAI + Planktonzilla-17M)"
    assert (record["image_mean"], record["image_std"]) == ([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])


def test_another_prompt_gives_other_text_features(workspace, loader, tmp_path):
    target = evaluation.embed_model(
        "bioclip", data_dir=workspace.data, out_dir=tmp_path, prompt_template=None, limit=4, **OPTIONS
    )
    text = np.load(target / "text_features.npy")
    np.testing.assert_allclose(text, direct_text_features(workspace.manifest.label_names), rtol=1e-5, atol=1e-6)
    assert json.loads((target / "embed.json").read_text(encoding="utf-8"))["prompt_template"] is None


# ----------------------------------------------------------------------------------------
# Continuing, and refusing to mix
# ----------------------------------------------------------------------------------------


def stamps(target: Path) -> dict[str, int]:
    return {path.name: path.stat().st_mtime_ns for path in target.iterdir() if path.suffix in (".npz", ".npy")}


def test_a_finished_run_is_not_run_again(workspace, embedded, loader):
    target = embedded / "bioclip"
    before, record = stamps(target), (target / "embed.json").read_text(encoding="utf-8")

    assert evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **OPTIONS) == target

    assert loader.calls == [], "the model must not even be loaded"
    assert stamps(target) == before
    assert (target / "embed.json").read_text(encoding="utf-8") == record


def test_a_missing_file_is_the_only_one_computed(workspace, embedded, loader):
    target = embedded / "bioclip"
    reference = Embeddings.load(target / "holdout.npz")
    (target / "holdout.npz").unlink()
    before = stamps(target)

    evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **OPTIONS)

    assert len(loader.calls) == 1
    after = stamps(target)
    assert after["test.npz"] == before["test.npz"] and after["train_mean.npy"] == before["train_mean.npy"]
    recomputed = Embeddings.load(target / "holdout.npz")
    np.testing.assert_array_equal(recomputed.features, reference.features)
    assert recomputed.predictions["unseen"].tolist() == reference.predictions["unseen"].tolist()
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    # The mean was not recomputed: what it is the mean of stays on record.
    assert record["train_mean_samples"] == 138 and record["finished"] is True


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"limit": 5}, "limit"),
        ({"prompt_template": None}, "prompt_template"),
        ({"source": "hf-hub:someone/else"}, "source"),
        ({"image_mean": (0.5, 0.5, 0.5)}, "image_mean"),
    ],
)
def test_other_settings_are_refused_in_the_same_directory(workspace, embedded, loader, changes, named):
    target = embedded / "bioclip"
    before, record = stamps(target), (target / "embed.json").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match=rf"computed with other settings \({named}\)"):
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **(OPTIONS | changes))

    assert loader.calls == [] and stamps(target) == before
    assert (target / "embed.json").read_text(encoding="utf-8") == record


@pytest.mark.parametrize(
    "change",
    [
        lambda summary: summary.update(complete=False),
        lambda summary: summary["written"].update(test=45),
        lambda summary: summary.update(manifest_sha256="0" * 64),
    ],
)
def test_other_data_is_refused_in_the_same_directory(workspace, embedded, loader, tmp_path, change):
    """A copy of the splits that was a part of them when the model ran and is whole now, or another manifest."""
    data = Path(shutil.copytree(workspace.data, tmp_path / "experiment"))
    summary = json.loads((data / "materialize.json").read_text(encoding="utf-8"))
    change(summary)
    (data / "materialize.json").write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match=r"computed with other settings \(data\)"):
        evaluation.embed_model("bioclip", data_dir=data, out_dir=embedded, **OPTIONS)
    assert loader.calls == []


def test_where_the_images_were_copied_from_is_not_a_setting(workspace, embedded, loader, tmp_path):
    data = Path(shutil.copytree(workspace.data, tmp_path / "experiment"))
    summary = json.loads((data / "materialize.json").read_text(encoding="utf-8"))
    (data / "materialize.json").write_text(json.dumps(summary | {"source": "/another/download"}), encoding="utf-8")

    evaluation.embed_model("bioclip", data_dir=data, out_dir=embedded, **OPTIONS)

    assert loader.calls == []


def test_files_without_a_record_are_not_adopted(workspace, embedded, loader):
    (embedded / "bioclip" / "embed.json").unlink()

    with pytest.raises(ValueError, match=r"and no embed\.json: what they were computed with is not known"):
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **OPTIONS)
    assert loader.calls == []


def test_a_run_that_stopped_is_continued_or_refused_never_mixed(workspace, loader, tmp_path, monkeypatch):
    """The hold-out pass fails; the files written before it carry the settings of that run."""
    real_clip_embed, passes = evaluation.clip_embed, []

    def failing_on_the_hold_out(*arguments, **options):
        passes.append(len(arguments[2]))
        if len(passes) == 2:
            raise RuntimeError("out of memory")
        return real_clip_embed(*arguments, **options)

    monkeypatch.setattr(evaluation, "clip_embed", failing_on_the_hold_out)
    with pytest.raises(RuntimeError, match="out of memory"):
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, limit=20, **OPTIONS)
    target = tmp_path / "bioclip"
    assert sorted(path.name for path in target.iterdir()) == ["embed.json", "test.npz", "text_features.npy", "train_mean.npy"]
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["finished"] is False and record["limit"] == 20 and record["train_mean_samples"] == 20

    # Not scored: Table 2 from a run that has no hold-out pass would read as a finished model.
    with pytest.raises(FileNotFoundError, match="are not complete"):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)
    # Not adopted by a run with other settings: its 20-image files would be scored as the whole split.
    monkeypatch.setattr(evaluation, "clip_embed", real_clip_embed)
    with pytest.raises(ValueError, match=r"computed with other settings \(limit\)"):
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, **OPTIONS)

    before = stamps(target)
    evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, limit=20, **OPTIONS)
    after = stamps(target)
    assert after["test.npz"] == before["test.npz"] and after["train_mean.npy"] == before["train_mean.npy"]
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["finished"] is True and record["train_mean_samples"] == 20
    assert len(Embeddings.load(target / "holdout.npz")) == 20
    assert evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)["partial"] is True


def test_a_run_that_stopped_during_its_first_pass_is_on_record_already(workspace, loader, tmp_path, monkeypatch):
    """The pass over the training split is the long one; the text features are on disk before it starts."""
    real_mean_feature = evaluation.mean_feature

    def node_lost(*arguments, **options):
        raise RuntimeError("node lost")

    common = {"data_dir": workspace.data, "out_dir": tmp_path, "limit": 8, **OPTIONS}
    monkeypatch.setattr(evaluation, "mean_feature", node_lost)
    with pytest.raises(RuntimeError, match="node lost"):
        evaluation.embed_model("bioclip", prompt_template=None, **common)
    target = tmp_path / "bioclip"
    assert sorted(path.name for path in target.iterdir()) == ["embed.json", "text_features.npy"]
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["finished"] is False and record["prompt_template"] is None and "train_mean_samples" not in record

    monkeypatch.setattr(evaluation, "mean_feature", real_mean_feature)
    # Those text features are of the bare lineages: a run with the prompt must not take them for its own.
    with pytest.raises(ValueError, match=r"computed with other settings \(prompt_template\)"):
        evaluation.embed_model("bioclip", **common)
    # The same run again is not refused: it completes what is missing.
    evaluation.embed_model("bioclip", prompt_template=None, **common)
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["finished"] is True and record["train_mean_samples"] == 8
    text = np.load(target / "text_features.npy")
    np.testing.assert_allclose(text, direct_text_features(workspace.manifest.label_names), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("dimensions", "left"),
    [(2, ["embed.json"]), (1, ["embed.json", "text_features.npy"])],
    ids=["the text features", "the mean"],
)
def test_an_array_that_could_not_be_written_is_computed_again(workspace, loader, tmp_path, monkeypatch, dimensions, left):
    """A full disk left an empty train_mean.npy: the next run took it for done, and scoring refused it for good."""
    real_save = np.save

    def full_disk(file, array, *arguments, **options):
        if array.ndim == dimensions:  # the text features have a row per class, the mean is one row
            with open(file, "wb") if isinstance(file, (str, Path)) else file as handle:
                handle.write(b"the first bytes")
            raise OSError(errno.ENOSPC, "No space left on device")
        real_save(file, array, *arguments, **options)

    common = {"data_dir": workspace.data, "out_dir": tmp_path, "limit": 8, **OPTIONS}
    monkeypatch.setattr(np, "save", full_disk)
    with pytest.raises(OSError, match="No space left on device"):
        evaluation.embed_model("bioclip", **common)
    target = tmp_path / "bioclip"
    assert sorted(path.name for path in target.iterdir()) == left

    monkeypatch.setattr(np, "save", real_save)
    evaluation.embed_model("bioclip", **common)
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["finished"] is True and record["train_mean_samples"] == 8
    images, _, _ = split_images(workspace, "train")
    np.testing.assert_allclose(
        np.load(target / "train_mean.npy"), direct_features(images[:8]).mean(axis=0), rtol=1e-4, atol=1e-5
    )
    assert evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)["partial"] is True


def test_overwrite_recomputes_everything_and_drops_the_scores_of_the_old_files(workspace, loader, tmp_path):
    target = evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, limit=10, **OPTIONS)
    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)
    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, mode="strict")
    assert len(Embeddings.load(target / "test.npz")) == 10

    evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, overwrite=True, **OPTIONS)

    assert len(loader.calls) == 2
    assert len(Embeddings.load(target / "test.npz")) == 46
    assert not list(target.glob("scores*.json")), "scores of the 10-image files must not survive them"
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["limit"] is None and record["train_mean_samples"] == 138


# ----------------------------------------------------------------------------------------
# Scores of a CLIP model
# ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scored_once(workspace, embedded_once):
    """The default scores of that run, in a copy of it: `embedded_once` stays without scores."""
    import datasets

    out = Path(shutil.copytree(embedded_once, workspace.root / "scored"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets.config, "HF_DATASETS_CACHE", workspace.root / "hf_datasets")
        scores = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=out)
    return SimpleNamespace(scores=scores, out=out)


def test_scores_describe_the_model_and_the_three_evaluated_sets(workspace, scored_once):
    scores = scored_once.scores

    assert {key: value for key, value in scores.items() if key != "sets"} == {
        "model": "bioclip",
        "label": "ViT-B/16 (BioCLIP)",
        "kind": "clip",
        "source": "hf-hub:imageomics/bioclip",
        "mode": "published",
        "average": "pooled",
        "seeds": [0, 7, 25, 42, 100],
        "partial": False,
    }
    assert list(scores["sets"]) == ["test", "holdout", "holdout_unseen"]
    for entry in scores["sets"].values():
        assert list(entry) == ["samples", "classes", "datasets", "zero_shot", "one_shot", "five_shot"]
    assert {name: (entry["samples"], entry["classes"]) for name, entry in scores["sets"].items()} == {
        "test": (46, 6),
        "holdout": (38, 4),
        "holdout_unseen": (17, 2),
    }
    assert scores["sets"]["test"]["datasets"] == {"whoi": 22, "zooscan": 24}
    assert scores["sets"]["holdout"]["datasets"] == {"planktoscope": 38}
    assert json.loads((scored_once.out / "bioclip" / "scores.json").read_text(encoding="utf-8")) == scores
    assert sorted(path.name for path in (scored_once.out / "bioclip").glob("scores*")) == ["scores.json"]


def test_zero_shot_scores_are_the_metric_of_the_stored_predictions(workspace, embedded_once, scored_once):
    names = workspace.manifest.label_names
    test = Embeddings.load(embedded_once / "bioclip" / "test.npz")
    holdout = Embeddings.load(embedded_once / "bioclip" / "holdout.npz")

    assert_scores_equal(
        scored_once.scores["sets"]["test"]["zero_shot"], per_rank_scores(test.labels, test.predictions["present"], names)
    )
    assert_scores_equal(
        scored_once.scores["sets"]["holdout"]["zero_shot"],
        per_rank_scores(holdout.labels, holdout.predictions["present"], names),
    )
    # Table 3: the hold-out images of the unseen classes, predicted among the unseen classes.
    unseen = np.isin(holdout.labels, [6, 7])
    assert int(unseen.sum()) == 17
    expected = per_rank_scores(holdout.labels[unseen], holdout.predictions["unseen"][unseen], names)
    assert_scores_equal(scored_once.scores["sets"]["holdout_unseen"]["zero_shot"], expected)
    among_all = per_rank_scores(holdout.labels[unseen], holdout.predictions["present"][unseen], names)
    assert f1_row(expected) != f1_row(among_all), "the candidate set of Table 3 must matter in this fixture"
    # Not a fixture where everything is right or everything wrong.
    assert 0.0 < scored_once.scores["sets"]["test"]["zero_shot"]["species"]["f1"] < 1.0


@pytest.mark.parametrize(("setting", "shots"), [("one_shot", 1), ("five_shot", 5)])
@pytest.mark.parametrize("name", ["test", "holdout", "holdout_unseen"])
def test_few_shot_scores_are_simpleshot_in_the_published_order(workspace, embedded_once, scored_once, name, setting, shots):
    """Supports are drawn by position, so the samples must be in the order the published script gives them."""
    manifest = workspace.manifest
    embeddings = Embeddings.load(embedded_once / "bioclip" / ("test.npz" if name == "test" else "holdout.npz"))
    mean = np.load(embedded_once / "bioclip" / "train_mean.npy")
    ordered = embeddings.take(in_manifest_order(embeddings, manifest.rows(name)))

    expected = simpleshot_scores(ordered.features, ordered.labels, manifest.label_names, mean, shots=shots)

    measured = scored_once.scores["sets"][name][setting]
    assert measured["seeds"] == [0, 7, 25, 42, 100] and measured["shots"] == shots
    assert measured["queries"] == expected["queries"]
    assert_scores_equal(measured["scores"], expected["scores"])
    for rank in RANK_NAMES:
        assert measured["scores"][rank]["f1_std"] == pytest.approx(expected["scores"][rank]["f1_std"], abs=1e-12)
    assert len(measured["runs"]) == 5
    if name == "test":
        # 46 images of six classes of 16, 4, 12, 4, 2 and 8 images.
        assert measured["queries"] == ([40] * 5 if shots == 1 else [21] * 5)
        stored = embeddings.take(np.argsort(embeddings.row_idx))
        in_stored_order = simpleshot_scores(stored.features, stored.labels, manifest.label_names, mean, shots=shots)
        assert f1_row(in_stored_order["scores"]) != f1_row(expected["scores"]), "the order must matter in this fixture"


def test_scoring_twice_gives_the_same_file(workspace, embedded):
    first = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    text = (embedded / "bioclip" / "scores.json").read_text(encoding="utf-8")

    assert evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded) == first
    assert (embedded / "bioclip" / "scores.json").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("step", ["embed", "score", "score-arrays"])
def test_a_record_that_cannot_be_written_leaves_the_file_as_it_was(workspace, embedded, loader, tmp_path, monkeypatch, step):
    """A full disk cut the file that was there, and `pz_paper tables` ended on it for every model."""
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")
    run = {
        "embed": lambda **_: evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **OPTIONS),
        "score": lambda **options: evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, **options),
        "score-arrays": lambda **_: evaluation.score_arrays(
            "bioclip", arrays.predictions, out_dir=embedded, class_names=ARRAY_NAMES
        ),
    }[step]
    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    before = {path.name: path.read_bytes() for path in (embedded / "bioclip").iterdir()}
    assert {"embed.json", "scores.json"} <= set(before)
    write_text = Path.write_text

    def full_disk(self, data, *args, **kwargs):
        write_text(self, data[: len(data) // 2], *args, **kwargs)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space left on device"):
        run(seeds=(1, 2))

    assert {path.name: path.read_bytes() for path in (embedded / "bioclip").iterdir()} == before


@pytest.mark.parametrize("name", ["text_features.npy", "train_mean.npy", "test.npz", "holdout.npz"])
def test_a_file_of_the_run_that_was_not_copied_whole_is_named(workspace, embedded, name):
    """The features are computed on a cluster and scored elsewhere: which of the files of eight models to copy again?"""
    cut = embedded / "bioclip" / name
    cut.write_bytes(cut.read_bytes()[:-30])
    with pytest.raises(ValueError, match=rf"^{re.escape(str(cut))} is not a whole \.np[yz] file: a copy that did not finish"):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)


@pytest.mark.parametrize("name", ["text_features.npy", "train_mean.npy", "test.npz", "holdout.npz"])
def test_a_file_of_the_run_that_was_not_copied_at_all_is_named(workspace, embedded, name):
    """Without the hold-out, the largest of them, the scores that had it were replaced by some that had not, in silence."""
    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    scores = embedded / "bioclip" / "scores.json"
    before = scores.read_bytes()
    assert set(json.loads(before)["sets"]) == {"test", "holdout", "holdout_unseen"}
    (embedded / "bioclip" / name).unlink()
    missing = rf"are not complete \({re.escape(name)} missing\): run `pz_paper embed --model bioclip` again"
    with pytest.raises(FileNotFoundError, match=missing):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    assert scores.read_bytes() == before


@pytest.mark.parametrize("left", [200, 0])
def test_a_damaged_record_of_the_run_is_named_and_overwrite_starts_again(workspace, embedded, loader, left):
    """`embed --overwrite` stopped on it as `score` did, and neither said that embed.json was the file to delete."""
    record = embedded / "bioclip" / "embed.json"
    whole = record.read_text(encoding="utf-8")
    record.write_text(whole[:left], encoding="utf-8")
    message = rf"^{re.escape(str(record))} is not a whole JSON file \(Expecting value: "
    with pytest.raises(ValueError, match=message):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    with pytest.raises(ValueError, match=message):
        evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, **OPTIONS)
    evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=embedded, overwrite=True, **OPTIONS)
    assert json.loads(record.read_text(encoding="utf-8")) == json.loads(whole)
    evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)


def test_other_seeds_and_shots(workspace, embedded):
    scores = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, shots=(1, 3), seeds=(5, 6))

    entry = scores["sets"]["test"]
    assert scores["seeds"] == [5, 6]
    assert [key for key in entry if key.endswith("shot")] == ["zero_shot", "one_shot", "3_shot"]
    assert entry["3_shot"]["seeds"] == [5, 6] and entry["3_shot"]["shots"] == 3
    # Three supports: 46 - (3 + 3 + 3 + 3 + 2 + 3).
    assert entry["3_shot"]["queries"] == [29, 29]


def test_strict_scores_go_to_a_file_of_their_own(workspace, embedded):
    names = workspace.manifest.label_names
    published = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    default_file = (embedded / "bioclip" / "scores.json").read_text(encoding="utf-8")

    strict = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, mode="strict")

    assert evaluation.scores_file("strict", "pooled") == "scores_strict_pooled.json"
    assert json.loads((embedded / "bioclip" / "scores_strict_pooled.json").read_text(encoding="utf-8")) == strict
    assert (embedded / "bioclip" / "scores.json").read_text(encoding="utf-8") == default_file
    assert strict["mode"] == "strict" and published["mode"] == "published"
    test = Embeddings.load(embedded / "bioclip" / "test.npz")
    expected = per_rank_scores(test.labels, test.predictions["present"], names, mode="strict")
    assert_scores_equal(strict["sets"]["test"]["zero_shot"], expected)
    # Of the 46 test images, 16 + 4 + 12 + 4 + 8 have a phylum and 12 a species.
    assert [strict["sets"]["test"]["zero_shot"][rank]["support"] for rank in ("kingdom", "phylum", "species")] == [46, 44, 12]
    assert f1_row(strict["sets"]["test"]["zero_shot"]) != f1_row(published["sets"]["test"]["zero_shot"])
    assert strict["sets"]["test"]["one_shot"]["runs"][0]["species"]["support"] < 40


def test_per_dataset_scores_average_the_sources_with_their_own_candidates(workspace, embedded):
    manifest, names = workspace.manifest, workspace.manifest.label_names
    text = np.load(embedded / "bioclip" / "text_features.npy")
    mean = np.load(embedded / "bioclip" / "train_mean.npy")
    test = Embeddings.load(embedded / "bioclip" / "test.npz")
    rows = manifest.rows("test")
    ordered = test.take(in_manifest_order(test, rows))
    sources = rows["dataset"].to_numpy()

    scores = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, average="per_dataset")

    assert evaluation.scores_file("published", "per_dataset") == "scores_published_per_dataset.json"
    assert (embedded / "bioclip" / "scores_published_per_dataset.json").exists()
    assert not (embedded / "bioclip" / "scores.json").exists()
    assert scores["average"] == "per_dataset"
    zero_shot, one_shot, queries = [], [], []
    for source in ("whoi", "zooscan"):
        positions = np.where(sources == source)[0]
        labels, features = ordered.labels[positions], ordered.features[positions]
        zero_shot.append(per_rank_scores(labels, direct_predictions(features, text, np.unique(labels)), names))
        few = simpleshot_scores(features, labels, names, mean, shots=1)
        one_shot.append(few["scores"])
        queries.append(few["queries"])
    entry = scores["sets"]["test"]
    for rank in RANK_NAMES:
        for metric in ("precision", "recall", "f1"):
            assert entry["zero_shot"][rank][metric] == pytest.approx(
                np.mean([run[rank][metric] for run in zero_shot]), abs=1e-9
            )
            expected = np.mean([run[rank][metric] for run in one_shot])
            assert entry["one_shot"]["scores"][rank][metric] == pytest.approx(expected, abs=1e-12)
        # A spread over sources is not the spread over seeds the pooled scores report.
        assert "f1_std" not in entry["zero_shot"][rank] and "f1_std" not in entry["one_shot"]["scores"][rank]
    assert entry["one_shot"]["queries"] == queries
    # «whoi» has no image of the class «chromista», so that class is no candidate for its
    # images; among the candidates of the whole split, some of them are given it.
    whoi = np.where(sources == "whoi")[0]
    among_the_split_s = ordered.predictions["present"][whoi]
    assert 4 not in ordered.labels[whoi] and 4 in ordered.labels and 4 in among_the_split_s
    assert f1_row(per_rank_scores(ordered.labels[whoi], among_the_split_s, names)) != f1_row(zero_shot[0])
    # One source of the hold-out: per source and pooled are the same computation there.
    pooled = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)
    assert f1_row(scores["sets"]["holdout"]["zero_shot"]) == pytest.approx(f1_row(pooled["sets"]["holdout"]["zero_shot"]))
    assert f1_row(entry["zero_shot"]) != f1_row(pooled["sets"]["test"]["zero_shot"])


def test_a_limited_run_is_scored_as_partial(workspace, loader, tmp_path):
    _, labels, rows = split_images(workspace, "test")

    target = evaluation.embed_model("bioclip", data_dir=workspace.data, out_dir=tmp_path, limit=10, **OPTIONS)
    scores = evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)

    test = Embeddings.load(target / "test.npz")
    assert test.row_idx.tolist() == rows[:10].tolist()
    # The candidates are the classes of the ten images, not those of the whole split.
    assert set(test.predictions["present"].tolist()) <= set(labels[:10].tolist())
    assert set(labels[:10].tolist()) < set(labels.tolist())
    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["limit"] == 10 and record["train_mean_samples"] == 10
    assert scores["partial"] is True
    assert scores["sets"]["test"]["samples"] == 10 and scores["sets"]["holdout"]["samples"] == 10


def test_a_partial_copy_of_the_splits_is_scored_as_partial(workspace, embedded, tmp_path):
    record = json.loads((embedded / "bioclip" / "embed.json").read_text(encoding="utf-8"))
    record["data"]["complete"] = False
    (embedded / "bioclip" / "embed.json").write_text(json.dumps(record), encoding="utf-8")

    assert evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)["partial"] is True


def test_score_model_says_what_is_missing(workspace, embedded, tmp_path):
    with pytest.raises(
        FileNotFoundError, match=r"No embeddings of «bioclip» in .*: run `pz_paper embed --model bioclip` first"
    ):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=tmp_path)
    with pytest.raises(ValueError, match="mode must be one of"):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, mode="lenient")
    with pytest.raises(ValueError, match="average must be one of"):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded, average="macro")
    (embedded / "bioclip" / "train_mean.npy").unlink()
    with pytest.raises(FileNotFoundError, match=r"are not complete \(train_mean\.npy missing\)"):
        evaluation.score_model("bioclip", data_dir=workspace.data, out_dir=embedded)


def test_a_directory_without_materialised_splits_is_refused_with_the_command_that_writes_them(embedded, loader, tmp_path):
    (tmp_path / "empty").mkdir()
    message = r"holds no materialised splits \(materialize\.json\)\. Create them with `pz_paper materialize`"

    for data in (tmp_path / "nowhere", tmp_path / "empty"):
        with pytest.raises(FileNotFoundError, match=message):
            evaluation.embed_model("bioclip", data_dir=data, out_dir=tmp_path / "out", **OPTIONS)
        with pytest.raises(FileNotFoundError, match=message):
            evaluation.score_model("bioclip", data_dir=data, out_dir=embedded)

    assert loader.calls == []
    assert not (tmp_path / "out").exists(), "a model directory must not be left behind by a run that read nothing"
    assert not list((embedded / "bioclip").glob("scores*.json"))


def test_a_model_of_one_s_own_is_embedded_then_scored(workspace, loader, tmp_path):
    evaluation.embed_model(
        "my-clip", source="local-dir:/exports/my-clip", kind="clip", data_dir=workspace.data, out_dir=tmp_path, **OPTIONS
    )
    scores = evaluation.score_model("my-clip", data_dir=workspace.data, out_dir=tmp_path)

    assert loader.calls[0]["source"] == "local-dir:/exports/my-clip"
    assert (scores["model"], scores["label"], scores["kind"]) == ("my-clip", "my-clip", "clip")
    assert list(scores["sets"]) == ["test", "holdout", "holdout_unseen"]
    assert (tmp_path / "my-clip" / "scores.json").exists()


# ----------------------------------------------------------------------------------------
# The published order
# ----------------------------------------------------------------------------------------


def test_in_published_order_sorts_by_the_manifest_whatever_the_embedding_order(workspace, embedded_once):
    manifest = workspace.manifest
    test = Embeddings.load(embedded_once / "bioclip" / "test.npz")
    shuffled = test.take(np.random.default_rng(1).permutation(len(test)))

    ordered, rows = evaluation.in_published_order(shuffled, manifest, "test")

    expected = manifest.rows("test")
    assert ordered.row_idx.tolist() == expected["row_idx"].to_list()
    assert rows["row_idx"].to_list() == expected["row_idx"].to_list()
    assert rows["order"].to_list() == sorted(rows["order"].to_list())
    assert ordered.labels.tolist() == expected["label"].to_list()
    by_row = {int(row): index for index, row in enumerate(test.row_idx)}
    np.testing.assert_array_equal(ordered.features, test.features[[by_row[row] for row in expected["row_idx"].to_list()]])
    assert (
        ordered.predictions["present"].tolist()
        == test.predictions["present"][[by_row[row] for row in rows["row_idx"]]].tolist()
    )
    assert {"dataset", "unseen", "label"} <= set(rows.columns)


def test_embeddings_that_are_not_those_of_the_split_are_refused(workspace, embedded_once):
    manifest = workspace.manifest
    test = Embeddings.load(embedded_once / "bioclip" / "test.npz")

    with pytest.raises(ValueError, match="do not carry row_idx"):
        evaluation.in_published_order(Embeddings(test.features, test.labels), manifest, "test")
    with pytest.raises(ValueError, match="46 embedded samples are not rows of the «holdout» split"):
        evaluation.in_published_order(test, manifest, "holdout")
    wrong = Embeddings(test.features, (test.labels + 1) % 6, row_idx=test.row_idx)
    with pytest.raises(ValueError, match="labels of the embedded «test» samples are not those of the manifest"):
        evaluation.in_published_order(wrong, manifest, "test")


# ----------------------------------------------------------------------------------------
# A supervised classifier
# ----------------------------------------------------------------------------------------


def tiny_classifier(classes: int, seed: int = 0) -> ClipClassifier:
    """A `ClipClassifier` on its ViT path (backbone, then head) without building a CLIP model."""
    torch.manual_seed(seed)
    model = object.__new__(ClipClassifier)
    nn.Module.__init__(model)
    backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * SIDE * SIDE, 5), nn.Tanh())
    model.model = nn.Sequential(backbone, nn.Linear(5, classes))
    nn.init.normal_(backbone[1].weight, std=0.25)
    nn.init.normal_(model.model[1].weight, std=1.0)
    return model


@pytest.fixture
def classifier(monkeypatch):
    """Stands in for `load_classifier`: a tiny model over the label space it is given."""
    calls: list[dict] = []

    def load_classifier(experiment, checkpoint, class_names, *, overrides=()):
        model = tiny_classifier(len(class_names))
        calls.append(
            {
                "experiment": experiment,
                "checkpoint": checkpoint,
                "names": list(class_names),
                "overrides": overrides,
                "model": model,
            }
        )
        return model, stub_preprocess

    monkeypatch.setattr(evaluation, "load_classifier", load_classifier)
    return calls


def test_a_classifier_is_evaluated_on_the_test_split_over_the_in_domain_classes(workspace, classifier, tmp_path):
    images, labels, rows = split_images(workspace, "test")

    target = evaluation.embed_model(
        "supervised-vit-b-16",
        data_dir=workspace.data,
        out_dir=tmp_path,
        checkpoint="/runs/b16",
        overrides=("precision=fp32",),
        **OPTIONS,
    )
    scores = evaluation.score_model("supervised-vit-b-16", data_dir=workspace.data, out_dir=tmp_path)

    (call,) = classifier
    assert call["experiment"] == "paper_supervised_vit_b16"
    assert call["checkpoint"] == "/runs/b16" and call["overrides"] == ("precision=fp32",)
    # The head has one output per class of the in-domain splits: the first six of the eight.
    assert call["names"] == workspace.manifest.in_domain_label_names == workspace.manifest.label_names[:6]
    assert sorted(path.name for path in target.iterdir()) == ["embed.json", "scores.json", "test.npz"]
    test = Embeddings.load(target / "test.npz")
    with torch.no_grad():
        features = call["model"].model[0](torch.stack([stub_preprocess(image.convert("RGB")) for image in images]))
        expected = call["model"].model[1](features).argmax(dim=1)
    np.testing.assert_allclose(test.features, features.numpy(), rtol=1e-5, atol=1e-6)
    assert test.predictions["all"].tolist() == expected.tolist()
    assert test.row_idx.tolist() == rows.tolist()
    assert len(set(expected.tolist())) > 1

    record = json.loads((target / "embed.json").read_text(encoding="utf-8"))
    assert record["kind"] == "classifier" and record["checkpoint"] == "/runs/b16" and record["prompt_template"] is None
    assert record["data"]["written"] == {"test": 46} and record["finished"] is True
    assert list(scores["sets"]) == ["test"]
    assert list(scores["sets"]["test"]) == ["samples", "classes", "datasets", "standard"]
    assert_scores_equal(
        scores["sets"]["test"]["standard"], per_rank_scores(labels, expected.numpy(), workspace.manifest.label_names)
    )
    assert scores["kind"] == "classifier" and scores["partial"] is False


def test_a_classifier_per_dataset_is_the_mean_of_its_sources(workspace, classifier, tmp_path):
    names = workspace.manifest.label_names
    evaluation.embed_model("supervised-vit-l-14", data_dir=workspace.data, out_dir=tmp_path, checkpoint="run", **OPTIONS)
    test = Embeddings.load(tmp_path / "supervised-vit-l-14" / "test.npz")
    rows = workspace.manifest.rows("test")
    ordered = test.take(in_manifest_order(test, rows))
    sources = rows["dataset"].to_numpy()

    scores = evaluation.score_model("supervised-vit-l-14", data_dir=workspace.data, out_dir=tmp_path, average="per_dataset")

    assert classifier[0]["experiment"] == "paper_supervised_vit_l14"
    runs = [
        per_rank_scores(ordered.labels[sources == source], ordered.predictions["all"][sources == source], names)
        for source in ("whoi", "zooscan")
    ]
    for rank in RANK_NAMES:
        expected = np.mean([run[rank]["f1"] for run in runs])
        assert scores["sets"]["test"]["standard"][rank]["f1"] == pytest.approx(expected, abs=1e-12)


def test_a_classifier_needs_its_checkpoint(workspace, classifier, tmp_path):
    with pytest.raises(
        ValueError, match=r"its checkpoint is not published: train it with `pz_train experiment=paper_supervised_vit_b16`"
    ):
        evaluation.embed_model("supervised-vit-b-16", data_dir=workspace.data, out_dir=tmp_path, **OPTIONS)
    assert classifier == []
    assert not list((tmp_path / "supervised-vit-b-16").glob("*.json"))


def test_a_classifier_run_is_resumed_with_the_same_checkpoint_only(workspace, classifier, tmp_path):
    common = {"data_dir": workspace.data, "out_dir": tmp_path, **OPTIONS}
    evaluation.embed_model("supervised-vit-b-16", checkpoint="/runs/b16", **common)

    evaluation.embed_model("supervised-vit-b-16", checkpoint="/runs/b16", **common)
    assert len(classifier) == 1
    with pytest.raises(ValueError, match=r"computed with other settings \(checkpoint\)"):
        evaluation.embed_model("supervised-vit-b-16", checkpoint="/runs/other", **common)
    with pytest.raises(ValueError, match=r"computed with other settings \(overrides\)"):
        evaluation.embed_model("supervised-vit-b-16", checkpoint="/runs/b16", overrides=("num_features=8",), **common)


# ----------------------------------------------------------------------------------------
# Models, directories, checkpoints
# ----------------------------------------------------------------------------------------


def test_resolve_model():
    assert evaluation.resolve_model("bioclip") is MODEL_BY_KEY["bioclip"]
    replaced = evaluation.resolve_model("pz-vit-l-14-laion2b", source="local-dir:/exports/laion")
    assert replaced.source == "local-dir:/exports/laion"
    assert (replaced.key, replaced.label, replaced.kind) == (
        "pz-vit-l-14-laion2b",
        "ViT-L/14 (LAION-2B + Planktonzilla-17M)",
        "clip",
    )
    own = evaluation.resolve_model("mine", source="paper_supervised_vit_b16", kind="classifier")
    assert (own.key, own.label, own.kind, own.source) == ("mine", "mine", "classifier", "paper_supervised_vit_b16")

    with pytest.raises(ValueError, match="is not a model of the paper"):
        evaluation.resolve_model("mine")
    with pytest.raises(ValueError, match="is not a model of the paper"):
        evaluation.resolve_model("mine", source="hf-hub:a/b", kind="detector")
    with pytest.raises(ValueError, match="«bioclip» is a clip model, not a classifier"):
        evaluation.resolve_model("bioclip", kind="classifier")


def test_file_names():
    assert evaluation.model_dir("out", "bioclip") == Path("out") / "bioclip"
    assert evaluation.scores_file() == "scores.json" == evaluation.scores_file("published", "pooled")
    assert evaluation.scores_file("strict", "per_dataset") == "scores_strict_per_dataset.json"
    assert (evaluation.TRAIN_MEAN_FILE, evaluation.TEXT_FEATURES_FILE) == ("train_mean.npy", "text_features.npy")
    assert (evaluation.EMBED_FILE, evaluation.SCORES_FILE) == ("embed.json", "scores.json")
    assert evaluation.SHOT_NAMES == {1: "one_shot", 5: "five_shot"}


def trainer_run(directory: Path, checkpoints: dict[int, str | None]) -> Path:
    """A `Trainer` output directory: checkpoint-N directories, each with the state at that step."""
    for step, best in checkpoints.items():
        checkpoint = directory / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        state = {"best_model_checkpoint": best, "best_metric": 0.5, "global_step": step}
        (checkpoint / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
    return directory


def test_the_best_checkpoint_is_the_one_the_last_state_names(tmp_path):
    """The last state is that of the highest step (9 < 10 as numbers, not as text), and the path
    it records is that of the training machine."""
    run = trainer_run(tmp_path / "run", {9: "/scratch/job/run/checkpoint-9", 10: "/scratch/job/run/checkpoint-9"})
    assert evaluation.best_trainer_checkpoint(run) == run / "checkpoint-9"

    later = trainer_run(tmp_path / "later", {9: "x/checkpoint-9", 10: "x/checkpoint-10"})
    assert evaluation.best_trainer_checkpoint(later) == later / "checkpoint-10"


def test_no_best_checkpoint(tmp_path):
    assert evaluation.best_trainer_checkpoint(tmp_path) is None
    assert evaluation.best_trainer_checkpoint(trainer_run(tmp_path / "unset", {5: None})) is None
    # The best checkpoint was deleted (or never copied): there is nothing to load.
    assert evaluation.best_trainer_checkpoint(trainer_run(tmp_path / "gone", {5: "run/checkpoint-3"})) is None


@pytest.fixture
def tiny_vit_factory(monkeypatch):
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


def test_load_classifier_rebuilds_the_model_of_the_experiment_and_loads_the_best_checkpoint(
    tmp_path, monkeypatch, tiny_vit_factory
):
    monkeypatch.setenv("PROJECT_ROOT", str(REPOSITORY))
    names = ["animalia", "animalia arthropoda", "chromista"]
    trained = ClipClassifier("ViT-B-16", "openai", num_features=32, num_labels=3)
    other = ClipClassifier("ViT-B-16", "openai", num_features=32, num_labels=3)
    run = trainer_run(tmp_path / "run", {17: "/elsewhere/run/checkpoint-17", 34: "/elsewhere/run/checkpoint-17"})
    save_file(trained.state_dict(), str(run / "checkpoint-17" / "model.safetensors"))
    save_file(other.state_dict(), str(run / "checkpoint-34" / "model.safetensors"))
    tiny_vit_factory.clear()

    model, transform = evaluation.load_classifier("paper_supervised_vit_b16", run, names, overrides=("num_features=32",))

    # Built as training builds it: the OpenAI tag, with the activation its weights were trained with.
    assert tiny_vit_factory == [("ViT-B-16", "openai", {"force_quick_gelu": True})]
    assert isinstance(model, ClipClassifier) and model.num_labels == 3
    assert model.id2label == {0: "animalia", 1: "animalia arthropoda", 2: "chromista"}
    assert model.label2id == {"animalia": 0, "animalia arthropoda": 1, "chromista": 2}
    for (key, value), expected in zip(model.state_dict().items(), trained.state_dict().values(), strict=True):
        assert torch.equal(value, expected), key
    assert not torch.equal(model.head.weight, other.head.weight)
    pixels = transform(Image.new("RGB", (40, 20), (255, 0, 0)))
    assert tuple(pixels.shape) == (3, 224, 224) and pixels.dtype == torch.float32

    # A checkpoint directory is read as it is, whatever the run thinks best.
    last, _ = evaluation.load_classifier(
        "paper_supervised_vit_b16", run / "checkpoint-34", names, overrides=("num_features=32",)
    )
    assert torch.equal(last.head.weight, other.head.weight)


def test_load_classifier_says_when_a_run_has_no_weights(tmp_path, monkeypatch, tiny_vit_factory):
    monkeypatch.setenv("PROJECT_ROOT", str(REPOSITORY))
    (tmp_path / "run").mkdir()

    with pytest.raises(FileNotFoundError, match="holds neither weights nor a checkpoint-N directory"):
        evaluation.load_classifier("paper_supervised_vit_b16", tmp_path / "run", ["a", "b"], overrides=("num_features=32",))
    with pytest.raises(FileNotFoundError, match="No checkpoint at"):
        evaluation.load_classifier("paper_supervised_vit_b16", tmp_path / "nowhere", ["a", "b"], overrides=("num_features=32",))


def test_a_best_checkpoint_that_is_not_in_the_run_directory_is_named(tmp_path, monkeypatch, tiny_vit_factory):
    """Any other checkpoint of the directory would be evaluated without a word that it is not the best one."""
    monkeypatch.setenv("PROJECT_ROOT", str(REPOSITORY))
    run = trainer_run(tmp_path / "run", {34: "/elsewhere/first/checkpoint-17"})

    with pytest.raises(FileNotFoundError, match="recorded is not in that directory: /elsewhere/first/checkpoint-17"):
        evaluation.load_classifier("paper_supervised_vit_b16", run, ["a", "b"], overrides=("num_features=32",))


# ----------------------------------------------------------------------------------------
# Scores from the arrays the notebook stored
# ----------------------------------------------------------------------------------------

ARRAY_NAMES = [
    "animalia",
    "animalia arthropoda copepoda",
    "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus",
    "chromista myzozoa",
    "chromista myzozoa dinophyceae",
]

# Where the list that the paper's arrays index is fetched from when no names are given
# (evaluation.experiment_class_names), and the variable that names a file to read instead.
GATED_MODEL = "project-oceania/timm-eva02-large-m38m-ft-planktonzilla"
PINNED_COMMIT = "74a7b77cc9f4596ade56be6ab5c6e04fa12f8a1d"
VARIABLE = "PZ_PAPER_CLASS_NAMES"
# Invented lineages: that list is the label space of a gated model, and neither it nor a name
# taken from it belongs in a test.
INVENTED = ["alpha", "alpha beta", "alpha beta gamma", "delta", "delta epsilon zeta eta theta iota kappa"]


@pytest.fixture(autouse=True)
def no_ambient_class_names(monkeypatch):
    """Every test of this file starts without ``PZ_PAPER_CLASS_NAMES``, whatever the environment it runs in."""
    monkeypatch.delenv(VARIABLE, raising=False)


@pytest.fixture
def hub(monkeypatch, tmp_path) -> SimpleNamespace:
    """In place of the Hub's download function: it hands out a ``config.json`` of its own, or fails as told.

    ``calls`` lists what was asked for, as (repository, file, revision). ``names`` are the
    label names of the config it writes (``content``, when set, is written instead), and
    ``error``, when set, is raised. No request is sent.
    """
    import huggingface_hub

    state = SimpleNamespace(calls=[], names=list(INVENTED), content=None, error=None)

    def download(repo_id, filename, *, revision=None, **options):
        state.calls.append((repo_id, filename, revision))
        if state.error is not None:
            raise state.error
        config = tmp_path / "hub" / filename
        config.parent.mkdir(exist_ok=True)
        content = state.content or {"architecture": "a_classifier", "num_classes": len(state.names), "label_names": state.names}
        config.write_text(json.dumps(content), encoding="utf-8")
        return str(config)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return state


def notebook_arrays(directory: Path, name: str, seed: int = 0, samples: int = 80) -> SimpleNamespace:
    """The files the notebook stores for one CLIP model, with its members and its precision.

    `<name>_with_promp_test_results.npz` holds the predictions made with the prompt,
    `<name>_test_results.npz` those made without, and both the same labels and features.
    """
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    y_true = rng.permutation(np.repeat(np.arange(5), [30, 20, 4, 1, 25]))[:samples]
    with_prompt = np.where(rng.random(samples) < 0.6, y_true, rng.integers(0, 5, size=samples))
    without_prompt = np.where(rng.random(samples) < 0.3, y_true, rng.integers(0, 5, size=samples))
    centres = rng.normal(size=(5, 6)) * 2.0
    features = (centres[y_true] + rng.normal(size=(samples, 6)) + 4.0).astype(np.float16)
    train = (rng.normal(size=(150, 6)) + 4.0).astype(np.float16)
    np.savez(directory / f"{name}_with_promp_test_results.npz", y_true=y_true, y_preds=with_prompt, features=features)
    np.savez(directory / f"{name}_test_results.npz", y_true=y_true, y_preds=without_prompt, features=features)
    np.save(directory / f"{name}_train_features.npy", train)
    return SimpleNamespace(
        y_true=y_true,
        with_prompt=with_prompt,
        without_prompt=without_prompt,
        features=features,
        train=train,
        predictions=directory / f"{name}_with_promp_test_results.npz",
        feature_file=directory / f"{name}_test_results.npz",
        train_file=directory / f"{name}_train_features.npy",
    )


def test_score_arrays_recomputes_a_row_of_table_2_from_the_notebook_s_files(tmp_path):
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")

    scores = evaluation.score_arrays(
        "bioclip",
        arrays.predictions,
        out_dir=tmp_path / "out",
        features=arrays.feature_file,
        train_features=arrays.train_file,
        class_names=ARRAY_NAMES,
    )

    entry = scores["sets"]["test"]
    assert list(scores["sets"]) == ["test"]
    assert list(entry) == ["samples", "classes", "zero_shot", "one_shot", "five_shot"]
    assert (entry["samples"], entry["classes"]) == (80, len(np.unique(arrays.y_true)))
    # Zero-shot: the predictions made with the prompt, not those of the features file.
    assert_scores_equal(entry["zero_shot"], per_rank_scores(arrays.y_true, arrays.with_prompt, ARRAY_NAMES))
    assert f1_row(entry["zero_shot"]) != f1_row(per_rank_scores(arrays.y_true, arrays.without_prompt, ARRAY_NAMES))
    # Few-shot: the stored features, centred on numpy's mean of the stored training features.
    mean = np.mean(arrays.train, axis=0)
    assert mean.dtype == np.float16
    for setting, shots in (("one_shot", 1), ("five_shot", 5)):
        expected = simpleshot_scores(arrays.features, arrays.y_true, ARRAY_NAMES, mean, shots=shots)
        assert_scores_equal(entry[setting]["scores"], expected["scores"])
        assert entry[setting]["queries"] == expected["queries"]
    assert {key: scores[key] for key in ("model", "label", "kind", "mode", "average", "seeds", "partial")} == {
        "model": "bioclip",
        "label": "ViT-B/16 (BioCLIP)",
        "kind": "clip",
        "mode": "published",
        "average": "pooled",
        "seeds": [0, 7, 25, 42, 100],
        "partial": False,
    }
    assert scores["arrays"]["classes"] == 5 and scores["arrays"]["predictions"] == str(arrays.predictions)
    assert json.loads((tmp_path / "out" / "bioclip" / "scores.json").read_text(encoding="utf-8")) == scores


def test_score_arrays_takes_the_mean_or_the_features_it_is_the_mean_of(tmp_path):
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")
    np.save(tmp_path / "mean.npy", np.mean(arrays.train, axis=0))
    common = {"features": arrays.feature_file, "class_names": ARRAY_NAMES, "seeds": (0, 7)}

    from_features = evaluation.score_arrays(
        "bioclip", arrays.predictions, out_dir=tmp_path / "a", train_features=arrays.train_file, **common
    )
    from_mean = evaluation.score_arrays(
        "bioclip", arrays.predictions, out_dir=tmp_path / "b", train_mean=tmp_path / "mean.npy", **common
    )

    assert from_mean["sets"] == from_features["sets"]
    assert from_mean["seeds"] == [0, 7] and len(from_mean["sets"]["test"]["one_shot"]["runs"]) == 2


def test_the_mean_of_stored_training_features_is_the_notebook_s(tmp_path, monkeypatch):
    """numpy's mean in the precision of the file, which is mapped: it holds gigabytes, and the mean one row."""
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")
    read_array, simpleshot = evaluation.read_array, evaluation.simpleshot_scores
    read, means = [], []

    def reading(path, **options):
        read.append((path, options))
        return read_array(path, **options)

    def scoring(features, labels, names, mean, **options):
        means.append(mean)
        return simpleshot(features, labels, names, mean, **options)

    monkeypatch.setattr(evaluation, "read_array", reading)
    monkeypatch.setattr(evaluation, "simpleshot_scores", scoring)
    options = {"out_dir": tmp_path / "out", "class_names": ARRAY_NAMES, "seeds": (0,)}
    evaluation.score_arrays(
        "bioclip", arrays.predictions, features=arrays.feature_file, train_features=arrays.train_file, **options
    )

    assert read == [(arrays.train_file, {"mmap_mode": "r"})]
    assert len(means) == 2  # one and five shots
    for mean in means:
        assert mean.dtype == arrays.train.dtype == np.float16
        assert mean.tolist() == np.mean(arrays.train, axis=0).tolist()


def test_score_arrays_records_the_source_it_is_given(tmp_path):
    """The model of the paper, another one put in its place, and a model of one's own with and without a source."""
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")

    def source(key, **options):
        return evaluation.score_arrays(key, arrays.predictions, out_dir=tmp_path / "out", class_names=ARRAY_NAMES, **options)[
            "source"
        ]

    assert source("bioclip") == evaluation.MODEL_BY_KEY["bioclip"].source
    assert source("bioclip", source="local-dir:/runs/mine") == "local-dir:/runs/mine"
    assert source("my-own", kind="clip", source="hf-hub:me/mine") == "hf-hub:me/mine"
    assert source("my-own", kind="clip") == str(arrays.predictions)


def test_score_arrays_of_a_classifier_and_of_a_model_without_features(tmp_path):
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 5, size=60)
    y_pred = np.where(rng.random(60) < 0.7, y_true, rng.integers(0, 5, size=60))
    np.savez(tmp_path / "ViT-B-16-CLF.npz", y_true=y_true, y_pred=y_pred, features=np.zeros((60, 3), dtype=np.float16))

    classifier_scores = evaluation.score_arrays(
        "supervised-vit-b-16", tmp_path / "ViT-B-16-CLF.npz", out_dir=tmp_path / "out", class_names=ARRAY_NAMES
    )
    clip_scores = evaluation.score_arrays(
        "pz-vit-b-16-openai", tmp_path / "ViT-B-16-CLF.npz", out_dir=tmp_path / "out", class_names=ARRAY_NAMES, mode="strict"
    )

    assert list(classifier_scores["sets"]["test"]) == ["samples", "classes", "standard"]
    assert_scores_equal(classifier_scores["sets"]["test"]["standard"], per_rank_scores(y_true, y_pred, ARRAY_NAMES))
    assert list(clip_scores["sets"]["test"]) == ["samples", "classes", "zero_shot"]
    assert_scores_equal(clip_scores["sets"]["test"]["zero_shot"], per_rank_scores(y_true, y_pred, ARRAY_NAMES, mode="strict"))
    assert (tmp_path / "out" / "pz-vit-b-16-openai" / "scores_strict_pooled.json").exists()
    assert not (tmp_path / "out" / "pz-vit-b-16-openai" / "scores.json").exists()


def test_the_kind_is_all_score_arrays_asks_of_a_model_of_ones_own(tmp_path):
    """It relayed «give its source and its kind»: the arrays are the source, and the command has no option for another."""
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")

    with pytest.raises(ValueError) as refused:
        evaluation.score_arrays("my-own", arrays.predictions, out_dir=tmp_path / "out", class_names=ARRAY_NAMES)

    assert str(refused.value).startswith("«my-own» is not a model of the paper (bioclip, ")
    assert str(refused.value).endswith(
        "to score the arrays of another model, say what it is with its kind (clip or classifier)."
    )
    assert "source" not in str(refused.value)
    assert not (tmp_path / "out").exists()


def test_score_arrays_refuses_arrays_that_do_not_fit(tmp_path):
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")
    out = tmp_path / "out"
    np.save(tmp_path / "mean.npy", np.mean(arrays.train, axis=0))

    def archive(name: str, **members) -> Path:
        np.savez(tmp_path / name, **members)
        return tmp_path / name

    def score(predictions, key="bioclip", **options):
        return evaluation.score_arrays(key, predictions, out_dir=out, class_names=ARRAY_NAMES, **options)

    with pytest.raises(ValueError, match="mode must be one of"):
        score(arrays.predictions, mode="lenient")
    with pytest.raises(ValueError, match="has none of"):
        score(archive("no_predictions.npz", y_true=arrays.y_true))
    with pytest.raises(ValueError, match=r"y_true has 80 samples and the predictions 79"):
        score(archive("short.npz", y_true=arrays.y_true, y_pred=arrays.with_prompt[:-1]))
    with pytest.raises(ValueError, match="holds no sample"):
        score(archive("empty.npz", y_true=np.array([], dtype=np.int64), y_pred=np.array([], dtype=np.int64)))
    with pytest.raises(ValueError, match=r"class indices from 0 to 5 and there are 5 class names"):
        score(archive("too_large.npz", y_true=arrays.y_true, y_pred=np.where(arrays.with_prompt == 4, 5, arrays.with_prompt)))
    with pytest.raises(ValueError, match=r"class indices from -1 to 4"):
        score(archive("negative.npz", y_true=arrays.y_true, y_pred=np.where(arrays.with_prompt == 0, -1, arrays.with_prompt)))

    with pytest.raises(ValueError, match="a classifier has none"):
        score(arrays.predictions, key="supervised-vit-b-16", features=arrays.feature_file, train_features=arrays.train_file)
    with pytest.raises(ValueError, match="give train_mean or train_features"):
        score(arrays.predictions, features=arrays.feature_file)
    with pytest.raises(ValueError, match="give train_mean or train_features"):
        score(
            arrays.predictions, features=arrays.feature_file, train_features=arrays.train_file, train_mean=tmp_path / "mean.npy"
        )
    flat = archive("flat.npz", y_true=arrays.y_true, features=np.zeros(80, dtype=np.float16))
    with pytest.raises(ValueError, match=r"flat\.npz: \(80,\) features for 80 labels and a mean of size 6"):
        score(arrays.predictions, features=flat, train_features=arrays.train_file)
    wide = archive("wide.npz", y_true=arrays.y_true, features=np.zeros((80, 7), dtype=np.float16))
    with pytest.raises(ValueError, match=r"\(80, 7\) features for 80 labels and a mean of size 6"):
        score(arrays.predictions, features=wide, train_features=arrays.train_file)
    other_images = archive("other.npz", y_true=np.roll(arrays.y_true, 1), features=arrays.features)
    with pytest.raises(ValueError, match="do not hold the same y_true"):
        score(arrays.predictions, features=other_images, train_features=arrays.train_file)
    assert not out.exists(), "nothing may be written for arrays that were refused"


def classifier_arrays(directory: Path) -> SimpleNamespace:
    """Predictions of a classifier over the five classes of ``ARRAY_NAMES``, and two that index a sixth."""
    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 5, size=60)
    y_pred = np.where(rng.random(60) < 0.7, y_true, rng.integers(0, 5, size=60))
    np.savez(directory / "fits.npz", y_true=y_true, y_pred=y_pred)
    np.savez(directory / "beyond.npz", y_true=np.array([0, 4]), y_pred=np.array([5, 4]))
    return SimpleNamespace(y_true=y_true, y_pred=y_pred, fits=directory / "fits.npz", beyond=directory / "beyond.npz")


def test_the_default_label_space_of_stored_arrays_is_the_one_the_variable_names(tmp_path, monkeypatch, hub):
    arrays = classifier_arrays(tmp_path)
    names = tmp_path / "names.txt"
    names.write_text("\n".join(ARRAY_NAMES) + "\n", encoding="utf-8")
    monkeypatch.setenv(VARIABLE, str(names))

    scores = evaluation.score_arrays("supervised-vit-l-14", arrays.fits, out_dir=tmp_path / "out")

    assert scores["arrays"]["classes"] == 5
    assert_scores_equal(scores["sets"]["test"]["standard"], per_rank_scores(arrays.y_true, arrays.y_pred, ARRAY_NAMES))
    with pytest.raises(ValueError, match="there are 5 class names: these arrays index another label space"):
        evaluation.score_arrays("supervised-vit-l-14", arrays.beyond, out_dir=tmp_path / "out")
    # Names given in the call come before the variable.
    six = [*ARRAY_NAMES, "plantae"]
    given = evaluation.score_arrays("supervised-vit-l-14", arrays.beyond, out_dir=tmp_path / "out", class_names=six)
    assert given["arrays"]["classes"] == 6
    assert hub.calls == [], "with a file named by the variable, the Hub is not asked"


def test_without_names_stored_arrays_are_scored_in_the_label_space_fetched_from_the_hub(tmp_path, hub):
    arrays = classifier_arrays(tmp_path)
    np.savez(tmp_path / "empty.npz", y_true=np.array([], dtype=np.int64), y_pred=np.array([], dtype=np.int64))
    hub.names = list(ARRAY_NAMES)

    scores = evaluation.score_arrays("supervised-vit-l-14", arrays.fits, out_dir=tmp_path / "out")

    assert hub.calls == [(GATED_MODEL, "config.json", PINNED_COMMIT)]
    assert scores["arrays"]["classes"] == 5
    assert_scores_equal(scores["sets"]["test"]["standard"], per_rank_scores(arrays.y_true, arrays.y_pred, ARRAY_NAMES))
    # Arrays that cannot be scored are refused before any name is asked for.
    with pytest.raises(ValueError, match="holds no sample"):
        evaluation.score_arrays("supervised-vit-l-14", tmp_path / "empty.npz", out_dir=tmp_path / "out")
    assert len(hub.calls) == 1
    # A fetch that fails stops the scoring, with the message that says what to do; nothing is written.
    hub.error = ConnectionError("no network")
    with pytest.raises(OSError, match=rf"could not be fetched \(ConnectionError\).*{VARIABLE}"):
        evaluation.score_arrays("supervised-vit-l-14", arrays.fits, out_dir=tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_score_cache_obtains_the_default_names_once(tmp_path, monkeypatch, hub):
    cache = tmp_path / "cache"
    notebook_arrays(cache, "ViT-B-16 BioCLIP", seed=1)
    notebook_arrays(cache, "ViT-B-16 OpenAI-Planktonzilla", seed=3)
    expected = evaluation.score_cache(cache, tmp_path / "given", class_names=ARRAY_NAMES)
    assert list(expected) == ["bioclip", "pz-vit-b-16-openai"] and hub.calls == []

    hub.names = list(ARRAY_NAMES)
    fetched = evaluation.score_cache(cache, tmp_path / "fetched")
    assert hub.calls == [(GATED_MODEL, "config.json", PINNED_COMMIT)], "one request for the directory, not one per model"
    assert fetched == expected

    names = tmp_path / "config.json"
    names.write_text(json.dumps({"num_classes": 5, "label_names": ARRAY_NAMES}), encoding="utf-8")
    monkeypatch.setenv(VARIABLE, str(names))
    assert evaluation.score_cache(cache, tmp_path / "variable") == expected
    assert len(hub.calls) == 1

    monkeypatch.delenv(VARIABLE)
    hub.error = ConnectionError("no network")
    with pytest.raises(OSError, match="could not be fetched"):
        evaluation.score_cache(cache, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_score_cache_scores_the_models_whose_files_are_there(tmp_path):
    cache = tmp_path / "cache"
    bioclip = notebook_arrays(cache, "ViT-B-16 BioCLIP", seed=1)
    bioclip2 = notebook_arrays(cache, "ViT-L-14 BioCLIP2", seed=2)
    (cache / "ViT-L-14 BioCLIP2_test_results.npz").unlink()  # a baseline without its feature file
    trained = notebook_arrays(cache, "ViT-B-16 OpenAI-Planktonzilla", seed=3)
    np.savez(cache / "ViT-L-14-CLF.npz", y_true=bioclip.y_true, y_pred=bioclip.without_prompt)

    scored = evaluation.score_cache(cache, tmp_path / "out", class_names=ARRAY_NAMES)

    assert list(scored) == ["bioclip", "bioclip2", "pz-vit-b-16-openai", "supervised-vit-l-14"]
    assert list(scored["bioclip"]["sets"]["test"]) == ["samples", "classes", "zero_shot", "one_shot", "five_shot"]
    assert list(scored["bioclip2"]["sets"]["test"]) == ["samples", "classes", "zero_shot"]
    # Table 2 has no few-shot row for a model trained on Planktonzilla: its features are not read.
    assert list(scored["pz-vit-b-16-openai"]["sets"]["test"]) == ["samples", "classes", "zero_shot"]
    assert list(scored["supervised-vit-l-14"]["sets"]["test"]) == ["samples", "classes", "standard"]
    assert_scores_equal(
        scored["pz-vit-b-16-openai"]["sets"]["test"]["zero_shot"],
        per_rank_scores(trained.y_true, trained.with_prompt, ARRAY_NAMES),
    )
    assert_scores_equal(
        scored["bioclip2"]["sets"]["test"]["zero_shot"], per_rank_scores(bioclip2.y_true, bioclip2.with_prompt, ARRAY_NAMES)
    )
    expected = simpleshot_scores(bioclip.features, bioclip.y_true, ARRAY_NAMES, np.mean(bioclip.train, axis=0), shots=5)
    assert_scores_equal(scored["bioclip"]["sets"]["test"]["five_shot"]["scores"], expected["scores"])
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(scored)


def test_score_cache_accepts_the_mean_in_place_of_the_training_features(tmp_path):
    cache = tmp_path / "cache"
    arrays = notebook_arrays(cache, "ViT-B-16 BioCLIP")
    reference = evaluation.score_cache(cache, tmp_path / "a", class_names=ARRAY_NAMES)
    np.save(cache / "ViT-B-16 BioCLIP_train_mean.npy", np.mean(arrays.train, axis=0))
    arrays.train_file.unlink()

    scored = evaluation.score_cache(cache, tmp_path / "b", models=["bioclip"], mode="strict", class_names=ARRAY_NAMES)

    assert scored["bioclip"]["arrays"]["train_mean"].endswith("ViT-B-16 BioCLIP_train_mean.npy")
    assert scored["bioclip"]["mode"] == "strict"
    published = evaluation.score_cache(cache, tmp_path / "c", models=["bioclip"], class_names=ARRAY_NAMES)
    assert published["bioclip"]["sets"] == reference["bioclip"]["sets"]


@pytest.mark.parametrize("which", ["predictions", "feature_file", "train_file", "mean_file"])
def test_score_cache_names_the_file_that_was_not_copied_whole(tmp_path, which):
    """A dozen files of gigabytes: «File is not a zip file» does not say which one to copy again."""
    arrays = notebook_arrays(tmp_path / "cache", "ViT-B-16 BioCLIP")
    if which == "mean_file":  # the mean alone, in place of the training features
        arrays.mean_file = tmp_path / "cache" / "ViT-B-16 BioCLIP_train_mean.npy"
        np.save(arrays.mean_file, np.mean(arrays.train, axis=0))
        arrays.train_file.unlink()
    cut = getattr(arrays, which)
    cut.write_bytes(cut.read_bytes()[:-30])

    with pytest.raises(ValueError, match=rf"^{re.escape(str(cut))} is not a whole \.np[yz] file: a copy that did not finish"):
        evaluation.score_cache(tmp_path / "cache", tmp_path / "out", class_names=ARRAY_NAMES)
    assert not (tmp_path / "out").exists()


def test_score_cache_of_unknown_or_absent_models(tmp_path, hub):
    (tmp_path / "cache").mkdir()
    assert evaluation.score_cache(tmp_path / "cache", tmp_path / "out") == {}
    with pytest.raises(ValueError, match="No stored arrays are known for «my-model»"):
        evaluation.score_cache(tmp_path / "cache", tmp_path / "out", models=["my-model"])
    assert hub.calls == [], "no class name is asked for when there is nothing to score"


def test_the_stored_files_of_the_eight_models():
    assert list(evaluation.CACHED_ARRAYS) == [
        "bioclip",
        "bioclip2",
        "pz-vit-b-16-bioclip",
        "pz-vit-b-16-openai",
        "pz-vit-l-14-bioclip2",
        "pz-vit-l-14-laion2b",
        "supervised-vit-b-16",
        "supervised-vit-l-14",
    ]
    assert set(evaluation.CACHED_ARRAYS) == set(MODEL_BY_KEY)
    assert [key for key, files in evaluation.CACHED_ARRAYS.items() if "features" in files] == ["bioclip", "bioclip2"]
    assert evaluation.PREDICTION_MEMBERS == ("y_pred", "y_preds")


# ----------------------------------------------------------------------------------------
# The class names of the paper's experiments
# ----------------------------------------------------------------------------------------


def test_where_the_class_names_are_fetched_from():
    # Written out here too: another model, commit or file would be another list.
    assert evaluation.CLASS_NAMES_REPO_ID == GATED_MODEL
    assert evaluation.CLASS_NAMES_REVISION == PINNED_COMMIT
    assert evaluation.CLASS_NAMES_FILE == "config.json"
    assert evaluation.CLASS_NAMES_ENV == VARIABLE


FORMS = {
    "a JSON list": json.dumps(INVENTED),
    "an indented JSON list after a blank line": "\n" + json.dumps(INVENTED, indent=2) + "\n",
    "a JSON list after a byte-order mark": "\ufeff" + json.dumps(INVENTED),
    "an object with names": json.dumps({"description": "the classes", "names": INVENTED}),
    "the config.json of a classifier": json.dumps({"architecture": "a_classifier", "num_classes": 5, "label_names": INVENTED}),
    "label_names before names": json.dumps({"names": ["another list"], "label_names": INVENTED}),
    "one name per line": "\n".join(INVENTED) + "\n",
    "lines with blanks, spaces and carriage returns": "\r\n".join(
        ["", f"  {INVENTED[0]}", INVENTED[1], "   ", "", f"{INVENTED[2]}\t", *INVENTED[3:], ""]
    ),
    "lines after a byte-order mark": "\ufeff" + "\n".join(INVENTED),
}


@pytest.mark.parametrize("form", list(FORMS))
def test_class_names_are_read_from_each_form_of_file(tmp_path, form):
    path = tmp_path / "names"
    path.write_bytes(FORMS[form].encode("utf-8"))

    assert evaluation.read_class_names(path) == INVENTED
    assert evaluation.read_class_names(str(path)) == INVENTED


REFUSED = {
    "an empty file": ("", "holds no class name"),
    "blank lines only": ("\n  \n\n", "holds no class name"),
    "an empty list": ("[]", "holds no class name"),
    "an empty list in an object": ('{"names": []}', "holds no class name"),
    "a number among the names": ('["alpha", 3]', "entry 1 is 3; a class name is a non-empty string"),
    "null among the names": ('["alpha", null]', "entry 1 is None; a class name is a non-empty string"),
    "a blank name": ('["alpha", "delta", " "]', "entry 2 is ' '; a class name is a non-empty string"),
    "a list among the names": ('[["alpha", "delta"]]', "entry 0 is ['alpha', 'delta']; a class name is a non-empty string"),
    "a name twice in a list": ('["alpha", "delta", "alpha"]', "holds «alpha» twice (entries 0 and 2)"),
    "a name twice in lines": ("alpha\ndelta\n\ndelta \n", "holds «delta» twice (entries 1 and 2)"),
    "an object without the list": ('{"labels": ["alpha"]}', "is a JSON object without `label_names` or `names`"),
    "names that are not a list": ('{"names": "alpha delta"}', "`names` is not a list"),
    "label names keyed by their index": ('{"label_names": {"0": "alpha"}}', "`label_names` is not a list"),
    "a list cut short": ('["alpha", "delta"', "begins like JSON and is not valid JSON"),
    "an object cut short": ('{"label_names": ["alpha",', "begins like JSON and is not valid JSON"),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_a_file_that_is_not_a_list_of_names_is_refused(tmp_path, case):
    content, message = REFUSED[case]
    path = tmp_path / "names.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError) as refusal:
        evaluation.read_class_names(path)

    assert message in str(refusal.value)
    assert str(path) in str(refusal.value), "the message names the file"


def test_a_file_of_names_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"absent\.json"):
        evaluation.read_class_names(tmp_path / "absent.json")


def test_the_names_come_from_the_file_given_then_the_variable_then_the_hub(tmp_path, monkeypatch, hub):
    given, named = tmp_path / "given.txt", tmp_path / "named.json"
    given.write_text("alpha\ndelta\n", encoding="utf-8")
    named.write_text(json.dumps(["alpha", "alpha beta", "delta"]), encoding="utf-8")

    # Neither a file nor the variable: the label names of the model's config.json, at the pinned commit.
    assert evaluation.experiment_class_names() == INVENTED
    assert hub.calls == [(GATED_MODEL, "config.json", PINNED_COMMIT)]
    monkeypatch.setenv(VARIABLE, "")  # set and empty is not set
    assert evaluation.experiment_class_names() == INVENTED
    assert len(hub.calls) == 2

    # The variable: its file, and the Hub is not asked.
    monkeypatch.setenv(VARIABLE, str(named))
    assert evaluation.experiment_class_names() == ["alpha", "alpha beta", "delta"]
    # A file given in the call comes before the variable.
    assert evaluation.experiment_class_names(given) == ["alpha", "delta"]
    assert evaluation.experiment_class_names(str(given)) == ["alpha", "delta"]
    assert len(hub.calls) == 2


def test_the_variable_must_name_a_file_of_names(tmp_path, monkeypatch, hub):
    monkeypatch.setenv(VARIABLE, str(tmp_path / "absent.json"))
    with pytest.raises(
        FileNotFoundError, match=rf"The environment variable {VARIABLE} names .*absent\.json, which is not a file"
    ):
        evaluation.experiment_class_names()
    monkeypatch.setenv(VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="which is not a file"):
        evaluation.experiment_class_names()
    (tmp_path / "twice.txt").write_text("alpha\nalpha\n", encoding="utf-8")
    monkeypatch.setenv(VARIABLE, str(tmp_path / "twice.txt"))
    with pytest.raises(ValueError, match=r"twice\.txt holds «alpha» twice"):
        evaluation.experiment_class_names()
    assert hub.calls == [], "the Hub is no fallback for a variable that is wrong"


def hub_failures() -> list[Exception]:
    """What the Hub's client raises when the file cannot be had, and errors of other kinds."""
    from huggingface_hub import errors

    response = httpx2.Response(
        403, request=httpx2.Request("GET", f"https://huggingface.co/{GATED_MODEL}/resolve/main/config.json")
    )
    return [
        errors.GatedRepoError("403 Forbidden: access to this model is restricted", response=response),  # no token, no access
        errors.LocalEntryNotFoundError("not in the local cache, and the Hub cannot be reached"),  # no network
        ConnectionError("no route to host"),
        ValueError("not an answer of the Hub"),
        RuntimeError("sent with the token hf_NotTheTokenOfAnyone"),
    ]


def test_a_fetch_that_fails_says_how_else_to_give_the_names(hub):
    messages = set()
    for failure in hub_failures():
        hub.error = failure
        with pytest.raises(OSError) as raised:
            evaluation.experiment_class_names()
        message = str(raised.value)
        assert raised.value.__cause__ is failure
        assert f"could not be fetched ({type(failure).__name__})" in message
        assert f"the model {GATED_MODEL} on the Hugging Face Hub, which is gated" in message
        assert f"its owners grant access on its page, https://huggingface.co/{GATED_MODEL}" in message
        assert "--class-names of the pz_paper commands" in message
        assert f"the environment variable {VARIABLE}" in message
        # What the client said may quote a request: it stays in the cause, out of the message.
        assert str(failure) not in message and "hf_NotTheTokenOfAnyone" not in message
        messages.add(message.replace(type(failure).__name__, "…"))
    assert len(messages) == 1, "one message, whatever failed"
    assert len(hub.calls) == 5


def test_an_interrupted_fetch_is_not_a_failed_fetch(hub):
    # Nor is the refusal of a real request by tests/conftest.py, which is not an Exception either:
    # a test that reached the Hub must fail as such, not on this function's message.
    hub.error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        evaluation.experiment_class_names()


def test_a_fetched_config_must_hold_the_label_names(hub):
    hub.content = {"architecture": "a_classifier", "num_classes": 5}
    with pytest.raises(ValueError, match=r"config\.json is a JSON object without `label_names` or `names`"):
        evaluation.experiment_class_names()


def test_the_class_names_are_not_shipped_with_the_package():
    # The list is the label space of a gated model on the Hugging Face Hub: its owners decide who
    # reads it, and this repository is public. A copy of it was once kept in the package's data
    # directory; it is fetched when needed instead (evaluation.experiment_class_names). This test
    # is here so that a copy is not added back by accident, under that name or another.
    data = REPOSITORY / "planktonzilla" / "paper" / "data"
    assert data.is_dir()
    assert not (data / "experiment_class_names.json").exists()
    assert [path.name for path in data.rglob("*") if "class_names" in path.name or "label_names" in path.name] == []
    for path in data.rglob("*.json"):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert not (isinstance(loaded, dict) and {"label_names", "names"} & set(loaded)), f"{path.name} holds a list of names"
    assert not hasattr(evaluation, "EXPERIMENT_CLASS_NAMES_FILE")
