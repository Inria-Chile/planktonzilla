"""
(c) Inria

Tests of planktonzilla.paper.experiment_data: the images of every split on disk, and the shards
CLIP is trained from.

The data is the miniature of the published dataset that tests/test_paper_metadata.py builds:
three parquet shards of several row groups, an image column of real PNG files, four sources
(one of them held out) and images that are not plankton between the others. What a split must
hold is taken from that miniature itself (the image and the lineage of each of its rows) and
from the manifest, which tests/test_paper_splits.py checks against the published script; what a
CLIP shard must hold is encoded again here with PIL, and compared with what
save_planktonzilla_for_clip.py writes for the same rows.

``datasets`` keeps a prepared copy of every directory it loads and finds it again by the name of
the directory and the YAML of its card. Most directories of these tests are called ``data`` on
purpose: a card that does not tell two of them apart gives one the images of the other.

Nothing here touches the network, and ``datasets`` prepares its copies in a temporary cache.
"""

from __future__ import annotations

import bisect
import copy
import errno
import hashlib
import io
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path

import datasets
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from fsspec.spec import AbstractBufferedFile, AbstractFileSystem
from PIL import Image

from planktonzilla.paper import experiment_data, metadata, splits
from planktonzilla.paper.constants import RANKS
from planktonzilla.paper.splits import SplitConfig, SplitManifest
from planktonzilla.planktonzilla_dataset import save_planktonzilla_for_clip
from tests.test_paper_metadata import (
    ACANTHARIA,
    ARTHROPODA,
    HELD_OUT,
    METADATA_COLUMNS,
    PLANTAE,
    Published,
    TrackingFilesystem,
    image_bytes,
    pool_that_tells,
    published_rows,
    write_published,
)
from tests.test_paper_splits import HELD_OUT_ONLY_NAMES, IN_DOMAIN_NAMES, MINIATURE, MINIATURE_SAMPLES

SPLITS = ("train", "validation", "test", "holdout")
SIZES = {split: MINIATURE_SAMPLES[split] for split in SPLITS}  # 70, 18, 19 and 27 images, counted by hand there
COLUMNS = ["image", "label", "dataset", "row_idx", "order", "unseen"]
SHARD_SIZE = 16  # images per CLIP shard in these tests: five shards of training images, two of validation


class Killed(BaseException):
    """Stands for the process being killed: nothing in the code under test catches it."""


@dataclass
class Prepared:
    """A miniature, the manifest of its split, and where the manifest was saved."""

    published: Published
    manifest: SplitManifest
    manifest_dir: Path
    data_dir: Path | None = None

    def rows(self, split: str) -> list[int]:
        """The rows of a split in dataset order."""
        return sorted(self.manifest.rows(split)[metadata.ROW_INDEX].to_list())


def prepare(root: Path, config: SplitConfig = MINIATURE, rows: list[dict] | None = None) -> Prepared:
    published = write_published(root / "published", rows)
    directory = metadata.fetch_metadata(root / "metadata", str(published.root))
    manifest = splits.build_manifest(directory, config)
    return Prepared(published, manifest, splits.save_manifest(manifest, root / "manifest"))


def snapshot(directory: Path) -> dict[str, bytes]:
    """Every file of a directory, by its relative path."""
    return {str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def read_split(data_dir: Path, split: str) -> pa.Table:
    """The files of one split as ``datasets`` reads them: in the order of their names."""
    return pa.concat_tables([pq.read_table(path) for path in sorted((data_dir / split).glob("*.parquet"))])


def jpeg_of(image: bytes, quality: int = 95) -> bytes:
    """What the CLIP exporter must store for an image: its pixels as RGB, encoded as JPEG."""
    buffer = io.BytesIO()
    Image.open(io.BytesIO(image)).convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def members_of(path: Path) -> list[tuple[str, bytes]]:
    with tarfile.open(path) as tar:
        return [(member.name, tar.extractfile(member).read()) for member in tar.getmembers()]


def files_of(data_dir: Path, split: str) -> list[list]:
    """Name, rows and bytes of the files of a split."""
    return [
        [file.name, pq.read_metadata(file).num_rows, file.stat().st_size]
        for file in sorted((data_dir / split).glob("*.parquet"))
    ]


def fingerprint_of(data_dir: Path, digest: str, present: tuple[str, ...] = SPLITS) -> str:
    """The fingerprint of a directory as its definition reads: the manifest, and the files of every split."""
    content = {"manifest_sha256": digest, "files": {split: files_of(data_dir, split) for split in present}}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def front_matter(data_dir: Path) -> dict:
    """The YAML of the card of a directory: what ``datasets`` goes by."""
    return yaml.safe_load((data_dir / "README.md").read_text(encoding="utf-8").split("---")[1])


def is_unfinished(data_dir: Path) -> bool:
    """No summary, and a card that points ``datasets`` at no file."""
    card = front_matter(data_dir)
    assert card == {
        "configs": [
            {"config_name": "default", "default": True, "data_files": [{"split": "train", "path": "not-finished/*.parquet"}]}
        ]
    }
    assert "is not finished" in (data_dir / "README.md").read_text(encoding="utf-8")
    assert not list(data_dir.glob("not-finished*"))
    return not (data_dir / "materialize.json").exists()


def row_numbers(dataset) -> list[int]:
    return experiment_data.column_values(dataset, "row_idx").tolist()


def warnings_in(caplog) -> list[str]:
    """What the module under test warned of, and nothing ``datasets`` may have said."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == experiment_data.__name__ and record.levelname == "WARNING"
    ]


@pytest.fixture(scope="module", autouse=True)
def datasets_cache(tmp_path_factory):
    """Keep what ``datasets.load_dataset`` prepares out of the user's cache, in this process and in spawned ones."""
    cache = tmp_path_factory.mktemp("hf-datasets-cache")
    were_disabled = datasets.are_progress_bars_disabled()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache))
        patch.setenv("HF_DATASETS_CACHE", str(cache))  # read by a worker process when it imports datasets
        datasets.disable_progress_bars()
        yield cache
    if not were_disabled:
        datasets.enable_progress_bars()


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Prepared:
    """The miniature with its four splits materialised. Made once; the tests that use it only read."""
    root = tmp_path_factory.mktemp("experiment")
    prepared = prepare(root)
    prepared.data_dir = experiment_data.materialize(prepared.manifest_dir, root / "data", workers=2)
    return prepared


@pytest.fixture(scope="module")
def clip_dir(world, tmp_path_factory) -> Path:
    """The CLIP shards of the training and validation images, sixteen images a shard, one process."""
    directory = tmp_path_factory.mktemp("clip")
    experiment_data.export_clip_shards(world.data_dir, directory, shard_size=SHARD_SIZE)
    return directory


# ----------------------------------------------------------------------------------------
# materialize: what is written
# ----------------------------------------------------------------------------------------


def test_every_split_holds_the_images_and_the_labels_of_its_rows(world):
    published, names = world.published, world.manifest.label_names
    seen: list[int] = []
    for split in SPLITS:
        table = read_split(world.data_dir, split)
        assert table.column_names == COLUMNS
        expected = world.manifest.table.filter(pl.col("split") == split).sort(metadata.ROW_INDEX)
        rows = table.column("row_idx").to_pylist()
        assert rows == expected[metadata.ROW_INDEX].to_list() == sorted(rows)
        assert len(rows) == SIZES[split]
        for column in ("label", "order", "dataset", "unseen"):
            assert table.column(column).to_pylist() == expected[column].to_list(), (split, column)
        # Against the published rows themselves: the bytes of the image, its lineage, its source.
        images = table.column("image").to_pylist()
        assert [image["bytes"] for image in images] == [published.images[row] for row in rows]
        assert {image["path"] for image in images} == {None}
        assert [names[label] for label in table.column("label").to_pylist()] == [published.lineage(row) for row in rows]
        assert table.column("dataset").to_pylist() == [published.rows[row]["dataset"] for row in rows]
        assert sorted(table.column("order").to_pylist()) == list(range(len(rows)))
        seen += rows
    assert sorted(seen) == [row for row in range(156) if published.is_plankton(row) and published.lineage(row)]
    assert len(seen) == len(set(seen)) == 134


def test_a_file_holds_the_rows_of_one_published_shard(world):
    first = 0
    for index, (_, count) in enumerate(world.published.shards):
        for split in SPLITS:
            expected = [row for row in world.rows(split) if first <= row < first + count]
            assert expected, "every shard of the miniature has rows of every split"
            found = pq.read_table(world.data_dir / split / f"part-{index:05d}.parquet", columns=["row_idx"])
            assert found.column("row_idx").to_pylist() == expected
        first += count
    assert sorted(path.name for path in world.data_dir.iterdir()) == sorted(
        [".progress", "README.md", "manifest", "materialize.json", *SPLITS]
    )
    assert not list(world.data_dir.rglob("*.part"))


def test_the_summary_says_what_the_directory_holds(world):
    assert experiment_data.read_summary(world.data_dir) == {
        "written": SIZES,
        "expected": SIZES,
        "source": str(world.published.root),
        "revision": None,
        "manifest_source": str(world.published.root),
        "manifest_revision": None,
        "manifest_sha256": splits.digest(world.manifest),
        "complete": True,
        "classes": 11,
        "in_domain_classes": 9,
        "fingerprint": fingerprint_of(world.data_dir, splits.digest(world.manifest)),
    }
    assert files_of(world.data_dir, "train")[0][:2] == ["part-00000.parquet", sum(row < 58 for row in world.rows("train"))]
    with pytest.raises(FileNotFoundError, match=r"holds no materialised splits \(materialize\.json\)\. Create them with"):
        experiment_data.read_summary(world.manifest_dir)


def test_the_manifest_is_kept_beside_the_images(world):
    kept = experiment_data.data_manifest(world.data_dir)
    assert kept.table.equals(world.manifest.table)
    assert kept.label_names == world.manifest.label_names
    assert kept.summary == splits.load_manifest(world.manifest_dir).summary
    assert snapshot(world.data_dir / "manifest") == snapshot(world.manifest_dir)


def test_the_card_declares_two_configurations_and_what_they_hold(world):
    digest = splits.digest(world.manifest)
    description = (
        "Planktonzilla, the splits of the experiments of arXiv:2606.00080. "
        f"Split manifest {digest}, files {fingerprint_of(world.data_dir, digest)}."
    )

    def sizes(split: str) -> dict:
        size = sum(file.stat().st_size for file in (world.data_dir / split).glob("*.parquet"))
        return {"name": split, "num_bytes": size, "num_examples": SIZES[split]}

    assert front_matter(world.data_dir) == {
        "configs": [
            {
                "config_name": "default",
                "default": True,
                "data_files": [{"split": split, "path": f"{split}/*.parquet"} for split in ("train", "validation", "test")],
            },
            {"config_name": "holdout", "data_files": [{"split": "holdout", "path": "holdout/*.parquet"}]},
        ],
        "dataset_info": [
            {
                "config_name": "default",
                "description": description,
                "splits": [sizes(split) for split in ("train", "validation", "test")],
            },
            {"config_name": "holdout", "description": description, "splits": [sizes("holdout")]},
        ],
    }
    text = (world.data_dir / "README.md").read_text(encoding="utf-8")
    for split in SPLITS:
        assert f"| {split} | {SIZES[split]} |" in text
    assert "9 classes in training, validation and" in text
    assert "test, 11 with those only the hold-out split has" in text
    assert f"`{world.published.root}`" in text
    assert "for trials only" not in text
    # The description reaches whoever loads the directory, and no warning is given about the card.
    assert datasets.load_dataset(str(world.data_dir), split="test").info.description == description


def test_load_dataset_reads_the_in_domain_splits_by_default(world):
    """What ``pz_train`` does with the directory: no configuration name, three splits, the in-domain classes."""
    loaded = datasets.load_dataset(str(world.data_dir))
    assert list(loaded) == ["train", "validation", "test"]
    assert {split: len(loaded[split]) for split in loaded} == {split: SIZES[split] for split in loaded}
    for split in loaded:
        assert loaded[split].features == experiment_data.split_features(IN_DOMAIN_NAMES)
        assert loaded[split].features["label"].names == IN_DOMAIN_NAMES == world.manifest.in_domain_label_names
    assert datasets.get_dataset_config_names(str(world.data_dir)) == ["default", "holdout"]

    train = loaded["train"]
    rows = world.rows("train")
    for position in (0, 1, 2, len(train) - 1):
        example = train[position]
        row = rows[position]
        source = Image.open(io.BytesIO(world.published.images[row]))
        assert example["image"].mode == source.mode
        assert np.array_equal(np.asarray(example["image"]), np.asarray(source))
        assert example["row_idx"] == row
        assert IN_DOMAIN_NAMES[example["label"]] == world.published.lineage(row)
        assert example["dataset"] == world.published.rows[row]["dataset"]
        assert example["unseen"] is False
    assert {image.mode for image in train["image"]} == {"RGB", "L", "RGBA"}  # stored as they were, whatever their mode


def test_load_dataset_reads_the_hold_out_split_with_every_class(world):
    loaded = datasets.load_dataset(str(world.data_dir), "holdout")
    assert list(loaded) == ["holdout"]
    holdout = loaded["holdout"]
    assert holdout.features["label"].names == IN_DOMAIN_NAMES + HELD_OUT_ONLY_NAMES == world.manifest.label_names
    assert len(holdout) == 27
    rows = world.rows("holdout")
    names = holdout.features["label"].names
    assert [names[label] for label in holdout["label"]] == [world.published.lineage(row) for row in rows]
    assert set(holdout["dataset"]) == {HELD_OUT}
    unseen = [names[label] in HELD_OUT_ONLY_NAMES for label in holdout["label"]]
    assert list(holdout["unseen"]) == unseen
    assert sum(unseen) == 14


def test_split_features_is_the_schema_of_a_split():
    features = experiment_data.split_features(["a", "b c"])
    assert list(features) == COLUMNS
    assert isinstance(features["image"], datasets.Image)
    assert features["label"] == datasets.ClassLabel(names=["a", "b c"])
    assert {name: features[name].dtype for name in ("dataset", "row_idx", "order", "unseen")} == {
        "dataset": "string",
        "row_idx": "int64",
        "order": "int64",
        "unseen": "bool",
    }


def test_load_split_gives_a_split_in_dataset_order(world, caplog):
    for split in SPLITS:
        dataset = experiment_data.load_split(world.data_dir, split)
        assert experiment_data.column_values(dataset, "row_idx").tolist() == world.rows(split)
    assert warnings_in(caplog) == []  # a whole split needs no remark
    assert experiment_data.load_split(world.data_dir, "holdout").features["label"].names == world.manifest.label_names
    assert experiment_data.load_split(str(world.data_dir), "test").features["label"].names == IN_DOMAIN_NAMES
    with pytest.raises(ValueError, match="Unknown split 'holdout_unseen'"):
        experiment_data.load_split(world.data_dir, "holdout_unseen")


def test_column_values_reads_a_column_with_and_without_a_selection(world):
    dataset = experiment_data.load_split(world.data_dir, "holdout")
    rows = world.rows("holdout")
    assert dataset._indices is None
    values = experiment_data.column_values(dataset, "row_idx")
    assert isinstance(values, np.ndarray) and values.dtype == np.int64
    assert values.tolist() == rows == list(dataset["row_idx"])
    for name in ("label", "order", "unseen", "dataset"):
        assert experiment_data.column_values(dataset, name).tolist() == list(dataset[name]), name
    assert experiment_data.column_values(dataset, "unseen").dtype == np.bool_

    picked = [5, 0, 26, 3, 3]
    selection = dataset.select(picked)
    assert selection._indices is not None
    assert experiment_data.column_values(selection, "row_idx").tolist() == [rows[position] for position in picked]
    for name in ("label", "unseen", "dataset"):
        assert experiment_data.column_values(selection, name).tolist() == list(selection[name]), name
    again = selection.select([4, 1])  # a selection of a selection
    assert experiment_data.column_values(again, "row_idx").tolist() == [rows[3], rows[0]]
    contiguous = dataset.select(range(3, 8))  # a slice of the table, with no index mapping
    assert experiment_data.column_values(contiguous, "row_idx").tolist() == rows[3:8]


def test_published_order_is_the_order_of_the_manifest(world):
    """The order the published script gives a split: what the CLIP shards are cut in."""
    for split in SPLITS:
        ordered = experiment_data.published_order(experiment_data.load_split(world.data_dir, split))
        in_manifest = world.manifest.rows(split)
        assert experiment_data.column_values(ordered, "row_idx").tolist() == in_manifest[metadata.ROW_INDEX].to_list()
        assert experiment_data.column_values(ordered, "order").tolist() == list(range(SIZES[split]))
        assert experiment_data.column_values(ordered, "label").tolist() == in_manifest["label"].to_list()
    train = experiment_data.load_split(world.data_dir, "train")
    assert experiment_data.column_values(experiment_data.published_order(train), "row_idx").tolist() != world.rows("train")
    with pytest.raises(ValueError, match="repeated `order` values"):
        experiment_data.published_order(train.select([0, 0, 1]))


def test_the_copy_does_not_depend_on_the_number_of_threads(world, tmp_path):
    one = experiment_data.materialize(world.manifest_dir, tmp_path / "one", workers=1)
    four = experiment_data.materialize(world.manifest_dir, tmp_path / "four", workers=4)
    assert snapshot(one) == snapshot(four) == snapshot(world.data_dir)


# ----------------------------------------------------------------------------------------
# The prepared copies of `datasets`: one per content, never one per name
# ----------------------------------------------------------------------------------------


def test_two_directories_of_the_same_name_are_not_mistaken_for_each_other(world, tmp_path):
    """Same name, same card but for the fingerprint, same sizes: another seed gives every split other images."""
    other = prepare(tmp_path / "other", SplitConfig(held_out=(HELD_OUT,), seed=43))
    other.data_dir = experiment_data.materialize(other.manifest_dir, tmp_path / "other" / "data")
    assert other.data_dir.name == world.data_dir.name == "data"
    assert experiment_data.read_summary(other.data_dir)["written"] == SIZES
    assert other.rows("train") != world.rows("train") and other.rows("test") != world.rows("test")

    ours = datasets.load_dataset(str(world.data_dir))  # prepared first: the copy a careless card would hand out twice
    theirs = datasets.load_dataset(str(other.data_dir))
    for split in ("train", "validation", "test"):
        assert row_numbers(ours[split]) == world.rows(split)
        assert row_numbers(theirs[split]) == other.rows(split)
        assert row_numbers(experiment_data.load_split(other.data_dir, split)) == other.rows(split)
    assert theirs["train"].cache_files != ours["train"].cache_files
    # The hold-out rows are the same in both (the held-out source is not split), their order is not.
    held_out = datasets.load_dataset(str(other.data_dir), "holdout", split="holdout")
    assert row_numbers(held_out) == other.rows("holdout") == world.rows("holdout")
    assert row_numbers(experiment_data.published_order(held_out)) == other.manifest.rows("holdout")["row_idx"].to_list()

    # The same content under the same name is the same prepared copy: nothing is prepared twice.
    twin = experiment_data.materialize(world.manifest_dir, tmp_path / "twin" / "data")
    assert datasets.load_dataset(str(twin))["train"].cache_files[0]["filename"] == ours["train"].cache_files[0]["filename"]


def test_a_directory_is_read_anew_after_images_were_added_to_it(world, tmp_path):
    """A trial on the first shard, then the whole copy into the same directory: the trial must not be served again."""
    out = tmp_path / "data"
    experiment_data.materialize(world.manifest_dir, out, max_shards=1)
    first = {split: [row for row in world.rows(split) if row < 58] for split in SPLITS}
    trial = datasets.load_dataset(str(out))
    assert {split: row_numbers(trial[split]) for split in trial} == {
        split: first[split] for split in ("train", "validation", "test")
    }
    assert row_numbers(datasets.load_dataset(str(out), "holdout", split="holdout")) == first["holdout"]
    assert "for trials only" in (out / "README.md").read_text(encoding="utf-8")

    experiment_data.materialize(world.manifest_dir, out)
    whole = datasets.load_dataset(str(out))
    assert {split: row_numbers(whole[split]) for split in whole} == {
        split: world.rows(split) for split in ("train", "validation", "test")
    }
    assert row_numbers(experiment_data.load_split(out, "holdout")) == world.rows("holdout")
    assert "for trials only" not in (out / "README.md").read_text(encoding="utf-8")


def test_a_card_that_was_not_written_for_the_files_is_refused(world, tmp_path, monkeypatch):
    """The card an earlier version wrote names the splits and nothing else: every directory of one name looks alike."""
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", splits=("test",))
    written = snapshot(out)
    card = (out / "README.md").read_text(encoding="utf-8")
    summary = experiment_data.read_summary(out)
    message = r"The card of .* \(README\.md\) is not the one written for the files materialize\.json records"

    without_info = card[: card.index("dataset_info:")] + card[card.index("---\n\n# Planktonzilla") :]
    assert yaml.safe_load(without_info.split("---")[1]) == {
        "configs": [{"config_name": "default", "default": True, "data_files": [{"split": "test", "path": "test/*.parquet"}]}]
    }
    cases = {
        "the card of an earlier version": (without_info, summary),
        "the card of other files": (card.replace(summary["fingerprint"], "0" * 64), summary),
        "the summary of an earlier version": (card, {key: value for key, value in summary.items() if key != "fingerprint"}),
        "no card": (None, summary),
    }
    for case, (text, recorded) in cases.items():
        (out / "README.md").unlink()
        if text is not None:
            (out / "README.md").write_text(text, encoding="utf-8")
        (out / "materialize.json").write_text(json.dumps(recorded), encoding="utf-8")
        with pytest.raises(RuntimeError, match=message):
            experiment_data.load_split(out, "test")
        with pytest.raises(RuntimeError, match=message):
            experiment_data.export_clip_shards(out, tmp_path / case, splits="test")
        assert not (tmp_path / case).exists()
        # Running the copy again writes both anew, and reads no image.
        calls = copies_recorded(monkeypatch)
        experiment_data.materialize(world.manifest_dir, out, splits=("test",))
        assert calls == []
        assert snapshot(out) == written
        assert row_numbers(experiment_data.load_split(out, "test")) == world.rows("test")


def test_datasets_counts_the_images_against_the_card(world, tmp_path):
    """Files changed behind the card: ``datasets`` itself refuses them, for ``pz_train``, and says neither where nor why."""
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "changed", splits=("test", "holdout"))
    shutil.copy(out / "test" / "part-00000.parquet", out / "test" / "part-00009.parquet")
    with pytest.raises(datasets.exceptions.NonMatchingSplitsSizesError, match="num_examples=19") as refusal:
        datasets.load_dataset(str(out))
    assert str(out) not in str(refusal.value)
    with pytest.raises(RuntimeError, match=rf"^{re.escape(str(out / 'test'))} holds \d+ images in \d files, and "):
        experiment_data.load_split(out, "test")
    assert len(experiment_data.load_split(out, "holdout")) == 27  # the other configuration is as it was written


def test_hidden_files_beside_the_images_are_no_images(world, tmp_path):
    """macOS can leave «._part-00000.parquet» beside a file it copies to a disk of another kind; `datasets` skips it."""
    out = Path(shutil.copytree(world.data_dir, tmp_path / "elsewhere"))
    images = list(out.rglob("*.parquet"))
    assert images
    for path in images:
        path.with_name("._" + path.name).write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        ")
    for split in SPLITS:
        assert row_numbers(experiment_data.load_split(out, split)) == world.rows(split)
    card, summary = (out / "README.md").read_bytes(), (out / "materialize.json").read_bytes()
    experiment_data.materialize(world.manifest_dir, out)  # nothing is left to copy, and the record stays what it was
    assert (out / "README.md").read_bytes() == card and (out / "materialize.json").read_bytes() == summary


def test_a_file_of_a_split_the_card_does_not_name_is_no_reason_to_refuse(world, tmp_path):
    """A run that was killed can leave one of a split that no run has finished; `datasets` does not read it."""
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", splits=("test",))
    (out / "train").mkdir()
    shutil.copy(world.data_dir / "train" / "part-00000.parquet", out / "train")
    assert row_numbers(experiment_data.load_split(out, "test")) == world.rows("test")


@pytest.mark.parametrize("damage", ["cut", "missing"])
def test_a_directory_that_was_not_copied_whole_is_named(world, tmp_path, damage):
    """The images are copied on one machine and read on another: 30 GB in a hundred files, one of which did not arrive."""
    out = tmp_path / "elsewhere"
    shutil.copytree(world.data_dir, out)
    lost = out / "train" / "part-00001.parquet"
    rows = experiment_data.parquet_footer(lost).num_rows
    assert 0 < rows < 70 == experiment_data.read_summary(out)["written"]["train"]
    if damage == "cut":
        lost.write_bytes(lost.read_bytes()[:-100])
        refusal, message = ValueError, rf"^{re.escape(str(lost))} is not a whole Parquet file "
    else:
        lost.unlink()
        refusal = RuntimeError
        message = (
            rf"^{re.escape(str(out / 'train'))} holds {70 - rows} images in \d files, and materialize\.json records 70 for "
            r"«train».*: files are missing, of a copy of the directory that did not finish, or were added\. Copy the directory"
        )
    for split in ("train", "test"):  # `datasets` reads the files of the one to prepare the other
        with pytest.raises(refusal, match=message):
            experiment_data.load_split(out, split)
    with pytest.raises(refusal, match=message):
        experiment_data.export_clip_shards(out, tmp_path / "clip", splits="validation")
    assert not (tmp_path / "clip").exists()
    assert row_numbers(experiment_data.load_split(out, "holdout")) == world.rows("holdout")


@pytest.mark.parametrize("absent", [("train",), ("validation",), ("train", "validation", "test")], ids="-".join)
def test_a_split_that_datasets_looks_for_is_named_when_none_of_its_files_is_there(world, tmp_path, absent):
    """The images of the hold-out copied alone, to embed them elsewhere: "No (supported) data files found", it said."""
    out = Path(shutil.copytree(world.data_dir, tmp_path / "elsewhere"))
    for name in absent:
        shutil.rmtree(out / name)
    asked = [split for split in SPLITS if split not in absent]
    assert "holdout" in asked
    for split in asked:
        message = (
            rf"^{re.escape(str(out / absent[0]))} holds 0 images in 0 files, and materialize\.json records \d+ for "
            rf"«{absent[0]}», which `datasets` looks for to load «{split}»: files are missing"
        )
        with pytest.raises(RuntimeError, match=message):
            experiment_data.load_split(out, split)


def test_the_in_domain_splits_are_loaded_without_the_hold_out(world, tmp_path):
    out = Path(shutil.copytree(world.data_dir, tmp_path / "elsewhere"))
    shutil.rmtree(out / "holdout")
    assert row_numbers(experiment_data.load_split(out, "test")) == world.rows("test")


def test_load_split_counts_what_datasets_returns(world, monkeypatch):
    """The last check: whatever the library hands back has the number of images the summary records."""
    load_dataset = datasets.load_dataset
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: load_dataset(*args, **kwargs).select(range(5)))
    with pytest.raises(
        RuntimeError, match=r"`datasets` returned 5 images for the «test» split of .*, materialize.json records 19"
    ):
        experiment_data.load_split(world.data_dir, "test")


# ----------------------------------------------------------------------------------------
# materialize: interrupted, continued, extended
# ----------------------------------------------------------------------------------------


def copies_recorded(monkeypatch) -> list[tuple[int, tuple[str, ...]]]:
    """Record the shard and the splits of every call that reads images; none is made in a directory that can be loaded."""
    copy_rows = experiment_data._copy_rows
    calls: list[tuple[int, tuple[str, ...]]] = []

    def recording(filesystem, path, shard, out_dir, wanted, *rest):
        assert is_unfinished(out_dir)
        calls.append((shard["index"], tuple(wanted)))
        return copy_rows(filesystem, path, shard, out_dir, wanted, *rest)

    monkeypatch.setattr(experiment_data, "_copy_rows", recording)
    return calls


def test_an_interrupted_copy_is_continued_to_the_same_files(world, tmp_path, monkeypatch):
    clean = snapshot(world.data_dir)
    out = tmp_path / "data"
    check_rows = experiment_data._check_rows
    checked: list[str] = []

    def dying(found, expected, names, shard):
        checked.append(shard)
        # From the second row group of the second shard on (its first one is already written). The
        # third shard may have been started before the failure of the second was seen: it dies too.
        if len(checked) >= 6:
            raise Killed
        return check_rows(found, expected, names, shard)

    monkeypatch.setattr(experiment_data, "_check_rows", dying)
    with pytest.raises(Killed):
        experiment_data.materialize(world.manifest_dir, out, workers=1)
    monkeypatch.setattr(experiment_data, "_check_rows", check_rows)
    assert checked[:6] == ["train-00000-of-00003.parquet"] * 4 + ["train-00001-of-00003.parquet"] * 2

    # The first shard is done and marked; of the second, nothing is left; no summary, no card.
    assert (out / ".progress" / "part-00000.json").exists()
    assert not (out / ".progress" / "part-00001.json").exists()
    assert json.loads((out / ".progress" / "part-00000.json").read_text()) == {
        split: sum(row < 58 for row in world.rows(split)) for split in SPLITS
    }
    for split in SPLITS:
        assert (out / split / "part-00000.parquet").read_bytes() == clean[f"{split}/part-00000.parquet"]
        assert not (out / split / "part-00001.parquet").exists()
    assert not list(out.rglob("*.part"))

    # Nothing reads a part of the splits for the whole: not this module, and not `datasets`, which
    # without a card would take the directories train, validation and test for what they are called.
    assert is_unfinished(out)
    message = r"The copy of the splits in .* is not finished \(materialize\.json is written last\)"
    with pytest.raises(FileNotFoundError, match=message):
        experiment_data.load_split(out, "train")
    with pytest.raises(FileNotFoundError, match=message):
        experiment_data.export_clip_shards(out, tmp_path / "clip")
    for options in ({}, {"streaming": True}, {"name": "holdout"}):
        with pytest.raises(datasets.exceptions.DataFilesNotFoundError):
            datasets.load_dataset(str(out), **options)
    (out / "README.md").unlink()
    without_card = datasets.load_dataset(str(out), streaming=True)  # what the card is there to prevent
    assert sorted(without_card) == ["test", "train", "validation"]
    assert sum(1 for _ in without_card["train"]) == sum(row < 58 for row in world.rows("train"))

    # What a process killed outright leaves of the shards it was writing: of one that is read again,
    # and of one whose images were copied by another run since.
    (out / "holdout" / "part-00002.parquet.part").write_bytes(b"half a file")
    (out / "train" / "part-00000.parquet.part").write_bytes(b"half a file")
    calls = copies_recorded(monkeypatch)
    experiment_data.materialize(world.manifest_dir, out, workers=1)
    assert 0 not in [index for index, _ in calls] and (1, SPLITS) in calls
    assert snapshot(out) == clean


@pytest.mark.parametrize(("name", "nth"), [("part-00001.json", 1), ("README.md", 1), ("README.md", 2), ("materialize.json", 1)])
def test_a_full_disk_leaves_no_part_of_a_record_of_the_copy(world, tmp_path, monkeypatch, name, nth):
    """The next run and `datasets` go by the markers, the card and the summary: half of one must not be there for them."""
    out = tmp_path / "data"
    write_text, writes = Path.write_text, []

    def full_disk(self, data, *arguments, **options):
        if self.name.startswith(name):
            writes.append(self.name)
            if len(writes) == nth:
                write_text(self, data[: len(data) // 2], *arguments, **options)
                raise OSError(errno.ENOSPC, "No space left on device")
        return write_text(self, data, *arguments, **options)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(Path, "write_text", full_disk)
        experiment_data.materialize(world.manifest_dir, out, workers=1)

    assert len(writes) == nth
    left = sorted(path.name for path in out.rglob("*") if path.name.startswith(name))
    if nth == 1:
        assert left == []
    else:  # the card that says that the copy is not finished, which the one that failed was to replace
        assert left == [name] and is_unfinished(out)
    experiment_data.materialize(world.manifest_dir, out)
    assert snapshot(out) == snapshot(world.data_dir)


@pytest.mark.parametrize("name", ["export.json", "sizes.json"])
def test_a_full_disk_leaves_no_part_of_a_record_of_the_export(world, tmp_path, monkeypatch, name):
    """The next export goes by the one, and `pz_train_clip` takes the other for the sign that every shard is there."""
    out = tmp_path / "clip"
    write_text = Path.write_text

    def full_disk(self, data, *arguments, **options):
        if not self.name.startswith(name):
            return write_text(self, data, *arguments, **options)
        write_text(self, data[: len(data) // 2], *arguments, **options)
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(Path, "write_text", full_disk)
        experiment_data.export_clip_shards(world.data_dir, out, splits="test", shard_size=SHARD_SIZE)
    assert not [path for path in out.rglob("*") if path.name.startswith(name)]
    report = experiment_data.export_clip_shards(world.data_dir, out, splits="test", shard_size=SHARD_SIZE)
    assert report["test"]["complete"] is True
    assert sum(json.loads((out / "test" / "sizes.json").read_text(encoding="utf-8")).values()) == 19


def test_a_shard_without_its_marker_is_copied_again(world, tmp_path, monkeypatch):
    """The files are renamed before the marker is written: a crash between the two must cost one shard, not the copy."""
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", workers=1)
    clean = snapshot(out)
    (out / ".progress" / "part-00001.json").unlink()
    calls = copies_recorded(monkeypatch)
    experiment_data.materialize(world.manifest_dir, out)
    assert calls == [(1, SPLITS)]
    assert snapshot(out) == clean
    calls.clear()
    experiment_data.materialize(world.manifest_dir, out)  # nothing left to do
    assert calls == []
    assert snapshot(out) == clean


def test_a_damaged_record_of_a_copy_is_named(world, clip_dir, tmp_path):
    out = Path(shutil.copytree(world.data_dir, tmp_path / "data"))
    for record in (out / "materialize.json", out / ".progress" / "part-00001.json"):
        whole = record.read_text(encoding="utf-8")
        record.write_text(whole[:-10], encoding="utf-8")
        with pytest.raises(ValueError, match=rf"^{re.escape(str(record))} is not a whole JSON file"):
            if record.name == "materialize.json":
                experiment_data.read_summary(out)
            else:
                experiment_data.materialize(world.manifest_dir, out)
        record.write_text(whole, encoding="utf-8")
    shards = Path(shutil.copytree(clip_dir, tmp_path / "clip"))
    (shards / "export.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"^{re.escape(str(shards / 'export.json'))} is not a whole JSON file"):
        experiment_data.export_clip_shards(world.data_dir, shards, shard_size=SHARD_SIZE)


def test_files_removed_from_a_finished_copy_are_noticed(world, tmp_path):
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data")
    removed = out / "train" / "part-00001.parquet"
    removed.write_bytes(removed.read_bytes()[:-9])  # a part of it is there: named
    with pytest.raises(ValueError, match=rf"^{re.escape(str(removed))} is not a whole Parquet file"):
        experiment_data.materialize(world.manifest_dir, out)
    removed.unlink()
    with pytest.raises(RuntimeError, match="files were added to the split directories, or removed from them"):
        experiment_data.materialize(world.manifest_dir, out)


def test_splits_can_be_added_by_a_later_call(world, tmp_path, monkeypatch):
    out = tmp_path / "data"
    calls = copies_recorded(monkeypatch)
    experiment_data.materialize(world.manifest_dir, out, splits=("holdout",))
    assert sorted(calls) == [(index, ("holdout",)) for index in range(3)]
    assert sorted(path.name for path in out.iterdir()) == [".progress", "README.md", "holdout", "manifest", "materialize.json"]
    summary = experiment_data.read_summary(out)
    assert (summary["written"], summary["expected"], summary["complete"]) == ({"holdout": 27}, {"holdout": 27}, True)
    assert datasets.get_dataset_config_names(str(out)) == ["holdout"]
    assert len(experiment_data.load_split(out, "holdout")) == 27
    with pytest.raises(FileNotFoundError, match="has no «train» split; add it with `pz_paper materialize --splits train`"):
        experiment_data.load_split(out, "train")
    holdout_files = {name: content for name, content in snapshot(out).items() if name.startswith("holdout/")}

    calls.clear()
    experiment_data.materialize(world.manifest_dir, out, splits="train")  # a single name is a split, not its letters
    assert sorted(calls) == [(index, ("train",)) for index in range(3)]
    assert experiment_data.read_summary(out)["written"] == {"train": 70, "holdout": 27}
    assert datasets.get_dataset_config_names(str(out)) == ["default", "holdout"]
    loaded = datasets.load_dataset(str(out))
    assert list(loaded) == ["train"] and row_numbers(loaded["train"]) == world.rows("train")
    assert row_numbers(experiment_data.load_split(out, "holdout")) == world.rows("holdout")

    calls.clear()
    experiment_data.materialize(world.manifest_dir, out)  # the rest
    assert sorted(calls) == [(index, ("validation", "test")) for index in range(3)]
    assert snapshot(out) == snapshot(world.data_dir)
    assert {name: content for name, content in snapshot(out).items() if name.startswith("holdout/")} == holdout_files

    with pytest.raises(ValueError, match=r"Unknown split\(s\) \['holdout_unseen'\]"):
        experiment_data.materialize(world.manifest_dir, out, splits=("train", "holdout_unseen"))


def test_a_split_that_an_earlier_run_left_partial_is_named(world, tmp_path, monkeypatch, caplog):
    """The hold-out copy is interrupted, then the other splits are copied whole: the directory loads, and says what it lacks."""
    out = tmp_path / "data"
    copy_rows = experiment_data._copy_rows

    def dying(filesystem, path, shard, *rest):
        if shard["index"] >= 1:
            raise Killed
        return copy_rows(filesystem, path, shard, *rest)

    monkeypatch.setattr(experiment_data, "_copy_rows", dying)
    with pytest.raises(Killed):
        experiment_data.materialize(world.manifest_dir, out, splits="holdout", workers=1)
    monkeypatch.setattr(experiment_data, "_copy_rows", copy_rows)
    assert is_unfinished(out)
    part = [row for row in world.rows("holdout") if row < 58]
    assert 0 < len(part) < 27

    experiment_data.materialize(world.manifest_dir, out, splits=("train", "validation", "test"))
    summary = experiment_data.read_summary(out)
    assert summary["written"] == {"train": 70, "validation": 18, "test": 19, "holdout": len(part)}
    assert (summary["expected"], summary["complete"]) == (SIZES, False)
    held = f"{out} holds {len(part)} of the 27 images of «holdout»"
    advice = "Complete it with `pz_paper materialize --splits holdout`."
    assert warnings_in(caplog) == [f"{held}, from an earlier run that was limited or interrupted. {advice}"]
    card = (out / "README.md").read_text(encoding="utf-8")
    assert f"Not every image is here, only {len(part)} of the 27 images of `holdout`: a copy that was limited" in card

    caplog.clear()
    assert row_numbers(experiment_data.load_split(out, "train")) == world.rows("train")
    assert warnings_in(caplog) == []
    assert row_numbers(experiment_data.load_split(out, "holdout")) == part
    assert warnings_in(caplog) == [f"{held}: a part of the split, for trials only."]

    caplog.clear()
    experiment_data.materialize(world.manifest_dir, out, splits="holdout")
    assert warnings_in(caplog) == []
    assert snapshot(out) == snapshot(world.data_dir)
    assert row_numbers(experiment_data.load_split(out, "holdout")) == world.rows("holdout")
    assert warnings_in(caplog) == []


def test_max_shards_makes_a_partial_copy_and_says_so(world, tmp_path, caplog):
    out = tmp_path / "data"
    experiment_data.materialize(world.manifest_dir, out, max_shards=1)
    in_first_shard = {split: sum(row < 58 for row in world.rows(split)) for split in SPLITS}
    summary = experiment_data.read_summary(out)
    assert summary["written"] == in_first_shard
    assert summary["expected"] == SIZES
    assert summary["complete"] is False
    assert all(0 < in_first_shard[split] < SIZES[split] for split in SPLITS)
    assert sorted(path.name for path in (out / ".progress").iterdir()) == ["part-00000.json"]
    assert warnings_in(caplog) == []  # the run itself was asked for a part
    train = experiment_data.load_split(out, "train")
    assert experiment_data.column_values(train, "row_idx").tolist() == [row for row in world.rows("train") if row < 58]
    part = f"{out} holds {in_first_shard['train']} of the 70 images of «train»"
    assert warnings_in(caplog) == [f"{part}: a part of the split, for trials only."]

    caplog.clear()
    report = experiment_data.export_clip_shards(out, tmp_path / "clip", splits="train", shard_size=SHARD_SIZE)
    assert report["train"]["samples"] == in_first_shard["train"]
    assert warnings_in(caplog)[0] == f"{part}; the shards will be those of that part."

    experiment_data.materialize(world.manifest_dir, out, max_shards=2)
    assert experiment_data.read_summary(out)["complete"] is False
    assert row_numbers(experiment_data.load_split(out, "train")) == [row for row in world.rows("train") if row < 97]
    experiment_data.materialize(world.manifest_dir, out)
    assert snapshot(out) == snapshot(world.data_dir)
    assert row_numbers(experiment_data.load_split(out, "train")) == world.rows("train")
    # The shards of the part are not those of the whole split: the export is not continued over them.
    with pytest.raises(ValueError, match=rf"of an export of {in_first_shard['train']} images; this one has 70"):
        experiment_data.export_clip_shards(out, tmp_path / "clip", splits="train", shard_size=SHARD_SIZE)


def test_a_limited_run_after_a_full_one_keeps_the_full_counts(world, tmp_path):
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data")
    complete = snapshot(out)
    experiment_data.materialize(world.manifest_dir, out, max_shards=1)
    assert snapshot(out) == complete
    assert experiment_data.read_summary(out)["complete"] is True
    experiment_data.materialize(world.manifest_dir, out, max_shards=3)  # as many as there are: the whole dataset
    experiment_data.materialize(world.manifest_dir, out, max_shards=30)
    assert snapshot(out) == complete
    for count in (0, -1):
        with pytest.raises(ValueError, match="it is a number of shards to read, at least one"):
            experiment_data.materialize(world.manifest_dir, out, max_shards=count)


def test_a_shard_without_wanted_rows_is_not_opened(tmp_path, monkeypatch):
    """The last shard holds no plankton: nothing of it is read, and no file is written for it."""
    rows = published_rows()
    plankton = [row for row in rows if row["plankton"] is True]
    others = [row for row in rows if row["plankton"] is not True]
    assert (len(plankton), len(others)) == (139, 17)
    published = write_published(tmp_path / "published", plankton + others, shard_rows=(70, 69, 17))
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(published.root))
    manifest_dir = splits.save_manifest(splits.build_manifest(directory, MINIATURE), tmp_path / "manifest")

    tracked = TrackingFilesystem()
    list_shards = experiment_data._list_shards
    monkeypatch.setattr(experiment_data, "_list_shards", lambda source, revision: (tracked, list_shards(source, revision)[1]))
    out = experiment_data.materialize(manifest_dir, tmp_path / "data", workers=1)
    assert tracked.opened == ["train-00000-of-00003.parquet", "train-00001-of-00003.parquet"]
    assert json.loads((out / ".progress" / "part-00002.json").read_text()) == dict.fromkeys(SPLITS, 0)
    assert not list(out.rglob("part-00002.parquet"))
    assert experiment_data.read_summary(out)["written"] == SIZES


def test_a_trial_on_shards_without_plankton_leaves_nothing_to_load(tmp_path):
    rows = published_rows()
    others = [row for row in rows if row["plankton"] is not True]
    plankton = [row for row in rows if row["plankton"] is True]
    published = write_published(tmp_path / "published", others + plankton, shard_rows=(17, 70, 69))
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(published.root))
    manifest_dir = splits.save_manifest(splits.build_manifest(directory, MINIATURE), tmp_path / "manifest")

    out = experiment_data.materialize(manifest_dir, tmp_path / "data", max_shards=1)
    summary = experiment_data.read_summary(out)
    assert (summary["written"], summary["expected"], summary["complete"]) == (dict.fromkeys(SPLITS, 0), SIZES, False)
    assert sorted(path.name for path in out.iterdir()) == [".progress", "README.md", "manifest", "materialize.json"]
    with pytest.raises(datasets.exceptions.DataFilesNotFoundError):
        datasets.load_dataset(str(out))
    with pytest.raises(FileNotFoundError, match=r"holds no image of «train»: a part of each split was copied \(max_shards\)"):
        experiment_data.load_split(out, "train")
    with pytest.raises(FileNotFoundError, match="has no «train» split to export"):
        experiment_data.export_clip_shards(out, tmp_path / "clip")
    experiment_data.materialize(manifest_dir, out)
    assert experiment_data.read_summary(out)["written"] == SIZES
    assert {split: len(dataset) for split, dataset in datasets.load_dataset(str(out)).items()} == {
        "train": 70,
        "validation": 18,
        "test": 19,
    }


def test_images_can_come_from_another_copy_of_the_same_shards(world, tmp_path):
    moved = tmp_path / "download"
    shutil.copytree(world.published.root, moved)
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", source=str(moved))
    summary = experiment_data.read_summary(out)
    assert (summary["source"], summary["manifest_source"]) == (str(moved), str(world.published.root))
    produced = snapshot(out)
    expected = snapshot(world.data_dir)
    assert produced.keys() == expected.keys()
    # The card and the summary name the directory the images were read from; nothing else differs.
    assert {name for name in produced if produced[name] != expected[name]} == {"README.md", "materialize.json"}


def test_a_dropped_connection_is_retried_while_images_are_copied(world, tmp_path, monkeypatch):
    import httpx2

    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    tracked = TrackingFilesystem([httpx2.ReadTimeout("timed out"), ConnectionResetError("reset")])
    list_shards = experiment_data._list_shards
    monkeypatch.setattr(experiment_data, "_list_shards", lambda source, revision: (tracked, list_shards(source, revision)[1]))
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", workers=1, retries=3, retry_wait=2.0)
    assert naps == [2.0, 4.0]
    assert tracked.opened[:3] == ["train-00000-of-00003.parquet"] * 3
    assert snapshot(out) == snapshot(world.data_dir)

    tracked.failures = [TimeoutError("timed out")] * 2
    with pytest.raises(RuntimeError, match=r"Could not read the shard train-00000-of-00003\.parquet after 2 attempts"):
        experiment_data.materialize(world.manifest_dir, tmp_path / "second", workers=1, retries=2, retry_wait=0.5)
    assert naps == [2.0, 4.0, 0.5]


def test_a_write_the_output_refuses_ends_the_copy_at_once_and_says_where(world, tmp_path, monkeypatch):
    """A full disk was taken for a failed download: the shard was read from the source five times, with waits.

    What is retried reads a shard and writes its rows, so a write that fails went through the rule for reads, and
    the run ended with "Could not read the shard". The writer that could not write cannot write its footer either:
    it raises again when it is closed, which left the partial files of the splits after it.
    """
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    tracked = TrackingFilesystem()
    list_shards = experiment_data._list_shards
    monkeypatch.setattr(experiment_data, "_list_shards", lambda source, revision: (tracked, list_shards(source, revision)[1]))
    write_table, close = pq.ParquetWriter.write_table, pq.ParquetWriter.close
    full = OSError(errno.ENOSPC, "Error writing bytes to file. Detail: [errno 28] No space left on device")
    writes: list[str] = []
    closed: list[str] = []

    def name(writer) -> str:
        return f"{writer.where.parent.name}/{writer.where.name}"

    def writing(self, table, *args, **kwargs):
        writes.append(name(self))
        if len(writes) == 3:
            raise full
        return write_table(self, table, *args, **kwargs)

    def closing(self):
        closed.append(name(self))
        close(self)
        if len(closed) == 1:
            raise full  # after the file is closed, as the footer that cannot be written

    monkeypatch.setattr(pq.ParquetWriter, "write_table", writing)
    monkeypatch.setattr(pq.ParquetWriter, "close", closing)
    out = tmp_path / "data"

    with pytest.raises(OSError, match="could not be written") as refused:
        experiment_data.materialize(world.manifest_dir, out, workers=1, retries=3, retry_wait=2.0)

    assert refused.value.errno == errno.ENOSPC and refused.value.__cause__ is full
    assert refused.value.strerror == (
        f"The images of the shard train-00000-of-00003.parquet could not be written to {out} "
        "(Error writing bytes to file. Detail: [errno 28] No space left on device). "
        "What was copied before is kept: free some space, or lift the limit, and run this again."
    )
    # Read once and never waited for. (The next shard may have been started before the failure was seen.)
    assert naps == [] and tracked.opened.count("train-00000-of-00003.parquet") == 1
    # Every writer of the shard is closed, also after the one that raised when it was closed, and its files are gone.
    first = [part for part in writes[:3] if part.endswith("part-00000.parquet.part")]
    assert len(set(first)) == 3 and set(first) <= set(closed[: len(set(first))])
    assert not list(out.rglob("*.part")) and not list(out.rglob("part-00000.*"))
    assert is_unfinished(out)
    # With room again, the same command finishes the same files.
    monkeypatch.setattr(pq.ParquetWriter, "write_table", write_table)
    monkeypatch.setattr(pq.ParquetWriter, "close", close)
    assert snapshot(experiment_data.materialize(world.manifest_dir, out, workers=1)) == snapshot(world.data_dir)


@pytest.mark.parametrize("route", ["footer", "open", "name"])
def test_no_partial_file_is_left_by_a_step_the_output_refuses(world, tmp_path, monkeypatch, route):
    """Three steps where a full disk left files behind: the footer of a file, its creation, and its final name.

    The writers were closed, and the files renamed, after the block whose failures are cleaned up: a footer that could
    not be written, or a name the directory had no room for, left every file of the shard. A writer that fails once it
    has created its file was not among those the clean-up knew, so its empty file stayed.
    """
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    full = OSError(errno.ENOSPC, "Error writing bytes to file. Detail: [errno 28] No space left on device")
    close, writer = pq.ParquetWriter.close, experiment_data._writer
    calls: list[str] = []

    def closing(self):
        calls.append(self.where.name)
        if len(calls) == 2:  # the footer of the second file of the first shard; the first is whole
            raise full
        close(self)

    def opening(path, schema):
        calls.append(path.name)
        if len(calls) == 2:
            path.write_bytes(b"")  # created, and nothing more could be written
            raise full
        return writer(path, schema)

    replace_file = os.replace

    def naming(partial, final):
        if Path(final).suffix == ".parquet":
            calls.append(Path(partial).name)
            if len(calls) == 2:  # the file of the first split has its final name already
                raise full
        replace_file(partial, final)

    if route == "footer":
        monkeypatch.setattr(pq.ParquetWriter, "close", closing)
    elif route == "open":
        monkeypatch.setattr(experiment_data, "_writer", opening)
    else:
        monkeypatch.setattr(experiment_data.os, "replace", naming)
    out = tmp_path / "data"

    with pytest.raises(OSError, match="could not be written") as refused:
        experiment_data.materialize(world.manifest_dir, out, workers=1, retries=3, retry_wait=2.0)

    assert refused.value.errno == errno.ENOSPC and refused.value.__cause__ is full
    assert "train-00000-of-00003.parquet" in refused.value.strerror
    assert naps == [] and calls[:2] == ["part-00000.parquet.part"] * 2
    assert not list(out.rglob("*.part")) and not list(out.rglob("part-00000.*"))
    assert is_unfinished(out)
    monkeypatch.setattr(pq.ParquetWriter, "close", close)
    monkeypatch.setattr(experiment_data, "_writer", writer)
    monkeypatch.setattr(experiment_data.os, "replace", replace_file)
    assert snapshot(experiment_data.materialize(world.manifest_dir, out, workers=1)) == snapshot(world.data_dir)


# ----------------------------------------------------------------------------------------
# materialize: what it refuses
# ----------------------------------------------------------------------------------------


def shard_of(world, row: int) -> int:
    """The published shard a row is in."""
    first = 0
    for index, (_, count) in enumerate(world.published.shards):
        if row < first + count:
            return index
        first += count
    raise ValueError(row)


def refused(world, tmp_path, monkeypatch, source: Path, message: str, shard: int | None = 0) -> None:
    """Assert that the images of ``source`` are refused with ``message``, at once, the offending shard leaving nothing.

    ``shard`` is the first shard that cannot be copied; ``None`` when the source is refused before any is opened.
    """
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    out = tmp_path / "refused"
    with pytest.raises(ValueError, match=message):
        experiment_data.materialize(world.manifest_dir, out, source=str(source), workers=1)
    assert naps == []  # another revision is not a failure of the connection: no second attempt
    if shard is None:
        assert not out.exists()
        return
    assert is_unfinished(out)
    assert not list(out.rglob("*.parquet.part"))
    assert not list(out.rglob(f"part-{shard:05d}.*"))  # no image of it, and no marker


def test_a_shard_with_another_number_of_rows_is_refused(world, tmp_path, monkeypatch):
    source = tmp_path / "source"
    shutil.copytree(world.published.root, source)
    shard = source / "data" / "train-00000-of-00003.parquet"
    pq.write_table(pq.read_table(shard).slice(0, 57), shard, row_group_size=16)
    message = (
        r"The shard train-00000-of-00003\.parquet has 57 rows; the metadata copy the manifest was computed from recorded 58"
    )
    refused(world, tmp_path, monkeypatch, source, message)


def test_rows_of_another_source_are_refused(world, tmp_path, monkeypatch):
    """Same shard names, same row counts, other rows: the position of an image is not enough to trust it."""
    other = write_published(tmp_path / "source", published_rows(seed=8), images=world.published.images)
    assert other.shards == world.published.shards
    message = r"Rows of the shard train-00000-of-00003\.parquet do not belong to the source the manifest gives them"
    refused(world, tmp_path, monkeypatch, other.root, message)


def test_rows_with_another_lineage_are_refused(world, tmp_path, monkeypatch):
    """A re-labelled revision: every row keeps its source and its image, two of them exchange their ranks."""
    rows = copy.deepcopy(world.published.rows)
    of_whoi = [number for number in world.rows("train") if rows[number]["dataset"] == "whoi"]
    first = of_whoi[0]
    second = next(number for number in of_whoi if world.published.lineage(number) != world.published.lineage(first))
    for rank in RANKS:
        rows[first][rank], rows[second][rank] = rows[second][rank], rows[first][rank]
    relabelled = write_published(tmp_path / "source", rows, images=world.published.images)
    assert [row["dataset"] for row in rows] == [row["dataset"] for row in world.published.rows]
    name = rf"train-0000{shard_of(world, first)}-of-00003\.parquet"
    message = rf"Rows of the shard {name} do not have the lineage the manifest gives them"
    refused(world, tmp_path, monkeypatch, relabelled.root, message, shard_of(world, first))


def test_rows_that_are_no_longer_plankton_are_refused(world, tmp_path, monkeypatch):
    rows = copy.deepcopy(world.published.rows)
    changed = world.rows("holdout")[0]
    rows[changed]["plankton"] = False
    reflagged = write_published(tmp_path / "source", rows, images=world.published.images)
    message = "are not flagged as plankton, and the manifest holds plankton images only"
    refused(world, tmp_path, monkeypatch, reflagged.root, message, shard_of(world, changed))


def test_other_shards_than_the_manifests_are_refused(world, tmp_path, monkeypatch):
    two = write_published(tmp_path / "source", world.published.rows, images=world.published.images, shard_rows=(100, 56))
    message = r"The image source has 2 shards \(\['train-00000-of-00002\.parquet', .*the manifest was computed from 3 "
    refused(world, tmp_path, monkeypatch, two.root, message, shard=None)


@pytest.mark.parametrize(
    ("lacking", "message"),
    [
        ([1], r"lacks 1 of the 3 shards the manifest was computed from: train-00001-of-00003\.parquet\. If it is a download"),
        ([0, 2], r"lacks 2 of the 3 shards .*: train-00000-of-00003\.parquet, train-00002-of-00003\.parquet\. If it is a"),
    ],
)
def test_a_download_that_lacks_shards_is_told_so_and_not_taken_for_another_revision(world, tmp_path, lacking, message):
    """The manifest was made from the Hub, the images come from a download that stopped: its shards are the right ones."""
    source = tmp_path / "source"
    shutil.copytree(world.published.root, source)
    for shard in lacking:
        (source / "data" / f"train-{shard:05d}-of-00003.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=message):
        experiment_data.materialize(world.manifest_dir, tmp_path / "data", source=str(source))
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    ("there", "said"), [(2, r"train-00006-of-00007\.parquet\. If"), (1, r"train-00005-of-00007\.parquet and 1 more\. If")]
)
def test_no_more_than_five_absent_shards_are_named(there, said):
    names = [f"train-{index:05d}-of-00007.parquet" for index in range(7)]
    manifest = SplitManifest(pl.DataFrame(), [], {"shards": [[name, 10] for name in names]})
    with pytest.raises(FileNotFoundError, match=rf"lacks {7 - there} of the 7 shards .*{said}"):
        experiment_data._manifest_shards(manifest, [f"data/{name}" for name in names[:there]])


def test_shards_without_the_columns_that_are_checked_are_refused(world, tmp_path, monkeypatch):
    source = tmp_path / "source"
    shutil.copytree(world.published.root, source)
    for shard in (source / "data").iterdir():
        pq.write_table(pq.read_table(shard).drop_columns(["Species", "plankton"]), shard, row_group_size=16)
    refused(world, tmp_path, monkeypatch, source, r"has no column \['plankton', 'Species'\]")


def test_a_manifest_that_does_not_name_its_shards_is_refused(world, tmp_path):
    manifest = SplitManifest(world.manifest.table, world.manifest.label_names, {"source": str(world.published.root)})
    with pytest.raises(ValueError, match="does not record the shards it was computed from"):
        experiment_data.materialize(splits.save_manifest(manifest, tmp_path / "manifest"), tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_two_manifests_are_not_mixed_in_one_directory(world, tmp_path):
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", splits=("validation",))
    before = snapshot(out)
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(world.published.root))
    other = splits.save_manifest(
        splits.build_manifest(directory, SplitConfig(held_out=(HELD_OUT,), seed=43)), tmp_path / "other"
    )
    with pytest.raises(ValueError, match="already holds images copied with another manifest; refusing to mix them"):
        experiment_data.materialize(other, out)
    assert snapshot(out) == before


def test_images_without_their_manifest_are_not_continued(world, tmp_path):
    out = experiment_data.materialize(world.manifest_dir, tmp_path / "data", splits=("validation",))
    shutil.rmtree(out / "manifest")
    with pytest.raises(ValueError, match="holds images but not the manifest they were copied with"):
        experiment_data.materialize(world.manifest_dir, out)
    # A manifest copy that was cut short is not taken for the manifest of the directory either.
    (out / "manifest").mkdir()
    shutil.copy(world.manifest_dir / "splits.parquet", out / "manifest" / "splits.parquet")
    with pytest.raises(ValueError, match="holds images but not the manifest they were copied with"):
        experiment_data.materialize(world.manifest_dir, out)


def test_a_manifest_copy_cut_short_before_any_image_is_replaced(world, tmp_path):
    out = tmp_path / "data"
    (out / "manifest").mkdir(parents=True)
    (out / "manifest" / "splits.parquet").write_bytes(b"not a manifest")
    (out / "manifest.part").mkdir()
    (out / "manifest.part" / "labels.json").write_text("[]")
    experiment_data.materialize(world.manifest_dir, out)
    assert snapshot(out) == snapshot(world.data_dir)


# ----------------------------------------------------------------------------------------
# materialize: datasets with an empty split
# ----------------------------------------------------------------------------------------


def plankton_rows_of(classes) -> list[dict]:
    return published_rows(tuple((source, ranks, True, count) for source, ranks, count in classes), seed=3)


def test_a_dataset_without_validation_images_has_no_validation_split(tmp_path):
    """Every in-domain class is too small to cut: training images only, and the hold-out split."""
    rows = plankton_rows_of(
        [("lensless", ARTHROPODA, 4), ("lensless", PLANTAE, 2), (HELD_OUT, ACANTHARIA, 6), (HELD_OUT, PLANTAE, 1)]
    )
    prepared = prepare(tmp_path, rows=rows)
    out = experiment_data.materialize(prepared.manifest_dir, tmp_path / "data")
    summary = experiment_data.read_summary(out)
    assert summary["written"] == {"train": 6, "validation": 0, "test": 0, "holdout": 7} == summary["expected"]
    assert summary["complete"] is True
    assert sorted(path.name for path in out.iterdir() if path.is_dir()) == [".progress", "holdout", "manifest", "train"]
    assert list(datasets.load_dataset(str(out))) == ["train"]
    assert len(experiment_data.load_split(out, "train")) == 6
    with pytest.raises(FileNotFoundError, match=r"The «validation» split of .* is empty: the manifest gives it no image"):
        experiment_data.load_split(out, "validation")
    with pytest.raises(FileNotFoundError, match="has no «validation» split to export"):
        experiment_data.export_clip_shards(out, tmp_path / "clip")
    holdout = experiment_data.load_split(out, "holdout")
    assert holdout.features["label"].names == ["animalia arthropoda", "plantae", "chromista radiozoa acantharia"]
    assert experiment_data.column_values(holdout, "unseen").sum() == 6


def test_a_dataset_with_every_source_held_out_has_the_hold_out_split_only(tmp_path):
    prepared = prepare(tmp_path, rows=plankton_rows_of([(HELD_OUT, ACANTHARIA, 6), (HELD_OUT, PLANTAE, 1)]))
    out = experiment_data.materialize(prepared.manifest_dir, tmp_path / "data")
    assert experiment_data.read_summary(out)["written"] == {"train": 0, "validation": 0, "test": 0, "holdout": 7}
    assert datasets.get_dataset_config_names(str(out)) == ["holdout"]
    assert experiment_data.column_values(experiment_data.load_split(out, "holdout"), "unseen").all()


# ----------------------------------------------------------------------------------------
# materialize: a row group is read, held and written in pieces
# ----------------------------------------------------------------------------------------

# The budgets of the copy brought down to the scale of `enlarged`, whose row groups hold 0.3 to 0.7 MB of images:
# two images to a batch, a few batches to a row group written, the images of sixteen rows read in six pieces.
SMALL = {"BATCH_BYTES": 90_000, "ROW_GROUP_BYTES": 300_000, "READ_BYTES": 128 * 1024, "READ_AHEAD_BYTES": 16 * 1024}


@pytest.fixture(scope="module")
def enlarged(tmp_path_factory) -> Prepared:
    """The miniature with images of 128 pixels a side, in shards laid out as the published ones. The tests only read it.

    As in the published shards (their footers and page indexes, read from the pinned revision), the images are stored
    plain and not compressed, without a dictionary, in pages of a few (here one), and the other columns with a
    dictionary and snappy. A row group is then large enough, against the budgets of :data:`SMALL`, to be read, held
    and written in several pieces, which the miniature of 8 pixels a side never is.
    """
    root = tmp_path_factory.mktemp("enlarged")
    published = write_published(root / "published", side=128)
    leaves = ["image.bytes", "image.path"]
    for file in published.files:
        pq.write_table(
            pq.read_table(file),
            file,
            row_group_size=16,
            use_dictionary=list(METADATA_COLUMNS),
            compression=dict.fromkeys(leaves, "none") | dict.fromkeys(METADATA_COLUMNS, "snappy"),
            column_encoding=dict.fromkeys(leaves, "PLAIN"),
            data_page_size=4096,
            write_batch_size=1,
        )
    directory = metadata.fetch_metadata(root / "metadata", str(published.root))
    manifest = splits.build_manifest(directory, MINIATURE)
    return Prepared(published, manifest, splits.save_manifest(manifest, root / "manifest"))


def shrink(monkeypatch, **budgets: int) -> None:
    """Give the copy the budgets of :data:`SMALL`, or others."""
    for name, value in (SMALL | budgets).items():
        monkeypatch.setattr(experiment_data, name, value)


def through(monkeypatch, filesystem) -> None:
    """Have the copy read the shards of a local source through ``filesystem``."""
    list_shards = experiment_data._list_shards
    monkeypatch.setattr(
        experiment_data, "_list_shards", lambda source, revision: (filesystem, list_shards(source, revision)[1])
    )


def image_chunks(shard: Path) -> list[tuple[int, int]]:
    """Where the images of every row group of a published shard are in its file: the first byte, and the one after the last."""
    footer = pq.read_metadata(shard)
    chunks = []
    for group in range(footer.num_row_groups):
        columns = [footer.row_group(group).column(index) for index in range(footer.num_columns)]
        [images] = [column for column in columns if column.path_in_schema == "image.bytes"]
        assert not images.has_dictionary_page
        chunks.append((images.data_page_offset, images.data_page_offset + images.total_compressed_size))
    return chunks


def batches_of(prepared: Prepared) -> list[tuple[int, int, int]]:
    """For each row group of the published shards: its first row in the dataset, its rows, and the rows it is read by."""
    found, first = [], 0
    for shard in prepared.published.files:
        footer = pq.read_metadata(shard)
        for group in range(footer.num_row_groups):
            rows = footer.row_group(group).num_rows
            found.append((first, rows, experiment_data._batch_rows(footer.row_group(group))))
            first += rows
    return found


def row_groups_of(data_dir: Path, split: str) -> list[list[tuple[int, int]]]:
    """For each file of a split, the rows and the bytes of images of each of its row groups."""
    layout = []
    for path in sorted((data_dir / split).glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        images = [
            parquet.read_row_group(group, columns=["image"]).column("image").to_pylist()
            for group in range(parquet.num_row_groups)
        ]
        layout.append([(len(group), sum(len(image["bytes"]) for image in group)) for group in images])
    return layout


def test_the_images_of_a_row_group_are_read_one_buffer_after_the_other(enlarged, tmp_path, monkeypatch):
    """What the copy holds of a shard, and what it asks a remote file for, is set by how pyarrow reads the images.

    Left to its defaults pyarrow reads the images of a row group in one piece before it cuts the first batch (the
    largest published row group holds 1.55 GiB of them), and so it does through a buffer when it may fetch the
    columns ahead. Here every row group holds at least 2.3 times ``READ_BYTES`` of images.
    """
    shrink(monkeypatch)
    tracked = TrackingFilesystem()
    through(monkeypatch, tracked)
    experiment_data.materialize(enlarged.manifest_dir, tmp_path / "data", workers=1)
    read_bytes = SMALL["READ_BYTES"]
    for shard in enlarged.published.files:
        footer, *reads = tracked.read[shard.name]
        assert footer[1] == shard.stat().st_size  # the end of the file, which the images of the last row group may reach into
        for low, high in image_chunks(shard):
            assert high - low > 2.3 * read_bytes
            pieces = [read for read in reads if low <= read[0] < high]
            # From the first byte of the images to the last, each piece where the one before ended: no byte is
            # read twice, and none that follows the images comes with them.
            assert pieces[0][0] == low and pieces[-1][1] == high
            assert all(before[1] == after[0] for before, after in itertools.pairwise(pieces))
            # A buffer at a time, which pyarrow widens by what it peeks of a page header; never the row group,
            # and not a page at a time either.
            assert max(end - start for start, end in pieces) < 2 * read_bytes
            assert len(pieces) <= 2 * math.ceil((high - low) / read_bytes)
    # What the file of a remote file system is told: to fetch little beyond what it is asked for.
    assert tracked.options == [{"cache_type": "readahead", "block_size": SMALL["READ_AHEAD_BYTES"]}] * 3


class Threads(TrackingFilesystem):
    """A source that records the thread that opened each of its files, and the threads that read it."""

    def __init__(self):
        super().__init__()
        self.opener: dict[str, int] = {}
        self.readers: dict[str, set[int]] = {}

    def open(self, path, mode="rb", **options):
        handle = super().open(path, mode, **options)
        name = os.path.basename(path)
        self.opener[name] = threading.get_ident()
        read = handle.read

        def recording(size: int = -1):
            self.readers.setdefault(name, set()).add(threading.get_ident())
            return read(size)

        handle.read = recording
        return handle


def test_a_shard_is_read_by_the_thread_that_copies_it(enlarged, tmp_path, monkeypatch):
    """One column after the other: pyarrow is not left to read the columns of a batch at once, on threads of its own.

    It then holds a buffer of every column at a time and asks the file for them in an order that no run repeats.
    Measured on the copy of a shard whose largest row group holds 1.55 GiB of images: 0.66 GiB at the peak in place
    of 0.54, in no less time, and through the file of a remote file system 64 requests, then 62, in place of 53.
    """
    shrink(monkeypatch)
    tracked = Threads()
    through(monkeypatch, tracked)
    experiment_data.materialize(enlarged.manifest_dir, tmp_path / "data", workers=3)
    assert sorted(tracked.readers) == [shard.name for shard in enlarged.published.files]
    assert tracked.readers == {name: {thread} for name, thread in tracked.opener.items()}


class RangeFile(AbstractBufferedFile):
    """A local file read as fsspec reads a remote one: through its cache, by range requests, each of them recorded."""

    def _fetch_range(self, start, end):
        with open(self.path, "rb") as handle:
            handle.seek(start)
            data = handle.read(end - start)
        self.fs.requests.setdefault(os.path.basename(self.path), []).append((start, start + len(data)))
        return data


class RangeStore(AbstractFileSystem):
    """Stands in for the file system of the Hub, whose files are fsspec's buffered files too."""

    cachable = False

    def __init__(self):
        super().__init__()
        self.requests: dict[str, list[tuple[int, int]]] = {}

    def info(self, path, **kwargs):
        return {"name": path, "size": os.path.getsize(path), "type": "file"}

    def _open(self, path, mode="rb", **kwargs):
        return RangeFile(self, path, mode=mode, **kwargs)


def test_a_remote_file_is_asked_for_a_few_large_ranges(enlarged, tmp_path, monkeypatch):
    """The Hub answers bursts of requests with 429: a row group costs one request per buffer of images, and one more.

    The one more is for the paths of the images and the nine columns that are checked, which follow the images in
    the file: without a read-ahead each of the ten is a request of its own, and a long one fetches what no one reads.
    """
    shrink(monkeypatch)
    local = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "local" / "data", workers=1)
    store = RangeStore()
    through(monkeypatch, store)
    remote = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "remote" / "data", workers=1)
    assert snapshot(remote) == snapshot(local)

    read_bytes, read_ahead = SMALL["READ_BYTES"], SMALL["READ_AHEAD_BYTES"]
    for shard in enlarged.published.files:
        requests = store.requests[shard.name]
        chunks = image_chunks(shard)
        # The footer; then, for a row group, its buffers of images and the columns after them. Two to spare: pyarrow
        # reads a little apart when the header of a page straddles two buffers, which at this scale is often.
        assert len(requests) <= 1 + sum(math.ceil((high - low) / read_bytes) + 1 + 2 for low, high in chunks)
        assert max(end - start for start, end in requests) < 2 * read_bytes
        # Nothing is fetched but the shard, and what a request reads ahead.
        assert sum(end - start for start, end in requests) <= shard.stat().st_size + len(requests) * read_ahead


def test_other_budgets_cut_the_files_elsewhere_and_change_no_row(enlarged, tmp_path, monkeypatch):
    """The budgets decide how much is held at a time and where a file is cut into row groups, and nothing else."""
    # With the budgets of the module, a row group of the miniature is one batch.
    assert all(batch == rows for _, rows, batch in batches_of(enlarged))
    usual = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "usual" / "data", workers=1)
    shrink(monkeypatch)
    assert {batch for _, _, batch in batches_of(enlarged)} == {1, 2}
    small = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "small" / "data", workers=1)
    shrink(monkeypatch, BATCH_BYTES=200_000, ROW_GROUP_BYTES=500_000)
    assert {batch for _, _, batch in batches_of(enlarged)} == {4}
    other = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "other" / "data", workers=1)

    for split in SPLITS:
        table = read_split(small, split)
        assert table.equals(read_split(usual, split)) and table.equals(read_split(other, split))
        rows = table.column("row_idx").to_pylist()
        assert rows == enlarged.rows(split)
        # The stored bytes of the image of each row, whatever the batches they were read in.
        assert [image["bytes"] for image in table.column("image").to_pylist()] == [
            enlarged.published.images[row] for row in rows
        ]

    layouts = {
        name: [row_groups_of(directory, split) for split in SPLITS]
        for name, directory in (("usual", usual), ("small", small), ("other", other))
    }
    assert layouts["usual"] != layouts["small"] != layouts["other"] != layouts["usual"]
    # With the budgets of the module, what a split keeps of a row group of a shard is one row group of its file.
    first = 0
    for index, (_, count) in enumerate(enlarged.published.shards):
        for split, files in zip(SPLITS, layouts["usual"]):
            kept = {(row - first) // 16 for row in enlarged.rows(split) if first <= row < first + count}
            assert len(files[index]) == len(kept) > 1
        first += count
    # With smaller ones a row group written holds no more images than its budget in bytes, and more than a batch
    # (two rows at most with the first budgets, four with the others).
    for name, budget, batch in (("small", SMALL["ROW_GROUP_BYTES"], 2), ("other", 500_000, 4)):
        written = [group for files in layouts[name] for file in files for group in file]
        assert max(size for _, size in written) <= budget
        assert max(rows for rows, _ in written) > batch


def test_where_a_file_is_cut_depends_on_the_shard_alone(enlarged, tmp_path, monkeypatch):
    """Not on the splits that are copied with its own, on the threads, or on the calls it took: same files, byte for byte.

    A batch counts towards the next cut whether or not a row of it is wanted. Were only the rows that are kept
    counted, the hold-out images copied alone would be cut elsewhere than when the other splits come with them.
    """
    shrink(monkeypatch)
    whole = snapshot(experiment_data.materialize(enlarged.manifest_dir, tmp_path / "whole" / "data", workers=1))
    out = tmp_path / "pieces" / "data"
    experiment_data.materialize(enlarged.manifest_dir, out, splits=("holdout",), workers=4)
    experiment_data.materialize(enlarged.manifest_dir, out, splits=("test", "train"), max_shards=2)
    experiment_data.materialize(enlarged.manifest_dir, out, workers=3)
    assert snapshot(out) == whole
    assert max(rows for file in row_groups_of(out, "holdout") for rows, _ in file) > 2  # cut by bytes, not batch by batch


def test_every_row_is_compared_with_the_manifest_before_it_is_written(enlarged, tmp_path, monkeypatch):
    """The rows of a row group of the files at a time, as a row group of the shard before: none is written unchecked.

    What `_check_rows` passes is what is written next, the rows of each split as one row group, and what it is given
    to compare are the rows of the shard at the positions of the manifest's: their source here.
    """
    shrink(monkeypatch)
    check_rows, write_table = experiment_data._check_rows, pq.ParquetWriter.write_table
    checked: list[list[int]] = []
    written: list[list[int]] = []

    def checking(found, expected, names, shard):
        rows = expected[metadata.ROW_INDEX].to_list()
        assert found.column("dataset").to_pylist() == [enlarged.published.rows[row]["dataset"] for row in rows]
        check_rows(found, expected, names, shard)
        checked.append(rows)
        written.append([])

    def writing(self, table, *args, **kwargs):
        rows = table.column(metadata.ROW_INDEX).to_pylist()
        assert set(rows) <= set(checked[-1])
        written[-1] += rows
        return write_table(self, table, *args, **kwargs)

    monkeypatch.setattr(experiment_data, "_check_rows", checking)
    monkeypatch.setattr(pq.ParquetWriter, "write_table", writing)
    experiment_data.materialize(enlarged.manifest_dir, tmp_path / "data", workers=1)
    assert [sorted(rows) for rows in written] == checked
    assert sorted(row for rows in checked for row in rows) == sorted(row for split in SPLITS for row in enlarged.rows(split))
    # Several times for each of the eleven row groups of the shards, which are written in pieces; not once a batch:
    # the batches are many, and a comparison takes as long as reading several.
    batches = {
        (first, (row - first) // batch)
        for first, rows, batch in batches_of(enlarged)
        for rows_checked in checked
        for row in rows_checked
        if first <= row < first + rows
    }
    assert 2 * 11 < len(checked) < len(batches) / 2


def test_a_row_of_another_revision_is_refused_wherever_it_is_in_its_row_group(enlarged, tmp_path, monkeypatch):
    """The last batch of a row group is compared with the manifest as the first is, when the first ones are written."""
    shrink(monkeypatch)
    rows = copy.deepcopy(enlarged.published.rows)
    # In the first row group of the first shard, after the rows that fill a row group of the files: 0 to 5.
    changed = max(row for row in enlarged.rows("train") if row < 16)
    assert changed >= 12
    rows[changed]["plankton"] = False
    reflagged = write_published(tmp_path / "source", rows, images=enlarged.published.images)
    message = "are not flagged as plankton, and the manifest holds plankton images only"
    refused(enlarged, tmp_path, monkeypatch, reflagged.root, message, shard=0)


def test_a_copy_killed_between_two_batches_of_a_row_group_is_continued_to_the_same_files(enlarged, tmp_path, monkeypatch):
    """The first row group of the second shard holds the rows 58 to 73, read two at a time; it is killed at the fifth batch.

    The first three batches are then in the files of the shard, the fourth is held, and the rest of the row group
    is not read yet: what is on disk is a part of a row group, which no later run could complete.
    """
    shrink(monkeypatch)
    clean = snapshot(experiment_data.materialize(enlarged.manifest_dir, tmp_path / "clean" / "data", workers=1))
    out = tmp_path / "data"
    iter_batches = pq.ParquetFile.iter_batches
    on_disk: list[list[str]] = []

    def dying(self, *args, row_groups, **kwargs):
        for number, batch in enumerate(iter_batches(self, *args, row_groups=row_groups, **kwargs)):
            # The second shard is the one of 39 rows.
            if (self.metadata.num_rows, row_groups, number) == (39, [0], 4):
                assert batch.num_rows == 2
                on_disk.append(sorted(str(path.relative_to(out)) for path in out.rglob("*.part")))
                raise Killed
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", dying)
    with pytest.raises(Killed):
        experiment_data.materialize(enlarged.manifest_dir, out, workers=1)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", iter_batches)
    assert on_disk == [[f"{split}/part-00001.parquet.part" for split in ("test", "train", "validation")]]

    assert not list(out.rglob("*.part"))
    assert not list(out.rglob("part-00001.*"))  # no image of the shard, and no marker
    assert (out / ".progress" / "part-00000.json").exists()
    assert is_unfinished(out)
    experiment_data.materialize(enlarged.manifest_dir, out, workers=1)
    assert snapshot(out) == clean


def test_a_failure_drops_the_shards_still_queued(world, tmp_path, monkeypatch):
    """Without it the copy reads every shard it still has to, 37 GB of images, before it reports what stopped it."""
    started, dropped = [], threading.Event()

    def copy_rows(filesystem, path, shard, out_dir, splits, schemas, label_names):
        started.append(shard["name"])
        if len(started) == 1:
            raise ValueError("stands for a manifest that is refused")
        dropped.wait(10)  # in flight until the queue is dropped, however long the failure takes to be noticed
        return dict.fromkeys(splits, 0)

    monkeypatch.setattr(experiment_data, "ThreadPoolExecutor", pool_that_tells(dropped))
    monkeypatch.setattr(experiment_data, "_copy_rows", copy_rows)
    with pytest.raises(ValueError, match="refused"):
        experiment_data.materialize(world.manifest_dir, tmp_path / "data", workers=1)
    assert started[0] == "train-00000-of-00003.parquet"
    assert "train-00002-of-00003.parquet" not in started


class Dropping(TrackingFilesystem):
    """A source whose first file fails at its first read in a range of bytes: a connection that drops within a shard."""

    def __init__(self, where: tuple[int, int], failure: BaseException, out: Path):
        super().__init__()
        self.where, self.failure, self.out = where, failure, out
        # The files of the copy that were being written when the read failed.
        self.partial: list[str] = []

    def open(self, path, mode="rb", **options):
        handle = super().open(path, mode, **options)
        if len(self.opened) == 1:
            read, footer = handle.read, []

            def dropping(size: int = -1):
                # Not the read of the footer, the first of a file, which begins in the last row group.
                if footer and self.where[0] <= handle.tell() < self.where[1]:
                    self.partial += sorted(str(path.relative_to(self.out)) for path in self.out.rglob("*.part"))
                    raise self.failure
                footer.append(size)
                return read(size)

            handle.read = dropping
        return handle


def test_a_connection_that_drops_while_batches_are_read_is_retried(enlarged, tmp_path, monkeypatch):
    """pyarrow calls the file from inside its reader of batches: what a read raises there must come out as it was raised.

    Were it wrapped in an Arrow error on the way, a timeout would no longer be recognised as worth another attempt,
    and a file that is gone would be asked for again.
    """
    import httpx2

    shrink(monkeypatch)
    clean = snapshot(experiment_data.materialize(enlarged.manifest_dir, tmp_path / "clean" / "data", workers=1))
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)

    # At the first read after the footer's, on two attempts.
    tracked = TrackingFilesystem()
    tracked.read_failures = [httpx2.ReadTimeout("timed out"), httpx2.RemoteProtocolError("closed")]
    through(monkeypatch, tracked)
    out = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "first" / "data", workers=1, retries=3, retry_wait=2.0)
    assert naps == [2.0, 4.0]
    assert tracked.opened == ["train-00000-of-00003.parquet"] * 3 + [
        "train-00001-of-00003.parquet",
        "train-00002-of-00003.parquet",
    ]
    assert snapshot(out) == clean

    # At the images of the second row group of the shard, when the first, which has no test image, is in its files.
    second_row_group = image_chunks(enlarged.published.files[0])[1]
    first_row_group_written = [f"{split}/part-00000.parquet.part" for split in ("holdout", "train", "validation")]
    naps.clear()
    out = tmp_path / "second" / "data"
    dropped = Dropping(second_row_group, ConnectionResetError("reset"), out)
    through(monkeypatch, dropped)
    experiment_data.materialize(enlarged.manifest_dir, out, workers=1, retries=3, retry_wait=2.0)
    assert dropped.partial == first_row_group_written
    assert naps == [2.0] and dropped.opened[:2] == ["train-00000-of-00003.parquet"] * 2
    assert snapshot(out) == clean

    # A file that is gone is not asked for again, and a copy that is killed while pyarrow reads is killed: both come
    # out as they were raised, and leave nothing of the shard.
    for number, failure in enumerate((FileNotFoundError("gone"), Killed())):
        naps.clear()
        out = tmp_path / f"refused-{number}" / "data"
        stopped = Dropping(second_row_group, failure, out)
        through(monkeypatch, stopped)
        with pytest.raises(type(failure)) as raised:
            experiment_data.materialize(enlarged.manifest_dir, out, workers=1, retries=3, retry_wait=2.0)
        assert raised.value is failure
        # Once: the next shard may have been started before the failure of this one was seen.
        assert naps == [] and stopped.opened.count("train-00000-of-00003.parquet") == 1
        assert stopped.partial == first_row_group_written
        assert not list(out.rglob("*.part")) and not list(out.rglob("part-00000.*"))
        assert is_unfinished(out)
    # What the copy that was killed left is continued to the same files.
    through(monkeypatch, TrackingFilesystem())
    assert snapshot(experiment_data.materialize(enlarged.manifest_dir, out, workers=1)) == clean


def test_the_rows_of_a_batch_are_counted_not_assumed(enlarged, tmp_path, monkeypatch):
    """pyarrow is asked for a number of rows at a time and is free to give fewer: a row is where the rows before it end.

    Here every batch comes in two pieces, the first of no row, of one or of two.
    """
    shrink(monkeypatch)
    clean = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "clean" / "data", workers=1)
    iter_batches = pq.ParquetFile.iter_batches

    def uneven(self, *args, **kwargs):
        for number, batch in enumerate(iter_batches(self, *args, **kwargs)):
            yield batch.slice(0, (number + 1) % 3)
            yield batch.slice((number + 1) % 3)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", uneven)
    out = experiment_data.materialize(enlarged.manifest_dir, tmp_path / "uneven" / "data", workers=1)
    for split in SPLITS:
        assert read_split(out, split).equals(read_split(clean, split))
    # The pieces did reach the copy: it cuts its files between two of them, so elsewhere.
    assert [row_groups_of(out, split) for split in SPLITS] != [row_groups_of(clean, split) for split in SPLITS]


def test_a_row_group_that_gives_fewer_rows_than_its_footer_records_is_refused(enlarged, tmp_path, monkeypatch):
    """Rows that never came would be missing from the files of a shard that is then marked as copied."""
    shrink(monkeypatch)
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    iter_batches = pq.ParquetFile.iter_batches

    def short(self, *args, row_groups, **kwargs):
        batches = list(iter_batches(self, *args, row_groups=row_groups, **kwargs))
        yield from batches[:-1] if row_groups == [1] else batches

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", short)
    out = tmp_path / "data"
    message = (
        r"Row group 1 of the shard train-00000-of-00003\.parquet gave 14 rows; its footer records 16: the shard is damaged"
    )
    with pytest.raises(ValueError, match=message):
        experiment_data.materialize(enlarged.manifest_dir, out, workers=1)
    assert naps == []  # not a failure of the connection: no second attempt
    assert is_unfinished(out)
    assert not list(out.rglob("part-*"))  # the first row group of the shard was written: nothing of it is kept


def test_the_images_of_a_split_are_in_no_dictionary(world):
    """No image is twice in the dataset, so a dictionary of them is a second copy of them while a row group is written.

    pyarrow tries one unless it is told not to, of every image of a row group that has fewer than 1,024. The other
    columns keep theirs, and every column the codec it had.
    """
    for split in SPLITS:
        for path in sorted((world.data_dir / split).glob("*.parquet")):
            footer = pq.read_metadata(path)
            for group in range(footer.num_row_groups):
                columns = [footer.row_group(group).column(index) for index in range(footer.num_columns)]
                assert [column.path_in_schema for column in columns] == [
                    "image.bytes",
                    "image.path",
                    "label",
                    "dataset",
                    "row_idx",
                    "order",
                    "unseen",
                ]
                assert {column.compression for column in columns} == {"SNAPPY"}
                # RLE is for the levels, which say which values are null; a boolean column has no dictionary.
                assert [column.has_dictionary_page for column in columns] == [False, False, True, True, True, True, False]
                assert [set(column.encodings) for column in columns[:2]] == [{"PLAIN", "RLE"}] * 2


def test_a_page_of_large_images_holds_sixteen_of_them_not_their_row_group(tmp_path):
    """The writer holds a page until it is full, and so does whoever reads one image of it.

    pyarrow looks at the size of a page every 1,024 values unless it is told otherwise: a row group of 64 images of
    175 KB is then one page of 11 MB. Here a reader of the first image is seen to read a quarter of them.
    """
    assert experiment_data.WRITE_BATCH_ROWS == 16
    images = [image_bytes(number, side=256) for number in range(64)]
    schema = experiment_data.split_features(["a class"]).arrow_schema
    table = pa.Table.from_pylist(
        [
            {
                "image": {"bytes": image, "path": None},
                "label": 0,
                "dataset": "whoi",
                "row_idx": row,
                "order": row,
                "unseen": False,
            }
            for row, image in enumerate(images)
        ],
        schema=schema,
    )
    path = tmp_path / "part-00000.parquet"
    writer = experiment_data._writer(path, schema)
    writer.write_table(table)
    writer.close()
    assert pq.read_table(path).equals(table)
    [(low, high)] = image_chunks(path)
    assert high - low > 0.99 * sum(len(image) for image in images) > 11_000_000  # noise: the codec leaves it as it is

    tracked = TrackingFilesystem()
    with tracked.open(str(path)) as handle:
        batches = pq.ParquetFile(handle, buffer_size=64 * 1024, pre_buffer=False).iter_batches(batch_size=1, columns=["image"])
        assert next(batches).column("image")[0].as_py()["bytes"] == images[0]
        reads = tracked.read[path.name][1:]  # the footer aside
    read = sum(end - start for start, end in reads if low <= start < high)
    sixteen = sum(len(image) for image in images[:16])
    assert sixteen <= read < sixteen + 2 * 64 * 1024 < (high - low) / 3


# ----------------------------------------------------------------------------------------
# The helpers of the copy
# ----------------------------------------------------------------------------------------


# What pyarrow 27 says of a batch that must hold more than 2 GiB of images (2**31 - 1 bytes, the most one binary
# array holds), as it said of a row group when row groups were read whole.
OVERFLOW = "offset overflow while concatenating arrays, consider casting input from `binary` to `large_binary` first."


def test_an_arrow_error_while_a_batch_is_read_is_left_as_it_is(enlarged, tmp_path, monkeypatch):
    """What stops pyarrow on the data of a shard is neither given another name nor tried again, and leaves no file.

    No row group is too large to be read: the limit of a binary array applies to a batch, which holds the rows
    that take ``BATCH_BYTES`` at the average of their row group. Here pyarrow fails on the second batch of the
    second row group of every shard.
    """
    shrink(monkeypatch)
    naps: list[float] = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    iter_batches = pq.ParquetFile.iter_batches

    def failing(self, *args, row_groups, **kwargs):
        batches = iter_batches(self, *args, row_groups=row_groups, **kwargs)
        if row_groups == [1]:
            yield next(batches)
            raise pa.ArrowInvalid(OVERFLOW)
        yield from batches

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", failing)
    out = tmp_path / "data"
    with pytest.raises(pa.ArrowInvalid) as failure:
        experiment_data.materialize(enlarged.manifest_dir, out, workers=1)
    assert str(failure.value) == OVERFLOW
    assert naps == []  # not a failure of the connection: no second attempt
    assert is_unfinished(out)
    assert not list(out.rglob("part-*"))  # the first row group of the shard was read and written: nothing of it is kept


def test_the_budgets_of_the_copy_are_those_it_was_measured_with():
    """What a worker holds, the row groups it writes and the requests it makes of the Hub were measured with these.

    The numbers in the docstring of `materialize` and in the guide are theirs: 1 MiB to a batch at the average of
    its row group, 64 MiB to a row group written and to a read, 1 MiB read ahead. Another value wants them measured
    again; batches of 8 MiB, for one, hold up to 89 MiB in the published shards, and of 1 MiB up to 31.
    """
    budgets = ("BATCH_BYTES", "ROW_GROUP_BYTES", "READ_BYTES", "READ_AHEAD_BYTES")
    assert [getattr(experiment_data, name) for name in budgets] == [2**20, 64 * 2**20, 64 * 2**20, 2**20]


def test_a_batch_is_the_rows_that_hold_its_bytes_at_the_average_of_their_row_group(enlarged, monkeypatch):
    """The footer records the bytes of the images of a row group, not of each: as many rows as hold the budget, no more."""
    footer = pq.read_metadata(enlarged.published.files[0]).row_group(0)
    stored = sum(
        footer.column(index).total_uncompressed_size
        for index in range(footer.num_columns)
        if footer.column(index).path_in_schema in ("image.bytes", "image.path")
    )
    assert footer.num_rows == 16 and 700_000 < stored < 720_000
    found = []
    for budget in (1, stored // 16, stored // 5, stored // 2, stored - 1, stored, 10 * stored):
        monkeypatch.setattr(experiment_data, "BATCH_BYTES", budget)
        rows = experiment_data._batch_rows(footer)
        found.append(rows)
        assert rows == 1 or rows * stored <= 16 * budget
        assert rows == 16 or (rows + 1) * stored > 16 * budget
    assert found == [1, 1, 3, 7, 15, 16, 16]


def test_the_plan_gives_every_shard_its_rows(world):
    plan = experiment_data._plan(world.manifest, world.published.shards, ("train", "holdout"))
    assert [(shard["index"], shard["name"], shard["first"], shard["rows"]) for shard in plan] == [
        (0, "train-00000-of-00003.parquet", 0, 58),
        (1, "train-00001-of-00003.parquet", 58, 39),
        (2, "train-00002-of-00003.parquet", 97, 59),
    ]
    wanted = sorted(world.rows("train") + world.rows("holdout"))
    for shard in plan:
        expected = [row for row in wanted if shard["first"] <= row < shard["first"] + shard["rows"]]
        assert shard["wanted"][metadata.ROW_INDEX].to_list() == expected
        assert set(shard["wanted"]["split"].to_list()) == {"train", "holdout"}


# ----------------------------------------------------------------------------------------
# export_clip_shards
# ----------------------------------------------------------------------------------------

SHARDS = {"train": 5, "validation": 2}  # 70 = 4 * 16 + 6 and 18 = 16 + 2


def test_a_shard_holds_the_jpeg_and_the_lineage_of_its_images_in_published_order(world, clip_dir):
    for split, shards in SHARDS.items():
        rows = world.manifest.rows(split)[metadata.ROW_INDEX].to_list()  # the order of the published script
        assert sorted(path.name for path in (clip_dir / split).iterdir()) == [
            *(f"shard_{index:05d}.tar" for index in range(shards)),
            "sizes.json",
        ]
        for index in range(shards):
            in_shard = rows[index * SHARD_SIZE : (index + 1) * SHARD_SIZE]
            expected = []
            for position, row in enumerate(in_shard):
                expected.append((f"image_{position}.jpg", jpeg_of(world.published.images[row])))
                expected.append((f"image_{position}.txt", world.published.lineage(row).encode("utf-8")))
            assert members_of(clip_dir / split / f"shard_{index:05d}.tar") == expected, (split, index)


def test_the_shards_are_those_of_the_published_exporter(world, clip_dir, tmp_path):
    """Byte for byte what save_planktonzilla_for_clip.py writes for the same split in the same order."""
    ordered = datasets.DatasetDict(
        {split: experiment_data.published_order(experiment_data.load_split(world.data_dir, split)) for split in SHARDS}
    )
    save_planktonzilla_for_clip.export_to_tar_shards(ordered, output_dir=str(tmp_path / "script"), shard_size=SHARD_SIZE)
    for split, shards in SHARDS.items():
        written = sorted(path.name for path in (tmp_path / "script" / split).iterdir())
        assert written == [f"shard_{index:05d}.tar" for index in range(shards)]
        for name in written:
            assert (clip_dir / split / name).read_bytes() == (tmp_path / "script" / split / name).read_bytes(), (split, name)


def test_sizes_and_export_files_describe_the_shards(world, clip_dir):
    assert json.loads((clip_dir / "train" / "sizes.json").read_text()) == {
        "shard_00000.tar": 16,
        "shard_00001.tar": 16,
        "shard_00002.tar": 16,
        "shard_00003.tar": 16,
        "shard_00004.tar": 6,
    }
    assert json.loads((clip_dir / "validation" / "sizes.json").read_text()) == {"shard_00000.tar": 16, "shard_00001.tar": 2}
    digest = splits.digest(world.manifest)
    assert json.loads((clip_dir / "export.json").read_text()) == {
        "train": {
            "samples": 70,
            "shards": 5,
            "shard_size": 16,
            "jpeg_quality": 95,
            "pattern": f"{clip_dir.resolve()}/train/shard_{{00000..00004}}.tar",
            "manifest_sha256": digest,
            "complete": True,
        },
        "validation": {
            "samples": 18,
            "shards": 2,
            "shard_size": 16,
            "jpeg_quality": 95,
            "pattern": f"{clip_dir.resolve()}/validation/shard_{{00000..00001}}.tar",
            "manifest_sha256": digest,
            "complete": True,
        },
    }
    assert sorted(path.name for path in clip_dir.iterdir()) == ["export.json", "train", "validation"]


def test_the_pattern_names_the_shards(clip_dir):
    braceexpand = pytest.importorskip("braceexpand")
    report = json.loads((clip_dir / "export.json").read_text())
    for split, shards in SHARDS.items():
        paths = list(braceexpand.braceexpand(report[split]["pattern"]))
        assert paths == [str(clip_dir.resolve() / split / f"shard_{index:05d}.tar") for index in range(shards)]
        assert all(Path(path).is_file() for path in paths)
    assert experiment_data.shard_pattern("/data/clip/train", 1772) == "/data/clip/train/shard_{00000..01771}.tar"
    one = experiment_data.shard_pattern(Path("/data/clip/validation"), 1)
    assert one == "/data/clip/validation/shard_{00000..00000}.tar"
    assert list(braceexpand.braceexpand(one)) == ["/data/clip/validation/shard_00000.tar"]


def test_the_pattern_names_the_shards_of_a_directory_with_braces_or_backslashes(tmp_path):
    """``braceexpand`` reads them: left as they are, the pattern names files of other directories, or none."""
    shardlists = pytest.importorskip("webdataset.shardlists")
    for name in ("{a,b}", "{1..3}", "run{", "}", "back\\slash", "\\{a,b\\}\\", "a b,c=d", 'it\'s "here"', "$HOME ~ *"):
        directory = tmp_path / name / "train"
        pattern = experiment_data.shard_pattern(directory, 3)
        assert shardlists.expand_urls(pattern) == [f"{directory}/shard_{index:05d}.tar" for index in range(3)], name
    assert experiment_data.shard_pattern("/data/{a,b}/c\\d", 2) == "/data/\\{a,b\\}/c\\\\d/shard_{00000..00001}.tar"
    with pytest.raises(ValueError, match=r"no pattern can name shards under /data/a::b/train\. Choose a directory without"):
        experiment_data.shard_pattern("/data/a::b/train", 3)


def test_an_export_to_a_directory_no_pattern_can_name_is_refused_before_it_starts(world, tmp_path):
    out = tmp_path / "a::b"
    with pytest.raises(ValueError, match="open_clip reads «::» in a shard pattern as the border between two patterns"):
        experiment_data.export_clip_shards(world.data_dir, out, shard_size=SHARD_SIZE)
    assert not out.exists()


def test_open_clip_finds_every_image_of_an_export(world, clip_dir):
    """With the functions ``pz_train_clip`` reads its data with: the size of an epoch, then the samples."""
    data = pytest.importorskip("open_clip_train.data")
    webdataset = pytest.importorskip("webdataset")
    report = json.loads((clip_dir / "export.json").read_text())
    for split, shards in SHARDS.items():
        pattern = report[split]["pattern"]
        assert data.get_dataset_size(pattern) == (SIZES[split], shards)  # from sizes.json, beside the shards
        samples = list(data.tarfile_to_samples_nothrow(webdataset.SimpleShardList(pattern)))
        assert len(samples) == SIZES[split]
        assert all(data.filter_no_caption_or_no_image(sample) for sample in samples)
        rows = world.manifest.rows(split)[metadata.ROW_INDEX].to_list()
        assert [sample["txt"].decode("utf-8") for sample in samples] == [world.published.lineage(row) for row in rows]
        assert [sample["jpg"] for sample in samples] == [jpeg_of(world.published.images[row]) for row in rows]


def launched_with(*overrides: str):
    """What ``pz_train_clip`` hands upstream for these overrides: composed, the shards resolved, parsed by upstream."""
    pytest.importorskip("open_clip_train.params")
    from hydra import compose, initialize_config_dir

    from planktonzilla.clip_train import hydra_main

    with initialize_config_dir(version_base="1.3", config_dir=hydra_main.CONFIG_DIR, job_name="test_paper_experiment_data"):
        cfg = compose(config_name=hydra_main.CONFIG_NAME, overrides=list(overrides))
    hydra_main.resolve_shards(cfg)
    return hydra_main.validate_argv(hydra_main.build_argv(cfg))


def as_a_shell_reads(command: str) -> list[str]:
    """The words a POSIX shell makes of a command line."""
    printed = subprocess.run(["sh", "-c", f"printf '%s\\0' {command}"], capture_output=True, check=True).stdout
    return printed.decode("utf-8").split("\0")[:-1]


def test_the_override_points_a_paper_run_at_an_export(world, tmp_path):
    """The chain as it is run: export, paste the override after ``pz_train_clip``, and the launcher finds the export.

    The directory has spaces, a comma, an equals sign, parentheses and both quotes in its name: the shell
    stops at some of them and Hydra at others, unless the override is quoted for both.
    """
    data = pytest.importorskip("open_clip_train.data")
    webdataset = pytest.importorskip("webdataset")
    directory = tmp_path / 'shards of run lr=1e-4, wd=0.2 (it\'s the "final" one)' / "clip"
    report = experiment_data.export_clip_shards(world.data_dir, directory, shard_size=SHARD_SIZE)

    overrides = experiment_data.clip_overrides(directory)
    assert len(overrides) == 1
    words = as_a_shell_reads(f"clip_pretrain=paper_vit_b16_openai {overrides[0]}")
    assert words == ["clip_pretrain=paper_vit_b16_openai", *shlex.split(overrides[0])] and len(words) == 2

    args = launched_with(*words)
    assert args.model == "ViT-B-16"  # the paper preset, and nothing else on the command line
    assert args.train_data == report["train"]["pattern"] == f"{directory.resolve()}/train/shard_{{00000..00004}}.tar"
    assert args.val_data == report["validation"]["pattern"] == f"{directory.resolve()}/validation/shard_{{00000..00001}}.tar"
    assert (args.train_num_samples, args.val_num_samples) == (70, 18)
    assert (report["train"]["samples"], report["validation"]["samples"]) == (70, 18)
    # Upstream, given what the launcher derived: the size of an epoch, and every caption of the split in its order.
    assert data.get_dataset_size(args.train_data) == (70, 5)
    assert data.get_dataset_size(args.val_data) == (18, 2)
    for split, pattern in (("train", args.train_data), ("validation", args.val_data)):
        samples = list(data.tarfile_to_samples_nothrow(webdataset.SimpleShardList(pattern)))
        rows = world.manifest.rows(split)[metadata.ROW_INDEX].to_list()
        assert [sample["txt"].decode("utf-8") for sample in samples] == [world.published.lineage(row) for row in rows]

    # A relative path is the same directory, named in full: the run need not start where the export did.
    assert experiment_data.clip_overrides(os.path.relpath(directory)) == overrides


def test_a_split_of_one_shard_is_found_by_the_launcher_too(world, tmp_path):
    """One thousand images a shard make one shard of each split of the miniature: the launcher names the file itself."""
    braceexpand = pytest.importorskip("braceexpand")
    directory = tmp_path / "clip"
    report = experiment_data.export_clip_shards(world.data_dir, directory)
    args = launched_with("clip_pretrain=paper_vit_l14_bioclip2", *shlex.split(experiment_data.clip_overrides(directory)[0]))
    assert args.train_data == f"{directory.resolve()}/train/shard_00000.tar"
    assert args.val_data == f"{directory.resolve()}/validation/shard_00000.tar"
    assert list(braceexpand.braceexpand(report["train"]["pattern"])) == [args.train_data]
    assert list(braceexpand.braceexpand(report["validation"]["pattern"])) == [args.val_data]
    assert (args.train_num_samples, args.val_num_samples) == (70, 18)


def test_the_override_is_one_word_for_the_shell_and_one_value_for_hydra(tmp_path):
    from hydra import compose, initialize_config_dir

    from planktonzilla.clip_train.hydra_main import CONFIG_DIR, CONFIG_NAME

    # A path of plain characters is written as it is; any other is quoted for Hydra, then for the shell.
    assert experiment_data.clip_overrides("/no-such-root/pz_v1.0/clip") == ["shards_dir=/no-such-root/pz_v1.0/clip"]
    assert experiment_data.clip_overrides(Path("/no-such-root/my shards/clip")) == [
        "'shards_dir=\"/no-such-root/my shards/clip\"'"
    ]
    assert experiment_data.clip_overrides("/no-such-root/lr=1e-4,wd=0.2") == ["'shards_dir=\"/no-such-root/lr=1e-4,wd=0.2\"'"]
    assert experiment_data.clip_overrides('/no-such-root/a"b\\') == ['\'shards_dir="/no-such-root/a\\"b\\\\"\'']
    assert experiment_data.clip_overrides("/no-such-root/${x}") == ["'shards_dir=\"/no-such-root/\\${x}\"'"]
    assert experiment_data.clip_overrides("~/clip") == experiment_data.clip_overrides(Path.home() / "clip")

    # Every printable character but the slash, and the sequences Hydra and OmegaConf give a meaning to.
    printable = "".join(chr(code) for code in range(32, 127) if chr(code) != "/")
    names = [f"a{printable[low : low + 24]}b" for low in range(0, len(printable), 24)]
    names += ["é «plancton»", "tab\there", "two\nlines", "$HOME", "{a,b}", "a::b", "-x", " a ", "*"]
    # One character apiece that Hydra does not take unquoted: it refuses the first and reads a sweep in the second.
    names += ["lr=1e-4", "a,b"]
    # An interpolation, and backslashes before one, before a quote and at the end.
    names += ["${oc.env:HOME}", "\\${x}", "\\\\${x}\\", '\\"', '"${']
    assert set(printable) <= set("".join(names))
    directories = [tmp_path / name / "clip" for name in names]
    overrides = [experiment_data.clip_overrides(directory) for directory in directories]
    assert all(len(found) == 1 for found in overrides)
    words = [shlex.split(found[0]) for found in overrides]
    assert all(len(found) == 1 for found in words)
    assert as_a_shell_reads(" ".join(found[0] for found in overrides)) == [found[0] for found in words]
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR, job_name="test_paper_experiment_data"):
        for directory, (word,) in zip(directories, words, strict=True):
            composed = compose(config_name=CONFIG_NAME, overrides=["clip_pretrain=paper_vit_b16_openai", word])
            assert composed.shards_dir == str(directory.resolve()), directory.parent.name


def test_the_defaults_are_those_of_the_published_exporter(world, tmp_path):
    """One thousand images a shard and JPEG quality 95: one shard for each split of the miniature."""
    report = experiment_data.export_clip_shards(world.data_dir, tmp_path / "clip")
    assert {
        split: (entry["samples"], entry["shards"], entry["shard_size"], entry["jpeg_quality"])
        for split, entry in report.items()
    } == {
        "train": (70, 1, 1_000, 95),
        "validation": (18, 1, 1_000, 95),
    }
    assert report == json.loads((tmp_path / "clip" / "export.json").read_text())
    rows = world.manifest.rows("validation")[metadata.ROW_INDEX].to_list()
    members = members_of(tmp_path / "clip" / "validation" / "shard_00000.tar")
    assert [name for name, _ in members] == [f"image_{position}.{kind}" for position in range(18) for kind in ("jpg", "txt")]
    assert members[2 * 17] == ("image_17.jpg", jpeg_of(world.published.images[rows[17]]))


def test_another_jpeg_quality_is_another_encoding(world, tmp_path):
    report = experiment_data.export_clip_shards(world.data_dir, tmp_path / "clip", splits=("validation",), jpeg_quality=60)
    assert report["validation"]["jpeg_quality"] == 60
    rows = world.manifest.rows("validation")[metadata.ROW_INDEX].to_list()
    members = members_of(tmp_path / "clip" / "validation" / "shard_00000.tar")
    assert members[0] == ("image_0.jpg", jpeg_of(world.published.images[rows[0]], quality=60))
    assert members[0][1] != jpeg_of(world.published.images[rows[0]])
    with pytest.raises(ValueError, match=r"holds shards written with other settings \[\(1000, 60\)\]"):
        experiment_data.export_clip_shards(world.data_dir, tmp_path / "clip", splits=("validation",))


def test_an_interrupted_export_is_continued_to_the_same_shards(world, clip_dir, tmp_path, monkeypatch):
    out = tmp_path / "clip"
    write_tar_shard = save_planktonzilla_for_clip.write_tar_shard
    written: list[str] = []

    def dying(dataset, classes, start, end, shard_path, **options):
        if len(written) == 3:
            Path(shard_path).write_bytes(b"half a shard")
            raise Killed
        written.append(Path(shard_path).name)
        return write_tar_shard(dataset, classes, start, end, shard_path, **options)

    monkeypatch.setattr(save_planktonzilla_for_clip, "write_tar_shard", dying)
    with pytest.raises(Killed):
        experiment_data.export_clip_shards(world.data_dir, out, shard_size=SHARD_SIZE)
    monkeypatch.setattr(save_planktonzilla_for_clip, "write_tar_shard", write_tar_shard)

    assert written == [f"shard_{index:05d}.tar.part" for index in range(3)]
    assert sorted(path.name for path in (out / "train").iterdir()) == [
        "shard_00000.tar",
        "shard_00001.tar",
        "shard_00002.tar",
        "shard_00003.tar.part",
    ]
    # No sizes.json: its presence is what tells the training that every shard is there.
    report = json.loads((out / "export.json").read_text())
    assert list(report) == ["train"] and report["train"]["complete"] is False
    assert report["train"]["manifest_sha256"] == splits.digest(world.manifest)
    kept = {path.name: path.stat().st_mtime_ns for path in (out / "train").glob("*.tar")}

    report = experiment_data.export_clip_shards(world.data_dir, out, shard_size=SHARD_SIZE)
    assert {path.name: path.stat().st_mtime_ns for path in (out / "train").glob("*.tar") if path.name in kept} == kept
    for split in SHARDS:
        assert snapshot(out / split) == snapshot(clip_dir / split)
    assert report["train"]["complete"] is True and report["validation"]["complete"] is True
    assert report == {
        split: entry | {"pattern": entry["pattern"].replace(str(clip_dir.resolve()), str(out.resolve()))}
        for split, entry in json.loads((clip_dir / "export.json").read_text()).items()
    }


def test_a_missing_shard_is_written_again_and_the_others_are_kept(world, clip_dir, tmp_path):
    out = tmp_path / "clip"
    shutil.copytree(clip_dir, out)
    (out / "export.json").write_text(
        (clip_dir / "export.json").read_text().replace(str(clip_dir.resolve()), str(out.resolve()))
    )
    (out / "train" / "shard_00002.tar").unlink()
    (out / "train" / "sizes.json").unlink()
    kept = {path: path.stat().st_mtime_ns for path in out.rglob("*.tar")}
    experiment_data.export_clip_shards(world.data_dir, out, shard_size=SHARD_SIZE)
    assert {path: path.stat().st_mtime_ns for path in kept} == kept
    for split in SHARDS:
        assert snapshot(out / split) == snapshot(clip_dir / split)


def test_shards_of_another_export_are_not_continued(world, clip_dir, tmp_path):
    # Shards that no export.json describes.
    unknown = tmp_path / "unknown"
    shutil.copytree(clip_dir / "train", unknown / "train")
    with pytest.raises(ValueError, match=r"holds 5 shard\(s\) that export.json does not record"):
        experiment_data.export_clip_shards(world.data_dir, unknown, shard_size=SHARD_SIZE)

    # Shards cut from the images of another manifest: as many images, another assignment.
    other = prepare(tmp_path / "other", SplitConfig(held_out=(HELD_OUT,), seed=43))
    other_data = experiment_data.materialize(other.manifest_dir, tmp_path / "other" / "data", splits=("train", "validation"))
    mixed = tmp_path / "mixed"
    shutil.copytree(clip_dir, mixed)
    with pytest.raises(
        ValueError, match=r"holds 5 shard\(s\) that export.json does not record as cut from the images of this split manifest"
    ):
        experiment_data.export_clip_shards(other_data, mixed, shard_size=SHARD_SIZE)
    assert snapshot(mixed) == snapshot(clip_dir)

    # A shard beyond those of this export.
    stray = tmp_path / "stray"
    shutil.copytree(clip_dir, stray)
    (stray / "train" / "shard_00007.tar").write_bytes(b"")
    with pytest.raises(ValueError, match=r"holds shards beyond the 5 of this export, e.g. \['shard_00007.tar'\]"):
        experiment_data.export_clip_shards(world.data_dir, stray, shard_size=SHARD_SIZE)

    with pytest.raises(ValueError, match=r"holds shards written with other settings \[\(16, 95\)\]"):
        experiment_data.export_clip_shards(world.data_dir, stray, shard_size=32)


def test_a_split_that_was_not_copied_cannot_be_exported(world, tmp_path):
    data = experiment_data.materialize(world.manifest_dir, tmp_path / "data", splits=("holdout",))
    with pytest.raises(FileNotFoundError, match="has no «train» split to export"):
        experiment_data.export_clip_shards(data, tmp_path / "clip")
    with pytest.raises(FileNotFoundError, match="holds no materialised splits"):
        experiment_data.export_clip_shards(tmp_path / "nothing", tmp_path / "clip")
    assert not (tmp_path / "clip").exists()
    # The hold-out split can be exported when it is asked for: every class has a name.
    report = experiment_data.export_clip_shards(data, tmp_path / "clip", splits="holdout", shard_size=SHARD_SIZE)
    assert (report["holdout"]["samples"], report["holdout"]["shards"]) == (27, 2)
    rows = world.manifest.rows("holdout")[metadata.ROW_INDEX].to_list()
    members = members_of(tmp_path / "clip" / "holdout" / "shard_00001.tar")
    assert members[-1] == ("image_10.txt", world.published.lineage(rows[26]).encode("utf-8"))


def test_two_processes_write_the_same_shards_as_one(world, clip_dir, tmp_path):
    """Spawned workers each open the split themselves and write every other shard."""
    report = experiment_data.export_clip_shards(
        world.data_dir, tmp_path / "clip", splits=("train",), shard_size=SHARD_SIZE, workers=2
    )
    assert snapshot(tmp_path / "clip" / "train") == snapshot(clip_dir / "train")
    assert report["train"] == json.loads((clip_dir / "export.json").read_text())["train"] | {
        "pattern": f"{(tmp_path / 'clip').resolve()}/train/shard_{{00000..00004}}.tar"
    }


def test_no_more_is_read_between_two_writes_than_the_budget(enlarged, tmp_path, monkeypatch):
    """A file is cut before the batch that would take the bytes read since the last cut over the budget, not after."""
    shrink(monkeypatch)
    # The batches the copy reads, by the first row of each in the dataset, with the bytes Arrow holds of its images.
    firsts, sizes, groups, first = [], [], [], 0
    for shard in enlarged.published.files:
        parquet = pq.ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            rows = experiment_data._batch_rows(parquet.metadata.row_group(group))
            for batch in parquet.iter_batches(batch_size=rows, row_groups=[group], columns=["image"], use_threads=False):
                firsts.append(first)
                sizes.append(batch.column("image").nbytes)
                groups.append((shard.name, group))
                first += batch.num_rows
    check_rows = experiment_data._check_rows
    spans = []

    def checking(found, expected, names, shard):
        rows = expected[metadata.ROW_INDEX].to_list()
        low, high = bisect.bisect_right(firsts, rows[0]) - 1, bisect.bisect_right(firsts, rows[-1]) - 1
        assert groups[low] == groups[high]  # the rows of one row group of the shard
        spans.append((high - low + 1, sum(sizes[low : high + 1])))
        check_rows(found, expected, names, shard)

    monkeypatch.setattr(experiment_data, "_check_rows", checking)
    experiment_data.materialize(enlarged.manifest_dir, tmp_path / "data", workers=1)

    # From the first batch a write keeps rows of to the last: no more than the budget, unless it is one batch.
    assert all(count == 1 or size <= SMALL["ROW_GROUP_BYTES"] for count, size in spans), sorted(spans)[-3:]
    assert max(count for count, _ in spans) >= 3 and max(size for _, size in spans) > 0.8 * SMALL["ROW_GROUP_BYTES"]
