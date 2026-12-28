"""
(c) Inria

Tests of planktonzilla/planktonzilla_dataset/save_planktonzilla_for_clip.py: the WebDataset shards
the CLIP models of the paper are trained on.

The writer of one shard was taken out of ``export_to_tar_shards`` so that
``planktonzilla.paper.experiment_data`` can write shards in parallel with the same code. The
shards must stay what the script published with the paper writes, byte for byte: they are
compared here with those of the loop as it was before (copied below from commit f1300f5), and
their content with what the format promises, encoded again by the test: ``image_{i}.jpg``, the
image as an RGB JPEG, then ``image_{i}.txt``, the class name, ``i`` counting from zero in every
shard.
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
from pathlib import Path

import datasets
import numpy as np
import pytest
from PIL import Image

from planktonzilla.planktonzilla_dataset import save_planktonzilla_for_clip as script

CLASS_NAMES = ["animalia arthropoda copepoda", "chromista ochrophyta bacillariophyceae", "plantae — rhodophyta é"]
# One image of every mode a source of the dataset stores: grey, palette, colour, colour with
# transparency, and one bit a pixel. JPEG holds none of them but RGB (and grey).
MODES = ("L", "P", "RGB", "RGBA", "1", "L", "RGB")
LABELS = [0, 2, 1, 1, 0, 2, 2]


def picture(number: int, mode: str) -> Image.Image:
    """A small image with structure (a gradient and noise), different for every number."""
    generator = np.random.default_rng(number)
    ramp = np.linspace(0, 255, 12 * 9).reshape(9, 12)
    pixels = np.clip(ramp[..., None] + generator.integers(-20, 20, size=(9, 12, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, "RGB").convert(mode)


def split_of(numbers: range | list[int]) -> datasets.Dataset:
    features = datasets.Features({"image": datasets.Image(), "label": datasets.ClassLabel(names=CLASS_NAMES)})
    return datasets.Dataset.from_dict(
        {
            "image": [picture(number, MODES[number % len(MODES)]) for number in numbers],
            "label": [LABELS[number % len(LABELS)] for number in numbers],
        },
        features=features,
    )


@pytest.fixture(scope="module")
def split() -> datasets.Dataset:
    """Seven images, one of every mode, three classes."""
    return split_of(range(7))


def jpeg_of(image: Image.Image, quality: int = 95) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def members_of(path) -> list[tuple[str, bytes]]:
    with tarfile.open(path) as tar:
        return [(member.name, tar.extractfile(member).read()) for member in tar.getmembers()]


def export_as_published(dataset_dict, output_dir, shard_size=1_000, jpeg_quality=95) -> None:
    """``export_to_tar_shards`` as commit f1300f5 has it, before the shard writer was taken out of it.

    Copied without a change but for the progress bar, which writes nothing to the shards.
    """
    os.makedirs(output_dir, exist_ok=True)

    for split_name, dataset in dataset_dict.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)

        total_samples = len(dataset)
        n_shards = (total_samples + shard_size - 1) // shard_size

        taxo_classes = dataset.features["label"].names

        for shard_idx in range(n_shards):
            start = shard_idx * shard_size
            end = min((shard_idx + 1) * shard_size, total_samples)

            shard_path = os.path.join(split_dir, f"shard_{shard_idx:05d}.tar")
            shard_indices = range(start, end)

            with tarfile.open(shard_path, "w") as tar:
                for i_abs in shard_indices:
                    example = dataset[i_abs]
                    i = i_abs - start

                    img = example["image"]
                    if not isinstance(img, Image.Image):
                        raise ValueError(f"The 'image' field at index {i_abs} is not a PIL.Image object")

                    img_rgb = img.convert("RGB")

                    img_bytes = io.BytesIO()
                    img_rgb.save(img_bytes, format="JPEG", quality=jpeg_quality)
                    img_bytes.seek(0)

                    img_info = tarfile.TarInfo(name=f"image_{i}.jpg")
                    img_info.size = len(img_bytes.getbuffer())
                    tar.addfile(img_info, img_bytes)

                    label_str = str(taxo_classes[example["label"]])
                    label_bytes = io.BytesIO(label_str.encode("utf-8"))

                    label_info = tarfile.TarInfo(name=f"image_{i}.txt")
                    label_info.size = len(label_bytes.getbuffer())
                    tar.addfile(label_info, label_bytes)


def files_of(directory) -> dict[str, bytes]:
    directory = Path(directory)
    return {str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


# ----------------------------------------------------------------------------------------
# write_tar_shard
# ----------------------------------------------------------------------------------------


def test_the_images_of_the_test_have_the_modes_they_are_meant_to_have(split):
    assert [split[position]["image"].mode for position in range(7)] == list(MODES)
    assert [split[position]["image"].size for position in range(7)] == [(12, 9)] * 7


def test_a_shard_pairs_every_image_with_its_class_name(split, tmp_path):
    path = tmp_path / "shard.tar"
    script.write_tar_shard(split, CLASS_NAMES, 0, 7, str(path), progress=False)
    members = members_of(path)
    assert [name for name, _ in members] == [f"image_{position}.{kind}" for position in range(7) for kind in ("jpg", "txt")]
    for position in range(7):
        image, caption = members[2 * position][1], members[2 * position + 1][1]
        assert image == jpeg_of(split[position]["image"])
        assert caption == CLASS_NAMES[LABELS[position]].encode("utf-8")
        decoded = Image.open(io.BytesIO(image))
        assert (decoded.format, decoded.mode, decoded.size) == ("JPEG", "RGB", (12, 9))
        # The picture is still the picture: of the seven, the one of its own row is the nearest.
        pixels = np.asarray(decoded, dtype=np.int16)
        distances = [np.abs(pixels - np.asarray(split[row]["image"].convert("RGB"), dtype=np.int16)).mean() for row in range(7)]
        assert int(np.argmin(distances)) == position, distances
    assert members[3][1].decode("utf-8") == "plantae — rhodophyta é"


def test_a_shard_numbers_its_samples_from_zero(split, tmp_path):
    """Samples 3 to 5 of the split are image_0 to image_2 of their shard: WebDataset keys are per shard."""
    path = tmp_path / "shard.tar"
    script.write_tar_shard(split, CLASS_NAMES, 3, 6, str(path), progress=False)
    assert members_of(path) == [
        entry
        for position, row in enumerate(range(3, 6))
        for entry in (
            (f"image_{position}.jpg", jpeg_of(split[row]["image"])),
            (f"image_{position}.txt", CLASS_NAMES[LABELS[row]].encode("utf-8")),
        )
    ]
    empty = tmp_path / "empty.tar"
    script.write_tar_shard(split, CLASS_NAMES, 4, 4, str(empty), progress=False)
    assert members_of(empty) == []


def test_the_class_names_are_those_given_and_the_quality_too(split, tmp_path):
    names = ["first", "second", "third"]
    path = tmp_path / "shard.tar"
    script.write_tar_shard(split, names, 0, 3, str(path), jpeg_quality=40, progress=False)
    members = members_of(path)
    assert [content.decode() for name, content in members if name.endswith(".txt")] == ["first", "third", "second"]
    assert members[4][1] == jpeg_of(split[2]["image"], quality=40) != jpeg_of(split[2]["image"])
    assert len(members[4][1]) < len(jpeg_of(split[2]["image"]))


def test_a_shard_is_a_plain_tar_file_and_always_the_same(split, tmp_path):
    """No time, no owner: two writes give the same bytes, which is what lets shards be compared and resumed."""
    first, second = tmp_path / "first.tar", tmp_path / "second.tar"
    script.write_tar_shard(split, CLASS_NAMES, 0, 7, str(first), progress=False)
    script.write_tar_shard(split, CLASS_NAMES, 0, 7, str(second), progress=True, description="another caption")
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as tar:
        members = tar.getmembers()
    assert {(member.mtime, member.mode, member.uid, member.gid, member.uname, member.gname) for member in members} == {
        (0, 0o644, 0, 0, "", "")
    }
    assert all(member.isreg() for member in members)
    # A header block per member, its content padded to a block, two empty blocks, padded to a record.
    blocks = sum(1 + -(-member.size // 512) for member in members) + 2
    assert first.stat().st_size == -(-blocks * 512 // 10240) * 10240


def test_the_progress_bar_is_optional(split, tmp_path, capsys):
    script.write_tar_shard(split, CLASS_NAMES, 0, 2, str(tmp_path / "quiet.tar"), progress=False, description="quiet shard")
    assert capsys.readouterr().err == ""
    script.write_tar_shard(split, CLASS_NAMES, 0, 2, str(tmp_path / "shown.tar"), description="shown shard")
    assert "shown shard" in capsys.readouterr().err


def test_an_example_without_a_decoded_image_is_refused(tmp_path):
    rows = [{"image": picture(0, "RGB"), "label": 0}, {"image": {"bytes": b"not decoded", "path": None}, "label": 1}]
    with pytest.raises(ValueError, match=r"The 'image' field at index 1 is not a PIL\.Image object"):
        script.write_tar_shard(rows, CLASS_NAMES, 0, 2, str(tmp_path / "shard.tar"), progress=False)


def test_open_clip_reads_a_shard_as_images_with_captions(split, tmp_path):
    """The reader of ``pz_train_clip``: one sample per image, its picture under ``jpg`` and its caption under ``txt``."""
    data = pytest.importorskip("open_clip_train.data")
    webdataset = pytest.importorskip("webdataset")
    script.export_to_tar_shards(datasets.DatasetDict({"train": split}), output_dir=str(tmp_path), shard_size=3)
    pattern = str(tmp_path / "train" / "shard_{00000..00002}.tar")
    samples = list(data.tarfile_to_samples_nothrow(webdataset.SimpleShardList(pattern)))
    assert len(samples) == 7
    assert [sample["__key__"] for sample in samples] == [f"image_{position}" for position in (0, 1, 2, 0, 1, 2, 0)]
    assert all(set(sample) == {"__key__", "__url__", "jpg", "txt"} for sample in samples)
    assert all(data.filter_no_caption_or_no_image(sample) for sample in samples)
    assert [sample["txt"].decode("utf-8") for sample in samples] == [CLASS_NAMES[label] for label in LABELS]
    assert [sample["jpg"] for sample in samples] == [jpeg_of(split[position]["image"]) for position in range(7)]


# ----------------------------------------------------------------------------------------
# export_to_tar_shards
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("shard_size", "jpeg_quality"), [(3, 95), (7, 95), (1_000, 95), (2, 60), (1, 100)])
def test_the_shards_are_those_of_the_script_before_the_writer_was_taken_out(split, tmp_path, shard_size, jpeg_quality):
    splits = datasets.DatasetDict({"train": split, "validation": split_of([6, 5, 4, 3]), "none": split_of([])})
    script.export_to_tar_shards(splits, output_dir=str(tmp_path / "now"), shard_size=shard_size, jpeg_quality=jpeg_quality)
    export_as_published(splits, str(tmp_path / "before"), shard_size=shard_size, jpeg_quality=jpeg_quality)
    now, before = files_of(tmp_path / "now"), files_of(tmp_path / "before")
    assert sorted(now) == sorted(before)
    assert now == before
    shards = {"train": -(-7 // shard_size), "validation": -(-4 // shard_size)}
    assert sorted(now) == sorted(f"{name}/shard_{index:05d}.tar" for name, count in shards.items() for index in range(count))
    assert (tmp_path / "now" / "none").is_dir()  # a split without an image: its directory, and no shard


def test_shards_are_cut_in_the_order_of_the_split(split, tmp_path):
    """Seven images, three a shard: 3, 3 and 1, each shard starting where the one before stopped."""
    script.export_to_tar_shards(datasets.DatasetDict({"train": split}), output_dir=str(tmp_path / "out"), shard_size=3)
    directory = tmp_path / "out" / "train"
    assert sorted(path.name for path in directory.iterdir()) == ["shard_00000.tar", "shard_00001.tar", "shard_00002.tar"]
    captions = [
        [content.decode("utf-8") for name, content in members_of(directory / f"shard_{index:05d}.tar") if name.endswith(".txt")]
        for index in range(3)
    ]
    assert captions == [[CLASS_NAMES[label] for label in LABELS[start : start + 3]] for start in (0, 3, 6)]
    assert members_of(directory / "shard_00002.tar")[0] == ("image_0.jpg", jpeg_of(split[6]["image"]))
    # A split of a multiple of the shard size has no empty shard after its last one.
    script.export_to_tar_shards(
        datasets.DatasetDict({"six": split.select(range(6))}), output_dir=str(tmp_path / "out"), shard_size=3
    )
    assert sorted(path.name for path in (tmp_path / "out" / "six").iterdir()) == ["shard_00000.tar", "shard_00001.tar"]


def test_the_defaults_are_the_settings_of_the_paper(split, tmp_path):
    """One thousand images a shard, JPEG quality 95."""
    script.export_to_tar_shards(datasets.DatasetDict({"train": split}), output_dir=str(tmp_path))
    members = members_of(tmp_path / "train" / "shard_00000.tar")
    assert sorted(path.name for path in (tmp_path / "train").iterdir()) == ["shard_00000.tar"]
    assert len(members) == 14
    assert members[0][1] == jpeg_of(split[0]["image"], quality=95)


# ----------------------------------------------------------------------------------------
# The command
# ----------------------------------------------------------------------------------------


def test_the_command_exports_training_and_validation_only(split, tmp_path, monkeypatch):
    saved = datasets.DatasetDict({"train": split, "validation": split_of([6, 5, 4, 3]), "test": split_of([1, 2])})
    saved.save_to_disk(str(tmp_path / "only_plankton"))
    arguments = ["--input-dir", str(tmp_path / "only_plankton"), "--shard-size", "3", "--jpeg-quality", "80"]

    monkeypatch.setattr(sys, "argv", ["save_planktonzilla_for_clip.py", *arguments, "--output-dir", str(tmp_path / "shards")])
    script.main()
    written = files_of(tmp_path / "shards")
    assert sorted(written) == [
        "train/shard_00000.tar",
        "train/shard_00001.tar",
        "train/shard_00002.tar",
        "validation/shard_00000.tar",
        "validation/shard_00001.tar",
    ]
    expected = datasets.DatasetDict({"train": saved["train"], "validation": saved["validation"]})
    export_as_published(expected, str(tmp_path / "expected"), shard_size=3, jpeg_quality=80)
    assert written == files_of(tmp_path / "expected")

    # --shards-dir is the other name of --output-dir.
    monkeypatch.setattr(sys, "argv", ["save_planktonzilla_for_clip.py", *arguments, "--shards-dir", str(tmp_path / "again")])
    script.main()
    assert files_of(tmp_path / "again") == written


def test_the_command_defaults_to_the_settings_of_the_paper(monkeypatch):
    calls = []
    splits = {"train": "the training split", "validation": "the validation split", "test": "the test split"}
    monkeypatch.setattr(script, "load_from_disk", lambda directory: calls.append(directory) or splits)
    monkeypatch.setattr(
        script, "export_to_tar_shards", lambda dataset_dict, **options: calls.append((dict(dataset_dict), options))
    )
    monkeypatch.setattr(sys, "argv", ["save_planktonzilla_for_clip.py"])
    script.main()
    assert calls == [
        script.INPUT_DIR,
        (
            {"train": "the training split", "validation": "the validation split"},
            {"output_dir": script.SHARDS_DIR, "shard_size": 1_000, "jpeg_quality": 95},
        ),
    ]
    assert Path(script.INPUT_DIR).name == "planktonzilla_17M_only_plankton"
    assert Path(script.SHARDS_DIR).name == "shards"
