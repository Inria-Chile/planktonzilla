"""
(c) Inria

Tests of planktonzilla.paper.metadata: the copy of the non-image columns that every statistic and
the split of the experiments are computed from.

The module also builds the miniature of the published dataset that these tests and those of the
split and of the materialised data share (tests/test_paper_splits.py,
tests/test_paper_experiment_data.py): a few parquet shards of several row groups, with an image
column of real encoded images, in the layout and with the column names of
``project-oceania/planktonzilla-17M``. Nothing here touches the network.
"""

from __future__ import annotations

import errno
import io
import json
import os
import re
import shutil
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from planktonzilla.paper import constants, metadata
from planktonzilla.paper.constants import RANKS

# ----------------------------------------------------------------------------------------
# The miniature of the published dataset
# ----------------------------------------------------------------------------------------

COPEPODA = ("animalia", "arthropoda", "copepoda")
CALANIDAE = (*COPEPODA, "calanoida", "calanidae")
CALANUS = (*CALANIDAE, "calanus", "finmarchicus")  # all seven ranks
ANIMALIA = ("animalia",)  # one rank
ARTHROPODA = ("animalia", "arthropoda")
OCHROPHYTA = ("chromista", "ochrophyta")
CHAETOCEROS = ("chromista", "ochrophyta", "bacillariophyceae", "chaetocerotales")
PLANTAE = ("plantae",)
SIPHONOPHORAE = ("animalia", "cnidaria", None, "siphonophorae")  # a rank missing in the middle
ACANTHARIA = ("chromista", "radiozoa", "acantharia")  # only the held-out source has it
CYANOBACTERIA = ("bacteria", "cyanobacteria")  # only the held-out source has it
NO_RANK = ()

HELD_OUT = "planktoscope"

# (source, ranks, plankton flag, images). The sources stand for:
#   whoi          a source with classes that are cut, one of exactly five images, one of three
#                 (kept whole in training), plankton images with no rank, and non-plankton images;
#   zooscan       a second source that is cut, sharing classes with the first;
#   lensless      a source whose classes all have fewer than five images: whole in training;
#   planktoscope  the held-out source: classes the others have, and two they do not.
CLASSES: tuple[tuple[str, tuple, bool | None, int], ...] = (
    ("whoi", COPEPODA, True, 23),
    ("whoi", CALANIDAE, True, 12),
    ("whoi", OCHROPHYTA, True, 9),
    ("whoi", SIPHONOPHORAE, True, 7),
    ("whoi", PLANTAE, True, 5),
    ("whoi", CALANUS, True, 3),
    ("whoi", NO_RANK, True, 4),
    ("whoi", COPEPODA, False, 4),
    ("whoi", NO_RANK, False, 2),
    ("whoi", COPEPODA, None, 2),
    ("zooscan", ANIMALIA, True, 14),
    ("zooscan", ARTHROPODA, True, 10),
    ("zooscan", COPEPODA, True, 8),
    ("zooscan", CHAETOCEROS, True, 6),
    ("zooscan", CALANUS, True, 2),
    ("zooscan", NO_RANK, False, 5),
    ("lensless", ARTHROPODA, True, 4),
    ("lensless", OCHROPHYTA, True, 3),
    ("lensless", PLANTAE, True, 1),
    (HELD_OUT, COPEPODA, True, 9),
    (HELD_OUT, ACANTHARIA, True, 11),
    (HELD_OUT, CYANOBACTERIA, True, 3),
    (HELD_OUT, CALANUS, True, 4),
    (HELD_OUT, NO_RANK, True, 1),
    (HELD_OUT, ANIMALIA, False, 4),
)

METADATA_COLUMNS = (
    "dataset",
    "original_label",
    "original_path",
    *RANKS,
    "proposed_label",
    "plankton",
    "root_class",
    "qualifier",
    "Latitude",
    "ObjID",
)

SCHEMA = pa.schema(
    [
        pa.field(metadata.IMAGE_COLUMN, pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
        *(pa.field(name, pa.string()) for name in ("dataset", "original_label", "original_path", *RANKS, "proposed_label")),
        pa.field("plankton", pa.bool_()),
        pa.field("root_class", pa.string()),
        pa.field("qualifier", pa.string()),
        pa.field("Latitude", pa.float32()),
        pa.field("ObjID", pa.string()),
    ]
)


def lineage_of(ranks) -> str:
    """The class of a row as the published script writes it: the ranks it has, joined by a space."""
    return " ".join(rank for rank in ranks if rank not in ("", None))


def image_bytes(number: int, side: int = 8) -> bytes:
    """A PNG that no other row has: noise seeded by ``number``; RGB, grayscale or RGBA in turn."""
    channels = (3, 1, 4)[number % 3]
    pixels = np.random.default_rng(10_000 + number).integers(0, 256, size=(side, side, channels), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels[..., 0] if channels == 1 else pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def published_rows(classes=CLASSES, seed: int = 7) -> list[dict]:
    """The rows of the miniature in dataset order, without their image.

    The rows are shuffled once, with a fixed seed: every shard and every row group then mixes
    sources, classes and images that are not plankton, which is the hard case for everything
    that addresses a row by its position.
    """
    rows = []
    for source, ranks, plankton, count in classes:
        padded = (*ranks, *[None] * (len(RANKS) - len(ranks)))
        for number in range(count):
            rows.append(
                {
                    "dataset": source,
                    "original_label": (lineage_of(ranks).split(" ")[-1] or "detritus").capitalize(),
                    "original_path": f"/{source}/{len(rows)}.png",
                    **dict(zip(RANKS, padded, strict=True)),
                    "proposed_label": lineage_of(ranks).split(" ")[-1] or None,
                    "plankton": plankton,
                    "root_class": "living" if plankton else "not_living",
                    "qualifier": None,
                    "Latitude": float(number) if source == "whoi" else None,
                    "ObjID": str(len(rows)),
                }
            )
    order = np.random.default_rng(seed).permutation(len(rows))
    return [rows[position] for position in order]


@dataclass
class Published:
    """A miniature written to disk: where it is, and what every row holds."""

    root: Path
    rows: list[dict]
    images: list[bytes]
    shards: list[list]  # [file name, rows], in reading order

    @property
    def files(self) -> list[Path]:
        return [self.root / "data" / name for name, _ in self.shards]

    def lineage(self, row: int) -> str:
        return lineage_of(self.rows[row][rank] for rank in RANKS)

    def is_plankton(self, row: int) -> bool:
        """The published script's filter: flagged as plankton, and a Kingdom that is not the empty string."""
        return self.rows[row]["plankton"] is True and self.rows[row]["Kingdom"] != ""


def write_published(
    root: Path,
    rows: list[dict] | None = None,
    *,
    shard_rows: tuple[int, ...] | None = None,
    row_group: int = 16,
    side: int = 8,
    images: list[bytes] | None = None,
) -> Published:
    """Write a miniature as ``<root>/data/train-0000i-of-0000n.parquet``, several row groups a shard."""
    rows = published_rows() if rows is None else rows
    images = [image_bytes(number, side) for number in range(len(rows))] if images is None else images
    if shard_rows is None:
        first, second = len(rows) * 3 // 8, len(rows) // 4  # unequal on purpose
        shard_rows = (first, second, len(rows) - first - second)
    assert sum(shard_rows) == len(rows)
    directory = root / "data"
    directory.mkdir(parents=True, exist_ok=True)
    shards, start = [], 0
    for index, count in enumerate(shard_rows):
        name = f"train-{index:05d}-of-{len(shard_rows):05d}.parquet"
        columns = {metadata.IMAGE_COLUMN: [{"bytes": image, "path": None} for image in images[start : start + count]]}
        columns |= {column: [row[column] for row in rows[start : start + count]] for column in METADATA_COLUMNS}
        pq.write_table(pa.table(columns, schema=SCHEMA), directory / name, row_group_size=row_group)
        shards.append([name, count])
        start += count
    return Published(root=root, rows=rows, images=images, shards=shards)


@pytest.fixture()
def published(tmp_path) -> Published:
    return write_published(tmp_path / "published")


@pytest.fixture()
def copy(published, tmp_path) -> Path:
    """A metadata copy of the miniature."""
    return metadata.fetch_metadata(tmp_path / "metadata", str(published.root))


class TrackingFile:
    """A file object that records the byte ranges read from it, and can fail once the footer is read."""

    def __init__(self, handle, ranges: list[tuple[int, int]], failure: BaseException | None = None):
        self._handle, self._ranges, self._failure, self._reads = handle, ranges, failure, 0

    def read(self, size: int = -1):
        self._reads += 1
        # Not the first read, which is the footer's: the columns are read by pyarrow on threads
        # of its own, and that is where a connection that drops is met.
        if self._failure is not None and self._reads > 1:
            raise self._failure
        start = self._handle.tell()
        data = self._handle.read(size)
        self._ranges.append((start, start + len(data)))
        return data

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self._handle.close()


class TrackingFilesystem:
    """Stands in for the file system of a source: records what is opened and read, and can fail on demand."""

    def __init__(self, failures: list[BaseException] | None = None):
        self.opened: list[str] = []
        self.options: list[dict] = []
        self.read: dict[str, list[tuple[int, int]]] = {}
        self.failures = list(failures or [])
        # One per file opened: raised by every read of that file after its first.
        self.read_failures: list[BaseException] = []

    def open(self, path, mode="rb", **options):
        self.opened.append(os.path.basename(path))
        self.options.append(options)
        if self.failures:
            raise self.failures.pop(0)
        failure = self.read_failures.pop(0) if self.read_failures else None
        return TrackingFile(open(path, mode), self.read.setdefault(os.path.basename(path), []), failure)


@pytest.fixture()
def tracked(monkeypatch):
    """Route the shards of a local source through a :class:`TrackingFilesystem`; returns it."""
    filesystem = TrackingFilesystem()
    list_shards = metadata._list_shards

    def listing(source, revision):
        return filesystem, list_shards(source, revision)[1]

    monkeypatch.setattr(metadata, "_list_shards", listing)
    return filesystem


# ----------------------------------------------------------------------------------------
# fetch_metadata
# ----------------------------------------------------------------------------------------


def test_the_miniature_has_what_the_tests_rely_on(published):
    """The fixture itself: several row groups a shard, mixed sources, and every kind of row."""
    assert [count for _, count in published.shards] == [58, 39, 59]
    footers = [pq.ParquetFile(path).metadata for path in published.files]
    groups = [[footer.row_group(group).num_rows for group in range(footer.num_row_groups)] for footer in footers]
    assert groups == [[16, 16, 16, 10], [16, 16, 7], [16, 16, 16, 11]]
    start = 0
    for sizes in groups:
        for size in sizes:
            assert len({row["dataset"] for row in published.rows[start : start + size]}) > 1  # no row group of one source
            start += size
    assert len(set(published.images)) == len(published.rows) == 156
    assert {Image.open(io.BytesIO(image)).mode for image in published.images} == {"RGB", "L", "RGBA"}
    plankton = [row for row in range(156) if published.is_plankton(row)]
    assert len(plankton) == 139  # 63 of whoi, 40 of zooscan, 8 of lensless, 28 of planktoscope
    assert sum(published.lineage(row) == "" for row in plankton) == 5
    assert sum(row["plankton"] is None for row in published.rows) == 2
    # The script joins the ranks a row has; one lineage skips a rank, one has all seven.
    assert lineage_of(SIPHONOPHORAE) == "animalia cnidaria siphonophorae"
    assert lineage_of(CALANUS) == "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus"


def test_fetch_copies_every_column_but_the_image(published, copy):
    assert sorted(path.name for path in copy.iterdir()) == sorted([name for name, _ in published.shards] + ["source.json"])
    start = 0
    for name, count in published.shards:
        table = pq.read_table(copy / name)
        assert table.column_names == list(METADATA_COLUMNS)
        assert table.to_pylist() == [
            {column: row[column] for column in METADATA_COLUMNS} for row in published.rows[start : start + count]
        ]
        start += count


def test_fetch_records_where_the_copy_comes_from(published, copy):
    info = json.loads((copy / "source.json").read_text(encoding="utf-8"))
    assert info == {
        "source": str(published.root.resolve()),
        "revision": None,
        "num_rows": 156,
        "shards": published.shards,
        "columns": list(METADATA_COLUMNS),
    }
    read = metadata.read_info(copy)
    assert (read.source, read.revision, read.num_rows, read.shards) == (str(published.root), None, 156, published.shards)
    assert read.describe() == f"{published.root} (156 rows in 3 shards)"


def test_fetch_records_a_relative_source_by_its_absolute_path(published, tmp_path, monkeypatch):
    """A manifest computed from the copy names the image source for a command run from anywhere."""
    monkeypatch.chdir(published.root.parent)
    directory = metadata.fetch_metadata(tmp_path / "relative", published.root.name)
    assert metadata.read_info(directory).source == str(published.root)
    # Asked again under the relative name, from the same place: the same copy, not a refusal.
    assert metadata.fetch_metadata(tmp_path / "relative", published.root.name) == directory


def test_fetch_never_reads_an_image(tmp_path, tracked):
    """Column projection: the bytes of the image column are not asked for.

    pyarrow reads the last 64 KiB of a file for its footer, whatever they hold, so the images
    are made large enough (25 KiB on average) for nearly all of them to lie before that window;
    no read may touch those.
    """
    published = write_published(tmp_path / "published", side=96)
    metadata.fetch_metadata(tmp_path / "metadata", str(published.root))

    checked = 0
    for path in published.files:
        size = path.stat().st_size
        assert size > 500_000
        footer_window = size - 65_536
        parquet = pq.ParquetFile(path).metadata
        reads = tracked.read[path.name]
        assert reads, "the shard was not read through the tracked file system"
        for group in range(parquet.num_row_groups):
            for column in range(parquet.num_columns):
                chunk = parquet.row_group(group).column(column)
                if chunk.path_in_schema != "image.bytes":
                    continue
                start = chunk.dictionary_page_offset or chunk.data_page_offset
                end = min(start + chunk.total_compressed_size, footer_window)
                if end <= start:
                    continue
                assert not [(low, high) for low, high in reads if low < end and high > start], (
                    path.name,
                    group,
                    chunk.path_in_schema,
                )
                checked += 1
    assert checked == 11  # every row group has images before the footer window
    read = sum(high - low for reads in tracked.read.values() for low, high in reads)
    assert 0 < read < 0.1 * sum(path.stat().st_size for path in published.files)


def test_fetch_asks_for_the_footer_and_one_range_per_row_group(tmp_path, tracked):
    """What a remote source is asked for: the footer, then the columns of each row group in one range.

    The file of a remote file system reads ahead of every range it is asked for (5 MiB for the
    Hub's: 4.2 GB over the published dataset, measured, for columns that take 0.24 GB), so the
    copy opens its shards with that turned off. pyarrow then has to group its reads itself, or
    every column chunk becomes a request of its own (65 for the first shard here, and 25,000
    for the published dataset, which the Hub answers with 429).
    """
    published = write_published(tmp_path / "published", side=96)
    metadata.fetch_metadata(tmp_path / "metadata", str(published.root))
    assert tracked.options == [{"cache_type": "none"}] * len(published.files)
    for path in published.files:
        parquet = pq.ParquetFile(path).metadata
        assert parquet.num_columns == 18
        assert len(tracked.read[path.name]) == parquet.num_row_groups + 1, path.name


def test_fetch_resumes_without_reading_a_shard_twice(published, tmp_path, tracked):
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(published.root))
    assert sorted(tracked.opened) == [name for name, _ in published.shards]
    before = {path.name: path.read_bytes() for path in directory.iterdir()}

    tracked.opened.clear()
    assert metadata.fetch_metadata(tmp_path / "metadata", str(published.root)) == directory
    assert tracked.opened == []
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_an_interrupted_fetch_is_continued_and_only_from_the_same_source(published, tmp_path, monkeypatch):
    """A shard that is there is kept, so an unfinished copy must not be completed from another source."""
    out = tmp_path / "metadata"
    copy_shard = metadata._copy_shard

    def failing(filesystem, path, destination, retries, wait):
        if path.endswith("train-00001-of-00003.parquet"):
            raise KeyError("stands for a crash")
        return copy_shard(filesystem, path, destination, retries, wait)

    monkeypatch.setattr(metadata, "_copy_shard", failing)
    with pytest.raises(KeyError):
        metadata.fetch_metadata(out, str(published.root), workers=1)
    assert not (out / "source.json").exists()
    assert metadata.read_info(out, missing_ok=True) is None
    assert (out / "train-00000-of-00003.parquet").exists()
    assert not list(out.glob("*.parquet.part"))
    monkeypatch.setattr(metadata, "_copy_shard", copy_shard)

    # Same shard names, other rows: taken for the rest of the first copy, it would mix two datasets.
    other = write_published(tmp_path / "other", published_rows(seed=8))
    with pytest.raises(ValueError, match="refusing to mix"):
        metadata.fetch_metadata(out, str(other.root))

    assert metadata.fetch_metadata(out, str(published.root)) == out
    assert metadata.read_info(out).num_rows == 156
    assert sorted(path.name for path in out.iterdir()) == sorted([name for name, _ in published.shards] + ["source.json"])


def test_a_shard_that_could_not_be_written_whole_is_read_again(published, tmp_path, tracked, monkeypatch):
    out = tmp_path / "metadata"
    write_table = pq.write_table

    def full_disk(table, where, **options):
        if "train-00001-of-00003" not in str(where):
            return write_table(table, where, **options)
        Path(where).write_bytes(b"PAR1 and no footer")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(metadata.pq, "write_table", full_disk)
    with pytest.raises(OSError, match="No space left on device"):
        metadata.fetch_metadata(out, str(published.root), workers=1)
    # The next shard may have been copied before the error stopped the run; the one that failed is not there.
    left = {path.name for path in out.iterdir()} - {"train-00002-of-00003.parquet"}
    assert left == {"train-00000-of-00003.parquet", "unfinished.json"}

    monkeypatch.setattr(metadata.pq, "write_table", write_table)
    tracked.opened.clear()
    assert metadata.fetch_metadata(out, str(published.root), workers=1) == out
    assert "train-00001-of-00003.parquet" in tracked.opened and "train-00000-of-00003.parquet" not in tracked.opened
    assert metadata.scan_metadata(out).collect().height == 156


@pytest.mark.parametrize("stopped_at", ["source.json", "unfinished.json"])
def test_a_full_disk_while_a_copy_is_recorded_does_not_block_the_next_run(
    published, tmp_path, tracked, monkeypatch, stopped_at
):
    """Cut under its own name, either record would end every later command on a JSON error that names no file."""
    out = tmp_path / "metadata"
    write_text = Path.write_text

    def full_disk(self, data, *args, **kwargs):
        if not self.name.startswith(stopped_at):
            return write_text(self, data, *args, **kwargs)
        write_text(self, data[: len(data) // 2], *args, **kwargs)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space left on device"):
        metadata.fetch_metadata(out, str(published.root))
    monkeypatch.setattr(Path, "write_text", write_text)
    assert metadata.read_info(out, missing_ok=True) is None
    shards = [name for name, _ in published.shards]
    if stopped_at == "source.json":  # every shard is there, and what they are a copy of
        assert sorted(path.name for path in out.iterdir()) == [*shards, "unfinished.json"]
        other = write_published(tmp_path / "other", published_rows(seed=8))
        with pytest.raises(ValueError, match="refusing to mix"):
            metadata.fetch_metadata(out, str(other.root))
        tracked.opened.clear()
    else:  # nothing was read before the claim was down
        assert not list(out.iterdir())

    assert metadata.fetch_metadata(out, str(published.root)) == out
    assert sorted(tracked.opened) == ([] if stopped_at == "source.json" else shards)
    assert metadata.read_info(out).num_rows == 156
    assert sorted(path.name for path in out.iterdir()) == ["source.json", *shards]


def test_fetch_refuses_another_source_in_a_finished_copy(published, copy, tmp_path):
    other = write_published(tmp_path / "other", published_rows(seed=8))
    with pytest.raises(ValueError, match="refusing to mix"):
        metadata.fetch_metadata(copy, str(other.root))
    with pytest.raises(ValueError, match="refusing to mix"):
        metadata.fetch_metadata(copy, "some/repo", "0123456789abcdef")  # refused before any network access


def test_fetch_refuses_shards_that_do_not_have_the_same_columns(published, tmp_path):
    odd = published.files[2]
    pq.write_table(pq.read_table(odd).drop_columns(["ObjID"]), odd)
    with pytest.raises(ValueError, match=r"The shard train-00002-of-00003\.parquet has columns"):
        metadata.fetch_metadata(tmp_path / "metadata", str(published.root), workers=1)
    assert not (tmp_path / "metadata" / "source.json").exists()


def test_a_dropped_connection_is_retried_and_a_missing_file_is_not(published, tmp_path, tracked, monkeypatch):
    """The Hub client's timeout is not an OSError; it is the failure a long download meets."""
    import httpx2

    naps = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    tracked.failures = [httpx2.ReadTimeout("timed out"), ConnectionResetError("reset")]
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(published.root), workers=1, retries=3, retry_wait=2.0)
    assert metadata.read_info(directory).num_rows == 156
    assert tracked.opened == ["train-00000-of-00003.parquet"] * 3 + [
        "train-00001-of-00003.parquet",
        "train-00002-of-00003.parquet",
    ]
    assert naps == [2.0, 4.0]  # longer before each new attempt, none after a success

    tracked.opened.clear()
    tracked.failures = [FileNotFoundError("gone")]
    with pytest.raises(FileNotFoundError):
        metadata.fetch_metadata(tmp_path / "second", str(published.root), workers=1, retries=3, retry_wait=2.0)
    assert tracked.opened.count("train-00000-of-00003.parquet") == 1
    assert naps == [2.0, 4.0]


def test_a_connection_that_drops_while_the_columns_are_read_is_retried(published, tmp_path, tracked, monkeypatch):
    """The columns are read on pyarrow's own threads: what a read raises there must come out as it was raised.

    Were it wrapped in an Arrow error on the way, a timeout would no longer be recognised as
    worth another attempt, and one dropped connection in 1,100 requests would end the copy.
    """
    import httpx2

    naps = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    tracked.read_failures = [httpx2.ReadTimeout("timed out"), httpx2.RemoteProtocolError("closed")]
    directory = metadata.fetch_metadata(tmp_path / "metadata", str(published.root), workers=1, retries=3, retry_wait=2.0)
    assert metadata.read_info(directory).num_rows == 156
    assert tracked.opened == ["train-00000-of-00003.parquet"] * 3 + [
        "train-00001-of-00003.parquet",
        "train-00002-of-00003.parquet",
    ]
    assert naps == [2.0, 4.0]

    # A file that vanished between the footer and the columns is not asked for again.
    tracked.opened.clear()
    tracked.read_failures = [FileNotFoundError("gone")]
    with pytest.raises(FileNotFoundError, match="gone"):
        metadata.fetch_metadata(tmp_path / "second", str(published.root), workers=1, retries=3, retry_wait=2.0)
    assert tracked.opened.count("train-00000-of-00003.parquet") == 1
    assert naps == [2.0, 4.0]


def test_a_connection_that_keeps_dropping_ends_the_fetch(published, tmp_path, tracked, monkeypatch):
    naps = []
    monkeypatch.setattr(metadata.time, "sleep", naps.append)
    tracked.failures = [TimeoutError("timed out")] * 3
    with pytest.raises(RuntimeError, match=r"train-00000-of-00003\.parquet after 3 attempts") as failure:
        metadata.fetch_metadata(tmp_path / "metadata", str(published.root), workers=1, retries=3, retry_wait=1.0)
    assert isinstance(failure.value.__cause__, TimeoutError)
    assert naps == [1.0, 2.0]  # no wait after the last attempt
    assert tracked.opened.count("train-00000-of-00003.parquet") == 3


def pool_that_tells(dropped: threading.Event) -> type[ThreadPoolExecutor]:
    """A pool that sets ``dropped`` once it has cancelled the work it still had in its queue."""

    class Pool(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            if cancel_futures:
                dropped.set()

    return Pool


def test_a_failure_drops_the_shards_still_queued(published, tmp_path, monkeypatch):
    """Without it the pool reads every remaining shard before the error is reported: 188 of them, for the real dataset."""
    started, dropped = [], threading.Event()

    def copy_shard(filesystem, path, destination, retries, wait):
        started.append(os.path.basename(path))
        if len(started) == 1:
            raise ValueError("stands for a shard that is refused")
        dropped.wait(10)  # in flight until the queue is dropped, however long the failure takes to be noticed
        return 0, []

    monkeypatch.setattr(metadata, "ThreadPoolExecutor", pool_that_tells(dropped))
    monkeypatch.setattr(metadata, "_copy_shard", copy_shard)
    with pytest.raises(ValueError, match="refused"):
        metadata.fetch_metadata(tmp_path / "metadata", str(published.root), workers=1)
    assert "train-00002-of-00003.parquet" not in started
    assert started[0] == "train-00000-of-00003.parquet"


@pytest.mark.parametrize(
    ("error", "again"),
    [
        (OSError("broken pipe"), True),
        (TimeoutError(), True),
        (ConnectionResetError(), True),
        (FileNotFoundError(), False),
        (PermissionError(), False),
        (ValueError("not a parquet file"), False),
        (KeyError("column"), False),
        # The output's refusals, which reach the rule when what is retried also writes: the disk is as full next time.
        (OSError(errno.ENOSPC, "No space left on device"), False),
        (OSError(errno.EDQUOT, "Disk quota exceeded"), False),
        (OSError(errno.EFBIG, "File too large"), False),
        (OSError(errno.EROFS, "Read-only file system"), False),
        (OSError(errno.EIO, "Input/output error"), True),
    ],
)
def test_which_errors_are_worth_another_attempt(error, again):
    assert metadata._worth_retrying(error) is again


def test_the_shards_a_download_lacks_are_those_the_names_of_the_others_count():
    whole = [f"train-{index:05d}-of-00004.parquet" for index in range(4)]
    assert metadata.missing_shards(whole) == []
    assert metadata.missing_shards(whole[:1] + whole[2:3]) == ["train-00001-of-00004.parquet", "train-00003-of-00004.parquet"]
    # Each split counts its own shards, with the digits its names have.
    assert metadata.missing_shards([*whole, "test-0-of-2.parquet"]) == ["test-1-of-2.parquet"]
    assert metadata.missing_shards(["validation-00001-of-00002.parquet"]) == ["validation-00000-of-00002.parquet"]
    # A whole split is whole however its shards are numbered: without padding, or from one.
    unpadded = [f"train-{index}-of-12.parquet" for index in range(12)]
    assert metadata.missing_shards(unpadded) == []
    assert metadata.missing_shards(unpadded[:7] + unpadded[8:]) == ["train-7-of-12.parquet"]
    assert metadata.missing_shards([f"part-{number}-of-3.parquet" for number in (1, 2, 3)]) == []
    # Two configurations of one split name, each counting its own.
    assert metadata.missing_shards([*whole, "train-00001-of-00002.parquet"]) == ["train-00000-of-00002.parquet"]
    # Names that count nothing leave nothing to miss.
    assert metadata.missing_shards(["part-00000.parquet", "images.parquet", "train-00000-of-00002.parquet.part"]) == []
    assert metadata.missing_shards([]) == []


def test_a_source_that_lacks_shards_is_refused_before_anything_is_copied(published, tmp_path, tracked):
    """What an interrupted download leaves is whole shards, fewer of them: every command ran on it and exited 0.

    The rows would be numbered over the part that is there, the splits computed from them would have other sizes and
    other classes than the dataset's, and only a line of `pz_paper splits` about another revision would tell.
    """
    (published.root / "data" / "train-00001-of-00003.parquet").unlink()

    with pytest.raises(FileNotFoundError) as refused:
        metadata.fetch_metadata(tmp_path / "metadata", str(published.root))

    assert str(refused.value) == (
        f"«{published.root}» holds 2 of the 3 shards its file names count; missing: train-00001-of-00003.parquet. "
        "The copy would number the rows of a part of the dataset, and the splits computed from it would be other "
        "splits. Finish the download, then run this again."
    )
    assert tracked.opened == [] and not list((tmp_path / "metadata").iterdir())
    # Many are counted, not all named.
    more = tmp_path / "more"
    more.mkdir()
    for index in (0, 9):
        shutil.copy(published.root / "data" / "train-00000-of-00003.parquet", more / f"train-{index:05d}-of-00010.parquet")
    with pytest.raises(
        FileNotFoundError, match=r"holds 2 of the 10 shards .* train-00005-of-00010\.parquet and 3 more\. The copy"
    ):
        metadata.fetch_metadata(tmp_path / "other", str(more))


def test_the_hub_clients_errors_are_recognised():
    import httpx2

    assert metadata._worth_retrying(httpx2.ReadTimeout("slow"))
    assert metadata._worth_retrying(httpx2.ConnectError("refused"))
    assert metadata._worth_retrying(httpx2.RemoteProtocolError("closed early"))
    assert not metadata._worth_retrying(httpx2.DecodingError("garbage"))  # not a transport failure
    assert not issubclass(httpx2.ReadTimeout, OSError)  # why `except OSError` alone retries nothing of these

    def http_error(status: int) -> OSError:
        error = OSError(f"HTTP {status}")
        error.response = type("Response", (), {"status_code": status})()
        return error

    assert [metadata._worth_retrying(http_error(status)) for status in (401, 403, 404, 408, 429, 500, 503)] == [
        False,
        False,
        False,
        True,
        True,
        True,
        True,
    ]


def test_shards_are_listed_in_the_order_of_their_names(published, tmp_path):
    _, paths = metadata._list_shards(str(published.root), None)
    assert [os.path.basename(path) for path in paths] == [name for name, _ in published.shards]

    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No parquet shard"):
        metadata._list_shards(str(tmp_path / "empty"), None)
    # A directory that is not there is not looked for on the Hub.
    with pytest.raises(FileNotFoundError, match="is not a directory"):
        metadata._list_shards(str(tmp_path / "absent"), None)


def test_a_hub_source_is_listed_at_its_revision(monkeypatch):
    """The pin reaches the request: the shards are globbed at the commit, and sorted."""
    import huggingface_hub

    asked = []

    class Hub:
        def glob(self, pattern):
            asked.append(pattern)
            return [
                "datasets/a/b@c0ffee/data/train-00001-of-00002.parquet",
                "datasets/a/b@c0ffee/data/train-00000-of-00002.parquet",
            ]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Hub)
    filesystem, paths = metadata._list_shards("a/b", "c0ffee")
    assert isinstance(filesystem, Hub)
    assert asked == ["datasets/a/b@c0ffee/**/*.parquet"]
    assert paths == [
        "datasets/a/b@c0ffee/data/train-00000-of-00002.parquet",
        "datasets/a/b@c0ffee/data/train-00001-of-00002.parquet",
    ]


def test_a_hub_source_that_lacks_shards_is_refused_like_a_directory(monkeypatch, tmp_path):
    """A repository whose upload stopped half way numbers its rows wrongly just as a download does."""
    import huggingface_hub

    class Hub:
        def glob(self, pattern):
            return ["datasets/a/b@c0ffee/data/train-00001-of-00003.parquet"]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Hub)
    with pytest.raises(
        FileNotFoundError,
        match=r"^«a/b» at revision c0ffee holds 1 of the 3 shards .* missing: train-00000-of-00003\.parquet, "
        r"train-00002-of-00003\.parquet\. .* other splits\. Name a revision that has them all\.$",
    ):
        metadata.fetch_metadata(tmp_path / "metadata", "a/b", "c0ffee")
    assert not list((tmp_path / "metadata").iterdir())


# ----------------------------------------------------------------------------------------
# ensure_metadata, default places
# ----------------------------------------------------------------------------------------


def test_default_directory_names_the_source_and_the_revision():
    assert metadata.default_metadata_dir() == Path("data/paper/metadata") / (
        "project-oceania__planktonzilla-17M@" + constants.DATASET_REVISION[:12]
    )
    assert metadata.default_metadata_dir("a/b", "0123456789abcdef") == Path("data/paper/metadata/a__b@0123456789ab")
    assert metadata.default_metadata_dir("/some/dir/", None) == Path("data/paper/metadata/some__dir")


@pytest.mark.parametrize(
    ("revision", "name"),
    [
        ("main", "a__b@main"),
        ("refs/pr/1", "a__b@refs__pr__1"),
        ("refs/convert/parquet", "a__b@refs__convert__parquet"),
        # Two branches that begin alike are two copies.
        ("release-2026-05", "a__b@release-2026-05"),
        ("release-2026-06", "a__b@release-2026-06"),
        ("7fd542ef9fc99e6e850bed06bbd8884f43192347", "a__b@7fd542ef9fc9"),
        ("7fd542ef9fc9-with-depths", "a__b@7fd542ef9fc9-with-depths"),  # a branch named after a commit is not the commit
    ],
)
def test_a_copy_is_one_directory_whatever_the_revision_is_called(revision, name):
    """`--revision refs/pr/1` put the copy two directories further down, where no other command found it."""
    assert metadata.default_metadata_dir("a/b", revision) == Path("data/paper/metadata") / name


@pytest.mark.parametrize(("revision", "said"), [("c0ffee", "«a/b» at revision c0ffee. "), (None, "«a/b». ")])
def test_a_hub_repo_without_shards_is_named_with_the_revision_asked_for(monkeypatch, revision, said):
    """The shards may be on another branch: the message says which one was looked at."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: SimpleNamespace(glob=lambda pattern: []))
    with pytest.raises(FileNotFoundError, match=rf"^No parquet shard found in {said}Give a Hub dataset repo id or a directory"):
        metadata._list_shards("a/b", revision)


def test_a_directory_named_by_dots_is_kept_under_its_absolute_path(tmp_path, monkeypatch):
    """«.» and «..» are not names: a copy called so is the directory of the copies, or the one above it."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "a" / "b")
    copies = Path("data/paper/metadata")
    here = str(tmp_path / "a" / "b").strip("/").replace("/", "__")
    above = str(tmp_path / "a").strip("/").replace("/", "__")
    for given in (".", "./", "./."):
        assert metadata.default_metadata_dir(given, None) == copies / here
    for given in ("..", "../", "../b/.."):
        assert metadata.default_metadata_dir(given, None) == copies / above
    assert metadata.default_metadata_dir("../c/d", None) == copies / f"{above}__c__d"
    # A path below the working directory keeps its own name, however it is written.
    for given in ("c/d", "./c/d", "c//d/", "c/./d"):
        assert metadata.default_metadata_dir(given, None) == copies / "c__d"
    assert metadata.default_metadata_dir("/", None) == copies / "root"
    for given in (".", "..", "../c", "/"):
        assert metadata.default_metadata_dir(given, None).parent == copies


def test_ensure_metadata_offline_fails_when_there_is_no_copy(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"fetching one was turned off\. `pz_paper metadata` writes one\.$"):
        metadata.ensure_metadata(tmp_path / "nothing", offline=True)


def test_ensure_metadata_returns_an_existing_copy_without_reading_the_source(copy, tracked):
    assert metadata.ensure_metadata(copy, offline=True) == copy
    assert metadata.ensure_metadata(copy, "some/repo", "0123456789abcdef") == copy  # no network: the copy is there
    assert tracked.opened == []


def test_ensure_metadata_fetches_a_missing_copy(published, tmp_path):
    directory = metadata.ensure_metadata(tmp_path / "fetched", str(published.root))
    assert metadata.read_info(directory).num_rows == 156


def test_ensure_and_fetch_agree_on_the_default_place_of_a_local_source(published, tmp_path, monkeypatch, tracked):
    """A local directory has no revision; looked for under the pinned one, its copy would be made twice."""
    monkeypatch.chdir(tmp_path)
    fetched = metadata.fetch_metadata(None, str(published.root))
    assert fetched == metadata.default_metadata_dir(str(published.root), None)
    tracked.opened.clear()
    assert metadata.ensure_metadata(None, str(published.root)) == fetched
    assert tracked.opened == []
    assert [path.name for path in (tmp_path / "data" / "paper" / "metadata").iterdir()] == [fetched.name]


def test_read_info_of_a_directory_that_is_not_a_copy(tmp_path):
    assert metadata.read_info(tmp_path, missing_ok=True) is None
    with pytest.raises(FileNotFoundError, match="is not a metadata copy"):
        metadata.read_info(tmp_path)


def test_a_damaged_record_of_a_copy_is_named(published, tmp_path):
    copied = metadata.fetch_metadata(tmp_path / "copied", str(published.root))
    (copied / "source.json").write_text('{"source": "own', encoding="utf-8")
    for missing_ok in (False, True):
        with pytest.raises(ValueError, match=r"copied/source\.json is not a whole JSON file \(Unterminated string"):
            metadata.read_info(copied, missing_ok=missing_ok)
    (copied / "source.json").rename(copied / "unfinished.json")  # what an interrupted copy leaves in its place
    with pytest.raises(ValueError, match=r"copied/unfinished\.json is not a whole JSON file \(Unterminated string"):
        metadata.fetch_metadata(copied, str(published.root))


@pytest.mark.parametrize("left", [0, 7, 500, -1, None], ids=["empty", "7 bytes", "500 bytes", "all but one byte", "a hole"])
def test_a_shard_that_was_not_copied_whole_is_named(published, tmp_path, left):
    """It was one of 189, and the message "Parquet magic bytes not found in footer" and no more."""
    copied = metadata.fetch_metadata(tmp_path / "copied", str(published.root))
    cut = copied / "train-00001-of-00003.parquet"
    whole = cut.read_bytes()
    # A download that reserves the file first can leave a block of zeros in it: here, where the footer begins.
    footer = len(whole) - 8 - int.from_bytes(whole[-8:-4], "little")
    cut.write_bytes(whole[:footer] + bytes(600) + whole[footer + 600 :] if left is None else whole[:left])
    message = rf"^{re.escape(str(cut))} is not a whole Parquet file \(\S.+\): a copy that did not finish, or a file of "
    with pytest.raises(ValueError, match=message):
        metadata.scan_metadata(copied)
    (copied / "source.json").unlink()  # as a copy that is to be continued
    with pytest.raises(ValueError, match=message):
        metadata.fetch_metadata(copied, str(published.root))


# ----------------------------------------------------------------------------------------
# scan_metadata, class_counts
# ----------------------------------------------------------------------------------------


def test_a_hidden_file_beside_the_shards_of_a_local_source_is_no_shard(published, copy, tmp_path):
    """macOS can leave «._train-00000-of-00003.parquet» beside a shard it copies to a disk of another kind."""
    source = Path(shutil.copytree(published.root, tmp_path / "source"))
    for shard in list(source.rglob("*.parquet")):
        shard.with_name("._" + shard.name).write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        ")
    copied = metadata.fetch_metadata(tmp_path / "copied", str(source))
    assert metadata.scan_metadata(copied).collect().equals(metadata.scan_metadata(copy).collect())


def test_what_a_hidden_directory_of_a_local_source_holds_is_no_shard(published, copy, tmp_path):
    """rsync keeps in «.~tmp~» the files that are not in their place yet. The source may lie under a hidden directory."""
    source = Path(shutil.copytree(published.root, tmp_path / ".downloads" / "source"))
    shard = next(source.rglob("train-00001-of-00003.parquet"))
    held = shard.parent / ".~tmp~" / shard.name
    held.parent.mkdir()

    shutil.copy(shard, held)  # a second copy: no second shard
    copied = metadata.fetch_metadata(tmp_path / "copied", str(source))
    assert metadata.scan_metadata(copied).collect().equals(metadata.scan_metadata(copy).collect())

    shard.unlink()  # the only one: the shard is not there, where it would have been taken for the first of the three
    with pytest.raises(FileNotFoundError, match=r"train-00001-of-00003\.parquet"):
        metadata.fetch_metadata(tmp_path / "again", str(source))


def test_a_source_spread_over_several_directories_is_numbered_by_the_names_of_its_shards(published, copy, tmp_path):
    """By their paths the third shard would come first, and every row, and with it the splits, would be another one."""
    source = Path(shutil.copytree(published.root, tmp_path / "source"))
    shard = next(source.rglob("train-00002-of-00003.parquet"))
    (source / "another").mkdir()
    shard.rename(source / "another" / shard.name)
    copied = metadata.fetch_metadata(tmp_path / "copied", str(source))
    assert metadata.scan_metadata(copied).collect().equals(metadata.scan_metadata(copy).collect())


def test_scan_numbers_the_rows_as_the_dataset_does(published, copy):
    """``row_idx`` is the position over the shards in the order of their names."""
    frame = metadata.scan_metadata(copy).collect()
    assert frame[metadata.ROW_INDEX].to_list() == list(range(156))
    assert frame["ObjID"].to_list() == [row["ObjID"] for row in published.rows]
    assert frame["dataset"].to_list() == [row["dataset"] for row in published.rows]
    assert metadata.IMAGE_COLUMN not in frame.columns


def test_scan_refuses_a_copy_that_lost_a_shard(copy):
    (copy / "train-00001-of-00003.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"lacks 1 shard\(s\)"):
        metadata.scan_metadata(copy)


def test_scan_refuses_a_shard_of_another_length(copy):
    """One row less in a shard would give every later ``row_idx`` to another image."""
    shard = copy / "train-00000-of-00003.parquet"
    pq.write_table(pq.read_table(shard).slice(1), shard)
    with pytest.raises(ValueError, match=r"train-00000-of-00003\.parquet \(57 rows, 58 recorded\)"):
        metadata.scan_metadata(copy)
    with pytest.raises(ValueError, match="58 recorded"):
        metadata.class_counts(copy)


def test_class_counts_is_one_row_per_distinct_label_of_a_source(published, copy):
    counts = metadata.class_counts(copy)
    expected = Counter(tuple(row[key] for key in metadata.CLASS_KEYS) for row in published.rows)
    assert counts.columns == [*metadata.CLASS_KEYS, "n"]
    assert counts.height == len(expected) == 25
    assert {tuple(row[:-1]): row[-1] for row in counts.iter_rows()} == dict(expected)
    assert counts["n"].sum() == 156
    assert counts.equals(metadata.class_counts(metadata.scan_metadata(copy)))  # a lazy frame is taken as it is


# ----------------------------------------------------------------------------------------
# with_lineage, rank_value
# ----------------------------------------------------------------------------------------

LINEAGE_CASES = [
    (("animalia", "arthropoda", "copepoda", None, None, None, None), "animalia arthropoda copepoda"),
    (("animalia", None, None, None, None, None, None), "animalia"),
    (("animalia", "cnidaria", None, "siphonophorae", None, None, None), "animalia cnidaria siphonophorae"),
    (("animalia", "cnidaria", "", "siphonophorae", None, None, None), "animalia cnidaria siphonophorae"),
    ((None, "radiozoa", None, None, None, None, None), "radiozoa"),
    ((None, None, None, None, None, None, None), ""),
    (("", "", "", "", "", "", ""), ""),
    (CALANUS, "animalia arthropoda copepoda calanoida calanidae calanus finmarchicus"),
]


def lineage_frame(cases) -> pl.DataFrame:
    return pl.DataFrame(
        {rank: [ranks[position] for ranks, _ in cases] for position, rank in enumerate(RANKS)},
        schema=dict.fromkeys(RANKS, pl.String),
    )


def test_lineage_joins_the_ranks_a_row_has():
    """The script's ``tax_label``: missing and empty ranks are skipped, wherever they are."""
    frame = lineage_frame(LINEAGE_CASES)
    assert metadata.with_lineage(frame)["lineage"].to_list() == [expected for _, expected in LINEAGE_CASES]
    assert [lineage_of(ranks) for ranks, _ in LINEAGE_CASES] == [expected for _, expected in LINEAGE_CASES]
    assert metadata.with_lineage(frame.lazy(), "label").collect()["label"].to_list() == [
        expected for _, expected in LINEAGE_CASES
    ]
    assert metadata.with_lineage(frame).select(RANKS).equals(frame)  # the rank columns are left as they are


def test_a_blank_rank_is_read_as_missing_and_a_kept_one_is_not_stripped():
    frame = lineage_frame([(("animalia", "  ", " arthropoda ", None, None, None, None), None)])
    assert metadata.with_lineage(frame)["lineage"].to_list() == ["animalia  arthropoda "]
    values = frame.select(metadata.rank_value("Kingdom"), metadata.rank_value("Phylum"), metadata.rank_value("Class"))
    assert values.row(0) == ("animalia", None, " arthropoda ")


def test_the_ranks_are_those_of_the_published_script():
    from planktonzilla.planktonzilla_dataset import gen_planktonzilla_only_plankton as script

    assert tuple(script.TAXONOMY_COLS) == tuple(RANKS)
    assert RANKS == ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")


# ----------------------------------------------------------------------------------------
# The class counts shipped with the package
# ----------------------------------------------------------------------------------------

# Rows per source, and rows flagged as plankton, of project-oceania/planktonzilla-17M at the pinned
# revision: counted on a copy of its metadata, independently of this package.
PINNED_ROWS = {
    "global_uvp5": (7_414_467, 576_303),
    "whoi": (3_563_595, 496_900),
    "jedioceans": (1_915_882, 236_945),
    "zooscan": (1_451_745, 993_092),
    "zoocamnet": (1_286_590, 861_441),
    "uvp6net": (634_459, 48_959),
    "isiisnet": (408_166, 60_992),
    "flowcamnet": (301_247, 103_372),
    "planktoscope": (179_720, 134_455),
    "medplanktonset": (77_271, 77_271),
    "syke_ifcb_2022": (63_074, 62_949),
    "planktonset1.0": (60_736, 51_163),
    "sykezooscan2024": (22_753, 21_898),
    "zoolake": (17_942, 17_265),
    "lensless": (6_400, 6_400),
}


def test_bundled_class_counts_are_the_pinned_revision():
    counts = metadata.bundled_class_counts()
    assert counts.columns == [*metadata.CLASS_KEYS, "n"]
    assert counts.height == 1_482
    assert counts.select(metadata.CLASS_KEYS).is_duplicated().sum() == 0
    assert counts["n"].sum() == 17_404_047
    assert counts["n"].min() >= 1

    per_source = {
        source: (total, plankton)
        for source, total, plankton in counts.group_by("dataset")
        .agg(pl.col("n").sum().alias("total"), pl.col("n").filter(pl.col("plankton")).sum().alias("plankton"))
        .iter_rows()
    }
    assert per_source == PINNED_ROWS
    assert set(per_source) == set(constants.SOURCE_KEYS)
    assert len(constants.SOURCE_KEYS) == 15
    assert set(constants.HELD_OUT_DATASETS) < set(per_source)

    plankton = metadata.with_lineage(counts.filter(pl.col("plankton")))
    assert plankton["n"].sum() == 3_749_405
    assert plankton.filter(pl.col("lineage") != "")["n"].sum() == 3_748_889
    assert plankton.filter(pl.col("lineage") != "")["lineage"].n_unique() == 597
    # A blank rank is a null in the published dataset, never an empty or a padded string.
    for rank in RANKS:
        values = counts[rank].drop_nulls()
        assert (values.str.strip_chars() == values).all()
        assert (values.str.len_chars() > 0).all()
        assert not values.str.contains(" ").any()


def test_bundled_class_counts_name_the_repository_and_the_revision():
    """The file says what it is a count of, and it is the revision the package pins."""
    assert metadata.BUNDLED_CLASS_COUNTS.name == f"class_counts_{constants.DATASET_REVISION[:8]}.parquet"
    stored = {key.decode(): value.decode() for key, value in pq.read_schema(metadata.BUNDLED_CLASS_COUNTS).metadata.items()}
    assert stored["repo_id"] == constants.DATASET_REPO_ID == "project-oceania/planktonzilla-17M"
    assert stored["revision"] == constants.DATASET_REVISION == "7fd542ef9fc99e6e850bed06bbd8884f43192347"
    assert stored["rows"] == "17404047"
