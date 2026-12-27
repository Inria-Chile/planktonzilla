"""
(c) Inria

Section 3.1 on disk: the images of every split, and the shards CLIP is trained from.

:mod:`planktonzilla.paper.splits` decides which split each plankton image belongs to from the
metadata alone. This module applies that decision to the images:

:func:`materialize`
    One pass over the published parquet shards. The rows of the manifest are copied, with their
    class index, into ``train/``, ``validation/``, ``test/`` and ``holdout/`` under one
    directory that ``datasets.load_dataset`` reads as it is: the default configuration has the
    three in-domain splits (what ``pz_train`` needs), the ``holdout`` configuration the four
    held-out sources. Images are copied as stored, never decoded. A shard is read only where it
    holds rows that are wanted, and a row group of it in parts of a bounded size, never whole
    (the largest holds 1.55 GiB of images). The pass can be interrupted and resumed, and before
    a row is written its source, its plankton flag and its lineage are read from the shard and
    compared with the manifest's, so a manifest computed from another revision cannot be
    applied by mistake.

    ``datasets`` finds the copy it prepared of a local directory by the name of the directory
    and by the YAML of its card, not by its files. The card therefore carries the number of
    images of every split and a fingerprint of the files, and the card of a directory whose
    copy is not finished points at no file: a directory that was completed, another one of
    the same name, or one whose copy was interrupted is never read as something else.

    It replaces ``gen_planktonzilla_only_plankton.py`` for the paper's experiments. That script
    builds the same three splits (:mod:`~planktonzilla.paper.splits` is tested to assign every
    row as it does), but it has no notion of the four held-out sources, reads whatever revision
    is current, and its result, ``project-oceania/planktonzilla_only_plankton``, is not public.

:func:`export_clip_shards`
    The WebDataset ``.tar`` shards of ``save_planktonzilla_for_clip.py`` — an RGB JPEG and a
    caption, the class lineage, per image — written with that script's own shard writer, in the
    row order the published split has, in parallel, with the ``sizes.json`` that lets
    ``open_clip`` size an epoch by itself. ``export.json`` records what the shards were cut
    from, so that an interrupted export is only ever continued from the same data.

Every row keeps ``row_idx``, its position in the published dataset, ``order``, its position in
the split as the published procedure orders it, and ``unseen`` (a hold-out image whose class
has no training image). The files hold the rows in ``row_idx`` order; :func:`published_order`
gives the other one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import re
import shlex
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from planktonzilla.paper.constants import (
    DATASET_REPO_ID,
    DATASET_REVISION,
    IN_DOMAIN_SPLITS,
    RANKS,
    SPLIT_HOLDOUT,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
)
from planktonzilla.paper.files import is_hidden, parquet_footer, read_json, write_whole
from planktonzilla.paper.metadata import (
    DEFAULT_ROOT,
    IMAGE_COLUMN,
    OUTPUT_ERRNOS,
    ROW_INDEX,
    _list_shards,
    _with_retries,
    with_lineage,
)
from planktonzilla.paper.splits import LABELS_FILE, MANIFEST_FILE, SPLITS_FILE, SplitManifest, load_manifest, save_manifest
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

DEFAULT_DATA_DIR = DEFAULT_ROOT / "experiment"
DEFAULT_CLIP_DIR = DEFAULT_ROOT / "clip"

MATERIALIZED_SPLITS = (*IN_DOMAIN_SPLITS, SPLIT_HOLDOUT)
HOLDOUT_CONFIG = "holdout"
CARD_FILE = "README.md"
SUMMARY_FILE = "materialize.json"
MANIFEST_DIR = "manifest"
PROGRESS_DIR = ".progress"
EXPORT_FILE = "export.json"
SIZES_FILE = "sizes.json"
# Where the card of a directory points `datasets` while its copy is not finished: at no file.
UNFINISHED_PATTERN = "not-finished/*.parquet"

# Read from a shard beside the images, and compared with the manifest before a row is written.
CHECKED_COLUMNS = ("dataset", "plankton", *RANKS)
# What a row group of a published shard is read by: the rows that hold this many bytes of images
# at the average of the row group. Its footer records the bytes of all its images, not of each,
# and images are not of one size: by the page indexes of the 260 row groups of the pinned
# revision that hold images of the paper's splits, a batch holds up to 31 MiB (89 MiB were it
# the rows of 8 MiB). A batch is therefore small, its bytes are counted, and the copy of the
# paper's splits reads 36,000 of them: nothing that takes long is done batch by batch.
BATCH_BYTES = 2**20
# The bytes of images, as Arrow holds the batches, that are read before what is kept of them is
# written: the rows a split keeps of them are one row group of its file.
ROW_GROUP_BYTES = 64 * 2**20
# What pyarrow asks the file of a shard for at a time: from the Hub, one range request.
READ_BYTES = 64 * 2**20
# What the file of a remote file system fetches beyond each request. The columns that are checked
# follow the images of their row group in a shard, within this distance in 934 of the 945 row
# groups of the pinned revision: they come in one request, not one each.
READ_AHEAD_BYTES = 2**20
# The rows the writer of a split adds to a page before it looks at the size of the page.
WRITE_BATCH_ROWS = 16
# A path made of these characters only is read as itself by a POSIX shell and by Hydra's override grammar.
PLAIN_PATH = re.compile(r"[A-Za-z0-9_./-]+")


def split_features(label_names: list[str]):
    """The schema of a materialised split, as ``datasets.Features``."""
    from datasets import ClassLabel, Features, Image, Value

    return Features(
        {
            IMAGE_COLUMN: Image(),
            "label": ClassLabel(names=list(label_names)),
            "dataset": Value("string"),
            ROW_INDEX: Value("int64"),
            "order": Value("int64"),
            "unseen": Value("bool"),
        }
    )


def _card(manifest: SplitManifest, summary: dict, files: dict[str, list[list]]) -> str:
    """The dataset card of a directory whose copy is finished.

    Its YAML is what ``datasets.load_dataset`` goes by. ``configs`` says where the splits are.
    ``dataset_info`` gives each split its number of images, which the library checks when it
    prepares its copy of the files, and a description that holds the fingerprint of the files
    (:func:`_fingerprint`): the prepared copy is looked up by the name of the directory and a
    hash of this YAML, so the YAML must change whenever the files do. Without that, a
    directory completed after a partial copy, or another directory of the same name, is
    given the copy prepared before: other images, and no error.

    Args:
        manifest: The manifest the images were split with.
        summary: The ``materialize.json`` of the directory.
        files: ``[name, rows, bytes]`` of the files of every split that has images.
    """
    configs = {
        "default": [split for split in IN_DOMAIN_SPLITS if split in files],
        HOLDOUT_CONFIG: [split for split in (SPLIT_HOLDOUT,) if split in files],
    }
    configs = {name: splits for name, splits in configs.items() if splits}
    lines = ["---", "configs:"]
    for name, splits in configs.items():
        lines += [f"- config_name: {name}"] + (["  default: true"] if name == "default" else []) + ["  data_files:"]
        for split in splits:
            lines += [f"  - split: {split}", f"    path: {split}/*.parquet"]
    lines += ["dataset_info:"]
    for name, splits in configs.items():
        lines += [
            f"- config_name: {name}",
            f'  description: "Planktonzilla, the splits of the experiments of arXiv:2606.00080. Split manifest '
            f'{summary["manifest_sha256"]}, files {summary["fingerprint"]}."',
            "  splits:",
        ]
        for split in splits:
            lines += [
                f"  - name: {split}",
                # Of the parquet files: the images are stored as they are, so the copy `datasets` prepares is as large.
                f"    num_bytes: {sum(size for _, _, size in files[split])}",
                f"    num_examples: {sum(rows for _, rows, _ in files[split])}",
            ]
    lines += ["---", "", "# Planktonzilla: the splits of the paper's experiments", ""]
    where = summary.get("source", "?") + (f"@{summary['revision']}" if summary.get("revision") else "")
    lines += [
        f"Plankton images of `{where}`, assigned to the splits of section 3.1 of arXiv:2606.00080 by",
        "`pz_paper splits` and copied here by `pz_paper materialize`. The label of an image is its taxonomic",
        f"lineage, ranks joined by a space: {len(manifest.in_domain_label_names)} classes in training, validation and",
        f"test, {len(manifest.label_names)} with those only the hold-out split has (`{MANIFEST_DIR}/{LABELS_FILE}`; the first",
        "block of that list is the label space of the in-domain splits).",
        "",
        "| split | images |",
        "| --- | ---: |",
    ]
    lines += [f"| {split} | {summary['written'].get(split, 0):,} |" for split in files]
    partial = [
        f"{summary['written'][split]:,} of the {summary['expected'][split]:,} images of `{split}`"
        for split in summary["written"]
        if summary["written"][split] != summary["expected"][split]
    ]
    if partial:
        lines += [
            "",
            f"Not every image is here, only {', '.join(partial)}: a copy that was limited",
            "(`pz_paper materialize --max-shards`) or interrupted, for trials only.",
        ]
    lines += [
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        'in_domain = load_dataset("<this directory>")                       # train, validation, test',
        f'holdout = load_dataset("<this directory>", "{HOLDOUT_CONFIG}", split="{SPLIT_HOLDOUT}")',
        "```",
        "",
        "This card is written by `pz_paper materialize` and belongs to the files as they are: `datasets` tells",
        "this directory from another one, or from an earlier state of it, by the YAML above. After any change to",
        "the files, run `pz_paper materialize` again.",
        "",
    ]
    return "\n".join(lines)


def _unfinished_card() -> str:
    """The card of a directory while images are copied into it, and after a copy that was interrupted.

    Without a card ``datasets.load_dataset`` takes the sub-directories ``train``, ``validation``
    and ``test`` for the splits and reads whatever they hold: a training run started after an
    interrupted copy would use a part of the images and say nothing. This card names one
    configuration whose files do not exist, so the library fails at once, whatever the mode.
    """
    lines = [
        "---",
        "configs:",
        "- config_name: default",
        "  default: true",
        "  data_files:",
        f"  - split: {SPLIT_TRAIN}",
        f"    path: {UNFINISHED_PATTERN}",
        "---",
        "",
        "# Planktonzilla: a copy of the experiments' splits that is not finished",
        "",
        "`pz_paper materialize` is copying images into this directory, or was interrupted while it did. Run it",
        "again: it continues where it stopped, and replaces this card once every image is there. Until then the",
        "card points `datasets` at no file, so that nothing is trained or evaluated on a part of the splits.",
        "",
    ]
    return "\n".join(lines)


def _paths(out_dir: Path, split: str) -> list[Path]:
    """The files of one split that ``datasets`` reads, in its order (by name)."""
    return sorted(path for path in (out_dir / split).glob("*.parquet") if not is_hidden(path))


def _files(out_dir: Path, split: str) -> list[list]:
    """``[name, rows, bytes]`` of the files of one split, in the order ``datasets`` reads them."""
    return [[path.name, parquet_footer(path).num_rows, path.stat().st_size] for path in _paths(out_dir, split)]


def _fingerprint(manifest_sha256: str | None, files: dict[str, list[list]]) -> str:
    """A digest of what a directory holds: the manifest of its images and the files of every split.

    sha256 of the JSON, keys sorted, of ``{"manifest_sha256": ..., "files": {split: [[name,
    rows, bytes], ...]}}``. The manifest fixes which image is in which file under which label;
    the names say which shards were copied, and the sizes stand for the bytes of the images,
    which the manifest does not cover.
    """
    content = {"manifest_sha256": manifest_sha256, "files": files}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def _plan(manifest: SplitManifest, shards: list[list], splits: tuple[str, ...]) -> list[dict]:
    """For each published shard: its first row, its rows, and the manifest rows it holds."""
    wanted = manifest.table.filter(pl.col("split").is_in(list(splits))).sort(ROW_INDEX)
    rows = wanted[ROW_INDEX].to_numpy().astype(np.int64)
    plan, first = [], 0
    for index, (name, count) in enumerate(shards):
        low, high = np.searchsorted(rows, [first, first + count])
        plan.append({"index": index, "name": name, "first": first, "rows": int(count), "wanted": wanted[int(low) : int(high)]})
        first += count
    return plan


def _batch_rows(row_group: pq.RowGroupMetaData) -> int:
    """How many rows of a published row group are read at a time: those that hold ``BATCH_BYTES`` of images.

    By the footer, which records the bytes of the image column of the row group and not of each
    image: a batch holds its share of them, which is ``BATCH_BYTES`` only when the images of the
    row group are of one size. At least one row.
    """
    stored = sum(
        row_group.column(index).total_uncompressed_size
        for index in range(row_group.num_columns)
        if row_group.column(index).path_in_schema.split(".")[0] == IMAGE_COLUMN
    )
    return max(1, min(row_group.num_rows, row_group.num_rows * BATCH_BYTES // max(1, stored)))


def _writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    """The writer of one file of a split: pyarrow's, with pages that hold few images and no dictionary of them.

    Left to its defaults it looks at the size of a page every 1,024 values, and it first tries a
    dictionary of them. A row group of fewer large images is then one page, or one dictionary,
    which the writer holds while it fills it and once more while it compresses it: writing 64 MiB
    of images of 90 KB took 203 MiB beyond them without the dictionary and 227 MiB with it,
    against 24 MiB when the size of a page is looked at every ``WRITE_BATCH_ROWS`` rows (55 MiB
    for images of 1 MiB). The codec is pyarrow's own, as it was.
    """
    others = [name for name in schema.names if name != IMAGE_COLUMN]
    return pq.ParquetWriter(path, schema, use_dictionary=others, write_batch_size=WRITE_BATCH_ROWS)


def _check_rows(found: pa.Table, expected: pl.DataFrame, label_names: np.ndarray, shard: str) -> None:
    """Fail unless the rows read are the rows the manifest describes: plankton, same source, same lineage.

    The manifest addresses an image by its position. A shard of another revision under the same
    name and with as many rows would give that position to another image, or to the same image
    with another label, so the source, the plankton flag and the ranks of every row that is
    copied are read with it and compared: no image is written under a class its own row does
    not state. The lineage is computed as the manifest's was
    (:func:`~planktonzilla.paper.metadata.with_lineage`).
    """
    frame = pl.from_arrow(found).with_columns(pl.col(list(RANKS)).cast(pl.String))
    if frame["dataset"].to_list() != expected["dataset"].to_list():
        raise ValueError(
            f"Rows of the shard {shard} do not belong to the source the manifest gives them: "
            "the manifest was computed from another revision of the dataset."
        )
    if not frame["plankton"].fill_null(False).all():
        raise ValueError(
            f"Rows of the shard {shard} are not flagged as plankton, and the manifest holds plankton images only: "
            "the manifest was computed from another revision of the dataset."
        )
    if with_lineage(frame)["lineage"].to_list() != label_names[expected["label"].to_numpy()].tolist():
        raise ValueError(
            f"Rows of the shard {shard} do not have the lineage the manifest gives them: "
            "the manifest was computed from another revision of the dataset."
        )


def _copy_rows(
    filesystem,
    path: str,
    shard: dict,
    out_dir: Path,
    splits: tuple[str, ...],
    schemas: dict[str, pa.Schema],
    label_names: list[str],
) -> dict[str, int]:
    """Write the wanted rows of one published shard, one file per split; return rows per split.

    A row group that holds wanted rows is read in batches (:func:`_batch_rows`), never whole:
    the images of one take up to 1.55 GiB in the published shards. The rows wanted of a batch
    are kept. Before the batch that would take the bytes read since the last time over
    ``ROW_GROUP_BYTES``, and at the end of the row group, what is kept is checked against the
    manifest and written, the rows of a split as one row group of its file. Where a file is
    cut therefore depends on the shard alone, not on the splits that are copied with its own.

    Batches are small and many, so nothing is done batch by batch but to take the rows that
    are wanted. Their rows are counted, not assumed: pyarrow is asked for a number of rows and
    may give fewer.
    """
    wanted: pl.DataFrame = shard["wanted"].filter(pl.col("split").is_in(list(splits)))
    written = dict.fromkeys(splits, 0)
    if wanted.is_empty():
        return written

    # Signed: the row index polars gives is unsigned, and positions are differences of it.
    rows = wanted[ROW_INDEX].to_numpy().astype(np.int64) - shard["first"]
    split_of = wanted["split"].to_numpy()
    names = np.asarray(label_names, dtype=object)
    writers: dict[str, pq.ParquetWriter] = {}
    partial = {split: out_dir / split / f"part-{shard['index']:05d}.parquet.part" for split in splits}
    # What is kept of the batches read since a row group was last written: the images of the
    # wanted rows, split by split, and their columns that are checked.
    images: dict[str, list[pa.Array]] = {}
    checked: list[pa.RecordBatch] = []

    def keep(batch: pa.RecordBatch, positions: np.ndarray, split_of_each: np.ndarray) -> None:
        """Keep the wanted rows of one batch: the columns that are checked, and the images of each split."""
        checked.append(batch.select(list(CHECKED_COLUMNS)).take(pa.array(positions)))
        column = batch.column(IMAGE_COLUMN)
        for split in splits:
            # Straight from the batch, split by split: a copy of all the rows that are kept
            # first would hold their images twice.
            mine = positions[split_of_each == split]
            if len(mine):
                images.setdefault(split, []).append(column.take(pa.array(mine)))

    def write(done: int, upto: int) -> int:
        """Check the rows ``done`` to ``upto`` of ``wanted``, which are those kept, and write them; return ``upto``.

        The rows of a split are one row group of its file. None is written before all were
        compared with the manifest.
        """
        if upto > done:
            expected = wanted[done:upto]
            _check_rows(pa.Table.from_batches(checked), expected, names, shard["name"])
            checked.clear()
            for (split,), part in expected.partition_by("split", as_dict=True).items():
                schema = schemas[split]
                if split not in writers:
                    partial[split].parent.mkdir(parents=True, exist_ok=True)
                    writers[split] = _writer(partial[split], schema)
                table = pa.Table.from_arrays(
                    [
                        pa.chunked_array(images.pop(split)).cast(schema.field(IMAGE_COLUMN).type),
                        pa.array(part["label"].to_numpy(), type=pa.int64()),
                        pa.array(part["dataset"].to_list(), type=pa.string()),
                        pa.array(part[ROW_INDEX].to_numpy(), type=pa.int64()),
                        pa.array(part["order"].to_numpy(), type=pa.int64()),
                        pa.array(part["unseen"].to_list(), type=pa.bool_()),
                    ],
                    schema=schema,
                )
                writers[split].write_table(table)
                written[split] += table.num_rows
        return upto

    try:
        # The file of a remote file system fetches what it is asked for and READ_AHEAD_BYTES more;
        # a local file takes no such option and ignores it.
        with filesystem.open(path, "rb", cache_type="readahead", block_size=READ_AHEAD_BYTES) as handle:
            # Through a buffer, a column is read READ_BYTES at a time. Without one pyarrow reads
            # the images of a row group in one piece before it cuts the first batch, and so it
            # does when it is left to fetch the columns ahead (pre_buffer, its default).
            parquet = pq.ParquetFile(handle, buffer_size=READ_BYTES, pre_buffer=False)
            if parquet.metadata.num_rows != shard["rows"]:
                raise ValueError(
                    f"The shard {shard['name']} has {parquet.metadata.num_rows:,} rows; the metadata copy the manifest "
                    f"was computed from recorded {shard['rows']:,}. They are not the same revision of the dataset."
                )
            absent = [name for name in (IMAGE_COLUMN, *CHECKED_COLUMNS) if name not in parquet.schema_arrow.names]
            if absent:
                raise ValueError(
                    f"The shard {shard['name']} has no column {absent}: "
                    "it is not a shard of the dataset the manifest was computed from."
                )
            # The rows of the shard before this row group, and the rows of `wanted` that are written.
            start = done = 0
            for group in range(parquet.num_row_groups):
                footer = parquet.metadata.row_group(group)
                begin, end = np.searchsorted(rows, [start, start + footer.num_rows])
                if end > begin:
                    seen = gathered = 0
                    # One column after the other, on this thread: the order of the requests is
                    # then the same on every run, and the read-ahead serves the small columns.
                    # On pyarrow's threads the copy of a shard held 0.11 to 0.14 GiB more at its
                    # peak and was no faster.
                    for batch in parquet.iter_batches(
                        batch_size=_batch_rows(footer),
                        row_groups=[group],
                        columns=[IMAGE_COLUMN, *CHECKED_COLUMNS],
                        use_threads=False,
                    ):
                        # Every batch counts, with or without rows that are wanted: the cuts
                        # must not move with the splits that are copied.
                        size = batch.column(IMAGE_COLUMN).nbytes
                        first = start + seen
                        low, high = np.searchsorted(rows, [first, first + batch.num_rows])
                        if gathered and gathered + size > ROW_GROUP_BYTES:
                            done = write(done, int(low))
                            gathered = 0
                        gathered += size
                        if high > low:
                            keep(batch, rows[low:high] - first, split_of[low:high])
                        seen += batch.num_rows
                    if seen != footer.num_rows:
                        raise ValueError(
                            f"Row group {group} of the shard {shard['name']} gave {seen:,} rows; "
                            f"its footer records {footer.num_rows:,}: the shard is damaged."
                        )
                    done = write(done, int(end))
                start += footer.num_rows
        # Inside the block: closing a file writes its footer, which a full disk refuses like any other write.
        for writer in writers.values():
            writer.close()
        # Only now do the files take their final names: an interrupted shard leaves none of them.
        for split in writers:
            os.replace(partial[split], partial[split].with_suffix(""))
    except BaseException:
        # What was written of this shard is of no use to the next attempt, which starts again.
        for split in splits:
            # On a disk that is full a writer cannot write its footer either and raises again, and one
            # that could not be opened leaves an empty file that `writers` does not hold: every file goes.
            if split in writers:
                with contextlib.suppress(Exception):
                    writers[split].close()
            # Under its final name too: the rename of the file of another split may be what failed.
            for file in (partial[split], partial[split].with_suffix("")):
                file.unlink(missing_ok=True)
        raise
    return written


def materialize(
    manifest_dir: str | os.PathLike,
    out_dir: str | os.PathLike = DEFAULT_DATA_DIR,
    *,
    source: str | None = None,
    revision: str | None = None,
    splits: tuple[str, ...] | list[str] = MATERIALIZED_SPLITS,
    workers: int = 4,
    retries: int = 5,
    retry_wait: float = 5.0,
    max_shards: int | None = None,
) -> Path:
    """Copy the images of a split manifest into a directory ``datasets.load_dataset`` reads.

    Args:
        manifest_dir: A manifest written by ``pz_paper splits``.
        out_dir: Where to write.
        source: Where the images are: a Hub dataset repo id, or a local directory holding the
            dataset's parquet shards (e.g. a download of the repo, which is the fastest).
            ``None`` -> the source the manifest was computed from.
        revision: Commit of the Hub repo. ``None`` -> the manifest's.
        splits: The splits to copy, among ``train``, ``validation``, ``test`` and ``holdout``.
            A later call can add the others.
        workers: Shards read at a time. What each holds does not grow with the row group it
            is in: what pyarrow reads of it at once (``READ_BYTES``), a batch of its rows
            (``BATCH_BYTES`` at the average of the row group) and the rows kept since the
            last row group was written (``ROW_GROUP_BYTES`` of images at most, or one batch).
            The published shards have five row groups of at most 18,488 rows: 62 MiB of
            images at the median, 525 MiB at the 99th percentile and 1.55 GiB (1,664,228,157
            bytes) for the largest, row group 1 of shard 93. Measured on shards built with
            the row groups and the page sizes of two published ones, every image kept: with
            one worker, 0.55 GiB at the peak for shard 93 and 0.64 GiB for shard 91, whose
            images are among the most unequal, from local files, and 0.67 and 0.76 GiB
            through the buffered file of a remote file system, as from the Hub; 0.2 GiB of
            it is there before the first image is read. With four workers on four such
            shards: 1.3 to 1.7 GiB from local files and 1.6 to 2.0 GiB through the remote
            file, the most on four like shard 91. Those runs had the manifest of their own
            shards. The manifest of the paper's splits, 3.7 million rows, takes 0.7 GiB more
            to load and verify, before the first image is read: from the Hub, one worker
            peaked at 1.0 to 1.2 GiB on published shards 0, 83 and 93, and four workers at
            1.9 GiB on shards 83, 91, 93 and 182 read together.
        retries: Attempts per shard before giving up.
        retry_wait: Seconds before the second attempt; each later one waits that much longer.
        max_shards: Read only the first shards of the dataset (smoke tests). The result is
            then a part of each split and is marked as such.

    Returns:
        ``out_dir``.

    While images are copied, and after a copy that was interrupted, the directory has no
    ``materialize.json`` and its card points ``datasets`` at no file: it cannot be loaded.
    Both are written once the last shard is copied, the card with the number of images of
    every split and a fingerprint of the files (see :func:`_card` for why).

    A file holds the rows of one published shard. Its row groups end where those of the
    shard do, and earlier whenever the images read since the last one ended would take more
    than ``ROW_GROUP_BYTES``: where depends on the shard alone, so the files are the same
    whatever the splits, the workers and the calls that filled the directory. ``datasets``
    reads a row group whole when it prepares its copy of the files: on the splits of the
    first of those shards, :func:`load_split` took 0.57 GiB (training, 0.9 GB of images) and
    0.79 GiB (hold-out, 1.5 GB) the first time and 0.2 GiB afterwards, against 1.7 and
    3.3 GiB the first time when a row group of the shard is written as one.

    From the Hub the file of a shard is asked for its footer, then for ranges of
    ``READ_BYTES``: one request for a row group whose columns fit one, otherwise one per
    ``READ_BYTES`` of its images and one for the other columns (26 for the largest row
    group, 0.2 % more bytes than its columns hold; measured through a stand-in for the
    remote file). By the footers of the pinned revision that is about 920 requests for the
    260 row groups, in 75 shards, that hold images of the paper's splits.

    A row group may hold more images than an Arrow binary array does (2,147,483,647 bytes):
    one of 2.3 GiB was copied in 0.52 GiB on a shard built for it (0.65 GiB through the
    remote file). The limit of the array applies to a batch, and the footer does not tell
    what a batch will hold: pyarrow fails with its own error, which is not tried again and
    leaves no file, should the rows of one batch hold 2,048 times their share of such a row
    group. The pinned revision has no row group above the limit.
    """
    manifest = load_manifest(manifest_dir)
    splits = (splits,) if isinstance(splits, str) else splits
    unknown = sorted(set(splits) - set(MATERIALIZED_SPLITS))
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}; expected some of {MATERIALIZED_SPLITS}.")
    splits = tuple(split for split in MATERIALIZED_SPLITS if split in splits)
    if max_shards is not None and max_shards < 1:
        raise ValueError(f"max_shards is {max_shards}: it is a number of shards to read, at least one.")

    source = source or manifest.summary.get("source") or DATASET_REPO_ID
    is_local = os.path.isdir(source)
    if revision is None and not is_local:
        revision = manifest.summary.get("revision") or DATASET_REVISION
    filesystem, paths = _list_shards(source, None if is_local else revision)

    # The manifest counts rows over the shards of its metadata copy, in the order of their
    # names; the images must come from the same shards in the same order.
    shards = _manifest_shards(manifest, paths)
    out_dir = Path(out_dir)
    progress_dir = out_dir / PROGRESS_DIR
    progress_dir.mkdir(parents=True, exist_ok=True)
    _same_manifest(manifest, out_dir)
    # What a run that was killed left of the shards it was reading; they are read again.
    for split in splits:
        for stale in (out_dir / split).glob("part-*.parquet.part"):
            stale.unlink()

    # Training, validation and test carry the in-domain label space (the classifier's outputs);
    # the hold-out split carries every class, the in-domain ones first.
    in_domain_schema = split_features(manifest.in_domain_label_names).arrow_schema
    schemas = {split: in_domain_schema for split in IN_DOMAIN_SPLITS} | {
        SPLIT_HOLDOUT: split_features(manifest.label_names).arrow_schema
    }
    plan = _plan(manifest, shards, splits)
    if max_shards is not None:
        plan = plan[:max_shards]

    def done_splits(shard: dict) -> dict[str, int]:
        return read_json(progress_dir / f"part-{shard['index']:05d}.json", missing_ok=True) or {}

    if any(split not in done_splits(shard) for shard in plan for split in splits):
        # From here to the last shard the directory holds a part of what it is about to hold,
        # and what was said of it no longer applies: the summary goes, and the card says that
        # the copy is not finished in the one way `datasets` cannot overlook.
        (out_dir / SUMMARY_FILE).unlink(missing_ok=True)
        write_whole(out_dir / CARD_FILE, _unfinished_card())

    def run(shard: dict, path: str) -> dict[str, int]:
        finished = done_splits(shard)
        todo = tuple(split for split in splits if split not in finished)
        if todo:
            try:
                finished |= _with_retries(
                    lambda: _copy_rows(filesystem, path, shard, out_dir, todo, schemas, manifest.label_names),
                    shard["name"],
                    retries,
                    retry_wait,
                )
            except OSError as error:
                if error.errno not in OUTPUT_ERRNOS:
                    raise
                # Raised by the first write that failed, without another attempt: it says what
                # failed and not where, and the shard it names would send the reader to the source.
                raise OSError(
                    error.errno,
                    f"The images of the shard {shard['name']} could not be written to {out_dir} ({error.strerror or error}). "
                    "What was copied before is kept: free some space, or lift the limit, and run this again.",
                ) from error
            # In one order whatever the order the splits were asked in: the directory is then
            # the same, file for file, however many calls it took to fill it.
            finished = {split: finished[split] for split in MATERIALIZED_SPLITS if split in finished}
            write_whole(progress_dir / f"part-{shard['index']:05d}.json", json.dumps(finished))
        return {split: finished[split] for split in splits}

    logger.info(
        f"Copying {', '.join(splits)} from {len(plan)} shards of {source}"
        + (f"@{revision}" if revision and not is_local else "")
        + "."
    )
    written = dict.fromkeys(splits, 0)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run, shard, paths[shard["index"]]) for shard in plan]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                for split, count in future.result().items():
                    written[split] += count
                if done % 10 == 0 or done == len(futures):
                    logger.info(f"  {done}/{len(futures)} shards, {sum(written.values()):,} images")
        except BaseException:
            # The shards being read finish and keep what they wrote; those still queued are
            # dropped, or a manifest that is refused would be refused once per shard.
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    in_manifest = dict(manifest.table.group_by("split").len().iter_rows())
    expected = {split: in_manifest.get(split, 0) for split in splits}
    whole = max_shards is None or max_shards >= len(shards)
    if whole and written != expected:
        raise RuntimeError(f"Wrote {written}, the manifest has {expected}: the copy in {out_dir} is not complete.")

    # The summary records what the directory holds, counted in the files themselves, for the
    # splits of this run and of the runs before it (the splits their markers name): a run
    # limited by max_shards after a full one must not replace the full counts by its own.
    copied_before = {split for marker in progress_dir.glob("part-*.json") for split in read_json(marker)}
    recorded = [split for split in MATERIALIZED_SPLITS if split in splits or split in copied_before]
    files = {split: _files(out_dir, split) for split in recorded}
    on_disk = {split: sum(rows for _, rows, _ in files[split]) for split in recorded}
    if whole and any(on_disk[split] != expected[split] for split in splits):
        raise RuntimeError(
            f"{out_dir} holds { {split: on_disk[split] for split in splits} } rows, the manifest has {expected}: "
            "files were added to the split directories, or removed from them, after they were written. "
            "Copy the images again into an empty directory."
        )
    present = {split: files[split] for split in recorded if on_disk[split]}
    summary = {
        "written": on_disk,
        "expected": {split: in_manifest.get(split, 0) for split in recorded},
        "source": source,
        "revision": None if is_local else revision,
        "manifest_source": manifest.summary.get("source"),
        "manifest_revision": manifest.summary.get("revision"),
        "manifest_sha256": manifest.summary.get("sha256"),
        # Every split present holds all its images (false after a run limited by max_shards).
        "complete": all(on_disk[split] == in_manifest.get(split, 0) for split in recorded),
        "classes": len(manifest.label_names),
        "in_domain_classes": len(manifest.in_domain_label_names),
        # Of the files of every split; the card carries it, and load_split compares the two.
        "fingerprint": _fingerprint(manifest.summary.get("sha256"), present),
    }
    # The card first and the summary last: with the summary there, everything else is. A run
    # limited to shards that hold no image of the splits leaves nothing that could be loaded.
    write_whole(out_dir / CARD_FILE, _card(manifest, summary, present) if present else _unfinished_card())
    write_whole(out_dir / SUMMARY_FILE, json.dumps(summary, indent=2) + "\n")
    logger.info(
        f"{sum(written.values()):,} images written to {out_dir}" + ("" if whole else " (a part of each split: max_shards).")
    )
    if whole:
        # The splits of this run are whole; one that an earlier run started and this one was not
        # asked for may not be, and it would be loaded as it is.
        for split in recorded:
            if on_disk[split] != in_manifest.get(split, 0):
                logger.warning(
                    f"{out_dir} holds {on_disk[split]:,} of the {in_manifest.get(split, 0):,} images of «{split}», from an "
                    f"earlier run that was limited or interrupted. Complete it with `pz_paper materialize --splits {split}`."
                )
    return out_dir


def _manifest_shards(manifest: SplitManifest, paths: list[str]) -> list[list]:
    """``[name, rows]`` of every shard, from the manifest, checked against the shards found."""
    shards = manifest.summary.get("shards")
    if not shards:
        raise ValueError(
            "The manifest does not record the shards it was computed from; create it again with `pz_paper splits`."
        )
    names = [os.path.basename(path) for path in paths]
    recorded = [name for name, _ in shards]
    if set(names) < set(recorded):  # some of them and no other: a download that is not finished, not another revision
        absent = [name for name in recorded if name not in names]
        raise FileNotFoundError(
            f"The image source lacks {len(absent)} of the {len(recorded)} shards the manifest was computed from: "
            + ", ".join(absent[:5])
            + (f" and {len(absent) - 5} more" if len(absent) > 5 else "")
            + ". If it is a download, finish it, then run this again."
        )
    if names != recorded:
        raise ValueError(
            f"The image source has {len(names)} shards ({names[:2]}...), the manifest was computed from "
            f"{len(shards)} ({recorded[:2]}...): not the same revision of the dataset."
        )
    return shards


def _same_manifest(manifest: SplitManifest, out_dir: Path) -> None:
    """Keep a copy of the manifest beside the images; refuse to mix two manifests in one directory."""
    target = out_dir / MANIFEST_DIR
    if all((target / name).exists() for name in (SPLITS_FILE, LABELS_FILE, MANIFEST_FILE)):
        previous = load_manifest(target)
        if not previous.table.equals(manifest.table) or previous.label_names != manifest.label_names:
            raise ValueError(
                f"{out_dir} already holds images copied with another manifest; refusing to mix them. "
                "Choose another directory, or delete that one."
            )
        return
    if any((out_dir / PROGRESS_DIR).glob("part-*.json")):
        raise ValueError(
            f"{out_dir} holds images but not the manifest they were copied with ({MANIFEST_DIR}/), so the copy cannot "
            "be continued. Choose another directory, or delete that one."
        )
    # The manifest that is applied, written under another name and renamed: a run interrupted
    # here leaves no half copy that the next one would take for the manifest of the directory.
    staging = out_dir / f"{MANIFEST_DIR}.part"
    for stale in (staging, target):
        shutil.rmtree(stale, ignore_errors=True)
    save_manifest(manifest, staging)
    os.replace(staging, target)


def read_summary(data_dir: str | os.PathLike) -> dict:
    """The ``materialize.json`` of a materialised directory: what it holds, written once a copy is finished."""
    summary = read_json(Path(data_dir) / SUMMARY_FILE, missing_ok=True)
    if summary is None:
        if (Path(data_dir) / PROGRESS_DIR).is_dir():
            raise FileNotFoundError(
                f"The copy of the splits in {data_dir} is not finished ({SUMMARY_FILE} is written last): "
                "`pz_paper materialize` is running, or was interrupted. Run it again; it continues where it stopped."
            )
        raise FileNotFoundError(
            f"{data_dir} holds no materialised splits ({SUMMARY_FILE}). Create them with `pz_paper materialize`."
        )
    return summary


def data_manifest(data_dir: str | os.PathLike) -> SplitManifest:
    """The manifest a materialised directory was written with."""
    return load_manifest(Path(data_dir) / MANIFEST_DIR)


def _check_card(data_dir: str | os.PathLike, summary: dict) -> None:
    """Fail unless the card of a directory is the one :func:`materialize` wrote for its files."""
    card = Path(data_dir) / CARD_FILE
    fingerprint = summary.get("fingerprint")
    if not fingerprint or not card.exists() or fingerprint not in card.read_text(encoding="utf-8"):
        raise RuntimeError(
            f"The card of {data_dir} ({CARD_FILE}) is not the one written for the files {SUMMARY_FILE} records: an "
            "earlier version of `pz_paper materialize` wrote it, or it was changed. `datasets` finds its prepared copy "
            "of a directory by that card, and could return the images of another one. Run `pz_paper materialize` "
            "again: it writes the card anew and copies no image that is already there."
        )


def _check_files(data_dir: str | os.PathLike, split: str, summary: dict) -> None:
    """Fail unless the files that are read to load ``split`` hold the images ``materialize.json`` records.

    The images are copied on one machine and often read on another. Of a directory that did not
    arrive whole ``datasets`` says that the size of a split is not the one of the card, and not
    which directory, or that some file is not Parquet, and not which. It prepares every split
    of a configuration when it is asked for one, so a file of another split counts as well. Of the
    splits of the default configuration it wants a file each even to load the hold-out.

    Raises:
        ValueError: A file is not whole; it is named.
        RuntimeError: Files are missing, or were added.
    """
    data_dir = Path(data_dir)
    read = (SPLIT_HOLDOUT,) if split == SPLIT_HOLDOUT else IN_DOMAIN_SPLITS
    for name in MATERIALIZED_SPLITS if split == SPLIT_HOLDOUT else read:
        recorded = summary["written"].get(name)
        if not recorded:
            continue  # the card does not name it, so nothing of it is read
        if name not in read and _paths(data_dir, name):
            continue
        files = _files(data_dir, name)
        found = sum(rows for _, rows, _ in files)
        if found != recorded:
            raise RuntimeError(
                f"{data_dir / name} holds {found:,} images in {len(files):,} files, and {SUMMARY_FILE} records "
                f"{recorded:,} for «{name}»"
                + ("" if name == split else f", which `datasets` looks for to load «{split}»")
                + ": files are missing, of a copy of the directory that did not finish, or were added. Copy the "
                "directory again, or the images into an empty one with `pz_paper materialize`."
            )


def load_split(data_dir: str | os.PathLike, split: str):
    """Load one materialised split as a ``datasets.Dataset``, rows in ``row_idx`` order.

    ``datasets`` prepares a copy of the files in its cache the first time, and finds it again
    by the name of the directory and the YAML of its card. The card must therefore be the
    one :func:`materialize` wrote for the files that are there, and the files must hold the
    images ``materialize.json`` records: both are checked here before anything is loaded, and
    the rows loaded are then counted too.

    A split of which a part was copied (``max_shards``, or a copy of it that was interrupted
    before another run finished other splits) is loaded as it is, with a warning.
    """
    from datasets import load_dataset

    if split not in MATERIALIZED_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {MATERIALIZED_SPLITS}.")
    summary = read_summary(data_dir)
    recorded = summary["written"].get(split)
    if not recorded:
        if summary.get("expected", {}).get(split) == 0:
            raise FileNotFoundError(f"The «{split}» split of {data_dir} is empty: the manifest gives it no image.")
        if recorded == 0:
            raise FileNotFoundError(
                f"{data_dir} holds no image of «{split}»: a part of each split was copied (max_shards), and none of "
                "this one was in it. Run `pz_paper materialize` without that limit."
            )
        raise FileNotFoundError(f"{data_dir} has no «{split}» split; add it with `pz_paper materialize --splits {split}`.")
    _check_card(data_dir, summary)
    _check_files(data_dir, split, summary)
    config = HOLDOUT_CONFIG if split == SPLIT_HOLDOUT else "default"
    dataset = load_dataset(str(Path(data_dir).resolve()), config, split=split)
    if len(dataset) != recorded:
        raise RuntimeError(
            f"`datasets` returned {len(dataset):,} images for the «{split}» split of {data_dir}, {SUMMARY_FILE} "
            f"records {recorded:,}: the files were changed after they were written. Run `pz_paper materialize` again."
        )
    expected = summary.get("expected", {}).get(split)
    if expected is not None and recorded != expected:
        # Wanted for a trial (max_shards), and never to be mistaken for the split.
        logger.warning(
            f"{data_dir} holds {recorded:,} of the {expected:,} images of «{split}»: a part of the split, for trials only."
        )
    return dataset


def column_values(dataset, name: str) -> np.ndarray:
    """A whole column of a ``datasets.Dataset`` as an array, read from the Arrow table.

    ``dataset[name]`` decodes a column row by row, which takes minutes for a split of a
    million rows; this takes milliseconds.
    """
    values = dataset.data.column(name).to_numpy()
    indices = getattr(dataset, "_indices", None)
    if indices is not None:
        values = values[indices.column(0).to_numpy()]
    return values


def published_order(dataset):
    """Reorder a materialised split as the published procedure orders it (by ``order``)."""
    order = column_values(dataset, "order")
    if len(np.unique(order)) != len(order):
        raise ValueError("The split has repeated `order` values: it was not written by `pz_paper materialize`.")
    return dataset.select(np.argsort(order, kind="stable"))


def _write_tar_shards(
    data_dir: str, split: str, shard_indices: list[int], shard_size: int, jpeg_quality: int, out_dir: str
) -> int:
    """Write some shards of a split (one worker's share); return the samples written."""
    from planktonzilla.planktonzilla_dataset.save_planktonzilla_for_clip import write_tar_shard

    dataset = published_order(load_split(data_dir, split))
    class_names = dataset.features["label"].names
    written = 0
    for index in shard_indices:
        start, end = index * shard_size, min((index + 1) * shard_size, len(dataset))
        final = os.path.join(out_dir, f"shard_{index:05d}.tar")
        write_tar_shard(dataset, class_names, start, end, final + ".part", jpeg_quality=jpeg_quality, progress=False)
        os.replace(final + ".part", final)
        written += end - start
    return written


def shard_pattern(directory: str | os.PathLike, shards: int) -> str:
    """The brace pattern ``open_clip`` takes for the shards of a split directory.

    ``open_clip`` cuts what it is given at every ``::`` and expands each piece with
    ``braceexpand``, where a backslash makes the next character literal. A brace or a backslash
    in the path of the directory is therefore written with a backslash before it, or the
    pattern would name other files; nothing protects ``::``, and such a directory is refused.
    """
    directory = str(Path(directory))
    if "::" in directory:
        raise ValueError(
            f"open_clip reads «::» in a shard pattern as the border between two patterns, so no pattern can name "
            f"shards under {directory}. Choose a directory without «::» in its path."
        )
    return re.sub(r"([\\{}])", r"\\\1", directory) + "/shard_{" + f"{0:05d}..{shards - 1:05d}" + "}.tar"


def export_clip_shards(
    data_dir: str | os.PathLike = DEFAULT_DATA_DIR,
    out_dir: str | os.PathLike = DEFAULT_CLIP_DIR,
    *,
    splits: tuple[str, ...] | list[str] = (SPLIT_TRAIN, SPLIT_VALIDATION),
    shard_size: int = 1_000,
    jpeg_quality: int = 95,
    workers: int = 1,
) -> dict:
    """Write the WebDataset shards CLIP is trained and validated on.

    Same files as ``save_planktonzilla_for_clip.py`` writes for the same split, shard for
    shard (it is that script's shard writer); the paper's runs used its defaults, 1,000 images
    a shard and JPEG quality 95. Shards already written are kept, so an interrupted export
    continues; shards of another export (other images, or a number of them ``export.json``
    does not record) are refused rather than mixed with new ones.

    Args:
        data_dir: A directory written by :func:`materialize`.
        out_dir: Where to write; one sub-directory per split.
        splits: The splits to export.
        shard_size: Images per shard.
        jpeg_quality: Quality of the re-encoded JPEG.
        workers: Processes writing shards.

    Returns:
        Per split: ``samples``, ``shards``, the ``pattern`` to give ``open_clip``, the
        settings, the digest of the manifest the images were split with and ``complete``.
        Also written as ``export.json``; each split directory gets a ``sizes.json`` once all
        its shards are written.
    """
    summary = read_summary(data_dir)
    splits = (splits,) if isinstance(splits, str) else splits
    out_dir = Path(out_dir)
    report: dict[str, dict] = read_json(out_dir / EXPORT_FILE, missing_ok=True) or {}
    previous = {(entry["shard_size"], entry["jpeg_quality"]) for entry in report.values()}
    if previous - {(shard_size, jpeg_quality)}:
        raise ValueError(f"{out_dir} holds shards written with other settings {sorted(previous)}; choose another directory.")

    def record(split: str, entry: dict) -> None:
        report[split] = entry
        out_dir.mkdir(parents=True, exist_ok=True)
        write_whole(out_dir / EXPORT_FILE, json.dumps(report, indent=2) + "\n")

    for split in splits:
        samples = int(summary["written"].get(split, 0))
        if not samples:
            raise FileNotFoundError(f"{data_dir} has no «{split}» split to export.")
        _check_card(data_dir, summary)  # before a shard or a record of this export is written
        expected = summary.get("expected", {}).get(split)
        if expected is not None and samples != expected:
            logger.warning(
                f"{data_dir} holds {samples:,} of the {expected:,} images of «{split}»; the shards will be those of that part."
            )
        split_dir = out_dir / split
        shards = math.ceil(samples / shard_size)
        names = [f"shard_{index:05d}.tar" for index in range(shards)]
        entry = {
            "samples": samples,
            "shards": shards,
            "shard_size": shard_size,
            "jpeg_quality": jpeg_quality,
            "pattern": shard_pattern(split_dir.resolve(), shards),
            # What the shards were cut from. A shard that exists is kept, so the ones already
            # here must come from the same images in the same order.
            "manifest_sha256": summary.get("manifest_sha256"),
            "complete": False,
        }
        found = sorted(path.name for path in split_dir.glob("shard_*.tar"))
        before = report.get(split)
        if found:
            if before is None:
                problem = f"that {EXPORT_FILE} does not record: they cannot be told from those of another export"
            elif before.get("samples") != samples:
                problem = f"of an export of {before.get('samples')} images; this one has {samples}"
            elif before.get("manifest_sha256") != entry["manifest_sha256"]:
                problem = f"that {EXPORT_FILE} does not record as cut from the images of this split manifest"
            else:
                problem = None
            if problem:
                raise ValueError(
                    f"{split_dir} holds {len(found)} shard(s) {problem}. Choose another directory, or delete that one."
                )
        if set(found) - set(names):
            raise ValueError(
                f"{split_dir} holds shards beyond the {shards:,} of this export, e.g. {sorted(set(found) - set(names))[:3]}."
            )
        todo = [index for index, name in enumerate(names) if name not in found]
        if todo:
            _check_files(data_dir, split, summary)
        split_dir.mkdir(parents=True, exist_ok=True)
        # Recorded before the first shard is written: an export that is interrupted is then
        # continued only from the data it was started from.
        record(split, entry)

        logger.info(f"{split}: {samples:,} images in {shards:,} shards, {len(todo):,} to write.")
        if todo:
            count = max(1, min(workers, len(todo)))
            shares = [todo[position::count] for position in range(count)]
            if count == 1:
                _write_tar_shards(str(data_dir), split, shares[0], shard_size, jpeg_quality, str(split_dir))
            else:
                # Loaded once here, so that the workers find the split already prepared instead
                # of all preparing it at once. They are spawned, not forked: each opens the
                # Arrow files itself.
                load_split(data_dir, split)
                with ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = [
                        pool.submit(_write_tar_shards, str(data_dir), split, share, shard_size, jpeg_quality, str(split_dir))
                        for share in shares
                    ]
                    for future in as_completed(futures):
                        future.result()
        # Written last: its presence is what tells pz_train_clip that every shard is there.
        sizes = {name: min(shard_size, samples - index * shard_size) for index, name in enumerate(names)}
        write_whole(split_dir / SIZES_FILE, json.dumps(sizes, indent=0) + "\n")
        record(split, entry | {"complete": True})
    return report


def clip_overrides(clip_dir: str | os.PathLike) -> list[str]:
    """The override that points ``pz_train_clip`` at an export: ``shards_dir=<absolute directory>``.

    The paper presets read ``<shards_dir>/train`` and ``<shards_dir>/validation`` and take the
    shard patterns and the sample counts from what the two hold (``find_shards`` in
    ``planktonzilla/clip_train/hydra_main.py``), so the directory is all a run has to be told,
    and only when the export is not where the presets look by default.

    The override is one word to paste after ``pz_train_clip``, and three readers stand between
    the word and the directory. A POSIX shell splits and expands what is not quoted: the word
    is quoted for it. Hydra takes an unquoted value from a short alphabet only: it refuses
    ``=``, a bracket, a quote or a letter outside ASCII, reads ``,`` as a sweep over two values
    and drops a space at the end. A path with a character outside ``PLAIN_PATH`` is therefore
    written as a double-quoted string, in which a backslash escapes a quote and means itself
    elsewhere. OmegaConf reads ``${`` in a string as an interpolation: a backslash before it
    prevents that.

    Args:
        clip_dir: The directory of an export, the ``out_dir`` of :func:`export_clip_shards`.

    Returns:
        A list of one override.
    """
    directory = str(Path(clip_dir).expanduser().resolve())
    if not PLAIN_PATH.fullmatch(directory):
        # OmegaConf halves the backslashes that precede "${" and takes an odd one of them as the
        # escape; Hydra does the same with those that precede a quote, the closing one included.
        directory = re.sub(r"(\\*)\$\{", lambda found: found.group(1) * 2 + "\\${", directory)
        directory = re.sub(r'(\\*)"', lambda found: found.group(1) * 2 + '\\"', directory)
        trailing = len(directory) - len(directory.rstrip("\\"))
        directory = '"' + directory + "\\" * trailing + '"'
    return [shlex.quote(f"shards_dir={directory}")]
