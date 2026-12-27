"""
(c) Inria

The non-image columns of the published composite, read from one pinned revision.

Everything the paper says *about the dataset* — Table 1, the counts of sections 2.1 and 2.2, the
diversity metrics, the map, the taxonomy tree — and the assignment of every row to a split of
the experiments is a function of the metadata columns alone. The composite embeds its images in
the same parquet shards (91.2 GB for 17.4 M rows), so reading it with ``datasets.load_dataset``
means downloading all of them to count labels. :func:`fetch_metadata` reads every column
*except* ``image`` with parquet column projection instead, and keeps the result as one small
local parquet file per shard (136 MB in all); every other function of this package reads that
copy, offline.

The copy keeps the shards' names and row order, so a row is identified by its position
(``row_idx``): the index it has in ``datasets.load_dataset(repo, revision=..., split="train")``,
which reads the shards in the order of their names. That is what lets a split computed here be
applied to the images later (:mod:`planktonzilla.paper.experiment_data`, which checks the
alignment row by row before it uses it).
"""

from __future__ import annotations

import errno
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from planktonzilla.paper.constants import DATASET_REPO_ID, DATASET_REVISION, RANKS
from planktonzilla.paper.files import is_hidden, parquet_footer, read_json, whole_file, write_whole
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

IMAGE_COLUMN = "image"
INFO_FILE = "source.json"
# Written before the first shard is read and removed when source.json is: what a copy that was
# interrupted is a copy of.
CLAIM_FILE = "unfinished.json"
ROW_INDEX = "row_idx"

# One row of :func:`class_counts` per distinct combination of these columns.
CLASS_KEYS = ("dataset", "original_label", *RANKS, "proposed_label", "plankton", "root_class", "qualifier")

# Where the copy goes when no directory is given, relative to the working directory.
DEFAULT_ROOT = Path("data") / "paper"

# class_counts() of the pinned revision, shipped with the package (see bundled_class_counts).
BUNDLED_CLASS_COUNTS = Path(__file__).parent / "data" / f"class_counts_{DATASET_REVISION[:8]}.parquet"


@dataclass(frozen=True)
class MetadataInfo:
    """Provenance of a local metadata copy, stored beside it as ``source.json``.

    Attributes:
        source: The Hub repo id, or the absolute path of the local directory, the shards were
            read from.
        revision: The commit read (``None`` for a local directory).
        num_rows: Rows in all shards.
        shards: ``[file name, rows]`` per shard, in reading order.
        columns: The columns kept, in the order of the shards' schema.
    """

    source: str
    revision: str | None
    num_rows: int
    shards: list[list] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """One line naming the data a result was computed from, for logs and output files."""
        where = f"{self.source}@{self.revision}" if self.revision else self.source
        return f"{where} ({self.num_rows:,} rows in {len(self.shards)} shards)"


def short_revision(revision: str) -> str:
    """A commit by its first twelve digits; a branch, a tag or a reference (``refs/pr/1``) whole."""
    return revision[:12] if re.fullmatch(r"[0-9a-f]{12,40}", revision) else revision


def default_metadata_dir(source: str = DATASET_REPO_ID, revision: str | None = DATASET_REVISION) -> Path:
    """Directory a copy of ``source`` at ``revision`` is kept in by default.

    The revision is part of the name, so copies of two revisions never mix and a rerun with
    another pin does not silently reuse the wrong one. The name is one directory, right under
    the one that holds the copies, which is where the commands look for them: a slash of the
    source or of the revision is written ``__``, and a directory given as ``.`` or by a path
    that starts with ``..`` is named by its absolute path (under those names the copy would be
    the directory of the copies itself, or lie outside it).
    """
    path = os.path.normpath(source)
    if path in (os.curdir, os.pardir) or path.startswith(os.pardir + os.sep):
        path = os.path.abspath(path)
    name = path.strip("/").replace("/", "__") or "root"
    if revision:
        name += "@" + short_revision(revision).replace("/", "__")
    return DEFAULT_ROOT / "metadata" / name


def _list_shards(source: str, revision: str | None):
    """Return ``(filesystem, [paths])`` of the parquet shards of ``source``, in the order of their names.

    ``source`` is a local directory when one exists under that name, a Hub dataset repo id
    otherwise. The order is the one ``datasets.load_dataset`` reads the published shards in. It
    is taken from the names alone, so that a download spread over several directories is
    numbered as the dataset is.
    """
    if os.path.isdir(source):
        import fsspec

        filesystem = fsspec.filesystem("file")
        # A directory whose name starts with a dot holds no shard either, as `datasets` has it: a tool
        # that synchronises the download keeps there what is not in its place yet.
        top = Path(source)
        found = (path for path in top.rglob("*.parquet") if not any(map(is_hidden, path.relative_to(top).parts)))
        paths = [str(path) for path in found]
    elif os.path.isabs(source):
        # No repo id starts with a separator: this names a directory, and asking the Hub for it
        # would only turn "not there" into a network error.
        raise FileNotFoundError(f"«{source}» is not a directory. Give the directory that holds the dataset's parquet files.")
    else:
        from huggingface_hub import HfFileSystem

        # The token, when one is needed, is the one of the environment or of a saved login;
        # it is never taken as an argument here, so it cannot end up in a log line.
        filesystem = HfFileSystem()
        root = f"datasets/{source}@{revision}" if revision else f"datasets/{source}"
        paths = filesystem.glob(f"{root}/**/*.parquet")
    if not paths:
        raise FileNotFoundError(
            f"No parquet shard found in «{source}»"
            + (f" at revision {revision}" if revision and not os.path.isdir(source) else "")
            + ". Give a Hub dataset repo id or a directory that holds the dataset's parquet files."
        )
    return filesystem, sorted(paths, key=os.path.basename)


# The name `datasets` gives the shards of a split: its position among them and how many there are.
SHARD_NAME = re.compile(r"(?P<split>.+)-(?P<index>\d+)-of-(?P<count>\d+)\.parquet")


def missing_shards(names: list[str]) -> list[str]:
    """The shards that the names of the others count and that are not among them.

    A shard named ``train-00100-of-00189.parquet`` says that there are 189 of them. A directory
    that an interrupted download left holds some, and nothing else says so: every file that is
    there is a whole shard. Names of another form count nothing and none is reported missing.
    A split that has as many shards as its names count is whole, however they are numbered.

    Returns:
        The absent names, sorted; empty when the shards are all there.
    """
    held: dict[tuple[str, str], dict[int, str]] = {}  # of each split and its count: the numbers, and as written
    for name in names:
        found = SHARD_NAME.fullmatch(name)
        if found:
            held.setdefault((found["split"], found["count"]), {})[int(found["index"])] = found["index"]
    absent = []
    for (split, count), numbers in held.items():
        if len(numbers) < int(count):
            digits = min(len(written) for written in numbers.values())
            absent += [
                f"{split}-{number:0{digits}d}-of-{count}.parquet" for number in range(int(count)) if number not in numbers
            ]
    return sorted(absent)


def _copy_shard(filesystem, path: str, destination: Path, retries: int, wait: float) -> tuple[int, list[str]]:
    """Write every column but ``image`` of one shard to ``destination``; return its rows and columns."""
    if destination.exists():
        footer = parquet_footer(destination)
        return footer.num_rows, list(footer.schema.to_arrow_schema().names)

    def read():
        # The ranges asked for and nothing more. Left to its defaults, the file of a remote file
        # system reads 5 MiB ahead of every range (4.2 GB over the published dataset, for
        # columns that take 0.24 GB in its shards). With that turned off pyarrow has to group
        # its reads itself, or it asks for every column chunk separately: pre_buffer makes one
        # range of the neighbouring columns of a row group.
        with filesystem.open(path, "rb", cache_type="none") as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=True)
            columns = [name for name in parquet.schema_arrow.names if name != IMAGE_COLUMN]
            return parquet.read(columns=columns), columns

    table, columns = _with_retries(read, os.path.basename(path), retries, wait)

    with whole_file(destination) as partial:
        pq.write_table(table, partial, compression="zstd")
    return table.num_rows, columns


# What the place that is written to answers when it can take no more: a full disk, a quota that
# is reached, a file larger than allowed, a file system mounted read-only. Reading the source
# again changes none of them.
OUTPUT_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EFBIG, errno.EROFS})


def _worth_retrying(error: BaseException) -> bool:
    """Whether a second attempt at reading a shard may succeed where this one failed.

    A connection that dropped or a server that was busy, yes; a file that is absent or refused,
    or content that is not what was expected, no. Nor a write that the output refused
    (:data:`OUTPUT_ERRNOS`), which reaches this function when what is retried reads and writes.
    The HTTP client of ``huggingface_hub`` (httpx2 in 2.x, httpx before it) raises its own
    classes for a timeout or a broken connection, and they are not ``OSError``: an
    ``except OSError`` alone retries none of the failures a long download actually meets.
    """
    if isinstance(error, (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)):
        return False
    if isinstance(error, OSError) and error.errno in OUTPUT_ERRNOS:
        return False
    status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
        return False
    if isinstance(error, OSError):
        return True
    # Looked up among the modules already loaded: a client that was never imported cannot have
    # raised, and this module must not depend on which one the installed Hub library uses.
    return any(isinstance(error, getattr(sys.modules.get(name), "TransportError", ())) for name in ("httpx2", "httpx"))


def _with_retries(read, name: str, retries: int, wait: float):
    """Call ``read()`` until it succeeds, at most ``retries`` times, waiting longer before each new attempt."""
    attempt = 1
    while True:
        try:
            return read()
        except Exception as error:
            if not _worth_retrying(error):
                raise
            logger.warning(f"Reading {name} failed (attempt {attempt}/{retries}): {error!r}")
            if attempt >= retries:
                raise RuntimeError(f"Could not read the shard {name} after {retries} attempts.") from error
        time.sleep(wait * attempt)
        attempt += 1


def fetch_metadata(
    out_dir: str | os.PathLike | None = None,
    source: str = DATASET_REPO_ID,
    revision: str | None = DATASET_REVISION,
    *,
    workers: int = 8,
    retries: int = 5,
    retry_wait: float = 5.0,
) -> Path:
    """Copy the non-image columns of every shard of ``source`` into ``out_dir``.

    Resumable: a shard already copied is not read again, so a run interrupted by the network
    continues where it stopped. The published composite was copied in 79 s with the default
    eight threads, and in 165 s on the next run: 1,134 range requests, which bring 0.25 GB over
    the network (the columns take 0.24 GB in the shards), and 136 MB on disk. When the Hub
    answers 429, which it did to as many as five requests of a run, the client waits and goes
    on.
    Because shards are kept, a directory holds the copy of one source at one revision: asking
    for another one, also after an interrupted run, is refused.

    Args:
        out_dir: Where to write. ``None`` -> :func:`default_metadata_dir`.
        source: Hub dataset repo id, or a local directory with the dataset's parquet shards
            (recorded by its absolute path).
        revision: Commit of the Hub repo to read. Ignored for a local directory.
        workers: Shards read at a time.
        retries: Attempts per shard before giving up.
        retry_wait: Seconds before the second attempt; each later one waits that much longer.

    Returns:
        ``out_dir``, which now holds one parquet file per shard and ``source.json``.
    """
    is_local = os.path.isdir(source)
    revision = None if is_local else revision
    out_dir = Path(out_dir) if out_dir is not None else default_metadata_dir(source, revision)
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_local:
        # Recorded absolute: the copy, and every manifest computed from it, names where the
        # images are for a command run later from another working directory.
        source = os.path.abspath(source)

    # A shard already in out_dir is kept as it is, so the directory must hold shards of this
    # source and revision only: those of a finished copy (source.json) or of one that was
    # interrupted (its claim).
    finished = read_info(out_dir, missing_ok=True)
    previous = finished or _read_claim(out_dir)
    if previous is not None and not _same_origin(previous, source, revision):
        held = previous.describe() if finished else f"{previous.source}@{previous.revision} (a copy that was interrupted)"
        raise ValueError(
            f"{out_dir} already holds the metadata of {held}; refusing to mix it with "
            f"{source}@{revision}. Choose another directory, or delete that one."
        )

    filesystem, paths = _list_shards(source, revision)
    names = [os.path.basename(path) for path in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"Two shards of «{source}» share a file name; cannot keep them in one directory.")
    absent = missing_shards(names)
    if absent:
        # A row is addressed by its position in the whole dataset: numbered over a part of it,
        # the rows would be others, and so would the splits, without anything looking wrong.
        raise FileNotFoundError(
            f"«{source}»{f' at revision {revision}' if revision else ''} holds {len(names)} of the "
            f"{len(names) + len(absent)} shards its file names count; missing: "
            + ", ".join(absent[:5])
            + (f" and {len(absent) - 5} more" if len(absent) > 5 else "")
            + ". The copy would number the rows of a part of the dataset, and the splits computed from it would be "
            "other splits. "
            + ("Finish the download, then run this again." if is_local else "Name a revision that has them all.")
        )
    write_whole(out_dir / CLAIM_FILE, json.dumps({"source": source, "revision": revision}) + "\n")

    logger.info(f"Reading the metadata of {len(paths)} shards of {source}" + (f"@{revision}" if revision else "") + ".")
    rows: dict[str, int] = {}
    columns: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_copy_shard, filesystem, path, out_dir / name, retries, retry_wait): name
            for path, name in zip(paths, names, strict=True)
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                name = futures[future]
                rows[name], shard_columns = future.result()
                columns = columns or shard_columns
                if shard_columns != columns:
                    raise ValueError(f"The shard {name} has columns {shard_columns}, the others have {columns}.")
                if done % 20 == 0 or done == len(futures):
                    logger.info(f"  {done}/{len(futures)} shards, {sum(rows.values()):,} rows")
        except BaseException:
            # Left alone, the pool reads every shard still queued before the error (or the
            # interruption) gets out of this block.
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    info = MetadataInfo(
        source=source,
        revision=revision,
        num_rows=sum(rows.values()),
        shards=[[name, rows[name]] for name in names],
        columns=columns,
    )
    write_whole(out_dir / INFO_FILE, json.dumps(asdict(info), indent=2) + "\n")
    (out_dir / CLAIM_FILE).unlink(missing_ok=True)
    logger.info(f"Metadata of {info.describe()} is in {out_dir}.")
    return out_dir


def _read_claim(out_dir: Path) -> MetadataInfo | None:
    """What an interrupted :func:`fetch_metadata` was copying into ``out_dir``, if it left a claim."""
    claim = read_json(out_dir / CLAIM_FILE, missing_ok=True)
    return None if claim is None else MetadataInfo(num_rows=0, **claim)


def _same_origin(previous: MetadataInfo, source: str, revision: str | None) -> bool:
    """Whether a copy was read from ``source`` at ``revision``; a local directory is compared by its absolute path."""
    recorded = os.path.abspath(previous.source) if os.path.isdir(previous.source) else previous.source
    return (recorded, previous.revision) == (source, revision)


def read_info(metadata_dir: str | os.PathLike, *, missing_ok: bool = False) -> MetadataInfo | None:
    """Read the ``source.json`` of a metadata copy."""
    path = Path(metadata_dir) / INFO_FILE
    if not path.exists():
        if missing_ok:
            return None
        raise FileNotFoundError(f"{metadata_dir} is not a metadata copy (no {INFO_FILE}). Create one with `pz_paper metadata`.")
    return MetadataInfo(**read_json(path))


def ensure_metadata(
    metadata_dir: str | os.PathLike | None = None,
    source: str = DATASET_REPO_ID,
    revision: str | None = DATASET_REVISION,
    *,
    offline: bool = False,
) -> Path:
    """Return a complete metadata copy, fetching it when it is not there yet.

    Args:
        metadata_dir: The copy to use. ``None`` -> :func:`default_metadata_dir`.
        source: What to fetch when the copy is missing.
        revision: Its revision.
        offline: Fail instead of fetching.
    """
    # A local directory has no revision: named as fetch_metadata names it, or the copy it wrote
    # would be looked for under another name and made a second time.
    revision = None if os.path.isdir(source) else revision
    directory = Path(metadata_dir) if metadata_dir is not None else default_metadata_dir(source, revision)
    if read_info(directory, missing_ok=True) is not None:
        return directory
    if offline:
        raise FileNotFoundError(
            f"No metadata copy in {directory}, and fetching one was turned off. `pz_paper metadata` writes one."
        )
    return fetch_metadata(directory, source, revision)


def scan_metadata(metadata_dir: str | os.PathLike) -> pl.LazyFrame:
    """Lazily read a metadata copy, with each row's position in the dataset as ``row_idx``.

    The shards are read in the order recorded in ``source.json`` and their row counts are checked
    against it, so a copy that lost a shard, or whose shard was replaced by one of another
    length, fails here and not in a statistic: ``row_idx`` counts rows across the shards, and one
    row more or less in a shard would move every later row to another image.
    """
    directory = Path(metadata_dir)
    info = read_info(directory)
    files = [directory / name for name, _ in info.shards]
    missing = [path.name for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{directory} lacks {len(missing)} shard(s), e.g. {missing[:3]}. Fetch it again.")
    # Footers only: 0.05 s for the 189 shards of the published composite.
    changed = [
        f"{path.name} ({found:,} rows, {recorded:,} recorded)"
        for path, (_, recorded) in zip(files, info.shards, strict=True)
        if (found := parquet_footer(path).num_rows) != recorded
    ]
    if changed:
        raise ValueError(
            f"{len(changed)} shard(s) of {directory} do not have the rows {INFO_FILE} records, e.g. {changed[:3]}. "
            "The copy was modified after it was made; fetch it again into an empty directory."
        )
    return pl.scan_parquet(files, row_index_name=ROW_INDEX)


def class_counts(metadata: str | os.PathLike | pl.LazyFrame) -> pl.DataFrame:
    """Count the images of every distinct label of every source.

    One row per distinct combination of :data:`CLASS_KEYS` (source, original label, the seven
    ranks, proposed label and the three flags) with its number of images in ``n``. This is the
    table the statistics, the diversity metrics and the taxonomy tree are computed from: about
    1,500 rows for the 17.4 M images of the published composite.
    """
    frame = scan_metadata(metadata) if not isinstance(metadata, pl.LazyFrame) else metadata
    keys = list(CLASS_KEYS)
    return frame.group_by(keys).agg(pl.len().alias("n")).sort(keys, nulls_last=True).collect()


def bundled_class_counts() -> pl.DataFrame:
    """The table of :func:`class_counts` for the pinned revision, as shipped with the package.

    1,482 rows that stand for the 17,404,047 images of
    ``project-oceania/planktonzilla-17M`` at :data:`DATASET_REVISION`: enough for the dataset
    statistics, the diversity metrics and the taxonomy tree without downloading anything. The
    file's own metadata records the repository, the revision and the number of images.
    """
    return pl.read_parquet(BUNDLED_CLASS_COUNTS)


def with_lineage(frame: pl.DataFrame | pl.LazyFrame, name: str = "lineage"):
    """Add the lineage string: the ranks a row has, Kingdom to Species, joined by one space.

    This is the class of the experiments (``tax_label`` in gen_planktonzilla_only_plankton.py) and
    the text the CLIP models are trained on. A row with no rank at all gets the empty string.
    """
    return frame.with_columns(pl.concat_str([rank_value(rank) for rank in RANKS], separator=" ", ignore_nulls=True).alias(name))


def rank_value(rank: str) -> pl.Expr:
    """The value of one rank column, with an empty or blank string read as "no value".

    The published composite stores a missing rank as null, the taxonomy table as an empty cell;
    both mean the same, and gen_planktonzilla_only_plankton.py skips both when it builds a label.
    A cell of white space only is read as missing too, which that script would keep as a name;
    the published composite has none (no rank value is empty, blank, padded or holds a space, in
    17,404,047 rows at the pinned revision). A value that is kept is kept as stored, unstripped.
    """
    return pl.when(pl.col(rank).str.strip_chars() == "").then(None).otherwise(pl.col(rank)).alias(rank)
