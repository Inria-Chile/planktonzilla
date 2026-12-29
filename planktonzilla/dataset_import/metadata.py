"""
(c) Inria

Per-image metadata, extracted by the importer of each source.

Every :class:`~planktonzilla.dataset_import.dataset_importer.DatasetImporter` is a
:class:`MetadataExtractor`. A source with metadata overrides
:meth:`MetadataExtractor.extract_metadata`, which yields ``(key, record)`` pairs; the
rest of the protocol (caching the table, looking rows up by ``original_path``) is here.

The table is written to ``<data_dir>/metadata/`` while the source's raw files are still
on disk, so it survives ``cleanup_after_processing`` and a run that reuses the
imagefolder does not ask anybody anything again.

A record is a flat dict. The keys in :data:`CONSUMED_KEYS` become columns of the
consolidated dataset; every other key ends up in ``custom_metadata``. A value that the
source does not record is left out (never guessed); a value that does not come from the
source's own record of that image says so in ``custom_metadata`` (for example
``position_source``).

Every record passes through :func:`normalise_record` before it is cached, so that a field
means the same thing, in the same format, whichever source it comes from.
``water_temperature`` is the water's; what an instrument records about its own
temperature is ``instrument_temperature``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# Record keys that the build turns into columns of the consolidated dataset.
CONSUMED_KEYS = frozenset(
    {
        "ObjID",
        "BinID",
        "Depth",
        "Depth_max",
        "Depth_min",
        "Latitude",
        "Longitude",
        "Humidity",
        "water_temperature",
        "Timestamp",
    }
)

# Fields that are finite numbers wherever they are published, and the range each must be in.
NUMERIC_FIELDS = (
    "Latitude",
    "Longitude",
    "Depth",
    "Depth_min",
    "Depth_max",
    "water_temperature",
    "Humidity",
    "instrument_temperature",
)
NUMERIC_RANGES = {
    "Latitude": (-90.0, 90.0),
    "Longitude": (-180.0, 180.0),
    "Depth": (0.0, math.inf),
    "Depth_min": (0.0, math.inf),
    "Depth_max": (0.0, math.inf),
    "water_temperature": (-2.0, 40.0),
    "Humidity": (0.0, 100.0),
    "instrument_temperature": (-50.0, 100.0),
}
# Written where no depth was measured. The negative ones (-999, -9999) are out of range anyway.
DEPTH_PLACEHOLDERS = frozenset({99999.0, 999999.0})
ASSUMED_UTC = "assumed UTC"

# A key of `custom_metadata` that describes values -> the fields it describes.
_DESCRIBES = {
    "position_source": ("Latitude", "Longitude"),
    "depth_source": ("Depth", "Depth_min", "Depth_max"),
    "water_temperature_source": ("water_temperature",),
    "water_temperature_time_offset_s": ("water_temperature",),
    "instrument_temperature_source": ("instrument_temperature",),
    "timestamp_source": ("Timestamp",),
    "timestamp_timezone": ("Timestamp",),
}
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}(:?\d{2})?)?)?")

_WRITE_BATCH = 200_000


class MetadataError(RuntimeError):
    """The metadata of a source could not be obtained."""


@contextmanager
def discard_if_unreadable(path: Path) -> Iterator[None]:
    """Remove the cached download at ``path`` when reading it fails, so that the next run fetches it again.

    Raises:
        MetadataError: When the block raised.
    """
    try:
        yield
    except Exception as e:
        Path(path).unlink(missing_ok=True)
        raise MetadataError(f"{path} cannot be used and was removed, run again to fetch it: {e}") from e


def _not_the_file(path: Path, name: str) -> str | None:
    """Why the download at ``path`` is not the file called ``name``, or None when it may be.

    A service under maintenance answers 200 with a web page, which must not be cached.
    """
    with open(path, "rb") as handle:
        head = handle.read(512).removeprefix(b"\xef\xbb\xbf").lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html")):
        return "the answer is a web page"
    if name.endswith(".zip") and not zipfile.is_zipfile(path):
        return "the answer is not a zip file"
    return None


def finite_number(value) -> float | None:
    """``value`` as a finite float, or None when it is not one."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _normal_timestamp(value) -> tuple[str | None, bool]:
    """``(timestamp, whether UTC was assumed)``; the timestamp is None when ``value`` is not one.

    A date stays a date: no time of day is made up for it.
    """
    if hasattr(value, "isoformat"):
        value = value.isoformat()
    if not isinstance(value, str) or not (match := _TIMESTAMP.fullmatch(value.strip())):
        return None, False
    try:
        if match.group(1) is None:
            return date.fromisoformat(match.group(0)).isoformat(), False
        when = datetime.fromisoformat(match.group(0))
        if when.tzinfo is None:
            return when.replace(tzinfo=UTC).isoformat(), True
        return when.astimezone(UTC).isoformat(), False
    except (ValueError, OverflowError):
        return None, False


def normalise_record(record: dict, dropped: Counter | None = None) -> dict:
    """``record`` as it is published: blank values left out, shared fields in one format and range.

    :data:`NUMERIC_FIELDS` become finite floats within :data:`NUMERIC_RANGES` or are left
    out; a position is kept only as a pair that is not 0/0; a ``Depth_max`` above
    ``Depth_min`` is the only one kept. ``Timestamp`` becomes ``YYYY-MM-DD`` or
    ``YYYY-MM-DDTHH:MM:SS[.ffffff]+00:00``; a time without a zone is taken as UTC and
    ``timestamp_timezone`` says so. A description (``position_source``, ...) of values that
    are all left out goes with them. Every other key is left as it is.

    Args:
        record: The record as an extractor yields it.
        dropped: Counts, by field, the values that were left out although something was written.
    """
    out = {name: value for name, value in record.items() if not _is_blank(value)}

    def drop(name: str) -> None:
        if out.pop(name, None) is not None and dropped is not None:
            dropped[name] += 1

    for name in NUMERIC_FIELDS:
        if name not in out:
            continue
        number = finite_number(out[name])
        low, high = NUMERIC_RANGES[name]
        if number is None or not low <= number <= high or (name.startswith("Depth") and number in DEPTH_PLACEHOLDERS):
            drop(name)
        else:
            out[name] = number

    position = (out.get("Latitude"), out.get("Longitude"))
    if None in position or position == (0.0, 0.0):
        drop("Latitude")
        drop("Longitude")
    if "Depth_min" in out and "Depth_max" in out and out["Depth_min"] > out["Depth_max"]:
        drop("Depth_max")

    if "Timestamp" in out:
        timestamp, assumed = _normal_timestamp(out["Timestamp"])
        if timestamp is None:
            drop("Timestamp")
        else:
            out["Timestamp"] = timestamp
            if assumed:
                out["timestamp_timezone"] = ASSUMED_UTC

    for key, fields in _DESCRIBES.items():
        if any(name in record for name in fields) and not any(name in out for name in fields):
            out.pop(key, None)
    return out


# Counting what the services answered
FETCH_OUTCOMES = ("ok", "not_found", "other_status", "transport_error")


class FetchReport:
    """What the metadata services answered to the requests of one source, counted by outcome.

    One count per request sent: ``ok`` for a 200, ``not_found`` for a 404, ``other_status``
    for any other answer and ``transport_error`` for a request that got none. ``ok`` says
    that the service answered, not that its answer held every field.
    """

    EARLY_WARNING_AFTER = 100

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter = Counter()

    def __reduce__(self) -> tuple:
        # A pickled copy is an empty report: locks do not pickle, and the counts must not
        # change the cache key of a `map` step.
        return (FetchReport, ())

    def observe(self, session: requests.Session) -> "_ObservedSession":
        """Return ``session`` wrapped so that every request it sends is counted here."""
        return _ObservedSession(session, self)

    def record(self, outcome: str, url: str) -> None:
        """Count one request, and warn once when the first ``EARLY_WARNING_AFTER`` brought no 200 at all."""
        with self._lock:
            self._counts[outcome] += 1
            none_answered = sum(self._counts.values()) == self.EARLY_WARNING_AFTER and not self._counts["ok"]
            tally = self._tally() if none_answered else ""
        if none_answered:
            logger.warning(
                f"{urlsplit(url).netloc} has answered none of the first {self.EARLY_WARNING_AFTER} metadata requests of "
                f"this source with a 200 ({tally}). Stop the build if that is not what you expect."
            )

    @property
    def requests(self) -> int:
        """How many requests were sent."""
        with self._lock:
            return sum(self._counts.values())

    @property
    def failures(self) -> int:
        """How many requests were not answered with a 200."""
        with self._lock:
            return sum(self._counts.values()) - self._counts["ok"]

    def as_dict(self) -> dict:
        """Return ``{"requests": n, "ok": ..., "not_found": ..., "other_status": ..., "transport_error": ...}``."""
        with self._lock:
            return {"requests": sum(self._counts.values()), **{outcome: self._counts[outcome] for outcome in FETCH_OUTCOMES}}

    def summary(self) -> str:
        """Return the counts as one line of text."""
        with self._lock:
            return self._tally()

    def _tally(self) -> str:
        counts = ", ".join(f"{self._counts[outcome]:,} {outcome.replace('_', ' ')}" for outcome in FETCH_OUTCOMES)
        return f"{sum(self._counts.values()):,} requests: {counts}"

    def log(self, source: str) -> None:
        """Log the counts for ``source``, as a warning when a request failed."""
        line = f"Metadata requests for «{source}»: {self.summary()}."
        if self.failures:
            logger.warning(line)
        else:
            logger.info(line)


class _ObservedSession:
    """A session whose requests are counted in a :class:`FetchReport` on their way through."""

    def __init__(self, session: requests.Session, report: FetchReport) -> None:
        self._session = session
        self._report = report

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        try:
            response = getattr(self._session, method)(url, **kwargs)
        except Exception:
            self._report.record("transport_error", url)
            raise
        status = response.status_code
        self._report.record("ok" if status == 200 else "not_found" if status == 404 else "other_status", url)
        return response

    def get(self, url: str, **kwargs) -> requests.Response:
        """Send a counted GET."""
        return self._send("get", url, **kwargs)

    def post(self, url: str, **kwargs) -> requests.Response:
        """Send a counted POST."""
        return self._send("post", url, **kwargs)


class MetadataContext:
    """What :meth:`MetadataExtractor.extract_metadata` works with.

    Attributes:
        importer: The importer whose metadata is being extracted.
        cache_dir: ``<data_dir>/metadata_sources/<importer>``, kept between runs; for the
            files and answers that are expensive to obtain again.
        report: The request counts of this source.
        workers: How many requests may be in flight at once.
        refresh: True when cached downloads must be fetched again.
    """

    def __init__(self, importer, *, session: requests.Session | None = None, refresh: bool = False) -> None:
        self.importer = importer
        self.cache_dir = importer.metadata_cache_dir
        self.report = importer.fetch_report
        self.workers = max(1, int(getattr(importer, "metadata_workers", 8) or 1))
        self.show_progress = bool(getattr(importer, "show_progress", False))
        self.refresh = refresh
        self.retries = max(1, int(getattr(importer, "max_download_retries", 5) or 1))
        self.wait = time.sleep
        if session is None:
            session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=self.workers, pool_maxsize=self.workers)
            session.mount("https://", adapter)
            if importer.http_user_agent:
                session.headers["User-Agent"] = importer.http_user_agent
        self.session = self.report.observe(session)

    def request(self, method: str, url: str, *, timeout: float = 120, ok_statuses=(200,), **kwargs) -> requests.Response:
        """Send a request, retrying transport errors, 429 and 5xx with exponential backoff.

        Args:
            method: ``"get"`` or ``"post"``.
            url: The address, sent as written (commas in a query string stay commas).
            timeout: Seconds without data before the attempt is abandoned.
            ok_statuses: The answers to hand back. Add 404 (or 403) to treat "the service
                does not have it" as an answer rather than a failure.

        Raises:
            MetadataError: On any other answer, or when every attempt failed.
        """
        last = ""
        for attempt in range(self.retries):
            try:
                response = getattr(self.session, method)(url, timeout=timeout, **kwargs)
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if response.status_code in ok_statuses:
                    return response
                last = f"HTTP {response.status_code}"
                if response.status_code != 429 and response.status_code < 500:
                    break
            if attempt + 1 < self.retries:
                self.wait(min(60, 2**attempt))
        raise MetadataError(f"{method.upper()} {url[:200]} failed: {last}")

    def download(self, url: str, file_name: str | None = None) -> Path:
        """Fetch ``url`` once into :attr:`cache_dir` and return the file.

        Written to a ``.tmp`` sibling and renamed, so an interrupted download is never
        taken for a complete one. A web page, or a ``.zip`` that is not one, is not kept.

        Raises:
            MetadataError: When the file cannot be fetched.
        """
        path = self.cache_dir / (file_name or urlsplit(url).path.rstrip("/").split("/")[-1])
        if path.exists() and not self.refresh:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        last = ""
        for attempt in range(self.retries):
            try:
                with self.session.get(url, stream=True, timeout=300) as response:
                    if response.status_code != 200:
                        last = f"HTTP {response.status_code}"
                    else:
                        with open(tmp, "wb") as handle:
                            handle.writelines(response.iter_content(chunk_size=1 << 20))
                        wrong = _not_the_file(tmp, path.name)
                        if wrong is None:
                            os.replace(tmp, path)
                            return path
                        last = wrong
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
            if attempt + 1 < self.retries:
                self.wait(min(60, 2**attempt))
        tmp.unlink(missing_ok=True)
        raise MetadataError(f"Could not download {url}: {last}")

    def image_paths(self) -> Iterator[str]:
        """``/<class>/<file>`` of every image in the imagefolder, the dataset's ``original_path``."""
        root = Path(self.importer.imagefolder_dir)
        for directory, _subdirs, files in os.walk(root):
            parent = os.path.basename(directory)
            for name in sorted(files):
                if not name.startswith((".", "_")) and name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
                ):
                    yield f"/{parent}/{name}"

    def extracted_dirs(self):
        """The source's extracted raw files, downloading and extracting them if needed."""
        if self.importer.extracted_dirs is None:
            self.importer._download_and_extract()
        if self.importer.extracted_dirs is None:
            raise MetadataError(f"{type(self.importer).__name__}: the raw files are not available")
        return self.importer.extracted_dirs


class MetadataExtractor:
    """The metadata half of an importer. The defaults are those of a source with none.

    Class attributes:
        metadata_version: Raise it when :meth:`extract_metadata` changes what it yields,
            so that a table cached by the previous code is rebuilt.
        file_name_timestamps: False when the dates that ``timestamps.py`` would read from
            this source's file names are wrong or in another time zone, so that only what
            :meth:`extract_metadata` records is kept.
        metadata_urls: Files outside the source's archives that the extraction downloads,
            listed so that the pre-flight can probe them.
    """

    # 2: records are normalised, and the water's and the instrument's temperature are apart.
    metadata_version: ClassVar[int] = 2
    file_name_timestamps: ClassVar[bool] = True
    metadata_urls: ClassVar[tuple[str, ...]] = ()

    @property
    def has_metadata(self) -> bool:
        """Whether this importer extracts anything."""
        return type(self).extract_metadata is not MetadataExtractor.extract_metadata

    @property
    def fetch_report(self) -> FetchReport:
        """The counts of the metadata requests this importer has sent."""
        report = self.__dict__.get("_fetch_report")
        if report is None:
            report = self.__dict__["_fetch_report"] = FetchReport()
        return report

    def metadata_key(self, original_path: str) -> str:
        """The key of one image: by default its file name without the extension."""
        return original_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    def extract_metadata(self, context: MetadataContext) -> Iterable[tuple[str, dict]]:
        """Yield ``(metadata_key, record)`` for every image the source records something about."""
        return ()

    @property
    def metadata_table_path(self) -> Path:
        """Where the extracted table is kept, outside the directories that cleanup removes."""
        return Path(self.data_dir) / "metadata" / f"{type(self).__name__.lower()}.v{self.metadata_version}.parquet"

    @property
    def metadata_cache_dir(self) -> Path:
        """Where the extraction keeps what it downloaded."""
        return Path(self.data_dir) / "metadata_sources" / type(self).__name__.lower()

    def metadata_table_is_current(self) -> bool:
        """Whether :meth:`ensure_metadata` would reuse what is on disk. True for a source without any."""
        if not self.has_metadata:
            return True
        path = self.metadata_table_path
        return path.exists() and not self._metadata_is_stale(path)

    def metadata_needs_raw_download(self) -> bool:
        """Whether extracting would first have to download files of the source that are not on disk."""
        return False

    def _raw_files_are_gone(self) -> bool:
        """Whether ``raw_dir`` holds no file a download left there."""
        raw = Path(self.raw_dir)
        return not raw.is_dir() or not any(not entry.name.endswith((".incomplete", ".lock")) for entry in raw.iterdir())

    def invalidate_metadata(self, *, downloads: bool = False) -> None:
        """Forget the table, which described an imagefolder that is about to change.

        Args:
            downloads: Also forget what was downloaded for it, so that a fetch which
                fails later cannot be filled from the old files.
        """
        if not self.has_metadata:
            return
        self.metadata_table_path.unlink(missing_ok=True)
        if downloads:
            shutil.rmtree(self.metadata_cache_dir, ignore_errors=True)

    def _metadata_is_stale(self, table: Path) -> bool:
        """Whether an input of the extraction changed since ``table`` was written.

        False unless a source's inputs can change under it. Unlike ``refresh``, a stale
        table is rebuilt from what is cached.
        """
        return False

    def backup_metadata_urls(self) -> tuple[tuple[str, str], ...]:
        """``(url, cached file name)`` of what :meth:`backup_metadata_files` downloads, for the backup's dry run."""
        return ()

    def backup_metadata_files(self, context: MetadataContext, archives: list[Path], staging: Path) -> list:
        """``(file name, path, origin)`` of metadata files ``pz_backup_sources`` should also keep; none by default.

        ``archives`` are the source's files already staged; new ones are written under ``staging``.
        """
        return []

    def ensure_metadata(self, *, refresh: bool = False) -> Path | None:
        """Extract the metadata table, unless it is already on disk. ``None`` for a source without any.

        Raises:
            MetadataError: When the extraction fails or yields nothing.
        """
        if not self.has_metadata:
            return None
        path = self.metadata_table_path
        if not refresh and self.metadata_table_is_current():
            return path

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        schema = pa.schema([("key", pa.string()), ("record", pa.string())])
        context = MetadataContext(self, refresh=refresh)
        logger.info(f"Extracting the metadata of {type(self).__name__}.")

        rows = 0
        dropped: Counter = Counter()
        keys: list[str] = []
        records: list[str] = []
        with pq.ParquetWriter(tmp, schema) as writer:

            def flush():
                writer.write_table(pa.table({"key": keys, "record": records}, schema=schema))
                keys.clear()
                records.clear()

            for key, record in self.extract_metadata(context):
                clean = normalise_record(record, dropped)
                keys.append(str(key))
                records.append(json.dumps(clean, sort_keys=True, ensure_ascii=False, allow_nan=False, default=_plain))
                rows += 1
                if len(keys) >= _WRITE_BATCH:
                    flush()
            flush()

        if not rows:
            tmp.unlink(missing_ok=True)
            raise MetadataError(f"{type(self).__name__}: the metadata extraction yielded no record")
        os.replace(tmp, path)
        logger.info(f"{type(self).__name__}: metadata of {rows:,} images written to {path}.")
        if dropped:
            counts = ", ".join(f"{name}: {count:,}" for name, count in sorted(dropped.items()))
            logger.warning(f"{type(self).__name__}: values left out as unusable, by field: {counts}.")
        if self.fetch_report.requests:
            self.fetch_report.log(type(self).__name__)
        return path

    def metadata_for(self, original_paths: list[str]) -> list[dict]:
        """The record of each path, ``{}`` for one the source records nothing about.

        Raises:
            MetadataError: When the source has metadata and :meth:`ensure_metadata` has not run.
        """
        if not self.has_metadata:
            return [{} for _ in original_paths]
        path = self.metadata_table_path
        if not path.exists():
            raise MetadataError(f"{type(self).__name__}: no metadata table at {path}; ensure_metadata() has not run")

        # One batch of the table in memory at a time: the whole of the largest one is several GB.
        keys = [self.metadata_key(p) for p in original_paths]
        wanted = pa.array(keys, type=pa.string())
        records: dict[str, str] = {}
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=_WRITE_BATCH):
                found = batch.filter(pc.is_in(batch.column("key"), value_set=wanted))
                for key, record in zip(found.column("key").to_pylist(), found.column("record").to_pylist()):
                    records.setdefault(key, record)

        matched = sum(key in records for key in keys)
        logger.info(f"{type(self).__name__}: metadata found for {matched:,} of {len(keys):,} images.")
        return [json.loads(records[key]) if key in records else {} for key in keys]


def _is_blank(value) -> bool:
    """None, empty text or NaN: nothing was recorded."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    return isinstance(value, float) and value != value


def _plain(value):
    """A numpy or date scalar as a JSON value."""
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")
