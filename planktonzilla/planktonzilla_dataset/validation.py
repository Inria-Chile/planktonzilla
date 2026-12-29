"""
(c) Inria

The ``validation_issues`` column: what is wrong with each row's metadata, said and not fixed.

The consolidated dataset holds what the sources recorded, unaltered. Every check of those
values lives here. A row's issues are a JSON list of short messages, each naming the field,
the value and the problem; ``"[]"`` when there is none, never null. A value that cannot go
in a float column leaves that column null and is quoted in its message
(:func:`unparsed_issue`). A time without a stated time zone is not an issue.
"""

import hashlib
import json
import math
from collections import Counter
from datetime import datetime

import numpy as np
import orjson
import pyarrow as pa
from datasets import Dataset, concatenate_datasets
from datasets.table import InMemoryTable

from planktonzilla.dataset_import.metadata import finite_number
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset.timestamps import EARLIEST_PLAUSIBLE, FUTURE_TOLERANCE, extract_path_timestamp
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

COLUMN = constants.VALIDATION_COL
NO_ISSUES = "[]"

# The float columns that are checked.
FLOAT_COLUMNS = ("Latitude", "Longitude", "water_temperature", "Depth_min", "Depth_max")

# Allowed ranges of the columns, and of what custom_metadata holds about a place or an instrument.
RANGES = {
    "Latitude": (-90.0, 90.0),
    "Longitude": (-180.0, 180.0),
    "water_temperature": (-2.0, 40.0),
}
EXTRA_RANGES = {
    "water_temperature": (-2.0, 40.0),  # only there when it could not go in the column
    "instrument_temperature": (-50.0, 100.0),
    "instrument_humidity": (0.0, 100.0),
    "air_relative_humidity": (0.0, 100.0),
    "salinity": (0.0, 42.0),
}

DEPTH_PLACEHOLDERS = frozenset({-999.0, -9999.0, 99999.0, 999999.0})

# Sources whose file names carry no date of capture, or one that is not comparable
# (their importers' ``file_name_timestamps`` is False).
UNDATED_FILE_NAMES = frozenset({"jedioceans", "planktonset1.0", "planktoscope"})

# What is known of how particular sources write "no value".
_ECOTAXA = frozenset({"isiisnet", "zooscan", "flowcamnet", "uvp6net", "zoocamnet", "planktoscope"})
_TARA_PREFIX = "tara_pacific_"
_PLACEHOLDER_TEXTS = frozenset({"none", "na", "n/a", "null", "unknown", "nav", "npr", "nap", "99999", "999999"})
_ZOOSCAN_NUMBERS = (
    "ship",
    "bottomdepth",
    "total_volume",
    "net_duration",
    "ship_speed",
    "nb_jar",
    "max_mesh",
    "zmax",
    "zmin",
)
_PLACEHOLDER_TIMES = {"zooscan": ("00:00:00", "12:00:00"), "zoocamnet": ("00:00:00",)}

# Rows read at a time by add_validation_issues.
_BATCH = 200_000


def _show(value) -> str:
    """``value`` as a message writes it: a float32 column's 19.05 and not 19.049999237060547."""
    if isinstance(value, float):
        value = np.format_float_positional(np.float32(value), trim="0") if math.isfinite(value) else str(value)
        return value
    return repr(value)


def unparsed_issue(field: str, value) -> str:
    """The message of a recorded ``value`` that is not a number and so is not in its float column."""
    return f"{field} is not a number: {value!r}"


def too_large_issue(field: str, value) -> str:
    """The message of a recorded number that a float32 column cannot hold."""
    return f"{field} is too large for its column: {value!r}"


def _recorded(value) -> float | None:
    """A column value, None when nothing is recorded (null or NaN)."""
    return None if value is None or math.isnan(value) else float(value)


def _range_issue(field: str, value: float, ranges: dict) -> str | None:
    low, high = ranges[field]
    if low <= value <= high:
        return None
    return f"{field} {_show(value)} is outside [{low:g}, {high:g}]"


def _position_and_depth_issues(row: dict):
    latitude, longitude = _recorded(row.get("Latitude")), _recorded(row.get("Longitude"))
    if (latitude is None) != (longitude is None):
        name, value = ("Latitude", latitude) if longitude is None else ("Longitude", longitude)
        other = "Longitude" if longitude is None else "Latitude"
        yield f"{name} {_show(value)} is recorded without a usable {other}"
    if latitude == 0 and longitude == 0:
        yield "Latitude 0.0 and Longitude 0.0: both are zero"
    depths = {name: _recorded(row.get(name)) for name in ("Depth_min", "Depth_max")}
    for name, value in depths.items():
        if value in DEPTH_PLACEHOLDERS:
            yield f"{name} {_show(value)} is a placeholder"
        elif value is not None and value < 0:
            yield f"{name} {_show(value)} is negative"
    low, high = depths["Depth_min"], depths["Depth_max"]
    if low is not None and high is not None and low > high:
        yield f"Depth_min {_show(low)} is greater than Depth_max {_show(high)}"


def _timestamp_issues(dataset: str, original_path: str, timestamp: str | None, check_file_date: bool):
    if not timestamp:
        return
    try:
        when = datetime.fromisoformat(timestamp)
    except ValueError:
        yield f"timestamp {timestamp!r} is not ISO 8601"
        return
    if when.date() < EARLIEST_PLAUSIBLE.date():
        yield f"timestamp {timestamp!r} is before {EARLIEST_PLAUSIBLE.year}"
    elif when.date() > (datetime.now(when.tzinfo) + FUTURE_TOLERANCE).date():
        yield f"timestamp {timestamp!r} is in the future"
    time = timestamp[11:19]
    if time in _PLACEHOLDER_TIMES.get(dataset, ()):
        yield f"timestamp time {time!r} is a placeholder of this source"
    if check_file_date:
        derived, _pattern = extract_path_timestamp(original_path or "")
        if derived and derived[:10] != timestamp[:10]:
            yield f"timestamp {timestamp!r} disagrees with the date in the file name ({derived[:10]})"


def _extra_issues(dataset: str, row: dict, extra: dict):
    for field in EXTRA_RANGES:
        value = extra.get(field)
        if value in (None, ""):
            continue
        number = finite_number(value)
        if number is None:
            yield unparsed_issue(field, value)
        elif issue := _range_issue(field, number, EXTRA_RANGES):
            yield issue
    if dataset in _ECOTAXA or dataset.startswith(_TARA_PREFIX):
        for field, value in extra.items():
            # Already said to be no number, above.
            if field in EXTRA_RANGES and finite_number(value) is None:
                continue
            # An identifier may well be 99999.
            if not field.endswith(("id", "_number")) and str(value).strip().lower() in _PLACEHOLDER_TEXTS:
                yield f"{field} {value!r} is a placeholder"
    if dataset == "zooscan":
        for field in _ZOOSCAN_NUMBERS:
            if finite_number(extra.get(field)) in (999.0, 9999.0):
                yield f"{field} {extra[field]!r} is a placeholder of this source"
        for field in ("Depth_min", "Depth_max"):
            if _recorded(row.get(field)) in (999.0, 9999.0):
                yield f"{field} {_show(row[field])} is a placeholder of this source"
    for field, value in extra.items():
        if isinstance(value, str) and "Â" in value:
            yield f"{field} {value!r} has wrongly encoded characters"
    if dataset == "frepj" and extra.get("sampling_date") and not row.get("timestamp"):
        yield f"sampling_date {extra['sampling_date']!r} could not be read as a date"


def row_issues(row: dict, *, check_file_date: bool | None = None) -> list[str]:
    """The issues of one consolidated row.

    Args:
        row: ``dataset``, ``original_path``, ``timestamp``, the :data:`FLOAT_COLUMNS` and
            ``custom_metadata``.
        check_file_date: Compare the date with the one in the file name. None: unless the
            source is in :data:`UNDATED_FILE_NAMES`.
    """
    dataset = str(row.get("dataset") or "")
    if check_file_date is None:
        check_file_date = dataset not in UNDATED_FILE_NAMES
    text = row.get(constants.CUSTOM_METADATA_COL)
    extra = orjson.loads(text) if text and text != constants.EMPTY_CUSTOM_METADATA else {}

    issues = []
    for field in RANGES:
        value = _recorded(row.get(field))
        if value is not None and (issue := _range_issue(field, value, RANGES)):
            issues.append(issue)
    issues.extend(_position_and_depth_issues(row))
    issues.extend(_timestamp_issues(dataset, row.get("original_path"), row.get("timestamp"), check_file_date))
    issues.extend(_extra_issues(dataset, row, extra))
    return issues


def add_validation_issues(ds: Dataset, *, where: str, check_file_date: bool | None = None) -> Dataset:
    """``ds`` with ``validation_issues`` said for every row, from its final values.

    Messages the column already holds are kept: they can quote a raw value that no column
    has. No other column is touched. Only the columns that are checked are read, a batch at
    a time, so the images are neither loaded nor rewritten. The number of flagged rows of
    each source is logged.
    """
    wanted = ("dataset", "original_path", "timestamp", constants.CUSTOM_METADATA_COL, *FLOAT_COLUMNS, COLUMN)
    names = [name for name in wanted if name in ds.column_names]
    source = ds.select_columns(names).with_format("arrow")
    chunks, flagged, rows = [], Counter(), Counter()
    # The fingerprint follows what is written, so that no `map` reuses the cache of other messages.
    digest = hashlib.sha256(str(ds._fingerprint).encode())

    for start in range(0, len(ds), _BATCH):
        batch = source[start : start + _BATCH].to_pydict() if names else {}
        texts = []
        for index in range(min(_BATCH, len(ds) - start)):
            row = {name: batch[name][index] for name in names}
            earlier = row.get(COLUMN)
            issues = json.loads(earlier) if earlier and earlier != NO_ISSUES else []
            issues += [issue for issue in row_issues(row, check_file_date=check_file_date) if issue not in issues]
            rows[row.get("dataset")] += 1
            flagged[row.get("dataset")] += bool(issues)
            texts.append(json.dumps(issues, ensure_ascii=False) if issues else NO_ISSUES)
            digest.update(texts[-1].encode())
            digest.update(b"\n")
        chunks.append(pa.array(texts, type=pa.string()))

    for name, count in rows.items():
        logger.info(f"{where}: {name}: {flagged[name]:,} of {count:,} row(s) with validation issues.")

    if not len(ds):
        # concatenate_datasets leaves out an empty side, and with it the column.
        table = ds.data.table.combine_chunks()
        if COLUMN not in table.column_names:
            table = table.append_column(COLUMN, pa.array([], type=pa.string()))
        return Dataset(InMemoryTable(table), fingerprint=ds._fingerprint)

    order = list(ds.column_names) if COLUMN in ds.column_names else [*ds.column_names, COLUMN]
    column = pa.table({COLUMN: pa.chunked_array(chunks, type=pa.string())})
    kept = ds.remove_columns(COLUMN) if COLUMN in ds.column_names else ds
    added = Dataset(InMemoryTable(column), fingerprint=digest.hexdigest()[:16])
    return concatenate_datasets([kept, added], axis=1).select_columns(order)
