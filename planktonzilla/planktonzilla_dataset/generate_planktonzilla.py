"""
(c) Inria

Build the full planktonzilla dataset from scratch.

For each source dataset it builds the imagefolder with Hydra, assigns the
taxonomy and external IDs from the taxonomy CSV, stamps the source's redistribution
terms (``license`` / ``license_url``, from ``constants.DATASET_LICENSES``), fetches
the metadata through the APIs (latitude, longitude, depth, temperature, humidity and
date) and, at the end, concatenates everything, drops the corrupt examples and saves
the result to disk. When ``push_to_hub`` is set it then also pushes the consolidated
dataset to the HuggingFace Hub.

Prerequisites:

  - Taxonomy CSV with the taxonomy and external ID columns
    (wikidata_ID, ecotaxa_ID, aphia_ID, NCBI_ID, BOLD_ID), indexed by
    (Dataset, Raw_Labels).

  - Three sources are omitted from ``cfg.datasets``, long described as needing a
    hand-downloaded .zip because of "anti-bot protection". Checked against the live
    services on 2026-08-01: none of them does.

      * Zoolake — `download_uris` already pointed straight at the .zip and there was
        no manual override. Serves a 492 MB application/zip. It is simply not in the
        table.
      * JEDI CPICS — had a direct `download_uris` shadowed by a manual override, so
        the automatic path was never tried. The URL serves the expected nested
        `CPICS_Validated/*.zip`; the override now defaults to null.
      * SYKE ZooScan 2024 — the one real case: no direct URL, because Fairdata
        packages on demand. `SYKEZooScan2024DatasetImporter` resolves that through
        the Download API (`fairdata_pid`), verified end to end.

    Adding any of them to ``cfg.datasets`` is a separate decision: JEDI is
    CC-BY-SA-4.0, which does not combine with the CC-BY-NC-4.0 sources already there.

    A missing hand-downloaded archive, wherever one is still used, is now reported up
    front — by ``pz_planktonzilla dry_run=true`` for a whole build, and by the importer
    itself with the file wanted and where to get it.

  - Internet access for the WHOI and EcoTaxa APIs. EcoTaxa objects in private
    projects do not return metadata and stay null. What the two services answered is
    counted for each source (``FetchReport``) and logged when the source is done: a
    request that fails leaves its fields empty and the build goes on.
"""

import concurrent.futures
import json
import os
import shutil
import threading
from collections import Counter
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from urllib.parse import urlsplit

import hydra
import numpy as np
import orjson
import polars as pl
import pyrootutils
import requests
from datasets import (
    Dataset,
    Features,
    Image,
    Value,
    concatenate_datasets,
    load_dataset,
)
from joblib import Parallel, delayed
from omegaconf import DictConfig
from tqdm import tqdm

from planktonzilla.dataset_import import ecotaxa_client, source_backup, tara_pacific_layout
from planktonzilla.dataset_import.dataset_importer import resolve_imagefolder_glob
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset.frepj_crosswalk import load_crosswalk, load_crosswalk_sites
from planktonzilla.planktonzilla_dataset.frepj_tables import (
    CROSSWALK_SIDECAR_KEY,
    DEFAULT_CROSSWALK_PATH,
    DEFAULT_TABLES_DIR,
    TABLE_NAMES,
    parse_frepj_filename,
    parse_sampling_date,
    read_per_image_site_index,
    read_site_sampling_dates,
)
from planktonzilla.planktonzilla_dataset.timestamps import extract_path_timestamp, merge_timestamp
from planktonzilla.utils.logger import get_pylogger

root = pyrootutils.setup_root(
    search_from=".",
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

logger = get_pylogger(__name__)
# why: this module-level global is intentionally independent of cfg.num_proc. It
# is used by _serialize_metadata / _flatten_metadata / EcoTaxaRedefiner /
# WHOIRedefiner; only redefine() receives the configurable value (num_proc_arg).
# Matching pre-port behavior — do NOT wire cfg.num_proc into this global.
num_proc = constants.default_num_proc()


# Reading the taxonomy CSV
LOOKUP_COLS = (
    *constants.TAXONOMY_RANKS,
    *constants.EXTRA_COLS,
    *constants.ID_STR_COLS,
    *constants.ID_NUM_COLS,
)


def _norm(v):
    """Empty or blank strings become None; everything else is left as is."""
    if isinstance(v, str):
        v = v.strip()
        return v or None
    return v


@lru_cache(maxsize=4)
def _build_taxonomy_lookup_cached(csv_path: str) -> dict:
    """Cached body of :func:`build_taxonomy_lookup`, keyed by resolved path string."""
    df = pl.read_csv(csv_path)

    # Numeric IDs are stored as text without decimals (135336.0 -> "135336").
    for c in constants.ID_NUM_COLS:
        if c in df.columns:
            df = df.with_columns(pl.col(c).cast(pl.Int64, strict=False).cast(pl.Utf8).alias(c))

    present = [c for c in LOOKUP_COLS if c in df.columns]
    keys = list(zip(df["Dataset"].to_list(), df["Raw_Labels"].to_list()))
    rows = df.select(present).to_dicts()

    # A duplicate key silently kept the LAST row here and hard-raised in the pandas
    # reader this replaced. Warn and keep last-wins so the two agree, and so a CSV that
    # grows a duplicate says so instead of quietly picking a winner. (The shipped CSV
    # has none — pinned by tests/test_taxonomy_lookup_equivalence.py.)
    seen = {}
    for key in keys:
        seen[key] = seen.get(key, 0) + 1
    duplicates = sorted(key for key, n in seen.items() if n > 1)
    if duplicates:
        shown = ", ".join(f"{dataset}/{label}" for dataset, label in duplicates[:10])
        more = f" (+{len(duplicates) - 10} more)" if len(duplicates) > 10 else ""
        logger.warning(f"Taxonomy CSV has {len(duplicates)} duplicate (Dataset, Raw_Labels) keys; keeping last: {shown}{more}")

    lookup = {}
    for key, row in zip(keys, rows):
        lookup[key] = {col: _norm(row.get(col)) for col in LOOKUP_COLS}
    return lookup


def build_taxonomy_lookup(csv_path) -> dict:
    """Build the ``(Dataset, Raw_Labels) -> {column: value}`` lookup from the CSV.

    The single taxonomy-CSV reader for the repo: the generation path (via
    ``RedefineDataset._build_lookup``) and the re-sync path (via
    ``update_planktonzilla.build_sync_dict``) both go through here, so the two cannot
    drift in how they stringify IDs or represent blanks. That divergence — polars on
    one side, pandas on the other — was recorded as KI-7/KI-12; unifying is provably
    value-identical on the shipped CSV, which
    ``tests/test_taxonomy_lookup_equivalence.py`` pins against a verbatim copy of the
    replaced pandas implementation.

    Numeric ID columns are normalised to decimal-free strings and blank values to
    ``None`` so every example resolves to a consistent set of taxonomy/ID fields.

    Results are cached per resolved path, so a run that builds N redefiners reads the
    CSV once rather than N times.
    """
    return _build_taxonomy_lookup_cached(str(Path(csv_path).resolve()))


# Cleaning up corrupt examples
def clean_corrupt_examples_optimized(dataset: Dataset, batch_size: int = 1000, n_jobs: int = -1) -> Dataset:
    """Drop the corrupt examples, reading in batches to go fast."""
    total = len(dataset)

    def process_batch(start):
        end = min(start + batch_size, total)
        batch = range(start, end)
        try:
            # If the whole batch reads without error, all of them are fine.
            _ = dataset[start:end]
            return list(batch)
        except Exception as e:
            # If the batch fails, we check row by row and drop the corrupt ones.
            logger.warning(f"Batch [{start}:{end}] failed to read, checking row by row: {e}")
            valid = []
            for i in batch:
                try:
                    _ = dataset[i]
                    valid.append(i)
                except Exception as e:
                    logger.debug(f"Dropping corrupt example at index {i}: {e}")
                    continue
            return valid

    starts = range(0, total, batch_size)
    results = Parallel(n_jobs=n_jobs)(delayed(process_batch)(s) for s in tqdm(starts, desc="Checking integrity"))
    good = [i for batch in results for i in batch]

    logger.info(f"Original: {total} -> clean: {len(good)} (removed {total - len(good)})")
    return dataset.select(good)


# Fetching metadata through the APIs
def retrieve_whoi_metadata(bin_id, session: requests.Session | None = None) -> dict:
    """Get lat/lon, depth, temperature, humidity and date from a WHOI bin."""
    api_url = f"https://ifcb-data.whoi.edu/api/bin/{bin_id}"
    hdr_url = f"https://ifcb-data.whoi.edu/mvco/{bin_id}.hdr"

    requester = session or requests

    info = {
        "Latitude": np.nan,
        "Longitude": np.nan,
        "Depth": np.nan,
        "Temperature": np.nan,
        "Humidity": np.nan,
        "Timestamp": None,
        "BinID": str(bin_id),
    }

    try:
        # JSON metadata: coordinates, depth and date of the bin.
        r = requester.get(api_url, timeout=10)
        if r.ok:
            data = r.json()
            info["Latitude"] = data.get("lat")
            info["Longitude"] = data.get("lng")
            info["Depth"] = data.get("depth")
            ts = data.get("timestamp_iso")
            # We keep only the date (YYYY-MM-DD).
            info["Timestamp"] = ts.split("T")[0] if ts else None

        # Metadata in the .hdr file: temperature and humidity.
        r = requester.get(hdr_url, timeout=10)
        if r.ok:
            lines = r.text.splitlines()
            for idx, line in enumerate(lines):
                if "Temp Humidity" in line and idx + 1 < len(lines):
                    headers = line.replace('"', "").split()
                    values = lines[idx + 1].replace('"', "").split(",")
                    if len(values) < len(headers):
                        values = lines[idx + 1].split()
                    mapping = dict(zip(headers, values))
                    info["Temperature"] = mapping.get("Temp")
                    info["Humidity"] = mapping.get("Humidity")
                    break

        # Numeric cast for the fields that need it.
        for k in ("Latitude", "Longitude", "Depth", "Temperature", "Humidity"):
            v = info[k]
            info[k] = float(v) if v not in (None, "", np.nan) else np.nan

    except Exception as e:
        logger.warning(f"WHOI metadata fetch failed for bin {bin_id}: {e}")

    return info


def retrieve_ecotaxa_metadata(obj_id, session: requests.Session | None = None) -> dict:
    """Get depth, lat/lon and date from an EcoTaxa object."""
    api_url = f"https://ecotaxa.obs-vlfr.fr/api/object/{obj_id}"

    info = {
        "Depth_max": np.nan,
        "Depth_min": np.nan,
        "Latitude": np.nan,
        "Longitude": np.nan,
        "Timestamp": None,
        "ObjID": str(obj_id),
    }

    requester = session or requests

    try:
        response = requester.get(api_url, timeout=10)
        if response.status_code != 200:
            return info

        data = response.json()

        for src, dst in [
            ("depth_max", "Depth_max"),
            ("depth_min", "Depth_min"),
            ("latitude", "Latitude"),
            ("longitude", "Longitude"),
        ]:
            val = data.get(src)
            info[dst] = float(val) if val is not None else np.nan

        # objdate already comes as a date (YYYY-MM-DD).
        info["Timestamp"] = data.get("objdate")

    except (requests.RequestException, ValueError, TypeError) as e:
        logger.warning(f"EcoTaxa metadata fetch failed for obj {obj_id}: {e}")

    return info


# Counting what the services answered
#
# What a response becomes is decided by the two fetchers above, and is frozen: a request
# that fails leaves NaN and the build goes on (KI-1 and KI-2 in utils/KNOWN_ISSUES.md). So
# nothing below changes a value. It counts the requests as they go past, because a row left
# NaN by a service that no longer knows an id cannot be told from a row whose object has no
# position. In December 2026 EcoTaxa answered 404 for every object id of the published
# dataset that was tried, 56 of 56 over four sources. If it answers the others alike, a
# rebuild writes 7.5 million rows without the coordinates they have there, and ends with
# "Process completed!".
FETCH_OUTCOMES = ("ok", "not_found", "other_status", "transport_error")


class FetchReport:
    """What a metadata service answered to the requests of one source, counted by outcome.

    One count per GET: ``ok`` for a 200, ``not_found`` for a 404, ``other_status`` for any
    other answer and ``transport_error`` for a request that got none (a timeout, a refused
    connection). EcoTaxa is asked once per image and WHOI twice per bin. ``ok`` says that the
    service answered, not that its answer held every field.
    """

    # Enough requests to tell a service that knows none of the ids from an unlucky start, and
    # few enough to say so at the start of a source that takes hours.
    EARLY_WARNING_AFTER = 100

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter = Counter()

    def __reduce__(self) -> tuple:
        # A pickled copy is an empty report. The redefiner that holds this one is pickled with
        # the function of each `map` that reads it: into the worker processes, which send no
        # request, and into the cache key of the step, which the counts must not change.
        return (FetchReport, ())

    def observe(self, session: requests.Session) -> "_ObservedSession":
        """Return ``session`` wrapped so that every GET it sends is counted here."""
        return _ObservedSession(session, self)

    def record(self, outcome: str, url: str) -> None:
        """Count one request, and warn once when the first ``EARLY_WARNING_AFTER`` brought no 200 at all.

        Args:
            outcome: One of ``FETCH_OUTCOMES``.
            url: The address that was asked; only its host is used, to name the service in the warning.
        """
        with self._lock:
            self._counts[outcome] += 1
            none_answered = sum(self._counts.values()) == self.EARLY_WARNING_AFTER and not self._counts["ok"]
            tally = self._tally() if none_answered else ""
        if none_answered:
            logger.warning(
                f"{urlsplit(url).netloc} has answered none of the first {self.EARLY_WARNING_AFTER} metadata requests of "
                f"this source with a 200 ({tally}). Its rows are being written without the values the service is asked "
                f"for, and the build goes on as it always has: stop it now if that is not what you want."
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
        """Log the counts for ``source``, as a warning when a request failed: its rows then lack values."""
        line = f"Metadata requests for «{source}»: {self.summary()}."
        if self.failures:
            logger.warning(f"{line} A request that is not answered with a 200 leaves the fields it fills empty.")
        else:
            logger.info(line)


class _ObservedSession:
    """A session whose GETs are counted in a :class:`FetchReport` on their way through.

    The response, or the exception, reaches the fetcher exactly as the session produced it.
    """

    def __init__(self, session: requests.Session, report: FetchReport) -> None:
        self._session = session
        self._report = report

    def get(self, url: str, **kwargs) -> requests.Response:
        """Send the GET through the session, count how it ended, and hand back what the session gave."""
        try:
            response = self._session.get(url, **kwargs)
        except Exception:
            self._report.record("transport_error", url)
            raise
        status = response.status_code
        self._report.record("ok" if status == 200 else "not_found" if status == 404 else "other_status", url)
        return response


# Assigning taxonomy, IDs and metadata
def _taxonomy_row(example, *, class_names, n_splits, dataset_name, lookup, lookup_cols, license_fields):
    """Map one example to its dataset/original_label/original_path + taxonomy fields.

    Hoisted out of ``RedefineDataset.redefine``'s per-split loop so it can be bound
    with ``functools.partial`` and reused across splits. Behavior is identical to
    the former ``process_row`` closure, including the ``n_splits >= 2`` short-path
    slicing and the ``(dataset_name, label_str)`` lookup default.

    ``license_fields`` is the ``{license, license_url}`` pair for ``dataset_name``,
    resolved once by the caller. It rides along in this existing pass rather than in
    a second ``map``, so recording the terms costs no extra sweep over the images.
    """
    label_str = class_names[example["label"]]
    full_path = example["image"]["path"]

    chunks = full_path.split(os.sep)
    short_path = "/" + "/".join(chunks[-3:]) if n_splits >= 2 else "/" + "/".join(chunks[-2:])

    tax = lookup.get(
        (dataset_name, label_str),
        {col: None for col in lookup_cols},
    )

    return {
        "dataset": dataset_name,
        "original_label": label_str,
        "original_path": short_path,
        **license_fields,
        **tax,
    }


# Keys of the per-source metadata JSON that RedefineDataset._flatten_metadata turns into
# consolidated columns. Every OTHER key a redefiner emits is source-specific and lands, as
# one JSON object per row, in the `custom_metadata` column (constants.CUSTOM_METADATA_COL).
_CONSUMED_METADATA_KEYS = frozenset(
    {"ObjID", "BinID", "Depth", "Depth_max", "Depth_min", "Latitude", "Longitude", "Humidity", "Temperature", "Timestamp"}
)


class RedefineDataset:
    """Assign taxonomy, external IDs and metadata to a source dataset.

    Template-method base class: ``redefine`` drives the shared pipeline (map the
    taxonomy from the CSV lookup, attach and flatten the metadata, cast to the
    common schema and concatenate the splits), while each subclass implements
    ``_add_metadata`` to supply its source-specific metadata (EcoTaxa/WHOI API
    lookups, a fixed dict, or none).
    """

    TAXONOMY_COLS = constants.TAXONOMY_RANKS
    EXTRA_COLS = constants.EXTRA_COLS
    ID_STR_COLS = constants.ID_STR_COLS  # already text in the CSV
    ID_NUM_COLS = constants.ID_NUM_COLS  # come as numbers -> text without decimals

    def __init__(self, csv_taxonomies_path):
        # Columns pulled from the CSV, indexed by (Dataset, Raw_Labels).
        self.lookup_cols = [
            *self.TAXONOMY_COLS,
            *self.EXTRA_COLS,
            *self.ID_STR_COLS,
            *self.ID_NUM_COLS,
        ]
        self.lookup = build_taxonomy_lookup(csv_taxonomies_path)

        # Columns flattened out of the metadata JSON.
        self.metadata_cols_final = [
            "Latitude",
            "Humidity",
            "Temperature",
            "Longitude",
            "ObjID",
            "Depth_max",
            "Depth_min",
            "timestamp",
        ]

        # Filled by the redefiners that ask a service (EcoTaxa, WHOI); it stays empty for the others.
        self.fetch_report = FetchReport()

    # _norm and _build_lookup were hoisted to module level as _norm /
    # build_taxonomy_lookup so the re-sync path shares one CSV reader; these keep the
    # former method names working for any external caller.
    _norm = staticmethod(_norm)

    def _build_lookup(self, csv_path):
        """Build the ``(Dataset, Raw_Labels) -> {column: value}`` lookup from the CSV."""
        return build_taxonomy_lookup(csv_path)

    def _add_metadata(self, ds):
        """Attach the metadata as a JSON string. Defined by the subclasses."""
        raise NotImplementedError()

    def attach_sidecars(self, sidecars: dict) -> None:
        """Receive the importer's verified build-time sidecar files, as ``{name: path}``.

        Called by ``import_and_redefine_source`` with whatever ``DatasetImporter.
        ensure_sidecars`` obtained — ``{}`` for an archive-only source. Default: nothing to
        receive; a redefiner that joins such files (``FrepjRedefiner``) overrides it.
        """
        return None

    def _serialize_metadata(self, ds):
        """Serialize the `metadata` column to a JSON string and cast it to ``string``.

        Shared by every subclass' ``_add_metadata``: it takes a dataset whose
        ``metadata`` column holds Python dicts and replaces it with their
        ``json.dumps`` representation typed as ``Value("string")``.
        """
        ds = ds.map(
            lambda ex: {"metadata": json.dumps(ex["metadata"])},
            desc="Serializing metadata",
            num_proc=num_proc,
        )

        features = ds.features.copy()
        features["metadata"] = Value("string")
        return ds.cast(features)

    def _flatten_metadata(self, ds):
        """Turn the metadata JSON into separate columns."""

        def extract(example):
            try:
                md = orjson.loads(example["metadata"]) if example["metadata"] else {}
            except Exception as e:
                logger.warning(f"Failed to parse metadata JSON, using empty metadata: {e}")
                md = {}

            for col in self.metadata_cols_final:
                example[col] = None

            # ObjID for EcoTaxa, BinID for WHOI.
            obj = md.get("ObjID") if md.get("ObjID") is not None else md.get("BinID")
            example["ObjID"] = str(obj) if obj not in (None, "") else None

            # WHOI gives a single depth; EcoTaxa gives a range.
            depth = md.get("Depth")
            if depth not in (None, ""):
                example["Depth_max"] = np.float32(depth)
                example["Depth_min"] = np.float32(depth)
            else:
                d_max = md.get("Depth_max")
                d_min = md.get("Depth_min")
                example["Depth_max"] = np.float32(d_max) if d_max not in (None, "") else None
                example["Depth_min"] = np.float32(d_min) if d_min not in (None, "") else None

            for col in ["Latitude", "Humidity", "Temperature", "Longitude"]:
                v = md.get(col)
                example[col] = np.float32(v) if v not in (None, "") else None

            ts = md.get("Timestamp")
            example["timestamp"] = ts if ts not in (None, "") else None

            # Whatever the source knows that has no consolidated column of its own
            # (FREPJ: the magnification and the raw site token) rides along as ONE JSON
            # object, sorted by key so equal content is equal text. Blank values are
            # dropped; a source with nothing to add gets the literal "{}" — never null —
            # so every row can be json.loads()-ed without a null check.
            extra = {k: md[k] for k in sorted(md) if k not in _CONSUMED_METADATA_KEYS and md[k] not in (None, "")}
            example[constants.CUSTOM_METADATA_COL] = json.dumps(extra, sort_keys=True, ensure_ascii=False)

            return example

        ds = ds.map(extract, desc="Flattening metadata", num_proc=num_proc)
        return ds.remove_columns("metadata")

    def _apply_path_timestamps(self, ds, dataset_name):
        """Fill or refine ``timestamp`` from the capture time encoded in the file name.

        Runs for EVERY source, on the base class rather than in a subclass, because it
        is the only timestamp path that costs no request: a source is covered by virtue
        of its imager's naming convention, not by being wired to a redefiner that knows
        how to look it up. That is what makes it automatic for a source added later.

        Deliberately column surgery rather than a ``map``: at this point ``image`` still
        holds the undecoded bytes of every row, so mapping would copy the entire table
        to rewrite one string column. Reading ``original_path`` and swapping
        ``timestamp`` touches only those two.

        The per-source outcome counts are logged rather than returned. A regex that
        starts claiming the wrong digits shows up here as a non-zero ``conflict`` count,
        which is the signal that :func:`merge_timestamp` exists to produce.
        """
        if "timestamp" not in ds.column_names or "original_path" not in ds.column_names:
            return ds

        order = list(ds.column_names)
        arrow = ds.select_columns(["original_path", "timestamp"]).with_format("arrow")[:]
        paths = arrow["original_path"].to_pylist()
        recorded = arrow["timestamp"].to_pylist()

        merged, outcomes, patterns = [], Counter(), Counter()
        for path, current in zip(paths, recorded):
            derived, pattern = extract_path_timestamp(path)
            value, outcome = merge_timestamp(current, derived)
            merged.append(value)
            outcomes[outcome] += 1
            if pattern:
                patterns[pattern] += 1

        gained = outcomes["filled"] + outcomes["refined"]
        if not gained and not outcomes["conflict"]:
            logger.info(f"╰─ {dataset_name}: no file-name capture time (no naming pattern matched its {len(paths)} paths).")
            return ds

        named = ", ".join(f"{name}x{count}" for name, count in patterns.most_common())
        logger.info(
            f"╰─ {dataset_name}: capture time from file names — {outcomes['filled']} filled, "
            f"{outcomes['refined']} refined, {outcomes['conflict']} conflict(s), "
            f"{outcomes['kept']} unchanged [{named}]"
        )
        if outcomes["conflict"]:
            # Never silent: a conflict means the file name and the API disagree about
            # which DAY a sample was taken, so one of the two is wrong about provenance.
            # The recorded value was kept, but the count has to reach a human.
            logger.warning(
                f"╰─ {dataset_name}: {outcomes['conflict']} path timestamp(s) disagree with the recorded date "
                f"and were DISCARDED. The recorded value was kept; check the naming pattern for this source."
            )

        ds = ds.remove_columns("timestamp").add_column("timestamp", merged)
        # add_column appends, and the frozen artifact has a fixed column order.
        return ds.select_columns(order)

    def _mapped_features(self, ds):
        """Declare the schema the taxonomy pass produces, instead of letting it be inferred.

        ``map`` types each writer batch from the values in it. An imagefolder is ordered
        by class, so the first batch is a single class — and a class with no Order,
        Family or Genus types those columns ``null``, after which the first class that
        HAS one dies with ``Couldn't cast array of type string to null``.

        Not hypothetical: sykezooscan2024's first class alphabetically is ``Bivalvia``,
        whose Order/Family/Genus are all empty while later classes set them, so importing
        that source failed outright. It fails identically on datasets 4.8.5 and 5.0.1, so
        this is this pass, not the library.

        The types are exactly the ones :meth:`_cast_scalar_types` casts to at the end of
        ``redefine``, so no output value or type changes — only that the schema stops
        depending on which class happens to sort first.
        """
        features = ds.features.copy()
        for column in (*constants.IDENTITY_COLS, *constants.LICENSE_COLS, *self.lookup_cols):
            features[column] = Value("bool") if column == "plankton" else Value("string")
        return features

    def _cast_scalar_types(self, ds):
        """Set consistent types so all datasets concatenate without conflicts."""
        features = ds.features.copy()

        string_cols = [
            *self.TAXONOMY_COLS,
            "proposed_label",
            "root_class",
            "qualifier",
            "dataset",
            "original_label",
            "original_path",
            "ObjID",
            "timestamp",
            constants.CUSTOM_METADATA_COL,
            *constants.LICENSE_COLS,
            *self.ID_STR_COLS,
            *self.ID_NUM_COLS,
        ]
        for c in string_cols:
            if c in features:
                features[c] = Value("string")

        if "plankton" in features:
            features["plankton"] = Value("bool")

        for c in ["Latitude", "Longitude", "Temperature", "Humidity", "Depth_max", "Depth_min"]:
            if c in features:
                features[c] = Value("float32")

        return ds.cast(features)

    def redefine(self, hf_dataset, dataset_name, num_proc):
        """Assign taxonomy, IDs and metadata to every split and concatenate them."""
        parts = []
        n_splits = len(hf_dataset)

        for split in hf_dataset.keys():
            ds = hf_dataset[split]
            class_names = ds.features["label"].names
            ds = ds.cast_column("image", Image(decode=False))

            process_row = partial(
                _taxonomy_row,
                class_names=class_names,
                n_splits=n_splits,
                dataset_name=dataset_name,
                lookup=self.lookup,
                lookup_cols=self.lookup_cols,
                # Resolved once per split, not per row; raises for an unrecorded source.
                license_fields=constants.license_fields(dataset_name),
            )

            logger.info(f"Processing split {split}...")
            # Pin the map output schema instead of letting datasets infer it per
            # write batch. Without this, a SPARSE-NULL source (e.g. FREPJ: many
            # blank external IDs, null Species/Genus) can hand the ArrowWriter a
            # first batch whose taxonomy/ID column is entirely None -> inferred as
            # pyarrow `null`; a later batch (or, under num_proc>1, a sibling shard)
            # holding strings then fails with "Couldn't cast array of type string
            # to null" in iflatmap_unordered, crashing before _cast_scalar_types
            # (below) can coerce the types. These are EXACTLY the string types
            # _cast_scalar_types produces here (taxonomy/ID cols + dataset/
            # original_label/original_path -> string; `plankton` stays string at
            # this stage and only becomes bool in _cast_scalar_types), so pinning
            # them is output-preserving — it just forbids the transient `null`.
            # Every column _taxonomy_row emits MUST be listed: with an explicit
            # ``features=`` the ArrowWriter raises KeyError on any unlisted output
            # column, so the license provenance pair rides along here too.
            map_features = Features(
                {
                    **ds.features,
                    "dataset": Value("string"),
                    "original_label": Value("string"),
                    "original_path": Value("string"),
                    **{col: Value("string") for col in constants.LICENSE_COLS},
                    **{col: Value("string") for col in self.lookup_cols},
                }
            )
            ds = ds.map(process_row, desc="Mapping taxonomy", num_proc=num_proc, features=map_features)

            ds = self._add_metadata(ds)
            ds = self._flatten_metadata(ds)
            ds = self._apply_path_timestamps(ds, dataset_name)

            if "label" in ds.column_names:
                ds = ds.remove_columns("label")

            ds = ds.cast_column("image", Image(decode=True))
            ds = self._cast_scalar_types(ds)

            parts.append(ds)

        if self.fetch_report.requests:
            self.fetch_report.log(dataset_name)

        return concatenate_datasets(parts)


class EcoTaxaRedefiner(RedefineDataset):
    """EcoTaxa datasets (flowcamnet, uvp6net, zooscan, etc.)."""

    def _add_metadata(self, ds):
        ids = [path.split("/")[-1].split(".")[0] for path in ds["original_path"]]

        with requests.Session() as session:
            func = partial(retrieve_ecotaxa_metadata, session=self.fetch_report.observe(session))
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_proc) as executor:
                raw = list(tqdm(executor.map(func, ids), total=len(ids), desc="Metadata EcoTaxa"))

        def normalize(md):
            if not md:
                return {}
            return {str(k): str(v) for k, v in md.items() if v is not None}

        metadata = [normalize(r) for r in raw]
        ds = ds.add_column("metadata", metadata)

        return self._serialize_metadata(ds)


class NoMetadataRedefiner(RedefineDataset):
    """Datasets without external metadata (lensless, medplanktonset, zoolake, etc.)."""

    def _add_metadata(self, ds):
        ds = ds.add_column("metadata", [{}] * len(ds))

        return self._serialize_metadata(ds)


class WHOIRedefiner(RedefineDataset):
    """WHOI dataset: the metadata is queried by bin_id."""

    def _add_metadata(self, ds):
        def extract_bin_id(example):
            fname = example["original_path"].split("/")[-1]
            parts = fname.split(".")[0].split("_")[:-1]
            return {"bin_id": "_".join(parts)}

        ds = ds.map(extract_bin_id, desc="Extracting WHOI bin_id")

        bin_ids = np.unique(ds["bin_id"])
        logger.info(f"{len(bin_ids)} unique bin_ids")

        # A bin groups many images, so we query once per bin.
        bin_lookup = {}
        with requests.Session() as session:
            observed = self.fetch_report.observe(session)
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_proc) as executor:
                futures = {executor.submit(retrieve_whoi_metadata, bin_id, observed): bin_id for bin_id in bin_ids}
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Metadata WHOI",
                ):
                    bin_id = futures[future]
                    try:
                        raw = future.result()
                        bin_lookup[bin_id] = {str(k): str(v) for k, v in raw.items() if v is not None}
                    except Exception as e:
                        logger.warning(f"WHOI metadata future failed for bin {bin_id}, defaulting to empty: {e}")
                        bin_lookup[bin_id] = {}

        ds = ds.map(
            lambda ex: {"metadata": bin_lookup.get(ex["bin_id"], {})},
            desc="Attaching WHOI metadata",
        )
        ds = ds.remove_columns("bin_id")

        return self._serialize_metadata(ds)


class JediRedefiner(RedefineDataset):
    """JEDI Oceans dataset: fixed metadata for all the examples.

    Active in ``cfg.datasets`` as ``jedioceans`` since 2026-08-01, once its download was
    shown not to need the manual ``.zip`` its config had long forced. Note the three
    distinct identifiers: ``name`` is ``jedioceans`` (matching the taxonomy CSV),
    ``import_name`` is ``jedi_oceans_cpics``, and ``jedi`` is this redefiner's key.
    """

    def __init__(self, csv_taxonomies_path):
        super().__init__(csv_taxonomies_path)
        self.metadata = {
            "Latitude": "34.682718",
            "Longitude": "139.444779",
            "Depth_min": "20",
            "Depth_max": "20",
        }

    def _add_metadata(self, ds):
        ds = ds.add_column("metadata", [self.metadata] * len(ds))

        return self._serialize_metadata(ds)


class FrepjRedefiner(RedefineDataset):
    """FREPJ-Z dataset: per-image geodata joined OFFLINE from the shipped sidecar tables.

    Unlike the API-backed redefiners, this one is fully offline. It reads the per-image
    ``(magnification, ID) -> (site_token, raw sampling date)`` index from the md5-pinned
    Table_S3/S4 CSVs and resolves each token to ``Latitude``/``Longitude`` through the
    committed site crosswalk (Plan 17-01). The tables are fetched md5-verified by
    ``FREPJDatasetImporter.ensure_sidecars`` into ``<data_dir>/frepj_tables`` and handed
    over through :meth:`attach_sidecars`; standalone, ``tables_dir`` (the crosswalk CLI's
    cache by default) is read instead. This class NEVER downloads, and reads the files
    lazily on first use so constructing it costs nothing and needs no table on disk.
    The join key is the Phase-16 merge-prefix filename (``40_<ID>.jpg`` / ``100_<ID>.jpg``).

    Everything it knows reaches the consolidated schema through the SHARED metadata path
    of the base class — no column of its own:

    - ``Latitude`` / ``Longitude`` from the crosswalk (86.9% of images; the rest null,
      never a guessed coordinate);
    - ``timestamp`` from the upstream "Sampling date", normalized to ISO ``YYYY-MM-DD``
      by :func:`frepj_tables.parse_sampling_date` — 7% of the upstream values are
      malformed (KI-26): fixed rules recover most, Table_S1 disambiguates three-digit
      days, and the remaining ~2% are null rather than guessed;
    - ``custom_metadata`` = ``{"magnification": "40"|"100", "site": "<raw token>"}``, the
      two facts only FREPJ has, as the JSON object every source carries.

    Surface net tows carry NO depth, and FREPJ file names encode no capture time, so the
    path-timestamp pass leaves ``timestamp`` exactly as set here.
    """

    def __init__(self, csv_taxonomies_path, crosswalk_path=DEFAULT_CROSSWALK_PATH, tables_dir=DEFAULT_TABLES_DIR):
        super().__init__(csv_taxonomies_path)
        self.crosswalk_path = Path(crosswalk_path)
        self.tables_dir = Path(tables_dir)
        # Nothing is read here: in the pipeline the importer's ensure_sidecars (run before the
        # first import) is the one gate on every file, the committed crosswalk included.
        self._sidecars: dict[str, Path] = {}
        self._tables_loaded = False

    def attach_sidecars(self, sidecars: dict) -> None:
        """Take the importer's verified ``{name: path}``; they win over ``tables_dir``."""
        self._sidecars = {name: Path(path) for name, path in dict(sidecars).items()}
        self._tables_loaded = False

    def _sidecar_path(self, name: str) -> Path:
        """Attached path first (the pipeline), else ``tables_dir`` / ``crosswalk_path`` (standalone)."""
        if name == CROSSWALK_SIDECAR_KEY:
            return self._sidecars.get(name, self.crosswalk_path)
        return self._sidecars.get(name, self.tables_dir / name)

    def _load_tables(self) -> None:
        """Read the four CSVs once, on first use. NEVER downloads.

        All read from local files only, so redefine-time is zero-network:
        (mag, id) -> (site_token, raw date); site_token -> (lat, lon);
        site_token -> Table_S1 site name -> the sampling dates recorded for it.
        """
        if self._tables_loaded:
            return
        s1_path, s3_path, s4_path = (self._sidecar_path(name) for name in TABLE_NAMES)
        crosswalk_path = self._sidecar_path(CROSSWALK_SIDECAR_KEY)
        if not crosswalk_path.exists():
            raise FileNotFoundError(
                f"Required FREPJ crosswalk «{crosswalk_path}» is absent. It is committed to the repository: restore it "
                f"with `git checkout -- {crosswalk_path}` or regenerate it with "
                "`python -m planktonzilla.planktonzilla_dataset.frepj_crosswalk`."
            )
        for required in (s1_path, s3_path, s4_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Required FREPJ CSV «{required}» is absent. FrepjRedefiner NEVER downloads: in `pz_planktonzilla` "
                    "the FREPJ importer fetches the md5-pinned tables into <data_dir>/frepj_tables before this step "
                    "(FREPJDatasetImporter.ensure_sidecars; `dry_run=true` reports them as sidecars:frepj). Standalone, "
                    "run `python -m planktonzilla.planktonzilla_dataset.frepj_crosswalk` "
                    f"(writes {DEFAULT_TABLES_DIR}) or pass tables_dir=."
                )
        self.site_index = read_per_image_site_index(s3_path, s4_path)
        self.crosswalk = load_crosswalk(crosswalk_path)
        self.crosswalk_sites = load_crosswalk_sites(crosswalk_path)
        self.site_dates = read_site_sampling_dates(s1_path)
        self._tables_loaded = True

    def _add_metadata(self, ds):
        self._load_tables()
        # Mirror the EcoTaxaRedefiner filename-from-original_path idiom; a defensive .get on
        # every lookup means an unparseable name / missing index row / unresolved token yields
        # a smaller dict, never a raise (T-17-04 — tokens are opaque metadata strings).
        metadata = []
        for path in ds["original_path"]:
            parsed = parse_frepj_filename(path.split("/")[-1])
            entry = {}
            if parsed is not None:
                magnification, image_id = parsed
                entry["magnification"] = str(magnification)
                site_token, raw_date = self.site_index.get((magnification, image_id), ("", ""))
                if site_token:
                    entry["site"] = site_token
                    latitude, longitude = self.crosswalk.get(site_token, (None, None))
                    # Emit coords as strings so they flow through the base flatten path exactly
                    # like the other redefiners (np.float32(str) downstream); only when resolved.
                    if latitude is not None:
                        entry["Latitude"] = str(latitude)
                    if longitude is not None:
                        entry["Longitude"] = str(longitude)
                # The Table_S1 dates of the token's resolved site disambiguate a three-digit
                # day; an unresolved token simply has none to offer.
                site_dates = self.site_dates.get(self.crosswalk_sites.get(site_token))
                iso_date = parse_sampling_date(raw_date, site_dates)
                if iso_date is not None:
                    entry["Timestamp"] = iso_date
            metadata.append(entry)

        ds = ds.add_column("metadata", metadata)
        return self._serialize_metadata(ds)


class TaraPacificRedefiner(RedefineDataset):
    """Tara Pacific sources: per-object metadata joined OFFLINE from the EcoTaxa manifest.

    The four Tara Pacific sources come from EcoTaxa like ``flowcamnet`` and ``zooscan`` do,
    but they do NOT use :class:`EcoTaxaRedefiner`, and the difference is not stylistic. That
    redefiner issues one ``GET /api/object/{objid}`` per image; across these four sources
    that would be 2.35 MILLION requests to somebody else's public service, to re-learn
    facts the importer already had to fetch. The manifest their
    :class:`~planktonzilla.dataset_import.tara_pacific_importer.TaraPacificDatasetImporter`
    pages to lay out the imagefolder already carries every one of those fields, so this
    redefiner reads it and makes ZERO requests.

    Like :class:`FrepjRedefiner` it receives its inputs through :meth:`attach_sidecars` and
    never downloads. Everything it knows reaches the consolidated schema through the SHARED
    metadata path of the base class — no column of its own:

    - ``ObjID`` — the EcoTaxa object id, which is also the image's file name;
    - ``Latitude`` / ``Longitude`` / ``Depth_min`` / ``Depth_max`` as recorded by EcoTaxa;
    - ``timestamp`` — ``objdate`` refined with ``objtime`` into a full ISO timestamp when
      both are present, the bare date when only the date is;
    - ``custom_metadata`` = ``{"ecotaxa_project": "<projid>", "orig_id": "<orig id>"}``, the
      two facts only this source has. ``orig_id`` is the upstream object name
      (``tara_pacific_2016_i06oa053_d_manta_333_microplastik_1_1``), which encodes the
      expedition year, the station and the tow — the join key back to the SEANOE deposit's
      TSV export, and the only route from an image to its station.

    Tara Pacific file names are EcoTaxa object ids, which match no naming convention in
    ``timestamps``, so the path-timestamp pass leaves ``timestamp`` exactly as set here
    (verified with ``timestamps.audit_paths``).
    """

    def __init__(self, csv_taxonomies_path):
        super().__init__(csv_taxonomies_path)
        # Nothing is read here: in the pipeline the importer's ensure_sidecars (run before
        # the imagefolder decision) is the one gate on every manifest.
        self._sidecars: dict[str, Path] = {}
        self._index: dict[str, dict] = {}
        self._loaded = False

    def attach_sidecars(self, sidecars: dict) -> None:
        """Take the importer's verified ``{name: path}`` — the per-project manifests."""
        self._sidecars = {name: Path(path) for name, path in dict(sidecars).items()}
        self._loaded = False

    def _load_manifests(self) -> None:
        """Index every attached manifest by object id, once, on first use.

        Keyed by the id as TEXT because that is what ``original_path`` yields; the manifest
        holds it as an int, and one side would otherwise have to be converted per row.
        """
        if self._loaded:
            return
        index: dict[str, dict] = {}
        # The committed class map is attached as a sidecar too, and is also a .tsv; the
        # manifests are the ones the importer names `ecotaxa_project_<projid>.tsv`. Sorted
        # so the same set of files always indexes in the same order.
        manifests = sorted(path for path in self._sidecars.values() if path.name.startswith("ecotaxa_project_"))
        if not manifests:
            raise FileNotFoundError(
                "TaraPacificRedefiner received no EcoTaxa manifest. In `pz_planktonzilla` the Tara Pacific importer "
                "fetches one per project into <data_dir>/tara_pacific_manifests before this step "
                "(TaraPacificDatasetImporter.ensure_sidecars; `dry_run=true` reports them as sidecars). This class "
                "NEVER downloads."
            )
        for path in manifests:
            for row in ecotaxa_client.read_manifest(path):
                index[str(row["objid"])] = row
        self._index = index
        self._loaded = True

    @staticmethod
    def _iso_timestamp(row) -> str | None:
        """``objdate`` refined by ``objtime``, or the bare date, or None.

        EcoTaxa records the two separately and either may be blank. A malformed time is
        dropped rather than guessed at: the date alone is still true.
        """
        date = (row.get("objdate") or "").strip()
        if not date:
            return None
        time = (row.get("objtime") or "").strip()
        if not time:
            return date
        try:
            return datetime.fromisoformat(f"{date}T{time}").isoformat()
        except ValueError:
            return date

    def _add_metadata(self, ds):
        self._load_manifests()
        # Mirror the EcoTaxaRedefiner filename-from-original_path idiom; a defensive .get on
        # every lookup means an unknown id yields a smaller dict, never a raise part-way
        # through a multi-million-row build.
        metadata = []
        for path in ds["original_path"]:
            object_id = tara_pacific_layout.object_id_from_file_name(path.split("/")[-1])
            row = self._index.get(object_id)
            if row is None:
                metadata.append({"ObjID": object_id} if object_id else {})
                continue
            entry = {"ObjID": object_id}
            # Emitted as strings so they flow through the base flatten path exactly like the
            # other redefiners (np.float32(str) downstream); only when actually recorded.
            for source_key, column in (
                ("latitude", "Latitude"),
                ("longitude", "Longitude"),
                ("depth_min", "Depth_min"),
                ("depth_max", "Depth_max"),
            ):
                value = row.get(source_key)
                if value not in (None, ""):
                    entry[column] = str(value)
            timestamp = self._iso_timestamp(row)
            if timestamp:
                entry["Timestamp"] = timestamp
            if row.get("orig_id"):
                entry["orig_id"] = str(row["orig_id"])
            # The project id is the leading digits of every EcoTaxa object id, but reading
            # it off the manifest file the row came from would need per-file bookkeeping;
            # the id itself carries it, so record what the row states rather than infer.
            project = self._project_of(object_id)
            if project:
                entry["ecotaxa_project"] = project
            metadata.append(entry)

        ds = ds.add_column("metadata", metadata)
        return self._serialize_metadata(ds)

    # EcoTaxa mints an object id as its project id followed by an 8-digit sequence, which
    # is why project 1345 yields `134500000001` and project 11292 yields `1129200000001`.
    _OBJECT_ID_SEQUENCE_DIGITS = 8

    @classmethod
    def _project_of(cls, object_id: str) -> str:
        """The EcoTaxa project id an object id belongs to, or ``""``.

        Decoded by matching the KNOWN project ids as a prefix — longest first — and
        requiring the remainder to be exactly the 8-digit sequence, rather than by slicing
        at a fixed offset: project ids are 4 and 5 digits long, so a fixed offset would
        mis-read one of the two families. An id that matches no project yields no project
        rather than a wrong one.
        """
        if not object_id.isdigit():
            return ""
        for project in sorted(tara_pacific_layout.ALL_PROJECTS, key=lambda p: -len(str(p))):
            prefix = str(project)
            if object_id.startswith(prefix) and len(object_id) - len(prefix) == cls._OBJECT_ID_SEQUENCE_DIGITS:
                return prefix
        return ""


# Redefiner key -> class. Keys match the `redefiner` field of each entry in
# cfg.datasets (configs/generate_planktonzilla.yaml). Each class is constructed with the
# taxonomy CSV path inside main().
REDEFINERS = {
    "none": NoMetadataRedefiner,
    "whoi": WHOIRedefiner,
    "ecotaxa": EcoTaxaRedefiner,
    "jedi": JediRedefiner,  # manual-download only; see the commented block in the config
    "frepj": FrepjRedefiner,  # offline geodata join over the importer's md5-verified sidecar tables
    # offline join over the per-object EcoTaxa manifests the Tara Pacific importer fetched
    "tara_pacific": TaraPacificRedefiner,
}


# How deep a rebuild of one source goes. Consumed by build_overrides.
#   reuse      - reuse the imagefolder on disk when non-empty (the legacy behavior)
#   rebuild    - re-run _prepare_imagefolder over the existing raw download
#   redownload - re-fetch the archive too; the caller removes the imagefolder first
REFRESH_MODES = ("reuse", "rebuild", "redownload")


def build_overrides(data_dir, import_name, cleanup, extra_overrides=(), refresh="reuse", import_overrides=()):
    """Build the per-dataset Hydra override block for the import_dataset config.

    Only ``dataset_import`` and ``cleanup_after_processing`` vary between the
    standard datasets; the importer's ``push_to_hub`` (always ``False`` here —
    the per-source imports are never pushed) and ``data_dir`` are the same
    everywhere. ``extra_overrides`` carries per-dataset extras straight from the
    config (e.g. a manual-download ``manual_download_local_file_names`` path) and
    is empty for the standard datasets.

    With ``refresh="reuse"`` and no ``import_overrides`` the result is the frozen
    4-element block the generation pipeline has always emitted, byte for byte.
    Deeper refresh modes append the flags that force a rebuild — without them a
    re-import is a silent no-op, because ``force_imagefolder_preparation`` defaults
    to false and a non-empty imagefolder short-circuits the import.
    """
    overrides = [
        f"dataset_import={import_name}",
        f"dataset_import.cleanup_after_processing={cleanup}",
        "dataset_import.push_to_hub=False",
        f"dataset_import.data_dir={data_dir}",
        *extra_overrides,
    ]

    if refresh in ("rebuild", "redownload"):
        overrides.append("dataset_import.force_imagefolder_preparation=True")
    if refresh == "redownload":
        overrides.append("dataset_import.force_download=True")

    overrides.extend(import_overrides)
    return overrides


def refuse_route_beside_importer(name: str, overrides) -> None:
    """Refuse a block that sets ``raw_files_from`` at the TOP of the import configuration.

    The key is declared there for ``pz_import_dataset``, which applies it to the one
    importer it builds. A run builds its importers from ``dataset_import`` alone, so
    here the override would compose without a word and change nothing: the source
    would keep the route it had, the opposite of what was asked.

    Raises:
        ValueError: Naming the override and the two spellings a run does read.
    """
    for override in overrides:
        if str(override).split("=", 1)[0].lstrip("+~") == "raw_files_from":
            raise ValueError(
                f"«{name}»: the override {str(override)!r} sets raw_files_from beside the importer, where a run does not "
                "read it. Write dataset_import.raw_files_from=<route> to set it for this source, or raw_files_from=<route> "
                "on the command line to set it for every source of the run."
            )


def refuse_importer_node_on_the_run(cfg) -> None:
    """Refuse a run whose own configuration holds a ``dataset_import`` node.

    The mirror image of :func:`refuse_route_beside_importer`. No build command has such
    a node: a run composes each source's importer from that source's override block.
    One appears when an importer's setting is typed on the command line of the build
    itself (``+dataset_import.raw_files_from=origin``; Hydra refuses the key without the
    ``+`` and suggests it). It composes without a word and no importer is built from it,
    so the run would go on as if nothing had been asked: along the backup route, in that
    example, for a user who believes the publishers alone are read.

    Raises:
        ValueError: Naming the settings found and the two spellings a run does read. By
            their keys only: the value of one of them may be a token.
    """
    node = cfg.get("dataset_import")
    if node is None:
        return
    keys = [f"dataset_import.{key}" for key in node] if isinstance(node, DictConfig) else []
    more = f", +{len(keys) - 3} more" if len(keys) > 3 else ""
    found = f" ({', '.join(keys[:3])}{more})" if keys else ""
    raise ValueError(
        f"The configuration of this run holds a `dataset_import` node{found}, where a run does not read it: every "
        "source's importer is composed from that source's own overrides, so a setting typed as "
        "+dataset_import.<key>=<value> on the command line of a build changes nothing. Write raw_files_from=<route> on "
        "the command line to choose where every source of the run takes its raw files from. Any other setting of the "
        "importers goes, spelled dataset_import.<key>=<value>, inside import_overrides=[...] (pz_planktonzilla, for "
        "every source) or inside the extra_overrides of a registry entry (for that source)."
    )


# The override that names the account ONE source reads the Hub with. A source that sets it
# keeps it: the run's token is only a default for the sources that say nothing.
HF_TOKEN_OVERRIDE = "dataset_import.hf_token"
_NO_ATTRIBUTE = object()


def _names_its_own_token(overrides) -> bool:
    """Whether a source's override block sets (or deletes) the importer's ``hf_token`` itself."""
    return any(str(override).split("=", 1)[0].lstrip("+~") == HF_TOKEN_OVERRIDE for override in overrides)


def hand_over_run_token(importer, token, overrides) -> None:
    """Give ``importer`` the run's ``hf_token``, unless its override block names a token of its own.

    The one rule of both build commands, applied wherever one of them builds an
    importer: the account that pushes is also the one that reads the gated backup,
    whatever ``HF_TOKEN`` holds. The token is set as an ATTRIBUTE of the built importer
    and never appended to ``overrides``, because the blocks are logged. It is handed over
    cleaned, as the Hub client cleans one it finds itself
    (:func:`~planktonzilla.dataset_import.source_backup.clean_token`). A run without a
    token, or with one that cleans to nothing, hands nothing over, and the importer keeps
    what its own config resolved.
    """
    token = source_backup.clean_token(token)
    # Only an importer that HAS the field, holding a token or nothing: the pre-flight
    # and both commands are also driven with stand-ins that have none (a mock's every
    # attribute "exists" and is no token field), and those are left as they are.
    held = getattr(importer, "hf_token", _NO_ATTRIBUTE)
    if token and (held is None or isinstance(held, str)) and not _names_its_own_token(overrides):
        importer.hf_token = token


def import_and_redefine_source(
    entry, *, data_dir, redefiner, num_proc_arg, refresh="reuse", import_overrides=(), importer=None, hf_token=None
):
    """Import one source dataset and return it with taxonomy, IDs and metadata assigned.

    The per-source body of the generation pipeline: compose the importer config,
    instantiate it, build (or reuse) its imagefolder, load that imagefolder as a
    HuggingFace dataset and hand it to ``redefiner.redefine``.

    Resolves ``hydra``, ``os``, ``load_dataset`` and ``logger`` from this module's
    globals, so patching them on this module affects this function too.

    Args:
        entry: One entry of the ``datasets`` table (``name``, ``import_name``,
            ``cleanup``, ``redefiner``, optional ``extra_overrides``).
        data_dir: Root under which each importer namespaces its imagefolder.
        redefiner: The ``RedefineDataset`` instance for this source.
        num_proc_arg: Worker count forwarded to ``redefine``.
        refresh: One of :data:`REFRESH_MODES`.
        import_overrides: Extra Hydra overrides appended to every source's block.
        importer: An importer already instantiated by the caller — ``pz_planktonzilla``
            builds every selected one up front to obtain their sidecar inputs before the
            first import — so it is not composed a second time. ``None`` composes and
            instantiates it here, as ``pz_generate_planktonzilla`` always has.
        hf_token: The run's Hub token, for the importer composed HERE: it is handed to it
            once it is built (:func:`hand_over_run_token`), so ``pz_generate_planktonzilla``
            reads the backup as the account it pushes with. An importer the caller built
            is taken as it is: ``pz_planktonzilla`` has applied the same rule to its own.

    Returns:
        The redefined dataset for this source, splits concatenated.
    """
    dataset_name = entry["name"]
    overrides = build_overrides(
        data_dir,
        entry["import_name"],
        entry["cleanup"],
        entry.get("extra_overrides", []),
        refresh=refresh,
        import_overrides=import_overrides,
    )

    if importer is None:
        refuse_route_beside_importer(dataset_name, overrides)
        import_cfg = hydra.compose(config_name="import_dataset", overrides=overrides)
        dataset_importer = hydra.utils.instantiate(import_cfg.dataset_import)
        hand_over_run_token(dataset_importer, hf_token, overrides)
    else:
        dataset_importer = importer
    imagefolder_dir = Path(dataset_importer.imagefolder_dir)

    # Build-time inputs outside the archive (FREPJ's md5-pinned tables) are needed by
    # redefine() on EVERY run, including one that reuses the imagefolder — the branch below
    # that never calls import_dataset(). So they are obtained here, and first: a dead host
    # fails this source before its multi-GB archive and before anything of it is removed.
    # A source without any returns {} and its redefiner ignores it.
    redefiner.attach_sidecars(dataset_importer.ensure_sidecars())

    # A non-empty imagefolder short-circuits the import below, so a genuine re-import
    # has to clear it first. imagefolder_dir is namespaced by the importer's class
    # name (DatasetImporter.__post_init__), so this cannot reach another source's
    # data. Required because every _prepare_imagefolder except Lensless MERGES into
    # an existing tree, so without the removal a refresh could only ever add files —
    # never drop ones deleted upstream.
    if refresh == "redownload" and imagefolder_dir.exists():
        logger.info(f"╰─ Removing imagefolder {imagefolder_dir} for a full re-import.")
        shutil.rmtree(imagefolder_dir, ignore_errors=True)

    # Reuse the imagefolder only if it holds EVERYTHING the source should import.
    #
    # This asks the importer rather than testing `os.listdir(...)` inline, and the default
    # `imagefolder_is_complete` is exactly that inline test — so every archive-backed
    # source decides as it always did. The difference is for a source whose imagefolder is
    # filled one network fetch at a time (Tara Pacific): an interrupted run leaves it
    # non-empty but PARTIAL, and "non-empty" would carry a fraction of the source into the
    # output as though it were the whole of it. Asking lets that source resume instead.
    if dataset_importer.imagefolder_is_complete():
        num_items = len(os.listdir(imagefolder_dir))
        logger.info(f"╰─ Using existing imagefolder with {num_items} categories in {imagefolder_dir}.")
    else:
        logger.info("╰─ Building imagefolder from the raw dataset.")
        dataset_importer.import_dataset()

    # Resolve the files for each split (accepts the val/validation alias).
    #
    # KNOWN ISSUE (frozen, do NOT "fix"): `root` here is the module-level pyrootutils
    # REPOSITORY root, not `imagefolder_dir`. DatasetImporter.import_dataset runs the
    # same probe rooted at its own imagefolder, so this is a copy-paste slip — but no
    # repo-root train/ or test/ directory exists, so `data_files` is always empty and
    # control always reaches the single-split fallback below. That makes `n_splits`
    # always 1, which makes `original_path` the last TWO path chunks
    # (`_taxonomy_row`). Those values are frozen in the published dataset, and rows
    # rebuilt by a per-source refresh sit beside rows carried over from it, so
    # correcting the probe would make a rebuilt source disagree with the other
    # carried ones. (Splicing is whole-source, keyed on the `dataset` column, so the
    # disagreement is ACROSS sources in one artifact — never two identities for one
    # row.) One consequence remains live: a stray `train/` at the repo root would
    # hijack `data_files` for every source at once.
    split_aliases = {
        "train": ["train"],
        "validation": ["validation", "val"],
        "test": ["test"],
    }
    data_files = {}
    for canonical_split, aliases in split_aliases.items():
        for alias in aliases:
            split_path = root / alias
            if split_path.exists():
                data_files[canonical_split] = str(split_path / "*/[!._]*")
                break

    # No explicit splits: take everything as train. Because of the KNOWN ISSUE above this
    # branch is ALWAYS taken, so it alone decides what every source loads. It used to be a
    # hard-coded depth-2 glob, which matches the flat `<class>/<image>` layout only; on the
    # split layouts lensless and zoolake produce it matched the class DIRECTORIES, resolved
    # zero files, and the load raised. resolve_imagefolder_glob picks the depth that yields
    # files, trying the flat one first so every other source resolves exactly as before.
    if not data_files:
        data_files = {"train": resolve_imagefolder_glob(imagefolder_dir)}

    logger.info("╰─ Loading dataset with the imagefolder loader.")
    dataset = load_dataset("imagefolder", data_files=data_files)

    logger.info("╰─ Assigning taxonomy, IDs and metadata...")
    return redefiner.redefine(
        hf_dataset=dataset,
        dataset_name=dataset_name,
        num_proc=num_proc_arg,
    )


@hydra.main(
    version_base="1.3",
    config_path=str(root / "configs"),
    config_name="generate_planktonzilla.yaml",
)
def main(cfg: DictConfig) -> None:
    """Build, redefine, concatenate and save the full planktonzilla dataset.

    Hydra entry point. For each source dataset in ``cfg.datasets`` it builds the
    imagefolder, assigns the taxonomy, external IDs and API metadata, then
    concatenates everything, drops the corrupt examples and saves the result to
    disk. When ``cfg.push_to_hub`` is set it also pushes the consolidated dataset
    to ``cfg.repo_id`` after the (unconditional) save.
    """

    # Checked before any download or API call: a source wired into cfg.datasets without
    # a recorded license would otherwise only surface hours in, having already written
    # rows we cannot state the terms for.
    constants.validate_license_coverage(d["name"] for d in cfg.datasets)

    taxo_csv_path = (
        cfg.taxonomy_csv_path if cfg.get("taxonomy_csv_path") is not None else str(constants.DEFAULT_TAXONOMY_CSV_FILENAME)
    )
    output_path = Path(cfg.data_dir) / constants.DEFAULT_PLANKTONZILLA_DATASET_NAME
    num_proc_arg = cfg.num_proc if cfg.get("num_proc") is not None else constants.default_num_proc()

    logger.warning(
        "pz_generate_planktonzilla is DEPRECATED and will be removed in the next minor "
        "release. Use `pz_planktonzilla` instead — it creates or updates the dataset "
        "with one command. The equivalent of this run is the bare `pz_planktonzilla`."
    )

    # A value that is no route is refused here, in the words of pz_planktonzilla, and not
    # left to the importers: they would reject it one source at a time, and `false`, `0`
    # or an empty value would not reach them at all (the build would take the default
    # route without a word). null leaves each source its own setting.
    raw_files_from = cfg.get("raw_files_from")
    if raw_files_from is not None and raw_files_from not in source_backup.RAW_FILES_FROM:
        raise ValueError(
            f"raw_files_from must be one of {source_backup.RAW_FILES_FROM} "
            f"(or null: each source's own setting), got {raw_files_from!r}"
        )
    refuse_importer_node_on_the_run(cfg)

    # Unlike pz_planktonzilla, this entry point does not obtain the sources' sidecar inputs
    # up front: each source's redefiner receives them at that source's turn, through the
    # seam below (for the sixteenth entry, hours in on a full build). Kept as is — the
    # command is deprecated; `pz_planktonzilla` is where fail-in-seconds lives.

    # The dataset table now lives in configs/generate_planktonzilla.yaml under `datasets`.
    # Order is preserved exactly: cfg.datasets is iterated in declaration order and
    # concatenation below follows it. `redefiner` is a key into REDEFINERS. Datasets
    # needing a manual .zip download are omitted from the config (kept commented
    # there for reference).
    datasets_configs = {
        d["name"]: {
            "entry": d,
            "redefiner": REDEFINERS[d["redefiner"]](csv_taxonomies_path=taxo_csv_path),
        }
        for d in cfg.datasets
    }

    logger.info(f"Creating Planktonzilla dataset (HF: https://hf.co/{cfg.repo_id}).")
    parts = []

    # Two run-level choices are handed to the importers this entry point builds. Where the
    # raw files come from goes as the last override of each block, so that it wins; left
    # null, nothing is forwarded and every block is the frozen 4-element one. The run's
    # token, when it has one, goes BESIDE the block and never in it (the blocks are
    # logged): the account that pushes is then also the one that reads the gated backup.
    # It is cleaned first, as the Hub client cleans one it finds itself, and the cleaned
    # one is what the importers are given and what the push sends.
    forwarded = {}
    if raw_files_from is not None:
        forwarded["import_overrides"] = [f"dataset_import.raw_files_from={raw_files_from}"]
    given_token = cfg.get("hf_token")
    token = source_backup.clean_token(given_token)
    if token:
        forwarded["hf_token"] = token

    # The inner hydra.compose calls reuse the GlobalHydra that @hydra.main already
    # initialized; the former outer initialize() context manager has been removed.
    for dataset_name, ds_cfg in datasets_configs.items():
        logger.info(f"Start importing dataset «{dataset_name}».")

        parts.append(
            import_and_redefine_source(
                ds_cfg["entry"],
                data_dir=cfg.data_dir,
                redefiner=ds_cfg["redefiner"],
                num_proc_arg=num_proc_arg,
                **forwarded,
            )
        )

    logger.info("Concatenating all imported datasets.")
    ds = concatenate_datasets(parts)

    logger.info("Cleaning up corrupt examples.")
    # With the full dataset ready, we drop the examples whose image is corrupt.
    ds = clean_corrupt_examples_optimized(ds, batch_size=1000, n_jobs=-1)

    logger.info(f"Saving consolidated Planktonzilla dataset to {output_path} (HF repo id: {cfg.repo_id}).")
    ds.save_to_disk(output_path)
    # The report beside the dataset is about the dataset saved there: without this, the one an earlier build left
    # would be read as the report of these rows by the next `pz_planktonzilla base=local`. Imported here because
    # that module imports this one.
    from planktonzilla.planktonzilla_dataset.make_planktonzilla import report_metadata_fetches

    report_metadata_fetches({name: ds_cfg["redefiner"].fetch_report for name, ds_cfg in datasets_configs.items()}, output_path)

    if cfg.get("push_to_hub", False):
        logger.info(f"Pushing consolidated Planktonzilla dataset to HuggingFace Hub as «{cfg.repo_id}».")
        with source_backup.credentials_kept_out(f"Pushing to «{cfg.repo_id}»", (given_token, token)):
            ds.push_to_hub(cfg.repo_id, private=cfg.get("push_as_private", True), token=token)
    else:
        logger.warning("Skipping pushing dataset to HuggingFace Hub, set push_to_hub=True to change this.")

    logger.info("Process completed!")


if __name__ == "__main__":
    main()
