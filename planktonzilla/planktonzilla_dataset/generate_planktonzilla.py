"""
(c) Inria

Build the full planktonzilla dataset from scratch.

For each source dataset it builds the imagefolder with Hydra, assigns the
taxonomy and external IDs from the taxonomy CSV, stamps the source's redistribution
terms (``license`` / ``license_url``, from ``constants.DATASET_LICENSES``), attaches
the metadata its importer extracted (latitude, longitude, depth, temperature, humidity,
date and what else the source records), says what is wrong with those values in
``validation_issues`` without changing them and, at the end, concatenates everything, drops the corrupt examples and saves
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

  - Internet access for the metadata of the sources that keep it outside their archives
    (EcoTaxa, the WHOI IFCB dashboard, Zenodo, ...). Each importer extracts its own
    (``planktonzilla.dataset_import.metadata``) and keeps the table under
    ``<data_dir>/metadata/``, so a later run asks nothing again. A request that still
    fails after its retries stops the build. What the services answered is counted for
    each source (``FetchReport``) and saved beside the output.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path

import hydra
import numpy as np
import orjson
import polars as pl
import pyarrow as pa
import pyrootutils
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

from planktonzilla.dataset_import import source_backup
from planktonzilla.dataset_import.dataset_importer import resolve_imagefolder_glob
from planktonzilla.dataset_import.metadata import ASSUMED_UTC, CONSUMED_KEYS, FetchReport, finite_number
from planktonzilla.planktonzilla_dataset import constants, validation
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
# is used by _flatten_metadata; only redefine() receives the configurable value (num_proc_arg).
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

    Results are cached per resolved path, so a run that builds N ``RedefineDataset`` reads the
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


# Keys of an importer's metadata record that RedefineDataset._flatten_metadata turns into
# consolidated columns. Every OTHER key is source-specific and lands, as one JSON object per
# row, in the `custom_metadata` column (constants.CUSTOM_METADATA_COL).
_CONSUMED_METADATA_KEYS = CONSUMED_KEYS

# How many rows' records are asked of an importer at once. A record is a dict; the largest
# source has 7.4 million rows, which as dicts all at once would not fit in memory.
_METADATA_BATCH = 200_000

# The offset at the end of a time, and what custom_metadata says of a time without one.
_ZONE = r"(Z|[+-]\d{2}(:?\d{2})?)$"
ZONE_NOT_STATED = "not stated"


def _flag_assumed_utc(custom_metadata: str) -> str:
    """``custom_metadata`` saying that the zone of its row's capture time was assumed.

    Unchanged when the source states the zone, as the ``sample_time`` of the IFCB export does.
    """
    extra = orjson.loads(custom_metadata or constants.EMPTY_CUSTOM_METADATA)
    if re.search(_ZONE, str(extra.get("sample_time", ""))[10:]):
        return custom_metadata
    extra["timestamp_timezone"] = ASSUMED_UTC
    return json.dumps(extra, sort_keys=True, ensure_ascii=False)


class RedefineDataset:
    """Assign taxonomy, external IDs and metadata to a source dataset.

    ``redefine`` maps the taxonomy from the CSV lookup, attaches the records the source's
    importer extracted (``DatasetImporter.metadata_for``) and flattens them into the
    consolidated columns, reads capture times from file names, casts to the common schema
    and concatenates the splits.

    The importer is handed to ``redefine`` and never kept: this object is pickled with the
    functions of its ``map`` steps.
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
            "water_temperature",
            "Longitude",
            "ObjID",
            "Depth_max",
            "Depth_min",
            "timestamp",
        ]

        # The metadata requests of the importer last handed to redefine().
        self.fetch_report = FetchReport()

    # _norm and _build_lookup were hoisted to module level as _norm /
    # build_taxonomy_lookup so the re-sync path shares one CSV reader; these keep the
    # former method names working for any external caller.
    _norm = staticmethod(_norm)

    def _build_lookup(self, csv_path):
        """Build the ``(Dataset, Raw_Labels) -> {column: value}`` lookup from the CSV."""
        return build_taxonomy_lookup(csv_path)

    def _add_metadata(self, ds, importer, scratch_dir):
        """Add the ``metadata`` column: each row's record from the importer, as a JSON string.

        The column is written to a file in ``scratch_dir`` and memory-mapped, so it is
        neither held in memory nor copied into the workers of a ``map``. The file is needed
        until the column has been flattened. Runs in this process, and reads the
        importer's table here only: the importer is never sent into a ``map`` step.
        """
        paths = ds.select_columns(["original_path"]).with_format("arrow")
        column_file = Path(scratch_dir) / "metadata.arrow"
        schema = pa.schema([("metadata", pa.string())])
        digest = hashlib.sha256()
        with pa.OSFile(str(column_file), "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            for start in range(0, len(ds), _METADATA_BATCH):
                batch = paths[start : start + _METADATA_BATCH]["original_path"].to_pylist()
                records = [json.dumps(record) for record in importer.metadata_for(batch)]
                for record in records:
                    digest.update(record.encode())
                    digest.update(b"\n")
                writer.write_table(pa.table({"metadata": records}, schema=schema))
        column = Dataset.from_file(str(column_file))
        # By content, not by the temporary name, so that a rerun finds its cached `map`.
        column._fingerprint = digest.hexdigest()[:16]
        return concatenate_datasets([ds, column], axis=1)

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

            # ObjID is the archive's object id; WHOI records the BinID.
            obj = md.get("ObjID") if md.get("ObjID") is not None else md.get("BinID")
            example["ObjID"] = str(obj) if obj not in (None, "") else None

            # A value that is not a number leaves its column null and is quoted in validation_issues.
            issues = []

            def number(field):
                value = md.get(field)
                if value in (None, ""):
                    return None
                if (parsed := finite_number(value)) is None:
                    issues.append(validation.unparsed_issue(field, value))
                    return None
                with np.errstate(over="ignore"):
                    narrow = np.float32(parsed)
                if not np.isfinite(narrow):
                    issues.append(validation.too_large_issue(field, value))
                    return None
                return narrow

            # A source records a single depth or a range.
            if md.get("Depth") not in (None, ""):
                example["Depth_max"] = example["Depth_min"] = number("Depth")
            else:
                example["Depth_max"] = number("Depth_max")
                example["Depth_min"] = number("Depth_min")

            for col in ["Latitude", "water_temperature", "Longitude"]:
                example[col] = number(col)

            ts = md.get("Timestamp")
            example["timestamp"] = None if ts in (None, "") else str(ts)

            # Whatever the source knows that has no consolidated column of its own
            # (sampling context, instrument, where a value comes from) rides along as ONE JSON
            # object, sorted by key so equal content is equal text. Blank values are
            # dropped; a source with nothing to add gets the literal "{}" — never null —
            # so every row can be json.loads()-ed without a null check.
            extra = {k: md[k] for k in sorted(md) if k not in _CONSUMED_METADATA_KEYS and md[k] not in (None, "")}
            # A time of day written without an offset stays so: none is added.
            clock = (example["timestamp"] or "")[10:]
            if clock[:1] in ("T", " ") and not re.search(_ZONE, clock):
                extra.setdefault("timestamp_timezone", ZONE_NOT_STATED)
            example[constants.CUSTOM_METADATA_COL] = json.dumps(extra, sort_keys=True, ensure_ascii=False)
            example[constants.VALIDATION_COL] = json.dumps(issues, ensure_ascii=False)

            return example

        # Declared, not inferred: a first write batch with no value in a column would
        # type it `null`, and the first later batch that has one would fail. The order is
        # the order `extract` adds the columns in.
        added = {c: Value("string" if c in ("ObjID", "timestamp") else "float32") for c in self.metadata_cols_final}
        text = {constants.CUSTOM_METADATA_COL: Value("string"), constants.VALIDATION_COL: Value("string")}
        features = Features({**ds.features, **added, **text})
        ds = ds.map(extract, desc="Flattening metadata", num_proc=num_proc, features=features)
        return ds.remove_columns("metadata")

    def _apply_path_timestamps(self, ds, dataset_name):
        """Fill or refine ``timestamp`` from the capture time encoded in the file name.

        Runs for every source whose importer has ``file_name_timestamps`` true, which is
        the default: it is the only timestamp path that costs no request, and a source is
        covered by virtue of its imager's naming convention. That is what makes it
        automatic for a source added later.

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
        custom = None
        if constants.CUSTOM_METADATA_COL in order:
            column = ds.select_columns([constants.CUSTOM_METADATA_COL]).with_format("arrow")[:]
            custom = column[constants.CUSTOM_METADATA_COL].to_pylist()
        flagged = 0

        merged, outcomes, patterns = [], Counter(), Counter()
        for row, (path, current) in enumerate(zip(paths, recorded)):
            derived, pattern = extract_path_timestamp(path)
            value, outcome = merge_timestamp(current, derived)
            # An epoch is UTC by definition; the other names state no zone.
            if custom is not None and outcome in ("filled", "refined") and pattern != "spc-epoch-us":
                flagged_row = _flag_assumed_utc(custom[row])
                flagged += flagged_row != custom[row]
                custom[row] = flagged_row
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
        if flagged:
            ds = ds.remove_columns(constants.CUSTOM_METADATA_COL).add_column(constants.CUSTOM_METADATA_COL, custom)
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
            constants.VALIDATION_COL,
            *constants.LICENSE_COLS,
            *self.ID_STR_COLS,
            *self.ID_NUM_COLS,
        ]
        for c in string_cols:
            if c in features:
                features[c] = Value("string")

        if "plankton" in features:
            features["plankton"] = Value("bool")

        for c in ["Latitude", "Longitude", "water_temperature", "Depth_max", "Depth_min"]:
            if c in features:
                features[c] = Value("float32")

        return ds.cast(features)

    def redefine(self, hf_dataset, dataset_name, num_proc, *, importer):
        """Assign taxonomy, IDs and metadata to every split and concatenate them.

        Args:
            hf_dataset: The source's imagefolder as a ``DatasetDict``.
            dataset_name: The source's registry name.
            num_proc: Worker count of the taxonomy pass.
            importer: The source's importer, whose ``ensure_metadata`` has run.
        """
        self.fetch_report = importer.fetch_report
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

            # Beside the dataset's own cache files: the system's temporary directory may be RAM.
            beside = Path(ds.cache_files[0]["filename"]).parent if ds.cache_files else None
            with tempfile.TemporaryDirectory(dir=beside) as scratch_dir:
                ds = self._flatten_metadata(self._add_metadata(ds, importer, scratch_dir))
            if importer.file_name_timestamps:
                ds = self._apply_path_timestamps(ds, dataset_name)

            if "label" in ds.column_names:
                ds = ds.remove_columns("label")

            ds = ds.cast_column("image", Image(decode=True))
            ds = self._cast_scalar_types(ds)
            ds = validation.add_validation_issues(ds, where=split, check_file_date=importer.file_name_timestamps)

            parts.append(ds)

        return concatenate_datasets(parts)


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
    HuggingFace dataset and hand it to ``redefiner.redefine``. The importer's metadata
    table is extracted on the way if it is not on disk yet, a reused imagefolder included.

    Resolves ``hydra``, ``os``, ``load_dataset`` and ``logger`` from this module's
    globals, so patching them on this module affects this function too.

    Args:
        entry: One entry of the ``datasets`` table (``name``, ``import_name``,
            ``cleanup``, optional ``extra_overrides``).
        data_dir: Root under which each importer namespaces its imagefolder.
        redefiner: The ``RedefineDataset`` that assigns taxonomy and metadata.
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

    # Build-time inputs outside the archive (FREPJ's md5-pinned tables, the Tara Pacific
    # manifests) are needed on EVERY run, including one that reuses the imagefolder. So
    # they are obtained here, and first: a dead host fails this source before its multi-GB
    # archive and before anything of it is removed. A source without any returns {}.
    dataset_importer.ensure_sidecars()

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
        # import_dataset() extracts the metadata; a reused imagefolder skips it. A source
        # whose records are in its raw files fetches those again, and they are removed
        # again as after an import.
        # A table that is not there yet may be what an earlier run failed on, before it
        # removed its raw files: they are removed once the table is written.
        extracting = not dataset_importer.metadata_table_is_current()
        had_raw_files = getattr(dataset_importer, "extracted_dirs", None) is not None
        dataset_importer.ensure_metadata(refresh=refresh == "redownload")
        if extracting or (not had_raw_files and getattr(dataset_importer, "extracted_dirs", None) is not None):
            dataset_importer.cleanup()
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
        importer=dataset_importer,
    )


@hydra.main(
    version_base="1.3",
    config_path=str(root / "configs"),
    config_name="generate_planktonzilla.yaml",
)
def main(cfg: DictConfig) -> None:
    """Build, redefine, concatenate and save the full planktonzilla dataset.

    Hydra entry point. For each source dataset in ``cfg.datasets`` it builds the
    imagefolder, assigns the taxonomy, external IDs and metadata, then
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
    # up front: each importer obtains them at that source's turn, through the
    # seam below (for the sixteenth entry, hours in on a full build). Kept as is — the
    # command is deprecated; `pz_planktonzilla` is where fail-in-seconds lives.

    # The dataset table now lives in configs/generate_planktonzilla.yaml under `datasets`.
    # Order is preserved exactly: cfg.datasets is iterated in declaration order and
    # concatenation below follows it. Datasets
    # needing a manual .zip download are omitted from the config (kept commented
    # there for reference).
    datasets_configs = {
        d["name"]: {
            "entry": d,
            "redefiner": RedefineDataset(csv_taxonomies_path=taxo_csv_path),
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
