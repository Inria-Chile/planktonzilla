"""
(c) Inria

Per-image metadata of the sources whose images are (or can be matched to) EcoTaxa objects.

Every mixin here overrides :meth:`MetadataExtractor.extract_metadata` and yields one
record per image of the imagefolder, keyed by the file stem. ``ObjID`` is always the
archive's own id (the stem), as in the published dataset; the id EcoTaxa uses today goes
under ``ecotaxa_objid``.

* ``zooscan``, ``uvp6net``, ``flowcamnet``: the file stem is an EcoTaxa object id from
  before EcoTaxa renumbered its objects. ``GET /api/migrated_ids`` maps it to today's id,
  which is looked up in the manifest of the project (``POST /api/object_set/{id}/query``).
* ``planktoscope``: the file stem is the object's ``orig_id`` in project 15535.
* ``zoocamnet``: the archive's measurements are matched to those of the PELGAS ZooCAM
  deposit (SEANOE 94040). Only about half of the images are part of that deposit.
* ``isiisnet``: the archive's measurements are matched to those of the public ISIIS
  VISUFRONT projects 3364, 3846 and 3909.

Only the columns named below are ever requested: the projects also hold the names of
operators and annotators, which are never asked for, and morphometric and grey-level
columns, which are only used to match images and are not copied.

The sources do not state the time zone of their capture times; they are yielded without one,
so that :func:`~planktonzilla.dataset_import.metadata.normalise_record` writes them as UTC
and records ``timestamp_timezone``.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import polars as pl

from planktonzilla.dataset_import import ecotaxa_client
from planktonzilla.dataset_import.metadata import (
    MetadataContext,
    MetadataError,
    MetadataExtractor,
    discard_if_unreadable,
)
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# migrated_ids answers 502 to URLs of about 8 000 characters, which 800 ids reach.
MIGRATED_BATCH = 700
WINDOW_SIZE = 20_000

# What Zooprocess and the EcoTaxa uploaders write where nothing was measured.
_PLACEHOLDERS = frozenset({"", "nan", "none", "na", "n/a", "null", "unknown", "99999", "999999"})

# The columns asked of every project, and the name each one gets here.
_OBJECT_FIELDS = (
    ("obj.orig_id", "orig_id"),
    ("obj.latitude", "latitude"),
    ("obj.longitude", "longitude"),
    ("obj.objdate", "objdate"),
    ("obj.objtime", "objtime"),
    ("obj.depth_min", "depth_min"),
    ("obj.depth_max", "depth_max"),
)


def _value(value):
    """A free-column value, or None for a placeholder."""
    if isinstance(value, str):
        value = value.strip()
        return None if value.lower() in _PLACEHOLDERS else value
    return value


def _number(value) -> float | None:
    value = _value(value)
    return None if value is None else float(value)


def _timestamp(date: str | None, time: str | None) -> str | None:
    """``YYYY-MM-DD``, or ``YYYY-MM-DDTHH:MM:SS`` (no zone: none is stated) when there is a time of day."""
    if not date:
        return None
    if not time:
        return datetime.strptime(date, "%Y-%m-%d").date().isoformat()
    return datetime.strptime(f"{date} {time[:8]}", "%Y-%m-%d %H:%M:%S").isoformat()


def _write_json_gz(path: Path, payload) -> None:
    """Write atomically, so that an interrupted run never leaves a short file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)


def _read_json_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _json(response, url: str):
    try:
        return response.json()
    except ValueError as e:
        raise MetadataError(f"{url[:200]} answered something that is not JSON: {e}") from e


class _EcoTaxaBase(MetadataExtractor):
    """Reading EcoTaxa: project columns, manifests and the old-to-new id map."""

    ecotaxa_window: ClassVar[int] = WINDOW_SIZE

    def _image_stems(self, context: MetadataContext) -> Counter:
        """``{stem: number of images that have it}``, in stem order."""
        stems = Counter(sorted(self.metadata_key(path) for path in context.image_paths()))
        if not stems:
            raise MetadataError(f"{type(self).__name__}: no image under {self.imagefolder_dir}")
        return stems

    def _project_columns(self, context: MetadataContext, project_id: int, sample: tuple, acquisition: tuple) -> list:
        """``(field, name)`` of the named free columns, which the query only takes by storage code.

        An unknown field is silently dropped by the service, so a name the project does
        not declare is an error here rather than a shifted column later.
        """
        path = context.cache_dir / f"project_{project_id}.json.gz"
        if context.refresh or not path.exists():
            url = ecotaxa_client.project_url(project_id)
            project = _json(context.request("get", url), url)
            _write_json_gz(path, {k: project.get(k) or {} for k in ("sample_free_cols", "acquisition_free_cols")})
        codes = _read_json_gz(path)

        fields = []
        for prefix, table, names in (("sam", "sample_free_cols", sample), ("acq", "acquisition_free_cols", acquisition)):
            for name in names:
                if name not in codes[table]:
                    raise MetadataError(f"EcoTaxa project {project_id} has no column «{name}» in {table}")
                fields.append((f"{prefix}.{codes[table][name]}", name))
        return fields

    def _manifest(self, context: MetadataContext, project_id: int, specs: list):
        """Yield every object of a project as ``{name: value, "_objid": ..., "_acquisid": ...}``.

        The windows are cached under ``context.cache_dir``; a run that was interrupted
        asks only for the missing ones.
        """
        fields = ",".join(field for field, _ in specs)
        names = [name for _, name in specs]
        size = self.ecotaxa_window
        digest = hashlib.sha256(f"{fields}|{size}".encode()).hexdigest()[:12]
        directory = context.cache_dir / f"manifest_{project_id}_{digest}"
        if context.refresh:
            shutil.rmtree(directory, ignore_errors=True)

        def window(start: int) -> Path:
            path = directory / f"{start}.json.gz"
            if path.exists():
                return path
            url = ecotaxa_client.query_url(project_id, fields=fields, window_start=start, window_size=size)
            payload = _json(context.request("post", url, json={}, timeout=600), url)
            details, ids = payload.get("details"), payload.get("object_ids")
            if details is None or ids is None or "total_ids" not in payload or len(details) != len(ids):
                raise MetadataError(f"EcoTaxa project {project_id}: malformed answer for the window at {start}")
            if any(len(detail) != len(names) for detail in details):
                raise MetadataError(
                    f"EcoTaxa project {project_id} returned {len(details[0])} values for {len(names)} fields: "
                    f"it silently drops the fields it does not know ({fields})"
                )
            acquisitions = payload.get("acquisition_ids") or [None] * len(ids)
            _write_json_gz(path, {"total": payload["total_ids"], "ids": ids, "acq": acquisitions, "details": details})
            return path

        first = _read_json_gz(window(0))
        total = int(first["total"])
        starts = range(0, total, size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=context.workers) as executor:
            paths = list(executor.map(window, starts))

        seen: set = set()
        for path in paths:
            page = _read_json_gz(path)
            if int(page["total"]) != total:
                shutil.rmtree(directory, ignore_errors=True)
                raise MetadataError(f"EcoTaxa project {project_id} changed while it was read; run the extraction again")
            for objid, acquisid, detail in zip(page["ids"], page["acq"], page["details"]):
                seen.add(objid)
                row = dict(zip(names, detail))
                row["_objid"], row["_acquisid"] = objid, acquisid
                yield row
        if len(seen) != total:
            shutil.rmtree(directory, ignore_errors=True)
            raise MetadataError(f"EcoTaxa project {project_id} promised {total} objects but returned {len(seen)}")

    def _migrated_ids(self, context: MetadataContext, old_ids: list[str]) -> dict[str, int]:
        """``{old object id: today's object id}``; an id the service does not know is absent."""
        directory = context.cache_dir / "migrated_ids"
        batches = [old_ids[i : i + MIGRATED_BATCH] for i in range(0, len(old_ids), MIGRATED_BATCH)]

        def fetch(batch: list[str]) -> Path:
            joined = ",".join(batch)
            path = directory / f"{hashlib.sha256(joined.encode()).hexdigest()[:20]}.json.gz"
            if context.refresh or not path.exists():
                # The commas are written as they are: percent-encoded, the URL is too long (414).
                url = f"{ecotaxa_client.API_BASE}/migrated_ids?objects={joined}"
                payload = _json(context.request("get", url), url)
                if not isinstance(payload.get("objects"), dict):
                    raise MetadataError(f"migrated_ids answered without an «objects» map: {str(payload)[:200]}")
                _write_json_gz(path, payload["objects"])
            return path

        mapping: dict[str, int] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=context.workers) as executor:
            for path in executor.map(fetch, batches):
                mapping.update({str(old): int(new) for old, new in _read_json_gz(path).items()})
        return mapping

    def _pixel_sizes(self, context: MetadataContext, acquisition_ids: set, column: str) -> dict[int, float]:
        """``column`` of the process record of each acquisition (a process has its acquisition's id).

        The object query cannot return process columns, so there is one request per
        acquisition. A 404 means EcoTaxa holds no process record.
        """
        directory = context.cache_dir / "process"

        def fetch(acquisid: int):
            path = directory / f"{acquisid}.json.gz"
            if context.refresh or not path.exists():
                url = f"{ecotaxa_client.API_BASE}/process/{acquisid}"
                response = context.request("get", url, ok_statuses=(200, 404))
                columns = _json(response, url).get("free_columns", {}) if response.status_code == 200 else {}
                _write_json_gz(path, {column: columns.get(column)})
            return acquisid, _number(_read_json_gz(path).get(column))

        with concurrent.futures.ThreadPoolExecutor(max_workers=context.workers) as executor:
            return {acquisid: size for acquisid, size in executor.map(fetch, sorted(acquisition_ids)) if size is not None}


class _EcoTaxaProjectMetadata(_EcoTaxaBase):
    """One EcoTaxa project holding the source's images.

    Class attributes say which project, which sample and acquisition columns are copied,
    and how much of the date, time, position and depth it records can be taken as is.
    """

    column_placeholders: ClassVar[dict[str, frozenset]] = {}
    ecotaxa_project: ClassVar[int]
    sample_columns: ClassVar[tuple[str, ...]] = ()
    acquisition_columns: ClassVar[tuple[str, ...]] = ()
    # EcoTaxa name -> record key, where the bare name would be ambiguous.
    renamed_columns: ClassVar[dict[str, str]] = {}
    # (process column, record key) of the pixel size, when no acquisition column holds it.
    pixel_column: ClassVar[tuple[str, str] | None] = None
    # What turns the recorded pixel size into the unit of its record key.
    pixel_scale: ClassVar[float] = 1
    position_note: ClassVar[str] = "recorded per sample"
    depth_note: ClassVar[str] = "depth range recorded for the sample"
    # How objects are found: through migrated_ids, or by their orig_id.
    by_orig_id: ClassVar[bool] = False

    def _time_of_day(self, objtime: str | None) -> tuple[str | None, str]:
        """The time of day to put in the timestamp, and what ``timestamp_source`` says."""
        if not objtime:
            return None, "EcoTaxa objdate"
        return objtime, "EcoTaxa objdate and objtime; time zone not stated by the source, written as UTC"

    def extract_metadata(self, context: MetadataContext):
        """Yield one record per image, with what the EcoTaxa project records about its object."""
        project = self.ecotaxa_project
        stems = self._image_stems(context)
        specs = [*_OBJECT_FIELDS, ("acq.instrument", "instrument")]
        specs += self._project_columns(context, project, self.sample_columns, self.acquisition_columns)

        if self.by_orig_id:
            wanted = {stem: [stem] for stem in stems}
        else:
            if odd := [stem for stem in stems if not stem.isdigit()]:
                raise MetadataError(f"{type(self).__name__}: {len(odd)} file names are not object ids, e.g. «{odd[0]}»")
            mapping = self._migrated_ids(context, list(stems))
            wanted = {}
            for old, new in mapping.items():
                wanted.setdefault(new, []).append(old)
            logger.info(f"{type(self).__name__}: migrated_ids knows {len(mapping):,} of {len(stems):,} object ids.")

        key = "orig_id" if self.by_orig_id else "_objid"
        found: dict = {}
        objects: Counter = Counter()
        ambiguous: set = set()
        for row in self._manifest(context, project, specs):
            for stem in wanted.get(row[key], ()):
                objects[stem] += 1
                previous = found.setdefault(stem, row)
                # The same orig_id on two objects: usable only if both say the same.
                if previous is not row and any(previous[n] != row[n] for _, n in _OBJECT_FIELDS):
                    ambiguous.add(stem)
        # A file name held by more images than EcoTaxa has objects of that name: which
        # image an object is cannot be told.
        ambiguous |= {stem for stem in found if stems[stem] > objects[stem]}
        for stem in ambiguous:
            del found[stem]
        if not found:
            raise MetadataError(f"{type(self).__name__}: no image matches an object of EcoTaxa project {project}")
        logger.info(
            f"{type(self).__name__}: {len(found):,} of {len(stems):,} images found in EcoTaxa project {project}; "
            f"{len(ambiguous):,} left out as ambiguous."
        )

        pixels = {}
        if self.pixel_column:
            acquisitions = {row["_acquisid"] for row in found.values() if row["_acquisid"]}
            pixels = self._pixel_sizes(context, acquisitions, self.pixel_column[0])

        for stem in stems:
            row = found.get(stem)
            record = {"ObjID": stem}
            if row is not None:
                record.update(self._record(row))
                if objects[stem] > 1:
                    del record["ecotaxa_objid"]
                if self.pixel_column and row["_acquisid"] in pixels:
                    size = pixels[row["_acquisid"]] * self.pixel_scale
                    record[self.pixel_column[1]] = round(size, 4)
            yield stem, record

    def _record(self, row: dict) -> dict:
        source = f"EcoTaxa project {self.ecotaxa_project}"
        record = {"ecotaxa_objid": row["_objid"], "ecotaxa_project": self.ecotaxa_project}
        if not self.by_orig_id:
            record["ecotaxa_orig_id"] = row["orig_id"]

        latitude, longitude = _number(row["latitude"]), _number(row["longitude"])
        if latitude is not None and longitude is not None:
            record.update(Latitude=latitude, Longitude=longitude, position_source=f"{source}, {self.position_note}")
        depth_min, depth_max = _number(row["depth_min"]), _number(row["depth_max"])
        if depth_min is not None or depth_max is not None:
            record.update(Depth_min=depth_min, Depth_max=depth_max, depth_source=f"{source}, {self.depth_note}")

        if row["objdate"]:
            time, note = self._time_of_day(row["objtime"])
            record.update(Timestamp=_timestamp(row["objdate"], time), timestamp_source=note)
            if row["objtime"] and not time:
                record["ecotaxa_objtime"] = row["objtime"]

        for name in ("instrument", *self.sample_columns, *self.acquisition_columns):
            value = _value(row[name])
            if value in self.column_placeholders.get(name, ()):
                value = None
            record[self.renamed_columns.get(name, name)] = value
        return record


class ZooScanEcoTaxaMetadata(_EcoTaxaProjectMetadata):
    """ZooScanNet: EcoTaxa project 1040 ``_Zooscan_Reference``."""

    ecotaxa_project = 1040
    metadata_urls: ClassVar[tuple[str, ...]] = (ecotaxa_client.project_url(1040),)
    sample_columns = (
        "ship",
        "program",
        "stationid",
        "bottomdepth",
        "net_type",
        "net_mesh",
        "net_surf",
        "zmax",
        "zmin",
        "tot_vol",
        "tow_type",
        "tow_nb",
        "duration",
        "ship_speed",
        "nb_jar",
        "tot_vol_qc",
        "depth_qc",
        "sample_qc",
    )
    acquisition_columns = ("min_mesh", "max_mesh", "sub_part", "sub_method", "hardware", "software", "scan_date")
    renamed_columns: ClassVar[dict[str, str]] = {
        "software": "acquisition_software",
        "net_type": "sampling_gear",
        "net_mesh": "net_mesh_um",
        "net_surf": "net_surface",
        "tot_vol": "total_volume",
        "tot_vol_qc": "total_volume_qc",
        "tow_nb": "tow_number",
        "duration": "net_duration",
    }
    pixel_column = ("particle_pixel_size_mm", "pixel_size_um")
    pixel_scale = 1000
    # This project also writes 999 and 9999 where nothing was noted. Per column, because
    # elsewhere either number could be a measurement.
    column_placeholders: ClassVar[dict[str, frozenset]] = dict.fromkeys(
        ("ship", "bottomdepth", "tot_vol", "duration", "ship_speed", "nb_jar", "max_mesh", "zmax", "zmin"),
        frozenset({"999", "9999"}),
    )

    def _record(self, row):
        record = super()._record(row)
        # The depths of the object carry the same placeholders as the sample's columns.
        for key in ("Depth_min", "Depth_max"):
            if record.get(key) in (999, 9999):
                record[key] = None
        return record

    def _time_of_day(self, objtime):
        # Nearly every sample of the project says 12:00:00: entered where no time was noted.
        # A few whole acquisitions say 00:00:00, read the same way.
        if objtime in ("12:00:00", "00:00:00"):
            return None, f"EcoTaxa objdate; the recorded time {objtime} is taken for a placeholder"
        return super()._time_of_day(objtime)


class FlowCamEcoTaxaMetadata(_EcoTaxaProjectMetadata):
    """FlowCamNet: EcoTaxa project 3097 ``_Flowcam_Reference``."""

    ecotaxa_project = 3097
    metadata_urls: ClassVar[tuple[str, ...]] = (ecotaxa_client.project_url(3097),)
    # "project" is the sampling campaign of the sample.
    sample_columns = ("project", "ship", "samplinggear", "barcode", "volconc", "volpump")
    acquisition_columns = (
        "magnification",
        "serialno",
        "mode",
        "flow_cell_type",
        "celltype",
        "fluid_volume_imaged",
        "min_esd",
        "max_esd",
        "software",
    )
    renamed_columns: ClassVar[dict[str, str]] = {
        "project": "sampling_project",
        "mode": "acquisition_mode",
        "software": "acquisition_software",
        "samplinggear": "sampling_gear",
        "serialno": "instrument_serial_number",
        "barcode": "sample_barcode",
    }
    pixel_column = ("pixel", "pixel_size_um")

    def _time_of_day(self, objtime):
        # objtime runs from 00:00 to about 00:20 throughout the project: the time into the
        # FlowCam run, not the time of day the water was sampled.
        return None, "EcoTaxa objdate; objtime is the time elapsed in the FlowCam run"


class UVP6EcoTaxaMetadata(_EcoTaxaProjectMetadata):
    """UVP6Net: EcoTaxa project 4591 ``_UVP6_Reference``."""

    ecotaxa_project = 4591
    metadata_urls: ClassVar[tuple[str, ...]] = (ecotaxa_client.project_url(4591),)
    sample_columns = (
        "profileid",
        "cruise",
        "ship",
        "stationid",
        "bottomdepth",
        "winddir",
        "windspeed",
        "seastate",
        "nebuloussness",
        "yoyo",
        "sampletype",
        "integrationtime",
        "argoid",
    )
    acquisition_columns = ("sn", "volimage", "aa", "exp", "pixel", "gain", "threshold")
    renamed_columns: ClassVar[dict[str, str]] = {"sn": "instrument_serial_number"}
    position_note = "recorded per profile or deployment"
    depth_note = "depth recorded for the object"

    def _record(self, row):
        record = super()._record(row)
        # Some acquisitions give the pixel in mm (0.073), others in µm (73).
        size = _number(record.pop("pixel", None))
        if size is not None:
            record["pixel_size_um"] = round(size * 1000, 3) if size < 1 else size
        return record


class PlanktoScopeEcoTaxaMetadata(_EcoTaxaProjectMetadata):
    """PlanktoScope reference set: EcoTaxa project 15535, matched on ``orig_id``."""

    ecotaxa_project = 15535
    metadata_urls: ClassVar[tuple[str, ...]] = (ecotaxa_client.project_url(15535),)
    # The file names carry dates from unset or unrelated clocks.
    file_name_timestamps: ClassVar[bool] = False
    by_orig_id = True
    sample_columns = (
        "project",
        "ship",
        "sampling_gear",
        "concentrated_sample_volume",
        "total_volume",
        "dilution_factor",
        "gear_net_opening",
        "speed_through_water",
    )
    acquisition_columns = (
        "instrument_id",
        "celltype",
        "minimum_mesh",
        "maximum_mesh",
        "imaged_volume",
        "magnification",
        "camera",
        "software",
        "local_datetime",
    )
    renamed_columns: ClassVar[dict[str, str]] = {"project": "sampling_project", "software": "acquisition_software"}
    pixel_column = ("pixel", "pixel_size_um")


def _archive_features(context: MetadataContext, folder: str, columns: list[str]) -> pl.DataFrame:
    """``features_native.csv.gz`` of the archive, ``objid`` as text and the measurements as floats."""
    root = context.extracted_dirs()
    roots = [Path(r) for r in (root if isinstance(root, (list, tuple)) else [root])]
    matches = [p for r in roots for p in (r / folder / "features_native.csv.gz", r / "features_native.csv.gz") if p.exists()]
    if not matches:
        raise MetadataError(f"{folder}/features_native.csv.gz is not among the extracted files")
    frame = pl.read_csv(matches[0], columns=["objid", *columns], infer_schema_length=0)
    return frame.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in columns])


class ZooCAMPelgasMetadata(_EcoTaxaBase):
    """ZooCamNet, matched to the PELGAS ZooCAM deposit (SEANOE 94040, EcoTaxa project 7919).

    The two deposits number their objects differently, so an image is matched on nine
    measurements, and only when exactly one object of each side has them.
    """

    def metadata_needs_raw_download(self) -> bool:
        """The images are matched on the measurements in the archive."""
        return self._raw_files_are_gone()

    PELGAS_URL: ClassVar[str] = "https://www.seanoe.org/data/00828/94040/data/101092.tsv"
    metadata_urls: ClassVar[tuple[str, ...]] = (PELGAS_URL,)

    # (measurement, decimals it is compared at)
    MATCHED: ClassVar[tuple] = (
        ("area", 0),
        ("area_exc", 0),
        ("sumgrey", 0),
        ("mingrey", 0),
        ("maxgrey", 0),
        ("modegreyobjet", 0),
        ("sigmagrey", 2),
        ("meangreyobjet", 2),
        ("perim", 2),
    )
    CONTEXT: ClassVar[dict[str, str]] = {
        "object_id": "pelgas_object_id",
        "objid": "ecotaxa_objid",
        "sample_id": "sample_id",
        "sample_ship": "ship",
        "sample_campaign": "cruise",
        "sample_station": "stationid",
        "sample_depth": "bottomdepth",
        "sample_device": "sampling_gear",
        "sample_fishingvolume": "total_volume",
        "sample_sub_part": "sub_part",
        "process_resolution_camera_micron_par_pixel": "pixel_size_um",
    }

    def extract_metadata(self, context: MetadataContext):
        """Yield one record per image; those found in the PELGAS deposit carry its context."""
        stems = self._image_stems(context)
        names = [name for name, _ in self.MATCHED]
        keys = [pl.col(name).round(decimals).alias(f"k_{name}") for name, decimals in self.MATCHED]
        key_names = [f"k_{name}" for name in names]

        ours = _archive_features(context, "ZooCamNet", names).with_columns(keys).drop(names).drop_nulls()

        tsv = context.download(self.PELGAS_URL, "pelgas_zoocam_101092.tsv")
        wanted = [
            *self.CONTEXT,
            "object_lat",
            "object_lon",
            "object_date",
            "object_time",
            "object_depth_min",
            "object_depth_max",
        ]
        with discard_if_unreadable(tsv):
            theirs = (
                pl.scan_csv(tsv, separator="\t", infer_schema_length=0, quote_char=None)
                .select([*wanted, *(pl.col(f"object_{name}").cast(pl.Float64, strict=False).alias(name) for name in names)])
                .with_columns(keys)
                .drop(names)
                .drop_nulls(key_names)
                .collect()
            )

        theirs = theirs.rename({"objid": "pelgas_objid"})
        joined = ours.join(theirs, on=key_names, how="inner").drop(key_names)
        # Exactly one PELGAS row for the image, and no other image claiming that row.
        joined = joined.filter((pl.len().over("objid") == 1) & (pl.len().over("object_id") == 1))
        found = {row["objid"]: row for row in joined.iter_rows(named=True)}
        if not set(found).intersection(stems):
            raise MetadataError(f"{type(self).__name__}: no image matches an object of the PELGAS deposit")
        logger.info(f"{type(self).__name__}: {len(set(found).intersection(stems)):,} of {len(stems):,} images found.")

        for stem in stems:
            record = {"ObjID": stem}
            if stem in found:
                record.update(self._record(found[stem]))
            yield stem, record

    def _record(self, row: dict) -> dict:
        source = "PELGAS ZooCAM deposit (SEANOE 94040), matched on image measurements"
        record = {key: _value(row["pelgas_objid" if column == "objid" else column]) for column, key in self.CONTEXT.items()}
        record["metadata_match"] = source
        # The keys other sources share keep their type: an integer id, a number of micrometres.
        record["ecotaxa_objid"] = int(record["ecotaxa_objid"]) if record["ecotaxa_objid"] is not None else None
        record["pixel_size_um"] = _number(record["pixel_size_um"])
        if record["sampling_gear"] is not None:
            record["sampling_gear"] = record["sampling_gear"].replace("Âµ", "µ")  # double-encoded in the deposit
        latitude, longitude = _number(row["object_lat"]), _number(row["object_lon"])
        if latitude is not None and longitude is not None:
            record.update(Latitude=latitude, Longitude=longitude, position_source=f"{source}; recorded per sample")
        depth_min, depth_max = _number(row["object_depth_min"]), _number(row["object_depth_max"])
        if depth_min is not None and depth_max is not None and depth_max < depth_min:
            depth_max = None  # two hauls of the deposit record -0.3 m below a start at 0 m
        if depth_min is not None or depth_max is not None:
            record.update(Depth_min=depth_min, Depth_max=depth_max, depth_source=f"{source}; net haul depth range")
        if date := _value(row["object_date"]):
            date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
            time = _value(row["object_time"])
            # The deposit writes 0 where no time was noted (every PELGAS2017 sample).
            if time and time.strip("0"):
                time = time.zfill(6)
                record["Timestamp"] = _timestamp(date, f"{time[:2]}:{time[2:4]}:{time[4:6]}")
                record["timestamp_source"] = f"{source}; recorded per sample, time zone not stated, written as UTC"
            else:
                record["Timestamp"] = _timestamp(date, None)
                record["timestamp_source"] = f"{source}; date recorded per sample, no time of day"
        return record


class ISIISEcoTaxaMetadata(_EcoTaxaBase):
    """ISIISNet, matched to the ISIIS VISUFRONT projects on EcoTaxa (3364, 3846, 3909).

    The object ids differ, so an image is matched on its area, convex area and first Hu
    moment, and confirmed on its perimeter and centroid.
    """

    def metadata_needs_raw_download(self) -> bool:
        """The images are matched on the measurements in the archive."""
        return self._raw_files_are_gone()

    PROJECTS: ClassVar[tuple[int, ...]] = (3364, 3846, 3909)
    metadata_urls: ClassVar[tuple[str, ...]] = tuple(ecotaxa_client.project_url(p) for p in (3364, 3846, 3909))

    MEASURED: ClassVar[tuple[str, ...]] = ("area", "convex_area", "perimeter", "moments_hu-0", "centroid-0", "centroid-1")
    # Sensor readings of the vehicle, joined to each object by the project's authors.
    SENSORS: ClassVar[dict[str, str]] = {
        "salinity": "salinity",
        "pressure": "pressure",
        "fluoro": "fluorescence",
        "oxygen": "oxygen",
        "irrandiance": "irradiance",
    }

    def extract_metadata(self, context: MetadataContext):
        """Yield one record per image; matched ones carry the time, place and sensor values."""
        stems = self._image_stems(context)
        ours = _archive_features(context, "ISIISNet", list(self.MEASURED))
        ours = ours.filter(pl.col("objid").is_in(stems)).with_columns(pl.col("moments_hu-0").round(9).alias("hu"))

        measured = list(self.MEASURED)
        sensors = ["temp", *self.SENSORS]
        specs = [*_OBJECT_FIELDS, *((f"fre.{name}", name) for name in (*measured, *sensors))]
        schema = {
            "eid": pl.Int64,
            "project": pl.Int64,
            **{name: pl.String for name in ("orig_id", "objdate", "objtime")},
            **{name: pl.Float64 for name in ("latitude", "longitude", "depth_min", "depth_max", *measured, *sensors)},
        }

        def match(rows: list) -> pl.DataFrame:
            columns = {name: [row[name] for row in rows] for name in ("orig_id", "objdate", "objtime")}
            columns["eid"] = [row["_objid"] for row in rows]
            columns["project"] = [row["_project"] for row in rows]
            for name, dtype in schema.items():
                if dtype == pl.Float64:
                    columns[name] = [_number(row[name]) for row in rows]
            theirs = pl.DataFrame(columns, schema=schema).with_columns(pl.col("moments_hu-0").round(9).alias("hu"))
            joined = ours.join(theirs.drop("moments_hu-0"), on=["area", "convex_area", "hu"], how="inner", suffix="_e")
            return joined.filter(
                ((pl.col("perimeter") - pl.col("perimeter_e")).abs() < 1e-5)
                & ((pl.col("centroid-0") - pl.col("centroid-0_e")).abs() < 0.01)
                & ((pl.col("centroid-1") - pl.col("centroid-1_e")).abs() < 0.01)
            ).drop("hu", *measured, "perimeter_e", "centroid-0_e", "centroid-1_e")

        matches = []
        for project in self.PROJECTS:
            rows = []
            for row in self._manifest(context, project, specs):
                row["_project"] = project
                rows.append(row)
                if len(rows) >= 100_000:
                    matches.append(match(rows))
                    rows = []
            if rows:
                matches.append(match(rows))

        joined = pl.concat(matches) if matches else pl.DataFrame()
        found: dict = {}
        if joined.height:
            # An image matching objects that disagree, or an object claimed by two images, is left out.
            agreed = ["latitude", "longitude", "objdate", "objtime", "depth_min"]
            consistent = joined.filter(pl.struct(agreed).n_unique().over("objid") == 1)
            consistent = consistent.sort("eid").unique(subset="objid", keep="first", maintain_order=True)
            consistent = consistent.filter(pl.len().over("eid") == 1)
            found = {row["objid"]: row for row in consistent.iter_rows(named=True)}
        if not found:
            raise MetadataError(f"{type(self).__name__}: no image matches an object of the ISIIS projects")
        logger.info(f"{type(self).__name__}: {len(found):,} of {len(stems):,} images found on EcoTaxa.")

        for stem in stems:
            record = {"ObjID": stem}
            if stem in found:
                record.update(self._record(found[stem]))
            yield stem, record

    def _record(self, row: dict) -> dict:
        source = f"EcoTaxa project {row['project']}, matched on image measurements"
        record = {
            "ecotaxa_objid": row["eid"],
            "ecotaxa_project": row["project"],
            "ecotaxa_orig_id": row["orig_id"],
            "metadata_match": source,
        }
        if row["latitude"] is not None and row["longitude"] is not None:
            record.update(Latitude=row["latitude"], Longitude=row["longitude"], position_source=source)
        if row["depth_min"] is not None:
            depth_max = row["depth_min"] if row["depth_max"] is None else row["depth_max"]
            record.update(
                Depth_min=row["depth_min"], Depth_max=depth_max, depth_source=f"{source}; depth recorded for the object"
            )
        if row["objdate"]:
            record["Timestamp"] = _timestamp(row["objdate"], row["objtime"])
            record["timestamp_source"] = f"{source}; time zone not stated by the source, written as UTC"
        if row["temp"] is not None:
            record.update(water_temperature=row["temp"], water_temperature_source=f"ISIIS sensor value in {source}")
        for column, key in self.SENSORS.items():
            record[key] = row[column]
        if any(row[column] is not None for column in self.SENSORS):
            record["sensor_source"] = f"ISIIS sensor values in {source}"
        return record
