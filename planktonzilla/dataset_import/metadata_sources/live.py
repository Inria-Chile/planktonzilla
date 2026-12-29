"""
(c) Inria

Metadata of the sources whose records come from a live service, a published sidecar or a
per-image manifest: WHOI-Plankton, JEDI Oceans, FREPJ-Z and the four Tara Pacific sources.

Each mixin goes first among the bases of its importer. ``dataset_importer`` imports this
module, so anything that imports ``dataset_importer`` back is imported inside the methods.
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import os
import re
import shutil
import tarfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from planktonzilla.dataset_import.metadata import (
    MetadataContext,
    MetadataError,
    MetadataExtractor,
    discard_if_unreadable,
    finite_number,
    number_or_text,
)
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)


def _write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that the file is complete or absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_bytes(text.encode("utf-8"))  # bytes: a .hdr's CRLF line ends are kept as served
    os.replace(partial, path)


def _require_columns(found, needed, what: str) -> None:
    missing = sorted(set(needed) - set(found or ()))
    if missing:
        raise MetadataError(f"{what} lacks the column(s) {missing}; it has {list(found or ())}")


def _fetch_all(context: MetadataContext, items, fetch, what: str) -> dict:
    """``{item: fetch(item)}`` over ``context.workers`` threads.

    Every item is tried even when one fails, so that what did succeed is in the cache for
    the next run; then the failures are raised.

    Raises:
        MetadataError: When any item failed.
    """
    results, failures = {}, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=context.workers) as executor:
        futures = {executor.submit(fetch, item): item for item in items}
        for future in tqdm(
            concurrent.futures.as_completed(futures), total=len(futures), desc=what, disable=not context.show_progress
        ):
            try:
                results[futures[future]] = future.result()
            except MetadataError as e:
                failures.append(str(e))
    if failures:
        raise MetadataError(
            f"{what}: {len(failures):,} of {len(futures):,} could not be fetched (the others are cached, so run again). "
            f"First failure: {failures[0]}"
        )
    return results


# --- WHOI-Plankton --------------------------------------------------------------------

WHOI_EXPORT_URL = "https://ifcb-data.whoi.edu/api/export_metadata/mvco"
WHOI_HDR_URL = "https://ifcb-data.whoi.edu/mvco/{bin_id}.hdr"
MVCO_TEMPERATURE_URL = "https://zenodo.org/api/records/5012019/files/lno2019_syn_temp_light_data.txt/content"
# The names these files have in the Hub backup, under whoi/.
WHOI_EXPORT_FILE = "mvco_export_metadata.csv"
MVCO_TEMPERATURE_FILE = "mvco_daily_temperature.txt"
WHOI_HDR_ARCHIVE = "mvco_headers.tar"
WHOI_HDR_ARCHIVE_ORIGIN = "https://ifcb-data.whoi.edu/mvco/"
# The member of that archive naming the bins the dashboard had no .hdr for.
WHOI_HDR_MISSING = "missing-hdr.txt"


def write_header_archive(path: Path, headers: dict[str, str | None]) -> None:
    """Pack ``{bin id: .hdr text, or None for a bin without one}`` into one tar.

    Deterministic (sorted, no times or owners), so that packing the same headers again
    gives the same bytes and nothing is uploaded again.
    """
    members = {f"{bin_id}.hdr": text for bin_id, text in headers.items() if text is not None}
    members[WHOI_HDR_MISSING] = "".join(f"{bin_id}\n" for bin_id in sorted(headers) if headers[bin_id] is None)
    tmp = path.with_name(path.name + ".tmp")
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(members):
            data = members[name].encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    os.replace(tmp, path)


def read_header_archive(path: Path) -> dict[str, str | None]:
    """The inverse of :func:`write_header_archive`. Nothing is extracted to disk."""
    headers: dict[str, str | None] = {}
    with tarfile.open(path) as archive:
        for member in archive:
            text = archive.extractfile(member).read().decode("utf-8")
            if member.name == WHOI_HDR_MISSING:
                headers.update(dict.fromkeys(text.split()))
            else:
                headers[member.name.removesuffix(".hdr")] = text
    return headers


def parse_ifcb_hdr(text: str) -> dict:
    """``{"instrument_temperature": ..., "instrument_humidity": ...}`` from a legacy IFCB ``.hdr``, as written."""
    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        if "Temp Humidity" in line:
            names = line.replace('"', "").split()
            values = lines[index + 1].replace('"', "").split(",")
            if len(values) < len(names):
                values = lines[index + 1].replace('"', "").split()
            mapping = dict(zip(names, values))
            found = {
                "instrument_temperature": number_or_text(mapping.get("Temp")),
                "instrument_humidity": number_or_text(mapping.get("Humidity")),
            }
            return {name: value for name, value in found.items() if value is not None}
    return {}


def read_mvco_temperature(path: Path) -> dict[str, float]:
    """``{"YYYY-MM-DD": degrees C}`` from the daily MVCO table (tab separated, dates as ``01-Jan-2003``)."""
    with open(path, newline="", encoding="latin-1") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        column = "Temperature (degree Celsius)"
        _require_columns(reader.fieldnames, ("Date", column), "The MVCO temperature table")
        daily = {}
        for row in reader:
            value = number_or_text(row[column])
            if value is not None:
                daily[datetime.strptime(row["Date"].strip(), "%d-%b-%Y").date().isoformat()] = value
    return daily


class WHOIMetadata(MetadataExtractor):
    """Per bin: time and position from the dashboard export, Temp/Humidity from the ``.hdr``.

    ``instrument_temperature`` and ``instrument_humidity`` are the instrument's own header values.
    ``water_temperature`` is the MVCO daily value of the sampling day.
    """

    metadata_urls = (WHOI_EXPORT_URL, MVCO_TEMPERATURE_URL)

    @property
    def whoi_backup_dir(self) -> Path:
        """The backup's copies: outside ``raw_dir`` and the metadata cache, which cleanup and redownload remove."""
        return Path(self.data_dir) / "whoi_metadata"

    def backup_metadata_urls(self) -> tuple[tuple[str, str], ...]:
        return (WHOI_EXPORT_URL, WHOI_EXPORT_FILE), (MVCO_TEMPERATURE_URL, MVCO_TEMPERATURE_FILE)

    @staticmethod
    def whoi_bin_id(original_path: str) -> str:
        """``IFCB1_2006_280_010403`` of ``/class/IFCB1_2006_280_010403_00246.png``."""
        return "_".join(original_path.rsplit("/", 1)[-1].split(".")[0].split("_")[:-1])

    def extract_metadata(self, context: MetadataContext):
        images = {path: self.whoi_bin_id(path) for path in context.image_paths()}
        wanted = set(images.values()) - {""}

        export, pinned = self._whoi_file(context, WHOI_EXPORT_URL, WHOI_EXPORT_FILE)
        bins = {}
        with self._readable(export, pinned), open(export, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            _require_columns(reader.fieldnames, ("pid", "sample_time", "latitude", "longitude", "depth"), "The IFCB export")
            for row in reader:
                if row["pid"] in wanted:
                    bins[row["pid"]] = row
            if wanted and not bins:
                raise MetadataError(f"None of the {len(wanted):,} WHOI bins is in the IFCB export")
        if len(bins) < len(wanted):
            logger.warning(f"{len(wanted) - len(bins):,} of {len(wanted):,} WHOI bins are not in the IFCB export.")

        daily, pinned = self._whoi_file(context, MVCO_TEMPERATURE_URL, MVCO_TEMPERATURE_FILE)
        with self._readable(daily, pinned):
            water = read_mvco_temperature(daily)
        headers = self._whoi_headers(context, wanted)
        absent = sum(text is None for text in headers.values())
        if wanted and absent == len(wanted):
            raise MetadataError(f"The IFCB dashboard has none of the {len(wanted):,} .hdr files")
        if absent:
            logger.warning(f"{absent:,} of {len(wanted):,} WHOI bins have no .hdr file at the dashboard.")

        records = {bin_id: self._whoi_record(bin_id, bins.get(bin_id), headers.get(bin_id), water) for bin_id in wanted | {""}}
        for path, bin_id in images.items():
            if bin_id:
                yield self.metadata_key(path), records[bin_id]

    @staticmethod
    def _pinned_copy(context: MetadataContext, file_name: str) -> Path | None:
        """The backup's copy of ``file_name``, verified, when the pins hold one and the backup serves it."""
        backup = getattr(context.importer, "backup", None)
        entry = None if backup is None else backup.named(file_name)
        if entry is None:
            return None
        return context.importer.fetch_from_backup(entry, directory=context.importer.whoi_backup_dir)

    def _whoi_file(self, context: MetadataContext, url: str, file_name: str) -> tuple[Path, bool]:
        """One table and whether it is the backup's copy; from its publisher when that cannot serve it."""
        copy = self._pinned_copy(context, file_name)
        return (copy, True) if copy else (context.download(url, file_name), False)

    @staticmethod
    @contextmanager
    def _readable(path: Path, pinned: bool):
        """A download that cannot be read is discarded; a verified backup copy would only come back the same."""
        if not pinned:
            with discard_if_unreadable(path):
                yield
            return
        try:
            yield
        except Exception as e:
            raise MetadataError(
                f"The backup's copy {path} cannot be used ({e}). It matches its pin, so fetching it again gives the same "
                "file: set raw_files_from=origin to read the publisher's."
            ) from e

    def _whoi_headers(self, context: MetadataContext, wanted: set[str]) -> dict[str, str | None]:
        """``{bin: .hdr text or None}``; the dashboard is asked only for bins the backup does not cover."""
        headers: dict[str, str | None] = {}
        archive = self._pinned_copy(context, WHOI_HDR_ARCHIVE)
        if archive is not None:
            packed = read_header_archive(archive)
            headers = {bin_id: packed[bin_id] for bin_id in wanted & set(packed)}
        others = sorted(wanted - set(headers))
        if others:
            headers.update(_fetch_all(context, others, lambda bin_id: self._whoi_header(context, bin_id), "WHOI .hdr files"))
        return headers

    def backup_metadata_files(self, context: MetadataContext, archives: list[Path], staging: Path) -> list:
        """``(file name, path, origin)`` of the metadata files ``pz_backup_sources`` keeps for WHOI.

        The bins are those of the images in ``archives``, the source's own zips.
        """
        bins = set()
        for archive_path in archives:
            if zipfile.is_zipfile(archive_path):
                with zipfile.ZipFile(archive_path) as archive:
                    bins.update(self.whoi_bin_id(name) for name in archive.namelist() if name.lower().endswith(".png"))
        bins.discard("")
        if not bins:
            raise MetadataError("No WHOI image in the archives: the .hdr files to back up cannot be named")

        files = []
        for url, name in ((WHOI_EXPORT_URL, WHOI_EXPORT_FILE), (MVCO_TEMPERATURE_URL, MVCO_TEMPERATURE_FILE)):
            staged = staging / name
            shutil.copyfile(context.download(url, name), staged)
            files.append((name, staged, url))
        headers = _fetch_all(context, sorted(bins), lambda bin_id: self._whoi_header(context, bin_id), "WHOI .hdr files")
        staged = staging / WHOI_HDR_ARCHIVE
        write_header_archive(staged, headers)
        files.append((WHOI_HDR_ARCHIVE, staged, WHOI_HDR_ARCHIVE_ORIGIN))
        return files

    @staticmethod
    def _whoi_header(context: MetadataContext, bin_id: str) -> str | None:
        """The text of one bin's ``.hdr``; None when the dashboard says it has none (not cached)."""
        cached = context.cache_dir / "hdr" / f"{bin_id}.hdr"
        if cached.exists() and not context.refresh:
            return cached.read_bytes().decode("utf-8")
        response = context.request("get", WHOI_HDR_URL.format(bin_id=bin_id), timeout=60, ok_statuses=(200, 404))
        if response.status_code == 404:
            return None
        if response.text.lstrip().startswith("<"):
            raise MetadataError(f"The .hdr of {bin_id} came back as a web page")
        _write_atomically(cached, response.text)
        return response.text

    @staticmethod
    def _whoi_record(bin_id: str, row: dict | None, header: str | None, water: dict[str, float]) -> dict:
        record: dict = {"BinID": bin_id}
        if header:
            values = parse_ifcb_hdr(header)
            record.update(values)
            if "instrument_temperature" in values:
                record["instrument_temperature_source"] = "IFCB instrument .hdr, per bin"
        if row is None:
            return record

        for source, column in (("latitude", "Latitude"), ("longitude", "Longitude"), ("depth", "Depth")):
            value = number_or_text(row.get(source))
            if value is not None:
                record[column] = value
        if "Depth" in record:
            record["depth_source"] = "per bin in the IFCB dashboard export (MVCO, a fixed installation)"
        if "Latitude" in record or "Longitude" in record:
            record["position_source"] = "MVCO station coordinates, per bin in the IFCB dashboard export"

        sample_time = (row.get("sample_time") or "").strip()
        if sample_time:
            day = sample_time[:10]
            record["Timestamp"] = sample_time.replace(" ", "T", 1)
            record["sample_time"] = sample_time
            if day in water:
                record["water_temperature"] = water[day]
                record["water_temperature_source"] = "MVCO daily value (Zenodo record 5012019), joined on the sample date"

        if row.get("ifcb"):
            record["instrument"] = f"IFCB{row['ifcb']}"
        for source, name in (("ml_analyzed", "ml_analyzed"), ("n_images", "bin_n_images")):
            value = number_or_text(row.get(source))
            if value is not None:
                record[name] = value
        for name in ("trigger_selection", "cruise", "cast", "niskin", "sample_type"):
            if row.get(name):
                record[name] = row[name]
        tags = [row[name] for name in ("tag1", "tag2", "tag3", "tag4") if row.get(name)]
        if tags:
            record["bin_tags"] = ",".join(tags)
        if skip := row.get("skip"):
            record["bin_skip"] = {"1": True, "0": False}.get(skip, skip)
        return record


# --- JEDI Oceans ----------------------------------------------------------------------

JEDI_BASE_URL = "https://dbarchive.biosciencedbc.jp/data/jedisystem-oceansdb/LATEST"
JEDI_CSV_URL = f"{JEDI_BASE_URL}/OCEANS_cpis_validated.csv.zip"
JEDI_CONDTEMP_URL = f"{JEDI_BASE_URL}/OCEANS_CondTemp.zip"
# How far from the image the nearest CondTemp sample may be (it records about once a second).
JEDI_SENSOR_TOLERANCE_S = 60.0
_JEDI_FILE_TIME = re.compile(r"^\d{8}_(\d{6})\.(\d{3})\.")


def parse_condtemp(text: str) -> tuple[np.ndarray, np.ndarray]:
    """One daily CondTemp file as ``(epoch seconds, [[conductivity, temperature, salinity], ...])``.

    The values are as recorded (None where nothing is written), spikes included.

    A data line is ``2014/10/01, 00:00:16.350, pval,50.059,23.203,34.123,0``; some days carry
    an extra voltage column before the last one, so the three values are read by their
    leading positions. The clock is taken as UTC: it is not stated in the files, but the
    PAR sensor of the same logger sees daylight where only a UTC clock puts it.
    """
    times, values = [], []
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6 or parts[2] != "pval":
            continue
        triple = [number_or_text(part) for part in parts[3:6]]
        try:
            when = datetime.strptime(f"{parts[0]} {parts[1]}", "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=UTC)
        except ValueError:
            continue
        if all(value is None for value in triple):
            continue
        times.append(when.timestamp())
        values.append(triple)
    order = np.argsort(times, kind="stable")
    return np.asarray(times)[order], np.asarray(values, dtype=object).reshape(-1, 3)[order]


def nearest_index(times: np.ndarray, when: float, tolerance: float) -> int | None:
    """The index of the sample nearest to ``when``, None when none is within ``tolerance`` seconds."""
    if not len(times):
        return None
    right = int(np.searchsorted(times, when))
    best = min((i for i in (right - 1, right) if 0 <= i < len(times)), key=lambda i: abs(times[i] - when))
    return best if abs(times[best] - when) <= tolerance else None


class JEDIOceansMetadata(MetadataExtractor):
    """Per image: the published metadata CSV, joined in time with the observatory's CondTemp sensor.

    The dates in the file names are Japan local time, so they are not read as UTC:
    ``Timestamp`` is the CSV's ``event_date``, with the offset it states (+0900).
    """

    file_name_timestamps = False
    metadata_urls = (JEDI_CSV_URL, JEDI_CONDTEMP_URL)

    def metadata_key(self, original_path: str) -> str:
        """``<class>/<file stem>``: the archive's names are unique per class folder."""
        class_dir, name = original_path.split("/")[-2:]
        # The archive has LClass_Cy.Trichodesmium_ where the published CSV has no trailing underscore.
        return f"{class_dir.rstrip('_')}/{name.rsplit('.', 1)[0]}"

    def extract_metadata(self, context: MetadataContext):
        listing = context.download(JEDI_CSV_URL)
        with discard_if_unreadable(listing):
            table = self._jedi_table(listing)
        matched = 0
        sensors = context.download(JEDI_CONDTEMP_URL)
        with discard_if_unreadable(sensors), zipfile.ZipFile(sensors) as archive:
            members = {info.filename.rsplit("/", 1)[-1].split(".")[0]: info for info in archive.infolist()}
            day, times, values = None, np.empty(0), np.empty((0, 3))
            # Sorted by time, so each daily sensor file is read once and one is held at a time.
            for row in table.iter_rows(named=True):
                when = row["when"]
                if when.strftime("%Y%m%d") != day:
                    day = when.strftime("%Y%m%d")
                    member = members.get(day)
                    times, values = (
                        parse_condtemp(archive.read(member).decode("latin-1")) if member else (np.empty(0), np.empty((0, 3)))
                    )
                record = self._jedi_record(row)
                found = nearest_index(times, when.timestamp(), JEDI_SENSOR_TOLERANCE_S)
                if found is not None:
                    conductivity, temperature, salinity = values[found]
                    source = (
                        f"OCEANS CondTemp sensor, nearest sample within {JEDI_SENSOR_TOLERANCE_S:.0f} s, "
                        "sensor clock taken as UTC"
                    )
                    if temperature is not None:
                        record.update(water_temperature=temperature, water_temperature_source=source)
                    if salinity is not None or conductivity is not None:
                        record.update(salinity=salinity, conductivity=conductivity, salinity_source=source)
                    matched += 1
                yield self.metadata_key(row["associated_media"]), record
        if table.height and not matched:
            raise MetadataError("No JEDI image has a CondTemp sample: the sensor archive or its format changed")
        logger.info(f"JEDI: CondTemp values for {matched:,} of {table.height:,} images.")

    @staticmethod
    def _jedi_table(path: Path) -> pl.DataFrame:
        """The metadata CSV, with ``event_date`` parsed into the UTC column ``when``, in time order."""
        columns = (
            "collection_code",
            "catalog_number",
            "occurrence_id",
            "event_date",
            "decimal_latitude",
            "decimal_longitude",
            "minimum_depth_in_meters",
            "maximum_depth_in_meters",
            "associated_media",
        )
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(names) != 1:
                raise MetadataError(f"{path} should hold one CSV, it holds {archive.namelist()}")
            data = archive.read(names[0]).removeprefix(b"\xef\xbb\xbf")
        table = pl.read_csv(io.BytesIO(data), infer_schema_length=0)
        _require_columns(table.columns, columns, "The JEDI metadata CSV")
        return (
            table.select(columns)
            .with_columns(
                pl.col("event_date").str.to_datetime("%Y-%m-%dT%H:%M:%S%z", time_unit="us", time_zone="UTC").alias("when")
            )
            .sort("when", "associated_media")
        )

    @staticmethod
    def _jedi_record(row: dict) -> dict:
        # The recorded wall time and offset: nothing is converted.
        when = datetime.fromisoformat(row["event_date"])
        # The file name repeats the local time to the millisecond.
        match = _JEDI_FILE_TIME.match(row["associated_media"].rsplit("/", 1)[-1])
        if match and match.group(1) == row["event_date"][11:19].replace(":", ""):
            when = when.replace(microsecond=int(match.group(2)) * 1000)
        return {
            "Timestamp": when.isoformat(),
            "Latitude": row["decimal_latitude"],
            "Longitude": row["decimal_longitude"],
            "Depth_min": row["minimum_depth_in_meters"],
            "Depth_max": row["maximum_depth_in_meters"],
            "depth_source": "fixed installation depth of the observatory, constant for all images (JEDI metadata CSV)",
            "position_source": "fixed observatory position and depth, constant for all images (JEDI metadata CSV)",
            "event_date": row["event_date"],
            "collection_code": row["collection_code"],
            "catalog_number": row["catalog_number"],
            "occurrence_id": row["occurrence_id"],
            "instrument": "CPICS",
        }


# --- FREPJ-Z --------------------------------------------------------------------------


class FREPJMetadata(MetadataExtractor):
    """Per image: site and date from Table_S3/S4, site coordinates through the committed crosswalk."""

    def _metadata_is_stale(self, table: Path) -> bool:
        """Always: it is read from local files only, and the committed crosswalk can be edited."""
        return True

    def extract_metadata(self, context: MetadataContext):
        from planktonzilla.planktonzilla_dataset import frepj_crosswalk, frepj_tables

        sidecars = context.importer.ensure_sidecars()
        s1, s3, s4 = (sidecars[name] for name in frepj_tables.TABLE_NAMES)
        crosswalk_path = sidecars[frepj_tables.CROSSWALK_SIDECAR_KEY]
        index = frepj_tables.read_per_image_site_index(s3, s4)
        coordinates = frepj_crosswalk.load_crosswalk(crosswalk_path)
        sites = frepj_crosswalk.load_crosswalk_sites(crosswalk_path)
        site_dates = frepj_tables.read_site_sampling_dates(s1)
        others = {**self._frepj_others(s3, 40), **self._frepj_others(s4, 100)}

        for path in context.image_paths():
            parsed = frepj_tables.parse_frepj_filename(path.rsplit("/", 1)[-1])
            if parsed is None:
                continue
            record = {"magnification": str(parsed[0])}
            token, raw_date = index.get(parsed, ("", ""))
            if token:
                record["site"] = token
                latitude, longitude = coordinates.get(token, (None, None))
                if latitude is not None:
                    record["Latitude"] = number_or_text(latitude)
                if longitude is not None:
                    record["Longitude"] = number_or_text(longitude)
                if latitude is not None or longitude is not None:
                    record["position_source"] = (
                        "site coordinates of FREPJ Table_S1 (centroid of the site's rows), matched through the site crosswalk"
                    )
                    record["site_name"] = sites.get(token)
            if raw_date.strip():
                record["sampling_date"] = raw_date
            date = frepj_tables.parse_sampling_date(raw_date, site_dates.get(sites.get(token)))
            if date is not None:
                record["Timestamp"] = date
            record["upstream_others"] = others.get(parsed)
            yield self.metadata_key(path), record

    @staticmethod
    def _frepj_others(path: Path, magnification: int) -> dict[tuple[int, str], str]:
        """The free-text ``Others`` column (sex, stage or epithet) by ``(magnification, id)``."""
        table = pl.read_csv(path, infer_schema_length=0, truncate_ragged_lines=True)
        columns = {name.strip(): name for name in table.columns}
        if "Others" not in columns:
            return {}
        found = {}
        for image_id, value in table.select(columns["ID"], columns["Others"]).iter_rows():
            if value and value.strip() and str(image_id).strip().isdigit():
                found[(magnification, str(int(image_id)))] = value.strip()
        return found


# --- Tara Pacific ---------------------------------------------------------------------

TARA_ENVIRONMENT_URL = (
    "https://zenodo.org/api/records/6299409/files/TARA-PACIFIC_samples-environmental-context_mean_20220131d.tsv/content"
)

# EcoTaxa sample column -> key of the record. Nothing else of a sample is kept: its other
# columns name the people who sampled and scanned it, or are free text.
TARA_SAMPLE_COLUMNS = {
    "stationid": "stationid",
    "ship": "ship",
    "barcode": "sample_barcode",
    "net_type": "sampling_gear",
    "net_mesh_um": "net_mesh_um",
    "net_mesh": "net_mesh_um",
    "net_surf": "net_surface",
    "net_surf_m2": "net_surface_m2",
    "tot_vol": "total_volume",
    "tot_vol_qc": "total_volume_qc",
    "initial_col_vol_m3": "collected_volume_m3",
    "conc_vol_ml": "concentrated_volume_ml",
    "vol_qc": "volume_qc",
    "sieve_min_um": "sieve_min_um",
    "sieve_max_um": "sieve_max_um",
    "duration": "net_duration",
    "net_duration_min": "net_duration_min",
    "tow_nb": "tow_number",
    "depth_qc": "depth_qc",
    "sample_qc": "sample_qc",
}
# The codes of the environmental table for "no value": the next method is then read, and the code
# is what is recorded when no method gives anything else.
_TARA_ENV_MISSING = frozenset({"nav", "npr", "nap"})

_ENV_PREFIX = "mean_{quantity}_2m-below-sea-surface_observed-with_{method}_{unit}"
# Measured water temperature and salinity, best first.
TARA_TEMPERATURE_METHODS = ("handheld-ctd", "underway-tsg", "underway-batos", "underway-navigation")
TARA_SALINITY_METHODS = ("handheld-ctd", "underway-tsg")
TARA_ENVIRONMENT_EXTRAS = {
    "mean_temperature_at-sea-surface_modelled-by_copernicus-cmems_degree-celsius": "water_temperature_model_cmems",
    "mean_salinity_at-sea-surface_modelled-by_copernicus-cmems_practical-salinity-unit": "salinity_model_cmems",
    "mean_temperature_7m-above-sea-surface_observed-with_underway-navigation_degree-celsius": "air_temperature",
}


def match_sample(orig_id: str, samples: dict[str, dict]) -> str | None:
    """The sample an object belongs to: the longest ``orig_id`` of a sample that prefixes the object's."""
    parts = (orig_id or "").split("_")
    for length in range(len(parts) - 1, 0, -1):
        candidate = "_".join(parts[:length])
        if candidate in samples:
            return candidate
    return None


def environment_values(barcode: str, environment: dict[str, dict]) -> dict:
    """The environmental record of a sample. ``barcode`` may list several, separated by ``/``."""
    row = next(
        (environment[f"TARA_{token.upper()}"] for token in barcode.split("/") if f"TARA_{token.upper()}" in environment),
        None,
    )
    if row is None:
        return {}
    record: dict = {}
    for name, quantity, unit, methods, source_key in (
        ("water_temperature", "temperature", "degree-celsius", TARA_TEMPERATURE_METHODS, "water_temperature_source"),
        ("salinity", "salinity", "practical-salinity-unit", TARA_SALINITY_METHODS, "salinity_source"),
    ):
        chosen = code = None
        for method in methods:
            value = number_or_text(row.get(_ENV_PREFIX.format(quantity=quantity, method=method, unit=unit)))
            if value is None:
                continue
            if str(value).strip().lower() in _TARA_ENV_MISSING:
                code = code or (value, method)
                continue
            chosen = (value, method)
            break
        if found := chosen or code:
            record[name], method = found
            record[source_key] = (
                f"Tara Pacific environmental context (Zenodo 6299409), {method}, 2 m below the surface, sample mean"
            )
    for column, name in TARA_ENVIRONMENT_EXTRAS.items():
        value = number_or_text(row.get(column))
        if value is not None:
            record[name] = value
    return record


def read_environment(path: Path) -> dict[str, dict]:
    """``{"TARA_<BARCODE>": {column: text}}`` from the environmental table, whose header follows a preamble."""
    with open(path, newline="", encoding="latin-1") as handle:
        for line in handle:
            if line.startswith("sample-id_source\t"):
                header = line.rstrip("\r\n").split("\t")
                break
        else:
            raise MetadataError(f"{path} has no «sample-id_source» header line")
        needed = [
            _ENV_PREFIX.format(quantity="temperature", method="underway-tsg", unit="degree-celsius"),
            _ENV_PREFIX.format(quantity="salinity", method="underway-tsg", unit="practical-salinity-unit"),
        ]
        _require_columns(header, needed, "The Tara Pacific environmental table")
        rows = csv.DictReader(handle, fieldnames=header, delimiter="\t", quoting=csv.QUOTE_NONE)
        return {row["sample-id_source"]: row for row in rows if row["sample-id_source"].startswith("TARA_")}


class TaraPacificMetadata(MetadataExtractor):
    """Per object from the EcoTaxa manifest; per sample from EcoTaxa and the environmental table.

    One request lists a project's samples and one more describes each of them (a few hundred
    in all); no request is made per image. An object is matched to its sample by its
    ``orig_id``. Coordinates, depths, date and time are the manifest's, as published.
    """

    metadata_urls = (TARA_ENVIRONMENT_URL,)

    def _metadata_is_stale(self, table: Path) -> bool:
        """When a manifest was rewritten after the table: the records are its rows."""
        from planktonzilla.dataset_import.tara_pacific_importer import manifest_paths

        manifests = manifest_paths(self.manifests_dir, self.projects)
        return any(path.exists() and path.stat().st_mtime > table.stat().st_mtime for path in manifests)

    def extract_metadata(self, context: MetadataContext):
        from planktonzilla.dataset_import import ecotaxa_client, tara_pacific_layout

        sidecars = self._tara_manifests(context.importer)
        table = context.download(TARA_ENVIRONMENT_URL, "tara_environment_mean.tsv")
        with discard_if_unreadable(table):
            environment = read_environment(table)
        instrument = tara_pacific_layout.SOURCES[context.importer.SOURCE_NAME]["instrument"]

        matched_environment = 0
        listed: set = set()
        for project_id in context.importer.projects:
            manifest = sidecars.get(f"ecotaxa_project_{project_id}.tsv")
            if manifest is None:
                raise MetadataError(f"No EcoTaxa manifest for project {project_id}")
            samples = self._tara_samples(context, project_id)
            contexts = {orig_id: self._sample_record(sample, environment) for orig_id, sample in samples.items()}
            rows = ecotaxa_client.read_manifest(manifest)
            tally: Counter = Counter()
            for row in rows:
                sample = match_sample(row.get("orig_id"), samples)
                tally["sample" if sample else "no sample"] += 1
                record = self._object_record(row, project_id, instrument)
                if sample:
                    record.update(contexts[sample])
                    matched_environment += finite_number(contexts[sample].get("water_temperature")) is not None
                listed.add(str(row["objid"]))
                yield str(row["objid"]), record
            if rows and not tally["sample"]:
                raise MetadataError(f"No object of EcoTaxa project {project_id} matches one of its samples")
            if tally["no sample"]:
                logger.warning(f"Project {project_id}: {tally['no sample']:,} objects match no sample.")
        # A vignette no manifest names (left by an earlier one) keeps its id, the file name.
        for path in context.image_paths():
            object_id = tara_pacific_layout.object_id_from_file_name(path.rsplit("/", 1)[-1])
            if object_id and object_id not in listed:
                yield object_id, {"ObjID": object_id}
        if not matched_environment:
            raise MetadataError("No Tara Pacific object got a water temperature: barcodes or table format changed")
        logger.info(f"Tara Pacific: water temperature for {matched_environment:,} objects.")

    @staticmethod
    def _tara_manifests(importer) -> dict[str, Path]:
        """``{file name: path}`` of the manifests, settled once per importer (settling may page EcoTaxa)."""
        if not getattr(importer, "_sidecars_ensured", False):
            return importer.ensure_sidecars()
        from planktonzilla.dataset_import.tara_pacific_importer import manifest_paths

        return {path.name: path for path in manifest_paths(importer.manifests_dir, importer.projects)}

    @staticmethod
    def _tara_samples(context: MetadataContext, project_id: int) -> dict[str, dict]:
        """``{sample orig_id: its allowed columns}`` for one project, one cached file per sample."""
        from planktonzilla.dataset_import import ecotaxa_client

        url = f"{ecotaxa_client.API_BASE}/samples/search?project_ids={project_id}&id_pattern=*"
        listed = context.request("get", url).json()
        if not listed:
            raise MetadataError(f"EcoTaxa lists no sample for project {project_id}")

        def fetch(sample_id: int) -> dict:
            cached = context.cache_dir / "samples" / f"{sample_id}.json"
            if cached.exists() and not context.refresh:
                return json.loads(cached.read_text(encoding="utf-8"))
            detail = context.request("get", f"{ecotaxa_client.API_BASE}/sample/{sample_id}").json()
            columns = detail.get("free_columns") or {}
            # Filtered BEFORE it is written: names of people never reach the disk.
            sample = {name: columns[name] for name in TARA_SAMPLE_COLUMNS if columns.get(name) is not None}
            sample["orig_id"] = detail["orig_id"]
            _write_atomically(cached, json.dumps(sample, sort_keys=True))
            return sample

        ids = [entry["sampleid"] for entry in listed]
        samples = _fetch_all(context, ids, fetch, f"EcoTaxa samples of project {project_id}")
        return {sample["orig_id"]: sample for sample in samples.values()}

    @staticmethod
    def _sample_record(sample: dict, environment: dict[str, dict]) -> dict:
        record = {}
        for column, name in TARA_SAMPLE_COLUMNS.items():
            value = str(sample.get(column, "")).strip()
            if value.lower() in ("", "nan"):
                continue
            # net_mesh shares the key of net_mesh_um, listed first: a net_mesh that differs keeps its own name.
            record[column if record.get(name, value) != value else name] = value
        record.update(environment_values(record.get("sample_barcode", ""), environment))
        return record

    @staticmethod
    def _object_record(row: dict, project_id: int, instrument: str) -> dict:
        record = {
            "ObjID": str(row["objid"]),
            "orig_id": row.get("orig_id"),
            "ecotaxa_project": int(project_id),
            "instrument": instrument,
        }
        for source, column in (
            ("latitude", "Latitude"),
            ("longitude", "Longitude"),
            ("depth_min", "Depth_min"),
            ("depth_max", "Depth_max"),
        ):
            if row.get(source) not in (None, ""):
                record[column] = number_or_text(row[source])
        if "Latitude" in record or "Longitude" in record:
            record["position_source"] = "EcoTaxa object record (one position per net sample)"
        if "Depth_min" in record or "Depth_max" in record:
            record["depth_source"] = "EcoTaxa object record (one depth range per net sample)"

        date = (row.get("objdate") or "").strip()
        time = (row.get("objtime") or "").strip()
        if date:
            record["Timestamp"] = f"{date}T{time}" if time else date
        elif time:
            record["ecotaxa_objtime"] = time
        return record
