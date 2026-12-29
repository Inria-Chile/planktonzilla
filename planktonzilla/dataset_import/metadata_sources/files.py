"""
(c) Inria

Metadata of the sources whose record is in files: tables inside their own archives,
tables published beside them, or the image names.

Each class is mixed in as the first base of its importer. Three sources have no class
here because nothing is recorded per image (checked against their archives):
``syke_ifcb_2022`` (PNG files without metadata; stations and years are stated for the set
as a whole only), ``sykezooscan2024`` and ``lensless`` (images and class labels only).
"""

from __future__ import annotations

import csv
import gzip
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import ClassVar
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import polars as pl
from datasets.download import DownloadConfig, DownloadManager

from planktonzilla.dataset_import.metadata import MetadataContext, MetadataError, MetadataExtractor, number_or_text
from planktonzilla.planktonzilla_dataset.timestamps import extract_path_timestamp
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _require_columns(found, wanted, what: str, path: Path | None = None) -> None:
    """Raise when a table lacks columns; a cached download at ``path`` is removed so it is fetched again."""
    missing = sorted(set(wanted) - set(found or ()))
    if missing:
        if path is not None:
            path.unlink(missing_ok=True)
        raise MetadataError(f"{what}: missing column(s) {', '.join(missing)}")


# --- global_uvp5 ---------------------------------------------------------------------


class GlobalUVP5Metadata(MetadataExtractor):
    """Global UVP5 (SEANOE 107583): ``objects.tsv.gz`` joined with ``samples.tsv.gz``.

    Both tables are in the zip the importer already downloads for its labels
    (``OBJECTS_URL``), so no service is asked. The objects table is read row by row
    (7.4 million rows); only the per-profile tables are held in memory.

    Depth is recorded per object and copied as the deposit writes it today, which is 1.2 m
    deeper than in the published planktonzilla-17M (KI-40). Position and time are those of
    the profile, the time being that of its start.
    """

    def metadata_needs_raw_download(self) -> bool:
        """The zip of tables is kept in its own directory, beside the raw files."""
        aux_dir = Path(self.data_dir) / "global_uvp5_aux"
        return not aux_dir.is_dir() or not any(aux_dir.iterdir())

    def fetch_uris(self, uris, download_manager, **kwargs):
        """As the importer's, remembering where the metadata zip was put."""
        paths = super().fetch_uris(uris, download_manager, **kwargs)
        if isinstance(uris, str) and uris == getattr(self, "OBJECTS_URL", None):
            self.__dict__["_objects_zip"] = Path(paths)
        return paths

    def _metadata_zip(self) -> Path:
        """The zip of tables: the one this run fetched, or fetched the way the importer does."""
        path = self.__dict__.get("_objects_zip")
        if path is not None and path.exists():
            return path
        aux_dir = Path(self.data_dir) / "global_uvp5_aux"
        aux_dir.mkdir(parents=True, exist_ok=True)
        manager = DownloadManager(
            base_path=str(aux_dir),
            data_dir=aux_dir,
            download_config=DownloadConfig(
                cache_dir=aux_dir,
                force_download=self.force_download,
                max_retries=self.max_download_retries,
                num_proc=1,
                disable_tqdm=not self.show_progress,
                storage_options=self.storage_options(),
            ),
        )
        return Path(self.fetch_uris(self.OBJECTS_URL, manager, cache_dir=aux_dir, backup_dir=aux_dir / "backup"))

    def extract_metadata(self, context: MetadataContext):
        with ZipFile(self._metadata_zip()) as archive:
            yield from uvp5_records(archive)


def _tsv_rows(archive: ZipFile, name: str, wanted: tuple[str, ...]):
    """The ``wanted`` columns of each row of the gzipped TSV called ``name`` in ``archive``."""
    member = next((n for n in archive.namelist() if n.rsplit("/", 1)[-1] == name), None)
    if member is None:
        raise MetadataError(f"global_uvp5: {name} is not in the metadata zip")
    with archive.open(member) as raw, gzip.open(raw, "rt", encoding="utf-8", newline="") as text:
        reader = csv.reader(text, delimiter="\t")
        header = next(reader, [])
        _require_columns(header, wanted, f"global_uvp5 {name}")
        indices = [header.index(column) for column in wanted]
        for row in reader:
            if len(row) != len(header):
                raise MetadataError(f"global_uvp5 {name}: line {reader.line_num} has {len(row)} of {len(header)} fields")
            yield [row[i] for i in indices]


def uvp5_records(archive: ZipFile):
    """``(object_id, record)`` for every row of the objects table of the SEANOE 107583 zip."""
    profiles = {}
    columns = ("sample_id", "sample_name", "project", "lat", "lon", "datetime", "pixel_size", "uvp_model")
    for sample_id, sample_name, project, lat, lon, when, pixel_size, model in _tsv_rows(archive, "samples.tsv.gz", columns):
        profile = {
            "sample_id": sample_id,
            "sample_name": sample_name,
            "cruise": project,
            "instrument": "UVP5",
            "uvp_model": model,
            "pixel_size": number_or_text(pixel_size),  # as the deposit writes it (mm)
        }
        latitude, longitude = number_or_text(lat), number_or_text(lon)
        if latitude is not None or longitude is not None:
            profile.update(Latitude=latitude, Longitude=longitude, position_source="position of the UVP5 profile")
        if when:
            profile.update(Timestamp=when, timestamp_source="start of the UVP5 profile, not the time of the image")
        profiles[sample_id] = profile

    volumes = {
        (sample_id, mid): number_or_text(volume)
        for sample_id, mid, volume in _tsv_rows(
            archive, "samples_volume.tsv.gz", ("sample_id", "mid_depth_bin", "water_volume_imaged")
        )
    }

    orphans = 0
    for object_id, object_name, sample_id, depth, mid in _tsv_rows(
        archive, "objects.tsv.gz", ("object_id", "object_name", "sample_id", "depth", "mid_depth_bin")
    ):
        profile = profiles.get(sample_id)
        if profile is None:
            orphans += 1
            profile = {"sample_id": sample_id}
        record = {**profile, "ObjID": object_id, "object_name": object_name, "Depth": number_or_text(depth)}
        record["depth_source"] = "measured per object during the UVP5 profile"
        volume = volumes.get((sample_id, mid))
        if volume is not None:
            # Water imaged by this profile in the 5 m bin that holds the object.
            record.update(depth_bin_mid_m=number_or_text(mid), depth_bin_water_volume_imaged_l=volume)
        yield object_id, record
    if orphans:
        logger.warning(f"global_uvp5: {orphans:,} objects name a profile that samples.tsv.gz does not list.")


# --- medplanktonset ------------------------------------------------------------------

_NEREA_POSITION = "station coordinates from the NEREA observatory data paper (PMC11387787), not recorded in MedPlanktonSet"


class MedPlanktonSetMetadata(MetadataExtractor):
    """MedPlanktonSet (Zenodo 15471023): the sampling station of every ROI, from ``list_of_images.csv``.

    The record is that of the ROI, so it is keyed by the file stem: the few ROIs filed
    under two classes were taken once, at one station. The capture time is in the file
    name and is left to the path timestamps.
    """

    LIST_URL: ClassVar[str] = "https://zenodo.org/records/15471023/files/list_of_images.csv?download=1"
    metadata_urls: ClassVar[tuple[str, ...]] = (LIST_URL,)

    # Decimal degrees of the stations whose coordinates are published. The other three
    # (Torre del Greco, Napoli Porto, Ammontatura) have none.
    STATION_POSITIONS: ClassVar[dict[str, tuple[float, float]]] = {
        "LTER-MC": (40.8083, 14.25),
        "Sarno river": (40.7167, 14.45),
        "Capri canyon": (40.6, 14.1333),
    }

    def extract_metadata(self, context: MetadataContext):
        path = context.download(self.LIST_URL, "list_of_images.csv")
        stations: dict[str, set] = {}
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            _require_columns(reader.fieldnames, ("ROI", "sampling_station"), "MedPlanktonSet list_of_images.csv", path)
            for row in reader:
                stations.setdefault(row["ROI"], set()).add((row["sampling_station"] or "").strip())

        for roi, found in stations.items():
            record = {"sampling_depth": "surface", "sampling_depth_source": "stated for the whole dataset"}
            instrument = re.search(r"_(IFCB\d+)_", roi)
            if instrument:
                record["instrument"] = instrument.group(1)
            if len(found) == 1:
                station = next(iter(found))
                record["stationid"] = station
                if station in self.STATION_POSITIONS:
                    latitude, longitude = self.STATION_POSITIONS[station]
                    record.update(Latitude=latitude, Longitude=longitude, position_source=_NEREA_POSITION)
            else:
                record["sampling_stations_listed"] = ", ".join(sorted(found))
                logger.warning(f"MedPlanktonSet: {roi} is listed at several stations; no position is recorded.")
            yield roi, record


# --- daplankton ----------------------------------------------------------------------


class DAPlanktonMetadata(MetadataExtractor):
    """DAPlankton: subset and instrument of every image; a position for the SEA CytoSense ones only.

    The LAB images are of cultures. The SEA IFCB images are copies of SYKE IFCB 2022
    images, a mixture of stations and years that no image can be assigned within. The
    DAPlankton paper (arXiv 2402.05615) places the SEA CytoSense collection at Uto in
    July and August 2020.
    """

    INSTRUMENTS: ClassVar[dict[str, str]] = {"cs": "CytoSense", "fc": "FlowCam", "ifcb": "IFCB"}

    def extract_metadata(self, context: MetadataContext):
        for original_path in context.image_paths():
            prefix = re.match(r"(lab|sea)_(cs|fc|ifcb)_", original_path.rsplit("/", 1)[-1])
            if not prefix:
                continue
            subset, instrument = prefix.groups()
            record = {"subset": subset, "instrument": self.INSTRUMENTS[instrument]}
            if (subset, instrument) == ("sea", "cs"):
                record.update(
                    Latitude=59.7807,
                    Longitude=21.3688,
                    position_source="Uto station, from the DAPlankton paper (arXiv 2402.05615), not recorded per image",
                    stationid="Uto",
                    sampling_period="2020-07/2020-08",
                )
            yield self.metadata_key(original_path), record


# --- zoolake -------------------------------------------------------------------------

_EAWAG = "https://opendata.eawag.ch/dataset/18a9df0f-8ae2-476c-96a7-23f01c8d34f5/resource"


class ZooLakeMetadata(MetadataExtractor):
    """ZooLake: capture time from the file name, else ``features.tsv``; the camera's fixed depth and platform; sensors by time.

    The camera (DSPC) hangs at 3 m below the Greifensee monitoring platform (data paper
    10.1038/s41597-025-04988-9). Water temperature is that of the platform's CTD profiler
    (Eawag, 10.25678/000C8P) between 2.5 and 3.5 m, the reading nearest in time; air
    temperature and relative humidity are those of its weather station, above the lake,
    and so are not the dataset's ``Humidity``.

    The SPC file names hold the UTC epoch in microseconds, which is used where there is
    one; ``features_timestamp`` keeps what ``features.tsv`` writes. Without an epoch,
    ``Timestamp`` is that wall time, without an offset. It looks like Swiss local time (it
    differs from the epochs by one hour in winter and two in summer), which is assumed
    only to find the sensor readings nearest in time. The sensor files state no time zone
    and are read as UTC for the same purpose.
    """

    CTD_URL: ClassVar[str] = f"{_EAWAG}/077f6c20-df90-4924-a147-4bf380f61456/download/ctd_2018-2023.csv"
    METEO_URL: ClassVar[str] = (
        f"{_EAWAG}/b9ae0788-0d26-4bef-9398-21a0203e6388/download/8768f30f-b99a-44d2-b515-1a89828ed101-meteo_2018-2023.csv"
    )
    metadata_urls: ClassVar[tuple[str, ...]] = (CTD_URL, METEO_URL)

    ZONE: ClassVar[ZoneInfo] = ZoneInfo("Europe/Zurich")
    WATER_TOLERANCE: ClassVar[timedelta] = timedelta(hours=3)
    AIR_TOLERANCE: ClassVar[timedelta] = timedelta(hours=1)

    def metadata_needs_raw_download(self) -> bool:
        """``features.tsv`` is inside the archive."""
        return self._raw_files_are_gone()

    def extract_metadata(self, context: MetadataContext):
        tables = sorted(Path(context.extracted_dirs()).glob("data/zooplankton_0p5x/*/features.tsv"))
        if not tables:
            raise MetadataError("ZooLake: no features.tsv under data/zooplankton_0p5x")

        times: dict[str, datetime | None] = {}  # naive UTC, to join the sensors
        stamps: dict[str, dict] = {}  # what is recorded
        for table in tables:
            with open(table, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                _require_columns(reader.fieldnames, ("url", "timestamp"), f"ZooLake {table.parent.name}/features.tsv")
                for row in reader:
                    name = row["url"].rsplit("/", 1)[-1]
                    key = _stem(name)
                    if key in times:
                        continue
                    written = (row["timestamp"] or "").strip()
                    record = stamps[key] = {}
                    if written:
                        record["features_timestamp"] = row["timestamp"]
                    stamp, _pattern = extract_path_timestamp(name)
                    if stamp:
                        times[key] = datetime.fromisoformat(stamp).astimezone(timezone.utc).replace(tzinfo=None)
                        record.update(Timestamp=stamp, timestamp_source="epoch in the SPC file name")
                    else:
                        times[key] = self._utc(written)
                        if written:
                            record.update(
                                Timestamp=written.replace(" ", "T", 1),
                                timestamp_source="features.tsv, time zone not stated",
                            )

        images = pl.DataFrame(
            [(key, when) for key, when in times.items() if when is not None],
            schema={"key": pl.String, "time": pl.Datetime("us")},
            orient="row",
        ).sort("time")

        water = self._sensor_table(
            context.download(self.CTD_URL, "ctd_2018-2023.csv"),
            ("timestamp", "Press", "Temp"),
            # Press picks the readings at the camera's depth; it judges no value.
            pl.col("Press").cast(pl.Float64, strict=False).is_between(2.5, 3.5),
            values=("Temp",),
        )
        air = self._sensor_table(
            context.download(self.METEO_URL, "meteo_2018-2023.csv"),
            ("timestamp", "air_temperature", "rel_humidity"),
            pl.lit(True),
            values=("air_temperature", "rel_humidity"),
        )
        joined = images.join_asof(
            water.select(pl.col("time").alias("water_time"), "Temp"),
            left_on="time",
            right_on="water_time",
            strategy="nearest",
            tolerance=self.WATER_TOLERANCE,
        ).join_asof(
            air.select(pl.col("time").alias("air_time"), "air_temperature", "rel_humidity"),
            left_on="time",
            right_on="air_time",
            strategy="nearest",
            tolerance=self.AIR_TOLERANCE,
        )
        rows = {row["key"]: row for row in joined.iter_rows(named=True)}

        for key in times:
            record = {
                "Depth": 3.0,
                "depth_source": "fixed installation depth of the camera (ZooLake data paper)",
                "Latitude": 47.36641,
                "Longitude": 8.665154,
                "position_source": "Greifensee monitoring platform (ZooLake data paper), fixed installation",
                "stationid": "Greifensee monitoring platform",
                "instrument": "Dual Scripps Plankton Camera (DSPC)",
            }
            record.update(stamps[key])
            row = rows.get(key)
            if row is not None:
                if row["water_time"] is not None:
                    record.update(
                        water_temperature=number_or_text(row["Temp"]),
                        water_temperature_source="platform CTD at 2.5-3.5 m, nearest in time (zone not stated, read as UTC)",
                        water_temperature_time_offset_s=int((row["water_time"] - row["time"]).total_seconds()),
                    )
                if row["air_time"] is not None:
                    record.update(
                        air_relative_humidity=number_or_text(row["rel_humidity"]),
                        air_temperature=number_or_text(row["air_temperature"]),
                        air_measurement_source="platform weather station above the lake, nearest in time (read as UTC)",
                        air_time_offset_s=int((row["air_time"] - row["time"]).total_seconds()),
                    )
            yield key, record

    def _utc(self, local: str) -> datetime | None:
        """``local`` Swiss time as naive UTC (the first of the two in the hour repeated in autumn)."""
        try:
            wall = datetime.strptime(local, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
        return wall.replace(tzinfo=self.ZONE).astimezone(timezone.utc).replace(tzinfo=None)

    def _sensor_table(self, path: Path, columns: tuple[str, ...], select: pl.Expr, *, values: tuple[str, ...]) -> pl.DataFrame:
        """The readings of one sensor file that hold any of ``values``, as written, sorted by ``time``."""
        with open(path, newline="", encoding="utf-8-sig") as handle:
            _require_columns(next(csv.reader(handle), []), columns, f"ZooLake {path.name}", path)
        table = (
            pl.scan_csv(path, null_values=["NA", "NaN", "nan", ""], infer_schema=False)
            .select(columns)
            .with_columns(pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False).alias("time"))
            .filter(pl.col("time").is_not_null() & select & pl.any_horizontal(pl.col(c).is_not_null() for c in values))
            .sort("time")
            .collect()
        )
        if table.is_empty():
            raise MetadataError(f"ZooLake {path.name}: no usable reading")
        return table


# --- planktonset1.0 ------------------------------------------------------------------


class PlanktonSet1Metadata(MetadataExtractor):
    """PlanktonSet-1: the ISIIS physical data of cruise WS1406 (BCO-DMO 654159), joined on the minute.

    The file names hold the camera clock, which ran on local time, EDT as BCO-DMO documents
    for ``ISO_DateTime_Local``: ``Timestamp`` is that wall time with the offset -04:00, not
    converted, and the path timestamps, which would take it for UTC, are off. The towed vehicle
    undulates and the table has no seconds: depth is the range of
    the minute, the other values its median. Names without a time get no record.
    """

    DATA_URL: ClassVar[str] = "https://datadocs.bco-dmo.org/file/N7lxNOZSVKD7GJ/654159_v1_florida_straits_isiis_data.csv"
    metadata_urls: ClassVar[tuple[str, ...]] = (DATA_URL,)
    file_name_timestamps: ClassVar[bool] = False

    CRUISE: ClassVar[str] = "WS1406"
    UTC_OFFSET: ClassVar[str] = "-04:00"  # EDT
    # table column -> record key
    MEDIANS: ClassVar[dict[str, str]] = {
        "lat": "Latitude",
        "lon": "Longitude",
        "temp": "water_temperature",
        "sal": "salinity",
        "chl": "chlorophyll",
        "irradiance": "irradiance",
        "density": "seawater_density_kg_m3",
    }

    def extract_metadata(self, context: MetadataContext):
        minutes = self._minutes(context.download(self.DATA_URL, "654159_v1_florida_straits_isiis_data.csv"))
        timed = joined = 0
        for original_path in context.image_paths():
            stamp = re.match(r"(\d{14})\.(\d{3})\.", original_path.rsplit("/", 1)[-1])
            if not stamp:
                continue
            local = datetime.strptime(stamp.group(1), "%Y%m%d%H%M%S").replace(microsecond=int(stamp.group(2)) * 1000)
            record = {
                "Timestamp": f"{local.isoformat()}{self.UTC_OFFSET}",
                "timestamp_source": "camera clock in the file name (local time, EDT)",
                "instrument": "ISIIS",
                "cruise": self.CRUISE,
            }
            timed += 1
            minute = minutes.get(local.strftime("%Y-%m-%dT%H:%M"))
            if minute:
                joined += 1
                record.update(minute)
            yield self.metadata_key(original_path), record
        logger.info(f"PlanktonSet-1: {joined:,} of {timed:,} timed images found in the ISIIS physical data.")
        if timed and not joined:
            raise MetadataError("PlanktonSet-1: no image time is in the ISIIS physical data")

    def _minutes(self, path: Path) -> dict[str, dict]:
        """``{"YYYY-MM-DDTHH:MM" (local): record}`` for the cruise."""
        wanted = ("cruise_name", "cruise_id", "transect", "depth", "ISO_DateTime_Local", *self.MEDIANS)
        with open(path, newline="", encoding="utf-8-sig") as handle:
            _require_columns(next(csv.reader(handle), []), wanted, "BCO-DMO 654159", path)
        table = (
            pl.scan_csv(path, infer_schema=False)
            .select(wanted)
            .filter(pl.col("cruise_id") == self.CRUISE)
            .with_columns(
                pl.col("ISO_DateTime_Local").str.slice(0, 16).alias("minute"),
                *(pl.col(column).cast(pl.Float64, strict=False).fill_nan(None) for column in ("depth", *self.MEDIANS)),
            )
            .group_by("minute")
            .agg(
                pl.col("depth").min().alias("Depth_min"),
                pl.col("depth").max().alias("Depth_max"),
                pl.col("cruise_name").first(),
                pl.col("transect").unique().alias("transects"),
                *(pl.col(column).median() for column in self.MEDIANS),
            )
            .collect()
        )
        if table.is_empty():
            raise MetadataError(f"BCO-DMO 654159: no row for cruise {self.CRUISE}")

        minutes = {}
        for row in table.iter_rows(named=True):
            record = {key: row[column] for column, key in self.MEDIANS.items()}
            record.update(
                Depth_min=row["Depth_min"],
                Depth_max=row["Depth_max"],
                cruise_name=row["cruise_name"],
                transect=", ".join(sorted(t for t in row["transects"] if t)),
                position_source="ISIIS vehicle, median of the image's minute (BCO-DMO 654159)",
                depth_source="ISIIS vehicle, range over the image's minute (BCO-DMO 654159)",
                water_temperature_source="ISIIS vehicle, median of the image's minute (BCO-DMO 654159)",
            )
            minutes[row["minute"]] = record
        return minutes
