"""The metadata extracted from files, on small copies of the real formats. No network."""

import gzip
import io
import json
import zipfile
from pathlib import Path

import pytest
import requests

from planktonzilla.dataset_import.daplankton_importer import DAPlanktonDatasetImporter
from planktonzilla.dataset_import.dataset_importer import (
    GlobalUVP5NetDatasetImporter,
    LenslessDatasetImporter,
    MedPlanktonSetDatasetImporter,
    PlanktonSet1DatasetImporter,
    SYKEIFCB2022DatasetImporter,
    SYKEZooScan2024DatasetImporter,
    ZooLakeDatasetImporter,
)
from planktonzilla.dataset_import.metadata import MetadataContext, MetadataError
from planktonzilla.planktonzilla_dataset.timestamps import extract_path_timestamp


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a unit test reached for the network")

    monkeypatch.setattr(requests.Session, "request", refuse)


def cached(importer, name: str, text: str) -> Path:
    """Put a file where ``MetadataContext.download`` would have put it."""
    path = MetadataContext(importer).cache_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def images(importer, *paths: str) -> None:
    for path in paths:
        target = Path(importer.imagefolder_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()


def records(importer, *original_paths: str) -> list[dict]:
    importer.ensure_metadata()
    return importer.metadata_for(list(original_paths))


@pytest.mark.parametrize("cls", [SYKEIFCB2022DatasetImporter, SYKEZooScan2024DatasetImporter, LenslessDatasetImporter])
def test_sources_without_per_image_records_extract_nothing(cls, tmp_path):
    assert not cls(data_dir=tmp_path).has_metadata


# --- global_uvp5 ---------------------------------------------------------------------

SAMPLES = (
    "sample_id\tsample_name\tproject\tlat\tlon\tdatetime\tpixel_size\tuvp_model\n"
    '17\t"dewex_leg1_34"\t"uvp5_sn005_dewex_2013_winter"\t41.25017\t7.23283\t2013-02-13T14:10:42Z\t0.147\t"SD"\n'
)
VOLUMES = "sample_id\tmid_depth_bin\twater_volume_imaged\n17\t7.5\t59.22\n"
OBJECTS = (
    "object_id\tobject_name\tsample_id\tdepth\tmid_depth_bin\ttaxon\tclassif_author\tmean\n"
    '13018578\t"dewex_leg1_34_1"\t17\t6.2\t7.5\t"detritus"\t"user_25"\t204.26\n'
    '13051224\t"dewex_leg1_34_2"\t17\t26.4\t27.5\t"detritus"\t"user_25"\t217.44\n'
)


def uvp5_zip(path: Path, objects: str = OBJECTS) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in (("samples.tsv.gz", SAMPLES), ("samples_volume.tsv.gz", VOLUMES), ("objects.tsv.gz", objects)):
            buffer = io.BytesIO()
            with gzip.GzipFile(fileobj=buffer, mode="wb") as handle:
                handle.write(text.encode())
            archive.writestr(name, buffer.getvalue())
    return path


def test_uvp5_joins_objects_with_their_profile(tmp_path, monkeypatch):
    importer = GlobalUVP5NetDatasetImporter(data_dir=tmp_path)
    archive = uvp5_zip(tmp_path / "120871.zip")
    asked = []
    monkeypatch.setattr(importer, "fetch_uris", lambda uris, manager, **kwargs: asked.append(uris) or str(archive))

    first, second, unknown = records(importer, "/detritus/13018578.jpg", "/detritus/13051224.jpg", "/detritus/1.jpg")

    assert asked == [importer.OBJECTS_URL]
    assert first["ObjID"] == "13018578"
    assert first["Depth"] == 6.2
    assert (first["Latitude"], first["Longitude"]) == (41.25017, 7.23283)
    assert first["Timestamp"] == "2013-02-13T14:10:42Z"
    assert "start of the UVP5 profile" in first["timestamp_source"]
    assert first["cruise"] == "uvp5_sn005_dewex_2013_winter"
    assert first["depth_bin_water_volume_imaged_l"] == 59.22
    assert "depth_bin_water_volume_imaged_l" not in second  # that bin has no volume row
    assert not {"classif_author", "mean", "taxon"} & set(first)
    assert unknown == {}


def test_uvp5_remembers_the_zip_the_import_fetched(tmp_path, monkeypatch):
    importer = GlobalUVP5NetDatasetImporter(data_dir=tmp_path, raw_files_from="origin")
    archive = uvp5_zip(tmp_path / "120871.zip")

    class Manager:
        def download(self, uris):
            return str(archive)

    importer.fetch_uris(importer.OBJECTS_URL, Manager())

    assert importer._metadata_zip() == archive


def test_uvp5_refuses_a_truncated_table(tmp_path):
    importer = GlobalUVP5NetDatasetImporter(data_dir=tmp_path)
    importer.__dict__["_objects_zip"] = uvp5_zip(tmp_path / "120871.zip", OBJECTS + "13051225\tcut\n")

    with pytest.raises(MetadataError, match="fields"):
        importer.ensure_metadata()
    assert not importer.metadata_table_path.exists()


# --- medplanktonset ------------------------------------------------------------------


def test_medplanktonset_station_of_each_roi(tmp_path):
    importer = MedPlanktonSetDatasetImporter(data_dir=tmp_path)
    cached(
        importer,
        "list_of_images.csv",
        "ROI,class,sampling_station\n"
        "D20230719T072550_IFCB181_00148,Akashiwo_sanguinea,LTER-MC\n"
        "D20240219T232316_IFCB181_04648,Pseudo-nitzschia_spp._5_cells,Torre del Greco\n"
        "D20240219T232316_IFCB181_04648,Pseudo-nitzschia_spp._6_cells,Torre del Greco\n",
    )

    named, unplaced = records(
        importer,
        "/Akashiwo_sanguinea/D20230719T072550_IFCB181_00148.png",
        "/Pseudo-nitzschia_spp._6_cells/D20240219T232316_IFCB181_04648.png",
    )

    assert (named["Latitude"], named["Longitude"]) == (40.8083, 14.25)
    assert "NEREA" in named["position_source"]
    assert named["instrument"] == "IFCB181"
    assert unplaced["stationid"] == "Torre del Greco"
    assert not {"Latitude", "Longitude", "position_source", "Depth", "ObjID"} & set(unplaced)


def test_a_download_that_is_not_the_table_is_not_kept(tmp_path):
    importer = MedPlanktonSetDatasetImporter(data_dir=tmp_path)
    path = cached(importer, "list_of_images.csv", "<html>busy</html>\n")

    with pytest.raises(MetadataError, match="missing column"):
        importer.ensure_metadata()
    assert not path.exists()


# --- daplankton ----------------------------------------------------------------------


def test_daplankton_places_the_sea_cytosense_images_only(tmp_path):
    importer = DAPlanktonDatasetImporter(data_dir=tmp_path)
    paths = [
        "Dinophysis_acuminata/sea_cs_Dinophysis_acuminata00001.jpg",
        "Dinophysis_acuminata/sea_ifcb_Dinophysis_acuminata00001.png",
        "Pseudopedinella_sp/lab_cs_Pseudopedinella_sp00001.jpg",
        "Pseudopedinella_sp/lab_fc_Pseudopedinella_sp00001.png",
    ]
    images(importer, *paths)

    sea_cs, sea_ifcb, lab_cs, lab_fc = records(importer, *(f"/{path}" for path in paths))

    assert (sea_cs["Latitude"], sea_cs["Longitude"]) == (59.7807, 21.3688)
    assert sea_cs["sampling_period"] == "2020-07/2020-08"
    assert sea_ifcb == {"subset": "sea", "instrument": "IFCB"}
    assert lab_cs == {"subset": "lab", "instrument": "CytoSense"}
    assert lab_fc == {"subset": "lab", "instrument": "FlowCam"}


# --- zoolake -------------------------------------------------------------------------

# 1526947357 is 2018-05-22 00:02:37 UTC (summer), 1582020578 is 2020-02-18 10:09:38 UTC
# (winter), and the last two are 00:30 and 01:30 UTC on the night the clocks went back,
# both written 02:30 locally.
SUMMER = "SPC-EAWAG-0P5X-1526947357532857-1089211110251-001479-018-2234-622-60-52"
WINTER = "SPC-EAWAG-0P5X-1582020578470828-2766097525533-005689-073-1588-724-104-64"
BEFORE = "SPC-EAWAG-0P5X-1540686600000000-1-000001-001-1-1-1-1"
AFTER = "SPC-EAWAG-0P5X-1540690200000000-1-000002-001-1-1-1-1"


def zoolake(tmp_path) -> ZooLakeDatasetImporter:
    importer = ZooLakeDatasetImporter(data_dir=tmp_path)
    table = tmp_path / "extracted" / "data" / "zooplankton_0p5x" / "ceratium" / "features.tsv"
    table.parent.mkdir(parents=True)
    rows = [
        (SUMMER, "2018-05-22 02:02:37"),
        (WINTER, "2020-02-18 11:09:38"),
        (BEFORE, "2018-10-28 02:30:00"),
        (AFTER, "2018-10-28 02:30:00"),
        ("no_epoch_in_this_name", "2018-07-01 14:00:00"),
    ]
    table.write_text(
        "url\ttimestamp\tfile_size\tarea\n" + "".join(f"images/00000/{name}.jpeg\t{when}\t8.6\t1234\n" for name, when in rows),
        encoding="utf-8",
    )
    importer.extracted_dirs = str(tmp_path / "extracted")
    cached(
        importer,
        "ctd_2018-2023.csv",
        '"timestamp","Press","Temp","CondF"\n'
        "2018-05-22 00:07:02,0.89,18.326,0.33\n"
        "2018-05-22 00:07:08,3.0,12.5,0.33\n"
        "2018-05-22 00:07:09,9.0,6.0,0.33\n"
        "2018-05-22 00:07:10,3.1,NA,0.33\n"
        "2020-02-18 14:00:00,3.0,5.0,0.33\n",
    )
    cached(
        importer,
        "meteo_2018-2023.csv",
        '"timestamp","windspeed","air_temperature","rel_humidity"\n'
        "2018-05-22 00:11:22,NA,12.9,80.6\n"
        "2020-02-18 10:00:03,NA,NA,70\n",
    )
    return importer


def test_zoolake_times_depth_platform_and_sensors(tmp_path):
    importer = zoolake(tmp_path)

    summer, winter, before, after = records(importer, *(f"/ceratium/{n}.jpeg" for n in (SUMMER, WINTER, BEFORE, AFTER)))

    # The value the path timestamps read from the name, so that the build keeps it and its provenance.
    assert summer["Timestamp"] == "2018-05-22T00:02:37.532857+00:00" == extract_path_timestamp(f"/c/{SUMMER}.jpeg")[0]
    assert summer["timestamp_source"] == "epoch in the SPC file name"
    assert winter["Timestamp"] == "2020-02-18T10:09:38.470828+00:00"
    (unnamed,) = importer.metadata_for(["/ceratium/no_epoch_in_this_name.jpeg"])
    assert unnamed["Timestamp"] == "2018-07-01T14:00:00"
    assert unnamed["timestamp_source"] == "features.tsv, time zone not stated"
    assert before["Timestamp"] == "2018-10-28T00:30:00+00:00"
    assert after["Timestamp"] == "2018-10-28T01:30:00+00:00"
    assert summer["Depth"] == 3.0
    assert (summer["Latitude"], summer["Longitude"]) == (47.36641, 8.665154)
    assert summer["water_temperature"] == 12.5
    assert summer["water_temperature_time_offset_s"] == 270
    assert summer["air_relative_humidity"] == 80.6
    assert "Humidity" not in summer
    assert "area" not in summer
    # The CTD cast is almost four hours away; the weather row has no air temperature.
    assert "water_temperature" not in winter and "water_temperature_source" not in winter
    assert winter["air_relative_humidity"] == 70
    assert "air_temperature" not in winter
    assert "water_temperature" not in before and "air_relative_humidity" not in before


def test_zoolake_fails_without_features_tables(tmp_path):
    importer = ZooLakeDatasetImporter(data_dir=tmp_path)
    importer.extracted_dirs = str(tmp_path)

    with pytest.raises(MetadataError, match=r"features\.tsv"):
        importer.ensure_metadata()


# --- planktonset1.0 ------------------------------------------------------------------

ISIIS = (
    "cruise_name,cruise_id,transect,depth,ISO_DateTime_Local,lat,lon,temp,sal,press,density,chl,irradiance,oxygen\n"
    "OSTRICH_2014,WS1406,OST14-L1,45.0,2014-06-06T23:41:00.000000,24.342,-81.476,26.6,36.44,45.3,1024.1,0.05,,\n"
    "OSTRICH_2014,WS1406,OST14-L1,54.0,2014-06-06T23:41:00.000000,24.344,-81.478,26.8,36.44,54.3,1024.1,0.07,,\n"
    "OTHER,WS15161,X,1.0,2014-06-06T23:41:00.000000,0,0,0,0,0,0,0,0,\n"
)


def test_planktonset_joins_the_minute_and_keeps_the_camera_clock(tmp_path):
    importer = PlanktonSet1DatasetImporter(data_dir=tmp_path)
    cached(importer, "654159_v1_florida_straits_isiis_data.csv", ISIIS)
    paths = [
        "shrimp/20140606234105.254.0305_000_crop_1351.jpg",
        "shrimp/20140601000000.000.0001_000_crop_1.jpg",
        "shrimp/0a1b2c3d.jpg",
    ]
    images(importer, *paths)

    joined, unmatched, unnamed = records(importer, *(f"/{path}" for path in paths))

    assert importer.file_name_timestamps is False
    assert joined["Timestamp"] == "2014-06-06T23:41:05.254000-04:00"
    assert (joined["Depth_min"], joined["Depth_max"]) == (45.0, 54.0)
    assert joined["Latitude"] == pytest.approx(24.343)
    assert joined["water_temperature"] == pytest.approx(26.7)
    assert joined["transect"] == "OST14-L1"
    assert "irradiance" not in joined and "Humidity" not in joined
    assert set(unmatched) == {"Timestamp", "timestamp_source", "instrument", "cruise"}
    assert unnamed == {}


def test_planktonset_refuses_a_table_that_matches_no_image(tmp_path):
    importer = PlanktonSet1DatasetImporter(data_dir=tmp_path)
    cached(importer, "654159_v1_florida_straits_isiis_data.csv", ISIIS)
    images(importer, "shrimp/20140601000000.000.0001_000_crop_1.jpg")

    with pytest.raises(MetadataError, match="no image time"):
        importer.ensure_metadata()


def test_records_are_plain_json(tmp_path):
    importer = zoolake(tmp_path)
    for _key, record in importer.extract_metadata(MetadataContext(importer)):
        json.dumps(record, allow_nan=False)
