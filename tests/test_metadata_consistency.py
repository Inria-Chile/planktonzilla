"""
One schema for the metadata of every source: the normaliser every record passes through,
the migration of a base that still has ``Temperature``, and what each of the registry's
sources yields on the fixtures of its own tests. No network.
"""

import json
import math
import re
from collections import Counter

import datasets
import polars as pl
import pytest
from datasets import Value

from planktonzilla.dataset_import import dataset_importer, metadata
from planktonzilla.dataset_import.daplankton_importer import DAPlanktonDatasetImporter
from planktonzilla.dataset_import.metadata import NUMERIC_FIELDS, NUMERIC_RANGES, MetadataContext, normalise_record
from planktonzilla.dataset_import.metadata_sources import ecotaxa, live
from planktonzilla.paper import dataset_stats
from planktonzilla.planktonzilla_dataset import constants, frepj_tables
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from tests import test_metadata_ecotaxa as eco
from tests import test_metadata_files as files
from tests import test_metadata_live as live_fakes

# --- the normaliser ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ({"water_temperature": "12.5", "Humidity": "40"}, {"water_temperature": 12.5, "Humidity": 40.0}),
        ({"water_temperature": "nan", "Humidity": "NA", "instrument_temperature": float("inf")}, {}),
        ({"water_temperature": 40.1, "Humidity": -1, "instrument_temperature": -65.5}, {}),
        (
            {"water_temperature": -2, "instrument_temperature": 94.6},
            {"water_temperature": -2.0, "instrument_temperature": 94.6},
        ),
        ({"Latitude": "35.4", "Longitude": "137.4"}, {"Latitude": 35.4, "Longitude": 137.4}),
        ({"Latitude": 0, "Longitude": 0, "position_source": "x"}, {}),
        ({"Latitude": 0.0, "Longitude": 3.0}, {"Latitude": 0.0, "Longitude": 3.0}),
        ({"Latitude": 91, "Longitude": 3, "position_source": "x"}, {}),
        ({"Latitude": 3, "position_source": "x"}, {}),
        ({"Latitude": None, "Longitude": None, "position_source": "x"}, {}),
        ({"Depth": -999, "depth_source": "x"}, {}),
        ({"Depth_min": 99999, "Depth_max": 999999, "depth_source": "x"}, {}),
        ({"Depth_min": -0.3, "Depth_max": 999}, {"Depth_max": 999.0}),
        ({"Depth_min": 10, "Depth_max": 5, "depth_source": "x"}, {"Depth_min": 10.0, "depth_source": "x"}),
        ({"Depth": 0, "depth_source": "x"}, {"Depth": 0.0, "depth_source": "x"}),
        ({"Timestamp": "2020-01-02"}, {"Timestamp": "2020-01-02"}),
        ({"Timestamp": "2020-01-02T03:04:05+00:00"}, {"Timestamp": "2020-01-02T03:04:05+00:00"}),
        ({"Timestamp": "2020-01-02T03:04:05.25Z"}, {"Timestamp": "2020-01-02T03:04:05.250000+00:00"}),
        ({"Timestamp": "2020-01-02T03:04:05+0900"}, {"Timestamp": "2020-01-01T18:04:05+00:00"}),
        ({"Timestamp": "2020-01-02 03:04:05"}, {"Timestamp": "2020-01-02T03:04:05+00:00", "timestamp_timezone": "assumed UTC"}),
        ({"Timestamp": "2020-01-02T25:00:00", "timestamp_source": "x"}, {}),
        ({"Timestamp": "20200102"}, {}),
        ({"Timestamp": "02/01/2020"}, {}),
        ({"site": "a", "empty": "", "nothing": None}, {"site": "a"}),
    ],
)
def test_normalise_record(record, expected):
    assert normalise_record(record) == expected


def test_normalise_record_counts_what_it_drops():
    dropped = Counter()
    normalise_record(
        {"Depth_min": -999, "Latitude": 1.0, "Humidity": "NA", "Timestamp": "soon", "water_temperature": ""}, dropped
    )
    assert dropped == {"Depth_min": 1, "Latitude": 1, "Humidity": 1, "Timestamp": 1}


def test_ensure_metadata_normalises_and_logs_once(tmp_path, caplog):
    class Source(metadata.MetadataExtractor):
        def extract_metadata(self, context):
            for key in ("a", "b"):
                yield key, {"Depth": "-999", "Humidity": "5"}

    source = Source()
    source.data_dir = tmp_path
    source.http_user_agent = "test"
    source.metadata_workers = 1
    source.max_download_retries = 1
    source.ensure_metadata()

    assert source.metadata_for(["a.png"]) == [{"Humidity": 5.0}]
    assert [r.getMessage() for r in caplog.records if "left out" in r.getMessage()] == [
        "Source: values left out as unusable, by field: Depth: 2."
    ]


def test_zooscan_placeholders_in_depths_are_its_own(tmp_path, monkeypatch):
    fake = eco.FakeEcoTaxa(
        objects={1040: [eco.obj(104000000001, depth_min=999, depth_max=9999, zmin="999", net_type="wp2", acquisid=1)]},
        migrated={"87": 104000000001},
    )
    source = eco.importer(dataset_importer.ZooScanNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/87.png"])
    (record,) = eco.records(source, ["/a/87.png"])

    assert not {"Depth_min", "Depth_max", "depth_source", "zmin", "net_type"} & set(record)
    assert record["sampling_gear"] == "wp2"
    assert normalise_record({"Depth_min": 999.0}) == {"Depth_min": 999.0}  # a real depth elsewhere


# --- capture times read from file names ----------------------------------------------


def test_a_time_read_from_a_file_name_says_the_zone_was_assumed():
    stated = json.dumps({"sample_time": "2006-10-07 01:04:03+00:00"})
    ds = datasets.Dataset.from_dict(
        {
            "original_path": [
                "/a/IFCB1_2006_280_010403_00001.png",
                "/a/IFCB1_2006_280_010403_00002.png",
                "/a/SPC-EAWAG-0P5X-1589537024858496-1.jpeg",
                "/a/87.png",
            ],
            "timestamp": [None, "2006-10-07", None, "2019-05-02"],
            constants.CUSTOM_METADATA_COL: ["{}", stated, "{}", "{}"],
        }
    )

    out = gp.RedefineDataset.__new__(gp.RedefineDataset)._apply_path_timestamps(ds, "test")

    assert out.column_names == ds.column_names
    assert out[constants.CUSTOM_METADATA_COL] == ['{"timestamp_timezone": "assumed UTC"}', stated, "{}", "{}"]


# --- the migration of a base ---------------------------------------------------------


def test_a_base_with_temperature_is_migrated(monkeypatch):
    monkeypatch.setattr(mk, "_MIGRATION_BATCH", 2)
    base = datasets.Dataset.from_dict(
        {
            "dataset": ["whoi", "whoi", "isiisnet", "whoi", "whoi", "zoolake", "isiisnet"],
            "Temperature": [19.05, None, 26.5, -65.5, float("nan"), 12.0, 94.6],
            constants.CUSTOM_METADATA_COL: [
                "{}",
                '{"water_temperature": 18.21}',
                '{"temperature_source": "vehicle"}',
                '{"temperature_source": "hdr"}',
                "{}",
                '{"temperature_source": "ctd", "temperature_time_offset_s": 30}',
                '{"station": "a", "temperature_source": "vehicle"}',
            ],
            "Humidity": [1.0, 2.0, None, 3.0, 4.0, None, None],
        },
        features=datasets.Features(
            {
                "dataset": Value("string"),
                "Temperature": Value("float32"),
                constants.CUSTOM_METADATA_COL: Value("string"),
                "Humidity": Value("float32"),
            }
        ),
    )

    out = mk.migrate_water_temperature(base, where="test base")

    assert out.column_names == ["dataset", "water_temperature", constants.CUSTOM_METADATA_COL, "Humidity"]
    assert out.features["water_temperature"] == Value("float32")
    assert out["water_temperature"] == [None, pytest.approx(18.21), 26.5, None, None, 12.0, None]
    assert out["Humidity"] == [1.0, 2.0, None, 3.0, 4.0, None, None]
    assert [json.loads(text) for text in out[constants.CUSTOM_METADATA_COL]] == [
        {"instrument_temperature": 19.05, "instrument_temperature_source": "IFCB instrument .hdr, per bin"},
        {},
        {"water_temperature_source": "vehicle"},
        {},  # -65.5 is no reading of a thermometer
        {},
        {"water_temperature_source": "ctd", "water_temperature_time_offset_s": 30},
        {"station": "a"},  # 94.6 is out of range: its source goes with it
    ]
    assert mk.migrate_water_temperature(out, where="test base") is out


def test_the_migration_leaves_the_images_alone(tmp_path):
    from PIL import Image

    Image.new("RGB", (4, 4), (1, 2, 3)).save(tmp_path / "a.png")
    base = datasets.Dataset.from_dict(
        {"image": [str(tmp_path / "a.png")], "dataset": ["whoi"], "Temperature": [20.0], constants.CUSTOM_METADATA_COL: ["{}"]}
    ).cast_column("image", datasets.Image())
    base.save_to_disk(str(tmp_path / "base"))

    out = mk.migrate_water_temperature(datasets.load_from_disk(str(tmp_path / "base")), where="test base")

    out.save_to_disk(str(tmp_path / "out"))
    assert datasets.load_from_disk(str(tmp_path / "out"))[0]["image"].getpixel((0, 0)) == (1, 2, 3)


# --- the paper code, on either schema ------------------------------------------------


@pytest.mark.parametrize("column", ["Temperature", "water_temperature"])
def test_the_paper_statistics_read_either_temperature_column(column):
    frame = pl.LazyFrame({"dataset": ["whoi", "isiisnet"], column: [12.0, None]})

    assert dataset_stats.temperature_values(frame) == {"images": 1, "sources": ["whoi"], "min": 12.0, "max": 12.0}
    assert dataset_stats.metadata_coverage(frame).filter(pl.col("dataset") == "(all)")[column].to_list() == [0.5]


# --- every source of the registry ----------------------------------------------------


def _raw(importer) -> list[dict]:
    """What the extractor yields, before ``ensure_metadata`` normalises it."""
    return [record for _key, record in importer.extract_metadata(MetadataContext(importer))]


def _ecotaxa(tmp_path, monkeypatch, cls, project, row, migrated=True):
    fake = eco.FakeEcoTaxa(objects={project: [row]}, migrated={"5": row["objid"]} if migrated else {})
    name = "a/5.png" if migrated else f"a/{row['orig_id']}.jpg"
    return _raw(eco.importer(cls, tmp_path, monkeypatch, fake, [name]))


def _zooscan(tmp_path, monkeypatch):
    row = eco.obj(104000000001, acquisid=1, net_type="wp2", net_mesh="200", tot_vol="12", duration="5", stationid="s1")
    return _ecotaxa(tmp_path, monkeypatch, dataset_importer.ZooScanNetDatasetImporter, 1040, row)


def _flowcam(tmp_path, monkeypatch):
    row = eco.obj(309700000001, samplinggear="net", serialno="7")
    return _ecotaxa(tmp_path, monkeypatch, dataset_importer.FlowCAMNetDatasetImporter, 3097, row)


def _uvp6(tmp_path, monkeypatch):
    row = eco.obj(459100000001, pixel="0.073", stationid="s1")
    return _ecotaxa(tmp_path, monkeypatch, dataset_importer.UVP6NetDatasetImporter, 4591, row)


def _planktoscope(tmp_path, monkeypatch):
    row = eco.obj(1, orig_id="one", sampling_gear="net")
    return _ecotaxa(tmp_path, monkeypatch, dataset_importer.PlanktoScopeDatasetImporter, 15535, row, migrated=False)


def _zoocam(tmp_path, monkeypatch):
    measured = [2857, 2857, 494823, 72, 239, 239, 58.950602, 173.19671, 550.416306]
    source = eco.importer(dataset_importer.ZooCAMNetDatasetImporter, tmp_path, monkeypatch, eco.FakeEcoTaxa(), ["a/11.png"])
    source.extracted_dirs = eco.features(tmp_path, "ZooCamNet", eco.ZOOCAM_MEASURES, [[11, *measured]])
    theirs = dict.fromkeys(ecotaxa.ZooCAMPelgasMetadata.CONTEXT, "")
    theirs |= {
        "objid": "415347546",
        "object_id": "PELGAS_1",
        "object_lat": "43.6",
        "object_lon": "-2.3",
        "object_date": "20160501",
        "object_time": "2201",
        "object_depth_min": "0",
        "object_depth_max": "30",
        "sample_station": "s1",
        "sample_fishingvolume": "12",
        **dict(zip((f"object_{name}" for name in eco.ZOOCAM_MEASURES), map(str, measured))),
    }
    cache = source.metadata_cache_dir
    cache.mkdir(parents=True)
    (cache / "pelgas_zoocam_101092.tsv").write_text("\t".join(theirs) + "\n" + "\t".join(theirs.values()) + "\n")
    return _raw(source)


def _isiis(tmp_path, monkeypatch):
    names = list(ecotaxa.ISIISEcoTaxaMetadata.MEASURED)
    shape = dict(zip(names, (442, 589, 119.6, 0.214, 1042.9, 9857.6)))
    match = eco.obj(336400000001, temp=26.45, salinity=38.0, **shape)
    fake = eco.FakeEcoTaxa(objects={3364: [match], 3846: [], 3909: []})
    monkeypatch.setattr(eco.FakeEcoTaxa, "_codes", lambda self, project: {})
    source = eco.importer(dataset_importer.ISIISNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/21.png"])
    source.extracted_dirs = eco.features(tmp_path, "ISIISNet", names, [[21, *shape.values()]])
    return _raw(source)


def _uvp5(tmp_path, monkeypatch):
    importer = dataset_importer.GlobalUVP5NetDatasetImporter(data_dir=tmp_path)
    archive = files.uvp5_zip(tmp_path / "120871.zip")
    monkeypatch.setattr(importer, "fetch_uris", lambda uris, manager, **kwargs: str(archive))
    return _raw(importer)


def _medplanktonset(tmp_path, monkeypatch):
    importer = dataset_importer.MedPlanktonSetDatasetImporter(data_dir=tmp_path)
    files.cached(importer, "list_of_images.csv", "ROI,sampling_station\nD20200101_IFCB1_1,LTER-MC\n")
    return _raw(importer)


def _daplankton(tmp_path, monkeypatch):
    importer = DAPlanktonDatasetImporter(data_dir=tmp_path)
    files.images(importer, "a/sea_cs_a1.jpg", "a/lab_fc_a1.png")
    return _raw(importer)


def _zoolake(tmp_path, monkeypatch):
    return _raw(files.zoolake(tmp_path))


def _planktonset(tmp_path, monkeypatch):
    importer = dataset_importer.PlanktonSet1DatasetImporter(data_dir=tmp_path)
    files.cached(importer, "654159_v1_florida_straits_isiis_data.csv", files.ISIIS)
    files.images(importer, "shrimp/20140606234105.254.0305_000_crop_1351.jpg")
    return _raw(importer)


def _whoi(tmp_path, monkeypatch):
    extractor = live_fakes._extractor(live.WHOIMetadata, tmp_path, [f"/a/{live_fakes._BIN}_00001.png"])
    records, _ = live_fakes._run(extractor, live_fakes._whoi_routes())
    return list(records.values())


def _jedi(tmp_path, monkeypatch):
    extractor = live_fakes._extractor(live.JEDIOceansMetadata, tmp_path)
    routes = {
        live.JEDI_CSV_URL: live_fakes._zip("oceans_cpis_validated.csv", live_fakes._JEDI_CSV),
        live.JEDI_CONDTEMP_URL: live_fakes._condtemp_zip(),
    }
    records, _ = live_fakes._run(extractor, routes)
    return list(records.values())


def _frepj(tmp_path, monkeypatch):
    header = "ID,Class,Order ,Family,Genus,Species,Others ,Sampling site,Sampling date\n"
    tables = {
        "Table_S1.csv": "site,North latitude,East latitude,date\nAkigawa Dam,35.4,137.4,2018.03.15\n",
        "Table_S3.csv": header + "1,a,b,c,d,e,male,akigawadam,2018.03.15\n",
        "Table_S4.csv": header,
        "crosswalk.csv": "site_token,resolved_site,Latitude,Longitude\nakigawadam,Akigawa Dam,35.4,137.4\n",
    }
    for name, text in tables.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    sidecars = {name: tmp_path / name for name in tables}
    sidecars[frepj_tables.CROSSWALK_SIDECAR_KEY] = tmp_path / "crosswalk.csv"
    extractor = live_fakes._extractor(live.FREPJMetadata, tmp_path, ["/a/40_1.jpg"], ensure_sidecars=lambda: sidecars)
    records, _ = live_fakes._run(extractor, {})
    return list(records.values())


def _tara(tmp_path, monkeypatch):
    records, _ = live_fakes._run(live_fakes._tara(tmp_path, live_fakes._ROWS), live_fakes._TARA_ROUTES)
    return list(records.values())


EXTRACTED = {
    "isiisnet": _isiis,
    "whoi": _whoi,
    "flowcamnet": _flowcam,
    "medplanktonset": _medplanktonset,
    "uvp6net": _uvp6,
    "zoocamnet": _zoocam,
    "zooscan": _zooscan,
    "planktonset1.0": _planktonset,
    "planktoscope": _planktoscope,
    "global_uvp5": _uvp5,
    "jedioceans": _jedi,
    "zoolake": _zoolake,
    "frepj": _frepj,
    "daplankton": _daplankton,
    # One extractor for the four deposits.
    "tara_pacific_bongo": _tara,
    "tara_pacific_decknet": _tara,
    "tara_pacific_hsn": _tara,
    "tara_pacific_manta": _tara,
}
WITHOUT_METADATA = {
    "lensless": dataset_importer.LenslessDatasetImporter,
    "syke_ifcb_2022": dataset_importer.SYKEIFCB2022DatasetImporter,
    "sykezooscan2024": dataset_importer.SYKEZooScan2024DatasetImporter,
}
RETIRED_KEYS = {
    "Temperature",
    "temperature_source",
    "temperature_time_offset_s",
    "station",
    "sampling_station",
    "net_type",
    "samplinggear",
    "pixel_size_mm",
}


def test_every_source_of_the_registry_is_checked():
    assert len(constants.DATASET_IMPORT_CONFIGS) == 21
    assert set(EXTRACTED) | set(WITHOUT_METADATA) == set(constants.DATASET_IMPORT_CONFIGS)


@pytest.mark.parametrize("name", WITHOUT_METADATA)
def test_a_source_without_metadata_has_none(name, tmp_path):
    assert not WITHOUT_METADATA[name](data_dir=tmp_path).has_metadata


def _check_schema(record: dict) -> None:
    assert not RETIRED_KEYS & set(record), record
    for name in NUMERIC_FIELDS:
        if name in record:
            low, high = NUMERIC_RANGES[name]
            assert type(record[name]) is float and math.isfinite(record[name]) and low <= record[name] <= high, name
    assert ("Latitude" in record) == ("Longitude" in record)
    if "Latitude" in record:
        assert (record["Latitude"], record["Longitude"]) != (0, 0) and record["position_source"]
    if {"Depth", "Depth_min", "Depth_max"} & set(record):
        assert record["depth_source"]
    if "Depth_min" in record and "Depth_max" in record:
        assert record["Depth_min"] <= record["Depth_max"]
    for name in ("water_temperature", "instrument_temperature"):
        if name in record:
            assert record[f"{name}_source"]
    if "Timestamp" in record:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00)?", record["Timestamp"])
    assert record.get("timestamp_timezone", "assumed UTC") == "assumed UTC"
    assert type(record.get("ecotaxa_project", 0)) is int
    assert type(record.get("pixel_size_um", 0.0)) in (int, float)


@pytest.mark.parametrize("name", EXTRACTED)
def test_what_a_source_yields_obeys_the_schema(name, tmp_path, monkeypatch):
    raw = EXTRACTED[name](tmp_path, monkeypatch)

    assert raw
    for record in raw:
        assert not RETIRED_KEYS & set(record), record
        _check_schema(normalise_record(record))


# Sources whose fixtures publish a time of day for which no zone is stated.
@pytest.mark.parametrize("name", ["isiisnet", "uvp6net", "zooscan", "planktoscope", "zoocamnet", "tara_pacific_hsn"])
def test_a_time_without_a_stated_zone_is_flagged(name, tmp_path, monkeypatch):
    (record, *_) = [normalise_record(record) for record in EXTRACTED[name](tmp_path, monkeypatch)]
    assert "T" in record["Timestamp"] and record["timestamp_timezone"] == "assumed UTC"
