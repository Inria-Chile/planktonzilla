"""
One schema for the metadata of every source, and no source value altered: what a record
keeps, what ``validation_issues`` says, the migration of a base that still has
``Temperature`` and ``Humidity``, and what each of the registry's sources yields on the
fixtures of its own tests. No network.
"""

import json
import math

import datasets
import numpy as np
import polars as pl
import pytest
from datasets import Value

from planktonzilla.dataset_import import dataset_importer, metadata
from planktonzilla.dataset_import.daplankton_importer import DAPlanktonDatasetImporter
from planktonzilla.dataset_import.metadata import CONSUMED_KEYS, MetadataContext, finite_number, normalise_record
from planktonzilla.dataset_import.metadata_sources import ecotaxa, live
from planktonzilla.paper import dataset_stats
from planktonzilla.paper import metadata as paper_metadata
from planktonzilla.planktonzilla_dataset import constants, frepj_tables, validation
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from tests import test_metadata_ecotaxa as eco
from tests import test_metadata_files as files
from tests import test_metadata_live as live_fakes

FLOATS = validation.FLOAT_COLUMNS
ISSUES = constants.VALIDATION_COL

# --- what a record keeps --------------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        {"water_temperature": "12.5", "instrument_humidity": "NA", "instrument_temperature": -65.5},
        {"water_temperature": 40.1, "Humidity": -1},
        {"Latitude": 0, "Longitude": 0, "position_source": "x"},
        {"Latitude": 91, "position_source": "x"},
        {"Depth_min": 99999, "Depth_max": -999, "depth_source": "x"},
        {"Timestamp": "2020-01-02 03:04:05"},
        {"Timestamp": "2020-01-02T03:04:05+0900"},
        {"Timestamp": "02/01/2020", "timestamp_source": "x"},
    ],
)
def test_normalise_record_changes_no_recorded_value(record):
    assert normalise_record(record) == record


def test_normalise_record_leaves_out_only_what_was_not_recorded():
    record = {"a": "", "b": None, "c": "  ", "d": float("nan"), "e": "NaN", "f": 0, "g": "NA", "h": float("inf")}
    assert normalise_record(record) == {"f": 0, "g": "NA", "h": "inf"}


def test_ensure_metadata_keeps_the_values(tmp_path):
    class Source(metadata.MetadataExtractor):
        def extract_metadata(self, context):
            yield "a", {"Depth": "-999", "instrument_humidity": "150", "Latitude": "north"}

    source = Source()
    source.data_dir = tmp_path
    source.http_user_agent = "test"
    source.metadata_workers = 1
    source.max_download_retries = 1
    source.ensure_metadata()

    assert source.metadata_for(["a.png"]) == [{"Depth": "-999", "instrument_humidity": "150", "Latitude": "north"}]


# --- the columns and what is said about them -------------------------------------------


def _flatten(records: list[dict]) -> datasets.Dataset:
    redefiner = gp.RedefineDataset.__new__(gp.RedefineDataset)
    redefiner.metadata_cols_final = [name for name in constants.METADATA_COLS]
    texts = [json.dumps(record, default=metadata._plain) for record in records]
    return redefiner._flatten_metadata(datasets.Dataset.from_dict({"metadata": texts}))


def _built(records: list[dict], source: str = "isiisnet", path: str = "/a/87.png") -> list[dict]:
    """The rows the build writes for ``records``, with their ``validation_issues`` read."""
    ds = _flatten(records)
    ds = ds.add_column("dataset", [source] * len(ds)).add_column("original_path", [path] * len(ds))
    out = validation.add_validation_issues(ds, where="test", check_file_date=True)
    assert out.remove_columns(ISSUES).to_list() == ds.remove_columns(ISSUES).to_list()  # nothing else moves
    return [{**row, ISSUES: json.loads(row[ISSUES])} for row in out.to_list()]


@pytest.mark.parametrize(
    ("record", "source", "said"),
    [
        ({"Latitude": 91, "Longitude": 3}, "isiisnet", ["Latitude 91.0 is outside [-90, 90]"]),
        ({"Latitude": 1, "Longitude": 181}, "isiisnet", ["Longitude 181.0 is outside [-180, 180]"]),
        ({"Latitude": 3}, "isiisnet", ["Latitude 3.0 is recorded without a usable Longitude"]),
        ({"Latitude": 0, "Longitude": 0}, "isiisnet", ["Latitude 0.0 and Longitude 0.0: both are zero"]),
        ({"Depth": -999}, "isiisnet", ["Depth_min -999.0 is a placeholder", "Depth_max -999.0 is a placeholder"]),
        ({"Depth_min": -0.3, "Depth_max": 5}, "isiisnet", ["Depth_min -0.3 is negative"]),
        ({"Depth_min": 10, "Depth_max": 5}, "isiisnet", ["Depth_min 10.0 is greater than Depth_max 5.0"]),
        ({"water_temperature": 40.1}, "isiisnet", ["water_temperature 40.1 is outside [-2, 40]"]),
        ({"instrument_temperature": 101}, "whoi", ["instrument_temperature 101.0 is outside [-50, 100]"]),
        ({"instrument_humidity": -1}, "whoi", ["instrument_humidity -1.0 is outside [0, 100]"]),
        ({"Latitude": "north", "Longitude": 3}, "isiisnet", ["Latitude is not a number: 'north'"]),
        ({"Depth": "deep"}, "isiisnet", ["Depth is not a number: 'deep'"]),
        ({"instrument_humidity": " n/a"}, "whoi", ["instrument_humidity is not a number: ' n/a'"]),
        ({"Timestamp": "02/01/2020"}, "isiisnet", ["timestamp '02/01/2020' is not ISO 8601"]),
        ({"Timestamp": "1970-01-01"}, "isiisnet", ["timestamp '1970-01-01' is before 1990"]),
        ({"Timestamp": "2999-01-01"}, "isiisnet", ["timestamp '2999-01-01' is in the future"]),
        ({"nb_jar": "999"}, "zooscan", ["nb_jar '999' is a placeholder of this source"]),
        ({"Depth": 999}, "zooscan", ["Depth_min 999.0 is a placeholder of this source"]),
        ({"Depth": 999}, "isiisnet", []),  # a real depth elsewhere
        ({"Timestamp": "2020-01-02T12:00:00"}, "zooscan", ["timestamp time '12:00:00' is a placeholder of this source"]),
        ({"Timestamp": "2020-01-02T00:00:00"}, "zoocamnet", ["timestamp time '00:00:00' is a placeholder of this source"]),
        ({"ship": "99999"}, "tara_pacific_hsn", ["ship '99999' is a placeholder"]),
        ({"sampling_gear": "WP2_200Âµm"}, "zoocamnet", ["sampling_gear 'WP2_200Âµm' has wrongly encoded characters"]),
        ({"sampling_date": "akanko1"}, "frepj", ["sampling_date 'akanko1' could not be read as a date"]),
        ({"Timestamp": "2020-01-02 03:04:05"}, "isiisnet", []),  # an unstated zone is not an issue
    ],
)
def test_a_bad_value_is_flagged_and_kept(record, source, said):
    (row,) = _built([record], source)

    for expected in said:
        assert expected in row[ISSUES]
    assert bool(said) == bool(row[ISSUES]), row[ISSUES]
    _assert_reaches_the_columns(record, row)


def test_a_date_that_disagrees_with_the_file_name_is_flagged_and_kept():
    path = "/a/IFCB1_2006_280_010403_00001.png"

    (row,) = _built([{"Timestamp": "2007-01-01"}], "whoi", path)

    assert row["timestamp"] == "2007-01-01"
    assert row[ISSUES] == ["timestamp '2007-01-01' disagrees with the date in the file name (2006-10-07)"]


def test_a_recorded_time_of_day_is_not_replaced_by_the_file_names():
    ds = datasets.Dataset.from_dict(
        {
            "original_path": ["/a/IFCB1_2006_280_010403_00001.png"],
            "timestamp": ["2006-10-07T23:00:00"],
            constants.CUSTOM_METADATA_COL: ["{}"],
        }
    )

    out = gp.RedefineDataset.__new__(gp.RedefineDataset)._apply_path_timestamps(ds, "test")

    assert out["timestamp"] == ["2006-10-07T23:00:00"]


def test_sources_whose_file_names_are_not_dated_are_the_importers_own():
    classes = {
        "jedioceans": live.JEDIOceansMetadata,
        "planktonset1.0": dataset_importer.PlanktonSet1DatasetImporter,
        "planktoscope": dataset_importer.PlanktoScopeDatasetImporter,
    }
    assert set(classes) == validation.UNDATED_FILE_NAMES
    assert not any(cls.file_name_timestamps for cls in classes.values())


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


def test_a_base_with_temperature_and_humidity_is_migrated(monkeypatch):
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
            "Humidity": [14.76, 150.0, None, 3.0, float("nan"), None, None],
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

    out = mk.migrate_base_metadata(base, where="test base")

    assert out.column_names == ["dataset", "water_temperature", constants.CUSTOM_METADATA_COL, ISSUES]
    assert out.features["water_temperature"] == Value("float32")
    assert out["water_temperature"] == [None, pytest.approx(18.21), 26.5, None, None, 12.0, pytest.approx(94.6)]
    assert [json.loads(text) for text in out[constants.CUSTOM_METADATA_COL]] == [
        {
            "instrument_temperature": 19.05,
            "instrument_temperature_source": "IFCB instrument .hdr, per bin",
            "instrument_humidity": 14.76,
        },
        {"instrument_humidity": 150.0},
        {"water_temperature_source": "vehicle"},
        {"instrument_temperature": -65.5, "instrument_temperature_source": "hdr", "instrument_humidity": 3.0},
        {},
        {"water_temperature_source": "ctd", "water_temperature_time_offset_s": 30},
        {"station": "a", "water_temperature_source": "vehicle"},
    ]
    assert [json.loads(text) for text in out[ISSUES]] == [
        [],
        ["instrument_humidity 150.0 is outside [0, 100]"],
        [],
        ["instrument_temperature -65.5 is outside [-50, 100]"],
        [],
        [],
        ["water_temperature 94.6 is outside [-2, 40]"],
    ]
    assert mk.migrate_base_metadata(out, where="test base").to_list() == out.to_list()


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
    """What the extractor yields, before ``ensure_metadata`` leaves its blanks out."""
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
    "Humidity",
}


def test_every_source_of_the_registry_is_checked():
    assert len(constants.DATASET_IMPORT_CONFIGS) == 21
    assert set(EXTRACTED) | set(WITHOUT_METADATA) == set(constants.DATASET_IMPORT_CONFIGS)


@pytest.mark.parametrize("name", WITHOUT_METADATA)
def test_a_source_without_metadata_has_none(name, tmp_path):
    assert not WITHOUT_METADATA[name](data_dir=tmp_path).has_metadata


def _assert_reaches_the_columns(record: dict, row: dict) -> None:
    """Every value of ``record`` is in the row: in its column, in ``custom_metadata`` or quoted in an issue."""
    record = json.loads(json.dumps(normalise_record(record), default=metadata._plain))
    custom = json.loads(row[constants.CUSTOM_METADATA_COL])

    def in_column(column, value):
        if finite_number(value) is None:
            assert row[column] is None and any(repr(value) in issue for issue in row[ISSUES]), column
        else:
            assert row[column] == float(np.float32(finite_number(value))), column

    for name, value in record.items():
        if name == "Depth":
            in_column("Depth_min", value)
            in_column("Depth_max", value)
        elif name in FLOATS:
            in_column(name, value)
        elif name in ("ObjID", "BinID"):
            assert row["ObjID"] == str(record.get("ObjID", value))
        elif name == "Timestamp":
            assert row["timestamp"] == value
        else:
            assert name not in CONSUMED_KEYS and custom[name] == value, name
    for column in FLOATS:
        if column not in record and not (column.startswith("Depth") and "Depth" in record):
            assert row[column] is None or math.isnan(row[column]), column


@pytest.mark.parametrize("name", EXTRACTED)
def test_what_a_source_yields_reaches_the_columns_unmodified(name, tmp_path, monkeypatch):
    raw = EXTRACTED[name](tmp_path, monkeypatch)

    assert raw
    rows = _built(raw, name)
    for record, row in zip(raw, rows):
        assert not RETIRED_KEYS & set(record), record
        _assert_reaches_the_columns(record, row)


# Sources whose fixtures publish a time of day for which no zone is stated.
@pytest.mark.parametrize("name", ["isiisnet", "uvp6net", "zooscan", "planktoscope", "zoocamnet", "tara_pacific_hsn"])
def test_a_time_without_a_stated_zone_stays_without_one(name, tmp_path, monkeypatch):
    (row, *_) = _built(EXTRACTED[name](tmp_path, monkeypatch), name)
    assert len(row["timestamp"]) == len("2000-01-01T00:00:00")
    assert json.loads(row[constants.CUSTOM_METADATA_COL])["timestamp_timezone"] == "not stated"


def test_the_paper_coverage_reads_a_copy_without_humidity():
    frame = pl.LazyFrame({"dataset": ["whoi"], "water_temperature": [12.0]})

    assert "Humidity" not in dataset_stats.metadata_coverage(frame).columns


@pytest.mark.parametrize(
    ("sample", "kept"),
    [
        ({"net_mesh": "200", "net_mesh_um": "300"}, {"net_mesh_um": "300", "net_mesh": "200"}),
        ({"net_mesh": "200", "net_mesh_um": "200"}, {"net_mesh_um": "200"}),
        ({"net_mesh": "200"}, {"net_mesh_um": "200"}),
    ],
)
def test_two_tara_mesh_columns_lose_no_value(sample, kept):
    assert live.TaraPacificMetadata._sample_record(sample, {}) == kept


def test_a_tara_environment_code_is_kept_only_where_no_method_gives_a_value():
    def column(method, quantity="temperature", unit="degree-celsius"):
        return live._ENV_PREFIX.format(quantity=quantity, method=method, unit=unit)

    cells = {column(method): "nav" for method in live.TARA_TEMPERATURE_METHODS}
    salinity = {"quantity": "salinity", "unit": "practical-salinity-unit"}
    cells[column("handheld-ctd", **salinity)] = "npr"
    cells[column("underway-tsg", **salinity)] = "35.5"

    values = live.environment_values("x", {"TARA_X": cells})

    assert (values["water_temperature"], values["salinity"]) == ("nav", 35.5)
    assert "handheld-ctd" in values["water_temperature_source"]
    (row,) = _built([values], "tara_pacific_hsn")
    assert row["water_temperature"] is None
    assert row[ISSUES] == ["water_temperature is not a number: 'nav'"]


def test_a_number_no_column_can_hold_is_quoted_and_not_made_infinite():
    (row,) = _built([{"Latitude": 1e39, "Longitude": 1}])

    assert row["Latitude"] is None
    assert "Latitude is too large for its column: 1e+39" in row[ISSUES]


def test_text_with_an_underscore_is_not_read_as_a_number():
    (row,) = _built([{"Depth": "1_5"}])

    assert row["Depth_min"] is None and row["Depth_max"] is None
    assert "Depth is not a number: '1_5'" in row[ISSUES]
    assert frepj_tables._parse_coord("1_5") is None


def test_an_unreadable_coordinate_does_not_say_that_it_is_missing_too():
    (row,) = _built([{"Latitude": "abc", "Longitude": 3.0}])

    assert row[ISSUES] == ["Latitude is not a number: 'abc'", "Longitude 3.0 is recorded without a usable Latitude"]


def test_the_fingerprint_of_validation_issues_follows_the_messages(tmp_path):
    rows = {"dataset": ["whoi"], "original_path": ["/a/IFCB1_2006_280_010403_00001.png"], "timestamp": ["2007-01-01"]}
    datasets.Dataset.from_dict(rows).save_to_disk(str(tmp_path / "base"))
    base = datasets.load_from_disk(str(tmp_path / "base"))

    def mapped(check_file_date):
        flagged = validation.add_validation_issues(base, where="train", check_file_date=check_file_date)
        return flagged.map(lambda row: row)[0][constants.VALIDATION_COL]

    assert mapped(False) == "[]"
    assert "disagrees with the date" in mapped(True)


def test_the_paper_note_on_a_copy_without_humidity_says_where_it_is(tmp_path):
    from tests.test_paper_dataset_stats import tiny_metadata_copy

    copy = tiny_metadata_copy(tmp_path)
    for part in copy.rglob("*.parquet"):
        pl.read_parquet(part).drop("Humidity").write_parquet(part)
    table = dataset_stats.differences(paper_metadata.class_counts(copy), metadata_dir=copy)

    note = table.filter(pl.col("quantity") == "geo-environmental variables")["note"].item()

    assert "custom_metadata.instrument_humidity" in note
