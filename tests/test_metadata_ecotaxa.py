"""
Metadata of the EcoTaxa-derived sources, against a fake EcoTaxa that copies the formats of
the real one (storage codes for free columns, unknown fields silently dropped). No network.
"""

import gzip
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from planktonzilla.dataset_import import dataset_importer, metadata
from planktonzilla.dataset_import.metadata import MetadataError
from planktonzilla.dataset_import.metadata_sources import ecotaxa

PROJECTS = {
    1040: ecotaxa.ZooScanEcoTaxaMetadata,
    3097: ecotaxa.FlowCamEcoTaxaMetadata,
    4591: ecotaxa.UVP6EcoTaxaMetadata,
    15535: ecotaxa.PlanktoScopeEcoTaxaMetadata,
}


class Response:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class FakeEcoTaxa:
    """``objects`` maps a project to rows keyed by the names the extractors use."""

    def __init__(self, objects=None, migrated=None, processes=None):
        self.objects = objects or {}
        self.migrated = migrated or {}
        self.processes = processes or {}
        self.urls = []
        self.fail = None
        self.headers = {}

    def __call__(self):
        return self

    def mount(self, *args):
        pass

    def _codes(self, project):
        cls = PROJECTS[project]
        return {
            "sample_free_cols": {name: f"t{i:02d}" for i, name in enumerate(cls.sample_columns)},
            "acquisition_free_cols": {name: f"t{i:02d}" for i, name in enumerate(cls.acquisition_columns)},
        }

    def get(self, url, **kwargs):
        self.urls.append(url)
        if self.fail and self.fail in url:
            return Response(502)
        path = urlsplit(url).path
        if path.endswith("/migrated_ids"):
            assert "%2C" not in url
            wanted = url.split("objects=")[1].split(",")
            assert len(wanted) <= ecotaxa.MIGRATED_BATCH
            return Response(200, {"objects": {old: self.migrated[old] for old in wanted if old in self.migrated}})
        if "/process/" in path:
            process = self.processes.get(int(path.rsplit("/", 1)[-1]))
            return Response(404) if process is None else Response(200, {"free_columns": process})
        return Response(200, self._codes(int(path.rsplit("/", 1)[-1])))

    def post(self, url, **kwargs):
        self.urls.append(url)
        if self.fail and self.fail in url:
            return Response(502)
        parts = urlsplit(url)
        project = int(parts.path.split("/")[-2])
        query = parse_qs(parts.query)
        start, size = int(query["window_start"][0]), int(query["window_size"][0])
        names = []
        for field in query["fields"][0].split(","):
            prefix, column = field.split(".", 1)
            if prefix in ("sam", "acq") and column.startswith("t"):
                table = "sample_free_cols" if prefix == "sam" else "acquisition_free_cols"
                column = {code: name for name, code in self._codes(project)[table].items()}[column]
            if column != "unknown_to_the_service":
                names.append(column)
        rows = self.objects[project]
        page = rows[start : start + size]
        return Response(
            200,
            {
                "object_ids": [row["objid"] for row in page],
                "acquisition_ids": [row.get("acquisid") for row in page],
                "details": [[row.get(name) for name in names] for row in page],
                "total_ids": len(rows),
            },
        )


def importer(cls, tmp_path, monkeypatch, fake, files):
    monkeypatch.setattr(metadata.requests, "Session", fake)
    source = cls(data_dir=tmp_path, hf_dataset_name="x", push_to_hub=False, show_progress=False, max_download_retries=1)
    for name in files:
        path = source.imagefolder_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return source


def records(source, paths):
    source.ensure_metadata()
    return source.metadata_for(paths)


def obj(objid, **values):
    row = {
        "objid": objid,
        "orig_id": f"orig{objid}",
        "latitude": 43.5,
        "longitude": 7.3,
        "objdate": "2019-05-02",
        "objtime": "10:15:30",
        "depth_min": 0.0,
        "depth_max": 75.0,
    }
    row.update(values)
    return row


@pytest.mark.parametrize(
    "name",
    ["ZooScanNet", "UVP6Net", "FlowCAMNet", "PlanktoScope", "ZooCAMNet", "ISIISNet"],
)
def test_importers_extract_metadata(name):
    cls = getattr(dataset_importer, f"{name}DatasetImporter")
    assert cls.extract_metadata is not metadata.MetadataExtractor.extract_metadata
    assert cls.metadata_urls
    assert cls.file_name_timestamps is (name != "PlanktoScope")


def test_zooscan_maps_old_ids_and_keeps_them_as_objid(tmp_path, monkeypatch):
    fake = FakeEcoTaxa(
        objects={
            1040: [
                obj(
                    104000000001,
                    objtime="12:00:00",
                    ship="sagitta",
                    duration="99999",
                    ship_speed="9999",
                    nb_jar="999",
                    acquisid=1,
                    instrument="zooscan",
                ),
                obj(104000000002, latitude=None, longitude=None, acquisid=2),
            ]
        },
        migrated={"87": 104000000001, "88": 104000000002},
        processes={1: {"particle_pixel_size_mm": "0.0106"}},
    )
    source = importer(
        dataset_importer.ZooScanNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/87.png", "b/88.png", "b/89.png"]
    )
    first, second, unknown = records(source, ["/a/87.png", "/b/88.png", "/b/89.png"])

    assert first["ObjID"] == "87" and first["ecotaxa_objid"] == 104000000001
    assert first["Timestamp"] == "2019-05-02T12:00:00" and "ecotaxa_objtime" not in first
    assert (first["Latitude"], first["Depth_min"], first["Depth_max"]) == (43.5, 0.0, 75.0)
    # Placeholders are what the source wrote: kept, and flagged by the build.
    assert (first["ship"], first["net_duration"], first["ship_speed"], first["nb_jar"]) == ("sagitta", "99999", "9999", "999")
    assert first["particle_pixel_size_mm"] == 0.0106
    assert "position_source" in first
    assert second["Timestamp"] == "2019-05-02T10:15:30"
    assert "Latitude" not in second and "position_source" not in second and "particle_pixel_size_mm" not in second
    assert unknown == {"ObjID": "89"}
    assert not any("operator" in url or "annot" in url for url in fake.urls)


def test_zooscan_midnight_is_kept_as_written(tmp_path, monkeypatch):
    fake = FakeEcoTaxa(objects={1040: [obj(104000000001, objtime="00:00:00", acquisid=1)]}, migrated={"87": 104000000001})
    source = importer(dataset_importer.ZooScanNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/87.png"])
    (record,) = records(source, ["/a/87.png"])
    assert record["Timestamp"] == "2019-05-02T00:00:00" and "ecotaxa_objtime" not in record


def test_flowcam_time_is_not_a_time_of_day(tmp_path, monkeypatch):
    fake = FakeEcoTaxa(objects={3097: [obj(309700000001, objtime="00:19:10", project="tara")]}, migrated={"5": 309700000001})
    source = importer(dataset_importer.FlowCAMNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/5.png"])
    (record,) = records(source, ["/a/5.png"])
    assert record["Timestamp"] == "2019-05-02"
    assert record["ecotaxa_objtime"] == "00:19:10"
    assert record["sampling_project"] == "tara"


def test_uvp6_pixel_size_is_kept_as_written(tmp_path, monkeypatch):
    fake = FakeEcoTaxa(
        objects={4591: [obj(459100000001, pixel="0.073"), obj(459100000002, pixel="73", depth_min=None, depth_max=None)]},
        migrated={"1": 459100000001, "2": 459100000002},
    )
    source = importer(dataset_importer.UVP6NetDatasetImporter, tmp_path, monkeypatch, fake, ["a/1.png", "a/2.png"])
    first, second = records(source, ["/a/1.png", "/a/2.png"])
    assert (first["pixel"], second["pixel"]) == ("0.073", "73")
    assert "Depth_min" not in second


def test_planktoscope_matches_orig_id_and_leaves_ambiguous_names(tmp_path, monkeypatch):
    rows = [
        obj(1, orig_id="one"),
        obj(2, orig_id="twin"),
        obj(3, orig_id="twin"),
        obj(4, orig_id="differ"),
        obj(5, orig_id="differ", depth_max=10.0),
        obj(6, orig_id="shared"),
    ]
    fake = FakeEcoTaxa(objects={15535: rows})
    files = ["a/one.jpg", "a/twin.jpg", "b/twin.jpg", "a/differ.jpg", "a/shared.jpg", "b/shared.jpg"]
    source = importer(dataset_importer.PlanktoScopeDatasetImporter, tmp_path, monkeypatch, fake, files)
    one, twin, differ, shared = records(source, ["/a/one.jpg", "/a/twin.jpg", "/a/differ.jpg", "/a/shared.jpg"])
    assert one["ObjID"] == "one" and one["ecotaxa_objid"] == 1
    assert twin["Latitude"] == 43.5 and "ecotaxa_objid" not in twin
    assert differ == {"ObjID": "differ"}
    assert shared == {"ObjID": "shared"}
    assert not any("migrated_ids" in url for url in fake.urls)


def test_a_dropped_field_is_an_error(tmp_path, monkeypatch):
    fake = FakeEcoTaxa(objects={3097: [obj(309700000001)]}, migrated={"5": 309700000001})
    monkeypatch.setattr(ecotaxa, "_OBJECT_FIELDS", (*ecotaxa._OBJECT_FIELDS, ("obj.unknown_to_the_service", "x")))
    source = importer(dataset_importer.FlowCAMNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/5.png"])
    with pytest.raises(MetadataError, match="silently drops"):
        source.ensure_metadata()


def test_a_failed_request_raises_and_the_run_resumes(tmp_path, monkeypatch):
    rows = [obj(309700000001), obj(309700000002)]
    fake = FakeEcoTaxa(objects={3097: rows}, migrated={"5": 309700000001, "6": 309700000002})
    source = importer(dataset_importer.FlowCAMNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/5.png", "a/6.png"])
    monkeypatch.setattr(source, "ecotaxa_window", 1, raising=False)
    fake.fail = "window_start=1"
    with pytest.raises(MetadataError, match="502"):
        source.ensure_metadata()
    assert not source.metadata_table_path.exists()

    fake.fail, fake.urls = None, []
    source.ensure_metadata()
    assert [url for url in fake.urls if "window_start" in url] == [url for url in fake.urls if "window_start=1" in url]
    assert not any("migrated_ids" in url for url in fake.urls)


ZOOCAM_MEASURES = [name for name, _ in ecotaxa.ZooCAMPelgasMetadata.MATCHED]


def features(tmp_path, folder, columns, rows):
    path = tmp_path / "extracted" / folder / "features_native.csv.gz"
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt") as handle:
        handle.write(",".join(["objid", *columns]) + "\n")
        handle.writelines(",".join(str(v) for v in row) + "\n" for row in rows)
    return str(tmp_path / "extracted")


@pytest.mark.parametrize(
    ("written", "timestamp"),
    [("2201", "2016-05-01T00:22:01"), ("0", "2016-05-01T00:00:00"), ("000000", "2016-05-01T00:00:00")],
)
def test_zoocam_joins_on_measurements(tmp_path, monkeypatch, written, timestamp):
    measured = [2857, 2857, 494823, 72, 239, 239, 58.950602, 173.19671, 550.416306]
    other = [value + 1 for value in measured]
    source = importer(dataset_importer.ZooCAMNetDatasetImporter, tmp_path, monkeypatch, FakeEcoTaxa(), ["a/11.png", "a/12.png"])
    source.extracted_dirs = features(tmp_path, "ZooCamNet", ZOOCAM_MEASURES, [[11, *measured], [12, *other]])

    theirs = {
        "object_id": "PELGAS2016_WP2_1_1",
        "objid": "415347546",
        "object_lat": "43.6686",
        "object_lon": "-2.3383",
        "object_date": "20160501",
        "object_time": written,
        "object_depth_min": "0",
        "object_depth_max": "NaN",
        "sample_ship": "Thalassa",
        "sample_device": "WP2_200Âµm",
        "process_resolution_camera_micron_par_pixel": "10.3",
        **dict(zip((f"object_{name}" for name in ZOOCAM_MEASURES), map(str, measured))),
    }
    for column in ecotaxa.ZooCAMPelgasMetadata.CONTEXT:
        theirs.setdefault(column, "")
    cache = tmp_path / "metadata_sources" / "zoocamnetdatasetimporter"
    cache.mkdir(parents=True)
    (cache / "pelgas_zoocam_101092.tsv").write_text("\t".join(theirs) + "\n" + "\t".join(theirs.values()) + "\n")

    found, missing = records(source, ["/a/11.png", "/a/12.png"])
    assert found["ObjID"] == "11" and found["ecotaxa_objid"] == 415347546
    assert found["Timestamp"] == timestamp
    assert "time zone not stated" in found["timestamp_source"]
    assert (found["Latitude"], found["Longitude"], found["Depth_min"]) == (43.6686, -2.3383, 0.0)
    assert "Depth_max" not in found
    assert found["ship"] == "Thalassa" and found["pixel_size_um"] == 10.3
    assert found["sampling_gear"] == "WP2_200Âµm"  # as the file writes it
    assert missing == {"ObjID": "12"}


def test_isiis_joins_on_measurements(tmp_path, monkeypatch):
    names = list(ecotaxa.ISIISEcoTaxaMetadata.MEASURED)
    shape = {
        "area": 442,
        "convex_area": 589,
        "perimeter": 119.645706961199,
        "moments_hu-0": 0.214042269026811,
        "centroid-0": 1042.90950226244,
        "centroid-1": 9857.66968325792,
    }
    far = {**shape, "centroid-0": 5.0}
    match = obj(336400000001, temp=26.45, salinity=38.0, depth_min=1.96, depth_max=None, **shape)
    fake = FakeEcoTaxa(objects={3364: [match], 3846: [obj(384600000001, **far)], 3909: []})
    monkeypatch.setattr(FakeEcoTaxa, "_codes", lambda self, project: {})
    source = importer(dataset_importer.ISIISNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/21.png", "a/22.png"])
    source.extracted_dirs = features(tmp_path, "ISIISNet", names, [[21, *(shape[n] for n in names)], [22, 1, 2, 3, 4, 5, 6]])

    found, missing = records(source, ["/a/21.png", "/a/22.png"])
    assert found["ObjID"] == "21" and found["ecotaxa_objid"] == 336400000001 and found["ecotaxa_project"] == 3364
    assert found["water_temperature"] == 26.45 and "water_temperature_source" in found
    assert (found["Depth_min"], found["Depth_max"]) == (1.96, 1.96)
    assert found["Timestamp"] == "2019-05-02T10:15:30"
    assert missing == {"ObjID": "22"}
    assert json.dumps(found)
