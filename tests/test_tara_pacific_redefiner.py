"""
(c) Inria

Network-free end-to-end test for the metadata of the Tara Pacific sources in a build.

Drives the REAL ``TaraPacificMetadata`` extraction and ``redefine`` path over a synthetic
imagefolder, a synthetic EcoTaxa manifest and fake sample and environment answers. No request
is made per image: one lists the samples, one describes each, one fetches the environmental table.

It pins the shape of what reaches the consolidated schema: ``ObjID`` from the file name,
lat/lon/depth from the manifest, ``timestamp`` as ``objdate`` refined by ``objtime``, and
``custom_metadata`` carrying ``orig_id`` (the station/tow key back into the SEANOE deposit)
and the EcoTaxa project id.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


import json

import datasets
import huggingface_hub.constants
import pytest
from datasets import Value
from PIL import Image as PILImage

from planktonzilla.dataset_import import ecotaxa_client, metadata
from planktonzilla.dataset_import.metadata_sources import live
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp

from . import test_metadata_live as live_fakes

DATASET = "tara_pacific_hsn"
CLASS_DIR = "Copepoda<Multicrustacea"

# objid -> (class dir, orig_id, lat, lon, depth_min, depth_max, objdate, objtime).
# 1129200000004 is deliberately ABSENT from the manifest: an image whose object the
# manifest does not know must degrade to ObjID-only, never raise mid-build.
_MANIFEST_ROWS = {
    1129200000001: (
        CLASS_DIR,
        "tara_pacific_2016_i00oa10_d_hsn_330_tot_1_36",
        "33.5987835",
        "-34.781233",
        "0.0",
        "1.0",
        "2016-06-09",
        "09:40:00",
    ),
    1129200000002: (
        CLASS_DIR,
        "tara_pacific_2016_i00oa10_d_hsn_330_tot_1_430",
        "12.5",
        "-140.25",
        "0.0",
        "1.0",
        "2016-06-10",
        "",
    ),
    1129200000003: (CLASS_DIR, "tara_pacific_2017_i19oa142_d_hsn_330_tot_2_7", "", "", "", "", "", ""),
}
_ORPHAN_OBJID = 1129200000004
# A second class dir, so the imagefolder loader emits a `label` column (it does not for a
# single-class tree) — and so the taxonomy join is exercised on more than one label.
_OTHER_CLASS_DIR = "Harosa"


def _write_jpg(path, size=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (size, size), (70, 110, 150)).save(path, format="JPEG", quality=90)


def _write_taxonomy_csv(path):
    """A tiny taxonomy CSV ``_build_lookup`` can resolve for this source's one class."""
    header = (
        "Dataset,Raw_Labels,Kingdom,Phylum,Class,Order,Family,Genus,Species,"
        "proposed_label,plankton,root_class,qualifier,"
        "wikidata_ID,ecotaxa_ID,aphia_ID,NCBI_ID,BOLD_ID"
    )
    rows = [
        f"{DATASET},{CLASS_DIR},animalia,arthropoda,copepoda,,,,,copepoda,True,living,full_body,Q133602,,1080.0,6854.0,",
        f"{DATASET},{_OTHER_CLASS_DIR},chromista,,,,,,,chromista,True,living,full_body,Q862296,,7.0,,",
    ]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def _write_manifest(path):
    rows = []
    for objid, (_, orig_id, lat, lon, dmin, dmax, date, time) in _MANIFEST_ROWS.items():
        row = dict.fromkeys(ecotaxa_client.MANIFEST_COLUMNS)
        row.update(
            objid=objid,
            orig_id=orig_id,
            classif_id=25828,
            display_name=CLASS_DIR,
            latitude=lat,
            longitude=lon,
            objdate=date,
            objtime=time,
            depth_min=dmin,
            depth_max=dmax,
            img_file_name=f"a/{objid}.jpg",
        )
        rows.append(row)
    return ecotaxa_client.write_manifest(rows, path)


class _Session(live_fakes._Session):
    def __init__(self, routes):
        super().__init__(routes)
        self.headers = {}

    def mount(self, *args):
        pass


_SAMPLE = "tara_pacific_2016_i00oa10_d_hsn_330"


def _routes():
    api = ecotaxa_client.API_BASE
    return {
        live.TARA_ENVIRONMENT_URL: live_fakes._environment(),
        f"{api}/samples/search?project_ids=11292&id_pattern=*": json.dumps([{"sampleid": 1, "orig_id": _SAMPLE}]).encode(),
        f"{api}/sample/1": json.dumps({"orig_id": _SAMPLE, "free_columns": {"barcode": "g100017334"}}).encode(),
    }


def test_tara_pacific_redefiner_joins_the_manifest_offline(monkeypatch, tmp_path):
    """Manifest and sample records in, consolidated schema out."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(gp, "num_proc", 1)
    session = _Session(_routes())
    monkeypatch.setattr(metadata.requests, "Session", lambda: session)

    manifest = _write_manifest(tmp_path / "manifests" / "ecotaxa_project_11292.tsv")

    imagefolder = tmp_path / "imagefolder"
    for objid in _MANIFEST_ROWS:
        _write_jpg(imagefolder / CLASS_DIR / f"{objid}.jpg")
    _write_jpg(imagefolder / _OTHER_CLASS_DIR / f"{_ORPHAN_OBJID}.jpg")

    csv_path = tmp_path / "taxo.csv"
    _write_taxonomy_csv(csv_path)

    dataset = datasets.load_dataset("imagefolder", data_files={"train": str(imagefolder / "*/*.jpg")})

    source = type("TaraSource", (live.TaraPacificMetadata,), {})()
    source.data_dir = tmp_path
    source.imagefolder_dir = imagefolder
    source.manifests_dir = manifest.parent
    source.projects = (11292,)
    source.SOURCE_NAME = DATASET
    source.http_user_agent = "test"
    source.max_download_retries = 1
    source.ensure_sidecars = lambda: {manifest.name: manifest}
    source.ensure_metadata()
    assert len(session.seen) == 3, "environment, sample list, one sample: nothing per image"

    redefiner = gp.RedefineDataset(csv_taxonomies_path=str(csv_path))
    result = redefiner.redefine(hf_dataset=dataset, dataset_name=DATASET, num_proc=1, importer=source)

    assert len(result) == len(_MANIFEST_ROWS) + 1
    # No column of its own: everything rides in the consolidated schema.
    assert set(result.column_names) == set(constants.CONSOLIDATED_COLUMNS)
    assert result.features[constants.CUSTOM_METADATA_COL] == Value("string")

    columns = ("ObjID", "Latitude", "Longitude", "Depth_min", "Depth_max", "timestamp", "custom_metadata", "dataset", "Class")
    paths = result["original_path"]
    records = {paths[i].split("/")[-1]: {col: result[col][i] for col in columns} for i in range(len(result))}

    first = records["1129200000001.jpg"]
    assert first["dataset"] == DATASET
    assert first["ObjID"] == "1129200000001"
    assert first["Latitude"] == pytest.approx(33.5987835, abs=1e-4)
    assert first["Longitude"] == pytest.approx(-34.781233, abs=1e-4)
    assert first["Depth_min"] == pytest.approx(0.0)
    assert first["Depth_max"] == pytest.approx(1.0)
    # objdate refined by objtime into one ISO timestamp.
    assert first["timestamp"] == "2016-06-09T09:40:00"
    assert json.loads(first["custom_metadata"])["timestamp_timezone"] == "not stated"
    # The taxonomy join still happened, keyed on the class dir.
    assert first["Class"] == "copepoda"
    # The facts only this source has, sorted by key.
    custom = json.loads(first["custom_metadata"])
    assert list(custom) == sorted(custom)
    assert (custom["ecotaxa_project"], custom["orig_id"]) == (11292, "tara_pacific_2016_i00oa10_d_hsn_330_tot_1_36")
    assert custom["sample_barcode"] == "g100017334" and custom["instrument"] and custom["position_source"]

    # A row with a date but no time keeps the bare date rather than inventing midnight.
    assert records["1129200000002.jpg"]["timestamp"] == "2016-06-10"

    # A row EcoTaxa recorded without coordinates, depth or date: nulls, never zeros.
    third = records["1129200000003.jpg"]
    assert third["Latitude"] is None and third["Longitude"] is None
    assert third["Depth_min"] is None and third["Depth_max"] is None
    assert third["timestamp"] is None
    assert third["ObjID"] == "1129200000003"

    # An image the manifest does not know: ObjID only, and no raise.
    orphan = records[f"{_ORPHAN_OBJID}.jpg"]
    assert orphan["ObjID"] == str(_ORPHAN_OBJID)
    assert orphan["Latitude"] is None
    assert orphan["custom_metadata"] == constants.EMPTY_CUSTOM_METADATA


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"objdate": "2016-06-09", "objtime": "09:40:00"}, "2016-06-09T09:40:00"),
        ({"objdate": "2016-06-09", "objtime": ""}, "2016-06-09"),
        ({"objdate": "2016-06-09", "objtime": None}, "2016-06-09"),
        # A malformed time is kept as written; validation_issues says it is not ISO 8601.
        ({"objdate": "2016-06-09", "objtime": "not-a-time"}, "2016-06-09Tnot-a-time"),
        ({"objdate": "", "objtime": "09:40:00"}, None),
        ({"objdate": None, "objtime": None}, None),
    ],
)
def test_iso_timestamp_refines_the_date_without_inventing_one(row, expected):
    record = live.TaraPacificMetadata._object_record({"objid": 1, **row}, 11292, "hsn")
    assert record.get("Timestamp") == expected
