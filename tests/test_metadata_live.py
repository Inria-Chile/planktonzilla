"""
(c) Inria

Network-free tests of the metadata mixins of WHOI, JEDI Oceans, FREPJ and Tara Pacific.

The fake sessions serve files in the formats of the real ones (the IFCB export and
``.hdr``, the daily MVCO table, the JEDI CSV and CondTemp files, the EcoTaxa sample
records and the Tara Pacific environmental table).
"""

import io
import json
import zipfile
from pathlib import Path

import pytest

from planktonzilla.dataset_import import ecotaxa_client
from planktonzilla.dataset_import.dataset_importer import (
    JEDISystemsOceansCPICSDatasetImporter,
    WHOIPlanktonDatasetImporter,
)
from planktonzilla.dataset_import.frepj_importer import FREPJDatasetImporter
from planktonzilla.dataset_import.metadata import MetadataContext, MetadataError
from planktonzilla.dataset_import.metadata_sources import live
from planktonzilla.dataset_import.tara_pacific_importer import TaraPacificDatasetImporter
from planktonzilla.planktonzilla_dataset import frepj_tables


class _Response:
    def __init__(self, body: bytes, status: int = 200):
        self.content, self.status_code = body, status

    @property
    def text(self):
        return self.content.decode("utf-8")

    def json(self):
        return json.loads(self.content)

    def iter_content(self, chunk_size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Session:
    """Answers each URL from ``routes``; an unknown URL is a 404."""

    def __init__(self, routes):
        self.routes, self.seen = routes, []

    def get(self, url, **kwargs):
        self.seen.append(url)
        answer = self.routes.get(url)
        if answer is None:
            return _Response(b"", 404)
        return _Response(b"", answer) if isinstance(answer, int) else _Response(answer)


def _extractor(mixin, tmp_path: Path, files=(), **attributes):
    """An object with what the mixin reads of an importer."""
    for name in files:
        path = tmp_path / "imagefolder" / name.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    extractor = type(f"Fake{mixin.__name__}", (mixin,), {})()
    extractor.data_dir = tmp_path
    extractor.imagefolder_dir = tmp_path / "imagefolder"
    extractor.http_user_agent = "test"
    extractor.max_download_retries = 1
    for name, value in attributes.items():
        setattr(extractor, name, value)
    return extractor


def _run(extractor, routes):
    session = _Session(routes)
    context = MetadataContext(extractor, session=session)
    context.wait = lambda seconds: None
    return dict(extractor.extract_metadata(context)), session


def test_the_importers_carry_the_mixins():
    for importer, mixin in (
        (WHOIPlanktonDatasetImporter, live.WHOIMetadata),
        (JEDISystemsOceansCPICSDatasetImporter, live.JEDIOceansMetadata),
        (FREPJDatasetImporter, live.FREPJMetadata),
        (TaraPacificDatasetImporter, live.TaraPacificMetadata),
    ):
        assert importer.extract_metadata is mixin.extract_metadata
    assert JEDISystemsOceansCPICSDatasetImporter.file_name_timestamps is False
    assert WHOIPlanktonDatasetImporter.file_name_timestamps is True


# --- WHOI -----------------------------------------------------------------------------

_BIN = "IFCB1_2006_280_010403"
_EXPORT = (
    '"dataset","pid","sample_time","ifcb","ml_analyzed","latitude","longitude","depth","cruise","cast","niskin",'
    '"sample_type","n_images","tag1","tag2","tag3","tag4","comment_summary","trigger_selection","skip"\n'
    f'"mvco","{_BIN}","2006-10-07 01:04:03+00:00",1,0.38,41.325,-70.5667,0.0,"","","","",519,"reagent_damaged",'
    '"","","","",,0\n'
).encode()
_HDR = (
    b'"Imaging FlowCytobot Acquisition Software version 1.0; October 2005"\n'
    b'"SyringeStatus =  127"\n'
    b'"Temp Humidity BinarizeThresh PMT1hv(ssc) PMT2hv(chl) BlobSizeThresh"\n'
    b'" 19.05"," 14.76"," 40"," .4"," .7"," 10"\n'
)
_WATER = b"Date\tDivision rate (1/day)\tTemperature (degree Celsius)\n07-Oct-2006\t NaN\t 18.21\n08-Oct-2006\t NaN\t NaN\n"


def _whoi_routes(hdr=_HDR):
    return {
        live.WHOI_EXPORT_URL: _EXPORT,
        live.MVCO_TEMPERATURE_URL: _WATER,
        live.WHOI_HDR_URL.format(bin_id=_BIN): hdr,
    }


def test_whoi_record_and_cached_headers(tmp_path):
    extractor = _extractor(live.WHOIMetadata, tmp_path, [f"/a/{_BIN}_00001.png", f"/b/{_BIN}_00002.png"])
    records, session = _run(extractor, _whoi_routes())

    record = records[f"{_BIN}_00002"]
    assert (record["BinID"], record["Timestamp"], record["Latitude"], record["Depth"]) == (
        _BIN,
        "2006-10-07T01:04:03+00:00",
        41.325,
        0.0,
    )
    assert (record["instrument_temperature"], record["instrument_humidity"], record["water_temperature"]) == (
        19.05,
        14.76,
        18.21,
    )
    assert record["bin_tags"] == "reagent_damaged"
    assert record["instrument_temperature_source"] and record["position_source"] and record["water_temperature_source"]
    assert session.seen.count(live.WHOI_HDR_URL.format(bin_id=_BIN)) == 1

    _, again = _run(extractor, {})  # everything comes from the cache
    assert not again.seen


def test_whoi_failed_header_raises_and_is_not_cached(tmp_path):
    extractor = _extractor(live.WHOIMetadata, tmp_path, [f"/a/{_BIN}_00001.png"])
    with pytest.raises(MetadataError, match="HTTP 500"):
        _run(extractor, _whoi_routes(hdr=500))
    assert not list(tmp_path.rglob("*.hdr"))


def test_whoi_every_header_missing_raises(tmp_path):
    extractor = _extractor(live.WHOIMetadata, tmp_path, [f"/a/{_BIN}_00001.png"])
    with pytest.raises(MetadataError, match="none of"):
        _run(extractor, _whoi_routes(hdr=404))


def test_whoi_export_that_is_not_the_table_is_fetched_again(tmp_path):
    extractor = _extractor(live.WHOIMetadata, tmp_path, [f"/a/{_BIN}_00001.png"])
    with pytest.raises(MetadataError, match="removed"):
        _run(extractor, {**_whoi_routes(), live.WHOI_EXPORT_URL: b"Service temporarily unavailable"})

    records, session = _run(extractor, _whoi_routes())

    assert live.WHOI_EXPORT_URL in session.seen
    assert records[f"{_BIN}_00001"]["Depth"] == 0.0


# --- JEDI -----------------------------------------------------------------------------


def _zip(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def _jedi_row(number, when, class_dir, name):
    media = f"./CPICS_Validated/20141001-07/{class_dir}/{name}"
    return (
        f"TUMSAT,JEDI-OCEANS_20141001-07,{number},TUMSAT:x:{number},present,MachineObservation,{when},34.682718,"
        f"139.444779,20,20,x,{media},/x\n"
    )


_JEDI_CSV = (
    "\ufeffinstitution_code,collection_code,catalog_number,occurrence_id,occurrence_status,basis_of_record,event_date,"
    "decimal_latitude,decimal_longitude,minimum_depth_in_meters,maximum_depth_in_meters,label,associated_media,link\n"
    + _jedi_row(1, "2014-10-01T13:14:52+0900", "LClass_a", "20141001_131452.622.0.png")
    + _jedi_row(2, "2014-10-01T23:00:00+0900", "LClass_b", "20141001_230000.000.0.png")
    + _jedi_row(3, "2014-10-02T13:00:00+0900", "LClass_b", "20141002_130000.000.0.png")
)
# 13:14:52 JST is 04:14:52 UTC. The second day carries the extra voltage column and a spike in salinity.
_CONDTEMP = {
    "CondTemp/20141001.actw.dat": (
        "# 2014/10/01, 00:00:15.315,  1pval,\n2014/10/01, 04:14:52.350, pval,50.059,23.203,34.123,0\n"
    ),
    "CondTemp/20141002.actw.dat": "2014/10/02, 04:00:01.000, pval,45.4,20.068,79.0,12.09,0\n",
}


def _condtemp_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in _CONDTEMP.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_jedi_times_keep_their_offset_and_the_sensor_is_joined(tmp_path):
    extractor = _extractor(live.JEDIOceansMetadata, tmp_path)
    records, _ = _run(
        extractor,
        {live.JEDI_CSV_URL: _zip("oceans_cpis_validated.csv", _JEDI_CSV), live.JEDI_CONDTEMP_URL: _condtemp_zip()},
    )

    first = records[extractor.metadata_key("/LClass_a/20141001_131452.622.0.png")]
    assert first["Timestamp"] == "2014-10-01T13:14:52.622000+09:00"
    assert (first["water_temperature"], first["salinity"], first["conductivity"]) == (23.203, 34.123, 50.059)
    assert first["water_temperature_source"] and first["position_source"]
    assert "ObjID" not in first
    # No sample near 14:00 UTC: the value is left out.
    assert "water_temperature" not in records["LClass_b/20141001_230000.000.0"]
    spike = records["LClass_b/20141002_130000.000.0"]
    assert spike["water_temperature"] == 20.068
    # The archive names one class folder with a trailing underscore the CSV does not have.
    assert extractor.metadata_key("/LClass_a_/20141001_131452.622.0.png") in records
    assert (spike["salinity"], spike["conductivity"]) == (79.0, 45.4)  # kept, spike or not


# --- FREPJ ----------------------------------------------------------------------------


def test_frepj_join(tmp_path):
    s1 = tmp_path / "Table_S1.csv"
    s1.write_text("site,North latitude,East latitude,date\nAkigawa Dam,35.4,137.4,2018.03.15\n", encoding="utf-8")
    header = "ID,Class,Order ,Family,Genus,Species,Others ,Sampling site,Sampling date\n"
    s3 = tmp_path / "Table_S3.csv"
    s3.write_text(header + "1,a,b,c,d,e,male,akigawadam,2018.03.15\n", encoding="utf-8")
    s4 = tmp_path / "Table_S4.csv"
    s4.write_text(header + "2,a,b,c,d,e,,nowhere,akanko1\n", encoding="utf-8")
    crosswalk = tmp_path / "frepj_site_crosswalk.csv"
    crosswalk.write_text("site_token,resolved_site,Latitude,Longitude\nakigawadam,Akigawa Dam,35.4,137.4\n", encoding="utf-8")
    sidecars = {path.name: path for path in (s1, s3, s4)}
    sidecars[frepj_tables.CROSSWALK_SIDECAR_KEY] = crosswalk
    extractor = _extractor(live.FREPJMetadata, tmp_path, ["/a/40_1.jpg", "/a/100_2.jpg"], ensure_sidecars=lambda: sidecars)

    records, session = _run(extractor, {})

    assert records["40_1"] == {
        "magnification": "40",
        "site": "akigawadam",
        "site_name": "Akigawa Dam",
        "Latitude": 35.4,
        "Longitude": 137.4,
        "position_source": records["40_1"]["position_source"],
        "Timestamp": "2018-03-15",
        "sampling_date": "2018.03.15",
        "upstream_others": "male",
    }
    other = records["100_2"]
    assert (other["magnification"], other["site"]) == ("100", "nowhere")
    assert "Latitude" not in other and "Timestamp" not in other
    assert not session.seen


# --- Tara Pacific ---------------------------------------------------------------------

_ENV_COLUMNS = [
    "sample-id_source",
    *(
        live._ENV_PREFIX.format(quantity=quantity, method=method, unit=unit)
        for quantity, unit, methods in (
            ("temperature", "degree-celsius", live.TARA_TEMPERATURE_METHODS),
            ("salinity", "practical-salinity-unit", live.TARA_SALINITY_METHODS),
        )
        for method in methods
    ),
    *live.TARA_ENVIRONMENT_EXTRAS,
]


def _environment() -> bytes:
    values = {name: "nav" for name in _ENV_COLUMNS}
    values["sample-id_source"] = "TARA_G100017334"
    values[
        _ENV_COLUMNS[
            _ENV_COLUMNS.index(live._ENV_PREFIX.format(quantity="temperature", method="underway-tsg", unit="degree-celsius"))
        ]
    ] = "23.09845"
    preamble = "".join(f"<line-{i}>\tx\n" for i in range(7))
    return (preamble + "\t".join(_ENV_COLUMNS) + "\n" + "\t".join(values[c] for c in _ENV_COLUMNS) + "\n").encode()


def _manifest(tmp_path, rows) -> Path:
    path = tmp_path / "ecotaxa_project_1344.tsv"
    full = [{column: row.get(column) for column in ecotaxa_client.MANIFEST_COLUMNS} for row in rows]
    ecotaxa_client.write_manifest(full, path)
    return path


def _tara(tmp_path, rows):
    manifest = _manifest(tmp_path, rows)
    return _extractor(
        live.TaraPacificMetadata,
        tmp_path,
        projects=(1344,),
        SOURCE_NAME="tara_pacific_manta",
        ensure_sidecars=lambda: {manifest.name: manifest},
    )


_API = ecotaxa_client.API_BASE
_SAMPLE_ID = 1344000008
_TARA_ROUTES = {
    live.TARA_ENVIRONMENT_URL: _environment(),
    f"{_API}/samples/search?project_ids=1344&id_pattern=*": json.dumps(
        [{"sampleid": _SAMPLE_ID, "orig_id": "tara_pacific_2016_i06oa053_d_manta_333"}]
    ).encode(),
    f"{_API}/sample/{_SAMPLE_ID}": json.dumps(
        {
            "orig_id": "tara_pacific_2016_i06oa053_d_manta_333",
            "free_columns": {
                "scan_operator": "somebody_private",
                "operator": "somebody_else",
                "barcode": "g100017334/oov9000629zz",
                "net_mesh": "333",
                "tot_vol": "269.7",
                "bottomdepth": "99999",
                "stationid": "i06oa053",
                "duration": "99999",
            },
        }
    ).encode(),
}
_ROWS = [
    {
        "objid": 134400000001,
        "orig_id": "tara_pacific_2016_i06oa053_d_manta_333_plankton_1_1",
        "latitude": "-23.4212",
        "longitude": "-134.217642",
        "objdate": "2016-09-01",
        "objtime": "10:20:30",
        "depth_min": "0.0",
        "depth_max": "0.16",
    }
]


def test_tara_record_and_no_annotator_names(tmp_path):
    records, session = _run(_tara(tmp_path, _ROWS), _TARA_ROUTES)

    record = records["134400000001"]
    assert (record["ObjID"], record["ecotaxa_project"], record["Timestamp"]) == (
        "134400000001",
        1344,
        "2016-09-01T10:20:30",
    )
    assert (record["Latitude"], record["Depth_max"]) == (-23.4212, 0.16)
    assert (record["water_temperature"], record["stationid"], record["net_mesh_um"]) == (23.09845, "i06oa053", "333")
    assert "underway-tsg" in record["water_temperature_source"]
    assert record["salinity"] == "nav" and record["net_duration"] == "99999"  # both flagged by the build
    assert not any("somebody" in str(value) for value in record.values())
    cached = "".join(path.read_text() for path in (tmp_path / "metadata_sources").rglob("*.json"))
    assert "somebody" not in cached
    assert len(session.seen) == 3  # environment, sample list, one sample: nothing per object


def test_tara_failed_sample_request_raises(tmp_path):
    routes = {**_TARA_ROUTES, f"{_API}/sample/{_SAMPLE_ID}": 503}
    with pytest.raises(MetadataError, match="HTTP 503"):
        _run(_tara(tmp_path, _ROWS), routes)
    assert not list((tmp_path / "metadata_sources").rglob("*.json"))


@pytest.mark.parametrize(
    "orig_id, expected",
    [("s_1_hsn_330_tot_1_36", "s_1_hsn_330"), ("s_1_hsn_330", None), ("other_1", None), (None, None)],
)
def test_match_sample(orig_id, expected):
    assert live.match_sample(orig_id, {"s_1_hsn_330": {}}) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Some bins have the header line and no value line.
        ('"Temp Humidity BinarizeThresh"\r\n', {}),
        # A value line without commas is split on blanks.
        ('"Temp Humidity BinarizeThresh"\r\n 32.5 10.8 40\r\n', {"instrument_temperature": 32.5, "instrument_humidity": 10.8}),
        (
            '"Temp Humidity BinarizeThresh"\r\n" n/a"," 10.8"," 40"\r\n',
            {"instrument_temperature": " n/a", "instrument_humidity": 10.8},
        ),
    ],
)
def test_parse_ifcb_hdr_variants(text, expected):
    assert {name: value for name, value in live.parse_ifcb_hdr(text).items() if value is not None} == expected


def test_whoi_header_archive_is_deterministic_and_reads_back(tmp_path):
    headers = {"IFCB1_2006_280_010403": "Temp Humidity\n1, 2\n", "IFCB1_2006_280_020000": None}
    live.write_header_archive(tmp_path / "a.tar", headers)
    live.write_header_archive(tmp_path / "b.tar", dict(reversed(headers.items())))
    assert (tmp_path / "a.tar").read_bytes() == (tmp_path / "b.tar").read_bytes()
    assert live.read_header_archive(tmp_path / "a.tar") == headers


def test_whoi_reads_the_backups_copies_and_asks_the_dashboard_only_for_the_rest(tmp_path):
    packed, new = "IFCB1_2006_280_010403", "IFCB1_2006_280_020000"
    held = tmp_path / "held"
    held.mkdir()
    (held / live.WHOI_EXPORT_FILE).write_text(
        "pid,sample_time,latitude,longitude,depth\n"
        f"{packed},2006-10-07 01:04:03+00:00,41.325,-70.5667,4.0\n{new},2006-10-07 02:00:00+00:00,41.325,-70.5667,4.0\n"
    )
    (held / live.MVCO_TEMPERATURE_FILE).write_text("Date\tTemperature (degree Celsius)\n")
    live.write_header_archive(held / live.WHOI_HDR_ARCHIVE, {packed: "Temp Humidity\n20, 30\n", "IFCB1_unused": "x"})

    class Backup:
        def named(self, file_name):
            return file_name if (held / file_name).exists() else None

    extractor = _extractor(
        live.WHOIMetadata,
        tmp_path,
        [f"/a/{packed}_00001.png", f"/a/{new}_00001.png"],
        backup=Backup(),
        fetch_from_backup=lambda entry, directory: held / entry,
    )
    records, session = _run(extractor, {live.WHOI_HDR_URL.format(bin_id=new): b"Temp Humidity\n21, 31\n"})

    assert session.seen == [live.WHOI_HDR_URL.format(bin_id=new)]
    assert sorted(record["instrument_temperature"] for record in records.values()) == [20.0, 21.0]


def test_whoi_header_cache_keeps_the_line_ends_the_dashboard_serves(tmp_path):
    bin_id, served = "IFCB1_2006_280_010403", "Temp Humidity\r\n20, 30\r\n"
    extractor = _extractor(live.WHOIMetadata, tmp_path)
    session = _Session({live.WHOI_HDR_URL.format(bin_id=bin_id): served.encode()})
    context = MetadataContext(extractor, session=session)
    assert [live.WHOIMetadata._whoi_header(context, bin_id) for _ in range(2)] == [served, served]
    assert len(session.seen) == 1


def test_whoi_asks_for_no_sidecar_while_its_metadata_table_is_current(tmp_path, monkeypatch):
    importer = WHOIPlanktonDatasetImporter(
        data_dir=tmp_path, hf_dataset_name="whoi-plankton", push_to_hub=False, backup_source="whoi"
    )
    fetched = []
    monkeypatch.setattr(importer, "fetch_from_backup", lambda entry, directory: fetched.append(entry.name))

    monkeypatch.setattr(importer, "metadata_table_is_current", lambda: True)
    assert importer.missing_sidecars() == [] and importer.ensure_sidecars() == {} and fetched == []

    monkeypatch.setattr(importer, "metadata_table_is_current", lambda: False)
    assert len(importer.missing_sidecars()) == 3
    importer.ensure_sidecars()
    assert len(fetched) == 3
