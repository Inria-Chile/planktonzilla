"""
(c) Inria

Network-free tests for the geo-environmental metadata of a build (paper, Section 2.1): what
``retrieve_ecotaxa_metadata`` and ``retrieve_whoi_metadata`` make of each kind of answer, the
constant every JEDI row gets, and the report that counts what the two services answered.

The fetchers are frozen (utils/KNOWN_ISSUES.md, KI-1 and KI-2): a request that fails leaves
NaN and the build goes on. The first half pins that answer by answer, oddities included, so
that changing it is a decision and not an accident. The answers are those the services gave
on 2026-12-27, cut down to the fields that are read.

The report is what makes a service that has stopped answering visible. EcoTaxa answered 404
for every object id of the published dataset that was tried that month (56 of 56), so the
second half rebuilds a small source against such a service and checks two things: the rows
are what they were before the report existed (NaN, the id kept), and the build now says how
many requests failed, in its log and in a file beside its output.

That file reports on the dataset beside it, and most runs build only a part of one: they
splice a source into a base, drop one, or re-sync the taxonomy of what is there. The last
part follows the file through such runs. The counts of a source stay for as long as its rows
do, and a source whose rows come from a base without counts is named and not passed over,
because an absent entry means that the source asked nothing.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import json
import logging
import math
import pickle
from unittest.mock import MagicMock

import datasets
import huggingface_hub
import hydra
import pytest
import requests
from datasets.fingerprint import Hasher
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict
from PIL import Image as PILImage

from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.planktonzilla_dataset import update_planktonzilla as up

ECOTAXA = "https://ecotaxa.obs-vlfr.fr/api/object/"
WHOI_BIN = "https://ifcb-data.whoi.edu/api/bin/"
WHOI_HDR = "https://ifcb-data.whoi.edu/mvco/"

# Object 1134100639690 as EcoTaxa answered it, but for depth_max: 0.0 there, changed here so
# that the two depths cannot be swapped unseen.
ECOTAXA_OBJECT = {
    "objid": 1134100639690,
    "latitude": -9.175166666666668,
    "longitude": -92.16483333333333,
    "depth_min": 0.0,
    "depth_max": 5.5,
    "objdate": "2016-08-22",
    "objtime": "14:22:00",
}
ECOTAXA_NOT_FOUND = {"detail": "Object not found"}  # the body of the 404 for object 164727489

# Bin IFCB1_2006_191_183259: the JSON of the bin and its .hdr, which ends in the line of values.
WHOI_BIN_JSON = {
    "lat": 41.325,
    "lng": -70.5667,
    "depth": 0.0,
    "timestamp_iso": "2006-07-10T18:32:59+00:00",
    "instrument": "IFCB1",
}
WHOI_HDR_TOP = (
    '"Imaging FlowCytobot Acquisition Software version 1.0; October 2005"\r\n'
    '"Heidi M. Sosik and Robert J. Olson"\r\n'
    '"Woods Hole Oceanographic Institution"\r\n'
    '"SyringeStatus =  127"\r\n'
)
WHOI_HDR_WITH_VALUES = WHOI_HDR_TOP + '"Temp Humidity BinarizeThresh"\r\n" 32.5220455932617"," 10.8762231445312"," 40"\r\n'
# Bin IFCB1_2006_171_001337: the same header, and nothing after it.
WHOI_HDR_WITHOUT_VALUES = WHOI_HDR_TOP + '"Temp Humidity Binarize_thresh"\r\n'

NO_REQUEST_FAILED = {"not_found": 0, "other_status": 0, "transport_error": 0}

TAXONOMY_HEADER = (
    "Dataset,Raw_Labels,Kingdom,Phylum,Class,Order,Family,Genus,Species,"
    "proposed_label,plankton,root_class,qualifier,wikidata_ID,ecotaxa_ID,aphia_ID,NCBI_ID,BOLD_ID"
)


class Response:
    """What ``requests`` hands back, cut down to what the fetchers read."""

    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self.text = text
        self._payload = payload

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._payload is None:
            raise requests.exceptions.JSONDecodeError("Expecting value", "", 0)
        return self._payload


class Session:
    """A session that answers each URL from a table, raises the exception it finds there, and keeps what it was asked."""

    def __init__(self, answers, otherwise=None):
        self.answers = answers
        self.otherwise = otherwise
        self.asked = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, **kwargs):
        self.asked.append((url, kwargs))
        answer = self.answers.get(url, self.otherwise)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _nan_named(info):
    """Return ``info`` with every NaN replaced by the text ``"nan"``, so that two results compare with ``==``."""
    return {key: "nan" if isinstance(value, float) and math.isnan(value) else value for key, value in info.items()}


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# --------------------------------------------------------------------------- EcoTaxa, one object
def test_an_ecotaxa_object_gives_its_position_its_two_depths_and_its_date():
    """Four numbers and a date per image come from here: a wrong key or a swapped pair shifts every EcoTaxa source."""
    session = Session({ECOTAXA + "1134100639690": Response(200, ECOTAXA_OBJECT)})

    assert gp.retrieve_ecotaxa_metadata("1134100639690", session) == {
        "Depth_max": 5.5,
        "Depth_min": 0.0,
        "Latitude": -9.175166666666668,
        "Longitude": -92.16483333333333,
        "Timestamp": "2016-08-22",
        "ObjID": "1134100639690",
    }
    assert session.asked == [(ECOTAXA + "1134100639690", {"timeout": 10})]


def test_an_ecotaxa_object_without_a_latitude_keeps_nan_there_and_its_other_fields():
    """A field EcoTaxa has no value for is NaN on its own: it must not blank the fields that came with it."""
    session = Session({ECOTAXA + "7": Response(200, ECOTAXA_OBJECT | {"latitude": None, "objdate": None})})

    assert _nan_named(gp.retrieve_ecotaxa_metadata("7", session)) == {
        "Depth_max": 5.5,
        "Depth_min": 0.0,
        "Latitude": "nan",
        "Longitude": -92.16483333333333,
        "Timestamp": None,
        "ObjID": "7",
    }


@pytest.mark.parametrize("status", [404, 500, 429])
def test_an_object_ecotaxa_does_not_serve_gets_nan_keeps_its_id_and_is_not_logged(status, caplog):
    """404 is what EcoTaxa answers today for the published ids that were tried: NaN, the id kept, and no log line."""
    session = Session({ECOTAXA + "164727489": Response(status, ECOTAXA_NOT_FOUND)})

    assert _nan_named(gp.retrieve_ecotaxa_metadata("164727489", session)) == {
        "Depth_max": "nan",
        "Depth_min": "nan",
        "Latitude": "nan",
        "Longitude": "nan",
        "Timestamp": None,
        "ObjID": "164727489",
    }
    assert caplog.records == []


@pytest.mark.parametrize(
    "failure",
    [requests.Timeout("read timed out"), requests.ConnectionError("connection refused"), Response(200, payload=None)],
    ids=["timeout", "refused", "unreadable body"],
)
def test_an_ecotaxa_request_that_fails_gets_nan_and_a_warning_and_does_not_stop_the_build(failure, caplog):
    """A request that fails in transit is one image without metadata, never a build that stops: it warns and goes on."""
    session = Session({ECOTAXA + "164727489": failure})

    info = gp.retrieve_ecotaxa_metadata("164727489", session)

    assert _nan_named(info) == {
        "Depth_max": "nan",
        "Depth_min": "nan",
        "Latitude": "nan",
        "Longitude": "nan",
        "Timestamp": None,
        "ObjID": "164727489",
    }
    assert len(_warnings(caplog)) == 1 and "EcoTaxa metadata fetch failed for obj 164727489" in _warnings(caplog)[0]


def test_an_ecotaxa_field_that_is_not_a_number_ends_the_object_there(caplog):
    """Frozen as it is: the fields read before the bad one stay, the bad one and those after it are NaN, with a warning."""
    session = Session({ECOTAXA + "7": Response(200, ECOTAXA_OBJECT | {"latitude": "north"})})

    assert _nan_named(gp.retrieve_ecotaxa_metadata("7", session)) == {
        "Depth_max": 5.5,
        "Depth_min": 0.0,
        "Latitude": "nan",
        "Longitude": "nan",
        "Timestamp": None,
        "ObjID": "7",
    }
    assert len(_warnings(caplog)) == 1


# --------------------------------------------------------------------------- WHOI, one bin
def _whoi(bin_answer, hdr_answer):
    """Ask for bin B with these two answers; return what the fetcher made of them and the URLs it asked."""
    session = Session({WHOI_BIN + "B": bin_answer, WHOI_HDR + "B.hdr": hdr_answer})
    info = gp.retrieve_whoi_metadata("B", session)
    return _nan_named(info), [url for url, _ in session.asked]


def test_a_whoi_bin_gives_its_position_depth_and_date_and_its_header_the_temperature_and_humidity():
    """The only temperature and humidity of the dataset come from this header: the value line has to be read by name."""
    bin_id = "IFCB1_2006_191_183259"
    answers = {
        WHOI_BIN + bin_id: Response(200, WHOI_BIN_JSON),
        WHOI_HDR + f"{bin_id}.hdr": Response(200, text=WHOI_HDR_WITH_VALUES),
    }
    session = Session(answers)

    assert gp.retrieve_whoi_metadata(bin_id, session) == {
        "Latitude": 41.325,
        "Longitude": -70.5667,
        "Depth": 0.0,
        "Temperature": 32.5220455932617,
        "Humidity": 10.8762231445312,
        "Timestamp": "2006-07-10",
        "BinID": bin_id,
    }
    assert session.asked == [(WHOI_BIN + bin_id, {"timeout": 10}), (WHOI_HDR + f"{bin_id}.hdr", {"timeout": 10})]


def test_a_whoi_header_that_ends_before_its_values_leaves_temperature_and_humidity_nan():
    """Some bins have the header and no value line: that is two NaN, not an error and not the next line's text."""
    info, _ = _whoi(Response(200, WHOI_BIN_JSON), Response(200, text=WHOI_HDR_WITHOUT_VALUES))

    assert (info["Temperature"], info["Humidity"]) == ("nan", "nan")
    assert (info["Latitude"], info["Longitude"], info["Depth"], info["Timestamp"]) == (41.325, -70.5667, 0.0, "2006-07-10")


def test_a_whoi_header_whose_values_are_separated_by_spaces_is_read_too():
    """Frozen as it is: a value line without commas is split on blanks instead."""
    info, _ = _whoi(Response(200, WHOI_BIN_JSON), Response(200, text='"Temp Humidity BinarizeThresh"\r\n 32.5 10.8 40\r\n'))

    assert (info["Temperature"], info["Humidity"]) == (32.5, 10.8)


def test_a_whoi_bin_the_service_fails_on_keeps_nan_for_its_position_and_still_reads_its_header():
    """The two requests of a bin are independent: a 500 on the first must not cost the temperature of the second."""
    info, asked = _whoi(Response(500), Response(200, text=WHOI_HDR_WITH_VALUES))

    assert info == {
        "Latitude": "nan",
        "Longitude": "nan",
        "Depth": "nan",
        "Temperature": 32.5220455932617,
        "Humidity": 10.8762231445312,
        "Timestamp": None,
        "BinID": "B",
    }
    assert asked == [WHOI_BIN + "B", WHOI_HDR + "B.hdr"]


def test_a_whoi_bin_without_values_and_without_a_header_is_nan_throughout():
    """Null fields in the JSON and a missing .hdr are the plain case of a bin with nothing: NaN, no date, no warning."""
    info, _ = _whoi(Response(200, {"lat": None, "lng": None, "depth": None, "timestamp_iso": None}), Response(404))

    assert info == {
        "Latitude": "nan",
        "Longitude": "nan",
        "Depth": "nan",
        "Temperature": "nan",
        "Humidity": "nan",
        "Timestamp": None,
        "BinID": "B",
    }


@pytest.mark.parametrize(
    "failure", [requests.ConnectionError("connection refused"), Response(200, payload=None)], ids=["refused", "unreadable body"]
)
def test_a_whoi_bin_whose_first_request_fails_is_left_nan_and_its_header_is_not_asked_for(failure, caplog):
    """Frozen as it is: a failure on the bin ends that bin with a warning, the header request is never sent."""
    info, asked = _whoi(failure, Response(200, text=WHOI_HDR_WITH_VALUES))

    assert info == {
        "Latitude": "nan",
        "Longitude": "nan",
        "Depth": "nan",
        "Temperature": "nan",
        "Humidity": "nan",
        "Timestamp": None,
        "BinID": "B",
    }
    assert asked == [WHOI_BIN + "B"]
    assert len(_warnings(caplog)) == 1 and "WHOI metadata fetch failed for bin B" in _warnings(caplog)[0]


def test_a_whoi_header_request_that_fails_keeps_what_the_bin_answered(caplog):
    """A timeout on the header loses the temperature and the humidity, not the position the bin already gave."""
    info, _ = _whoi(Response(200, WHOI_BIN_JSON), requests.Timeout("read timed out"))

    assert info == {
        "Latitude": 41.325,
        "Longitude": -70.5667,
        "Depth": 0.0,
        "Temperature": "nan",
        "Humidity": "nan",
        "Timestamp": "2006-07-10",
        "BinID": "B",
    }
    assert len(_warnings(caplog)) == 1


def test_a_whoi_value_that_is_not_a_number_is_left_as_text_with_the_field_after_it(caplog):
    """Frozen as it is, and worth knowing: the text is returned, and the flattening step downstream cannot cast it."""
    info, _ = _whoi(
        Response(200, WHOI_BIN_JSON), Response(200, text='"Temp Humidity BinarizeThresh"\r\n" n/a"," 10.8"," 40"\r\n')
    )

    assert info == {
        "Latitude": 41.325,
        "Longitude": -70.5667,
        "Depth": 0.0,
        "Temperature": " n/a",
        "Humidity": " 10.8",
        "Timestamp": "2006-07-10",
        "BinID": "B",
    }
    assert len(_warnings(caplog)) == 1


# --------------------------------------------------------------------------- the report
def test_the_report_counts_every_request_by_the_way_it_ended():
    """ok, not found, another status, no answer: four different facts about a service, which one total would hide."""
    report = gp.FetchReport()
    answers = {"a": Response(200), "b": Response(404), "c": Response(503), "d": requests.Timeout("read timed out")}
    observed = report.observe(Session(answers))

    for url in ("a", "a", "b", "c"):
        observed.get(url, timeout=10)
    with pytest.raises(requests.Timeout):
        observed.get("d", timeout=10)

    assert report.as_dict() == {"requests": 5, "ok": 2, "not_found": 1, "other_status": 1, "transport_error": 1}
    assert (report.requests, report.failures) == (5, 3)
    assert report.summary() == "5 requests: 2 ok, 1 not found, 1 other status, 1 transport error"


def test_an_observed_session_hands_back_exactly_what_the_session_gave():
    """The report watches and must not stand in the way: the same response back, the same exception out, the same call in."""
    response, failure = Response(404), requests.ConnectionError("connection refused")
    session = Session({"a": response, "b": failure})
    observed = gp.FetchReport().observe(session)

    assert observed.get("a", timeout=10) is response
    with pytest.raises(requests.ConnectionError) as raised:
        observed.get("b", timeout=10)

    assert raised.value is failure
    assert session.asked == [("a", {"timeout": 10}), ("b", {"timeout": 10})]


def test_a_service_that_answers_none_of_the_first_requests_is_called_out_early_and_once(caplog):
    """A source takes hours: a service that knows none of its ids has to be said at the start, not at the end."""
    report = gp.FetchReport()
    observed = report.observe(Session({}, otherwise=Response(404)))

    for number in range(report.EARLY_WARNING_AFTER - 1):
        observed.get(f"{ECOTAXA}{number}", timeout=10)
    assert _warnings(caplog) == []

    for number in range(report.EARLY_WARNING_AFTER + 1):
        observed.get(f"{ECOTAXA}late{number}", timeout=10)

    (warning,) = _warnings(caplog)
    assert "ecotaxa.obs-vlfr.fr has answered none of the first 100 metadata requests" in warning
    assert "100 requests: 0 ok, 100 not found, 0 other status, 0 transport error" in warning


def test_a_service_that_answers_some_of_the_first_requests_is_not_called_out(caplog):
    """Objects without metadata are ordinary: only a service that answers nothing at all is worth interrupting for."""
    report = gp.FetchReport()
    observed = report.observe(Session({ECOTAXA + "0": Response(200)}, otherwise=Response(404)))

    for number in range(2 * report.EARLY_WARNING_AFTER):
        observed.get(f"{ECOTAXA}{number}", timeout=10)

    assert _warnings(caplog) == []
    assert report.as_dict() == {"requests": 200, "ok": 1, "not_found": 199, "other_status": 0, "transport_error": 0}


def test_a_redefiner_that_has_counted_requests_is_pickled_and_hashed_as_one_that_has_counted_none(tmp_path):
    """`datasets` pickles the redefiner into its workers and its cache keys: the counts must neither stop a map nor redo one."""
    taxonomy = tmp_path / "taxonomy.csv"
    taxonomy.write_text(f"{TAXONOMY_HEADER}\nflowcamnet,Copepoda,,,,,,,,Copepoda,True,living,,,,,,\n")
    fresh, used = (gp.EcoTaxaRedefiner(csv_taxonomies_path=str(taxonomy)) for _ in range(2))
    for outcome in ("ok", "not_found", "transport_error"):
        used.fetch_report.record(outcome, ECOTAXA + "1")

    in_a_worker = pickle.loads(pickle.dumps(used))

    assert in_a_worker.fetch_report.requests == 0 and used.fetch_report.requests == 3
    assert Hasher.hash(used) == Hasher.hash(fresh)


# --------------------------------------------------------------------------- a source, rebuilt
@pytest.fixture()
def rebuild(tmp_path, monkeypatch):
    """Rebuild a small source through the real ``redefine``, its metadata service played by a ``Session``."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(gp, "num_proc", 1)

    def _rebuild(redefiner_class, source, files, session=None):
        if session is not None:
            monkeypatch.setattr(gp.requests, "Session", lambda: session)
        suffix = files[0].rsplit(".", 1)[-1]
        for file in files:
            path = tmp_path / source / file
            path.parent.mkdir(parents=True, exist_ok=True)
            PILImage.new("RGB", (8, 8), (70, 110, 150)).save(path)
        labels = sorted({file.split("/")[0] for file in files})
        taxonomy = tmp_path / f"{source}.csv"
        taxonomy.write_text(
            "\n".join([TAXONOMY_HEADER, *(f"{source},{label},,,,,,,,{label},False,detritus,,,,,," for label in labels)]) + "\n"
        )

        redefiner = redefiner_class(csv_taxonomies_path=str(taxonomy))
        images = {"train": str(tmp_path / source / f"*/*.{suffix}")}
        loaded = datasets.load_dataset("imagefolder", data_files=images, cache_dir=str(tmp_path / "cache"))
        rows = redefiner.redefine(hf_dataset=loaded, dataset_name=source, num_proc=1).remove_columns("image").to_list()
        return redefiner, {row["original_path"].rsplit("/", 1)[-1]: row for row in rows}

    return _rebuild


def _numbers(row):
    """The six numeric metadata columns of a row, NaN and null told apart."""
    columns = ("Latitude", "Longitude", "Depth_min", "Depth_max", "Temperature", "Humidity")
    return tuple("nan" if isinstance(row[column], float) and math.isnan(row[column]) else row[column] for column in columns)


def test_an_ecotaxa_source_rebuilt_against_a_service_that_knows_no_id_is_all_nan_and_the_build_says_so(rebuild, caplog):
    """What a rebuild of flowcamnet meets today: the rows are as they would have been, and they are no longer silent."""
    files = ["Copepoda/164727489.jpg", "Copepoda/164727490.jpg", "detritus/164727491.jpg"]
    session = Session({}, otherwise=Response(404, ECOTAXA_NOT_FOUND))

    redefiner, rows = rebuild(gp.EcoTaxaRedefiner, "flowcamnet", files, session)

    assert sorted(url for url, _ in session.asked) == [ECOTAXA + "164727489", ECOTAXA + "164727490", ECOTAXA + "164727491"]
    for name in ("164727489", "164727490", "164727491"):
        row = rows[f"{name}.jpg"]
        assert _numbers(row) == ("nan", "nan", "nan", "nan", None, None)
        assert (row["ObjID"], row["timestamp"]) == (name, None)
    assert redefiner.fetch_report.as_dict() == {"requests": 3, "ok": 0, "not_found": 3, "other_status": 0, "transport_error": 0}
    said = [message for message in _warnings(caplog) if message.startswith("Metadata requests for «flowcamnet»")]
    assert len(said) == 1 and "3 requests: 0 ok, 3 not found, 0 other status, 0 transport error" in said[0]


def test_an_ecotaxa_source_gets_the_values_of_the_objects_the_service_knows_and_nan_for_the_others(rebuild):
    """The row of each image holds its own object's answer: one request per image, joined on the file name."""
    files = ["Copepoda/164727489.jpg", "Copepoda/164727490.jpg", "detritus/164727491.jpg"]
    answers = {ECOTAXA + "164727489": Response(200, ECOTAXA_OBJECT), ECOTAXA + "164727491": requests.Timeout("read timed out")}

    redefiner, rows = rebuild(gp.EcoTaxaRedefiner, "flowcamnet", files, Session(answers, otherwise=Response(404)))

    known = rows["164727489.jpg"]
    assert _numbers(known) == pytest.approx((-9.175166666666668, -92.16483333333333, 0.0, 5.5, None, None))
    assert (known["ObjID"], known["timestamp"]) == ("164727489", "2016-08-22")
    assert _numbers(rows["164727490.jpg"]) == _numbers(rows["164727491.jpg"]) == ("nan", "nan", "nan", "nan", None, None)
    assert redefiner.fetch_report.as_dict() == {"requests": 3, "ok": 1, "not_found": 1, "other_status": 0, "transport_error": 1}


def test_a_whoi_source_asks_twice_per_bin_and_gives_every_image_of_a_bin_the_same_values(rebuild, caplog):
    """A bin holds hundreds of images: asking per image would be millions of requests, and per bin they must all agree."""
    caplog.set_level(logging.INFO, logger=gp.logger.name)
    first, second = "IFCB1_2006_191_183259", "IFCB1_2006_171_001337"
    files = [f"Ciliate_mix/{first}_00001.png", f"detritus/{first}_00002.png", f"Ciliate_mix/{second}_00005.png"]
    answers = {
        WHOI_BIN + first: Response(200, WHOI_BIN_JSON),
        WHOI_HDR + f"{first}.hdr": Response(200, text=WHOI_HDR_WITH_VALUES),
        WHOI_BIN + second: Response(200, WHOI_BIN_JSON | {"timestamp_iso": "2006-06-20T00:13:37+00:00"}),
        WHOI_HDR + f"{second}.hdr": Response(200, text=WHOI_HDR_WITHOUT_VALUES),
    }
    session = Session(answers)

    redefiner, rows = rebuild(gp.WHOIRedefiner, "whoi", files, session)

    assert sorted(url for url, _ in session.asked) == sorted(answers)
    measured = pytest.approx((41.325, -70.5667, 0.0, 0.0, 32.5220455932617, 10.8762231445312))
    assert _numbers(rows[f"{first}_00001.png"]) == measured and _numbers(rows[f"{first}_00002.png"]) == measured
    without_values = _numbers(rows[f"{second}_00005.png"])
    assert without_values[:4] == pytest.approx((41.325, -70.5667, 0.0, 0.0)) and without_values[4:] == ("nan", "nan")
    assert {row["ObjID"] for row in rows.values()} == {first, second}
    assert redefiner.fetch_report.as_dict() == {"requests": 4, "ok": 4} | NO_REQUEST_FAILED
    assert "Metadata requests for «whoi»: 4 requests: 4 ok" in caplog.text and _warnings(caplog) == []


def test_every_jedi_row_gets_the_position_and_depth_of_the_one_deployment(rebuild):
    """JEDI has no metadata per image: the coordinates of its 1.9 million rows are this constant, and no request."""
    redefiner, rows = rebuild(gp.JediRedefiner, "jedioceans", ["Copepoda/a.jpg", "detritus/b.jpg"])

    assert redefiner.metadata == {"Latitude": "34.682718", "Longitude": "139.444779", "Depth_min": "20", "Depth_max": "20"}
    for row in rows.values():
        assert _numbers(row) == pytest.approx((34.682718, 139.444779, 20.0, 20.0, None, None))
    assert redefiner.fetch_report.requests == 0


# --------------------------------------------------------------------------- the end of a build
def _asked(**outcomes):
    """A report as a source leaves it, having ended this many requests each way."""
    report = gp.FetchReport()
    for outcome, times in outcomes.items():
        for _ in range(times):
            report.record(outcome, ECOTAXA + "1")
    return report


def test_the_report_of_a_build_is_logged_and_saved_beside_its_output_for_the_sources_that_asked(tmp_path, caplog):
    """The file is what stays beside the dataset of a multi-day build's requests: one entry per source that asked, no other.

    The job log has the same lines, for as long as it is kept.
    """
    caplog.set_level(logging.INFO)
    reports = {"isiisnet": gp.FetchReport(), "flowcamnet": _asked(not_found=3), "whoi": _asked(ok=4)}

    saved = mk.report_metadata_fetches(reports, tmp_path / "planktonzilla")

    assert saved == tmp_path / "planktonzilla.metadata_fetch_report.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == {
        "sources": {
            "flowcamnet": {"requests": 3, "ok": 0, "not_found": 3, "other_status": 0, "transport_error": 0},
            "whoi": {"requests": 4, "ok": 4, "not_found": 0, "other_status": 0, "transport_error": 0},
        }
    }
    (warning,) = _warnings(caplog)
    assert "Metadata requests for «flowcamnet»: 3 requests: 0 ok, 3 not found" in warning
    assert "Metadata requests for «whoi»: 4 requests: 4 ok" in caplog.text
    assert "isiisnet" not in caplog.text


def test_a_build_that_asked_no_service_writes_no_report(tmp_path):
    """Most builds rebuild sources that ask nothing: an empty report beside each would only teach people to ignore it."""
    assert mk.report_metadata_fetches({"isiisnet": gp.FetchReport()}, tmp_path / "planktonzilla") is None
    assert list(tmp_path.iterdir()) == []


def test_a_build_that_asked_no_service_does_not_leave_the_report_of_the_build_it_replaced(tmp_path):
    """A report left beside a dataset that was built since would be read as the account of that dataset."""
    earlier = mk.report_metadata_fetches({"flowcamnet": _asked(not_found=3)}, tmp_path / "planktonzilla")
    assert earlier.exists()

    mk.report_metadata_fetches({"isiisnet": gp.FetchReport()}, tmp_path / "planktonzilla")

    assert not earlier.exists()


def test_a_build_saves_what_the_services_answered_once_the_dataset_is_written(tmp_path, monkeypatch):
    """The wiring of `pz_planktonzilla`: from the redefiner of each rebuilt source to the file beside the output."""
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_geo_metadata_fetch")
    output_dir = tmp_path / "out" / "planktonzilla"
    overrides = ["sources=[isiisnet,flowcamnet]", f"data_dir={tmp_path / 'data'}", f"output_dir={output_dir}"]
    cfg = hydra.compose(config_name="planktonzilla", overrides=overrides)
    GlobalHydra.instance().clear()

    def rebuilt_source(entry, *, redefiner, **kwargs):
        if entry["name"] == "flowcamnet":
            for _ in range(3):
                redefiner.fetch_report.record("not_found", ECOTAXA + "1")
        return datasets.Dataset.from_dict({"dataset": [entry["name"]]})

    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(gp.hydra.utils, "instantiate", lambda *args, **kwargs: MagicMock(ensure_sidecars=lambda: {}))
    monkeypatch.setattr(mk, "import_and_redefine_source", rebuilt_source)
    monkeypatch.setattr(mk, "assert_consolidated_schema", lambda ds, **kwargs: None)
    monkeypatch.setattr(mk, "log_lookup_coverage", lambda *args, **kwargs: None)
    monkeypatch.setattr(mk, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)

    mk.main(cfg)

    assert datasets.load_from_disk(str(output_dir))["dataset"] == ["isiisnet", "flowcamnet"]
    saved = json.loads((output_dir.parent / "planktonzilla.metadata_fetch_report.json").read_text(encoding="utf-8"))
    assert saved == {
        "sources": {"flowcamnet": {"requests": 3, "ok": 0, "not_found": 3, "other_status": 0, "transport_error": 0}}
    }


# --------------------------------------------------------------------------- the report follows the rows
THREE_NOT_FOUND = {"requests": 3, "ok": 0, "not_found": 3, "other_status": 0, "transport_error": 0}
FOUR_OK = {"requests": 4, "ok": 4} | NO_REQUEST_FAILED
WITHOUT_COUNTS = "carried_over_without_counts"


def _rows(*sources):
    """Two rows of each source, with the columns a base has to hold for its rows to be carried over as they are."""
    names = [source for source in sources for _ in range(2)]
    columns = (*constants.LICENSE_COLS, constants.CUSTOM_METADATA_COL)
    return datasets.Dataset.from_dict({"dataset": names, **{column: [""] * len(names) for column in columns}})


def _report_file(output_dir):
    return output_dir.with_name(f"{output_dir.name}.metadata_fetch_report.json")


def _report_beside(output_dir):
    """What the report beside the dataset at ``output_dir`` holds, or ``None`` when there is no file."""
    path = _report_file(output_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _sources_of(output_dir):
    """The sources of the dataset saved at ``output_dir``, in the order of their rows."""
    return list(dict.fromkeys(datasets.load_from_disk(str(output_dir))["dataset"]))


def _said_of_the_file(caplog, output_dir):
    """The log lines that name the report file of ``output_dir``."""
    return [record.getMessage() for record in caplog.records if str(_report_file(output_dir)) in record.getMessage()]


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """Run ``pz_planktonzilla`` with the given overrides and return what the report beside its output holds.

    The run is the command's own from its plan to its save, the splice into a base included.
    Only the import of a source is played: it gives two rows and records the requests the test
    names for that source (``flowcamnet={"not_found": 3}``). Those rows have no taxonomy
    columns, which are not what is looked at here, so ``sync_taxonomy`` is off.
    """
    compose = hydra.compose  # kept from the patch below, which is for the importer configs and would take the run's too
    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(gp.hydra.utils, "instantiate", lambda *args, **kwargs: MagicMock(ensure_sidecars=lambda: {}))
    monkeypatch.setattr(mk, "assert_consolidated_schema", lambda ds, **kwargs: None)
    monkeypatch.setattr(mk, "log_lookup_coverage", lambda *args, **kwargs: None)
    monkeypatch.setattr(mk, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)
    requests_of = {}

    def rebuilt_source(entry, *, redefiner, **kwargs):
        for outcome, times in requests_of.get(entry["name"], {}).items():
            for _ in range(times):
                redefiner.fetch_report.record(outcome, ECOTAXA + "1")
        return _rows(entry["name"])

    monkeypatch.setattr(mk, "import_and_redefine_source", rebuilt_source)

    def _run(*overrides, output_dir=tmp_path / "planktonzilla", config_name="planktonzilla", **requests_by_source):
        requests_of.clear()
        requests_of.update(requests_by_source)
        GlobalHydra.instance().clear()
        hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_geo_metadata_fetch")
        settings = [f"data_dir={tmp_path / 'data'}", f"output_dir={output_dir}", "sync_taxonomy=false"]
        cfg = compose(config_name=config_name, overrides=[*settings, *overrides])
        GlobalHydra.instance().clear()
        mk.main(cfg)
        return _report_beside(output_dir)

    return _run


def test_adding_a_source_that_asks_nothing_keeps_the_counts_of_the_sources_already_there(run, tmp_path, caplog):
    """The file reports on the dataset, not on the last run: flowcamnet's rows are still there, with what their build lost.

    This is the everyday run, a source spliced into what is on disk. It used to remove the file,
    and to log that the file had reported "the build this one replaced".
    """
    caplog.set_level(logging.INFO)
    output_dir = tmp_path / "planktonzilla"
    assert run("sources=[isiisnet,flowcamnet]", flowcamnet={"not_found": 3}) == {"sources": {"flowcamnet": THREE_NOT_FOUND}}
    caplog.clear()

    after = run("sources=[lensless]", "base=local")

    assert _sources_of(output_dir) == ["isiisnet", "flowcamnet", "lensless"]
    assert after == {"sources": {"flowcamnet": THREE_NOT_FOUND}}
    assert _said_of_the_file(caplog, output_dir) == [f"Saved the metadata fetch report to {_report_file(output_dir)}."]
    assert "It keeps the counts the report of the base gave for the sources carried over: flowcamnet." in caplog.text


def test_refreshing_one_source_of_the_paper_s_build_in_place_keeps_what_the_others_were_answered(run, tmp_path):
    """The run this was found on: the build of the paper, days of requests, then `base=local sources=[lensless]`.

    The rows EcoTaxa knew nothing of are all still in the dataset after it, so the file has to say so still.
    """
    unknown_to_ecotaxa = {source: {"not_found": 3} for source in ("flowcamnet", "uvp6net", "zooscan", "global_uvp5")}
    built = run(config_name="planktonzilla_paper", whoi={"ok": 4}, **unknown_to_ecotaxa)
    assert built == {"sources": {"whoi": FOUR_OK} | {source: THREE_NOT_FOUND for source in unknown_to_ecotaxa}}

    refreshed = run("base=local", "sources=[lensless]", config_name="planktonzilla_paper")

    assert refreshed == built
    assert len(_sources_of(tmp_path / "planktonzilla")) == 15


def test_a_source_that_asks_is_reported_beside_the_sources_carried_over(run):
    """A splice adds to the account and takes nothing from it: the file used to be written again with the new source alone."""
    run("sources=[flowcamnet]", flowcamnet={"not_found": 3})

    after = run("sources=[whoi]", "base=local", whoi={"ok": 4})

    assert after == {"sources": {"flowcamnet": THREE_NOT_FOUND, "whoi": FOUR_OK}}


def test_rebuilding_a_source_replaces_its_counts_and_leaves_those_of_the_others(run):
    """The rows of a rebuilt source are new: its earlier counts describe none of them, whether it asks again or not."""
    run("sources=[whoi,flowcamnet]", whoi={"ok": 4}, flowcamnet={"not_found": 3})

    asked_again = run("sources=[flowcamnet]", "base=local", flowcamnet={"ok": 2, "transport_error": 1})
    asked_nothing = run("sources=[flowcamnet]", "base=local")

    two_of_three = {"requests": 3, "ok": 2, "not_found": 0, "other_status": 0, "transport_error": 1}
    assert asked_again == {"sources": {"whoi": FOUR_OK, "flowcamnet": two_of_three}}
    assert asked_nothing == {"sources": {"whoi": FOUR_OK}}


def test_a_run_that_rebuilds_nothing_leaves_the_report_as_it_is(run):
    """`base=local sources=[]` is the run that re-syncs the taxonomy: every row is still the one that was built and counted.

    The sync itself is off in the runs of this fixture; the last test of the file goes through it.
    """
    built = run("sources=[isiisnet,flowcamnet]", flowcamnet={"not_found": 3})

    assert run("sources=[]", "base=local") == built == {"sources": {"flowcamnet": THREE_NOT_FOUND}}


def test_dropping_a_source_takes_its_counts_out_and_the_file_goes_with_the_last_of_them(run, tmp_path, caplog):
    """Counts without rows would be read as rows that lost their metadata, and a report with nothing in it is not kept."""
    caplog.set_level(logging.INFO)
    output_dir = tmp_path / "planktonzilla"
    run("sources=[isiisnet,whoi,flowcamnet]", whoi={"ok": 4}, flowcamnet={"not_found": 3})

    assert run("sources=[]", "base=local", "drop=[flowcamnet]") == {"sources": {"whoi": FOUR_OK}}
    caplog.clear()
    assert run("sources=[]", "base=local", "drop=[whoi]") is None

    assert _sources_of(output_dir) == ["isiisnet"]
    assert _said_of_the_file(caplog, output_dir) == [
        f"Removed {_report_file(output_dir)}: it reported on a dataset saved there earlier, and there is nothing to report on "
        "the one this run saved."
    ]


def test_a_build_without_a_base_does_not_keep_the_report_of_the_dataset_that_was_there(run):
    """Nothing is carried over without a base, so nothing of the earlier account is: this was so before, and stays so."""
    run("sources=[whoi,flowcamnet]", whoi={"ok": 4}, flowcamnet={"not_found": 3})

    assert run("sources=[whoi]", "allow_partial_overwrite=true", whoi={"ok": 4}) == {"sources": {"whoi": FOUR_OK}}
    assert run("sources=[isiisnet]", "allow_partial_overwrite=true") is None


def test_the_counts_of_a_base_elsewhere_on_disk_come_with_its_rows(run, tmp_path):
    """`base=<path>`: the account of the carried rows is the file beside that base, which the run reads and leaves alone.

    What an earlier dataset left beside the output is not: that dataset is the one being replaced.
    """
    base, output_dir = tmp_path / "base", tmp_path / "planktonzilla"
    beside_the_base = run("sources=[isiisnet,flowcamnet]", output_dir=base, flowcamnet={"not_found": 3})
    assert run("sources=[whoi]", whoi={"ok": 4}) == {"sources": {"whoi": FOUR_OK}}

    after = run("sources=[lensless]", f"base={base}")

    assert _sources_of(output_dir) == ["isiisnet", "flowcamnet", "lensless"]
    assert after == {"sources": {"flowcamnet": THREE_NOT_FOUND}}
    assert _report_beside(base) == beside_the_base == {"sources": {"flowcamnet": THREE_NOT_FOUND}}


def test_sources_carried_over_from_the_hub_are_named_as_having_no_counts(run, tmp_path, monkeypatch, caplog):
    """The Hub holds the dataset and not its report: what the services answered for those rows is not known.

    An absent entry says that a source asked nothing, so the file names them instead. It also
    takes the place of the report an earlier build left there, which was about a dataset that
    this run replaces.
    """
    caplog.set_level(logging.INFO)
    output_dir = tmp_path / "planktonzilla"
    run("sources=[whoi]", whoi={"ok": 4})
    monkeypatch.setattr(mk, "load_dataset", lambda repo_id, split: _rows("isiisnet", "flowcamnet"))

    after = run("sources=[lensless]", "base=hub")

    assert _sources_of(output_dir) == ["isiisnet", "flowcamnet", "lensless"]
    assert after == {"sources": {}, WITHOUT_COUNTS: ["isiisnet", "flowcamnet"]}
    named = "the sources carried over from a base that has no counts for them: isiisnet, flowcamnet."
    assert f"It names under 'carried_over_without_counts' {named}" in caplog.text


def test_sources_carried_over_from_a_base_on_disk_that_has_no_report_are_named_too(run, tmp_path):
    """No file beside a base is what a build that asked nothing leaves, and also a copy of the Hub or a build of before.

    The run cannot tell which, so it does not let those rows pass for rows that asked nothing.
    """
    base = tmp_path / "copy_of_the_hub"
    _rows("isiisnet", "flowcamnet").save_to_disk(str(base))

    assert run("sources=[lensless]", f"base={base}") == {"sources": {}, WITHOUT_COUNTS: ["isiisnet", "flowcamnet"]}


def test_a_source_stays_named_until_it_is_built_again_or_dropped(run, tmp_path):
    """What is not known of a row stays so through the runs that carry it, and ends with the row."""
    output_dir = tmp_path / "planktonzilla"
    _rows("isiisnet", "whoi", "flowcamnet").save_to_disk(str(output_dir))

    spliced = run("sources=[lensless]", "base=local")
    rebuilt = run("sources=[flowcamnet]", "base=local", flowcamnet={"not_found": 3})
    dropped = run("sources=[]", "base=local", "drop=[whoi]")
    all_built = run("sources=[isiisnet]", "base=local")

    assert spliced == {"sources": {}, WITHOUT_COUNTS: ["isiisnet", "whoi", "flowcamnet"]}
    assert rebuilt == {"sources": {"flowcamnet": THREE_NOT_FOUND}, WITHOUT_COUNTS: ["isiisnet", "whoi"]}
    assert dropped == {"sources": {"flowcamnet": THREE_NOT_FOUND}, WITHOUT_COUNTS: ["isiisnet"]}
    assert all_built == {"sources": {"flowcamnet": THREE_NOT_FOUND}}


def test_a_report_of_the_base_that_cannot_be_read_costs_one_warning_and_the_run_ends_as_it_should(run, tmp_path, caplog):
    """The file is read between the save and the push of a build that can last days: it must not be what ends one.

    The sources it counted are then named as those of a base without a report.
    """
    output_dir = tmp_path / "planktonzilla"
    run("sources=[isiisnet,flowcamnet]", flowcamnet={"not_found": 3})
    _report_file(output_dir).write_text('{"sources": {"flowcamnet"', encoding="utf-8")
    caplog.clear()

    after = run("sources=[lensless]", "base=local")

    assert _sources_of(output_dir) == ["isiisnet", "flowcamnet", "lensless"]
    assert after == {"sources": {}, WITHOUT_COUNTS: ["isiisnet", "flowcamnet"]}
    (warning,) = [message for message in _warnings(caplog) if "metadata fetch report" in message]
    assert f"The metadata fetch report beside {output_dir} cannot be read (JSONDecodeError" in warning


@pytest.mark.parametrize(
    "left_there",
    [
        b"\xff\xfe\x00",
        b"[]",
        b'{"sources": ["flowcamnet"]}',
        b'{"sources": {"flowcamnet": 3}}',
        b'{"sources": {}, "carried_over_without_counts": "flowcamnet"}',
        b"[" * 100_000,
        None,
    ],
    ids=[
        "not text",
        "a list",
        "sources as a list",
        "an entry that is no counts",
        "names that are no list",
        "nested too deep to parse",
        "a directory",
    ],
)
def test_whatever_lies_where_the_report_of_the_base_should_be_is_one_warning(left_there, tmp_path, caplog):
    """Each of these is told once and then treated as no report: nothing in that file may raise out of a finished build."""
    beside_the_base = _report_file(tmp_path / "base")
    if left_there is None:
        beside_the_base.mkdir()
    else:
        beside_the_base.write_bytes(left_there)

    saved = mk.report_metadata_fetches({}, tmp_path / "planktonzilla", carried=["flowcamnet"], carried_from=tmp_path / "base")

    assert json.loads(saved.read_text(encoding="utf-8")) == {"sources": {}, WITHOUT_COUNTS: ["flowcamnet"]}
    (warning,) = _warnings(caplog)
    assert f"The metadata fetch report beside {tmp_path / 'base'} cannot be read" in warning


@pytest.mark.parametrize("reports", [{"whoi": {"ok": 4}}, {}], ids=["a report to write", "a report to remove"])
def test_a_report_that_cannot_be_brought_up_to_date_costs_a_warning_and_not_the_run(reports, tmp_path, caplog):
    """The dataset is saved by then and the push comes next: this file is not worth the days the build took."""
    in_the_way = _report_file(tmp_path / "planktonzilla")
    in_the_way.mkdir()
    reports = {source: _asked(**outcomes) for source, outcomes in reports.items()}

    assert mk.report_metadata_fetches(reports, tmp_path / "planktonzilla") is None

    (warning,) = _warnings(caplog)
    assert f"The metadata fetch report could not be brought up to date at {in_the_way}" in warning


def test_the_sources_of_a_base_are_read_in_the_order_of_their_rows_and_a_base_without_the_column_has_none():
    """What a run carries over is worked out from this list, on a base that is whatever was saved there."""
    in_two_runs = datasets.Dataset.from_dict({"dataset": ["whoi", "isiisnet", None, "whoi"]})

    assert mk.source_names(in_two_runs) == ["whoi", "isiisnet"]
    assert mk.source_names(datasets.Dataset.from_dict({"image_path": ["a.png"]})) == []


def test_sources_that_a_base_names_by_number_are_written_as_text_and_found_again_by_the_next_run(run, tmp_path, caplog):
    """Nothing says that the `dataset` column of a base holds text, and its values end in a log line and in a JSON file.

    Neither may raise once the dataset is saved, and the next run looks the names up in that file as text.
    """
    base = tmp_path / "numbered"
    _rows(7, 3).save_to_disk(str(base))

    copied = run("sources=[]", f"base={base}")
    again = run("sources=[]", "base=local")

    assert copied == again == {"sources": {}, WITHOUT_COUNTS: ["7", "3"]}
    assert not [message for message in _warnings(caplog) if "metadata fetch report" in message]


@pytest.fixture()
def two_sources(tmp_path, monkeypatch):
    """The images and the taxonomy of a flowcamnet and a lensless of two images each, for the commands to build for real.

    Nothing of a command is played but EcoTaxa, which answers what ``two_sources.session`` is
    set to: import, redefinition, splice and re-sync are the command's own. The dataset goes
    to ``<data_dir>/planktonzilla-17M``, where every one of the commands saves it by default.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(gp, "num_proc", 1)

    class Built:
        names = ("flowcamnet", "lensless")
        session = Session({}, otherwise=Response(404, ECOTAXA_NOT_FOUND))
        output_dir = tmp_path / "data" / "planktonzilla-17M"
        settings = (f"taxonomy_csv_path={tmp_path / 'taxonomy.csv'}", f"data_dir={tmp_path / 'data'}", "num_proc=1")

        def run(self, *overrides, command=mk, config_name="planktonzilla"):
            """Run one of the build commands on the two sources and return what the report beside the dataset holds."""
            GlobalHydra.instance().clear()
            hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_geo_metadata_fetch")
            cfg = hydra.compose(config_name=config_name, overrides=[*self.settings, *overrides])
            if command is gp:  # the command of before has no `sources`: it builds every source of its registry
                with open_dict(cfg):
                    cfg.datasets = [entry for entry in cfg.datasets if entry["name"] in self.names]
            command.main(cfg)
            return _report_beside(self.output_dir)

    built = Built()
    monkeypatch.setattr(gp.requests, "Session", lambda: built.session)
    images = {
        "flowcamnet": ["Copepoda/164727489.png", "detritus/164727490.png"],
        "lensless": ["copepoda/a.png", "diatom/b.png"],
    }
    taxonomy = [TAXONOMY_HEADER]
    for source, files in images.items():
        for file in files:
            path = tmp_path / "data" / f"{source}datasetimporter_imagefolder" / file
            path.parent.mkdir(parents=True, exist_ok=True)
            PILImage.new("RGB", (8, 8), (70, 110, 150)).save(path)
            label = file.split("/")[0]
            taxonomy.append(f"{source},{label},,,,,,,,{label},False,detritus,,,,,,")
    (tmp_path / "taxonomy.csv").write_text("\n".join(taxonomy) + "\n")
    yield built
    GlobalHydra.instance().clear()  # left initialised by the last run: the import of a source composes its own configuration


def test_the_counts_of_a_real_build_are_still_there_after_the_splice_and_the_re_sync_that_follow(two_sources):
    """The whole command, nothing played but an EcoTaxa that knows no id: import, redefinition, splice and re-sync are its own.

    The two later runs carry flowcamnet's rows over and ask EcoTaxa nothing, so the two requests
    of the build are all that was ever asked for those rows, and the file is where a reader of
    the dataset finds that both failed.
    """
    session, output_dir = two_sources.session, two_sources.output_dir

    def run(*overrides):
        return two_sources.run("clean=none", *overrides)

    both_failed = {"sources": {"flowcamnet": {"requests": 2, "ok": 0, "not_found": 2, "other_status": 0, "transport_error": 0}}}
    assert run("sources=[flowcamnet,lensless]") == both_failed
    assert run("sources=[lensless]", "base=local") == both_failed
    assert run("sources=[]", "base=local") == both_failed
    assert _sources_of(output_dir) == ["flowcamnet", "lensless"]
    assert sorted(url for url, _ in session.asked) == [ECOTAXA + "164727489", ECOTAXA + "164727490"]


BOTH_ANSWERED = {"requests": 2, "ok": 2} | NO_REQUEST_FAILED
BOTH_NOT_FOUND = {"requests": 2, "ok": 0, "not_found": 2, "other_status": 0, "transport_error": 0}


def test_the_build_command_of_before_reports_on_the_dataset_it_saves(two_sources, monkeypatch):
    """`pz_generate_planktonzilla` saves where `pz_planktonzilla` does: the file beside that dataset is its to bring up to date.

    Left alone, the report of the build it replaced would stay: two requests that failed,
    beside rows that all have their position, and the next splice would carry that over.
    """
    monkeypatch.setattr(gp, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)
    assert two_sources.run("sources=[flowcamnet,lensless]", "clean=none") == {"sources": {"flowcamnet": BOTH_NOT_FOUND}}

    two_sources.session = Session({}, otherwise=Response(200, ECOTAXA_OBJECT))
    after_the_command_of_before = two_sources.run(command=gp, config_name="generate_planktonzilla")

    assert after_the_command_of_before == {"sources": {"flowcamnet": BOTH_ANSWERED}}
    rows = datasets.load_from_disk(str(two_sources.output_dir)).remove_columns("image").to_list()
    the_position_ecotaxa_gave = pytest.approx(ECOTAXA_OBJECT["latitude"], abs=1e-5)  # the column is a 32-bit float
    assert [row["Latitude"] for row in rows if row["dataset"] == "flowcamnet"] == [the_position_ecotaxa_gave] * 2
    assert two_sources.run("sources=[lensless]", "base=local", "clean=none") == {"sources": {"flowcamnet": BOTH_ANSWERED}}


def test_the_re_sync_command_of_before_leaves_the_report_its_replacement_leaves(tmp_path, monkeypatch):
    """`pz_update_planktonzilla` saves the rows of the Hub as the data folder: what their build was answered is not known.

    So it names every source as carried over without counts, as `pz_planktonzilla base=hub
    sources=[]` does, in place of whatever an earlier dataset saved there had left.
    """
    data_dir = tmp_path / "data"
    _report_file(data_dir).write_text(json.dumps({"sources": {"flowcamnet": THREE_NOT_FOUND}}), encoding="utf-8")
    monkeypatch.setattr(up, "load_dataset", lambda *args, **kwargs: _rows("isiisnet", "flowcamnet"))
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_geo_metadata_fetch")
    cfg = hydra.compose(
        config_name="update_planktonzilla", overrides=[f"data_dir={data_dir}", "sync_taxonomy=false", "num_proc=1"]
    )
    GlobalHydra.instance().clear()

    up.main(cfg)

    assert _sources_of(data_dir) == ["isiisnet", "flowcamnet"]
    assert _report_beside(data_dir) == {"sources": {}, WITHOUT_COUNTS: ["isiisnet", "flowcamnet"]}


def test_the_counts_of_a_base_named_through_a_link_come_with_its_rows(run, tmp_path):
    """The report lies beside the folder the dataset was saved in, whatever path the base is given by."""
    saved_at = tmp_path / "saved_at"
    run("sources=[isiisnet,flowcamnet]", output_dir=saved_at, flowcamnet={"not_found": 3})
    (tmp_path / "a_link_to_it").symlink_to(saved_at, target_is_directory=True)

    after = run("sources=[lensless]", f"base={tmp_path / 'a_link_to_it'}")

    assert _sources_of(tmp_path / "planktonzilla") == ["isiisnet", "flowcamnet", "lensless"]
    assert after == {"sources": {"flowcamnet": THREE_NOT_FOUND}}


def test_a_folder_named_like_the_repo_of_the_hub_does_not_lend_its_report_to_the_rows_of_the_hub(run, tmp_path, monkeypatch):
    """`base=hub` reads the dataset of the Hub; a folder of that name where the command runs is another dataset."""
    monkeypatch.chdir(tmp_path)
    of_the_same_name = tmp_path / "an-org" / "a-dataset"
    _rows("isiisnet").save_to_disk(str(of_the_same_name))
    _report_file(of_the_same_name).write_text(json.dumps({"sources": {"isiisnet": FOUR_OK}}), encoding="utf-8")
    monkeypatch.setattr(mk, "load_dataset", lambda repo_id, split: _rows("isiisnet"))

    after = run("sources=[lensless]", "base=hub", "repo_id=an-org/a-dataset")

    assert after == {"sources": {}, WITHOUT_COUNTS: ["isiisnet"]}


def test_a_report_that_cannot_be_replaced_is_taken_away(tmp_path, monkeypatch, caplog):
    """What stayed at that path would be read by the next run as the report of the rows it carries over."""
    output_dir = tmp_path / "planktonzilla"
    of_the_dataset_before = _report_file(output_dir)
    of_the_dataset_before.write_text(json.dumps({"sources": {"flowcamnet": THREE_NOT_FOUND}}), encoding="utf-8")

    def no_room_left(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(type(of_the_dataset_before), "write_text", no_room_left)

    assert mk.report_metadata_fetches({"whoi": _asked(ok=4)}, output_dir) is None

    assert not of_the_dataset_before.exists()
    (warning,) = _warnings(caplog)
    assert f"could not be brought up to date at {of_the_dataset_before}" in warning
    assert "no report is left at that path" in warning
