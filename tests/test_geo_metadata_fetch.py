"""
(c) Inria

Network-free tests for the metadata of a build as a whole (paper, Section 2.1): a small source
goes through its importer's extraction and the real ``RedefineDataset.redefine``, and the
report counts what the metadata services answered. What each extractor makes of each answer is
tested beside the extractors (``test_metadata_*.py``).

A request that fails stops the build (``MetadataError``) and is counted, so no row is written
without values its source records.

The report is saved beside the dataset it reports on, and most runs build only a part of one:
they splice a source into a base, drop one, or re-sync the taxonomy of what is there. The last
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
import pickle
import shutil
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

from planktonzilla.dataset_import import metadata
from planktonzilla.dataset_import.dataset_importer import (
    JEDISystemsOceansCPICSDatasetImporter,
    WHOIPlanktonDatasetImporter,
    ZooScanNetDatasetImporter,
)
from planktonzilla.dataset_import.metadata import MetadataError
from planktonzilla.dataset_import.metadata_sources import live
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.planktonzilla_dataset import update_planktonzilla as up

from . import test_metadata_ecotaxa as ecotaxa_fakes
from . import test_metadata_live as live_fakes

ECOTAXA = "https://ecotaxa.obs-vlfr.fr/api/object/"
NO_REQUEST_FAILED = {"not_found": 0, "other_status": 0, "transport_error": 0}

TAXONOMY_HEADER = (
    "Dataset,Raw_Labels,Kingdom,Phylum,Class,Order,Family,Genus,Species,"
    "proposed_label,plankton,root_class,qualifier,wikidata_ID,ecotaxa_ID,aphia_ID,NCBI_ID,BOLD_ID"
)


class Response:
    """What ``requests`` hands back, cut down to what the report reads."""

    def __init__(self, status_code=200):
        self.status_code = status_code


class Session:
    """A session that answers each URL from a table, raises the exception it finds there, and keeps what it was asked."""

    def __init__(self, answers, otherwise=None):
        self.answers = answers
        self.otherwise = otherwise
        self.asked = []

    def get(self, url, **kwargs):
        self.asked.append((url, kwargs))
        answer = self.answers.get(url, self.otherwise)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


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
    fresh, used = (gp.RedefineDataset(csv_taxonomies_path=str(taxonomy)) for _ in range(2))
    for outcome in ("ok", "not_found", "transport_error"):
        used.fetch_report.record(outcome, ECOTAXA + "1")

    in_a_worker = pickle.loads(pickle.dumps(used))

    assert in_a_worker.fetch_report.requests == 0 and used.fetch_report.requests == 3
    assert Hasher.hash(used) == Hasher.hash(fresh)


# --------------------------------------------------------------------------- a source, rebuilt
class _LiveSession(live_fakes._Session):
    """The fake of ``test_metadata_live``, as the session an extraction opens for itself."""

    def __init__(self, routes):
        super().__init__(routes)
        self.headers = {}

    def mount(self, *args):
        pass


@pytest.fixture()
def rebuild(tmp_path, monkeypatch):
    """Extract and ``redefine`` a small source, its metadata services played by a fake session."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(gp, "num_proc", 1)

    def _rebuild(importer_class, source, files, session):
        monkeypatch.setattr(metadata.requests, "Session", lambda: session)
        importer = importer_class(
            data_dir=tmp_path, hf_dataset_name="x", push_to_hub=False, show_progress=False, max_download_retries=1
        )
        suffix = files[0].rsplit(".", 1)[-1]
        for file in files:
            path = importer.imagefolder_dir / file
            path.parent.mkdir(parents=True, exist_ok=True)
            PILImage.new("RGB", (8, 8), (70, 110, 150)).save(path)
        labels = sorted({file.split("/")[0] for file in files})
        taxonomy = tmp_path / f"{source}.csv"
        taxonomy.write_text(
            "\n".join([TAXONOMY_HEADER, *(f"{source},{label},,,,,,,,{label},False,detritus,,,,,," for label in labels)]) + "\n"
        )

        importer.ensure_metadata()
        redefiner = gp.RedefineDataset(csv_taxonomies_path=str(taxonomy))
        images = {"train": str(importer.imagefolder_dir / f"*/*.{suffix}")}
        loaded = datasets.load_dataset("imagefolder", data_files=images, cache_dir=str(tmp_path / "cache"))
        ds = redefiner.redefine(hf_dataset=loaded, dataset_name=source, num_proc=1, importer=importer)
        assert set(ds.column_names) == set(constants.CONSOLIDATED_COLUMNS)
        rows = ds.remove_columns("image").to_list()
        return importer, {row["original_path"].rsplit("/", 1)[-1]: row for row in rows}

    return _rebuild


def _numbers(row):
    """The five numeric metadata columns of a row."""
    columns = ("Latitude", "Longitude", "Depth_min", "Depth_max", "water_temperature")
    return tuple(row[column] for column in columns)


def test_an_ecotaxa_source_against_a_service_that_knows_nothing_stops_the_build_and_counts(tmp_path, monkeypatch):
    """It is never written as a source without metadata: the failure is raised, counted and leaves no table."""
    fake = ecotaxa_fakes.FakeEcoTaxa()
    fake.get = lambda url, **kwargs: ecotaxa_fakes.Response(404)
    source = ecotaxa_fakes.importer(ZooScanNetDatasetImporter, tmp_path, monkeypatch, fake, ["a/87.png"])

    with pytest.raises(MetadataError, match="HTTP 404"):
        source.ensure_metadata()

    assert source.fetch_report.as_dict() == {"requests": 1, "ok": 0, "not_found": 1, "other_status": 0, "transport_error": 0}
    assert not source.metadata_table_path.exists()


def test_an_ecotaxa_source_gets_the_values_of_the_objects_the_service_knows_and_keeps_every_id(rebuild):
    """The row of each image holds its own object's record; ObjID is the file name, known or not."""
    fake = ecotaxa_fakes.FakeEcoTaxa(
        objects={1040: [ecotaxa_fakes.obj(104000000001, latitude=-9.5, longitude=-92.25, depth_max=5.5)]},
        migrated={"87": 104000000001},
    )

    _, rows = rebuild(ZooScanNetDatasetImporter, "zooscan", ["Copepoda/87.png", "detritus/88.png"], fake)

    assert _numbers(rows["87.png"]) == (-9.5, -92.25, 0.0, 5.5, None)
    assert (rows["87.png"]["ObjID"], rows["87.png"]["timestamp"]) == ("87", "2019-05-02T10:15:30")
    assert _numbers(rows["88.png"]) == (None,) * 5
    assert (rows["88.png"]["ObjID"], rows["88.png"]["timestamp"]) == ("88", None)
    assert rows["88.png"][constants.CUSTOM_METADATA_COL] == constants.EMPTY_CUSTOM_METADATA


def test_a_whoi_source_asks_once_per_bin_and_gives_every_image_of_a_bin_the_same_values(rebuild):
    """A bin holds hundreds of images: asking per image would be millions of requests, and per bin they must all agree."""
    first = live_fakes._BIN
    files = [f"Ciliate_mix/{first}_00001.png", f"detritus/{first}_00002.png"]
    session = _LiveSession(live_fakes._whoi_routes())

    importer, rows = rebuild(WHOIPlanktonDatasetImporter, "whoi", files, session)

    assert sorted(session.seen) == sorted(live_fakes._whoi_routes())
    for name in (f"{first}_00001.png", f"{first}_00002.png"):
        assert _numbers(rows[name]) == pytest.approx((41.325, -70.5667, 0.0, 0.0, 18.21))
        custom = json.loads(rows[name][constants.CUSTOM_METADATA_COL])
        assert custom["instrument_temperature"] == 19.05 and "timestamp_timezone" not in custom
        assert custom["instrument_humidity"] == 14.76
        assert rows[name]["ObjID"] == first
        # The export's sample time, with the offset it states.
        assert rows[name]["timestamp"].startswith("2006-10-07T")
    assert importer.fetch_report.as_dict() == {"requests": 3, "ok": 3} | NO_REQUEST_FAILED


def test_jedi_rows_keep_the_recorded_time_and_offset_and_not_the_japan_clock_of_the_file_name(rebuild):
    """``file_name_timestamps`` is false for JEDI: the name's time would replace the recorded one on the same day."""
    session = _LiveSession(
        {
            live.JEDI_CSV_URL: live_fakes._zip("oceans_cpis_validated.csv", live_fakes._JEDI_CSV),
            live.JEDI_CONDTEMP_URL: live_fakes._condtemp_zip(),
        }
    )
    files = ["LClass_a/20141001_131452.622.0.png", "LClass_b/20141001_230000.000.0.png"]

    _, rows = rebuild(JEDISystemsOceansCPICSDatasetImporter, "jedioceans", files, session)

    row = rows["20141001_131452.622.0.png"]
    assert row["timestamp"] == "2014-10-01T13:14:52.622000+09:00"
    assert _numbers(row) == pytest.approx((34.682718, 139.444779, 20.0, 20.0, 23.203))
    assert row["ObjID"] is None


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
    """The wiring of `pz_planktonzilla`: from the importer of each rebuilt source to the file beside the output."""
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_geo_metadata_fetch")
    output_dir = tmp_path / "out" / "planktonzilla"
    overrides = ["sources=[isiisnet,flowcamnet]", f"data_dir={tmp_path / 'data'}", f"output_dir={output_dir}"]
    cfg = hydra.compose(config_name="planktonzilla", overrides=overrides)
    GlobalHydra.instance().clear()

    def rebuilt_source(entry, *, importer, **kwargs):
        if entry["name"] == "flowcamnet":
            for _ in range(3):
                importer.fetch_report.record("not_found", ECOTAXA + "1")
        return datasets.Dataset.from_dict({"dataset": [entry["name"]]})

    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        gp.hydra.utils,
        "instantiate",
        lambda *args, **kwargs: MagicMock(ensure_sidecars=lambda: {}, fetch_report=gp.FetchReport()),
    )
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
    columns = (*constants.LICENSE_COLS, constants.CUSTOM_METADATA_COL, constants.VALIDATION_COL)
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
    monkeypatch.setattr(
        gp.hydra.utils,
        "instantiate",
        lambda *args, **kwargs: MagicMock(ensure_sidecars=lambda: {}, fetch_report=gp.FetchReport()),
    )
    monkeypatch.setattr(mk, "assert_consolidated_schema", lambda ds, **kwargs: None)
    monkeypatch.setattr(mk, "log_lookup_coverage", lambda *args, **kwargs: None)
    monkeypatch.setattr(mk, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)
    requests_of = {}

    def rebuilt_source(entry, *, importer, **kwargs):
        for outcome, times in requests_of.get(entry["name"], {}).items():
            for _ in range(times):
                importer.fetch_report.record(outcome, ECOTAXA + "1")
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

    Nothing of a command is played but EcoTaxa, ``two_sources.session``, which knows one of the
    two flowcamnet images until a test says otherwise: import, redefinition, splice and re-sync are the
    command's own. The dataset goes to ``<data_dir>/planktonzilla-17M``, where every one of the commands saves it by default.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(gp, "num_proc", 1)

    class Built:
        names = ("flowcamnet", "lensless")
        session = ecotaxa_fakes.FakeEcoTaxa(objects={3097: [ecotaxa_fakes.obj(1)]}, migrated={"164727489": 1})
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
    monkeypatch.setattr(metadata.requests, "Session", lambda: built.session)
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


def _all_answered(requests):
    return {"requests": requests, "ok": requests} | NO_REQUEST_FAILED


def test_the_counts_of_a_real_build_are_still_there_after_the_splice_and_the_re_sync_that_follow(two_sources):
    """The whole command, nothing played but EcoTaxa: import, redefinition, splice and re-sync are its own.

    The two later runs carry flowcamnet's rows over and ask EcoTaxa nothing, so the requests
    of the build are all that was ever asked for those rows, and the file is where a reader of
    the dataset finds how they ended.
    """
    session, output_dir = two_sources.session, two_sources.output_dir

    def run(*overrides):
        return two_sources.run("clean=none", *overrides)

    first = run("sources=[flowcamnet,lensless]")
    asked = list(session.urls)
    assert asked and first == {"sources": {"flowcamnet": _all_answered(len(asked))}}
    assert run("sources=[lensless]", "base=local") == first
    assert run("sources=[]", "base=local") == first
    assert _sources_of(output_dir) == ["flowcamnet", "lensless"]
    assert session.urls == asked


BOTH_NOT_FOUND = {"requests": 2, "ok": 0, "not_found": 2, "other_status": 0, "transport_error": 0}


def test_the_build_command_of_before_reports_on_the_dataset_it_saves(two_sources, monkeypatch):
    """`pz_generate_planktonzilla` saves where `pz_planktonzilla` does: the file beside that dataset is its to bring up to date.

    Left alone, the report of the build it replaced would stay: two requests that failed,
    beside rows that all have their position, and the next splice would carry that over.
    """
    monkeypatch.setattr(gp, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)
    two_sources.run("sources=[flowcamnet,lensless]", "clean=none")
    _report_file(two_sources.output_dir).write_text(json.dumps({"sources": {"flowcamnet": BOTH_NOT_FOUND}}), encoding="utf-8")
    # Without its table and its cached answers, the source asks EcoTaxa again.
    data_dir = two_sources.output_dir.parent
    shutil.rmtree(data_dir / "metadata")
    shutil.rmtree(data_dir / "metadata_sources", ignore_errors=True)
    known = {"164727489": 1, "164727490": 2}
    two_sources.session = ecotaxa_fakes.FakeEcoTaxa(
        objects={3097: [ecotaxa_fakes.obj(objid, latitude=43.5) for objid in known.values()]}, migrated=known
    )

    after_the_command_of_before = two_sources.run(command=gp, config_name="generate_planktonzilla")

    answered = _all_answered(len(two_sources.session.urls))
    assert after_the_command_of_before == {"sources": {"flowcamnet": answered}}
    rows = datasets.load_from_disk(str(two_sources.output_dir)).remove_columns("image").to_list()
    assert [row["Latitude"] for row in rows if row["dataset"] == "flowcamnet"] == [43.5] * 2
    assert two_sources.run("sources=[lensless]", "base=local", "clean=none") == {"sources": {"flowcamnet": answered}}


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
