"""
(c) Inria

The Hub backup, for the three sources whose download is not the base class's.

``test_backup_route.py`` pins the route for a plain ``download_uris`` source. Three
importers obtain a file their own way, and each had to be taught where the backup comes
in WITHOUT losing what its own way was built for:

  * PlanktonSet-1 already had two routes (a pinned public mirror, then NCEI's on-demand
    generator) and a gate on the extracted class tree. The backup goes in front of both
    and is held to the same gate;
  * the Fairdata sources (SYKE ZooScan 2024, DAPlankton) have no URL at all: a package is
    built on request and fetched through a single-use link. The backup holds one such
    package, and that flow becomes what the import falls back to;
  * Global UVP5 fetches a second file, its objects metadata, from
    ``_prepare_imagefolder`` and into a directory that outlives ``cleanup``.

Every importer here is composed from its real config, against a ``FakeHub``'s pins.
"""

import gzip
import hashlib
import logging
import os
from pathlib import Path

import pytest

import planktonzilla.dataset_import.dataset_importer as di
from planktonzilla.dataset_import import source_backup

from .backup_doubles import GATED, UNREACHABLE, FakeHub
from .backup_route_helpers import (
    Probes,
    Publisher,
    Web,
    compose_importer,
    linked_directory,
    targz_bytes,
    tree,
    zip_bytes,
)

pytestmark = pytest.mark.usefixtures("no_metadata_probes")


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    """No test here may behave differently where ``HF_TOKEN`` is set: the importer configs read it."""
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture
def hub(monkeypatch):
    return FakeHub().install(monkeypatch)


@pytest.fixture
def log(caplog):
    """The importer module's log, from INFO up."""
    caplog.set_level(logging.INFO, logger=di.logger.name)
    return caplog


def _said(log, level, containing=""):
    return [
        record.getMessage()
        for record in log.records
        if record.name == di.logger.name and record.levelno == level and containing in record.getMessage()
    ]


def _copy_path(importer, entry, directory=None) -> str:
    """Where the backup copy of ``entry`` lands, spelled as the importer must spell it."""
    return os.path.abspath(Path(directory or importer.backup_dir) / entry.sha256[:16] / entry.path)


def _repo_line(hub) -> str:
    return f"https://huggingface.co/datasets/{hub.repo_id}"


def _pinned(hub, path, data, **pin):
    """The pin of ``path`` in ``hub``, added with ``data`` the first time it is asked for."""
    try:
        return hub.entry(path)
    except KeyError:
        return hub.add(path, data, **pin)


# === PlanktonSet-1: backup, then mirrors, then NCEI =======================================

SEGMENTS = "0127422/2.3/data/0-data/FINAL_Plankton_Segments_12082014"
ACCESSION = targz_bytes({f"{SEGMENTS}/amphipods/0.jpg": b"a", f"{SEGMENTS}/copepods/0.jpg": b"c"})
# What scripts/mirror_planktonset1.py packages: the same tree, other bytes.
MIRRORED = targz_bytes(
    {"FINAL_Plankton_Segments_12082014/amphipods/0.jpg": b"a", "FINAL_Plankton_Segments_12082014/copepods/0.jpg": b"c"}
)
ONE_CLASS_SHORT = targz_bytes({f"{SEGMENTS}/amphipods/0.jpg": b"a"})
MIRROR_URL = "https://mirror.invalid/datasets/org/repo/resolve/0123abc/0127422.2.3.tar.gz"
MIRROR_SHA256 = hashlib.sha256(MIRRORED).hexdigest()
MIRROR = f"dataset_import.archive_mirrors=[{{url:'{MIRROR_URL}',sha256:'{MIRROR_SHA256}',size:{len(MIRRORED)}}}]"
DOWN = di.requests.ConnectionError("503 Service Unavailable")


@pytest.fixture
def accession_shape(monkeypatch):
    """Shrink the accession's expected shape to the fixtures': two classes, one 1-byte image each."""
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_CLASSES", 2)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_FILES", 2)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_BYTES", 2)


def _planktonset1(tmp_path, hub, *overrides, archive=ACCESSION, data_dir=None, **compose):
    """The real planktonset1 config, its NCEI archive pinned in ``hub``; returns ``(importer, pin, NCEI's URL)``."""
    ncei = compose_importer("planktonset1", tmp_path, raw_files_from="origin").download_uris
    entry = _pinned(hub, "planktonset1.0/0127422.2.3.tar.gz", archive, origin=ncei)
    importer = compose_importer(
        "planktonset1",
        tmp_path / "data" if data_dir is None else data_dir,
        *overrides,
        pins=hub.write_pins(tmp_path / "pins"),
        **compose,
    )
    return importer, entry, ncei


def _imagefolder(importer) -> dict:
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)
    importer._prepare_imagefolder()
    return tree(importer.imagefolder_dir)


def test_planktonset1_takes_the_backup_first_and_asks_neither_mirror_nor_ncei(tmp_path, hub, monkeypatch, accession_shape):
    importer, entry, _ = _planktonset1(tmp_path, hub, MIRROR)
    web = Web().install(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert web.requests == [], "the mirror and the generator are what follows the backup, not what precedes it"
    assert publisher.download_calls == []
    assert publisher.extract_calls == [_copy_path(importer, entry)]
    assert importer.manual_download_local_file_names == _copy_path(importer, entry)
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}, "and it passed the class-tree gate"


@pytest.mark.parametrize("failure", [GATED, UNREACHABLE], ids=str)
def test_planktonset1_without_the_backup_runs_the_mirror_and_ncei_chain_as_ever(
    tmp_path, hub, monkeypatch, log, accession_shape, failure
):
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR)
    hub.fail(failure)
    web = Web({MIRROR_URL: MIRRORED, ncei: AssertionError("NCEI must not be asked")}).install(monkeypatch)
    Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert web.requests == [MIRROR_URL]
    mirrored = importer.raw_dir / "mirror" / MIRROR_SHA256[:16] / "0127422.2.3.tar.gz"
    assert importer.manual_download_local_file_names == os.path.abspath(mirrored)
    assert len(_said(log, logging.WARNING, "Taking it from its publisher instead.")) == 1
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}
    assert not importer.backup_dir.exists() or not any(path.is_file() for path in importer.backup_dir.rglob("*"))


def test_planktonset1_reaches_ncei_last_and_does_not_compare_its_archive_with_the_pin(
    tmp_path, hub, monkeypatch, log, accession_shape
):
    """NCEI builds its archive on request: no two downloads are the same bytes, and that is no news."""
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR)
    hub.fail(GATED)
    rebuilt = targz_bytes({f"{SEGMENTS}/copepods/0.jpg": b"c", f"{SEGMENTS}/amphipods/0.jpg": b"a"})
    web = Web({MIRROR_URL: DOWN, ncei: rebuilt}).install(monkeypatch)
    Publisher().install(monkeypatch)
    assert rebuilt != ACCESSION

    importer._download_and_extract()

    assert web.requests[0] == MIRROR_URL and web.requests[-1] == ncei and set(web.requests) == {MIRROR_URL, ncei}
    assert importer.manual_download_local_file_names == os.path.abspath(importer.raw_dir / "0127422.2.3.tar.gz")
    assert _said(log, logging.WARNING, "The publisher now serves") == []
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}


def test_planktonset1_does_not_look_for_an_earlier_ncei_download_to_adopt(tmp_path, hub, monkeypatch, accession_shape):
    """The archive NCEI served to an earlier run is at a path of the importer's own, and is never the pinned bytes."""
    importer, entry, _ = _planktonset1(tmp_path, hub)
    earlier = importer.raw_dir / "0127422.2.3.tar.gz"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(ACCESSION)
    Web().install(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert [call.filename for call in hub.downloads] == [entry.path]
    assert publisher.extract_calls == [_copy_path(importer, entry)]


def test_planktonset1_names_the_backup_among_the_routes_that_failed(tmp_path, hub, monkeypatch):
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR)
    hub.fail(GATED)
    Web({MIRROR_URL: DOWN, ncei: DOWN}).install(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        importer._download_and_extract()

    message = str(failed.value)
    assert ncei in message
    assert "The pinned mirror(s) were tried first and failed too" in message and MIRROR_URL in message
    assert (
        f"The backup ({importer.backup.description}) was tried before any of them and could not serve the archive: " in message
    )
    assert "gated" in message.rsplit("could not serve the archive: ", 1)[1]
    assert message.count("A copy can be obtained by hand from: ftp://ftp-oceans.ncei.noaa.gov") == 1


def test_planktonset1_names_the_backup_when_there_is_no_mirror_to_name(tmp_path, hub, monkeypatch):
    importer, _, ncei = _planktonset1(tmp_path, hub)
    hub.fail(GATED)
    Web({ncei: DOWN}).install(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        importer._download_and_extract()

    assert "The pinned mirror(s) were tried first" not in str(failed.value)
    assert "was tried before any of them and could not serve the archive" in str(failed.value)


def test_planktonset1_under_origin_fails_as_it_always_did(tmp_path, hub, monkeypatch):
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR, raw_files_from="origin")
    Web({MIRROR_URL: DOWN, ncei: DOWN}).install(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        importer._download_and_extract()

    assert "The pinned mirror(s) were tried first and failed too" in str(failed.value)
    assert "backup" not in str(failed.value).split("A copy can be obtained by hand")[0]
    assert hub.calls == []


def test_planktonset1_under_backup_only_stops_at_the_backup(tmp_path, hub, monkeypatch):
    importer, _, _ = _planktonset1(tmp_path, hub, MIRROR, raw_files_from="backup_only")
    hub.fail(GATED)
    web = Web().install(monkeypatch)

    with pytest.raises(RuntimeError, match="raw_files_from=backup_only forbids taking it from its publisher"):
        importer._download_and_extract()

    assert web.requests == []


def test_planktonset1_under_backup_only_refuses_an_archive_the_pins_do_not_hold(tmp_path, hub, monkeypatch):
    hub.add("planktonset1.0/some-other-file.txt", b"not the archive")
    importer = compose_importer(
        "planktonset1", tmp_path / "data", MIRROR, pins=hub.write_pins(tmp_path / "pins"), raw_files_from="backup_only"
    )
    web = Web().install(monkeypatch)

    with pytest.raises(RuntimeError, match="the archive is not in the backup pins") as refused:
        importer._download_and_extract()

    assert "«planktonset1.0»" in str(refused.value)
    assert "Set raw_files_from=backup to" in str(refused.value), "the way out"
    assert "raw_files_from=origin to skip the backup" in str(refused.value)
    assert web.requests == [] and hub.calls == []


def test_planktonset1_says_that_the_pins_do_not_hold_its_archive_and_goes_on_to_the_mirror(
    tmp_path, hub, monkeypatch, log, accession_shape
):
    """What a backup of a hand-made archive leaves in the pins: the source is there, its NCEI download is not."""
    hub.add("planktonset1.0/0127422.2.3.tar.gz", MIRRORED, origin="ftp://ftp.invalid/0127422/2.3/", route="manual")
    importer = compose_importer("planktonset1", tmp_path / "data", MIRROR, pins=hub.write_pins(tmp_path / "pins"))
    web = Web({MIRROR_URL: MIRRORED, importer.download_uris: AssertionError("NCEI must not be asked")}).install(monkeypatch)
    Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert web.requests == [MIRROR_URL] and hub.calls == [], "a copy made by hand is not the file NCEI serves"
    assert _said(log, logging.WARNING) == [], "nothing went wrong: the backup never held NCEI's archive"
    assert _said(log, logging.INFO, "not in the backup pins") == [
        f"«planktonset1.0»: the archive is not in the backup pins ({importer.backup.description}): taking it from a "
        "mirror or NCEI."
    ]
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}


def test_a_backup_copy_the_class_tree_gate_rejects_sends_the_import_on_to_the_other_routes(
    tmp_path, hub, monkeypatch, log, accession_shape
):
    """ "Remove the archive, it is fetched again" cannot help here: a pinned copy comes back byte for byte."""
    importer, entry, ncei = _planktonset1(tmp_path, hub, MIRROR, archive=ONE_CLASS_SHORT)
    web = Web({MIRROR_URL: DOWN, ncei: ACCESSION}).install(monkeypatch)
    Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert web.requests[0] == MIRROR_URL and web.requests[-1] == ncei
    assert importer.manual_download_local_file_names == os.path.abspath(importer.raw_dir / "0127422.2.3.tar.gz")
    [rejected] = _said(log, logging.WARNING, "cannot serve this source")
    assert "«planktonset1.0/0127422.2.3.tar.gz» does not hold the accession's class tree" in rejected
    assert "holds 1 classes / 1 files / 1 bytes" in rejected
    assert "trying the pinned mirror(s) and NCEI instead" in rejected
    assert Path(_copy_path(importer, entry)).is_file(), "the copy matches its pin: it is not the importer's to remove"
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}


def test_under_backup_only_a_rejected_backup_copy_is_an_error_that_names_the_way_out(
    tmp_path, hub, monkeypatch, accession_shape
):
    importer, _, _ = _planktonset1(tmp_path, hub, MIRROR, archive=ONE_CLASS_SHORT, raw_files_from="backup_only")
    web = Web().install(monkeypatch)
    Publisher().install(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        importer._download_and_extract()

    message = str(failed.value)
    assert "does not hold the accession's class tree" in message and "holds 1 classes / 1 files / 1 bytes" in message
    assert "raw_files_from=origin" in message
    assert "would be fetched again byte for byte" in message
    assert "remove it (a downloaded copy is fetched again)" not in message, "the advice that cannot work for a pinned copy"
    assert web.requests == []
    assert not any((importer.raw_dir / "extracted").glob("*/*")), "the extraction was discarded"


def test_an_extraction_cut_short_is_made_again_before_the_backup_copy_is_blamed(
    tmp_path, hub, monkeypatch, log, accession_shape
):
    """``datasets`` reuses any non-empty extraction: a run killed while extracting must not condemn a good archive."""
    importer, _, _ = _planktonset1(tmp_path, hub)
    web = Web().install(monkeypatch)
    Publisher().install(monkeypatch)
    importer._download_and_extract()
    extraction = Path(importer.extracted_dirs)
    (extraction / SEGMENTS / "copepods" / "0.jpg").unlink()
    log.clear()

    again, _, _ = _planktonset1(tmp_path, hub)
    again._download_and_extract()

    assert again.extracted_dirs == str(extraction)
    [extracted_again] = _said(log, logging.WARNING)
    assert "it was removed and the archive is extracted again" in extracted_again
    assert _imagefolder(again) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}
    assert web.requests == [] and len(hub.downloads) == 1


def test_planktonset1_lists_the_backup_alone_and_keeps_the_mirror_as_its_fallback(tmp_path, hub, monkeypatch):
    importer, entry, ncei = _planktonset1(tmp_path, hub, MIRROR)
    probes = Probes().install(monkeypatch)

    assert importer.download_targets() == [("backup", importer.backup.url(entry))], "the mirror is not a target of its own"
    assert importer.backup_fallback_targets(entry) == [("mirror", MIRROR_URL), ("url", ncei)]
    [result] = importer.probe_downloads()

    assert (result.kind, result.ok, result.size, result.warning) == ("backup", True, entry.size, None)
    assert probes.asked == [], "a dead mirror must not block a run that never asks it"


@pytest.mark.parametrize("down", [(), (MIRROR_URL,), ("ncei",), (MIRROR_URL, "ncei")], ids=["none", "mirror", "ncei", "both"])
def test_with_the_backup_out_of_reach_the_mirror_and_ncei_are_judged_as_under_origin(tmp_path, hub, monkeypatch, down):
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR)
    origin = compose_importer("planktonset1", tmp_path / "data", MIRROR, raw_files_from="origin")
    hub.fail(GATED)
    probes = Probes(down={ncei if location == "ncei" else location for location in down}).install(monkeypatch)

    backup, *alternatives = importer.probe_downloads()

    assert (backup.kind, backup.location, backup.ok) == ("backup", _repo_line(hub), True)
    assert backup.warning.startswith("unavailable - ")
    assert alternatives == origin.probe_downloads(), "mirror and NCEI: alternatives, settled exactly as without a backup"
    assert [result.kind for result in alternatives] == ["mirror", "url"]
    assert all(result.ok for result in alternatives) == (len(down) < 2)
    assert probes.asked[:2] == [("mirror", MIRROR_URL), ("url", ncei)]


@pytest.mark.parametrize("down", [(), (MIRROR_URL,), ("ncei",), (MIRROR_URL, "ncei")], ids=["none", "mirror", "ncei", "both"])
def test_a_backup_that_lost_the_archive_is_a_warning_while_another_route_serves_it(tmp_path, hub, monkeypatch, down):
    importer, entry, ncei = _planktonset1(tmp_path, hub, MIRROR)
    origin = compose_importer("planktonset1", tmp_path / "data", MIRROR, raw_files_from="origin")
    hub.remove(entry.path)
    Probes(down={ncei if location == "ncei" else location for location in down}).install(monkeypatch)

    backup, *alternatives = importer.probe_downloads()

    assert alternatives == origin.probe_downloads()
    assert (backup.kind, backup.location) == ("backup", importer.backup.url(entry))
    if len(down) < 2:
        assert backup.ok and backup.size is None
        assert backup.warning == f"unavailable - {backup.detail}; a real run takes this file from its publisher instead"
    else:
        assert not backup.ok and backup.warning is None
        assert not any(result.ok for result in alternatives), "when no route works, every failure stays as it was"


def test_planktonset1_under_backup_only_lists_and_probes_the_backup_alone(tmp_path, hub, monkeypatch):
    importer, entry, _ = _planktonset1(tmp_path, hub, MIRROR, raw_files_from="backup_only")
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    assert importer.download_targets() == [("backup", importer.backup.url(entry))]
    [result] = importer.probe_downloads()

    assert (result.kind, result.location, result.ok) == ("backup", importer.backup.url(entry), False)
    assert probes.asked == []


def test_under_backup_only_the_preflight_of_an_archive_the_pins_do_not_hold_probes_neither_the_mirror_nor_ncei(
    tmp_path, hub, monkeypatch
):
    # The run refuses the archive whatever a mirror answers: a pre-flight that found the mirror reachable would be
    # promising a run that stops before its first download. The mirror is not even listed: it is no route of this run.
    hub.add("planktonset1.0/some-other-file.txt", b"not the archive")
    importer = compose_importer(
        "planktonset1", tmp_path / "data", MIRROR, pins=hub.write_pins(tmp_path / "pins"), raw_files_from="backup_only"
    )
    ncei = compose_importer("planktonset1", tmp_path, raw_files_from="origin").download_uris
    probes = Probes().install(monkeypatch)

    assert importer.download_targets() == [("url", ncei)]
    assert importer.probe_downloads() == [
        di.ProbeResult(
            kind="url",
            location=ncei,
            ok=False,
            detail="not in the backup pins; raw_files_from=backup_only forbids taking it from the publisher",
        )
    ]
    assert probes.asked == [] and hub.calls == []


def test_planktonset1_under_origin_lists_the_mirror_and_ncei_as_it_always_did(tmp_path, hub):
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR, raw_files_from="origin")

    assert importer.download_targets() == [("mirror", MIRROR_URL), ("url", ncei)]


@pytest.mark.parametrize("mode", ["origin", "backup"])
@pytest.mark.parametrize("route", ["mirror", "ncei"])
def test_the_mirror_and_ncei_archives_reach_extract_as_absolute_paths_under_a_relative_data_dir(
    tmp_path, hub, monkeypatch, accession_shape, mode, route
):
    """``extract`` joins a relative path onto ``raw_dir``: the import used to fail there, after the download."""
    monkeypatch.chdir(tmp_path)
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR, data_dir=Path("data/x"), raw_files_from=mode)
    hub.fail(GATED)
    Web({MIRROR_URL: MIRRORED if route == "mirror" else DOWN, ncei: ACCESSION}).install(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    raw_dir = tmp_path / "data" / "x" / "planktonset1datasetimporter_raw_download"
    expected = (
        raw_dir / "mirror" / MIRROR_SHA256[:16] / "0127422.2.3.tar.gz" if route == "mirror" else raw_dir / "0127422.2.3.tar.gz"
    )
    assert not importer.raw_dir.is_absolute()
    assert publisher.extract_calls == [str(expected)]
    assert Path(importer.extracted_dirs).is_relative_to(raw_dir)
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}


@pytest.mark.parametrize("mode", ["origin", "backup"])
@pytest.mark.parametrize("route", ["mirror", "ncei"])
def test_the_mirror_and_ncei_archives_reach_extract_spelled_through_a_linked_data_dir(
    tmp_path, hub, monkeypatch, accession_shape, mode, route
):
    """``os.path.abspath``, never resolved: ``datasets`` keys the extraction on the spelling it is handed."""
    data_dir = linked_directory(tmp_path / "data", tmp_path / "scratch-disk") / "x"
    importer, _, ncei = _planktonset1(tmp_path, hub, MIRROR, data_dir=data_dir, raw_files_from=mode)
    hub.fail(GATED)
    Web({MIRROR_URL: MIRRORED if route == "mirror" else DOWN, ncei: ACCESSION}).install(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    raw_dir = data_dir / "planktonset1datasetimporter_raw_download"
    expected = (
        raw_dir / "mirror" / MIRROR_SHA256[:16] / "0127422.2.3.tar.gz" if route == "mirror" else raw_dir / "0127422.2.3.tar.gz"
    )
    assert publisher.extract_calls == [str(expected)] and expected.resolve() != expected
    assert _imagefolder(importer) == {"amphipods/0.jpg": b"a", "copepods/0.jpg": b"c"}


# === Fairdata: the package, then the Etsin flow ===========================================

FAIRDATA = [("sykezooscan2024", "sykezooscan2024"), ("daplankton", "daplankton")]
PACKAGE = zip_bytes({"dataset/readme.md": b"read me", "dataset/copepod/0.png": b"a copepod"})
REPACKAGED = zip_bytes({"dataset/copepod/0.png": b"a copepod", "dataset/readme.md": b"read me"})
SINGLE_USE = "https://download.invalid/single-use?token=once"


class _Etsin:
    """The Etsin side: the resolver that hands out a single-use link, and the link itself."""

    def __init__(self, monkeypatch, package=PACKAGE):
        self.resolved = []
        self.web = Web({SINGLE_USE: package}).install(monkeypatch)
        monkeypatch.setattr(
            di, "resolve_fairdata_download_url", lambda pid, **kwargs: (self.resolved.append(pid), SINGLE_USE)[1]
        )


def _fairdata(tmp_path, hub, stem, name, *overrides, pinned=PACKAGE, data_dir=None, **compose):
    """The real Fairdata config ``stem``, its package pinned in ``hub``; returns ``(importer, pin)``."""
    pid = compose_importer(stem, tmp_path, raw_files_from="origin").fairdata_pid
    entry = _pinned(hub, f"{name}/{pid}.zip", pinned, origin=f"Fairdata dataset {pid}", route="fairdata")
    importer = compose_importer(
        stem, tmp_path / "data" if data_dir is None else data_dir, *overrides, pins=hub.write_pins(tmp_path / "pins"), **compose
    )
    return importer, entry


@pytest.mark.parametrize(("stem", "name"), FAIRDATA)
def test_a_fairdata_source_lists_its_pinned_package_and_keeps_the_pid_as_its_fallback(tmp_path, hub, stem, name):
    importer, entry = _fairdata(tmp_path, hub, stem, name)
    origin, _ = _fairdata(tmp_path, hub, stem, name, raw_files_from="origin")

    assert importer.download_targets() == [("backup", importer.backup.url(entry))]
    assert importer.backup_fallback_targets(entry) == [("fairdata", importer.fairdata_pid)]
    assert origin.download_targets() == [("fairdata", origin.fairdata_pid)]


@pytest.mark.parametrize(("stem", "name"), FAIRDATA)
def test_the_package_comes_from_the_backup_and_etsin_is_not_asked(tmp_path, hub, monkeypatch, stem, name):
    importer, entry = _fairdata(tmp_path, hub, stem, name)
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    assert etsin.resolved == [] and etsin.web.requests == []
    assert publisher.extract_calls == [_copy_path(importer, entry)]
    assert importer.manual_download_local_file_names == _copy_path(importer, entry)
    assert not (importer.raw_dir / f"{importer.fairdata_pid}.zip").exists(), (
        "pz_backup_sources reads that path as what Fairdata served: a backup copy there would be backed up from itself"
    )
    assert tree(importer.extracted_dirs) == {"dataset/readme.md": b"read me", "dataset/copepod/0.png": b"a copepod"}


@pytest.mark.parametrize("force_download", [False, True])
def test_a_package_an_earlier_run_downloaded_is_used_when_it_is_the_pinned_file(
    tmp_path, hub, monkeypatch, log, force_download
):
    """2.74 GB not downloaded again, and a doubly nested archive not extracted again."""
    importer, entry = _fairdata(tmp_path, hub, "daplankton", "daplankton", f"dataset_import.force_download={force_download}")
    earlier = importer.raw_dir / f"{importer.fairdata_pid}.zip"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(PACKAGE)
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch, extract=False)

    importer._download_and_extract()

    assert hub.calls == [] and etsin.resolved == [] and etsin.web.requests == []
    assert publisher.extract_calls == [os.path.abspath(earlier)]
    [adopted] = _said(log, logging.INFO, "matches the backup pin")
    assert str(earlier) in adopted and f"«{entry.path}»" in adopted
    assert not importer.backup_dir.exists()


def test_a_package_on_disk_that_is_not_the_pinned_file_is_left_alone(tmp_path, hub, monkeypatch):
    importer, entry = _fairdata(tmp_path, hub, "daplankton", "daplankton")
    earlier = importer.raw_dir / f"{importer.fairdata_pid}.zip"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(REPACKAGED)
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch, extract=False)

    importer._download_and_extract()

    assert [call.filename for call in hub.downloads] == [entry.path]
    assert publisher.extract_calls == [_copy_path(importer, entry)]
    assert earlier.read_bytes() == REPACKAGED and etsin.resolved == []


@pytest.mark.parametrize(("stem", "name"), FAIRDATA)
@pytest.mark.parametrize("mode", ["backup", "origin"])
def test_the_etsin_flow_is_the_fallback_and_hands_extract_an_absolute_path(tmp_path, hub, monkeypatch, log, stem, name, mode):
    """Under a relative ``data_dir`` too, and in every mode: ``extract`` joins a relative path onto ``raw_dir``."""
    monkeypatch.chdir(tmp_path)
    importer, _ = _fairdata(tmp_path, hub, stem, name, data_dir=Path("data/x"), raw_files_from=mode)
    hub.fail(GATED)
    etsin = _Etsin(monkeypatch, package=REPACKAGED)
    publisher = Publisher().install(monkeypatch)

    importer._download_and_extract()

    package = tmp_path / "data" / "x" / f"{type(importer).__name__.lower()}_raw_download" / f"{importer.fairdata_pid}.zip"
    assert etsin.resolved == [importer.fairdata_pid] and etsin.web.requests == [SINGLE_USE], "resolved and fetched once"
    assert package.read_bytes() == REPACKAGED
    assert publisher.extract_calls == [str(package)]
    assert type(importer.manual_download_local_file_names) is str
    assert tree(importer.extracted_dirs) == {"dataset/readme.md": b"read me", "dataset/copepod/0.png": b"a copepod"}
    assert len(hub.calls) == (1 if mode == "backup" else 0)
    assert len(_said(log, logging.WARNING, "Taking it from its publisher instead.")) == (1 if mode == "backup" else 0)
    assert _said(log, logging.WARNING, "The publisher now serves") == [], (
        "Fairdata packages on request: other bytes are no news"
    )


@pytest.mark.parametrize(("stem", "name"), FAIRDATA)
def test_a_package_etsin_served_through_a_linked_data_dir_is_used_by_the_next_run_and_not_extracted_again(
    tmp_path, hub, monkeypatch, stem, name
):
    """A run before the backup existed, then one with it: both hand ``extract`` the package as the link spells it."""
    data_dir = linked_directory(tmp_path / "data", tmp_path / "scratch-disk") / "x"
    from_fairdata, _ = _fairdata(tmp_path, hub, stem, name, data_dir=data_dir, raw_files_from="origin")
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch)

    from_fairdata._download_and_extract()
    adopting, _ = _fairdata(tmp_path, hub, stem, name, data_dir=data_dir)
    adopting._download_and_extract()

    package = data_dir / f"{type(adopting).__name__.lower()}_raw_download" / f"{adopting.fairdata_pid}.zip"
    assert publisher.extract_calls == [str(package), str(package)] and package.resolve() != package
    assert etsin.resolved == [adopting.fairdata_pid] and hub.calls == [], "the second run asked nobody"
    assert adopting.extracted_dirs == from_fairdata.extracted_dirs
    assert [path.name for path in Path(adopting.extracted_dirs).parent.iterdir() if path.is_dir()] == [
        Path(adopting.extracted_dirs).name
    ], "extracted once"
    assert tree(adopting.extracted_dirs) == {"dataset/readme.md": b"read me", "dataset/copepod/0.png": b"a copepod"}


def test_under_backup_only_a_fairdata_source_never_reaches_etsin(tmp_path, hub, monkeypatch):
    importer, _ = _fairdata(tmp_path, hub, "sykezooscan2024", "sykezooscan2024", raw_files_from="backup_only")
    hub.fail(GATED)
    etsin = _Etsin(monkeypatch)

    with pytest.raises(RuntimeError, match="raw_files_from=backup_only forbids taking it from its publisher"):
        importer._download_and_extract()

    assert etsin.resolved == [] and etsin.web.requests == []


@pytest.mark.parametrize("mode", ["backup", "backup_only"])
def test_a_fairdata_source_whose_package_is_not_pinned(tmp_path, hub, monkeypatch, log, mode):
    """Another PID's package is no stand-in: under ``backup`` Etsin serves it, under ``backup_only`` nothing does."""
    hub.add("sykezooscan2024/00000000-0000-0000-0000-000000000000.zip", PACKAGE, origin="another dataset", route="fairdata")
    importer = compose_importer(
        "sykezooscan2024", tmp_path / "data", pins=hub.write_pins(tmp_path / "pins"), raw_files_from=mode
    )
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch, extract=False)
    probes = Probes().install(monkeypatch)

    assert importer.download_targets() == [("fairdata", importer.fairdata_pid)]
    [probe] = importer.probe_downloads()
    if mode == "backup":
        importer._download_and_extract()
        assert etsin.resolved == [importer.fairdata_pid]
        assert publisher.extract_calls == [os.path.abspath(importer.raw_dir / f"{importer.fairdata_pid}.zip")]
        assert probe == probes.result("fairdata", importer.fairdata_pid)
        assert _said(log, logging.WARNING) == [], "nothing went wrong: the backup never held this package"
        assert _said(log, logging.INFO, "not in the backup pins") == [
            f"«sykezooscan2024»: the Fairdata package {importer.fairdata_pid}.zip is not in the backup pins "
            f"({importer.backup.description}): taking it from Fairdata."
        ]
    else:
        with pytest.raises(RuntimeError, match="is not in the backup pins") as refused:
            importer._download_and_extract()
        assert f"{importer.fairdata_pid}.zip" in str(refused.value) and "«sykezooscan2024»" in str(refused.value)
        assert "Set raw_files_from=backup to" in str(refused.value), "the way out"
        assert "raw_files_from=origin to skip the backup" in str(refused.value)
        assert etsin.resolved == []
        assert (probe.kind, probe.ok) == ("fairdata", False) and probes.asked == []
        assert _said(log, logging.INFO, "not in the backup pins") == [], "an error, and said once: by the error"
    assert hub.calls == []


@pytest.mark.parametrize("mode", ["backup", "backup_only", "origin"])
def test_a_hand_downloaded_package_shadows_the_backup_and_etsin(tmp_path, hub, monkeypatch, mode):
    manual = tmp_path / "by-hand.zip"
    manual.write_bytes(PACKAGE)
    importer, _ = _fairdata(
        tmp_path,
        hub,
        "sykezooscan2024",
        "sykezooscan2024",
        f"dataset_import.manual_download_local_file_names={manual}",
        raw_files_from=mode,
    )
    etsin = _Etsin(monkeypatch)
    publisher = Publisher().install(monkeypatch, extract=False)

    assert importer.download_targets() == [("file", str(manual))]
    importer._download_and_extract()

    assert publisher.extract_calls == [str(manual)]
    assert hub.calls == [] and etsin.resolved == []


@pytest.mark.parametrize(("stem", "name"), FAIRDATA)
def test_the_preflight_of_a_fairdata_source_follows_the_same_routes(tmp_path, hub, monkeypatch, stem, name):
    importer, entry = _fairdata(tmp_path, hub, stem, name)
    probes = Probes().install(monkeypatch)
    pid = importer.fairdata_pid

    [served] = importer.probe_downloads()
    assert (served.kind, served.location, served.ok, served.size) == ("backup", importer.backup.url(entry), True, entry.size)
    assert probes.asked == []

    hub.remove(entry.path)
    lost, fallback = importer.probe_downloads()
    assert lost.ok and lost.warning == f"unavailable - {lost.detail}; a real run takes this file from its publisher instead"
    assert fallback == probes.result("fairdata", pid)

    probes.down.add(pid)
    lost, fallback = importer.probe_downloads()
    assert not lost.ok and not fallback.ok

    hub.fail(GATED)
    whole, fallback = importer.probe_downloads()
    assert (whole.location, whole.ok) == (_repo_line(hub), True) and whole.warning.startswith("unavailable - ")
    assert fallback == probes.result("fairdata", pid) and not fallback.ok


def test_under_backup_only_the_preflight_of_a_fairdata_source_asks_etsin_nothing(tmp_path, hub, monkeypatch):
    importer, entry = _fairdata(tmp_path, hub, "daplankton", "daplankton", raw_files_from="backup_only")
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    [result] = importer.probe_downloads()

    assert (result.kind, result.location, result.ok) == ("backup", importer.backup.url(entry), False)
    assert probes.asked == []


# === Global UVP5: the objects metadata ====================================================

OBJECTS = zip_bytes({"export/objects.tsv.gz": gzip.compress(b"object_id\ttaxon\n101\tCopepoda\n102\tdetritus\n", mtime=0)})
IMAGES = zip_bytes({"images/sample_a/101.jpg": b"a copepod", "images/sample_a/102.jpg": b"detritus"})
UVP5_IMAGEFOLDER = {"Copepoda/101.jpg": b"a copepod", "detritus/102.jpg": b"detritus"}


def _global_uvp5(tmp_path, hub, data_dir="data", **compose):
    """The real global_uvp5net config, both of its files pinned in ``hub``; returns ``(importer, archive pin, objects pin)``."""
    archive_url = compose_importer("global_uvp5net", tmp_path, raw_files_from="origin").download_uris
    archive = _pinned(hub, "global_uvp5/121258.zip", IMAGES, origin=archive_url)
    objects = _pinned(hub, "global_uvp5/120871.zip", OBJECTS, origin=di.GlobalUVP5NetDatasetImporter.OBJECTS_URL)
    importer = compose_importer(
        "global_uvp5net", tmp_path / data_dir, "dataset_import.num_proc=1", pins=hub.write_pins(tmp_path / "pins"), **compose
    )
    return importer, archive, objects


def _import(importer) -> dict:
    importer._download_and_extract()
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)
    importer._prepare_imagefolder()
    return tree(importer.imagefolder_dir)


def test_global_uvp5_lists_both_of_its_files_by_the_route_it_takes(tmp_path, hub):
    importer, archive, objects = _global_uvp5(tmp_path, hub)
    origin, _, _ = _global_uvp5(tmp_path, hub, raw_files_from="origin")

    assert importer.target_for(importer.OBJECTS_URL) == ("backup", importer.backup.url(objects))
    assert importer.download_targets() == [("backup", importer.backup.url(archive)), ("backup", importer.backup.url(objects))]
    assert origin.download_targets() == [("url", origin.download_uris), ("url", origin.OBJECTS_URL)]


def test_the_objects_metadata_comes_from_the_backup_into_the_directory_that_outlives_cleanup(tmp_path, hub, monkeypatch):
    importer, archive, objects = _global_uvp5(tmp_path, hub)
    publisher = Publisher().install(monkeypatch)
    aux_backup = tmp_path / "data" / "global_uvp5_aux" / "backup"

    assert _import(importer) == UVP5_IMAGEFOLDER

    assert publisher.download_calls == []
    assert [call.filename for call in hub.downloads] == [archive.path, objects.path]
    assert Path(_copy_path(importer, objects, aux_backup)).read_bytes() == OBJECTS
    assert not Path(_copy_path(importer, objects)).exists(), "not under raw_dir, which cleanup removes"
    assert Path(_copy_path(importer, archive)).is_file()

    again, _, _ = _global_uvp5(tmp_path, hub)
    assert _import(again) == UVP5_IMAGEFOLDER
    assert len(hub.downloads) == 2, "both copies were found on disk again"


def test_without_the_backup_the_objects_metadata_is_downloaded_as_ever_and_adopted_afterwards(tmp_path, hub, monkeypatch, log):
    importer, archive, objects = _global_uvp5(tmp_path, hub)
    hub.fail(GATED)
    publisher = Publisher({archive.origin: IMAGES, objects.origin: OBJECTS}).install(monkeypatch)
    aux = tmp_path / "data" / "global_uvp5_aux"

    assert _import(importer) == UVP5_IMAGEFOLDER

    assert publisher.download_calls == [archive.origin, objects.origin], "each a bare URL, as without a backup"
    assert publisher.blob(aux, objects.origin).read_bytes() == OBJECTS, "into the aux directory's own download cache"
    assert len(hub.calls) == 1

    hub.recover()
    source_backup.forget_outages()
    log.clear()
    again, _, _ = _global_uvp5(tmp_path, hub)
    assert _import(again) == UVP5_IMAGEFOLDER
    assert len(hub.calls) == 1 and len(publisher.download_calls) == 2, "both publisher downloads match their pins"
    assert len(_said(log, logging.INFO, "matches the backup pin")) == 2
    assert not (aux / "backup").exists() or not any(path.is_file() for path in (aux / "backup").rglob("*"))


def test_under_origin_global_uvp5_downloads_both_files_from_seanoe(tmp_path, hub, monkeypatch):
    importer, archive, objects = _global_uvp5(tmp_path, hub, raw_files_from="origin")
    publisher = Publisher({archive.origin: IMAGES, objects.origin: OBJECTS}).install(monkeypatch)

    assert _import(importer) == UVP5_IMAGEFOLDER

    assert publisher.download_calls == [archive.origin, objects.origin]
    assert hub.calls == []


def test_under_backup_only_global_uvp5_stops_when_the_backup_cannot_serve_the_objects_metadata(tmp_path, hub, monkeypatch):
    importer, _, objects = _global_uvp5(tmp_path, hub, raw_files_from="backup_only")
    hub.remove(objects.path)
    publisher = Publisher().install(monkeypatch)
    importer._download_and_extract()
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(RuntimeError, match="raw_files_from=backup_only forbids") as failed:
        importer._prepare_imagefolder()

    assert f"«{objects.path}»" in str(failed.value)
    assert publisher.download_calls == []
