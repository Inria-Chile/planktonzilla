"""
(c) Inria

An importer takes its raw files from the Hub backup: the route itself.

Every source's files are copied, unmodified, to one gated Hub dataset repo and pinned by
size and sha256 (``planktonzilla/dataset_import/source_backup.py`` is the code that talks
to that repo, and ``test_source_backup.py`` pins it). This file pins what a
``DatasetImporter`` makes of it, under each value of ``raw_files_from``:

  * ``backup``: the pinned copy; a file the backup cannot serve comes from its publisher,
    after a warning that says why;
  * ``backup_only``: the pinned copy or an error, and no request reaches a publisher;
  * ``origin``: the publisher only. The rest of the suite is the regression suite for
    that mode: the helpers that compose a real config there select it.

What is pinned is mostly WHO is asked and in what shape, because both are easy to get
subtly wrong and neither shows in a result: a file fetched from the publisher although
the backup holds it, nine warnings where one says everything, a list of paths in another
order, an archive extracted twice because its path was spelled differently.

The Hub is ``backup_doubles.FakeHub``; the publishers' side is ``backup_route_helpers``.
No test reaches the network, and none depends on the environment's ``HF_TOKEN``.
The importers of single sources (PlanktonSet-1, Fairdata, Global UVP5) are in
``test_backup_route_sources.py``.
"""

import errno
import hashlib
import logging
import os
import traceback
from pathlib import Path

import pytest
from huggingface_hub import constants as hub_constants

import planktonzilla.dataset_import.dataset_importer as di
from planktonzilla.dataset_import import source_backup
from planktonzilla.dataset_import.frepj_importer import FREPJDatasetImporter
from planktonzilla.dataset_import.tara_pacific_importer import TaraPacificDatasetImporter
from planktonzilla.planktonzilla_dataset import backup_sources

from .backup_doubles import GATED, METADATA, MISSING, OFFLINE, UNREACHABLE, FakeClock, FakeHub, http, local_fault
from .backup_route_helpers import (
    FAKE_TOKEN,
    Probes,
    Publisher,
    compose_importer,
    linked_directory,
    pin_urls,
    registry,
    tree,
    zip_bytes,
)

pytestmark = pytest.mark.usefixtures("no_metadata_probes")

REGISTRY = registry()

ARCHIVE = zip_bytes({"copepod/0.jpg": b"a copepod", "diatom/0.jpg": b"a diatom"})
OTHER_ARCHIVE = zip_bytes({"copepod/0.jpg": b"another copepod"})


class PlainImporter(di.DatasetImporter):
    """The base class with nothing of a source's own: every method under test is inherited."""

    def _prepare_imagefolder(self):
        raise AssertionError("no test here prepares an imagefolder")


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
    """The importer's own messages at exactly ``level``, optionally only those containing a text."""
    return [
        record.getMessage()
        for record in log.records
        if record.name == di.logger.name and record.levelno == level and containing in record.getMessage()
    ]


def _importer(tmp_path, hub, uris, *, source="tiny", cls=PlainImporter, data_dir=None, **fields):
    """An importer of ``uris`` whose backup is ``hub``: its pins are written out and read back, as in a run."""
    pins = hub.write_pins(tmp_path / "pins")
    return cls(
        data_dir=tmp_path / "data" if data_dir is None else data_dir,
        download_uris=uris,
        backup_source=source,
        backup_pins=str(pins),
        show_progress=False,
        **fields,
    )


def _copy_path(importer, entry, directory=None) -> str:
    """Where the backup copy of ``entry`` lands, spelled as the importer must spell it."""
    return os.path.abspath(Path(directory or importer.backup_dir) / entry.sha256[:16] / entry.path)


# --- Construction ------------------------------------------------------------------------


def test_raw_files_from_is_validated(tmp_path):
    with pytest.raises(ValueError, match="raw_files_from must be one of backup, backup_only, origin; got 'mirror'"):
        PlainImporter(data_dir=tmp_path, raw_files_from="mirror")


def test_an_importer_without_a_backup_source_has_no_backup(tmp_path):
    """Every importer built directly, as the tests and scripts written before the backup build theirs."""
    importer = PlainImporter(data_dir=tmp_path, download_uris="https://publisher.example/a.zip")

    assert importer.raw_files_from == "backup"
    assert importer.backup is None
    assert importer.download_targets() == [("url", "https://publisher.example/a.zip")]


def test_origin_never_reads_the_pins_file(tmp_path):
    """A build from the publishers must not be stopped by a pins file it has no use for."""
    absent = str(tmp_path / "no-such-pins.json")

    importer = PlainImporter(data_dir=tmp_path, backup_source="tiny", backup_pins=absent, raw_files_from="origin")
    assert importer.backup is None

    for mode in ("backup", "backup_only"):
        with pytest.raises(FileNotFoundError):
            PlainImporter(data_dir=tmp_path, backup_source="tiny", backup_pins=absent, raw_files_from=mode)


def test_backup_only_without_a_backup_source_is_refused(tmp_path):
    with pytest.raises(ValueError, match="nothing to take from the backup") as refused:
        PlainImporter(data_dir=tmp_path, raw_files_from="backup_only")

    assert "PlainImporter" in str(refused.value)
    assert "raw_files_from=origin" in str(refused.value)


@pytest.mark.parametrize("mode", ["backup", "backup_only"])
def test_an_unknown_backup_source_is_refused_with_the_known_ones(tmp_path, hub, mode):
    hub.add("tiny/a.zip", ARCHIVE)
    hub.add("other/b.zip", ARCHIVE)

    with pytest.raises(ValueError, match="no source named «whoi-plankton»") as refused:
        _importer(tmp_path, hub, "https://publisher.example/a.zip", source="whoi-plankton", raw_files_from=mode)

    assert "tiny, other" in str(refused.value)


def test_the_backup_is_the_slice_of_the_pins_named_by_backup_source(tmp_path, hub):
    entry = hub.add("tiny/a.zip", ARCHIVE)
    hub.add("other/b.zip", OTHER_ARCHIVE)

    importer = _importer(tmp_path, hub, entry.origin)

    assert isinstance(importer.backup, source_backup.SourceBackup)
    assert (importer.backup.repo_id, importer.backup.revision, importer.backup.source) == (hub.repo_id, hub.revision, "tiny")
    assert importer.backup.entries == (entry,)
    assert importer.backup_dir == importer.raw_dir / "backup"
    assert importer.backup_entry_for(entry.origin) == entry
    assert importer.backup_entry_for("https://publisher.example/other/b.zip") is None, "another source's file"
    assert hub.calls == [], "building an importer asks the Hub nothing"


def test_the_token_is_in_no_repr(tmp_path, hub):
    """pytest prints the repr of an importer for a failed assertion on one of its bound methods."""
    entry = hub.add("tiny/a.zip", ARCHIVE)
    importer = _importer(tmp_path, hub, entry.origin, hf_token=FAKE_TOKEN)

    assert importer.hf_token == FAKE_TOKEN
    assert FAKE_TOKEN not in repr(importer)
    assert FAKE_TOKEN not in repr(importer.download_targets)
    assert "hf_token" not in repr(importer)


def test_the_importers_token_is_the_one_the_hub_is_asked_with(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/a.zip", ARCHIVE)
    Publisher().install(monkeypatch, extract=False)
    Probes().install(monkeypatch)

    with_token = _importer(tmp_path, hub, entry.origin, hf_token=FAKE_TOKEN)
    with_token._download_and_extract()
    with_token.probe_downloads()
    assert [call.token for call in hub.calls] == [FAKE_TOKEN, FAKE_TOKEN]

    hub.calls.clear()
    without = _importer(tmp_path, hub, entry.origin, data_dir=tmp_path / "elsewhere", hf_token="")
    without._download_and_extract()
    without.probe_downloads()
    assert [call.token for call in hub.calls] == [None, None], "'' is no token: the client is left to find one"


# The importer's token as a secret mounted from a file hands it over: with the newline the file ends in.
DIRTY_TOKEN = FAKE_TOKEN + "\n"


def test_a_token_that_came_with_a_line_end_is_asked_with_as_the_same_token_without_it(tmp_path, hub, monkeypatch):
    """The client cleans the ``HF_TOKEN`` it reads by itself, and sends the one it is handed as it came."""
    entry = hub.add("tiny/a.zip", ARCHIVE)
    Publisher().install(monkeypatch, extract=False)
    Probes().install(monkeypatch)
    importer = _importer(tmp_path, hub, entry.origin)
    # Set as the build sets it: on the importer it has composed, where nothing of the importer's looks at it.
    importer.hf_token = DIRTY_TOKEN

    importer._download_and_extract()
    importer.probe_downloads()

    assert [call.token for call in hub.calls] == [FAKE_TOKEN, FAKE_TOKEN]


@pytest.mark.parametrize("mode", ["backup", "backup_only"])
def test_a_token_the_http_layer_refuses_to_send_is_printed_nowhere(tmp_path, hub, monkeypatch, caplog, mode):
    """Its error quotes the whole ``Authorization`` header. No log line, probe result or traceback may."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(lambda: http.LocalProtocolError(f"Illegal header value {('Bearer ' + DIRTY_TOKEN).encode()!r}"))
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)
    Probes().install(monkeypatch)
    caplog.set_level(logging.DEBUG)
    importer = _importer(tmp_path, hub, entry.origin, raw_files_from=mode, hf_token=DIRTY_TOKEN)

    results = importer.probe_downloads()
    source_backup.forget_outages()
    if mode == "backup_only":
        with pytest.raises(RuntimeError) as failed:
            importer._download_and_extract()
        printed = "".join(traceback.format_exception(failed.value))
    else:
        importer._download_and_extract()
        printed = "\n".join(_said(caplog, logging.WARNING))
        assert publisher.download_calls == [entry.origin]

    remedy = "the token in use cannot be sent as an HTTP header: check HF_TOKEN, or hf_token, for stray characters"
    assert remedy in printed and remedy in repr(results)
    said = "\n".join([printed, repr(results), *(record.getMessage() for record in caplog.records)])
    assert FAKE_TOKEN not in said and "Bearer" not in said and "Illegal header" not in said, said
    assert len(hub.calls) == 2, "the pre-flight and the run asked once each: asking again builds the same header"


def test_cached_blobs_moved_next_to_the_importer_and_kept_its_old_name():
    assert backup_sources.cached_blobs is di.cached_blobs


# --- The real configs --------------------------------------------------------------------


def test_the_registry_is_the_twenty_one_sources():
    assert len(REGISTRY) == 21
    assert len({name for name, _ in REGISTRY}) == 21


@pytest.mark.parametrize(("name", "stem"), REGISTRY, ids=[name for name, _ in REGISTRY])
def test_every_registry_config_names_its_backup_and_every_publisher_url_is_pinned(name, stem, tmp_path):
    """The config's ``backup_source`` is the REGISTRY name, and the packaged pins cover what the importer downloads.

    A URL the pins do not hold is not an error at run time: the importer downloads it
    from the publisher, silently, for ever. So the gap has to be caught here.
    """
    importer = compose_importer(stem, tmp_path)

    assert importer.raw_files_from == "backup"
    assert importer.backup_source == name
    assert importer.backup.source == name
    assert importer.backup.entries, "a source with nothing in the backup"

    urls = di._as_uri_list(importer.download_uris)
    if isinstance(importer, di.GlobalUVP5NetDatasetImporter):
        urls.append(importer.OBJECTS_URL)
    for url in urls:
        entry = importer.backup.for_origin(url)
        assert entry is not None, f"{url} has no pinned copy"
        assert entry.route == "download"
        assert importer.target_for(url) == ("backup", importer.backup.url(entry))

    # FREPJ's md5-pinned tables are publisher URLs as well, outside ``download_uris``: its sidecars.
    tables = [table["url"] for table in importer.SIDECAR_MANIFEST] if isinstance(importer, FREPJDatasetImporter) else []
    for url in tables:
        entry = importer.backup.for_origin(url)
        assert entry is not None, f"{url} has no pinned copy"
        assert entry.route == "sidecar"
        assert importer.target_for(url) == ("backup", importer.backup.url(entry))

    # WHOI's metadata files: two tables at publisher URLs, and every bin's .hdr in one archive.
    metadata = []
    if isinstance(importer, di.WHOIPlanktonDatasetImporter):
        tables += list(importer.metadata_urls)
        metadata = [importer.backup_target(importer.backup.named("mvco_headers.tar"))]

    if urls:
        expected = [importer.target_for(url) for url in [*urls, *tables]] + metadata
        assert [target for target in importer.download_targets() if target[0] == "backup"] == expected

    # True of all twenty-one, whatever a source's files are (archives, tables, a package, manifests, shards):
    # each is a copy in the backup or ships with this repository, and none is left to a publisher.
    assert {kind for kind, _ in importer.download_targets()} <= {"backup", "bundled"}
    # And the converse: a pinned copy of a publisher's URL that the importer does not list is the pin of a
    # file the build no longer asks for, or of a URL the importer has since changed.
    held = [importer.backup_target(entry) for entry in importer.backup.entries if entry.route in source_backup.URL_ROUTES]
    assert set(held) <= set(importer.download_targets())

    if isinstance(importer, di.FairdataPackagedDatasetImporter):
        [package] = importer.backup.for_route("fairdata")
        assert package.name == f"{importer.fairdata_pid}.zip"
        assert importer.download_targets() == [("backup", importer.backup.url(package))]

    if isinstance(importer, di.LenslessDatasetImporter):
        [bundled] = importer.backup.for_route("bundled")
        [(kind, location)] = importer.download_targets()
        assert kind == "bundled"
        assert hashlib.sha256(Path(location).read_bytes()).hexdigest() == bundled.sha256
        assert Path(location).stat().st_size == bundled.size


@pytest.mark.parametrize(("name", "stem"), REGISTRY, ids=[name for name, _ in REGISTRY])
def test_under_origin_a_registry_config_has_no_backup_and_names_no_backup_target(name, stem, tmp_path):
    importer = compose_importer(stem, tmp_path, raw_files_from="origin")

    assert importer.backup_source == name
    assert importer.backup is None
    assert "backup" not in {kind for kind, _ in importer.download_targets()}
    for url in di._as_uri_list(importer.download_uris):
        assert importer.backup_entry_for(url) is None
        assert importer.target_for(url) == ("url", url)


class _OwnSidecars(PlainImporter):
    """A source with no archive whose inputs are sidecars it fetches itself, as Tara Pacific's are."""

    SIDECARS = (("url", "https://publisher.example/api/objects"), ("bundled", "/package/classes.tsv"))

    def sidecar_targets(self):
        return list(self.SIDECARS)


@pytest.mark.parametrize("mode", ["backup", "backup_only", "origin"])
def test_the_sidecars_a_subclass_lists_are_its_own_to_route(mode, tmp_path, hub):
    """The base class lists a subclass's sidecar targets as they are declared, whatever route is in use.

    Only the subclass knows where its ``ensure_sidecars`` takes a file from, so a sidecar
    is never rewritten into a backup target on its behalf, even when the pins hold a copy
    of that very URL: the subclass says so itself, with ``target_for`` (FREPJ's tables) or
    ``backup_target`` (the Tara Pacific manifests).
    """
    (_, url), _ = _OwnSidecars.SIDECARS
    hub.add("tiny/objects.tsv", b"objid\n1\n", origin=url, route="sidecar")
    importer = _importer(tmp_path, hub, None, cls=_OwnSidecars, raw_files_from=mode)

    assert (importer.backup is None) == (mode == "origin")
    assert importer.download_targets() == list(_OwnSidecars.SIDECARS)


@pytest.mark.parametrize("stem", [stem for _, stem in REGISTRY if stem.startswith("tara_pacific")])
def test_tara_pacific_lists_what_it_takes_from_the_backup_and_ecotaxa_only_under_origin(stem, tmp_path):
    """No archive and no ``download_uris``: every target is the importer's own (``test_tara_pacific_backup.py``)."""
    with_backup = compose_importer(stem, tmp_path)
    without = compose_importer(stem, tmp_path, raw_files_from="origin")

    assert isinstance(with_backup, TaraPacificDatasetImporter)
    assert not di._as_uri_list(with_backup.download_uris)
    assert {kind for kind, _ in with_backup.download_targets()} == {"backup", "bundled"}
    assert {kind for kind, _ in without.download_targets()} == {"url", "bundled"}
    # The class map ships with the package on either route, and is the last target of both.
    assert with_backup.download_targets()[-1] == without.download_targets()[-1]
    assert with_backup.download_targets()[-1][0] == "bundled"


def test_frepj_takes_its_archive_and_its_tables_from_the_backup_and_the_crosswalk_from_the_package(tmp_path):
    with_backup = compose_importer("frepj", tmp_path)
    without = compose_importer("frepj", tmp_path, raw_files_from="origin")

    [archive] = di._as_uri_list(with_backup.download_uris)
    assert with_backup.download_targets()[0] == with_backup.target_for(archive)
    assert with_backup.download_targets()[0][0] == "backup"
    assert without.download_targets()[0] == ("url", archive)
    # The sidecars follow the archive, each listed by the route ``ensure_sidecars`` takes for it.
    assert with_backup.download_targets()[1:] == with_backup.sidecar_targets()
    assert without.download_targets()[1:] == without.sidecar_targets()
    assert [kind for kind, _ in with_backup.sidecar_targets()] == ["backup"] * 3 + ["bundled"]
    assert [kind for kind, _ in without.sidecar_targets()] == ["url"] * 3 + ["bundled"]
    assert with_backup.sidecar_targets()[-1] == without.sidecar_targets()[-1]


# --- The download: the backup serves -----------------------------------------------------


def test_a_pinned_archive_comes_from_the_backup_and_the_publisher_is_never_asked(tmp_path, hub, monkeypatch, log):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    publisher = Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin)

    importer._download_and_extract()

    copy = _copy_path(importer, entry)
    assert publisher.download_calls == []
    assert publisher.extract_calls == [copy]
    assert type(publisher.extract_calls[0]) is str, "a bare URL gives a bare path: extract() mirrors what it is given"
    assert os.path.isabs(copy) and Path(copy).read_bytes() == ARCHIVE
    assert importer.extracted_dirs == copy
    assert [(call.filename, call.revision, call.outcome) for call in hub.downloads] == [(entry.path, hub.revision, "written")]
    # The importer was built with show_progress=False, and its fetch is told so: else the client draws a bar of its
    # own for every transfer from the Hub, in every cluster log.
    assert [call.tqdm_class is not None for call in hub.downloads] == [True]
    assert _said(log, logging.WARNING) == []


def test_a_list_of_urls_stays_a_list_in_the_same_order(tmp_path, hub, monkeypatch):
    urls = [f"https://publisher.example/release/{year}.zip" for year in (2006, 2007, 2008)]
    entries = pin_urls(hub, "tiny", {url: zip_bytes({f"{index}.jpg": b"x"}) for index, url in enumerate(urls)})
    publisher = Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, urls)

    importer._download_and_extract()

    assert publisher.download_calls == []
    assert publisher.extract_calls == [[_copy_path(importer, entry) for entry in entries]]
    assert type(importer.extracted_dirs) is list
    assert [call.filename for call in hub.downloads] == [entry.path for entry in entries]


def test_the_archive_the_backup_served_is_extracted_for_real(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    Publisher().install(monkeypatch)
    importer = _importer(tmp_path, hub, entry.origin)

    importer._download_and_extract()

    assert tree(importer.extracted_dirs) == {"copepod/0.jpg": b"a copepod", "diatom/0.jpg": b"a diatom"}


@pytest.mark.parametrize("route", ["backup", "publisher, after a refusal", "origin"])
def test_a_source_builds_the_same_imagefolder_whichever_route_served_its_archive(tmp_path, hub, monkeypatch, route):
    """The real medplanktonset config, from the archive to the class folders."""
    url = compose_importer("medplanktonset", tmp_path, raw_files_from="origin").download_uris
    archive = zip_bytes(
        {
            "IFCB_images/Akashiwo_sanguinea/1.png": b"one",
            "IFCB_images/Centric_diatoms/2.png": b"two",
            "IFCB_images/readme.txt": b"not an image",
        }
    )
    hub.add("medplanktonset/IFCB_images.zip", archive, origin=url)
    if route != "backup":
        hub.fail(GATED)
    publisher = Publisher({url: archive}).install(monkeypatch)
    importer = compose_importer(
        "medplanktonset",
        tmp_path / "data",
        pins=hub.write_pins(tmp_path / "pins"),
        raw_files_from="origin" if route == "origin" else "backup",
    )

    importer._download_and_extract()
    importer.imagefolder_dir.mkdir(parents=True)
    importer._prepare_imagefolder()

    assert tree(importer.imagefolder_dir) == {"Akashiwo_sanguinea/1.png": b"one", "Centric_diatoms/2.png": b"two"}
    asked = {"backup": (1, []), "publisher, after a refusal": (1, [url]), "origin": (0, [url])}
    assert (len(hub.calls), publisher.download_calls) == asked[route]


def test_a_copy_on_disk_is_reused_without_asking_the_hub(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    publisher = Publisher().install(monkeypatch, extract=False)
    _importer(tmp_path, hub, entry.origin)._download_and_extract()
    hub.calls.clear()

    again = _importer(tmp_path, hub, entry.origin)
    again._download_and_extract()

    assert hub.calls == []
    assert publisher.download_calls == []
    assert publisher.extract_calls == [_copy_path(again, entry)] * 2, "the same spelling on both runs"


def test_force_download_does_not_fetch_a_verified_copy_again_and_says_so_once(tmp_path, hub, monkeypatch, log):
    urls = ["https://publisher.example/a.zip", "https://publisher.example/b.zip"]
    pin_urls(hub, "tiny", {urls[0]: ARCHIVE, urls[1]: OTHER_ARCHIVE})
    publisher = Publisher().install(monkeypatch, extract=False)
    _importer(tmp_path, hub, urls)._download_and_extract()
    hub.calls.clear()
    log.clear()

    forced = _importer(tmp_path, hub, urls, force_download=True)
    forced._download_and_extract()

    assert hub.calls == [], "a copy that matches its pin is the file a new download would give"
    assert publisher.download_calls == []
    [explained] = _said(log, logging.INFO, "force_download is set")
    assert "«tiny»" in explained and "raw_files_from=origin" in explained and "update_pins=true" in explained

    log.clear()
    _importer(tmp_path, hub, urls)._download_and_extract()
    assert _said(log, logging.INFO, "force_download is set") == [], "nothing to explain without the flag"


def test_superseded_copies_are_pruned_before_the_first_fetch(tmp_path, hub, monkeypatch):
    """New pins put a file in a new directory, and nothing would look at the old one again."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin)
    superseded = importer.backup_dir / ("0" * 16) / "tiny" / "archive.zip"
    superseded.parent.mkdir(parents=True)
    superseded.write_bytes(b"what the previous pins named")
    unrelated = importer.backup_dir / "notes"
    unrelated.mkdir()

    importer._download_and_extract()

    assert not superseded.parent.parent.exists()
    assert unrelated.is_dir(), "only directories named like a copy's are the importer's to remove"
    assert Path(_copy_path(importer, entry)).is_file()


# --- The download: the backup cannot serve -----------------------------------------------


def test_one_file_the_backup_lacks_goes_to_the_publisher_alone_in_one_call(tmp_path, hub, monkeypatch, log):
    urls = [f"https://publisher.example/release/{year}.zip" for year in (2006, 2007, 2008)]
    files = {url: zip_bytes({f"{index}.jpg": b"x"}) for index, url in enumerate(urls)}
    entries = pin_urls(hub, "tiny", files)
    hub.remove(entries[1].path)
    publisher = Publisher(files).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, urls)

    importer._download_and_extract()

    assert publisher.download_calls == [[urls[1]]], "exactly the file the backup could not serve, in one call"
    [paths] = publisher.extract_calls
    assert paths == [
        _copy_path(importer, entries[0]),
        os.path.abspath(publisher.blob(importer.raw_dir, urls[1])),
        _copy_path(importer, entries[2]),
    ], "the original order, whichever route served each"
    [warning] = _said(log, logging.WARNING)
    assert entries[1].path in warning and "Taking it from its publisher instead." in warning
    assert "raw_files_from=origin" not in warning, "skipping the backup is the remedy for a refusal, not for one lost file"
    assert len(hub.downloads) == 3, "a missing file says nothing about the next one"


def test_a_refused_repo_costs_one_request_and_one_warning_for_whois_nine_files(tmp_path, hub, monkeypatch, log):
    """The normal state of anyone outside the project: the repo is gated and they were not let in."""
    urls = di._as_uri_list(compose_importer("whoi-plankton", tmp_path, raw_files_from="origin").download_uris)
    files = {url: zip_bytes({f"{index}/0.png": b"x"}) for index, url in enumerate(urls)}
    pin_urls(hub, "whoi", files)
    hub.fail(GATED)
    publisher = Publisher(files).install(monkeypatch, extract=False)
    importer = compose_importer("whoi-plankton", tmp_path, pins=hub.write_pins(tmp_path / "pins"))
    assert len(urls) == 9 and importer.backup is not None

    importer._download_and_extract()

    assert len(hub.calls) == 1, "the first refusal answers for the other eight files"
    [call] = publisher.download_calls
    assert type(call) is list and call == urls, "the one call an import from the publisher has always made"
    assert publisher.extract_calls == [[os.path.abspath(publisher.blob(importer.raw_dir, url)) for url in urls]]

    [warning] = _said(log, logging.WARNING)
    assert "Taking it from its publisher instead." in warning
    assert warning.endswith("Set raw_files_from=origin to skip the backup.")
    remembered = _said(log, logging.INFO, "Taking it from its publisher instead.")
    assert len(remembered) == 8
    assert all("The Hub was not asked again" in line for line in remembered)


def test_an_outage_is_trusted_for_a_while_and_then_asked_about_again(tmp_path, hub, monkeypatch, log):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(GATED)
    clock = FakeClock().install(monkeypatch)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)

    def run(name):
        log.clear()
        _importer(tmp_path, hub, entry.origin, data_dir=tmp_path / name)._download_and_extract()
        return len(_said(log, logging.WARNING)), len(_said(log, logging.INFO, "The Hub was not asked again"))

    assert run("first") == (1, 0)
    assert len(hub.calls) == 1
    clock.advance(source_backup.ACCESS_COOL_DOWN - 1)
    assert run("second") == (0, 1), "another importer of the same build, a moment later"
    assert len(hub.calls) == 1
    clock.advance(1)
    assert run("third") == (1, 0)
    assert len(hub.calls) == 2, "the importer keeps no memory of its own: once the record expires the Hub is asked"

    hub.recover()
    clock.advance(source_backup.ACCESS_COOL_DOWN)
    fourth = _importer(tmp_path, hub, entry.origin, data_dir=tmp_path / "fourth")
    fourth._download_and_extract()
    assert publisher.extract_calls[-1] == _copy_path(fourth, entry), "access was granted meanwhile"
    assert len(publisher.download_calls) == 3


@pytest.mark.parametrize("failure", [GATED, MISSING, UNREACHABLE], ids=str)
def test_backup_only_fails_with_the_source_the_file_the_reason_and_the_remedy(tmp_path, hub, monkeypatch, failure):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(failure)
    publisher = Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin, raw_files_from="backup_only")

    with pytest.raises(RuntimeError) as failed:
        importer._download_and_extract()

    message = str(failed.value)
    cause = failed.value.__cause__
    assert isinstance(cause, source_backup.BackupUnavailableError)
    assert message.startswith("«tiny»: ")
    assert "«tiny/archive.zip»" in message
    assert cause.reason in message
    assert "raw_files_from=backup_only forbids taking it from its publisher" in message
    assert "raw_files_from=backup to let the publisher serve" in message and "raw_files_from=origin" in message
    assert publisher.download_calls == [] and publisher.extract_calls == []


def test_a_url_with_no_pinned_copy_comes_from_the_publisher(tmp_path, hub, monkeypatch, log):
    pinned = hub.add("tiny/archive.zip", ARCHIVE)
    unpinned = "https://publisher.example/tiny/added-later.zip"
    publisher = Publisher({unpinned: OTHER_ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, [pinned.origin, unpinned])

    importer._download_and_extract()

    assert publisher.download_calls == [[unpinned]]
    assert publisher.extract_calls == [
        [_copy_path(importer, pinned), os.path.abspath(publisher.blob(importer.raw_dir, unpinned))]
    ]
    assert _said(log, logging.WARNING) == [], "nothing went wrong: the backup never held this file"
    # Said all the same, so that a build believed to read the backup leaves a trace of the file it did not.
    assert _said(log, logging.INFO, "not in the backup pins") == [
        f"«tiny»: {unpinned} is not in the backup pins ({importer.backup.description}): taking it from the publisher."
    ]

    alone = _importer(tmp_path, hub, unpinned, data_dir=tmp_path / "alone")
    alone._download_and_extract()
    assert publisher.download_calls[-1] == unpinned, "a bare URL reaches the publisher as a bare URL"


def test_several_urls_with_no_pinned_copy_are_named_in_one_line(tmp_path, hub, monkeypatch, log):
    pinned = hub.add("tiny/archive.zip", ARCHIVE)
    first, second = "https://publisher.example/tiny/2024.zip", "https://publisher.example/tiny/2025.zip"
    publisher = Publisher({first: OTHER_ARCHIVE, second: OTHER_ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, [first, pinned.origin, second])

    importer._download_and_extract()

    assert publisher.download_calls == [[first, second]]
    assert _said(log, logging.INFO, "not in the backup pins") == [
        f"«tiny»: {first}, {second} are not in the backup pins ({importer.backup.description}): taking them from the publisher."
    ]
    # Each of the two downloads goes back to its own slot, around the copy from the backup: the blob of each is
    # named after its URL, so two paths swapped on their way back would reach extract() in the other's place.
    assert publisher.extract_calls == [
        [
            os.path.abspath(publisher.blob(importer.raw_dir, first)),
            _copy_path(importer, pinned),
            os.path.abspath(publisher.blob(importer.raw_dir, second)),
        ]
    ]


def test_backup_only_refuses_a_url_with_no_pinned_copy_before_anything_is_fetched(tmp_path, hub, monkeypatch):
    pinned = hub.add("tiny/archive.zip", ARCHIVE)
    unpinned = "https://publisher.example/tiny/added-later.zip"
    publisher = Publisher({unpinned: OTHER_ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, [pinned.origin, unpinned], raw_files_from="backup_only")

    with pytest.raises(RuntimeError, match="not in the backup pins") as refused:
        importer._download_and_extract()

    assert unpinned in str(refused.value) and pinned.origin not in str(refused.value)
    # The way out, both of them: "raw_files_from=backup" alone is also the start of the words "raw_files_from=backup_only".
    assert "«tiny»" in str(refused.value) and "Set raw_files_from=backup to" in str(refused.value)
    assert "raw_files_from=origin to skip the backup" in str(refused.value)
    assert hub.calls == [], "not even the file the backup holds: the import cannot finish"
    assert publisher.download_calls == []


@pytest.mark.parametrize("mode", ["backup", "backup_only", "origin"])
def test_a_hand_downloaded_archive_shadows_the_backup(tmp_path, hub, monkeypatch, mode):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    manual = tmp_path / "by-hand.zip"
    manual.write_bytes(OTHER_ARCHIVE)
    publisher = Publisher().install(monkeypatch, extract=False)
    importer = _importer(
        tmp_path, hub, entry.origin, raw_files_from=mode, manual_download_local_file_names=str(manual), force_download=True
    )

    assert importer.download_targets() == [("file", str(manual))]
    importer._download_and_extract()

    assert hub.calls == [] and publisher.download_calls == []
    assert publisher.extract_calls == [str(manual)]
    assert not importer.backup_dir.exists()


@pytest.mark.parametrize(
    ("fault", "raised"),
    [(local_fault(errno.ENOSPC), OSError), (TypeError("unsupported operand"), TypeError)],
    ids=["a full disk", "a programming error"],
)
def test_a_local_fault_or_a_bug_is_not_a_reason_to_ask_the_publisher(tmp_path, hub, monkeypatch, log, fault, raised):
    """The publisher's copy would not fit on that disk either, and a bug must not turn into a silent fallback."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(fault)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin)

    with pytest.raises(raised) as propagated:
        importer._download_and_extract()

    assert propagated.value is fault
    assert publisher.download_calls == [] and publisher.extract_calls == []
    assert _said(log, logging.WARNING, "Taking it from its publisher") == []
    assert source_backup.remembered_outage(importer.backup) is None


def test_what_the_publisher_serves_instead_is_compared_with_the_pin(tmp_path, hub, monkeypatch, log):
    """The publisher is entitled to a new version; the user is entitled to hear of it."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(GATED)
    publisher = Publisher({entry.origin: OTHER_ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin)

    importer._download_and_extract()

    assert publisher.extract_calls == [os.path.abspath(publisher.blob(importer.raw_dir, entry.origin))]
    refusal, difference = _said(log, logging.WARNING)
    assert "Taking it from its publisher instead." in refusal
    assert "The publisher now serves a file that is not the one the backup holds as «tiny/archive.zip»" in difference
    assert f"the pin says {entry.size}" in difference
    assert "The import goes on with the publisher's file" in difference


def test_a_publisher_file_that_is_the_pinned_one_raises_no_alarm(tmp_path, hub, monkeypatch, log):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(GATED)
    Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)

    _importer(tmp_path, hub, entry.origin)._download_and_extract()

    assert len(_said(log, logging.WARNING)) == 1
    assert _said(log, logging.WARNING, "The publisher now serves") == []


# --- The download: a file an earlier run took from the publisher -------------------------


@pytest.mark.parametrize("force_download", [False, True])
def test_a_publisher_download_already_on_disk_is_used_when_it_is_the_pinned_file(
    tmp_path, hub, monkeypatch, log, force_download
):
    """A machine that downloaded 100 GB before the backup was the default fetches none of it again."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin, force_download=force_download)
    blob = publisher.leave_download(importer.raw_dir, entry.origin)

    importer._download_and_extract()

    assert hub.calls == [] and publisher.download_calls == []
    assert publisher.extract_calls == [os.path.abspath(blob)], "the spelling the download returned when it fetched it"
    [adopted] = _said(log, logging.INFO, "matches the backup pin")
    assert "«tiny/archive.zip»" in adopted and str(blob) in adopted
    assert not importer.backup_dir.exists()


def test_a_publisher_download_that_is_not_the_pinned_file_is_left_alone(tmp_path, hub, monkeypatch, log):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    publisher = Publisher({entry.origin: OTHER_ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin)
    blob = publisher.leave_download(importer.raw_dir, entry.origin)

    importer._download_and_extract()

    assert [call.filename for call in hub.downloads] == [entry.path], "the backup is asked next"
    assert publisher.download_calls == []
    assert publisher.extract_calls == [_copy_path(importer, entry)]
    assert blob.read_bytes() == OTHER_ARCHIVE, "the publisher's cache is not ours to repair"
    assert _said(log, logging.INFO, "matches the backup pin") == []


# --- The path handed to extract() --------------------------------------------------------


def test_a_relative_data_dir_fetches_reuses_and_extracts_into_one_place(tmp_path, hub, monkeypatch):
    """``datasets`` joins a relative archive path onto its own base directory, and keys an extraction on the path.

    So a relative path is looked for in the wrong place, and two spellings of one path
    extract the archive twice. Both runs below hand over the same absolute path.
    """
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    publisher = Publisher().install(monkeypatch)
    monkeypatch.chdir(tmp_path)

    first = _importer(tmp_path, hub, entry.origin, data_dir=Path("data/x"))
    first._download_and_extract()
    second = _importer(tmp_path, hub, entry.origin, data_dir=Path("data/x"))
    second._download_and_extract()

    copy = str(tmp_path / "data" / "x" / "plainimporter_raw_download" / "backup" / entry.sha256[:16] / entry.path)
    assert publisher.extract_calls == [copy, copy]
    assert not first.raw_dir.is_absolute(), "the importer does not make data_dir absolute; the path it hands on is"
    assert first.extracted_dirs == second.extracted_dirs
    assert Path(second.extracted_dirs).is_relative_to(tmp_path / "data" / "x" / "plainimporter_raw_download")
    assert tree(second.extracted_dirs) == {"copepod/0.jpg": b"a copepod", "diatom/0.jpg": b"a diatom"}
    assert len(hub.downloads) == 1
    assert not (tmp_path / "data" / "x" / "plainimporter_raw_download" / "data").exists(), "nothing was joined twice"


def test_a_publisher_blob_adopted_under_a_relative_data_dir_extracts_where_its_download_did(tmp_path, hub, monkeypatch):
    """The extraction an import made before the backup existed is found again, not made a second time."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(GATED)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch)
    monkeypatch.chdir(tmp_path)

    from_publisher = _importer(tmp_path, hub, entry.origin, data_dir=Path("data/x"))
    from_publisher._download_and_extract()
    hub.recover()
    source_backup.forget_outages()
    adopting = _importer(tmp_path, hub, entry.origin, data_dir=Path("data/x"))
    adopting._download_and_extract()

    assert len(publisher.download_calls) == 1 and len(hub.calls) == 1
    assert (
        publisher.extract_calls[0]
        == publisher.extract_calls[1]
        == str(publisher.blob(tmp_path / "data/x/plainimporter_raw_download", entry.origin))
    )
    assert adopting.extracted_dirs == from_publisher.extracted_dirs


def test_a_publisher_blob_adopted_through_a_linked_data_dir_is_spelled_as_its_download_was(tmp_path, hub, monkeypatch):
    """Through the link, not where it leads: the other spelling is another key, and a second extraction beside the first."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    hub.fail(GATED)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch)
    data_dir = linked_directory(tmp_path / "data", tmp_path / "scratch-disk") / "x"

    from_publisher = _importer(tmp_path, hub, entry.origin, data_dir=data_dir)
    from_publisher._download_and_extract()
    hub.recover()
    source_backup.forget_outages()
    adopting = _importer(tmp_path, hub, entry.origin, data_dir=data_dir)
    adopting._download_and_extract()

    blob = str(publisher.blob(data_dir / "plainimporter_raw_download", entry.origin))
    assert publisher.extract_calls == [blob, blob] and blob.startswith(str(tmp_path / "data"))
    assert len(publisher.download_calls) == 1 and len(hub.calls) == 1, "adopted: neither the publisher nor the Hub asked"
    assert adopting.extracted_dirs == from_publisher.extracted_dirs
    assert [path.name for path in Path(adopting.extracted_dirs).parent.iterdir() if path.is_dir()] == [
        Path(adopting.extracted_dirs).name
    ], "extracted once"
    assert tree(adopting.extracted_dirs) == {"copepod/0.jpg": b"a copepod", "diatom/0.jpg": b"a diatom"}


# --- fetch_from_backup, for a subclass's own files ---------------------------------------


def test_fetch_from_backup_puts_a_file_where_it_is_told_and_returns_none_when_the_publisher_must_serve(tmp_path, hub, log):
    entry = hub.add("tiny/manifest.tsv", b"object_id\ttaxon\n", route="ecotaxa-manifest", origin="EcoTaxa project 1")
    importer = _importer(tmp_path, hub, None)
    elsewhere = tmp_path / "kept" / "manifests"

    path = importer.fetch_from_backup(entry, directory=elsewhere)

    assert str(path) == _copy_path(importer, entry, elsewhere)
    assert Path(path).read_bytes() == b"object_id\ttaxon\n"
    assert not importer.backup_dir.exists()

    hub.remove(entry.path)
    Path(path).unlink()
    assert importer.fetch_from_backup(entry, directory=elsewhere) is None
    [warning] = _said(log, logging.WARNING)
    assert "«tiny/manifest.tsv»" in warning


def test_a_patient_fetch_waits_out_an_unreachable_hub_and_then_gives_up(tmp_path, hub, monkeypatch, log, backup_waits):
    """For a file whose fallback is ruinous: a shard of 300,000 vignettes, each one request to a vault."""
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(UNREACHABLE)
    clock = FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=3)
    waited = []
    importer.backup_wait = lambda seconds: (waited.append(seconds), clock.advance(seconds))

    assert importer.fetch_from_backup(entry, patient=True) is None

    assert waited == [source_backup.UNREACHABLE_COOL_DOWN] * 2, "three tries in all, a whole cool-down between them"
    assert len(hub.downloads) == 3, "each wait outlasts the record of the outage, so each try reaches the Hub"
    waiting = _said(log, logging.WARNING, "before asking again")
    assert len(waiting) == 2 and "(attempt 2 of 3)" in waiting[0] and "(attempt 3 of 3)" in waiting[1]
    # Whoever would rather not wait is told the way out, in the line that announces the wait.
    assert all(line.endswith("Set raw_files_from=origin to skip the backup instead of waiting.") for line in waiting)
    assert len(_said(log, logging.WARNING, "Taking it from its publisher instead.")) == 1
    assert backup_waits == [], "the importer's wait is its own; nothing else slept"


def test_a_patient_fetch_gets_the_file_once_the_hub_is_back(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(UNREACHABLE, times=1)
    clock = FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=3)
    waited = []
    importer.backup_wait = lambda seconds: (waited.append(seconds), clock.advance(seconds))

    path = importer.fetch_from_backup(entry, patient=True)

    assert Path(path).read_bytes() == b"a shard"
    assert waited == [source_backup.UNREACHABLE_COOL_DOWN]


@pytest.mark.parametrize(
    ("failure", "patient"), [(GATED, True), (MISSING, True), (OFFLINE, True), (UNREACHABLE, False)], ids=str
)
def test_nothing_is_waited_for_after_a_refusal_or_without_patience(tmp_path, hub, monkeypatch, failure, patient):
    """A refusal and a missing file are answers; and an archive's fallback is one download, not worth minutes.

    Offline mode is no answer of the Hub, which was asked nothing, but a setting of this
    very process: the client read it when it was imported, and no wait here can end it.
    """
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(failure)
    FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=3)
    importer.backup_wait = lambda seconds: pytest.fail("waited")

    assert importer.fetch_from_backup(entry, patient=patient) is None
    assert len(hub.downloads) == 1


def test_offline_mode_is_not_waited_for_when_the_answer_comes_from_memory_either(tmp_path, hub, monkeypatch, log):
    """The file before met it (or the pre-flight did): five shards must not cost twenty waits for a setting."""
    first = hub.add("tiny/shard-1.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    second = hub.add("tiny/shard-2.tar", b"another shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(OFFLINE)
    FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=3)
    importer.backup_wait = lambda seconds: pytest.fail("waited")

    assert importer.fetch_from_backup(first, patient=True) is None
    assert importer.fetch_from_backup(second, patient=True) is None

    assert len(hub.calls) == 1, "the second shard was answered from the memory of the first"
    [warning] = _said(log, logging.WARNING)
    assert "offline mode" in warning and "unset HF_HUB_OFFLINE" in warning and "before asking again" not in warning
    [remembered] = _said(log, logging.INFO, "Taking it from its publisher instead.")
    assert "«tiny/shard-2.tar»" in remembered and "The Hub was not asked again" in remembered


def test_a_patient_fetch_under_backup_only_fails_at_once_in_offline_mode(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(OFFLINE)
    FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=3, raw_files_from="backup_only")
    importer.backup_wait = lambda seconds: pytest.fail("waited")

    with pytest.raises(RuntimeError, match="unset HF_HUB_OFFLINE") as failed:
        importer.fetch_from_backup(entry, patient=True)

    assert "raw_files_from=backup_only forbids" in str(failed.value)
    assert failed.value.__cause__.lasting is True
    assert len(hub.downloads) == 1


def test_a_patient_fetch_under_backup_only_fails_after_its_tries(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    hub.fail(UNREACHABLE)
    clock = FakeClock().install(monkeypatch)
    importer = _importer(tmp_path, hub, None, max_download_retries=2, raw_files_from="backup_only")
    importer.backup_wait = clock.advance

    with pytest.raises(RuntimeError, match="raw_files_from=backup_only forbids"):
        importer.fetch_from_backup(entry, patient=True)

    assert len(hub.downloads) == 2


def test_max_download_retries_may_be_none(tmp_path, hub):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    importer = _importer(tmp_path, hub, entry.origin, max_download_retries=None)

    assert Path(importer.fetch_from_backup(entry)).read_bytes() == ARCHIVE


# --- The pre-flight: targets -------------------------------------------------------------


def test_a_pinned_url_is_one_backup_target_and_an_unpinned_one_stays_a_url(tmp_path, hub):
    pinned = hub.add("tiny/archive.zip", ARCHIVE)
    unpinned = "https://publisher.example/tiny/added-later.zip"

    importer = _importer(tmp_path, hub, [pinned.origin, unpinned])

    # Built by the client, which follows HF_ENDPOINT.
    location = f"{hub_constants.ENDPOINT}/datasets/{hub.repo_id}/resolve/{hub.revision}/tiny/archive.zip"
    assert importer.backup_target(pinned) == ("backup", location)
    assert importer.target_for(pinned.origin) == ("backup", location)
    assert importer.target_for(unpinned) == ("url", unpinned)
    assert importer.download_targets() == [("backup", location), ("url", unpinned)], "the route a run takes, listed once"
    assert importer.backup_fallback_targets(pinned) == [("url", pinned.origin)]
    assert importer.backup_fallback_note(pinned) is None


@pytest.mark.parametrize(
    "fields",
    [{"source": "tiny", "raw_files_from": "origin"}, {"source": None}],
    ids=["origin", "no backup_source"],
)
def test_without_a_backup_in_use_targets_probes_and_download_are_the_publishers(tmp_path, hub, monkeypatch, fields):
    """The pins hold the file; this importer was told not to look, or was never told where."""
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    probes = Probes().install(monkeypatch)
    publisher = Publisher({entry.origin: ARCHIVE}).install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, entry.origin, **fields)

    assert importer.backup is None
    assert importer.download_targets() == [("url", entry.origin)]
    assert importer.probe_downloads() == [probes.result("url", entry.origin)]
    importer._download_and_extract()

    assert publisher.download_calls == [entry.origin]
    assert hub.calls == []
    assert not importer.backup_dir.exists()


# --- The pre-flight: probes --------------------------------------------------------------


def test_a_backup_target_is_asked_about_on_the_hub_and_reported_with_its_pinned_size(tmp_path, hub, monkeypatch):
    entry = hub.add("tiny/archive.zip", ARCHIVE)
    probes = Probes().install(monkeypatch)
    importer = _importer(tmp_path, hub, entry.origin)

    [result] = importer.probe_downloads(timeout=7)

    assert (result.kind, result.location, result.ok, result.size, result.warning) == (
        "backup",
        importer.backup.url(entry),
        True,
        entry.size,
        None,
    )
    assert "sha256 confirmed by the Hub" in result.detail
    assert [call.function for call in hub.calls] == [METADATA], "one metadata request, and nothing is downloaded"
    assert [call.timeout for call in hub.calls] == [7], "the pre-flight's timeout is the Hub's too"
    assert probes.asked == [], "the publisher is not asked about a file the run does not take from it"
    assert not importer.raw_dir.exists(), "a pre-flight leaves nothing on disk"


def _whoi(tmp_path, hub, **compose):
    """The real whoi config, its nine archives pinned in ``hub``; returns ``(importer, urls)``."""
    urls = di._as_uri_list(compose_importer("whoi-plankton", tmp_path, raw_files_from="origin").download_uris)
    pin_urls(hub, "whoi", {url: zip_bytes({f"{index}/0.png": b"x"}) for index, url in enumerate(urls)})
    return compose_importer("whoi-plankton", tmp_path, pins=hub.write_pins(tmp_path / "pins"), **compose), urls


def test_an_unreachable_backup_is_one_request_and_one_line_followed_by_the_publishers_probes(tmp_path, hub, monkeypatch):
    """Gated and not let in: a warning, since the run takes the nine archives from whoi instead."""
    importer, urls = _whoi(tmp_path, hub)
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    results = importer.probe_downloads()

    assert len(hub.calls) == 1, "the first refusal answers for the other eight files"
    backup, *publisher = results
    assert (backup.kind, backup.location, backup.ok, backup.size) == (
        "backup",
        f"https://huggingface.co/datasets/{hub.repo_id}",
        True,
        None,
    )
    assert "gated" in backup.detail
    assert backup.warning == (
        f"unavailable - {backup.detail}; a real run takes this source's files from their publisher(s) instead"
    )
    assert publisher == [probes.result("url", url) for url in urls]
    assert probes.asked == [("url", url) for url in urls]

    assert importer.probe_downloads() == results, "the same report, word for word, for the next source of the build"
    assert len(hub.calls) == 1, "whose first probe is answered from the memory of this one"


def test_a_publisher_that_is_down_blocks_as_it_always_did_when_the_backup_is_out_of_reach(tmp_path, hub, monkeypatch):
    importer, urls = _whoi(tmp_path, hub)
    hub.fail(UNREACHABLE)
    probes = Probes(down={urls[3]}).install(monkeypatch)

    backup, *publisher = importer.probe_downloads()

    assert {call.filename for call in hub.calls} == {importer.backup.entries[0].path}, "only the first file was asked about"
    assert backup.ok and backup.warning.startswith("unavailable - the Hub could not be reached")
    assert [result.ok for result in publisher] == [url != urls[3] for url in urls]
    assert publisher[3] == probes.result("url", urls[3])


def test_under_backup_only_an_unreachable_backup_fails_every_target_and_asks_no_publisher(tmp_path, hub, monkeypatch):
    importer, _ = _whoi(tmp_path, hub, raw_files_from="backup_only")
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    results = importer.probe_downloads()

    assert len(hub.calls) == 1
    assert probes.asked == []
    assert [(result.kind, result.location) for result in results] == importer.download_targets()
    assert len(results) == 9 and not any(result.ok for result in results)
    assert all("gated" in result.detail and result.size is None for result in results)


def _three(tmp_path, hub, **fields):
    urls = [f"https://publisher.example/release/{year}.zip" for year in (2006, 2007, 2008)]
    entries = pin_urls(hub, "tiny", {url: zip_bytes({f"{index}.jpg": b"x"}) for index, url in enumerate(urls)})
    return _importer(tmp_path, hub, urls, **fields), urls, entries


@pytest.mark.parametrize("damage", ["removed", "replaced"])
def test_a_file_the_backup_lacks_turns_into_a_warning_when_its_publisher_is_fine(tmp_path, hub, monkeypatch, damage):
    importer, urls, entries = _three(tmp_path, hub)
    hub.remove(entries[1].path) if damage == "removed" else hub.replace(entries[1].path, b"other bytes, another size")
    probes = Probes().install(monkeypatch)

    first, lacking, fallback, last = importer.probe_downloads()

    assert len(hub.probes) == 3, "a file-level failure says nothing about the next file"
    assert (first.ok, first.size, first.warning) == (True, entries[0].size, None)
    assert (last.ok, last.size, last.warning) == (True, entries[2].size, None)
    assert (lacking.kind, lacking.location, lacking.ok, lacking.size) == ("backup", importer.backup.url(entries[1]), True, None)
    assert lacking.warning == f"unavailable - {lacking.detail}; a real run takes this file from its publisher instead"
    assert fallback == probes.result("url", urls[1]), "its fallback follows it, probed as it always was"
    assert probes.asked == [("url", urls[1])]


def test_a_file_neither_the_backup_nor_its_publisher_serves_stays_failed_twice(tmp_path, hub, monkeypatch):
    importer, urls, entries = _three(tmp_path, hub)
    hub.remove(entries[1].path)
    probes = Probes(down={urls[1]}).install(monkeypatch)

    first, lacking, fallback, last = importer.probe_downloads()

    assert first.ok and last.ok
    assert (lacking.kind, lacking.ok, lacking.warning) == ("backup", False, None)
    assert "holds no «tiny/01-2007.zip»" in lacking.detail
    assert fallback == probes.result("url", urls[1]) and not fallback.ok


def test_under_backup_only_a_file_the_backup_lacks_is_failed_and_its_publisher_is_not_asked(tmp_path, hub, monkeypatch):
    importer, _, entries = _three(tmp_path, hub, raw_files_from="backup_only")
    hub.remove(entries[1].path)
    probes = Probes().install(monkeypatch)

    results = importer.probe_downloads()

    assert [(result.kind, result.ok) for result in results] == [("backup", True), ("backup", False), ("backup", True)]
    assert probes.asked == []


def test_under_backup_only_a_url_with_no_pinned_copy_is_failed_without_being_probed(tmp_path, hub, monkeypatch):
    """The pre-flight must not call reachable a file the run refuses."""
    pinned = hub.add("tiny/archive.zip", ARCHIVE)
    unpinned = "https://publisher.example/tiny/added-later.zip"
    probes = Probes().install(monkeypatch)

    refused = _importer(tmp_path, hub, [pinned.origin, unpinned], raw_files_from="backup_only").probe_downloads()

    assert [(result.kind, result.ok) for result in refused] == [("backup", True), ("url", False)]
    assert refused[1] == di.ProbeResult(
        kind="url",
        location=unpinned,
        ok=False,
        detail="not in the backup pins; raw_files_from=backup_only forbids taking it from the publisher",
    )
    assert probes.asked == []

    allowed = _importer(tmp_path, hub, [pinned.origin, unpinned]).probe_downloads()
    assert allowed[1] == probes.result("url", unpinned) and probes.asked == [("url", unpinned)]


class _LegacyMirrorImporter(PlainImporter):
    """A subclass that overrides ``download_targets`` without ``super()``: it lists its mirrors whatever the route."""

    SUPPORTS_ARCHIVE_MIRRORS = True

    def download_targets(self):
        return [("mirror", mirror.url) for mirror in self.archive_mirrors] + [("url", self.download_uris)]


def test_under_backup_only_a_mirror_a_subclass_lists_itself_is_failed_without_being_probed(tmp_path, hub, monkeypatch):
    """As a URL with no pinned copy: the run refuses the file whatever the mirror answers."""
    hub.add("tiny/archive.zip", ARCHIVE)
    unpinned = "https://publisher.example/tiny/added-later.tar.gz"
    mirror = "https://mirror.example/tiny/added-later.tar.gz"
    probes = Probes().install(monkeypatch)
    importer = _importer(
        tmp_path,
        hub,
        unpinned,
        cls=_LegacyMirrorImporter,
        raw_files_from="backup_only",
        archive_mirrors=[{"url": mirror, "sha256": "0" * 64, "size": 1}],
    )

    results = importer.probe_downloads()

    assert [(result.kind, result.location, result.ok) for result in results] == [
        ("mirror", mirror, False),
        ("url", unpinned, False),
    ]
    assert {result.detail for result in results} == {
        "not in the backup pins; raw_files_from=backup_only forbids taking it from the publisher"
    }
    assert probes.asked == [] and hub.calls == []


class _OwnFileImporter(PlainImporter):
    """A source with a pinned file of its own that no publisher URL stands for, as a subclass lists and explains it."""

    NOTE = None

    def download_targets(self):
        return [self.backup_target(entry) for entry in self.backup.for_route("ecotaxa-vault")]

    def backup_fallback_note(self, entry):
        return self.NOTE


class _NotedImporter(_OwnFileImporter):
    NOTE = "a real run fetches its vignettes from the vault one by one instead"


def _shard(tmp_path, hub, cls, **fields):
    entry = hub.add("tiny/shard.tar", b"a shard", route="ecotaxa-vault", origin="EcoTaxa vault")
    return _importer(tmp_path, hub, None, cls=cls, **fields), entry


def test_a_file_whose_fallback_no_probe_can_stand_for_is_reported_with_the_importers_note(tmp_path, hub, monkeypatch):
    importer, entry = _shard(tmp_path, hub, _NotedImporter)
    assert importer.backup_fallback_targets(entry) == [], "its origin is no URL to probe"
    hub.remove(entry.path)
    probes = Probes().install(monkeypatch)

    [result] = importer.probe_downloads()

    assert (result.kind, result.location, result.ok, result.size) == ("backup", importer.backup.url(entry), True, None)
    assert result.warning == f"unavailable - {result.detail}; {_NotedImporter.NOTE}"
    assert probes.asked == []


def test_a_file_with_no_other_route_at_all_is_failed_when_the_backup_cannot_serve_it(tmp_path, hub, monkeypatch):
    """The base class promises no fallback it cannot name: a run could not obtain this file."""
    importer, entry = _shard(tmp_path, hub, _OwnFileImporter)
    hub.remove(entry.path)
    Probes().install(monkeypatch)

    [result] = importer.probe_downloads()

    assert (result.kind, result.location, result.ok, result.warning) == ("backup", importer.backup.url(entry), False, None)


@pytest.mark.parametrize(("cls", "lines"), [(_NotedImporter, 1), (_OwnFileImporter, 2)], ids=["a note", "no other route"])
def test_an_unreachable_backup_and_a_file_of_the_importers_own(tmp_path, hub, monkeypatch, cls, lines):
    importer, entry = _shard(tmp_path, hub, cls)
    hub.fail(GATED)
    Probes().install(monkeypatch)

    results = importer.probe_downloads()

    assert len(results) == lines
    assert (results[0].location, results[0].ok) == (f"https://huggingface.co/datasets/{hub.repo_id}", True)
    if lines == 2:
        assert (results[1].location, results[1].ok) == (importer.backup.url(entry), False), "nothing else can serve it"


@pytest.mark.parametrize("failure", [None, GATED], ids=["a lost file", "a refused repo"])
def test_under_backup_only_a_note_is_no_route(tmp_path, hub, monkeypatch, failure):
    importer, entry = _shard(tmp_path, hub, _NotedImporter, raw_files_from="backup_only")
    hub.fail(failure) if failure else hub.remove(entry.path)

    [result] = importer.probe_downloads()

    assert (result.kind, result.location, result.ok, result.warning) == ("backup", importer.backup.url(entry), False, None)


def test_a_backup_target_that_is_no_file_of_the_pins_is_failed_without_a_request(tmp_path, hub):
    class Astray(PlainImporter):
        def download_targets(self):
            return [("backup", "https://huggingface.co/datasets/someone/else/resolve/main/a.zip")]

    hub.add("tiny/archive.zip", ARCHIVE)

    [result] = _importer(tmp_path, hub, None, cls=Astray).probe_downloads()

    assert (result.kind, result.ok, result.detail) == ("backup", False, "no file of this source's backup pins")
    assert hub.calls == []


class _SidecarImporter(PlainImporter):
    """A source whose every run needs a table besides the archive, taken from the backup like the archive."""

    TABLE = "https://publisher.example/tiny/sites.csv"

    def sidecar_targets(self):
        return [self.target_for(self.TABLE)]


class _SidecarOnlyImporter(_SidecarImporter):
    def download_targets(self):
        return []


@pytest.mark.parametrize("cls", [_SidecarImporter, _SidecarOnlyImporter])
def test_a_sidecar_taken_from_the_backup_is_probed_once(tmp_path, hub, monkeypatch, cls):
    """``probe_downloads`` adds the sidecars a ``download_targets`` override left out, and no target twice."""
    archive = hub.add("tiny/archive.zip", ARCHIVE)
    table = hub.add("tiny/sites.csv", b"site,lat,lon\n", origin=_SidecarImporter.TABLE, route="sidecar")
    Probes().install(monkeypatch)
    importer = _importer(tmp_path, hub, archive.origin, cls=cls)

    results = importer.probe_downloads()

    assert [result.location for result in results if result.location == importer.backup.url(table)] == [
        importer.backup.url(table)
    ]
    assert all(result.ok and result.kind == "backup" for result in results)
    assert len(hub.probes) == len(results) == (2 if cls is _SidecarImporter else 1)


class _LegacySidecarImporter(PlainImporter):
    """A subclass written before the backup: it lists its table by URL, and fetches it there itself."""

    TABLE = "https://publisher.example/tiny/sites.csv"

    def sidecar_targets(self):
        return [("url", self.TABLE), ("bundled", __file__)]


def test_a_subclass_that_knows_nothing_of_the_backup_has_its_own_targets_probed_as_before(tmp_path, hub, monkeypatch):
    """Its archive goes through the base class and so through the backup; what it lists itself is left as it is."""
    archive = hub.add("tiny/archive.zip", ARCHIVE)
    hub.add("tiny/sites.csv", b"site,lat,lon\n", origin=_LegacySidecarImporter.TABLE, route="sidecar")
    probes = Probes().install(monkeypatch)
    importer = _importer(tmp_path, hub, archive.origin, cls=_LegacySidecarImporter)

    assert importer.download_targets() == [
        ("backup", importer.backup.url(archive)),
        ("url", _LegacySidecarImporter.TABLE),
        ("bundled", __file__),
    ]
    from_backup, table, bundled = importer.probe_downloads()

    assert from_backup.kind == "backup" and from_backup.ok
    assert table == probes.result("url", _LegacySidecarImporter.TABLE)
    assert (bundled.kind, bundled.ok) == ("bundled", True)
    assert len(hub.probes) == 1

    hub.fail(GATED)
    source_backup.forget_outages()
    refused = importer.probe_downloads()
    assert [(result.kind, result.ok) for result in refused] == [
        ("backup", True),
        ("url", True),
        ("url", True),
        ("bundled", True),
    ]
    assert [result.location for result in refused[1:3]] == [archive.origin, _LegacySidecarImporter.TABLE]
