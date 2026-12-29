"""
(c) Inria

The four Tara Pacific sources take their manifests and their vignettes from the
Hub backup.

Every other source hands the backup an archive and the base class does the rest
(``test_backup_route.py``). These have no archive: without a backup an import pages a
per-object manifest from EcoTaxa's API and then asks EcoTaxa's vault for one vignette per
object, 2.35 million requests across the four. With a backup in use the manifests are
pinned files and the vignettes come out of tar shards, and what this file pins is the
part that is this importer's own:

  * a missing manifest comes from the backup, and one on disk that is not the pinned
    file is replaced by it only while no vignette was laid out from it, or on a forced
    download: under the imagefolder it built it is kept, and said to be another file.
    EcoTaxa is paged only for a manifest the backup cannot serve;
  * no manifest is ever left under vignettes that another one laid out without a word:
    an imagefolder is removed before the manifest it was laid out from is replaced, and
    a manifest installed under vignettes whose own is gone is said to be taken for it;
  * ``import_dataset()`` obtains the manifests by the same rule, so ``pz_import_dataset``
    reads the backup as ``pz_planktonzilla`` does;
  * every vignette the shards hold comes from them, written under the name the manifest
    and the committed class map give it, never under anything a shard says;
  * whatever the shards do not yield goes to the vault exactly as it does without a
    backup, after one warning; under ``raw_files_from=backup_only`` it is an error;
  * the pre-flight lists and probes what the run would really obtain;
  * ``raw_files_from=origin`` is the importer as it was before there was a backup.

The Hub is ``backup_doubles.FakeHub`` holding synthetic manifests and shards, EcoTaxa is
:class:`FakeEcoTaxa` below. No test reaches the network, none sleeps, and none depends
on the environment's ``HF_TOKEN``.
"""

import errno
import io
import logging
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from humanize import naturalsize

import planktonzilla.dataset_import.dataset_importer as di
from planktonzilla.dataset_import import ecotaxa_client, source_backup, tara_pacific_importer, tara_pacific_layout
from planktonzilla.dataset_import.tara_pacific_importer import TaraPacificHSNDatasetImporter, manifest_name
from planktonzilla.planktonzilla_dataset import backup_sources, make_planktonzilla

from .backup_doubles import (
    DOWNLOAD,
    GATED,
    OFFLINE,
    UNREACHABLE,
    FakeClock,
    FakeHub,
    device_member,
    local_fault,
    symlink_member,
    tar_shard,
)
from .backup_route_helpers import FAKE_TOKEN, Probes, compose_importer, registry, tree
from .test_tara_pacific_importer import FIXTURE_CLASSES, _manifest_row

pytestmark = pytest.mark.usefixtures("no_metadata_probes", "no_metadata_extraction")

SOURCE = "tara_pacific_hsn"
PROJECT = 11292

# The objects of the synthetic project. Object 4 carries a taxon the class map does not
# hold: the build does not import it, and the backup holds its vignette all the same,
# as the real shards hold every vignette the manifests name.
ROWS = [
    _manifest_row(1, 5, "Harosa", "a/1.jpg"),
    _manifest_row(2, 25828, "Copepoda<Multicrustacea", "a/2.jpg"),
    _manifest_row(3, 5, "Harosa", "b/3.jpg"),
    _manifest_row(4, 999999, "Brand New Taxon", "b/4.jpg"),
]
VAULT = {"a/1.jpg": b"vignette one", "a/2.jpg": b"vignette two, a longer one", "b/3.jpg": b"vignette 3", "b/4.jpg": b"four"}
# What a finished imagefolder holds: <class dir>/<objid>.jpg, the vault's bytes unchanged.
IMPORTED = {
    "Harosa/1.jpg": VAULT["a/1.jpg"],
    "Copepoda<Multicrustacea/2.jpg": VAULT["a/2.jpg"],
    "Harosa/3.jpg": VAULT["b/3.jpg"],
}
# The same vignettes cut into two shards, as the packer cuts the sorted vault paths.
HALVES = ({name: VAULT[name] for name in ("a/1.jpg", "a/2.jpg")}, {name: VAULT[name] for name in ("b/3.jpg", "b/4.jpg")})

# Manifests that are not the pinned one, as a run that paged EcoTaxa on another day left
# them: one of another size, and one that only a checksum tells from the pinned file.
OTHER_ROWS = [*ROWS[:3], _manifest_row(6, 5, "Harosa", "c/6.jpg")]
SAME_SIZE_ROWS = [*ROWS[:3], _manifest_row(4, 999999, "Brand New Taxon", "b/5.jpg")]
# OTHER_ROWS as EcoTaxa serves it once the date of object 6 is corrected: a page of the same
# size as that manifest and other bytes, which again only a checksum tells from it.
CORRECTED_ROWS = [*OTHER_ROWS[:3], _manifest_row(6, 5, "Harosa", "c/6.jpg", objdate="2016-06-10")]

# The project as EcoTaxa listed it on an earlier day, and the whole imagefolder a build
# laid out from that manifest. Since then object 2 was reclassified (the pinned manifest
# has it among the copepods) and object 6 was removed. Judged by the count alone, that
# imagefolder is complete under the pinned manifest too: four vignettes for three rows.
EARLIER_ROWS = [ROWS[0], _manifest_row(2, 5, "Harosa", "a/2.jpg"), ROWS[2], _manifest_row(6, 5, "Harosa", "c/6.jpg")]
EARLIER_IMPORTED = {
    "Harosa/1.jpg": VAULT["a/1.jpg"],
    "Harosa/2.jpg": VAULT["a/2.jpg"],
    "Harosa/3.jpg": VAULT["b/3.jpg"],
    "Harosa/6.jpg": b"vignette six",
}

BACKUP_MODES = ["backup", "backup_only"]

# What an error under backup_only has to offer: the way out.
REMEDY = "Set raw_files_from=backup to let"


# --- Doubles and builders ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    """No test here may behave differently where ``HF_TOKEN`` is set: the importer configs read it."""
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def no_retry_pause(monkeypatch):
    """EcoTaxa's client pauses between the attempts of a request: here a pause is written down, and none is expected.

    Every failure these tests script for EcoTaxa is a 404, which the client does not ask
    for twice. The client's own reference to ``time`` is replaced, not ``time.sleep``
    itself: nothing else in the process is made to spin.
    """
    pauses = []
    monkeypatch.setattr(ecotaxa_client, "time", SimpleNamespace(sleep=pauses.append))
    yield pauses
    assert pauses == [], "the EcoTaxa client waited before a retry that no test here expects"


def _no_wait(seconds):
    """The ``backup_wait`` of every importer built here, until a test injects its own (:func:`_patient`)."""
    pytest.fail(f"a fetch from the backup waited {seconds} s for the Hub with no wait injected: the test would have slept")


@pytest.fixture
def hub(monkeypatch):
    return FakeHub().install(monkeypatch)


@pytest.fixture
def log(caplog):
    """The log of this importer and of its base class, from INFO up."""
    caplog.set_level(logging.INFO, logger=tara_pacific_importer.logger.name)
    caplog.set_level(logging.INFO, logger=di.logger.name)
    return caplog


def _said(log, level, containing="", *, logger=tara_pacific_importer.logger):
    """The messages ``logger`` (this importer's own, by default) logged at exactly ``level``."""
    return [
        record.getMessage()
        for record in log.records
        if record.name == logger.name and record.levelno == level and containing in record.getMessage()
    ]


class _Response:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeEcoTaxa:
    """EcoTaxa, in memory: the vault's files and the objects of its projects.

    Stands in for the ``requests.Session`` the importer opens, so the real
    ``ecotaxa_client`` runs against it: a manifest is paged window by window and a
    vignette is one GET, as on the wire. What it does not hold answers 404, which the
    client does not retry.

    Attributes:
        vault: ``{img_file_name: bytes}``.
        projects: ``{project id: [manifest rows]}``.
        gets: Every URL asked for with GET (the vault), in order.
        posts: Every URL asked for with POST (the manifest windows), in order.
    """

    _QUERY = re.compile(r"/object_set/(\d+)/query\?.*window_start=(\d+)&window_size=(\d+)")

    def __init__(self, vault=None, projects=None):
        self.vault = dict(vault or {})
        self.projects = dict(projects or {})
        self.gets, self.posts = [], []
        # The vault is asked from a pool of threads.
        self._lock = threading.Lock()

    def install(self, monkeypatch) -> "FakeEcoTaxa":
        monkeypatch.setattr(tara_pacific_importer.requests, "Session", lambda: self)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    @property
    def asked(self) -> bool:
        return bool(self.gets or self.posts)

    @property
    def vault_requests(self) -> list:
        """The vault paths asked for, sorted: the pool answers in no particular order."""
        return sorted(url.removeprefix(ecotaxa_client.VAULT_BASE + "/") for url in self.gets)

    def get(self, url, headers=None, timeout=None):
        with self._lock:
            self.gets.append(url)
        name = url.removeprefix(ecotaxa_client.VAULT_BASE + "/")
        if url.startswith(ecotaxa_client.VAULT_BASE + "/") and name in self.vault:
            return _Response(content=self.vault[name])
        return _Response(404)

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append(url)
        asked = self._QUERY.search(url)
        if asked is None or int(asked[1]) not in self.projects:
            return _Response(404)
        rows = self.projects[int(asked[1])]
        start, size = int(asked[2]), int(asked[3])
        details = [[row[column] for column in ecotaxa_client.MANIFEST_COLUMNS] for row in rows[start : start + size]]
        return _Response(payload={"total_ids": len(rows), "details": details})


def _manifest_bytes(rows) -> bytes:
    """The manifest TSV of ``rows``, byte for byte as the importer writes one."""
    with tempfile.TemporaryDirectory() as scratch:
        return ecotaxa_client.write_manifest(rows, Path(scratch) / "manifest.tsv").read_bytes()


def _pin_manifest(hub, rows=ROWS, *, project_id=PROJECT, source=SOURCE):
    """Give ``hub`` the manifest of one project (rows, or a file's bytes), pinned as ``pz_backup_sources`` records it."""
    return hub.add(
        f"{source}/{manifest_name(project_id)}",
        rows if isinstance(rows, bytes) else _manifest_bytes(rows),
        origin=f"{ecotaxa_client.API_BASE}/object_set/{project_id}/query",
        route=source_backup.MANIFEST_ROUTE,
    )


def _pin_shard(hub, members, *, index=0, of=1, source=SOURCE):
    """Give ``hub`` one tar shard of ``{member name: bytes}`` (or its bytes), under the packer's name for it."""
    data = members if isinstance(members, bytes) else tar_shard(members)
    return hub.add(
        f"{source}/vignettes-{index:05d}-of-{of:05d}.tar",
        data,
        origin=ecotaxa_client.VAULT_BASE,
        route=source_backup.SHARD_ROUTE,
    )


def _importer(tmp_path, hub=None, *, mode="backup", projects=(PROJECT,), cls=TaraPacificHSNDatasetImporter, **fields):
    """A real importer on the fixture class map; with ``hub``, its backup is that Hub's pins, read as in a run."""

    class _Fixture(cls):
        CLASSES_TSV = tmp_path / "tara_pacific_classes.tsv"

    _Fixture.CLASSES_TSV.write_text(FIXTURE_CLASSES, encoding="utf-8")
    if hub is not None:
        fields = {"backup_source": cls.SOURCE_NAME, "backup_pins": str(hub.write_pins(tmp_path / "pins")), **fields}
    importer = _Fixture(
        data_dir=tmp_path / "data",
        human_readable_name="fixture",
        ecotaxa_projects=list(projects),
        raw_files_from=mode,
        show_progress=False,
        **fields,
    )
    importer.backup_wait = _no_wait
    return importer


def _manifest_path(importer, project_id=PROJECT) -> Path:
    return importer.manifests_dir / manifest_name(project_id)


def _seed_manifest(importer, rows=ROWS, *, project_id=PROJECT) -> Path:
    """Put the manifest of ``rows`` on disk, as an earlier run left it."""
    return ecotaxa_client.write_manifest(rows, _manifest_path(importer, project_id))


def _lay_out(importer, files) -> None:
    """Put ``{relative path: bytes}`` under the imagefolder, as an earlier build left them."""
    for name, data in files.items():
        (importer.imagefolder_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (importer.imagefolder_dir / name).write_bytes(data)


def _scenario(tmp_path, hub, monkeypatch, *, mode="backup", rows=ROWS, shards=(VAULT,), vault=None, **fields):
    """A build about to fetch its vignettes: the pinned manifest is on disk already, so the Hub is asked for shards alone.

    Returns:
        ``(importer, [the pin of each of shards, in order], the FakeEcoTaxa holding vault)``.
    """
    _pin_manifest(hub, rows)
    pinned = [_pin_shard(hub, members, index=index, of=len(shards)) for index, members in enumerate(shards)]
    ecotaxa = FakeEcoTaxa(vault=vault).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode, **fields)
    _seed_manifest(importer, rows)
    return importer, pinned, ecotaxa


def _build(importer) -> None:
    """The steps of an import that obtain files, in the order the pipeline runs them."""
    importer.ensure_sidecars()
    importer._download_and_extract()
    importer._prepare_imagefolder()


def _import(importer, monkeypatch) -> None:
    """``import_dataset()`` itself, all that ``pz_import_dataset`` runs, short of reading the imagefolder into ``datasets``."""
    monkeypatch.setattr(di, "load_dataset", lambda *args, **kwargs: "the imagefolder, loaded")
    importer.import_dataset()
    assert importer.hf_dataset == "the imagefolder, loaded"


def _everything_logged(caplog) -> list:
    """Every record of the run, from every logger and at every level, as ``(logger, level, message)``."""
    return [(record.name, record.levelno, record.getMessage()) for record in caplog.records]


def _copy_path(importer, entry) -> Path:
    """Where the importer keeps its copy of a backup file."""
    return importer.backup_dir / entry.sha256[:16] / entry.path


def _fetched(hub) -> list:
    """The files downloaded from the Hub, in order, by their name."""
    return [call.filename.rsplit("/", 1)[-1] for call in hub.downloads]


def _counts(importer, *, backup, vault, on_disk, failed, of) -> str:
    """The line that closes a fetch with a backup in use."""
    return (
        f"«{SOURCE}»: {backup} vignette(s) from the backup, {vault} from the EcoTaxa vault, {on_disk} already on disk, "
        f"{failed} failed, of {of} in «{importer.imagefolder_dir}»."
    )


def _to_the_vault(log) -> list:
    """The warnings that announce requests to the vault: one at most per build."""
    return _said(log, logging.WARNING, "fetched from the EcoTaxa vault, one request each. ")


def _paged_as_always(importer, ecotaxa, log, rows=ROWS) -> None:
    """The manifest was paged from EcoTaxa and written, exactly as an importer without a backup does it."""
    path = _manifest_path(importer)
    assert ecotaxa.posts == [ecotaxa_client.query_url(PROJECT, window_start=0, window_size=importer.ecotaxa_window_size)]
    assert ecotaxa.gets == []
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(rows)}
    assert _said(log, logging.INFO, "Fetching") == [f"Fetching the EcoTaxa manifest of project {PROJECT} into «{path}»."]


# --- The manifests ------------------------------------------------------------------------


@pytest.mark.parametrize("force_download", [False, True])
@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_manifest_on_disk_that_is_the_pinned_file_is_kept_and_the_hub_is_not_asked(
    mode, force_download, tmp_path, hub, monkeypatch, log
):
    _pin_manifest(hub)
    # Whatever the Hub's state: what is on disk is no question for it.
    hub.fail(UNREACHABLE)
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode, force_download=force_download)
    path = _seed_manifest(importer)
    before = path.stat()

    sidecars = importer.ensure_sidecars()

    assert sidecars == {importer.CLASSES_TSV.name: importer.CLASSES_TSV, path.name: path}
    assert hub.calls == []
    assert not ecotaxa.asked
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert _said(log, logging.INFO) == [f"Reusing EcoTaxa manifest «{path}» ({PROJECT}): it is the file the backup pins."]
    assert _said(log, logging.WARNING) == []
    # A forced download is explained, once, instead of obeyed: it could only bring these bytes again.
    assert len(_said(log, logging.INFO, "force_download is set", logger=di.logger)) == (1 if force_download else 0)


NOT_THE_PINNED_ONE = pytest.mark.parametrize("on_disk", [OTHER_ROWS, SAME_SIZE_ROWS], ids=["another size", "the same size"])


def _why_not_the_pinned_one(on_disk, old: bytes, entry) -> str:
    """How the importer's messages begin to say that ``old`` is not the file ``entry`` pins."""
    return "its sha256 is " if on_disk is SAME_SIZE_ROWS else f"it is {len(old)} bytes and the pin says {entry.size}"


# What may stand where the imagefolder goes while nothing was laid out from the manifest:
# a first build that stopped early leaves its class directories, and a vignette it was
# still writing, and neither is a vignette.
@pytest.mark.parametrize(
    "left_behind",
    [{}, {"Harosa/.keep": None}, {"Harosa/.1.jpg.part": b"half a vig"}],
    ids=["no imagefolder", "an empty class dir", "a partial vignette"],
)
@NOT_THE_PINNED_ONE
@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_manifest_that_is_not_the_pinned_file_is_replaced_by_the_backups_while_nothing_was_built_from_it(
    mode, on_disk, left_behind, tmp_path, hub, monkeypatch, log
):
    entry = _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: on_disk}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    path = _seed_manifest(importer, on_disk)
    old = path.read_bytes()
    assert (len(old) == entry.size) == (on_disk is SAME_SIZE_ROWS)
    for name, data in left_behind.items():
        if data is None:
            (importer.imagefolder_dir / name).parent.mkdir(parents=True)
        else:
            _lay_out(importer, {name: data})

    sidecars = importer.ensure_sidecars()

    assert sidecars[path.name] == path
    # The pinned bytes, and nothing beside them: no partial file is left.
    assert tree(importer.manifests_dir) == {path.name: hub.files[entry.path]}
    assert _fetched(hub) == [entry.name]
    assert not ecotaxa.asked
    [replaced] = _said(log, logging.INFO, "Replaced")
    assert replaced.startswith(
        f"Replaced the EcoTaxa manifest «{path}» ({PROJECT}) with the copy the backup {importer.backup.description} pins: "
        f"the one on disk was not that file ({_why_not_the_pinned_one(on_disk, old, entry)}"
    )
    assert _said(log, logging.WARNING) == []


@NOT_THE_PINNED_ONE
@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_manifest_an_imagefolder_was_built_from_is_kept_and_nobody_is_asked(mode, on_disk, tmp_path, hub, monkeypatch, log):
    """The pinned manifest under vignettes another one laid out would describe an imagefolder that is not on disk.

    The imagefolder is judged complete by the manifest's count, its class dirs are the
    labels and the redefiner reads each row's metadata from the manifest: swapped, the
    objects EcoTaxa has reclassified since would keep the old label, and the ones it no
    longer lists would lose their metadata, on a plain run that was asked to reuse.
    """
    entry = _pin_manifest(hub)
    # Whatever the Hub's state: under a built imagefolder the manifest is no question for
    # it, and under backup_only neither.
    hub.fail(UNREACHABLE)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    path = _seed_manifest(importer, on_disk)
    old, before = path.read_bytes(), path.stat()
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})

    sidecars = importer.ensure_sidecars()

    assert sidecars == {importer.CLASSES_TSV.name: importer.CLASSES_TSV, path.name: path}
    assert tree(importer.manifests_dir) == {path.name: old}
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert hub.calls == []
    assert not ecotaxa.asked
    assert _said(log, logging.WARNING, logger=di.logger) == []
    [kept] = _said(log, logging.WARNING)
    assert kept.startswith(
        f"«{SOURCE}»: the EcoTaxa manifest «{path}» ({PROJECT}) is not the file the backup {importer.backup.description} "
        f"pins ({_why_not_the_pinned_one(on_disk, old, entry)}"
    )
    # Its two readers: an account the gated backup lets in, and one it does not. Neither is told to delete anything,
    # and the second is told what the command would do to it under the mode it runs in.
    without_access = {
        "backup": (
            "fetches every vignette from the EcoTaxa vault again, one request each, and ends with a manifest paged from "
            "EcoTaxa, which need not be the pinned file either"
        ),
        "backup_only": (
            "stops with an error before it replaces this manifest or removes that imagefolder, because "
            "raw_files_from=backup_only forbids EcoTaxa and its vault"
        ),
    }[mode]
    assert kept.endswith(
        f"). It is kept, because the imagefolder «{importer.imagefolder_dir}» was laid out from it: this source is "
        "imported as that manifest lists it, not as the backup does. Nothing needs doing. An account with access to "
        "the backup can rebuild the source from the pinned manifest and the backup's shards with `pz_planktonzilla "
        f"base=local 'sources=[{SOURCE}]' refresh=redownload`. Without that access the same command {without_access}. "
        "Setting raw_files_from=origin ends this comparison."
    )
    assert "delete" not in kept
    # The command, copied out of the log as printed, rebuilds this source and no other: without
    # `sources=` it selects every source of the registry and removes all their imagefolders.
    [command] = re.findall(r"`(pz_planktonzilla [^`]*)`", kept)
    assert command == f"pz_planktonzilla base=local 'sources=[{SOURCE}]' refresh=redownload"

    # A run settles the manifests of every source before its first import and again at the
    # source's turn: the second time the same fact is one line at INFO, and nobody is asked.
    log.clear()
    importer.ensure_sidecars()
    assert _said(log, logging.WARNING) == []
    assert _said(log, logging.INFO) == [_kept_again(path, "is kept under the imagefolder that was laid out from it")]
    assert hub.calls == []

    # The next run is another importer, and says it once as well: for as long as it is so.
    log.clear()
    the_next_run = _importer(tmp_path, hub, mode=mode)
    the_next_run.ensure_sidecars()
    the_next_run.ensure_sidecars()
    assert _said(log, logging.WARNING) == [kept]
    assert hub.calls == []
    assert not ecotaxa.asked
    assert tree(importer.manifests_dir) == {path.name: old}


def _kept_again(path, why: str, project_id=PROJECT) -> str:
    """The line that stands for a warning about a kept manifest once the importer has given it."""
    return f"Reusing EcoTaxa manifest «{path}» ({project_id}): it is not the file the backup pins, and {why}."


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_run_warns_once_for_each_manifest_it_keeps_however_often_it_settles_them(mode, tmp_path, hub, monkeypatch, log):
    """Two projects, both kept, settled twice as ``pz_planktonzilla`` does: two warnings, not four."""
    second = 4242
    _pin_manifest(hub)
    _pin_manifest(hub, EARLIER_ROWS, project_id=second)
    FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode, projects=(PROJECT, second))
    paths = [_seed_manifest(importer, OTHER_ROWS, project_id=project_id) for project_id in importer.projects]
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})

    importer.ensure_sidecars()
    importer.ensure_sidecars()

    kept = _said(log, logging.WARNING)
    assert [warning.split(" is not the file the backup ")[0] for warning in kept] == [
        f"«{SOURCE}»: the EcoTaxa manifest «{path}» ({project_id})" for project_id, path in zip(importer.projects, paths)
    ]
    assert _said(log, logging.INFO) == [
        _kept_again(path, "is kept under the imagefolder that was laid out from it", project_id)
        for project_id, path in zip(importer.projects, paths)
    ]
    assert hub.calls == []


# --- The manifests: the imagefolder that was laid out from one that goes --------------------
#
# The imagefolder is judged complete by the manifest's count, its class directories are
# the labels and the redefiner reads every row's metadata from the manifest. So the one
# state no run may leave behind, or pass over without a word, is a manifest under
# vignettes that another manifest laid out.


def _removed_first(importer, path, successor: str, project_id=PROJECT) -> str:
    """The warning for an imagefolder that is removed before the manifest it was laid out from is replaced."""
    return (
        f"«{SOURCE}»: removing the imagefolder «{importer.imagefolder_dir}». It was laid out from the EcoTaxa manifest "
        f"«{path}» ({project_id}), which a forced download is replacing with {successor}. It is removed so that no later "
        "run joins its vignettes to the rows of another manifest; the build lays it out again from the new one."
    )


def _taken_to_be_it(importer, path, project_id=PROJECT) -> str:
    """The warning for a manifest installed under vignettes whose own manifest is gone."""
    return (
        f"«{SOURCE}»: the imagefolder «{importer.imagefolder_dir}» holds vignettes, and the manifest of EcoTaxa project "
        f"{project_id} they were laid out from is no longer on disk. The one just installed at «{path}» is taken to be it. "
        "If the imagefolder was built from another manifest (one EcoTaxa served at another date), objects may sit under "
        "a class this manifest no longer gives them: where that matters, delete the imagefolder and re-run."
    )


REPLACED_BY = [
    "the backup's copy",
    "EcoTaxa's page, the backup refusing",
    "EcoTaxa's page, the backup's copy gone",
    "EcoTaxa's page, the project not pinned",
]


def _a_forced_download_over_a_built_imagefolder(tmp_path, hub, monkeypatch, route, *, mode="backup", paged=ROWS):
    """A forced download about to replace, by ``route``, the manifest an imagefolder was laid out from.

    The manifest on disk is ``OTHER_ROWS``; the backup pins ``ROWS`` and EcoTaxa pages ``paged``.

    Returns:
        ``(importer, the manifest's path, its project, what replaces it as the warning says it, the bytes it ends with)``.
    """
    pinned = _pin_manifest(hub)
    project = PROJECT
    if route == "EcoTaxa's page, the backup refusing":
        hub.fail(GATED)
    elif route == "EcoTaxa's page, the backup's copy gone":
        hub.remove(pinned.path)
    elif route == "EcoTaxa's page, the project not pinned":
        project = 4242
    FakeEcoTaxa(projects={project: paged}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode, projects=(project,), force_download=True)
    path = _seed_manifest(importer, OTHER_ROWS, project_id=project)
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})
    if route == "the backup's copy":
        return importer, path, project, f"the copy the backup {importer.backup.description} pins", hub.files[pinned.path]
    return importer, path, project, "the one EcoTaxa serves now", _manifest_bytes(paged)


def _watch_the_manifest_change(importer, path, monkeypatch, *, interrupt=False) -> list:
    """Record, each time a file is renamed onto ``path``, what was there and whether the imagefolder still stood.

    With ``interrupt`` the run dies at that very moment instead: the rename never happens.
    """
    replace = os.replace
    seen = []

    def watching(source, destination, **kwargs):
        if Path(destination) == path:
            seen.append((path.read_bytes() if path.exists() else None, importer.imagefolder_dir.exists()))
            if interrupt:
                raise KeyboardInterrupt
        return replace(source, destination, **kwargs)

    monkeypatch.setattr(tara_pacific_importer.os, "replace", watching)
    return seen


@pytest.mark.parametrize("route", REPLACED_BY)
def test_a_forced_download_removes_the_imagefolder_before_it_replaces_the_manifest_it_was_laid_out_from(
    route, tmp_path, hub, monkeypatch, log
):
    """``refresh=redownload`` replaces the manifests of EVERY selected source before the first import.

    ``pz_planktonzilla`` removes a source's imagefolder only at that source's turn. A run
    that stopped in between used to leave the new manifest under the old imagefolder,
    which the next run took for complete. So the imagefolder goes here, with the
    manifest it was laid out from, and before it.
    """
    importer, path, project, successor, final = _a_forced_download_over_a_built_imagefolder(tmp_path, hub, monkeypatch, route)
    old = path.read_bytes()
    seen = _watch_the_manifest_change(importer, path, monkeypatch)

    importer.ensure_sidecars()

    # At the moment the new manifest took its place the old one was still there, and the imagefolder already gone.
    assert seen == [(old, False)]
    assert tree(importer.manifests_dir) == {path.name: final}
    assert final != old
    assert not importer.imagefolder_dir.exists()
    assert _said(log, logging.WARNING) == [_removed_first(importer, path, successor, project)]


@pytest.mark.parametrize("route", REPLACED_BY[1:])
def test_a_page_of_the_same_size_as_the_manifest_on_disk_and_other_bytes_replaces_it_only_after_its_imagefolder_is_removed(
    route, tmp_path, hub, monkeypatch, log
):
    """The size tells most pages from the manifest on disk, not all of them.

    A corrected date, or an object moved to a taxon whose id has as many digits, keeps
    it. Taken for the same file, such a page would leave the old manifest and its
    imagefolder in place without a word, and the build would never take EcoTaxa's rows.
    """
    importer, path, project, successor, final = _a_forced_download_over_a_built_imagefolder(
        tmp_path, hub, monkeypatch, route, paged=CORRECTED_ROWS
    )
    old = path.read_bytes()
    assert len(final) == len(old)
    assert final != old
    seen = _watch_the_manifest_change(importer, path, monkeypatch)

    importer.ensure_sidecars()

    assert seen == [(old, False)]
    assert tree(importer.manifests_dir) == {path.name: final}
    assert not importer.imagefolder_dir.exists()
    assert _said(log, logging.WARNING) == [_removed_first(importer, path, successor, project)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_under_either_mode_the_backups_copy_replaces_a_manifest_only_after_its_imagefolder_is_removed(
    mode, tmp_path, hub, monkeypatch, log
):
    importer, path, _, successor, final = _a_forced_download_over_a_built_imagefolder(
        tmp_path, hub, monkeypatch, "the backup's copy", mode=mode
    )

    importer.ensure_sidecars()

    assert tree(importer.manifests_dir) == {path.name: final}
    assert not importer.imagefolder_dir.exists()
    assert _fetched(hub) == [path.name]
    assert _said(log, logging.WARNING) == [_removed_first(importer, path, successor)]
    assert len(_said(log, logging.INFO, "Replaced")) == 1


@pytest.mark.parametrize("route", ["the backup's copy", "EcoTaxa's page, the backup refusing"])
def test_a_run_that_dies_between_the_two_leaves_the_old_manifest_without_an_imagefolder(route, tmp_path, hub, monkeypatch):
    """Never the new manifest under the old imagefolder: what is left is a source the next run simply builds."""
    importer, path, _, _, _ = _a_forced_download_over_a_built_imagefolder(tmp_path, hub, monkeypatch, route)
    old = path.read_bytes()
    seen = _watch_the_manifest_change(importer, path, monkeypatch, interrupt=True)

    with pytest.raises(KeyboardInterrupt):
        importer.ensure_sidecars()

    assert seen == [(old, False)]
    assert tree(importer.manifests_dir) == {path.name: old}
    assert not importer.imagefolder_dir.exists()


def _an_imagefolder_that_cannot_be_removed(importer, monkeypatch) -> None:
    """Make ``shutil.rmtree`` fail on the imagefolder as on a tree the run may not write to, and remove anything else.

    As the real one does, it raises unless it is told to ignore errors, and then
    silently leaves the tree where it is.
    """
    rmtree = shutil.rmtree

    def failing(path, *args, ignore_errors=False, **kwargs):
        if Path(path) != importer.imagefolder_dir:
            return rmtree(path, *args, ignore_errors=ignore_errors, **kwargs)
        if not ignore_errors:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(tara_pacific_importer.shutil, "rmtree", failing)


@pytest.mark.parametrize("route", ["the backup's copy", "EcoTaxa's page, the backup refusing"])
def test_an_imagefolder_that_cannot_be_removed_stops_the_manifest_it_was_laid_out_from_being_replaced(
    route, tmp_path, hub, monkeypatch
):
    """The removal is what makes the replacement safe, so a removal that fails is the run's error.

    Passed over, it would put the new manifest under what is left of the old imagefolder:
    the very state the removal is there to prevent.
    """
    importer, path, _, _, _ = _a_forced_download_over_a_built_imagefolder(tmp_path, hub, monkeypatch, route)
    old = path.read_bytes()
    _an_imagefolder_that_cannot_be_removed(importer, monkeypatch)

    with pytest.raises(PermissionError):
        importer.ensure_sidecars()

    # The old manifest, and nothing staged beside it.
    assert tree(importer.manifests_dir) == {path.name: old}
    assert tree(importer.imagefolder_dir) == {"Harosa/1.jpg": VAULT["a/1.jpg"]}


@pytest.mark.parametrize("route", REPLACED_BY[1:])
def test_a_page_that_is_the_manifest_already_on_disk_changes_nothing_and_says_nothing_new(
    route, tmp_path, hub, monkeypatch, log
):
    """What EcoTaxa serves is only known once it is written: beside the manifest, and compared with it."""
    importer, path, project, _, final = _a_forced_download_over_a_built_imagefolder(
        tmp_path, hub, monkeypatch, route, paged=OTHER_ROWS
    )
    old, before = path.read_bytes(), path.stat()
    assert final == old

    importer.ensure_sidecars()
    importer.ensure_sidecars()

    # The same file, and nothing beside it; the imagefolder as it was.
    assert tree(importer.manifests_dir) == {path.name: old}
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert tree(importer.imagefolder_dir) == {"Harosa/1.jpg": VAULT["a/1.jpg"]}
    assert _said(log, logging.WARNING) == []
    assert _said(log, logging.INFO, "Fetching") == [f"Fetching the EcoTaxa manifest of project {project} into «{path}»."] * 2


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_redownload_that_stopped_before_the_source_was_rebuilt_is_followed_by_a_build_from_the_new_manifest(
    mode, tmp_path, hub, monkeypatch, log
):
    """The state the manifest rule exists to prevent, reached in two runs.

    ``pz_planktonzilla refresh=redownload`` settles every source's manifests, then fails
    on an earlier source. The plain run that follows must not find a complete imagefolder
    under the pinned manifest: object 2 would keep the label it had, and object 6 would
    have no row.
    """
    _pin_manifest(hub)
    _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    stopped = _importer(tmp_path, hub, mode=mode, force_download=True)
    _seed_manifest(stopped, EARLIER_ROWS)
    _lay_out(stopped, EARLIER_IMPORTED)

    # The pass over the sidecars of every selected source. The run dies before this source's turn.
    stopped.ensure_sidecars()

    the_next_run = _importer(tmp_path, hub, mode=mode)
    the_next_run.ensure_sidecars()
    the_next_run.ensure_sidecars()
    assert the_next_run.imagefolder_is_complete() is False
    _import(the_next_run, monkeypatch)

    assert tree(the_next_run.imagefolder_dir) == IMPORTED
    assert the_next_run.imagefolder_is_complete() is True
    assert not ecotaxa.asked


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_manifest_taken_from_the_backup_under_vignettes_whose_own_is_gone_is_said_to_be_taken_for_it(
    mode, tmp_path, hub, monkeypatch, log
):
    """The manifests directory was deleted, or an imagefolder was copied here without it.

    Nothing is removed: the imagefolder may well have been built from this very manifest,
    and it may be all of a vault walk that nobody can repeat. But it is not known.
    """
    entry = _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: OTHER_ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    path = _manifest_path(importer)
    _lay_out(importer, EARLIER_IMPORTED)

    importer.ensure_sidecars()

    assert tree(importer.manifests_dir) == {path.name: hub.files[entry.path]}
    assert tree(importer.imagefolder_dir) == EARLIER_IMPORTED
    assert _fetched(hub) == [entry.name]
    assert not ecotaxa.asked
    assert len(_said(log, logging.INFO, "Took")) == 1
    assert _said(log, logging.WARNING) == [_taken_to_be_it(importer, path)]

    # From then on it is the pinned file on disk, which there is nothing to say about.
    importer.ensure_sidecars()
    assert len(_said(log, logging.WARNING)) == 1


def test_a_build_resumed_under_a_kept_manifest_imports_what_that_manifest_lists(tmp_path, hub, monkeypatch, log):
    """The shards serve what they hold of it, and the vault serves the object the backup never held."""
    _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(vault={"c/6.jpg": b"vignette six"}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    path = _seed_manifest(importer, OTHER_ROWS)
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})
    assert importer.imagefolder_is_complete() is False

    _build(importer)

    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert tree(importer.imagefolder_dir) == {**IMPORTED, "Harosa/6.jpg": b"vignette six"}
    assert _fetched(hub) == [shard.name]
    assert ecotaxa.posts == []
    assert ecotaxa.vault_requests == ["c/6.jpg"]
    assert _to_the_vault(log) == [
        f"«{SOURCE}»: 1 vignette(s) are fetched from the EcoTaxa vault, one request each. They are in none of the shards "
        f"of the backup {importer.backup.description}."
    ]
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=2, vault=1, on_disk=1, failed=0, of=4)]
    assert importer.imagefolder_is_complete() is True


def test_under_backup_only_a_build_resumed_under_a_kept_manifest_fails_on_what_the_shards_do_not_hold(
    tmp_path, hub, monkeypatch, log
):
    """Nothing is asked of EcoTaxa, and the run has been told at its start which manifest it is building from."""
    _pin_manifest(hub)
    _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(vault={"c/6.jpg": b"vignette six"}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only")
    _seed_manifest(importer, OTHER_ROWS)
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    assert str(raised.value).startswith(
        f"«{SOURCE}»: 1 vignette(s) named by the manifest are not in the backup's shards ({importer.backup.description}), "
        "above the tolerated 0. First ones:\n  - c/6.jpg (object 6)\n"
    )
    assert not ecotaxa.asked
    assert len(_said(log, logging.WARNING, "It is kept, because the imagefolder")) == 1
    assert tree(importer.imagefolder_dir) == IMPORTED


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_an_absent_manifest_comes_from_the_backup(mode, tmp_path, hub, monkeypatch, log):
    entry = _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: OTHER_ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    path = _manifest_path(importer)

    sidecars = importer.ensure_sidecars()

    assert sidecars == {importer.CLASSES_TSV.name: importer.CLASSES_TSV, path.name: path}
    assert tree(importer.manifests_dir) == {path.name: hub.files[entry.path]}
    assert [row["objid"] for row in importer.load_manifest()] == [1, 2, 3, 4]
    assert _fetched(hub) == [entry.name]
    assert not ecotaxa.asked
    assert _said(log, logging.INFO, "Took") == [
        f"Took the EcoTaxa manifest of project {PROJECT} from the backup {importer.backup.description} into «{path}»."
    ]
    # No imagefolder, so no vignettes laid out from a manifest that is gone: every first build takes this path.
    assert _said(log, logging.WARNING) == []

    # The next run finds the pinned file there and asks nobody.
    importer.ensure_sidecars()
    assert _fetched(hub) == [entry.name]
    assert not ecotaxa.asked


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "another manifest"])
def test_a_manifest_copy_that_fails_half_way_leaves_what_was_there(on_disk, tmp_path, hub, monkeypatch):
    _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    before = {} if on_disk is None else {manifest_name(PROJECT): _seed_manifest(importer, on_disk).read_bytes()}

    copy = shutil.copyfile

    def the_disk_fills_up(source, destination, **kwargs):
        if Path(destination).parent != importer.manifests_dir:
            return copy(source, destination, **kwargs)
        Path(destination).write_bytes(Path(source).read_bytes()[:20])
        raise local_fault(errno.ENOSPC)

    monkeypatch.setattr(tara_pacific_importer.shutil, "copyfile", the_disk_fills_up)

    # A full disk is no failure of the backup: it is not answered by paging EcoTaxa onto the same disk.
    with pytest.raises(OSError, match="No space left"):
        importer.ensure_sidecars()

    assert tree(importer.manifests_dir) == before
    assert not ecotaxa.asked


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "another manifest"])
def test_a_backup_manifest_this_importer_cannot_read_is_not_installed(on_disk, tmp_path, hub, monkeypatch, log):
    entry = _pin_manifest(hub, b"objid\tname\n1\ta manifest of another field list\n")
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    path = _manifest_path(importer)
    if on_disk is not None:
        _seed_manifest(importer, on_disk)

    importer.ensure_sidecars()

    [unreadable] = _said(log, logging.WARNING, "is not a manifest this importer can read")
    assert unreadable.startswith(f"«{entry.path}» of the backup {importer.backup.description} is not a manifest")
    assert "ValueError" in unreadable
    assert unreadable.endswith(f"It is not installed as the manifest of project {PROJECT}.")
    if on_disk is None:
        # As for any manifest the backup cannot serve: EcoTaxa is paged.
        _paged_as_always(importer, ecotaxa, log)
    else:
        assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(on_disk)}
        assert not ecotaxa.asked
        assert len(_said(log, logging.WARNING, "is kept although it is not the file the backup pins")) == 1


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "another manifest"])
def test_under_backup_only_a_backup_manifest_this_importer_cannot_read_is_an_error(on_disk, tmp_path, hub, monkeypatch):
    entry = _pin_manifest(hub, b"objid\tname\n1\ta manifest of another field list\n")
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only")
    before = {} if on_disk is None else {manifest_name(PROJECT): _seed_manifest(importer, on_disk).read_bytes()}

    with pytest.raises(RuntimeError) as raised:
        importer.ensure_sidecars()

    message = str(raised.value)
    assert f"«{SOURCE}»: «{entry.path}» of the backup {importer.backup.description} is not a manifest" in message
    assert "ValueError" in message
    assert "raw_files_from=backup_only forbids paging it from EcoTaxa" in message
    assert REMEDY in message
    assert tree(importer.manifests_dir) == before
    assert not ecotaxa.asked


def _refuse_everyone(hub, entry) -> str:
    """Nobody is let into the repo; returns what the reason starts with."""
    hub.fail(GATED)
    return f"the repo {hub.repo_id} is gated"


def _lose_the_file(hub, entry) -> str:
    """The repo no longer holds ``entry`` at the pinned revision; returns what the reason says."""
    hub.remove(entry.path)
    return f"holds no «{entry.path}»"


CANNOT_SERVE = pytest.mark.parametrize("outage", [_refuse_everyone, _lose_the_file], ids=["no access", "file gone"])


@CANNOT_SERVE
def test_when_the_backup_cannot_serve_it_a_manifest_on_disk_is_kept_with_a_warning(outage, tmp_path, hub, monkeypatch, log):
    entry = _pin_manifest(hub)
    reason = outage(hub, entry)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    path = _seed_manifest(importer, OTHER_ROWS)

    sidecars = importer.ensure_sidecars()

    assert sidecars[path.name] == path
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert not ecotaxa.asked
    # The base class says why the backup did not serve it; the importer, what that means here.
    [refused] = _said(log, logging.WARNING, logger=di.logger)
    assert reason in refused
    [kept] = _said(log, logging.WARNING)
    assert kept.startswith(
        f"«{SOURCE}»: the backup could not serve the manifest of EcoTaxa project {PROJECT}, so the one at «{path}» is kept "
        "although it is not the file the backup pins (it is "
    )
    assert kept.endswith("are fetched from the EcoTaxa vault, one request each.")

    # Settled again by the same run, it is the same fact: one line at INFO from this importer.
    log.clear()
    importer.ensure_sidecars()
    assert _said(log, logging.WARNING) == []
    assert _said(log, logging.INFO) == [_kept_again(path, "is kept because the backup could not serve that one")]
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert not ecotaxa.asked


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "on disk, and a forced download"])
@CANNOT_SERVE
def test_when_the_backup_cannot_serve_it_ecotaxa_is_paged_for_the_manifest_as_without_a_backup(
    outage, on_disk, tmp_path, hub, monkeypatch, log
):
    entry = _pin_manifest(hub)
    outage(hub, entry)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, force_download=on_disk is not None)
    if on_disk is not None:
        _seed_manifest(importer, on_disk)

    sidecars = importer.ensure_sidecars()

    assert sidecars[manifest_name(PROJECT)] == _manifest_path(importer)
    _paged_as_always(importer, ecotaxa, log)
    assert _said(log, logging.WARNING) == []


@CANNOT_SERVE
def test_a_manifest_paged_from_ecotaxa_under_vignettes_whose_own_is_gone_is_said_to_be_taken_for_it(
    outage, tmp_path, hub, monkeypatch, log
):
    entry = _pin_manifest(hub)
    outage(hub, entry)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    _lay_out(importer, EARLIER_IMPORTED)

    importer.ensure_sidecars()

    _paged_as_always(importer, ecotaxa, log)
    assert tree(importer.imagefolder_dir) == EARLIER_IMPORTED
    assert _said(log, logging.WARNING) == [_taken_to_be_it(importer, _manifest_path(importer))]


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "another manifest"])
@CANNOT_SERVE
def test_under_backup_only_a_manifest_the_backup_is_asked_for_and_cannot_serve_is_an_error(
    outage, on_disk, tmp_path, hub, monkeypatch
):
    """Absent, or another manifest that nothing was built from yet: the two states in which the backup is asked."""
    entry = _pin_manifest(hub)
    reason = outage(hub, entry)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only")
    before = {} if on_disk is None else {manifest_name(PROJECT): _seed_manifest(importer, on_disk).read_bytes()}

    with pytest.raises(RuntimeError) as raised:
        importer.ensure_sidecars()

    message = str(raised.value)
    assert f"«{SOURCE}»" in message
    assert f"«{entry.path}»" in message
    assert reason in message
    assert "raw_files_from=backup_only forbids" in message
    assert REMEDY in message
    assert tree(importer.manifests_dir) == before
    assert not ecotaxa.asked


@CANNOT_SERVE
def test_under_backup_only_a_forced_download_the_backup_refuses_replaces_no_manifest_and_removes_no_imagefolder(
    outage, tmp_path, hub, monkeypatch, log
):
    """What the warning about a kept manifest tells an account without access that ``refresh=redownload`` would do."""
    entry = _pin_manifest(hub)
    outage(hub, entry)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only", force_download=True)
    path = _seed_manifest(importer, OTHER_ROWS)
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})

    with pytest.raises(RuntimeError, match="raw_files_from=backup_only forbids"):
        importer.ensure_sidecars()

    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert tree(importer.imagefolder_dir) == {"Harosa/1.jpg": VAULT["a/1.jpg"]}
    assert not ecotaxa.asked
    assert _said(log, logging.WARNING) == []


@pytest.mark.parametrize("on_disk", [False, True], ids=["absent", "on disk"])
def test_a_project_the_pins_do_not_know_is_paged_from_ecotaxa_as_without_a_backup(on_disk, tmp_path, hub, monkeypatch, log):
    unpinned = 4242
    entry = _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={unpinned: OTHER_ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, projects=(PROJECT, unpinned))
    path = _manifest_path(importer, unpinned)
    if on_disk:
        _seed_manifest(importer, OTHER_ROWS, project_id=unpinned)

    # The pre-flight lists each manifest by the route its fetch takes.
    assert importer.sidecar_targets() == [
        importer.backup_target(entry),
        ("url", ecotaxa_client.project_url(unpinned)),
        ("bundled", str(importer.CLASSES_TSV)),
    ]

    importer.ensure_sidecars()

    assert tree(importer.manifests_dir) == {
        manifest_name(PROJECT): hub.files[entry.path],
        path.name: _manifest_bytes(OTHER_ROWS),
    }
    assert _fetched(hub) == [entry.name]
    assert _said(log, logging.WARNING, logger=di.logger) == [], "nothing went wrong: the backup never held this manifest"
    assert _said(log, logging.INFO, "not in the backup pins", logger=di.logger) == [
        f"«{SOURCE}»: the manifest of EcoTaxa project {unpinned} ({manifest_name(unpinned)}) is not in the backup pins "
        f"({importer.backup.description}): taking it from EcoTaxa, or from its copy on disk."
    ]
    if on_disk:
        assert not ecotaxa.asked
        assert _said(log, logging.INFO, "Reusing") == [f"Reusing EcoTaxa manifest «{path}» ({unpinned})."]
    else:
        assert ecotaxa.posts == [ecotaxa_client.query_url(unpinned, window_start=0, window_size=importer.ecotaxa_window_size)]


@pytest.mark.parametrize("on_disk", [False, True], ids=["absent", "on disk"])
def test_under_backup_only_a_project_the_pins_do_not_know_is_an_error(on_disk, tmp_path, hub, monkeypatch):
    unpinned = 4242
    _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={unpinned: OTHER_ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only", projects=(unpinned,))
    if on_disk:
        _seed_manifest(importer, OTHER_ROWS, project_id=unpinned)

    with pytest.raises(RuntimeError) as raised:
        importer.ensure_sidecars()

    message = str(raised.value)
    assert (
        f"«{SOURCE}»: the manifest of EcoTaxa project {unpinned} ({manifest_name(unpinned)}) is not in the backup pins"
        in message
    )
    assert importer.backup.description in message
    assert "raw_files_from=backup_only forbids paging it from EcoTaxa" in message
    assert REMEDY in message
    assert hub.calls == []
    assert not ecotaxa.asked


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_manifest_on_disk_is_not_a_missing_sidecar_whether_or_not_it_is_the_pinned_one(mode, tmp_path, hub):
    """A manifest the run can use is not one it has to fetch.

    Listed as missing, a manifest that is not the pinned one would make the source a
    fetcher on every run of someone who has no access to the backup: the pre-flight
    would probe EcoTaxa for it, and an EcoTaxa outage would block a build that needs
    nothing from EcoTaxa.
    """
    _pin_manifest(hub)
    importer = _importer(tmp_path, hub, mode=mode)
    path = _manifest_path(importer)

    assert importer.missing_sidecars() == [path]
    _seed_manifest(importer, OTHER_ROWS)
    assert importer.missing_sidecars() == []
    _seed_manifest(importer)
    assert importer.missing_sidecars() == []
    assert hub.calls == []


# --- Origin: the importer as it was before there was a backup -------------------------------


def _origin_importer(tmp_path, hub, named: bool, **fields):
    """An importer under ``origin``: of a source the backup holds, or of one that names no backup at all."""
    if named:
        return _importer(tmp_path, hub, mode="origin", **fields)
    return _importer(tmp_path, mode="origin", **fields)


ORIGIN = pytest.mark.parametrize("named", [True, False], ids=["a source the backup holds", "no backup_source"])


@ORIGIN
def test_under_origin_a_manifest_on_disk_is_reused_whatever_the_pins_say(named, tmp_path, hub, monkeypatch, log):
    _pin_manifest(hub)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named)
    path = _seed_manifest(importer, OTHER_ROWS)

    sidecars = importer.ensure_sidecars()

    assert importer.backup is None
    assert sidecars == {importer.CLASSES_TSV.name: importer.CLASSES_TSV, path.name: path}
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert hub.calls == []
    assert not ecotaxa.asked
    assert _said(log, logging.INFO) == [f"Reusing EcoTaxa manifest «{path}» ({PROJECT})."]
    assert _said(log, logging.WARNING) == []


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "on disk, and a forced download"])
@ORIGIN
def test_under_origin_ecotaxa_is_paged_for_an_absent_manifest_and_under_a_forced_download(
    named, on_disk, tmp_path, hub, monkeypatch, log
):
    _pin_manifest(hub, OTHER_ROWS)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named, force_download=on_disk is not None)
    if on_disk is not None:
        _seed_manifest(importer, on_disk)

    importer.ensure_sidecars()

    _paged_as_always(importer, ecotaxa, log)
    assert hub.calls == []
    assert _said(log, logging.INFO, logger=di.logger) == []


@pytest.mark.parametrize("on_disk", [None, OTHER_ROWS], ids=["absent", "on disk, and a forced download"])
@ORIGIN
def test_under_origin_a_manifest_is_paged_under_a_built_imagefolder_as_it_always_was_and_nothing_else_happens(
    named, on_disk, tmp_path, hub, monkeypatch, caplog
):
    """What the importer asked, wrote and logged here before the manifest rule minded the imagefolder, record for record.

    With a backup in use this very state removes the imagefolder, or warns that the
    manifest is taken for the one it was laid out from. Without one the importer is the
    one it was before there was a backup: one line, one request, one file.
    """
    caplog.set_level(logging.DEBUG)
    _pin_manifest(hub, EARLIER_ROWS)
    ecotaxa = FakeEcoTaxa(projects={PROJECT: ROWS}).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named, force_download=on_disk is not None)
    path = _manifest_path(importer)
    if on_disk is not None:
        _seed_manifest(importer, on_disk)
    _lay_out(importer, EARLIER_IMPORTED)
    seen = _watch_the_manifest_change(importer, path, monkeypatch)
    caplog.clear()

    importer.ensure_sidecars()

    assert _everything_logged(caplog) == [
        (tara_pacific_importer.logger.name, logging.INFO, f"Fetching the EcoTaxa manifest of project {PROJECT} into «{path}».")
    ]
    assert ecotaxa.posts == [ecotaxa_client.query_url(PROJECT, window_start=0, window_size=importer.ecotaxa_window_size)]
    assert ecotaxa.gets == []
    assert hub.calls == []
    # Written over the manifest as it always was, with the imagefolder standing.
    assert seen == [(None if on_disk is None else _manifest_bytes(on_disk), True)]
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(ROWS)}
    assert tree(importer.imagefolder_dir) == EARLIER_IMPORTED


def test_under_origin_the_pins_file_is_not_even_needed(tmp_path, monkeypatch):
    ecotaxa = FakeEcoTaxa(VAULT, {PROJECT: ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, mode="origin", backup_source=SOURCE, backup_pins=str(tmp_path / "no-such-pins.json"))

    _build(importer)

    assert importer.backup is None
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]


@pytest.fixture
def vault_calls(monkeypatch):
    """Every call of the vault fetch, as ``(jobs, keyword arguments but the session)``, on its way to the real one."""
    calls = []
    real = ecotaxa_client.download_vault_images

    def recording(jobs, **kwargs):
        jobs = list(jobs)
        calls.append((jobs, {name: value for name, value in kwargs.items() if name != "session"}))
        return real(jobs, **kwargs)

    monkeypatch.setattr(ecotaxa_client, "download_vault_images", recording)
    return calls


def _vault_arguments(importer) -> dict:
    """How the importer has always called the vault fetch."""
    return {
        "user_agent": importer.http_user_agent,
        "workers": importer.ecotaxa_image_workers,
        "timeout": importer.ecotaxa_image_timeout,
        "retries": importer.max_download_retries,
        "show_progress": False,
        "desc": f"{SOURCE} vignettes",
    }


@ORIGIN
def test_under_origin_every_vignette_is_one_request_to_the_vault_and_the_hub_is_never_asked(
    named, tmp_path, hub, monkeypatch, log, vault_calls
):
    _pin_manifest(hub)
    _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(VAULT).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named)
    _seed_manifest(importer)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert hub.calls == []
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    # One call, for every vignette in manifest order, as before there was a backup.
    assert vault_calls == [
        (
            [
                (ecotaxa_client.vault_url("a/1.jpg"), importer.imagefolder_dir / "Harosa/1.jpg"),
                (ecotaxa_client.vault_url("a/2.jpg"), importer.imagefolder_dir / "Copepoda<Multicrustacea/2.jpg"),
                (ecotaxa_client.vault_url("b/3.jpg"), importer.imagefolder_dir / "Harosa/3.jpg"),
            ],
            _vault_arguments(importer),
        )
    ]
    assert _said(log, logging.INFO, "has no archive") == [
        f"«{SOURCE}» has no archive: its images come one per object from the EcoTaxa vault, driven by the manifests in "
        f"«{importer.manifests_dir}»."
    ]
    assert _said(log, logging.INFO, "already on disk") == [
        f"«{SOURCE}»: 3 vignette(s) fetched, 0 already on disk, 0 failed, of 3 in «{importer.imagefolder_dir}»."
    ]
    assert not importer.backup_dir.exists()


@ORIGIN
def test_under_origin_the_targets_and_the_probes_are_ecotaxa_and_the_class_map(named, tmp_path, hub, monkeypatch):
    _pin_manifest(hub)
    _pin_shard(hub, VAULT)
    probes = Probes().install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named)
    project = ("url", ecotaxa_client.project_url(PROJECT))
    class_map = ("bundled", str(importer.CLASSES_TSV))

    assert importer.sidecar_targets() == [project, class_map]
    assert importer.download_targets() == [project, class_map]
    assert importer.probe_downloads() == [
        probes.result(*project),
        di.probe_local_file(str(importer.CLASSES_TSV), kind="bundled"),
    ]
    assert probes.asked == [project]
    assert hub.calls == []


# --- The vignettes: everything from the shards ---------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_every_vignette_comes_out_of_the_shard_and_the_vault_is_never_asked(mode, tmp_path, hub, monkeypatch, log):
    entry = _pin_manifest(hub)
    # A member no manifest row names is passed over like the vignette of object 4.
    shard = _pin_shard(hub, {**VAULT, "z/9.jpg": b"nobody's vignette"})
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)

    _build(importer)

    # Exactly these files: byte for byte the shard's members, named by the manifest and
    # the class map, with no partial file beside them and nothing of object 4.
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert not ecotaxa.asked
    assert _fetched(hub) == [entry.name, shard.name]
    assert _said(log, logging.WARNING, logger=di.logger) == []
    assert _to_the_vault(log) == []
    assert _said(log, logging.INFO, "has no archive") == [
        f"«{SOURCE}» has no archive to extract: its images are read out of the 1 tar shard(s) of the backup "
        f"{importer.backup.description}, driven by the manifests in «{importer.manifests_dir}»."
    ]
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=0, of=3)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_shards_are_taken_in_name_order(mode, tmp_path, hub, monkeypatch):
    _pin_manifest(hub)
    # Pinned in the other order: it is the names that decide.
    last = _pin_shard(hub, HALVES[1], index=1, of=2)
    first = _pin_shard(hub, HALVES[0], index=0, of=2)
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    _seed_manifest(importer)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert _fetched(hub) == [first.name, last.name]
    assert not ecotaxa.asked


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_shard_is_not_fetched_once_nothing_is_wanted_any_more(mode, tmp_path, hub, monkeypatch, log):
    wanted = {name: VAULT[name] for name in ("a/1.jpg", "a/2.jpg", "b/3.jpg")}
    importer, [first, _], ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, mode=mode, shards=(wanted, {"b/4.jpg": VAULT["b/4.jpg"]})
    )

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    # Up to 2 GB that hold nothing this build imports.
    assert _fetched(hub) == [first.name]
    assert not ecotaxa.asked
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=0, of=3)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_vignette_already_on_disk_is_not_written_again(mode, tmp_path, hub, monkeypatch, log):
    importer, [shard], ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode=mode)
    kept = importer.imagefolder_dir / "Harosa" / "1.jpg"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"what an earlier run left")
    before = kept.stat()

    _build(importer)

    assert tree(importer.imagefolder_dir) == {**IMPORTED, "Harosa/1.jpg": b"what an earlier run left"}
    assert (kept.stat().st_ino, kept.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert _fetched(hub) == [shard.name]
    assert not ecotaxa.asked
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=2, vault=0, on_disk=1, failed=0, of=3)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_no_shard_is_fetched_when_every_vignette_is_on_disk(mode, tmp_path, hub, monkeypatch, log):
    importer, _, ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode=mode)
    # Whatever the Hub's state: a finished imagefolder is no question for it.
    hub.fail(UNREACHABLE)
    for name, data in IMPORTED.items():
        (importer.imagefolder_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (importer.imagefolder_dir / name).write_bytes(data)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert hub.calls == []
    assert not ecotaxa.asked
    assert not importer.backup_dir.exists()
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=0, vault=0, on_disk=3, failed=0, of=3)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_two_objects_that_share_one_vault_file_are_both_written(mode, tmp_path, hub, monkeypatch, log):
    rows = [*ROWS, _manifest_row(5, 25828, "Copepoda<Multicrustacea", "a/1.jpg"), _manifest_row(6, 5, "Harosa", "a/1.jpg")]
    # The packer stores a vault file once, however many objects name it.
    importer, _, ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode=mode, rows=rows)

    _build(importer)

    assert tree(importer.imagefolder_dir) == {
        **IMPORTED,
        "Copepoda<Multicrustacea/5.jpg": VAULT["a/1.jpg"],
        "Harosa/6.jpg": VAULT["a/1.jpg"],
    }
    assert not ecotaxa.asked
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=5, vault=0, on_disk=0, failed=0, of=5)]


# Vault paths that are not the name of their shard member. The packer stores each file
# under ``shard_member_name`` of its path, once: objects 9 and 10 name one file, which
# only that name shows.
UNTIDY_ROWS = [
    _manifest_row(1, 5, "Harosa", "./a/1.jpg"),
    _manifest_row(78, 25828, "Copepoda<Multicrustacea", "a//78.jpg"),
    _manifest_row(9, 5, "Harosa", "b/9.jpg"),
    _manifest_row(10, 25828, "Copepoda<Multicrustacea", "b//9.jpg"),
]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_vignette_is_found_under_the_name_the_real_packer_gave_a_vault_path_that_is_not_that_name(
    mode, tmp_path, hub, monkeypatch, log
):
    """The reader is the packer's inverse where the two names differ, which is the only place it can fail to be.

    The shards are written by ``pz_backup_sources``' own packer, from members named as it
    names them. A reader that looked a vignette up under the manifest's spelling would
    find one of these four and send the rest to the vault.
    """
    members = {}
    for row in UNTIDY_ROWS:
        member = backup_sources.safe_member_name(row["img_file_name"])
        if member not in members:
            members[member] = tmp_path / "vault" / f"{len(members)}.jpg"
            members[member].parent.mkdir(exist_ok=True)
            members[member].write_bytes(f"the vault's file {member}".encode())
    assert sorted(members) == ["a/1.jpg", "a/78.jpg", "b/9.jpg"]
    # Two members to a shard: a header and one block of data each.
    shards = backup_sources.pack_shards(members, tmp_path / "staging", prefix="vignettes", max_bytes=2048)
    assert len(shards) == 2
    _pin_manifest(hub, UNTIDY_ROWS)
    for index, shard in enumerate(shards):
        _pin_shard(hub, shard.read_bytes(), index=index, of=len(shards))
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)

    _build(importer)

    assert tree(importer.imagefolder_dir) == {
        "Harosa/1.jpg": b"the vault's file a/1.jpg",
        "Copepoda<Multicrustacea/78.jpg": b"the vault's file a/78.jpg",
        "Harosa/9.jpg": b"the vault's file b/9.jpg",
        "Copepoda<Multicrustacea/10.jpg": b"the vault's file b/9.jpg",
    }
    assert not ecotaxa.asked
    assert _to_the_vault(log) == []
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=4, vault=0, on_disk=0, failed=0, of=4)]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_an_object_the_manifest_gives_no_image_is_asked_of_nobody(mode, tmp_path, hub, monkeypatch, log):
    """It is skipped as without a backup: neither a vignette a shard lacks nor one that failed, under either mode."""
    rows = [*ROWS, _manifest_row(5, 5, "Harosa", None)]
    importer, _, ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode=mode, rows=rows)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert not ecotaxa.asked
    assert _said(log, logging.WARNING, "name no image") == ["1 manifest row(s) name no image and are skipped."]
    assert _to_the_vault(log) == []
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=0, of=3)]
    assert importer.imagefolder_is_complete() is True


def test_a_shard_is_read_once_and_no_further_than_the_last_vignette_wanted(tmp_path, hub, monkeypatch):
    importer, [shard], _ = _scenario(tmp_path, hub, monkeypatch)
    read = source_backup.iter_shard_files
    events = []

    def watching(path):
        events.append(f"opened {Path(path).name}")
        try:
            for name, size, stream in read(path):
                events.append(name)
                yield name, size, stream
        finally:
            events.append("closed")

    monkeypatch.setattr(source_backup, "iter_shard_files", watching)

    _build(importer)

    # One pass, given up with the third vignette: the member of object 4 is not even looked at.
    assert events == [f"opened {shard.name}", "a/1.jpg", "a/2.jpg", "b/3.jpg", "closed"]
    assert tree(importer.imagefolder_dir) == IMPORTED


def test_a_member_is_copied_through_a_bounded_buffer_and_is_under_its_name_only_once_it_is_whole(tmp_path, hub, monkeypatch):
    importer, _, _ = _scenario(tmp_path, hub, monkeypatch)
    monkeypatch.setattr(tara_pacific_importer, "COPY_BUFFER_BYTES", 5)
    read = source_backup.iter_shard_files
    asked, on_disk = [], {}

    class Watched:
        def __init__(self, name, stream):
            self.name, self.stream = name, stream

        def read(self, size=-1):
            asked.append(size)
            # What a run killed at this very moment would leave in the imagefolder.
            on_disk[self.name] = sorted(path.name for path in importer.imagefolder_dir.rglob("*") if path.is_file())
            return self.stream.read(size)

    def watching(path):
        for name, size, stream in read(path):
            yield name, size, Watched(name, stream)

    monkeypatch.setattr(source_backup, "iter_shard_files", watching)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    # Never a whole member at once, however large it claims to be.
    assert set(asked) == {5}
    # To its last byte a vignette is a dot file, which the imagefolder loader does not
    # see and no later run takes for a vignette.
    assert on_disk == {
        "a/1.jpg": [".1.jpg.part"],
        "a/2.jpg": [".2.jpg.part", "1.jpg"],
        "b/3.jpg": [".3.jpg.part", "1.jpg", "2.jpg"],
    }


def test_one_progress_bar_covers_the_whole_extraction(tmp_path, hub, monkeypatch):
    bars = []

    class Bar:
        def __init__(self, **kwargs):
            self.kwargs, self.advanced = kwargs, 0
            bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, count=1):
            self.advanced += count

    monkeypatch.setattr(tara_pacific_importer, "tqdm", Bar)
    importer, _, _ = _scenario(tmp_path, hub, monkeypatch, shards=HALVES)

    _build(importer)

    # One bar for two shards and three vignettes, silent because the importer is told to be.
    [bar] = bars
    assert (bar.kwargs["total"], bar.advanced, bar.kwargs["disable"]) == (3, 3, True)

    shutil.rmtree(importer.imagefolder_dir)
    importer.show_progress = True
    importer._prepare_imagefolder()

    assert [(bar.kwargs["total"], bar.advanced, bar.kwargs["disable"]) for bar in bars] == [(3, 3, True), (3, 3, False)]

    # And none at all for a run that finds every vignette on disk: there is no extraction to show.
    importer._prepare_imagefolder()

    assert len(bars) == 2


# --- The vignettes: what the shards do not yield goes to the vault --------------------------

# Two objects the shards cannot serve, beside the three they can: one whose vault path no
# shard member may be named after, and one that is in no shard.
STRAY_ROWS = [
    *ROWS,
    _manifest_row(7, 5, "Harosa", "../up/7.jpg"),
    _manifest_row(8, 25828, "Copepoda<Multicrustacea", "c/8.jpg"),
]
STRAY_VAULT = {"../up/7.jpg": b"seven, as the vault serves it", "c/8.jpg": b"eight"}
# A shard that holds a member under the refused path all the same.
STRAY_SHARD = {**VAULT, "../up/7.jpg": b"seven, as a shard has no business holding it"}


def test_a_vignette_the_shards_do_not_hold_is_fetched_from_the_vault_after_one_warning(
    tmp_path, hub, monkeypatch, log, vault_calls
):
    importer, [shard], ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, rows=STRAY_ROWS, shards=(STRAY_SHARD,), vault={**VAULT, **STRAY_VAULT}
    )

    _build(importer)

    assert tree(importer.imagefolder_dir) == {
        **IMPORTED,
        "Harosa/7.jpg": STRAY_VAULT["../up/7.jpg"],
        "Copepoda<Multicrustacea/8.jpg": STRAY_VAULT["c/8.jpg"],
    }
    assert _fetched(hub) == [shard.name]
    # The vault is asked for the two the shard did not yield and for no other, as it is always asked.
    assert ecotaxa.vault_requests == ["../up/7.jpg", "c/8.jpg"]
    assert vault_calls == [
        (
            [
                (ecotaxa_client.vault_url("../up/7.jpg"), importer.imagefolder_dir / "Harosa/7.jpg"),
                (ecotaxa_client.vault_url("c/8.jpg"), importer.imagefolder_dir / "Copepoda<Multicrustacea/8.jpg"),
            ],
            _vault_arguments(importer),
        )
    ]
    assert _to_the_vault(log) == [
        f"«{SOURCE}»: 2 vignette(s) are fetched from the EcoTaxa vault, one request each. They are in none of the shards "
        f"of the backup {importer.backup.description}."
    ]
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=2, on_disk=0, failed=0, of=5)]


@pytest.mark.parametrize("tolerated", [1, 2])
def test_under_backup_only_a_vignette_the_shards_do_not_hold_counts_as_failed(tolerated, tmp_path, hub, monkeypatch, log):
    importer, _, ecotaxa = _scenario(
        tmp_path,
        hub,
        monkeypatch,
        mode="backup_only",
        rows=STRAY_ROWS,
        shards=(STRAY_SHARD,),
        vault={**VAULT, **STRAY_VAULT},
        ecotaxa_max_missing_images=tolerated,
    )

    if tolerated >= 2:
        _build(importer)
    else:
        with pytest.raises(RuntimeError) as raised:
            _build(importer)
        message = str(raised.value)
        assert message.startswith(
            f"«{SOURCE}»: 2 vignette(s) named by the manifest are not in the backup's shards ({importer.backup.description}), "
            "above the tolerated 1. First ones:\n  - ../up/7.jpg (object 7)\n  - c/8.jpg (object 8)\n"
        )
        assert "raw_files_from=backup_only forbids fetching them anywhere else" in message
        assert REMEDY in message
        assert "dataset_import.ecotaxa_max_missing_images" in message
        # The shards are pinned: running again reads the same members.
        assert "Re-run" not in message

    # Failed or tolerated, never fetched: nothing is asked of the vault under backup_only.
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert not ecotaxa.asked
    assert _to_the_vault(log) == []
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=2, of=5)]


# Two objects that share one vault file, which no shard holds.
SHARING_ROWS = [
    *ROWS,
    _manifest_row(7, 5, "Harosa", "c/8.jpg"),
    _manifest_row(8, 25828, "Copepoda<Multicrustacea", "c/8.jpg"),
]


def test_two_objects_that_share_a_vault_file_no_shard_holds_are_both_fetched_from_the_vault(
    tmp_path, hub, monkeypatch, log, vault_calls
):
    """The shards are indexed by member, one entry for the two: what they leave over is still two vignettes."""
    importer, _, ecotaxa = _scenario(tmp_path, hub, monkeypatch, rows=SHARING_ROWS, vault={"c/8.jpg": b"eight"})

    _build(importer)

    assert tree(importer.imagefolder_dir) == {
        **IMPORTED,
        "Harosa/7.jpg": b"eight",
        "Copepoda<Multicrustacea/8.jpg": b"eight",
    }
    assert ecotaxa.vault_requests == ["c/8.jpg", "c/8.jpg"]
    assert vault_calls == [
        (
            [
                (ecotaxa_client.vault_url("c/8.jpg"), importer.imagefolder_dir / "Harosa/7.jpg"),
                (ecotaxa_client.vault_url("c/8.jpg"), importer.imagefolder_dir / "Copepoda<Multicrustacea/8.jpg"),
            ],
            _vault_arguments(importer),
        )
    ]
    assert _to_the_vault(log) == [
        f"«{SOURCE}»: 2 vignette(s) are fetched from the EcoTaxa vault, one request each. They are in none of the shards "
        f"of the backup {importer.backup.description}."
    ]
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=2, on_disk=0, failed=0, of=5)]


def test_under_backup_only_two_objects_that_share_a_vault_file_no_shard_holds_both_count_as_failed(
    tmp_path, hub, monkeypatch, log
):
    """Tolerating one missing vignette does not let two objects through as one."""
    importer, _, ecotaxa = _scenario(
        tmp_path,
        hub,
        monkeypatch,
        mode="backup_only",
        rows=SHARING_ROWS,
        vault={"c/8.jpg": b"eight"},
        ecotaxa_max_missing_images=1,
    )

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    assert str(raised.value).startswith(
        f"«{SOURCE}»: 2 vignette(s) named by the manifest are not in the backup's shards ({importer.backup.description}), "
        "above the tolerated 1. First ones:\n  - c/8.jpg (object 7)\n  - c/8.jpg (object 8)\n"
    )
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert not ecotaxa.asked
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=2, of=5)]


@pytest.mark.parametrize("tolerated", [0, 1])
def test_a_vignette_neither_the_shards_nor_the_vault_serve_is_judged_as_without_a_backup(
    tolerated, tmp_path, hub, monkeypatch, log
):
    # The vault holds object 7's vignette and not object 8's.
    importer, _, ecotaxa = _scenario(
        tmp_path,
        hub,
        monkeypatch,
        rows=STRAY_ROWS,
        shards=({name: VAULT[name] for name in ("a/2.jpg", "b/3.jpg")},),
        vault={"../up/7.jpg": STRAY_VAULT["../up/7.jpg"]},
        ecotaxa_max_missing_images=tolerated,
    )
    kept = importer.imagefolder_dir / "Harosa" / "1.jpg"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(VAULT["a/1.jpg"])

    if tolerated:
        _build(importer)
    else:
        with pytest.raises(RuntimeError) as raised:
            _build(importer)
        message = str(raised.value)
        assert message.startswith(
            f"«{SOURCE}»: 1 vignette(s) could not be fetched, above the tolerated 0. First failures:\n"
            f"  - {ecotaxa_client.vault_url('c/8.jpg')}: HTTP 404\n"
        )
        assert "Re-run to resume" in message

    assert tree(importer.imagefolder_dir) == {**IMPORTED, "Harosa/7.jpg": STRAY_VAULT["../up/7.jpg"]}
    assert ecotaxa.vault_requests == ["../up/7.jpg", "c/8.jpg"]
    # The four ways a vignette ends up, each counted once.
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=2, vault=1, on_disk=1, failed=1, of=5)]


# --- The vignettes: a shard is data from the network ----------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_hostile_members_are_never_written_anywhere(mode, tmp_path, hub, monkeypatch, log):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.jpg").write_bytes(b"a file of this machine")
    hostile = {
        # Under the names of two wanted vignettes: a link out of the tree, and a device.
        "a/1.jpg": symlink_member(str(outside / "target.jpg")),
        "a/2.jpg": device_member(),
        # Names that are paths out of any directory they would be joined to.
        "../escape.jpg": b"climbed out",
        "../../../../escape.jpg": b"climbed further out",
        str(outside / "absolute.jpg"): b"absolute",
        "b/3.jpg": VAULT["b/3.jpg"],
    }
    importer, _, ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, mode=mode, shards=(hostile,), vault=VAULT, ecotaxa_max_missing_images=2
    )

    _build(importer)

    # The one honest member is written. The two the shard only pretended to hold are
    # obtained like any vignette it lacks: from the vault, or not at all.
    expected = IMPORTED if mode == "backup" else {"Harosa/3.jpg": VAULT["b/3.jpg"]}
    assert tree(importer.imagefolder_dir) == expected
    assert ecotaxa.vault_requests == (["a/1.jpg", "a/2.jpg"] if mode == "backup" else [])
    assert [
        path for path in importer.imagefolder_dir.rglob("*") if path.is_symlink() or not (path.is_dir() or path.is_file())
    ] == []
    # Nothing outside the imagefolder, wherever a member's name points.
    assert tree(outside) == {"target.jpg": b"a file of this machine"}
    assert [path for path in tmp_path.rglob("*") if path.name in ("escape.jpg", "absolute.jpg")] == []
    assert not (tmp_path.parent / "escape.jpg").exists()
    failed = 0 if mode == "backup" else 2
    assert _said(log, logging.INFO, "already on disk") == [
        _counts(importer, backup=1, vault=2 - failed, on_disk=0, failed=failed, of=3)
    ]


def _cut_inside_the_second_member() -> bytes:
    """A shard that stops inside its second member: each of these small members is a 512-byte header and 512 of data."""
    return tar_shard(VAULT)[: 512 + 512 + 512 + 5]


def _stop_the_second_member_early(monkeypatch) -> None:
    """Make the second member of every shard yield fewer bytes than its header announces, with no error of its own."""
    read = source_backup.iter_shard_files

    def stopping_early(path):
        for name, size, stream in read(path):
            yield name, size, (io.BytesIO(stream.read()[:5]) if name == "a/2.jpg" else stream)

    monkeypatch.setattr(source_backup, "iter_shard_files", stopping_early)


SHORT = pytest.mark.parametrize("short", ["a shard cut short", "a stream that stops early"])


@SHORT
def test_a_member_that_runs_short_of_its_announced_size_is_not_kept(short, tmp_path, hub, monkeypatch, log):
    shard = _cut_inside_the_second_member() if short == "a shard cut short" else VAULT
    importer, [entry], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=(shard,), vault=VAULT)
    if short == "a stream that stops early":
        _stop_the_second_member_early(monkeypatch)

    _build(importer)

    # The member before the short one came from the shard. The short one and what
    # followed it are whole, from the vault: nothing short was left under their names.
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/2.jpg", "b/3.jpg"]
    [warning] = _to_the_vault(log)
    assert warning.startswith(
        f"«{SOURCE}»: 2 vignette(s) are fetched from the EcoTaxa vault, one request each. The backup could not serve "
        f"«{entry.name}» (could not be read as a tar shard (ReadError: "
    )
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=1, vault=2, on_disk=0, failed=0, of=3)]


@SHORT
def test_under_backup_only_a_member_that_runs_short_is_an_error_and_is_not_kept(short, tmp_path, hub, monkeypatch):
    shard = _cut_inside_the_second_member() if short == "a shard cut short" else VAULT
    importer, [entry], ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode="backup_only", shards=(shard,), vault=VAULT)
    if short == "a stream that stops early":
        _stop_the_second_member_early(monkeypatch)

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    message = str(raised.value)
    assert f"«{SOURCE}»: «{entry.path}» of the backup {importer.backup.description} could not be read as a tar shard" in message
    assert REMEDY in message
    assert tree(importer.imagefolder_dir) == {"Harosa/1.jpg": VAULT["a/1.jpg"]}
    assert not ecotaxa.asked


NO_TAR = b"no tar at all, whatever its name says\n" * 40


def test_a_shard_that_is_no_tar_gives_its_vignettes_to_the_vault_after_one_warning(tmp_path, hub, monkeypatch, log):
    importer, [shard], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=(NO_TAR,), vault=VAULT)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    # ONE warning: how many requests that is, and why.
    [warning] = _to_the_vault(log)
    assert warning.startswith(
        f"«{SOURCE}»: 3 vignette(s) are fetched from the EcoTaxa vault, one request each. The backup could not serve "
        f"«{shard.name}» (could not be read as a tar shard (ReadError: "
    )
    assert _said(log, logging.WARNING, logger=di.logger) == []
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=0, vault=3, on_disk=0, failed=0, of=3)]


def test_under_backup_only_a_shard_that_is_no_tar_is_an_error(tmp_path, hub, monkeypatch):
    importer, [shard], ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode="backup_only", shards=(NO_TAR,), vault=VAULT)

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    message = str(raised.value)
    assert f"«{SOURCE}»: «{shard.path}» of the backup {importer.backup.description} could not be read as a tar shard" in message
    assert "raw_files_from=backup_only forbids fetching its vignettes from the EcoTaxa vault" in message
    assert REMEDY in message
    assert tree(importer.imagefolder_dir) == {}
    assert not ecotaxa.asked


# --- The vignettes: a shard the backup cannot serve -----------------------------------------


def test_a_shard_the_backup_cannot_serve_gives_its_vignettes_to_the_vault_and_the_next_shard_is_still_asked(
    tmp_path, hub, monkeypatch, log
):
    importer, [first, last], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=HALVES, vault=VAULT)
    hub.remove(first.path)

    _build(importer)

    assert tree(importer.imagefolder_dir) == IMPORTED
    assert _fetched(hub) == [first.name, last.name]
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg"]
    assert _to_the_vault(log) == [
        f"«{SOURCE}»: 2 vignette(s) are fetched from the EcoTaxa vault, one request each. The backup could not serve "
        f"«{first.name}» ({importer.backup.description} holds no «{first.path}» (or that revision is gone))."
    ]
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=1, vault=2, on_disk=0, failed=0, of=3)]


def test_under_backup_only_a_shard_the_backup_cannot_serve_is_an_error(tmp_path, hub, monkeypatch):
    importer, [first, _], ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode="backup_only", shards=HALVES, vault=VAULT)
    hub.remove(first.path)

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    message = str(raised.value)
    # One error for the file, with its reason and the way out: not 300,000 vignettes reported as failed.
    assert f"«{SOURCE}»" in message
    assert f"holds no «{first.path}»" in message
    assert "raw_files_from=backup_only forbids" in message
    assert REMEDY in message
    assert _fetched(hub) == [first.name]
    assert tree(importer.imagefolder_dir) == {}
    assert not ecotaxa.asked


@pytest.mark.parametrize("built_before", [{}, {"Harosa/1.jpg": VAULT["a/1.jpg"]}], ids=["a first build", "a build resumed"])
@pytest.mark.parametrize("refusal", ["no access", "the shard gone", "a shard that is no tar"])
def test_under_backup_only_a_build_the_backup_refuses_leaves_no_empty_class_directory_behind(
    refusal, built_before, tmp_path, hub, monkeypatch, log
):
    """The class directories are made before the fetch, and the errors of ``backup_only`` are raised from inside it.

    Left behind, empty, they made the imagefolder look built to everything that asks
    whether it holds an entry: the plan of the next run listed the source with its
    categories and left it out of the sources to fetch, and so out of the pre-flight.
    """
    importer, [shard], ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, mode="backup_only", shards=(NO_TAR if refusal == "a shard that is no tar" else VAULT,)
    )
    if refusal == "no access":
        hub.fail(GATED)
    elif refusal == "the shard gone":
        hub.remove(shard.path)
    _lay_out(importer, built_before)

    with pytest.raises(RuntimeError, match=REMEDY):
        _build(importer)

    # What an earlier build wrote, in its class directory, and not one directory more.
    assert tree(importer.imagefolder_dir) == built_before
    assert sorted(path.name for path in importer.imagefolder_dir.iterdir()) == sorted(
        {name.split("/")[0] for name in built_before}
    )
    assert not ecotaxa.asked
    # So the plan still counts the source among those a run fetches, unless it holds vignettes already.
    _, fetched = make_planktonzilla.report_source_state([({"name": SOURCE}, importer)], SimpleNamespace(refresh="reuse"))
    assert fetched == ([] if built_before else [SOURCE])


def _patient(importer, monkeypatch) -> list:
    """Put the waits of a patient fetch in a test's hands: time goes by and nobody sleeps. Returns the waits, as they come."""
    clock = FakeClock().install(monkeypatch)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        clock.advance(seconds)

    importer.backup_wait = wait
    return waits


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_shard_is_waited_for_when_the_hub_cannot_be_reached(mode, tmp_path, hub, monkeypatch, log):
    importer, [shard], ecotaxa = _scenario(tmp_path, hub, monkeypatch, mode=mode, vault=VAULT)
    waits = _patient(importer, monkeypatch)
    hub.fail(UNREACHABLE, path=shard.path, on=DOWNLOAD, times=2)

    _build(importer)

    # Ten minutes of waiting, against 300,000 requests to somebody else's service.
    assert waits == [source_backup.UNREACHABLE_COOL_DOWN] * 2
    assert _fetched(hub) == [shard.name] * 3
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert not ecotaxa.asked
    assert _to_the_vault(log) == []
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=3, vault=0, on_disk=0, failed=0, of=3)]


def test_the_next_shard_is_still_asked_after_one_was_given_up_as_unreachable(tmp_path, hub, monkeypatch, log):
    importer, [first, last], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=HALVES, vault=VAULT, max_download_retries=3)
    waits = _patient(importer, monkeypatch)
    hub.fail(UNREACHABLE, path=first.path, on=DOWNLOAD)

    _build(importer)

    # Three tries for the first shard, two waits between them. The second is then met by
    # the memory of that outage, waits it out as well, and is served.
    assert _fetched(hub) == [first.name] * 3 + [last.name]
    assert waits == [source_backup.UNREACHABLE_COOL_DOWN] * 3
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg"]
    [warning] = _to_the_vault(log)
    assert warning.startswith(
        f"«{SOURCE}»: 2 vignette(s) are fetched from the EcoTaxa vault, one request each. The backup could not serve "
        f"«{first.name}» (the Hub could not be reached"
    )
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=1, vault=2, on_disk=0, failed=0, of=3)]


def test_under_backup_only_an_unreachable_shard_is_waited_for_and_then_an_error(tmp_path, hub, monkeypatch):
    importer, [first, _], ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, mode="backup_only", shards=HALVES, vault=VAULT, max_download_retries=3
    )
    waits = _patient(importer, monkeypatch)
    hub.fail(UNREACHABLE, path=first.path, on=DOWNLOAD)

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    message = str(raised.value)
    assert f"«{first.path}»" in message
    assert "the Hub could not be reached" in message
    assert REMEDY in message
    assert waits == [source_backup.UNREACHABLE_COOL_DOWN] * 2
    assert _fetched(hub) == [first.name] * 3
    assert not ecotaxa.asked


def test_a_refusal_is_not_waited_for(tmp_path, hub, monkeypatch, log):
    """No access is an answer, not an outage: the vault is walked at once, and the Hub is not asked for the second shard.

    Both shards are given up for the one reason, which the warning says once.
    """
    importer, [first, last], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=HALVES, vault=VAULT)
    waits = _patient(importer, monkeypatch)
    hub.fail(GATED)

    _build(importer)

    assert waits == []
    assert _fetched(hub) == [first.name]
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    [warning] = _to_the_vault(log)
    assert warning.startswith(f"«{SOURCE}»: 3 vignette(s) are fetched from the EcoTaxa vault, one request each.")
    assert f"The backup could not serve «{first.name}», «{last.name}» (" in warning
    assert warning.count(f"the repo {hub.repo_id} is gated") == 1
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=0, vault=3, on_disk=0, failed=0, of=3)]


def test_offline_mode_is_never_waited_for_and_both_shards_go_to_the_vault(tmp_path, hub, monkeypatch, log):
    """A Hub client in offline mode asked the Hub nothing, and no wait in this process ends that.

    The client reads ``HF_HUB_OFFLINE`` once, when it is imported. Waited out like an
    outage, it cost each shard its whole series of cool-downs: twenty minutes a shard,
    for a setting. The first shard is given up at once, the second by the memory of the
    first without a request, and the vault is walked as it is for a refusal.
    """
    importer, [first, last], ecotaxa = _scenario(tmp_path, hub, monkeypatch, shards=HALVES, vault=VAULT, max_download_retries=3)
    waits = _patient(importer, monkeypatch)
    hub.fail(OFFLINE)

    _build(importer)

    assert waits == []
    assert _fetched(hub) == [first.name] and len(hub.calls) == 1, "the second shard was answered from the memory of the first"
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    [warning] = _to_the_vault(log)
    assert warning.startswith(f"«{SOURCE}»: 3 vignette(s) are fetched from the EcoTaxa vault, one request each.")
    assert f"The backup could not serve «{first.name}», «{last.name}» (" in warning
    assert warning.count("the Hub client is in offline mode") == 1 and "unset HF_HUB_OFFLINE" in warning
    assert _said(log, logging.INFO, "already on disk") == [_counts(importer, backup=0, vault=3, on_disk=0, failed=0, of=3)]


def test_under_backup_only_offline_mode_stops_the_build_at_the_first_shard_without_a_wait(tmp_path, hub, monkeypatch):
    importer, [first, _], ecotaxa = _scenario(
        tmp_path, hub, monkeypatch, mode="backup_only", shards=HALVES, vault=VAULT, max_download_retries=3
    )
    waits = _patient(importer, monkeypatch)
    hub.fail(OFFLINE)

    with pytest.raises(RuntimeError) as raised:
        _build(importer)

    message = str(raised.value)
    assert f"«{first.path}»" in message and "unset HF_HUB_OFFLINE" in message
    assert "raw_files_from=backup_only forbids" in message and REMEDY in message
    assert raised.value.__cause__.lasting is True
    assert waits == []
    assert _fetched(hub) == [first.name]
    assert tree(importer.imagefolder_dir) == {}
    assert not ecotaxa.asked


# --- import_dataset(): all that pz_import_dataset runs ---------------------------------------
#
# ``pz_planktonzilla`` settles the manifests itself (``ensure_sidecars``) before it calls
# ``import_dataset()``. ``pz_import_dataset`` calls nothing else, so the import obtains
# them on its own way to the vignettes.


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_import_dataset_on_a_fresh_data_dir_takes_the_manifest_and_the_vignettes_from_the_backup(
    mode, tmp_path, hub, monkeypatch, log
):
    entry = _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(VAULT, {PROJECT: OTHER_ROWS}).install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    assert not importer.data_dir.exists()

    _import(importer, monkeypatch)

    assert tree(importer.manifests_dir) == {entry.name: hub.files[entry.path]}
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert _fetched(hub) == [entry.name, shard.name]
    assert not ecotaxa.asked
    assert len(_said(log, logging.INFO, "Took")) == 1
    # Nothing about vignettes laid out from another manifest: there were none. (The one warning
    # of this import is the fixture's taxon that the class map does not hold.)
    assert _said(log, logging.WARNING, "laid out from") == []


@ORIGIN
def test_under_origin_import_dataset_on_a_fresh_data_dir_pages_the_manifest_it_used_to_fail_for(
    named, tmp_path, hub, monkeypatch, log
):
    """The error for a missing manifest tells the reader to check EcoTaxa and re-run: now the run asks EcoTaxa."""
    _pin_manifest(hub, OTHER_ROWS)
    _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(VAULT, {PROJECT: ROWS}).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named)
    assert not importer.data_dir.exists()

    _import(importer, monkeypatch)

    assert ecotaxa.posts == [ecotaxa_client.query_url(PROJECT, window_start=0, window_size=importer.ecotaxa_window_size)]
    assert tree(importer.manifests_dir) == {manifest_name(PROJECT): _manifest_bytes(ROWS)}
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert hub.calls == []


@pytest.mark.parametrize("force_download", [False, True])
@ORIGIN
def test_under_origin_import_dataset_with_its_manifests_on_disk_asks_writes_and_logs_what_it_always_did(
    named, force_download, tmp_path, hub, monkeypatch, caplog
):
    """Record for record what the import logged before it obtained a manifest itself: here it has none to obtain.

    Not under a forced download either: ``pz_import_dataset`` never paged a manifest, so
    one that is on disk is read as it is.
    """
    caplog.set_level(logging.DEBUG)
    _pin_manifest(hub, OTHER_ROWS)
    _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(VAULT, {PROJECT: OTHER_ROWS}).install(monkeypatch)
    importer = _origin_importer(tmp_path, hub, named, force_download=force_download)
    path = _seed_manifest(importer)
    before = path.stat()
    caplog.clear()

    _import(importer, monkeypatch)

    own, base = tara_pacific_importer.logger.name, di.logger.name
    assert _everything_logged(caplog) == [
        (base, logging.INFO, "Downloading and extracting dataset."),
        (
            own,
            logging.INFO,
            f"«{SOURCE}» has no archive: its images come one per object from the EcoTaxa vault, driven by the manifests in "
            f"«{importer.manifests_dir}».",
        ),
        (base, logging.INFO, f"Preparing dataset as imagefolder in {importer.imagefolder_dir}"),
        (own, logging.INFO, f"«{SOURCE}» manifest: 4 object(s) across project(s) [{PROJECT}]."),
        (
            own,
            logging.WARNING,
            "1 object(s) carry 1 EcoTaxa taxon/taxa absent from tara_pacific_classes.tsv (999999 («Brand New Taxon»)); "
            "they are NOT imported, because they have no taxonomy row. Add them to the class map and to "
            "planktonzilla_taxonomy.csv to include them.",
        ),
        (
            own,
            logging.INFO,
            f"«{SOURCE}»: 3 vignette(s) fetched, 0 already on disk, 0 failed, of 3 in «{importer.imagefolder_dir}».",
        ),
        (base, logging.INFO, f"Loading imagefolder in {importer.imagefolder_dir} as HuggingFace dataset."),
        (base, logging.WARNING, "Skipping pushing dataset to HuggingFace Hub, set push_to_hub=True to change this."),
        (base, logging.INFO, "Keeping downloaded and intermediate files, set cleanup_after_processing=True to change this."),
    ]
    assert ecotaxa.posts == []
    assert ecotaxa.vault_requests == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    assert hub.calls == []
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(ROWS)}
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert tree(importer.imagefolder_dir) == IMPORTED


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_import_dataset_does_not_settle_the_manifests_again_on_an_importer_that_has_settled_them(
    mode, tmp_path, hub, monkeypatch, log
):
    """The build path has always called ``ensure_sidecars()`` before ``import_dataset()``, on the same importer."""
    entry = _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode=mode)
    # pz_planktonzilla: for every source before the first import, and again at the source's turn.
    importer.ensure_sidecars()
    importer.ensure_sidecars()
    settled = [*_said(log, logging.INFO, "Took"), *_said(log, logging.INFO, "Reusing")]
    assert len(settled) == 2

    _import(importer, monkeypatch)

    # Nothing is hashed, paged or fetched a third time.
    assert [*_said(log, logging.INFO, "Took"), *_said(log, logging.INFO, "Reusing")] == settled
    assert _fetched(hub) == [entry.name, shard.name]
    assert not ecotaxa.asked
    assert tree(importer.imagefolder_dir) == IMPORTED


def test_import_dataset_applies_the_manifest_rule_to_a_manifest_that_is_on_disk(tmp_path, hub, monkeypatch, log):
    """A manifest that is not the pinned one, under vignettes: kept, and said to be so, on this entry point as on the other."""
    _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    ecotaxa = FakeEcoTaxa(vault={"c/6.jpg": b"vignette six"}).install(monkeypatch)
    importer = _importer(tmp_path, hub)
    path = _seed_manifest(importer, OTHER_ROWS)
    _lay_out(importer, {"Harosa/1.jpg": VAULT["a/1.jpg"]})

    _import(importer, monkeypatch)

    assert len(_said(log, logging.WARNING, "It is kept, because the imagefolder")) == 1
    assert tree(importer.manifests_dir) == {path.name: _manifest_bytes(OTHER_ROWS)}
    assert tree(importer.imagefolder_dir) == {**IMPORTED, "Harosa/6.jpg": b"vignette six"}
    assert _fetched(hub) == [shard.name]
    assert ecotaxa.posts == []


# --- The pre-flight: targets -----------------------------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_with_a_backup_the_targets_are_the_shards_and_the_pinned_manifests(mode, tmp_path, hub):
    last = _pin_shard(hub, HALVES[1], index=1, of=2)
    manifest = _pin_manifest(hub)
    first = _pin_shard(hub, HALVES[0], index=0, of=2)
    importer = _importer(tmp_path, hub, mode=mode)
    class_map = ("bundled", str(importer.CLASSES_TSV))

    assert importer.sidecar_targets() == [("backup", importer.backup.url(manifest)), class_map]
    # What the run downloads, in the order it asks: the shards by name, then the sidecars.
    assert importer.download_targets() == [
        ("backup", importer.backup.url(first)),
        ("backup", importer.backup.url(last)),
        ("backup", importer.backup.url(manifest)),
        class_map,
    ]
    assert hub.calls == []


def test_a_manifest_falls_back_to_its_ecotaxa_project_and_a_shard_to_the_vault_walk(tmp_path, hub):
    manifest = _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    importer = _importer(tmp_path, hub)

    assert importer.backup_fallback_targets(manifest) == [("url", ecotaxa_client.project_url(PROJECT))]
    assert importer.backup_fallback_note(manifest) is None
    # No one request stands for 300,000: there is nothing to probe, and a note says what the run does.
    assert importer.backup_fallback_targets(shard) == []
    assert importer.backup_fallback_note(shard) == (
        "a real run fetches the vignettes it holds from the EcoTaxa vault instead, one request each"
    )


TARA_PACIFIC = [(name, stem) for name, stem in registry() if name in tara_pacific_layout.SOURCES]


def test_the_registry_builds_the_four_tara_pacific_sources():
    assert sorted(name for name, _ in TARA_PACIFIC) == sorted(tara_pacific_layout.SOURCES)


@pytest.mark.parametrize("name, stem", TARA_PACIFIC)
def test_each_registry_config_lists_what_the_committed_pins_hold_for_it(name, stem, tmp_path):
    """The real configs against the real pins: every project's manifest is pinned, and the shard set is whole."""
    importer = compose_importer(stem, tmp_path / "data")
    projects = tara_pacific_layout.SOURCES[name]["projects"]
    class_map = ("bundled", str(tara_pacific_layout.CLASSES_TSV))

    assert importer.raw_files_from == "backup"
    assert importer.backup.source == name
    manifests = [importer.backup.named(manifest_name(project_id)) for project_id in projects]
    assert None not in manifests
    assert importer.sidecar_targets() == [*(importer.backup_target(entry) for entry in manifests), class_map]
    for project_id, entry in zip(projects, manifests):
        assert entry.route == source_backup.MANIFEST_ROUTE
        assert importer.backup_fallback_targets(entry) == [("url", ecotaxa_client.project_url(project_id))]

    shards = importer.download_targets()[: -len(importer.sidecar_targets())]
    assert importer.download_targets()[len(shards) :] == importer.sidecar_targets()
    assert shards
    assert [location.rsplit("/", 1)[-1] for _, location in shards] == [
        f"vignettes-{index:05d}-of-{len(shards):05d}.tar" for index in range(len(shards))
    ]
    assert {kind for kind, _ in shards} == {"backup"}
    # Nothing else is pinned for the source that the importer would leave unread.
    assert len(importer.backup.entries) == len(shards) + len(manifests)


@pytest.mark.parametrize("name, stem", TARA_PACIFIC)
def test_under_origin_each_registry_config_lists_ecotaxa_and_the_class_map(name, stem, tmp_path):
    importer = compose_importer(stem, tmp_path / "data", raw_files_from="origin")
    expected = [
        *(("url", ecotaxa_client.project_url(project_id)) for project_id in tara_pacific_layout.SOURCES[name]["projects"]),
        ("bundled", str(tara_pacific_layout.CLASSES_TSV)),
    ]

    assert importer.backup is None
    assert importer.sidecar_targets() == expected
    assert importer.download_targets() == expected


# --- The pre-flight: probes -----------------------------------------------------------------


def _preflight(tmp_path, hub, monkeypatch, *, mode="backup", down=(), **fields):
    """An importer of a source with a pinned manifest and two shards, and the probes of everything but the backup."""
    manifest = _pin_manifest(hub)
    shards = [_pin_shard(hub, members, index=index, of=2) for index, members in enumerate(HALVES)]
    probes = Probes(down=down).install(monkeypatch)
    return _importer(tmp_path, hub, mode=mode, **fields), manifest, shards, probes


def _confirmed(importer, entry) -> di.ProbeResult:
    """The line of a backup copy the Hub confirms."""
    return di.ProbeResult(
        kind="backup",
        location=importer.backup.url(entry),
        ok=True,
        detail=f"{naturalsize(entry.size)}, sha256 confirmed by the Hub",
        size=entry.size,
    )


def _class_map_line(importer) -> di.ProbeResult:
    return di.probe_local_file(str(importer.CLASSES_TSV), kind="bundled")


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_preflight_asks_the_hub_about_every_shard_and_manifest_and_downloads_nothing(mode, tmp_path, hub, monkeypatch):
    importer, manifest, [first, last], probes = _preflight(tmp_path, hub, monkeypatch, mode=mode)

    results = importer.probe_downloads()

    assert results == [
        _confirmed(importer, first),
        _confirmed(importer, last),
        _confirmed(importer, manifest),
        _class_map_line(importer),
    ]
    assert all(result.ok and result.warning is None for result in results)
    # The disk estimate counts the shards: they are what the run downloads.
    assert sum(result.size for result in results[:3]) == first.size + last.size + manifest.size
    assert [call.filename for call in hub.probes] == [first.path, last.path, manifest.path]
    assert hub.downloads == []
    assert probes.asked == []
    assert not (tmp_path / "data").exists()


def test_the_preflight_reports_a_refused_backup_once_and_then_what_the_run_uses_instead(tmp_path, hub, monkeypatch):
    importer, _, _, probes = _preflight(tmp_path, hub, monkeypatch)
    hub.fail(GATED)
    project = ("url", ecotaxa_client.project_url(PROJECT))

    backup, *instead = importer.probe_downloads()

    assert backup.detail.startswith(f"the repo {hub.repo_id} is gated")
    assert backup == di.ProbeResult(
        kind="backup",
        location=f"https://huggingface.co/datasets/{hub.repo_id}",
        ok=True,
        detail=backup.detail,
        warning=f"unavailable - {backup.detail}; a real run takes this source's files from their publisher(s) instead",
    )
    # The manifest's own fallback is probed. The shards' is the vault walk, which no
    # probe stands for: the line for the backup says it for them.
    assert instead == [probes.result(*project), _class_map_line(importer)]
    assert probes.asked == [project]
    assert len(hub.probes) == 1
    assert hub.downloads == []


def test_the_preflight_turns_a_shard_missing_at_the_revision_into_a_warning_that_says_what_the_run_does(
    tmp_path, hub, monkeypatch
):
    importer, manifest, [first, last], probes = _preflight(tmp_path, hub, monkeypatch)
    hub.remove(last.path)

    results = importer.probe_downloads()

    gone = f"{importer.backup.description} holds no «{last.path}» (or that revision is gone)"
    assert results == [
        _confirmed(importer, first),
        di.ProbeResult(
            kind="backup",
            location=importer.backup.url(last),
            ok=True,
            detail=gone,
            warning=(
                f"unavailable - {gone}; a real run fetches the vignettes it holds from the EcoTaxa vault instead, one "
                "request each"
            ),
        ),
        _confirmed(importer, manifest),
        _class_map_line(importer),
    ]
    assert probes.asked == []
    assert hub.downloads == []


@pytest.mark.parametrize("ecotaxa_up", [True, False])
def test_the_preflight_probes_ecotaxa_for_a_manifest_missing_at_the_revision(ecotaxa_up, tmp_path, hub, monkeypatch):
    project = ("url", ecotaxa_client.project_url(PROJECT))
    importer, manifest, [first, last], probes = _preflight(tmp_path, hub, monkeypatch, down=() if ecotaxa_up else [project[1]])
    hub.remove(manifest.path)

    results = importer.probe_downloads()

    gone = f"{importer.backup.description} holds no «{manifest.path}» (or that revision is gone)"
    line = di.ProbeResult(kind="backup", location=importer.backup.url(manifest), ok=False, detail=gone)
    if ecotaxa_up:
        line = di.ProbeResult(
            kind="backup",
            location=importer.backup.url(manifest),
            ok=True,
            detail=gone,
            warning=f"unavailable - {gone}; a real run takes this file from its publisher instead",
        )
    assert results == [
        _confirmed(importer, first),
        _confirmed(importer, last),
        line,
        probes.result(*project),
        _class_map_line(importer),
    ]
    assert [result.ok for result in results] == [True, True, ecotaxa_up, ecotaxa_up, True]
    assert probes.asked == [project]


def test_under_backup_only_the_preflight_fails_every_file_of_a_refused_backup_and_probes_no_publisher(
    tmp_path, hub, monkeypatch
):
    importer, manifest, [first, last], probes = _preflight(tmp_path, hub, monkeypatch, mode="backup_only")
    hub.fail(GATED)

    *files, class_map = importer.probe_downloads()

    assert files[0].detail.startswith(f"the repo {hub.repo_id} is gated")
    assert files == [
        di.ProbeResult(kind="backup", location=importer.backup.url(entry), ok=False, detail=files[0].detail)
        for entry in (first, last, manifest)
    ]
    assert class_map == _class_map_line(importer)
    assert probes.asked == []
    assert len(hub.probes) == 1


def test_under_backup_only_the_preflight_fails_a_shard_missing_at_the_revision(tmp_path, hub, monkeypatch):
    importer, manifest, [first, last], probes = _preflight(tmp_path, hub, monkeypatch, mode="backup_only")
    hub.remove(first.path)

    results = importer.probe_downloads()

    assert results == [
        di.ProbeResult(
            kind="backup",
            location=importer.backup.url(first),
            ok=False,
            detail=f"{importer.backup.description} holds no «{first.path}» (or that revision is gone)",
        ),
        _confirmed(importer, last),
        _confirmed(importer, manifest),
        _class_map_line(importer),
    ]
    assert probes.asked == []


# --- The token of the run -------------------------------------------------------------------


def test_the_token_of_the_run_goes_with_every_request_to_the_hub_and_is_never_said(tmp_path, hub, monkeypatch, log):
    """The repo is gated: a manifest, a shard or a probe asked for without the run's token would be refused."""
    importer, manifest, [first, last], _ = _preflight(tmp_path, hub, monkeypatch, hf_token=FAKE_TOKEN)
    FakeEcoTaxa().install(monkeypatch)

    importer.probe_downloads()
    _build(importer)

    assert [call.filename for call in hub.probes] == [first.path, last.path, manifest.path]
    assert [call.filename for call in hub.downloads] == [manifest.path, first.path, last.path]
    assert {call.token for call in hub.calls} == {FAKE_TOKEN}
    assert FAKE_TOKEN not in log.text


def test_the_token_of_the_run_is_in_no_error_either(tmp_path, hub, monkeypatch, log):
    importer, [shard], _ = _scenario(tmp_path, hub, monkeypatch, mode="backup_only", hf_token=FAKE_TOKEN)
    hub.fail(GATED)

    with pytest.raises(RuntimeError, match=REMEDY) as refused:
        _build(importer)

    assert [(call.filename, call.token) for call in hub.calls] == [(shard.path, FAKE_TOKEN)]
    assert FAKE_TOKEN not in str(refused.value)
    assert FAKE_TOKEN not in log.text


# --- After the build: completeness and cleanup ----------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_an_imagefolder_built_from_the_backup_is_complete(mode, tmp_path, hub, monkeypatch, log):
    importer, _, _ = _scenario(tmp_path, hub, monkeypatch, mode=mode)

    assert importer.imagefolder_is_complete() is False
    _build(importer)

    assert importer.expected_image_count() == 3
    assert importer.imagefolder_is_complete() is True
    assert _said(log, logging.WARNING, "an earlier run was interrupted") == []


@pytest.mark.parametrize("tolerated, complete", [(0, False), (1, True)])
def test_an_imagefolder_the_backup_left_partial_is_judged_by_the_count_as_always(
    tolerated, complete, tmp_path, hub, monkeypatch, log
):
    # A build that tolerated a vignette no shard holds, then a run that asks whether to build again.
    importer, _, _ = _scenario(
        tmp_path, hub, monkeypatch, mode="backup_only", shards=(HALVES[0],), ecotaxa_max_missing_images=1
    )
    _build(importer)
    assert tree(importer.imagefolder_dir) == {name: data for name, data in IMPORTED.items() if name != "Harosa/3.jpg"}

    importer.ecotaxa_max_missing_images = tolerated

    assert importer.imagefolder_is_complete() is complete
    interrupted = _said(log, logging.WARNING, "an earlier run was interrupted")
    assert len(interrupted) == (0 if complete else 1)
    if not complete:
        assert interrupted[0].startswith(
            f"«{SOURCE}» imagefolder «{importer.imagefolder_dir}» holds 2 of the 3 vignette(s) its manifest names"
        )


@pytest.mark.parametrize("cleanup_after_processing", [True, False])
def test_cleanup_removes_the_shards_with_the_raw_directory_only_when_it_is_told_to(
    cleanup_after_processing, tmp_path, hub, monkeypatch
):
    manifest = _pin_manifest(hub)
    shard = _pin_shard(hub, VAULT)
    FakeEcoTaxa().install(monkeypatch)
    importer = _importer(tmp_path, hub, cleanup_after_processing=cleanup_after_processing)
    _build(importer)
    copies = [_copy_path(importer, shard), _copy_path(importer, manifest)]
    assert [copy.is_file() for copy in copies] == [True, True]
    assert importer.raw_dir in copies[0].parents

    importer.cleanup()

    assert [copy.exists() for copy in copies] == [not cleanup_after_processing] * 2
    assert importer.raw_dir.exists() is not cleanup_after_processing
    # What the next run and the redefiner read is kept either way.
    assert tree(importer.imagefolder_dir) == IMPORTED
    assert tree(importer.manifests_dir) == {manifest.name: hub.files[manifest.path]}
