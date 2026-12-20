"""
(c) Inria

FREPJ takes its three md5-pinned geodata tables from the Hub backup.

The tables are not in the image archive: the redefine step joins them on EVERY run, so
``FREPJDatasetImporter.ensure_sidecars`` obtains them before the first import, into
``<data_dir>/frepj_tables``. They are raw files of the source like the archive, pinned in
the backup under the figshare URL each one is published at, and they take the archive's
route (``raw_files_from``):

  * ``backup``: a missing table comes from its pinned copy; figshare serves only what the
    backup cannot, by the very call it was always asked with;
  * ``backup_only``: the pinned copy or an error, and no request reaches figshare;
  * ``origin``, and an importer with no ``backup_source``: figshare, as before there was a
    backup.

Whichever route supplied it, a table is accepted on one condition: its md5 in the table
manifest. What is pinned here is therefore who is asked, how often, and what is left on
disk when something goes wrong; the md5 gate itself is ``test_frepj_tables.py``'s.

The Hub is ``backup_doubles.FakeHub``, figshare is :class:`Figshare` below, the tables are
the sample fixtures. No test reaches the network, and none depends on ``HF_TOKEN``.
"""

import errno
import hashlib
import logging
import os
from pathlib import Path

import pytest

import planktonzilla.dataset_import.dataset_importer as di
from planktonzilla.dataset_import import frepj_importer, frepj_layout, source_backup
from planktonzilla.dataset_import.frepj_importer import FREPJDatasetImporter
from planktonzilla.planktonzilla_dataset import frepj_tables

from .backup_doubles import DOWNLOAD, GATED, METADATA, MISSING, UNREACHABLE, FakeHub, local_fault
from .backup_route_helpers import FAKE_TOKEN, Probes, Publisher, compose_importer, zip_bytes

FIXTURES = Path(__file__).parent / "fixtures" / "frepj"
CROSSWALK = FIXTURES / "frepj_crosswalk_sample.csv"

# The three tables as figshare serves them: sample bytes, with the md5 that pins each.
TABLES = {
    "Table_S1.csv": (FIXTURES / "table_s1_sample.csv").read_bytes(),
    "Table_S3.csv": (FIXTURES / "table_s3_sample.csv").read_bytes(),
    "Table_S4.csv": (FIXTURES / "table_s4_sample.csv").read_bytes(),
}
NAMES = list(TABLES)
MANIFEST = [
    {
        "name": name,
        "file_id": index,
        "url": f"https://figshare.example/files/{index}",
        "md5": hashlib.md5(data).hexdigest(),
        "size": len(data),
    }
    for index, (name, data) in enumerate(TABLES.items(), start=1)
]
URLS = {table["name"]: table["url"] for table in MANIFEST}
ARCHIVE_URL = "https://figshare.example/files/archive"

BACKUP_MODES = ["backup", "backup_only"]


class Figshare:
    """What figshare serves, and a record of how it was asked: stands in for ``frepj_tables.DownloadManager``.

    ``ensure_frepj_tables`` builds ONE manager for the tables it finds missing and asks
    it for each of them in turn. Both are recorded, because "figshare was not asked" has
    to mean that no manager was even built.

    Attributes:
        files: ``{url: bytes or an exception}``. Bytes are served; an exception is
            raised, as a dead host raises one. A URL not in it fails the test.
        managers: The keyword arguments of every manager built.
        asked: Every URL a download was asked for, in order.
    """

    def __init__(self, files=None):
        self.files = {URLS[name]: data for name, data in TABLES.items()} if files is None else dict(files)
        self.managers = []
        self.asked = []

    def install(self, monkeypatch) -> "Figshare":
        figshare = self

        class Manager:
            def __init__(self, **kwargs):
                figshare.managers.append(kwargs)
                self.cache_dir = Path(kwargs["download_config"].cache_dir)

            def download(self, url):
                figshare.asked.append(url)
                if url not in figshare.files:
                    pytest.fail(f"Figshare: nothing is served at {url}; the test did not expect this download")
                served = figshare.files[url]
                if isinstance(served, BaseException):
                    raise served
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                blob = self.cache_dir / f"blob-{len(figshare.asked)}"
                blob.write_bytes(served)
                return str(blob)

        monkeypatch.setattr(frepj_tables, "DownloadManager", Manager)
        return self


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    """No test here may behave differently where ``HF_TOKEN`` is set."""
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def synthetic_tables(monkeypatch):
    """The importer's manifest names the sample tables, and its crosswalk is the fixture one."""
    monkeypatch.setattr(FREPJDatasetImporter, "SIDECAR_MANIFEST", MANIFEST)
    monkeypatch.setattr(FREPJDatasetImporter, "CROSSWALK_PATH", CROSSWALK)


@pytest.fixture
def hub(monkeypatch):
    """The backup, holding FREPJ's archive and its three tables as the real one does."""
    hub = FakeHub().install(monkeypatch)
    hub.add("frepj/Zooplankton_images.zip", zip_bytes({"plankton_images/readme.txt": b"images"}), origin=ARCHIVE_URL)
    for name, data in TABLES.items():
        # Small files, kept in plain git: the Hub can confirm their size, not their sha256.
        hub.add(f"frepj/{name}", data, origin=URLS[name], route="sidecar", small=True)
    return hub


@pytest.fixture
def figshare(monkeypatch):
    return Figshare().install(monkeypatch)


@pytest.fixture
def log(caplog):
    """What the importer says, from INFO up: its own module's log and the base class's."""
    caplog.set_level(logging.INFO, logger=di.logger.name)
    caplog.set_level(logging.INFO, logger=frepj_importer.logger.name)
    return caplog


def _said(log, level, containing=""):
    """The importer's messages at exactly ``level``, optionally only those containing a text."""
    names = (di.logger.name, frepj_importer.logger.name)
    return [
        record.getMessage()
        for record in log.records
        if record.name in names and record.levelno == level and containing in record.getMessage()
    ]


def _importer(tmp_path, hub=None, *, mode="backup", **fields):
    """A FREPJ importer over ``tmp_path``; with ``hub``, its backup is that Hub's pins, read from a file as in a run."""
    if hub is not None:
        fields = {"backup_source": "frepj", "backup_pins": str(hub.write_pins(tmp_path / "pins")), **fields}
    fields.setdefault("download_uris", ARCHIVE_URL)
    fields.setdefault("data_dir", tmp_path / "data")
    return FREPJDatasetImporter(hf_dataset_name="frepj", raw_files_from=mode, show_progress=False, **fields)


def _seed(importer, names=NAMES, *, data=None):
    """Put tables in ``sidecar_dir`` as an earlier run left them; ``data`` for bytes that fail the md5."""
    importer.sidecar_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (importer.sidecar_dir / name).write_bytes(TABLES[name] if data is None else data)


def _on_disk(importer) -> dict:
    """``{file name: bytes}`` of what ``sidecar_dir`` holds directly: the tables, and anything left beside them."""
    if not importer.sidecar_dir.exists():
        return {}
    return {path.name: path.read_bytes() for path in sorted(importer.sidecar_dir.iterdir()) if path.is_file()}


def _identity(importer, names=NAMES) -> dict:
    """What tells a rewritten file from an untouched one: a rename gives it a new inode, a write a new mtime."""
    stats = {name: (importer.sidecar_dir / name).stat() for name in names}
    return {name: (stat.st_ino, stat.st_mtime_ns) for name, stat in stats.items()}


def _expected_sidecars(importer) -> dict:
    return {
        **{name: importer.sidecar_dir / name for name in NAMES},
        frepj_tables.CROSSWALK_SIDECAR_KEY: CROSSWALK,
    }


def _watch_renames(monkeypatch, importer) -> list:
    """Record ``(staged name, table name, md5 of what is renamed, whether the name was free)`` for ``sidecar_dir``.

    ``os.replace`` is the whole process's: only a rename INTO ``sidecar_dir`` is the
    importer's, and every other one (the Hub double moves its downloads into place) is
    passed through untouched.
    """
    renames = []
    real_replace = os.replace

    def replace(source, destination):
        source, destination = Path(source), Path(destination)
        if destination.parent == importer.sidecar_dir:
            staged = hashlib.md5(source.read_bytes()).hexdigest()
            renames.append((source.name, destination.name, staged, not destination.exists()))
        real_replace(source, destination)

    monkeypatch.setattr(frepj_importer.os, "replace", replace)
    return renames


# --- The backup serves -------------------------------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_missing_tables_come_from_the_backup_and_figshare_is_never_asked(tmp_path, hub, figshare, log, mode):
    importer = _importer(tmp_path, hub, mode=mode, hf_token=FAKE_TOKEN)

    sidecars = importer.ensure_sidecars()

    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES, "each table under its own name, and nothing beside them"
    assert importer.missing_sidecars() == [], "each passes the md5 gate the pre-flight and every later run apply"
    assert [(call.function, call.filename, call.outcome) for call in hub.calls] == [
        (DOWNLOAD, f"frepj/{name}", "written") for name in NAMES
    ]
    assert {call.token for call in hub.calls} == {FAKE_TOKEN}, "asked as the importer's account"
    assert {call.revision for call in hub.calls} == {hub.revision}
    assert (figshare.managers, figshare.asked) == ([], []), "not even a download manager was built"
    assert _said(log, logging.WARNING) == []
    assert len(_said(log, logging.INFO, "from the backup")) == 3, "one line per table says where it came from"


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_backup_copies_are_kept_apart_from_the_tables(tmp_path, hub, figshare, mode):
    """``sidecar_dir`` stays exactly the verified tables: the copies the Hub served live with the other backup files."""
    importer = _importer(tmp_path, hub, mode=mode)

    importer.ensure_sidecars()

    for name in NAMES:
        entry = hub.entry(f"frepj/{name}")
        copy = importer.backup_dir / entry.sha256[:16] / entry.path
        assert copy.read_bytes() == TABLES[name]
    assert [path.name for path in importer.sidecar_dir.iterdir() if path.is_dir()] == []


@pytest.mark.parametrize("mode", BACKUP_MODES)
@pytest.mark.parametrize("state", ["absent", "failing its md5"])
def test_only_the_missing_tables_are_fetched(tmp_path, hub, figshare, mode, state):
    """Missing is what the md5 gate calls missing: a table that is not there, or one whose bytes drifted."""
    importer = _importer(tmp_path, hub, mode=mode)
    _seed(importer, ["Table_S1.csv", "Table_S4.csv"])
    if state == "failing its md5":
        _seed(importer, ["Table_S3.csv"], data=b"a truncated copy")
    kept = _identity(importer, ["Table_S1.csv", "Table_S4.csv"])

    sidecars = importer.ensure_sidecars()

    assert [call.filename for call in hub.calls] == ["frepj/Table_S3.csv"]
    assert figshare.managers == []
    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES
    assert _identity(importer, ["Table_S1.csv", "Table_S4.csv"]) == kept, "a verified table is never rewritten"


@pytest.mark.parametrize("mode", BACKUP_MODES)
@pytest.mark.parametrize("force_download", [False, True], ids=["plain", "refresh=redownload"])
def test_with_every_table_verified_the_hub_is_not_asked_at_all(tmp_path, hub, figshare, mode, force_download):
    """The run every build after the first makes: no request anywhere, no byte written."""
    importer = _importer(tmp_path, hub, mode=mode, force_download=force_download)
    _seed(importer)
    kept = _identity(importer)

    sidecars = importer.ensure_sidecars()

    assert hub.calls == []
    assert figshare.managers == []
    assert sidecars == _expected_sidecars(importer)
    assert _identity(importer) == kept
    assert not importer.raw_dir.exists(), "nothing was fetched, so no backup directory was made either"


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_table_lost_from_sidecar_dir_is_restored_from_the_copy_on_disk_without_a_request(tmp_path, hub, figshare, mode):
    importer = _importer(tmp_path, hub, mode=mode)
    importer.ensure_sidecars()
    (importer.sidecar_dir / "Table_S3.csv").unlink()
    hub.calls.clear()
    hub.fail(GATED)

    _importer(tmp_path, hub, mode=mode).ensure_sidecars()

    assert hub.calls == [], "the verified backup copy is the file: the Hub has nothing to add"
    assert _on_disk(importer) == TABLES
    assert figshare.managers == []


@pytest.mark.parametrize("seeded", [(), ("Table_S1.csv",), tuple(NAMES)], ids=["none", "one", "all"])
def test_under_backup_only_the_code_that_downloads_from_figshare_is_not_even_reached(tmp_path, hub, monkeypatch, seeded):
    """The mode promises that no request reaches a publisher; the surest way to keep it is not to go there."""
    monkeypatch.setattr(
        frepj_tables, "ensure_frepj_tables", lambda *args, **kwargs: pytest.fail("backup_only reached the figshare fetch")
    )
    importer = _importer(tmp_path, hub, mode="backup_only")
    _seed(importer, seeded)

    assert importer.ensure_sidecars() == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_relative_data_dir_works_as_it_does_for_figshare(tmp_path, hub, figshare, monkeypatch, mode):
    """``data_dir`` is made absolute nowhere, and ``data/planktonzilla`` is how most builds spell it."""
    monkeypatch.chdir(tmp_path)
    importer = _importer(tmp_path, hub, mode=mode, data_dir=Path("data") / "build")
    assert not importer.sidecar_dir.is_absolute()

    sidecars = importer.ensure_sidecars()

    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES
    assert (tmp_path / "data" / "build" / frepj_tables.TABLES_DIRNAME / "Table_S3.csv").read_bytes() == TABLES["Table_S3.csv"]
    assert figshare.managers == []


# --- The copy into sidecar_dir -----------------------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_table_reaches_its_name_whole_and_verified_by_a_rename(tmp_path, hub, figshare, monkeypatch, mode):
    """Staged beside its destination, checked there, then renamed: the name never holds half a table."""
    importer = _importer(tmp_path, hub, mode=mode)
    renames = _watch_renames(monkeypatch, importer)

    importer.ensure_sidecars()

    # What takes the name is the whole table, already carrying its md5.
    assert renames == [(f"{table['name']}.part", table["name"], table["md5"], True) for table in MANIFEST]
    assert _on_disk(importer) == TABLES, "and no staged copy is left behind"


@pytest.mark.parametrize("mode", BACKUP_MODES)
@pytest.mark.parametrize("before", [None, b"a truncated copy"], ids=["nothing there", "a drifted table there"])
def test_a_copy_that_fails_leaves_no_partial_table_and_is_not_taken_for_a_failure_of_the_backup(
    tmp_path, hub, figshare, monkeypatch, mode, before
):
    """A full disk is raised as it is: figshare could not write there either, and must not be asked to."""
    importer = _importer(tmp_path, hub, mode=mode)
    if before is not None:
        _seed(importer, ["Table_S1.csv"], data=before)

    def copyfile(source, destination):
        assert Path(destination).parent == importer.sidecar_dir, "the one copy this run makes"
        Path(destination).write_bytes(Path(source).read_bytes()[:10])
        raise local_fault(errno.ENOSPC)

    monkeypatch.setattr(frepj_importer.shutil, "copyfile", copyfile)

    with pytest.raises(OSError) as raised:
        importer.ensure_sidecars()

    assert raised.value.errno == errno.ENOSPC
    assert _on_disk(importer) == ({} if before is None else {"Table_S1.csv": before}), "the name holds what it held before"
    assert figshare.managers == []


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_staged_copy_left_by_a_killed_run_is_replaced_and_removed(tmp_path, hub, figshare, mode):
    importer = _importer(tmp_path, hub, mode=mode)
    importer.sidecar_dir.mkdir(parents=True)
    (importer.sidecar_dir / "Table_S3.csv.part").write_bytes(b"half a tab")

    importer.ensure_sidecars()

    assert _on_disk(importer) == TABLES


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_a_disk_that_fills_while_the_backup_is_fetched_is_no_reason_to_ask_figshare(tmp_path, hub, figshare, mode):
    importer = _importer(tmp_path, hub, mode=mode)
    hub.fail(local_fault(errno.ENOSPC), on=DOWNLOAD)

    with pytest.raises(OSError) as raised:
        importer.ensure_sidecars()

    assert raised.value.errno == errno.ENOSPC
    assert figshare.managers == []
    assert _on_disk(importer) == {}


# --- The md5 gate ------------------------------------------------------------------------


def _disagreeing(hub) -> bytes:
    """The backup holds, and pins, another file for Table_S3 than the one the md5 names."""
    other = b"ID,Sampling site,Sampling date\n1,elsewhere,2020.01.01\n"
    hub.add("frepj/Table_S3.csv", other, origin=URLS["Table_S3.csv"], route="sidecar", small=True)
    return other


def test_a_backup_copy_that_fails_the_md5_gate_is_removed_and_figshare_serves_the_table(
    tmp_path, hub, figshare, monkeypatch, log
):
    """The sha256 says it is the file the backup pins; the md5 says it is not the table. The md5 decides."""
    _disagreeing(hub)
    importer = _importer(tmp_path, hub)
    renames = _watch_renames(monkeypatch, importer)

    sidecars = importer.ensure_sidecars()

    assert [name for _, name, _, _ in renames] == ["Table_S1.csv", "Table_S4.csv"], (
        "the copy that failed the gate never took the table's name"
    )
    assert figshare.asked == [URLS["Table_S3.csv"]], "figshare serves the one table the backup could not"
    assert _on_disk(importer) == TABLES, "the staged copy is gone, and the table is the md5-pinned one"
    assert sidecars == _expected_sidecars(importer)
    [warning] = _said(log, logging.WARNING)
    assert "frepj/Table_S3.csv" in warning and "«Table_S3.csv»" in warning
    assert MANIFEST[1]["md5"] in warning
    assert warning.endswith("Taking it from its publisher instead.")


@pytest.mark.parametrize("before", [None, b"a truncated copy"], ids=["nothing there", "a drifted table there"])
def test_under_backup_only_a_backup_copy_that_fails_the_md5_gate_is_an_error(tmp_path, hub, figshare, before):
    _disagreeing(hub)
    importer = _importer(tmp_path, hub, mode="backup_only")
    if before is not None:
        _seed(importer, ["Table_S3.csv"], data=before)

    with pytest.raises(RuntimeError) as refused:
        importer.ensure_sidecars()

    message = str(refused.value)
    assert message.startswith("«frepj»: ")
    assert "«Table_S3.csv»" in message and "frepj/Table_S3.csv" in message, "the table, and the file of the backup"
    assert f"md5 {MANIFEST[1]['md5']}" in message and "disagree" in message, "the reason"
    assert "raw_files_from=backup_only forbids" in message
    assert "raw_files_from=backup " in message and "raw_files_from=origin" in message, "the remedy"
    assert figshare.managers == []
    on_disk = _on_disk(importer)
    first_table = on_disk.pop("Table_S1.csv")
    assert first_table == TABLES["Table_S1.csv"], "the table before it was served"
    assert on_disk == ({} if before is None else {"Table_S3.csv": before}), "no failed copy under the name or beside it"


# --- The backup refuses, or cannot be reached --------------------------------------------


@pytest.mark.parametrize("failure", [GATED, UNREACHABLE], ids=["gated", "unreachable"])
def test_when_the_backup_is_out_of_reach_figshare_serves_the_tables_by_the_call_it_always_got(
    tmp_path, hub, figshare, log, failure
):
    importer = _importer(tmp_path, hub, hf_token=FAKE_TOKEN)
    hub.fail(failure)

    sidecars = importer.ensure_sidecars()

    assert len(hub.calls) == 1, "one refusal answers for the three tables: the Hub is not asked once per table"
    assert figshare.asked == [URLS[name] for name in NAMES]
    [manager] = figshare.managers
    config = manager["download_config"]
    assert (manager["base_path"], manager["data_dir"]) == (str(importer.sidecar_dir), importer.sidecar_dir)
    assert Path(config.cache_dir) == importer.sidecar_dir / ".download_cache"
    assert (config.force_download, config.num_proc) == (True, 1)
    assert config.storage_options["client_kwargs"]["headers"]["User-Agent"] == importer.http_user_agent
    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES

    [warning] = _said(log, logging.WARNING)
    assert "frepj/Table_S1.csv" in warning and "Taking it from its publisher instead." in warning
    assert ("gated" in warning) is (failure is GATED)
    assert warning.endswith("Set raw_files_from=origin to skip the backup.") is (failure is GATED)
    assert len(_said(log, logging.INFO, "Taking it from its publisher instead.")) == 2, "the other two say so quietly"
    assert FAKE_TOKEN not in log.text


@pytest.mark.parametrize("failure", [GATED, UNREACHABLE], ids=["gated", "unreachable"])
def test_under_backup_only_a_backup_out_of_reach_is_an_error_and_figshare_is_not_asked(tmp_path, hub, figshare, failure):
    importer = _importer(tmp_path, hub, mode="backup_only", hf_token=FAKE_TOKEN)
    hub.fail(failure)

    with pytest.raises(RuntimeError) as refused:
        importer.ensure_sidecars()

    message = str(refused.value)
    assert FAKE_TOKEN not in message
    assert message.startswith("«frepj»: ")
    assert "frepj/Table_S1.csv" in message, "the table"
    assert ("gated" if failure is GATED else "could not be reached") in message, "the reason"
    assert "raw_files_from=backup_only forbids" in message
    assert "raw_files_from=backup " in message and "raw_files_from=origin" in message, "the remedy"
    assert len(hub.calls) == 1
    assert figshare.managers == []
    assert _on_disk(importer) == {}


def test_a_table_the_hub_lost_is_figshares_and_the_other_two_still_come_from_the_backup(tmp_path, hub, figshare, log):
    """A missing file says nothing about the next one, unlike a refusal."""
    hub.remove("frepj/Table_S1.csv")
    importer = _importer(tmp_path, hub)

    importer.ensure_sidecars()

    assert [(call.filename, call.outcome) for call in hub.calls] == [
        ("frepj/Table_S1.csv", "raised"),
        ("frepj/Table_S3.csv", "written"),
        ("frepj/Table_S4.csv", "written"),
    ]
    assert figshare.asked == [URLS["Table_S1.csv"]]
    assert _on_disk(importer) == TABLES
    assert len(_said(log, logging.WARNING, "Taking it from its publisher instead.")) == 1


def test_when_figshare_fails_too_the_error_is_the_one_it_always_was(tmp_path, hub, monkeypatch):
    """Every URL, md5 and destination, so that the tables can be placed by hand."""
    hub.fail(GATED)
    Figshare({url: ConnectionError("host unreachable") for url in URLS.values()}).install(monkeypatch)
    importer = _importer(tmp_path, hub)

    with pytest.raises(RuntimeError, match="could not obtain its md5-pinned sidecar tables") as failed:
        importer.ensure_sidecars()

    assert isinstance(failed.value.__cause__, ConnectionError)
    for table in MANIFEST:
        assert table["url"] in str(failed.value) and table["md5"] in str(failed.value)
    assert str(importer.sidecar_dir) in str(failed.value)


# --- A table the pins do not hold --------------------------------------------------------


def _without_table_s3(monkeypatch) -> FakeHub:
    """A backup made before Table_S3 was a sidecar: its pins hold the other two."""
    hub = FakeHub().install(monkeypatch)
    for name in ("Table_S1.csv", "Table_S4.csv"):
        hub.add(f"frepj/{name}", TABLES[name], origin=URLS[name], route="sidecar", small=True)
    return hub


def test_a_table_the_pins_do_not_hold_comes_from_figshare(tmp_path, figshare, monkeypatch, log):
    hub = _without_table_s3(monkeypatch)
    importer = _importer(tmp_path, hub)

    sidecars = importer.ensure_sidecars()

    assert [call.filename for call in hub.calls] == ["frepj/Table_S1.csv", "frepj/Table_S4.csv"]
    assert figshare.asked == [URLS["Table_S3.csv"]]
    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES
    assert _said(log, logging.WARNING) == [], "nothing went wrong: the backup never held it"
    assert _said(log, logging.INFO, "not in the backup pins") == [
        f"«frepj»: «Table_S3.csv» ({URLS['Table_S3.csv']}) is not in the backup pins ({importer.backup.description}): "
        "taking it from the publisher."
    ]


def test_under_backup_only_a_table_the_pins_do_not_hold_is_an_error_before_anything_is_fetched(tmp_path, figshare, monkeypatch):
    hub = _without_table_s3(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only")

    with pytest.raises(RuntimeError) as refused:
        importer.ensure_sidecars()

    message = str(refused.value)
    assert message.startswith("«frepj»: «Table_S3.csv»")
    assert URLS["Table_S3.csv"] in message and "is not in the backup pins" in message
    assert "raw_files_from=backup_only forbids" in message
    assert "raw_files_from=backup " in message and "raw_files_from=origin" in message
    assert "Table_S1.csv" not in message, "only the table that is the problem is named"
    assert hub.calls == [], "no request can change that answer, so none is made"
    assert figshare.managers == []
    assert _on_disk(importer) == {}

    # Placed by hand, it is the table: the mode forbids a request, not a file.
    _seed(importer, ["Table_S3.csv"])
    assert importer.ensure_sidecars() == _expected_sidecars(importer)
    assert figshare.managers == []


# --- Origin, and an importer with no backup ----------------------------------------------


def _publisher_only(tmp_path, hub, which):
    if which == "origin":
        return _importer(tmp_path, hub, mode="origin")
    return _importer(tmp_path)


@pytest.mark.parametrize("which", ["origin", "no backup_source"])
def test_without_a_backup_in_use_the_tables_come_from_figshare_exactly_as_before(tmp_path, hub, figshare, log, which):
    importer = _publisher_only(tmp_path, hub, which)
    assert importer.backup is None
    _seed(importer, ["Table_S1.csv"])

    sidecars = importer.ensure_sidecars()

    assert hub.calls == []
    assert figshare.asked == [URLS["Table_S3.csv"], URLS["Table_S4.csv"]], "only the misses, in the manifest's order"
    [manager] = figshare.managers
    assert set(manager) == {"base_path", "data_dir", "download_config"}
    assert (manager["base_path"], manager["data_dir"]) == (str(importer.sidecar_dir), importer.sidecar_dir)
    config = manager["download_config"]
    assert Path(config.cache_dir) == importer.sidecar_dir / ".download_cache"
    assert (config.force_download, config.resume_download, config.max_retries, config.num_proc) == (True, True, 5, 1)
    assert sidecars == _expected_sidecars(importer)
    assert _on_disk(importer) == TABLES
    assert not importer.backup_dir.exists()
    assert _said(log, logging.WARNING) == []
    assert _said(log, logging.INFO, "backup") == [], "nothing is said of a backup that is not in use"


@pytest.mark.parametrize("which", ["origin", "no backup_source"])
def test_without_a_backup_in_use_the_targets_and_the_probes_are_the_ones_before(tmp_path, hub, monkeypatch, which):
    importer = _publisher_only(tmp_path, hub, which)
    probes = Probes().install(monkeypatch)
    expected = [*(("url", URLS[name]) for name in NAMES), ("bundled", str(CROSSWALK))]

    assert importer.sidecar_targets() == expected
    assert importer.download_targets() == [("url", ARCHIVE_URL), *expected]

    results = importer.probe_downloads()

    assert results[:4] == [probes.result("url", url) for url in (ARCHIVE_URL, *URLS.values())]
    assert (results[4].kind, results[4].location, results[4].ok) == ("bundled", str(CROSSWALK), True)
    assert probes.asked == [("url", url) for url in (ARCHIVE_URL, *URLS.values())]
    assert hub.calls == []


def test_the_crosswalk_is_checked_before_the_backup_is_asked(tmp_path, hub, figshare, monkeypatch):
    """A broken checkout is no fetch's to repair, whichever route the tables take."""
    monkeypatch.setattr(FREPJDatasetImporter, "CROSSWALK_PATH", tmp_path / "gone" / "frepj_site_crosswalk.csv")

    with pytest.raises(FileNotFoundError, match=r"frepj_site_crosswalk\.csv.*git checkout"):
        _importer(tmp_path, hub).ensure_sidecars()

    assert hub.calls == []


# --- The pre-flight: targets and probes --------------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_each_pinned_table_is_listed_as_its_backup_copy_with_figshare_as_its_fallback(tmp_path, hub, mode):
    importer = _importer(tmp_path, hub, mode=mode)
    entries = [hub.entry(f"frepj/{name}") for name in NAMES]

    assert importer.sidecar_targets() == [
        *(("backup", importer.backup.url(entry)) for entry in entries),
        ("bundled", str(CROSSWALK)),
    ]
    assert [importer.backup_fallback_targets(entry) for entry in entries] == [[("url", URLS[name])] for name in NAMES]
    assert importer.download_targets() == [importer.target_for(ARCHIVE_URL), *importer.sidecar_targets()]
    assert importer.download_targets()[0][0] == "backup"
    assert hub.calls == [], "listing asks nothing"


def test_a_table_the_pins_do_not_hold_stays_a_figshare_target(tmp_path, monkeypatch):
    hub = _without_table_s3(monkeypatch)
    importer = _importer(tmp_path, hub)

    assert importer.sidecar_targets() == [
        ("backup", importer.backup.url(hub.entry("frepj/Table_S1.csv"))),
        ("url", URLS["Table_S3.csv"]),
        ("backup", importer.backup.url(hub.entry("frepj/Table_S4.csv"))),
        ("bundled", str(CROSSWALK)),
    ]


def test_what_a_run_would_fetch_does_not_depend_on_the_route(tmp_path, hub):
    """``missing_sidecars`` is about the disk; the route only says where a missing one comes from."""
    importers = [_importer(tmp_path, hub, mode=mode) for mode in ("backup", "backup_only", "origin")]
    _seed(importers[0], ["Table_S1.csv"])

    for importer in importers:
        assert importer.missing_sidecars() == [importer.sidecar_dir / "Table_S3.csv", importer.sidecar_dir / "Table_S4.csv"]


def test_the_real_config_lists_the_three_tables_the_packaged_pins_hold(tmp_path, monkeypatch):
    """The real manifest against the committed pins: every table is pinned under its own figshare URL."""
    monkeypatch.setattr(FREPJDatasetImporter, "SIDECAR_MANIFEST", frepj_tables.FREPJ_TABLE_MANIFEST)
    monkeypatch.setattr(FREPJDatasetImporter, "CROSSWALK_PATH", frepj_tables.DEFAULT_CROSSWALK_PATH)
    with_backup = compose_importer("frepj", tmp_path)
    without = compose_importer("frepj", tmp_path, raw_files_from="origin")

    tables = with_backup.sidecar_targets()[:-1]
    assert [kind for kind, _ in tables] == ["backup"] * 3
    for (_, location), table in zip(tables, frepj_tables.FREPJ_TABLE_MANIFEST):
        entry = with_backup.backup.for_origin(table["url"])
        assert (entry.name, entry.route, entry.size) == (table["name"], "sidecar", table["size"])
        assert location == with_backup.backup.url(entry)
        assert with_backup.backup_fallback_targets(entry) == [("url", table["url"])]
    crosswalk = ("bundled", str(frepj_tables.DEFAULT_CROSSWALK_PATH))
    assert with_backup.sidecar_targets()[-1] == without.sidecar_targets()[-1] == crosswalk, "whatever the route"

    assert without.sidecar_targets()[:-1] == [("url", table["url"]) for table in frepj_tables.FREPJ_TABLE_MANIFEST]
    archive = with_backup.target_for(frepj_layout.DOWNLOAD_URL)
    assert archive[0] == "backup"
    assert with_backup.download_targets() == [archive, *with_backup.sidecar_targets()]
    assert without.download_targets() == [("url", frepj_layout.DOWNLOAD_URL), *without.sidecar_targets()]


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_preflight_asks_the_hub_about_the_archive_and_each_table(tmp_path, hub, monkeypatch, mode):
    importer = _importer(tmp_path, hub, mode=mode, hf_token=FAKE_TOKEN)
    probes = Probes().install(monkeypatch)

    *from_backup, crosswalk = importer.probe_downloads()

    paths = ["frepj/Zooplankton_images.zip", *(f"frepj/{name}" for name in NAMES)]
    assert [(result.kind, result.location, result.ok, result.size, result.warning) for result in from_backup] == [
        ("backup", importer.backup.url(hub.entry(path)), True, hub.entry(path).size, None) for path in paths
    ]
    assert "sha256 confirmed by the Hub" in from_backup[0].detail
    assert all("size confirmed by the Hub" in result.detail for result in from_backup[1:]), "plain git files"
    assert (crosswalk.kind, crosswalk.location, crosswalk.ok) == ("bundled", str(CROSSWALK), True)
    assert [(call.function, call.filename, call.token) for call in hub.calls] == [
        (METADATA, path, FAKE_TOKEN) for path in paths
    ]
    assert probes.asked == [], "figshare is not asked about files the run does not take from it"
    assert not importer.data_dir.exists(), "a pre-flight leaves nothing on disk"


def test_when_the_repo_refuses_the_preflight_probes_figshare_instead(tmp_path, hub, monkeypatch):
    importer = _importer(tmp_path, hub)
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    backup, *publisher, crosswalk = importer.probe_downloads()

    assert len(hub.calls) == 1, "asked once: the answer is the same for every file of the repo"
    assert (backup.kind, backup.location, backup.ok, backup.size) == (
        "backup",
        f"https://huggingface.co/datasets/{hub.repo_id}",
        True,
        None,
    )
    assert backup.warning == (
        f"unavailable - {backup.detail}; a real run takes this source's files from their publisher(s) instead"
    )
    urls = [ARCHIVE_URL, *URLS.values()]
    assert publisher == [probes.result("url", url) for url in urls]
    assert probes.asked == [("url", url) for url in urls]
    assert (crosswalk.kind, crosswalk.ok) == ("bundled", True)


def test_a_table_figshare_no_longer_serves_blocks_when_the_repo_refuses(tmp_path, hub, monkeypatch):
    importer = _importer(tmp_path, hub)
    hub.fail(UNREACHABLE)
    probes = Probes(down={URLS["Table_S4.csv"]}).install(monkeypatch)

    backup, *publisher, _ = importer.probe_downloads()

    assert backup.ok and backup.warning
    assert [result.ok for result in publisher] == [True, True, True, False]
    assert publisher[3] == probes.result("url", URLS["Table_S4.csv"])


def test_under_backup_only_a_refused_repo_fails_every_backup_target_and_figshare_is_not_probed(tmp_path, hub, monkeypatch):
    importer = _importer(tmp_path, hub, mode="backup_only")
    hub.fail(GATED)
    probes = Probes().install(monkeypatch)

    *from_backup, crosswalk = importer.probe_downloads()

    assert len(hub.calls) == 1
    assert probes.asked == []
    assert [(result.kind, result.location) for result in from_backup] == importer.download_targets()[:4]
    assert not any(result.ok for result in from_backup)
    assert all("gated" in result.detail and result.size is None for result in from_backup)
    assert (crosswalk.kind, crosswalk.ok) == ("bundled", True), "the crosswalk ships with the package"


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_preflight_reports_a_table_the_hub_lost_by_what_the_run_would_do(tmp_path, hub, monkeypatch, mode):
    importer = _importer(tmp_path, hub, mode=mode)
    hub.fail(MISSING, path="frepj/Table_S3.csv")
    probes = Probes().install(monkeypatch)

    results = importer.probe_downloads()

    lost = next(result for result in results if result.location == importer.backup.url(hub.entry("frepj/Table_S3.csv")))
    if mode == "backup":
        assert (lost.ok, lost.size) == (True, None)
        assert lost.warning == f"unavailable - {lost.detail}; a real run takes this file from its publisher instead"
        assert results[results.index(lost) + 1] == probes.result("url", URLS["Table_S3.csv"]), "its fallback follows it"
        assert probes.asked == [("url", URLS["Table_S3.csv"])]
    else:
        assert (lost.ok, lost.warning) == (False, None)
        assert probes.asked == []
    assert len(hub.probes) == 4, "a file-level failure says nothing about the next file"


def test_under_backup_only_the_preflight_fails_a_table_the_pins_do_not_hold_without_probing_it(tmp_path, monkeypatch):
    """The pre-flight must not call reachable a table the run refuses."""
    hub = _without_table_s3(monkeypatch)
    probes = Probes().install(monkeypatch)
    importer = _importer(tmp_path, hub, mode="backup_only", download_uris=None)

    first, unpinned, last, crosswalk = importer.probe_downloads()

    assert (first.kind, first.ok, last.kind, last.ok) == ("backup", True, "backup", True)
    assert unpinned == di.ProbeResult(
        kind="url",
        location=URLS["Table_S3.csv"],
        ok=False,
        detail="not in the backup pins; raw_files_from=backup_only forbids taking it from the publisher",
    )
    assert probes.asked == []
    assert crosswalk.ok


# --- The archive -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BACKUP_MODES)
def test_the_archive_comes_from_the_backup_through_the_base_class(tmp_path, hub, monkeypatch, mode):
    """A plain ``download_uris`` file: nothing of FREPJ's own stands between it and the base class's route."""
    assert FREPJDatasetImporter._download_and_extract is di.DatasetImporter._download_and_extract
    publisher = Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub, mode=mode)
    archive = hub.entry("frepj/Zooplankton_images.zip")

    importer._download_and_extract()

    copy = os.path.abspath(importer.backup_dir / archive.sha256[:16] / archive.path)
    assert publisher.download_calls == [], "the publisher's DownloadManager.download is not called"
    assert publisher.extract_calls == [copy]
    assert importer.extracted_dirs == copy, "a bare URL gives a bare path, which _prepare_imagefolder joins onto"
    assert Path(copy).read_bytes() == hub.files[archive.path]
    assert [(call.function, call.filename, call.outcome) for call in hub.calls] == [(DOWNLOAD, archive.path, "written")]


def test_the_archive_and_the_tables_share_one_backup_directory_and_one_pruning(tmp_path, hub, figshare, monkeypatch):
    """Both are backup copies of this source: a superseded pin of either is cleared from the same place, once."""
    Publisher().install(monkeypatch, extract=False)
    importer = _importer(tmp_path, hub)
    stale = importer.backup_dir / ("0" * 16)
    (stale / "frepj").mkdir(parents=True)
    (stale / "frepj" / "Table_S1.csv").write_bytes(b"the table of an earlier pin")
    pruned = []
    real_prune = source_backup.prune_backup_copies

    def prune(backup, directory):
        pruned.append(Path(directory))
        return real_prune(backup, directory)

    monkeypatch.setattr(source_backup, "prune_backup_copies", prune)

    importer.ensure_sidecars()
    importer._download_and_extract()

    assert pruned == [importer.backup_dir]
    assert not stale.exists()
    kept = sorted(path.name for path in importer.backup_dir.iterdir())
    assert kept == sorted(entry.sha256[:16] for entry in importer.backup.entries), "the archive's copy and the three tables'"
