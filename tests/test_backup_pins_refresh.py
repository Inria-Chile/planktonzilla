"""
(c) Inria

The pins a build reads, kept in step with the backup: ``pz_backup_sources`` and
``update_pins``.

A build takes its raw files from the Hub backup through pins: for every source, the
files of ONE commit, by size and sha256 (``source_backup``). ``pz_backup_sources`` is
what changes the backup, so it is also what says whether the pins still describe it and,
when asked, derives them again. These tests pin:

  (a) what is derived: the pins of the manifest the run uploaded, at the commit that
      followed, written byte for byte as ``render_backup_pins`` renders them;
  (b) what every pushing run reports: the pins are current, or stale and how to refresh
      them; a commit that moves the revision and no file leaves them current; and a
      source the backup holds as a copy made by hand is one no build takes from it;
  (c) the guards: nothing is written for a run that makes no commit, after a source
      failed, or when the commit does not hold what the manifest says; and the packaged
      file, the one every build reads, is neither pointed at another repo nor made to
      lose a source;
  (d) that the packaged file is never touched by a run that did not ask for it.

The Hub is the in-memory ``FakeApi`` of ``test_backup_sources.py``. No test writes the
packaged pins: where a run must write "the packaged file", a stand-in under ``tmp_path``
takes its place.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import traceback
from pathlib import Path

import pytest
import requests
from huggingface_hub import CommitOperationAdd

from planktonzilla.dataset_import import source_backup
from planktonzilla.planktonzilla_dataset import backup_sources as bs

from .backup_doubles import SIGNED_URL, SIGNED_URL_SECRETS
from .test_backup_sources import FakeApi, FakeImporter, _cfg, _compose, _with_importers, _zip_bytes, recording_api

REPO = "project-oceania/raw-plankton-datasets"
THE_PACKAGED_PINS = Path(source_backup.__file__).parent / "raw_backup_pins.json"

# Two sources: one archive each (in LFS on the Hub, so listed with its sha256) and, for
# whoi, a small text file (a plain git blob, listed with its git id only).
WHOI = {"2006.zip": _zip_bytes({"a.png": b"1"}), "notes.csv": b"id,label\n1,diatom\n"}
ZOOLAKE = {"data.zip": _zip_bytes({"z.png": b"22"})}


# --- Helpers ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def the_packaged_pins_are_never_written(monkeypatch):
    """No test here may write the pins file of the package, by design or by mistake.

    The writer is made to refuse that one path before it opens it, and the file is
    compared with what it was once the test is over.
    """
    before = THE_PACKAGED_PINS.read_bytes()
    write = bs._write_text

    def guarded(path, text):
        assert Path(path).resolve() != THE_PACKAGED_PINS.resolve(), "a test is about to write the packaged pins"
        write(path, text)

    monkeypatch.setattr(bs, "_write_text", guarded)
    yield
    assert THE_PACKAGED_PINS.read_bytes() == before


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    """A stand-in for the pins file every build reads: where a run without ``pins_path`` reads and writes."""
    path = tmp_path / "package" / "raw_backup_pins.json"
    monkeypatch.setattr(source_backup, "DEFAULT_PINS_PATH", path)
    return path


@pytest.fixture
def info(caplog):
    caplog.set_level(logging.INFO, logger=bs.__name__)
    return caplog


PUBLISHER = "https://publisher.example"


def _publishers(tmp_path, monkeypatch, by_hand=(), **sources):
    """One stand-in importer per source, whose publisher serves the files given as ``{file name: bytes}``.

    Each file is a download from an address of its own, ``PUBLISHER/<source>/<file name>``, read from the
    folder this returns. A source named in ``by_hand`` is backed up from copies supplied by hand instead
    (``manual_download_local_file_names``): the same files, recorded without an address.
    """
    folder = tmp_path / "publishers"
    importers = {}
    for name, files in sources.items():
        for file_name, data in files.items():
            path = folder / name / file_name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if name in by_hand:
            targets = [("file", str(folder / name / file_name)) for file_name in files]
        else:
            targets = [("url", f"{PUBLISHER}/{name}/{file_name}") for file_name in files]
        importers[name] = FakeImporter(tmp_path, targets=targets)
    _with_importers(monkeypatch, importers)

    def obtain_url(url, staging, **_):
        # What the real one does with a download it finds complete on disk: stage it, record its address.
        staged = bs.stage_file(folder / url.removeprefix(f"{PUBLISHER}/"), staging)
        return bs.BackupFile(staged.name, staged, url, "download")

    monkeypatch.setattr(bs, "obtain_url", obtain_url)
    return folder


def _publish_again(path, data):
    """A publisher replaces a file: a new file under the old name, never the old one edited in place."""
    path.unlink()
    path.write_bytes(data)


def _pushing(tmp_path, names=("whoi", "zoolake"), **settings):
    return _cfg(tmp_path, list(names), push_to_hub=True, **settings)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _pins_of(api, revision=None):
    """The pins of what ``api`` holds, by the build's own function: from the manifest uploaded, at the head commit."""
    manifest = api.files["manifest.json"]
    return source_backup.pins_from_manifest(
        json.loads(manifest), manifest_sha256=_sha256(manifest), revision=revision or api.head
    )


def _tree_checks(api):
    """The listings made AT a commit: only the check of the pins against the repo asks for one."""
    return [listing for listing in api.listings if listing[2] is not None]


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# --- (a) What is derived ------------------------------------------------------------------


def test_the_config_declares_the_pins_keys_and_asks_for_nothing(tmp_path):
    cfg = _compose("backup_sources", [f"data_dir={tmp_path}"])
    assert cfg.update_pins is False and cfg.pins_path is None
    # The repo the bare refresh command works on: a run on any other one is told to name it.
    assert cfg.repo_id == bs.DEFAULT_REPO_ID == REPO

    asked = _compose(
        "backup_sources", [f"data_dir={tmp_path}", "sources=[]", "update_pins=true", f"pins_path={tmp_path}/p.json"]
    )
    assert asked.update_pins is True and asked.pins_path == f"{tmp_path}/p.json" and list(asked.sources) == []


def test_update_pins_writes_the_pins_of_what_was_uploaded_at_the_commit_that_followed(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "out" / "pins.json"

    outcomes = bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=api)

    assert [outcome.split(":")[0] for outcome in outcomes.values()] == ["uploaded", "uploaded"]
    # The commit pinned is the one that FOLLOWED the upload of the manifest: the head, which holds it.
    assert api.commits[-1][1] == [("CommitOperationAdd", "README.md"), ("CommitOperationAdd", "manifest.json")]
    expected = _pins_of(api)
    assert expected["revision"] == api.head and re.fullmatch(r"[0-9a-f]{40}", api.head)
    assert pins_path.read_text(encoding="utf-8") == source_backup.render_backup_pins(expected)

    # What was written is what a build loads, and it describes the very bytes the commit holds.
    written = source_backup.load_backup_pins(pins_path)
    assert (written["repo_id"], written["revision"], list(written["sources"])) == (REPO, api.head, ["whoi", "zoolake"])
    assert written["manifest_sha256"] == _sha256(api.files["manifest.json"])
    held = {path: (len(data), _sha256(data)) for path, data in api.files.items() if "/" in path}
    assert held == {
        entry["path"]: (entry["size"], entry["sha256"]) for entries in written["sources"].values() for entry in entries
    }
    assert set(held) == {"whoi/2006.zip", "whoi/notes.csv", "zoolake/data.zip"}
    assert source_backup.source_backup(written, "zoolake").description == f"{REPO}@{api.head[:12]}"

    assert (
        f"Wrote the backup pins to {pins_path}: 3 file(s) of 2 source(s) in {REPO} at commit {api.head}. "
        "Commit the file for builds to read this state of the backup."
    ) in info.text
    # Held against the repo before they were written: one listing of the whole tree, at that commit.
    assert _tree_checks(api) == [(None, True, api.head)]


def test_the_refresh_command_derives_the_pins_from_the_hub_and_copies_nothing(tmp_path, monkeypatch, info):
    # `pz_backup_sources 'sources=[]' update_pins=true` is what every report tells the reader to run.
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path), api=api)
    commits, files = len(api.commits), dict(api.files)
    pins_path = tmp_path / "pins.json"
    collected = []
    monkeypatch.setattr(
        bs, "collect_source", lambda *args, **kwargs: collected.append(args) or pytest.fail("no source is copied")
    )

    outcomes = bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path)), api=api)

    assert outcomes == {} and collected == []
    assert len(api.commits) == commits and api.files == files, "nothing was uploaded: the manifest is the Hub's own"
    assert pins_path.read_text(encoding="utf-8") == source_backup.render_backup_pins(_pins_of(api))
    assert list(source_backup.load_backup_pins(pins_path)["sources"]) == ["whoi", "zoolake"]


def test_pins_that_already_say_it_are_not_written_again(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    cfg = _pushing(tmp_path, update_pins=True, pins_path=str(pins_path))
    bs.backup_sources(cfg, api=api)
    written = (pins_path.read_bytes(), pins_path.stat().st_mtime_ns)
    info.clear()

    bs.backup_sources(cfg, api=api)

    assert (pins_path.read_bytes(), pins_path.stat().st_mtime_ns) == written
    assert f"The backup pins ({pins_path}) already say exactly this: nothing written." in info.text
    assert "Wrote the backup pins" not in info.text


def test_without_a_path_the_pins_written_are_the_ones_every_build_reads(tmp_path, monkeypatch, info, packaged):
    _publishers(tmp_path, monkeypatch, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    assert not packaged.exists()

    bs.backup_sources(_pushing(tmp_path, ["zoolake"], update_pins=True), api=api)

    assert packaged.read_text(encoding="utf-8") == source_backup.render_backup_pins(_pins_of(api))
    assert f"Wrote the backup pins to {packaged}: 1 file(s) of 1 source(s)" in info.text
    assert source_backup.load_backup_pins() == _pins_of(api), "a build that names no pins file loads exactly these"


# --- (b) What every pushing run reports ---------------------------------------------------


def test_a_run_says_whether_the_pins_are_current_or_stale_and_how_to_refresh_them(tmp_path, monkeypatch, info):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    report = _pushing(tmp_path, pins_path=str(pins_path))
    how = (
        f"Builds keep reading what those pins name until they are refreshed: `pz_backup_sources 'sources=[]' "
        f"update_pins=true pins_path={pins_path}` derives them from the manifest on the Hub (it copies nothing), and "
        "the file is then committed."
    )

    # No pins yet: said, with the command; and a run that did not ask creates none.
    bs.backup_sources(report, api=api)
    assert f"The backup pins ({pins_path}) do not exist yet. {how}" in _warnings(info)
    assert not pins_path.exists() and _tree_checks(api) == []

    bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path), update_pins=True), api=api)
    written, pinned_at = pins_path.read_bytes(), api.head

    # Current: said once, at INFO, with nothing to do about it.
    info.clear()
    bs.backup_sources(report, api=api)
    assert (
        f"The backup pins ({pins_path}) are current: they name {REPO} and, for every source, the files of commit "
        f"{pinned_at[:12]} (pinned at {pinned_at[:12]})."
    ) in info.text
    assert _warnings(info) == [] and "update_pins" not in info.text

    # A publisher replaced a file and the run uploaded it: the pins still name the old one, and builds read the pins.
    _publish_again(publishers / "zoolake" / "data.zip", _zip_bytes({"z.png": b"22", "new.png": b"333"}))
    info.clear()
    outcomes = bs.backup_sources(report, api=api)
    assert outcomes["zoolake"].startswith("uploaded") and api.head != pinned_at
    assert f"The backup pins ({pins_path}) are STALE: the files of 1 source(s) changed (zoolake). {how}" in _warnings(info)
    assert pins_path.read_bytes() == written, "the run did not ask: the pins are as they were"
    assert _tree_checks(api) == [(None, True, pinned_at)], "and only the run that wrote them listed the tree"


def test_the_report_names_the_packaged_file_and_the_bare_command_when_no_path_is_given(tmp_path, monkeypatch, info, packaged):
    _publishers(tmp_path, monkeypatch, zoolake=ZOOLAKE)

    bs.backup_sources(_pushing(tmp_path, ["zoolake"]), api=FakeApi(tmp_path))

    [warning] = _warnings(info)
    assert warning.startswith(f"The backup pins ({packaged}) do not exist yet. ")
    assert "`pz_backup_sources 'sources=[]' update_pins=true` derives them" in warning and "pins_path" not in warning
    assert not packaged.exists()


def test_the_refresh_command_names_the_repo_of_a_run_that_was_not_on_the_default_one(tmp_path, monkeypatch, info):
    # Pasted without it, the command would work on the default repo, and write THAT repo's pins into this file.
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "mine.json"
    own = _pushing(tmp_path, repo_id="someone/their-own-backup", pins_path=str(pins_path))
    command = f"`pz_backup_sources 'sources=[]' update_pins=true repo_id=someone/their-own-backup pins_path={pins_path}`"

    bs.backup_sources(own, api=api)
    [warning] = _warnings(info)
    assert warning == (
        f"The backup pins ({pins_path}) do not exist yet. Builds keep reading what those pins name until they are "
        f"refreshed: {command} derives them from the manifest on the Hub (it copies nothing), and the file is then "
        "committed."
    )

    # The same command where a failed source put the refresh off.
    (publishers / "whoi" / "2006.zip").unlink()
    info.clear()
    with pytest.raises(RuntimeError, match=r"1 source\(s\) could not be backed up"):
        bs.backup_sources(own, api=api)
    [warning] = _warnings(info)
    assert warning.endswith(f"Once they pass, refresh the pins with {command}.")


def test_a_commit_that_moves_the_revision_and_no_file_leaves_the_pins_current(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=api)
    written, pinned_at = pins_path.read_bytes(), api.head

    # Someone edits the card on the Hub; the next run renders it again. Two commits, and not one file of a source in them.
    edit = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=b"A card edited on the Hub.\n")]
    api.create_commit(repo_id=REPO, repo_type="dataset", operations=edit, commit_message="Edit the card", token=None)
    info.clear()
    bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path)), api=api)

    assert api.commits[-1] == ("Update README.md", [("CommitOperationAdd", "README.md")])
    assert api.head != pinned_at and api.head[:12] != pinned_at[:12]
    # The pins name the older commit, which serves the very same bytes: current, and nothing to refresh.
    assert (
        f"The backup pins ({pins_path}) are current: they name {REPO} and, for every source, the files of commit "
        f"{api.head[:12]} (pinned at {pinned_at[:12]})."
    ) in info.text
    assert _warnings(info) == [] and pins_path.read_bytes() == written

    # Asked to, a run moves them to the new commit: the revision changes and nothing else does.
    bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path)), api=api)
    assert source_backup.load_backup_pins(pins_path) == {**json.loads(written), "revision": api.head}


def test_a_source_backed_up_from_a_copy_made_by_hand_is_said_to_be_one_no_build_takes_from_the_backup(
    tmp_path, monkeypatch, info
):
    """Pins derived from such a backup still name the source, so no guard refuses them: the report is the notice."""
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=api)
    assert _warnings(info) == [], "every file is a download from an address of its publisher"

    # The same bytes, handed over as files this time: the backup keeps them at the same paths, without an address.
    _publishers(tmp_path, monkeypatch, by_hand=["whoi"], whoi=WHOI, zoolake=ZOOLAKE)
    by_hand = (
        "2 file(s) of the backup are copies supplied by hand (whoi/2006.zip, whoi/notes.csv), not downloads from a "
        "publisher. A build never takes such a copy from the backup, since it finds a file there by the address its "
        "publisher serves it at: under pins that describe this state, a default build of whoi downloads from the "
        "publisher and raw_files_from=backup_only refuses it."
    )
    # The pins compared are the file the run was given, which is not the committed one here: it is named.
    given_up = (
        f" The pins at {pins_path} serve 2 file(s) from the backup that pins derived from this state would not "
        "(whoi/2006.zip, whoi/notes.csv)."
    )
    remedy = " For the backup to serve it, back it up from the publisher, without manual_download_local_file_names."

    info.clear()
    bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path)), api=api)
    stale, cost = _warnings(info)
    assert stale.startswith(f"The backup pins ({pins_path}) are STALE: the files of 1 source(s) changed (whoi). ")
    assert cost == by_hand + given_up + remedy, "said after the line that tells how to refresh: it is what a refresh costs"

    # Asked to, the run writes them all the same. No build stops for it, and whether to commit them is the reader's call.
    info.clear()
    bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path)), api=api)
    assert _warnings(info) == [
        by_hand + given_up + remedy,
        f"{REPLACES.format(pins_path=pins_path)}\n"
        f"  'whoi', {FROM_THE_HUB}:\n"
        "    kept, recorded otherwise: 'whoi/2006.zip' (route 'download' -> 'manual'; another origin)\n"
        "    kept, recorded otherwise: 'whoi/notes.csv' (route 'download' -> 'manual'; another origin)\n"
        f"{READ_THEM}",
    ]
    pinned = source_backup.load_backup_pins(pins_path)["sources"]
    assert [entry["route"] for entry in pinned["whoi"]] == ["manual", "manual"]
    assert [entry["route"] for entry in pinned["zoolake"]] == ["download"]

    # And for as long as the backup holds the copy: pins that are current, and builds of whoi that read the publisher.
    info.clear()
    bs.backup_sources(_pushing(tmp_path, sources=[], pins_path=str(pins_path)), api=api)
    assert _warnings(info) == [by_hand + remedy] and "are current" in info.text


# ... and what a refresh changes ...........................................................

REPLACES = (
    "This run replaces the backup pins ({pins_path}), and what a build reads through them changes. Against the pins "
    "that were there:"
)
BY_THIS_RUN = "backed up by this run (its files were collected and hashed here)"
FROM_THE_HUB = "NOT backed up by this run (its record is the manifest's, as it was found on the Hub)"
READ_THEM = (
    "A build accepts a file by these pins alone: read these lines against what was meant to change before the file "
    "is committed."
)


def _digest(data):
    return f"{len(data)} bytes, sha256 {_sha256(data)[:16]}…"


def test_a_refresh_says_what_it_changes_in_the_pins_and_which_sources_this_run_did_not_back_up(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    asking = _pushing(tmp_path, update_pins=True, pins_path=str(pins_path))
    refresh = _pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path))

    # The first pins of a backup replace none: that is said, and it is no warning.
    bs.backup_sources(asking, api=api)
    assert (
        f"The backup pins ({pins_path}) do not exist yet: this run writes them new, and there are no earlier pins to "
        "hold them against."
    ) in info.text
    assert _warnings(info) == []

    # Someone with write access to the repo, and not this command, replaces zoolake's archive and its record in
    # the manifest, so that the two agree. The refresh every report recommends is then run, for whatever reason.
    theirs = _zip_bytes({"z.png": b"not the publisher's image"})
    manifest = json.loads(api.files["manifest.json"])
    record = manifest["sources"]["zoolake"]["files"][0]
    record["size"], record["sha256"] = len(theirs), _sha256(theirs)
    operations = [
        CommitOperationAdd(path_in_repo="zoolake/data.zip", path_or_fileobj=theirs),
        CommitOperationAdd(
            path_in_repo="manifest.json",
            path_or_fileobj=(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"),
        ),
    ]
    api.create_commit(repo_id=REPO, repo_type="dataset", operations=operations, commit_message="tidy", token=None)
    info.clear()
    bs.backup_sources(refresh, api=api)

    assert _warnings(info) == [
        f"{REPLACES.format(pins_path=pins_path)}\n"
        f"  'zoolake', {FROM_THE_HUB}:\n"
        f"    changed:  'zoolake/data.zip': {_digest(ZOOLAKE['data.zip'])} -> {_digest(theirs)}\n"
        f"{READ_THEM}"
    ]
    # Said before the write, and it is no refusal: the pins are the reader's to commit or not.
    assert info.text.index("This run replaces the backup pins") < info.text.index("Wrote the backup pins")
    assert source_backup.load_backup_pins(pins_path)["sources"]["zoolake"][0]["sha256"] == _sha256(theirs)

    # A run that backs the sources up says so of each. zoolake's archive is the publisher's again; whoi's
    # publisher serves an archive more and its table no longer.
    more = _zip_bytes({"b.png": b"333"})
    _publishers(tmp_path, monkeypatch, whoi={"2006.zip": WHOI["2006.zip"], "2007.zip": more}, zoolake=ZOOLAKE)
    info.clear()
    bs.backup_sources(asking, api=api)

    assert _warnings(info) == [
        f"{REPLACES.format(pins_path=pins_path)}\n"
        f"  'whoi', {BY_THIS_RUN}:\n"
        f"    appeared: 'whoi/2007.zip' ({_digest(more)})\n"
        f"    vanished: 'whoi/notes.csv' ({_digest(WHOI['notes.csv'])})\n"
        f"  'zoolake', {BY_THIS_RUN}:\n"
        f"    changed:  'zoolake/data.zip': {_digest(theirs)} -> {_digest(ZOOLAKE['data.zip'])}\n"
        f"{READ_THEM}"
    ]

    # Pins that change nothing for a build are written without a word of it: the same ones again, and the
    # ones of a commit that moved the card alone.
    info.clear()
    bs.backup_sources(asking, api=api)
    edit = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=b"A card edited on the Hub.\n")]
    api.create_commit(repo_id=REPO, repo_type="dataset", operations=edit, commit_message="Edit the card", token=None)
    bs.backup_sources(refresh, api=api)
    assert source_backup.load_backup_pins(pins_path)["revision"] == api.head
    assert _warnings(info) == [] and "do not exist yet" not in info.text


def test_pins_that_cannot_be_read_are_replaced_with_the_warning_that_nothing_was_compared(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    pins_path.write_text('{"format": 1, "sources": ', encoding="utf-8")
    with pytest.raises(ValueError) as unreadable:
        source_backup.load_backup_pins(pins_path)

    bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=api)

    assert _warnings(info) == [
        f"The backup pins ({pins_path}) cannot be read ({unreadable.value}): this run replaces them as a whole, and "
        "what that changes for a build could not be worked out."
    ]
    assert source_backup.load_backup_pins(pins_path) == _pins_of(api)


def test_what_a_refresh_changes_is_told_file_by_file_and_no_file_is_summed_up():
    def entry(path, content, route="download", origin=None):
        return {
            "path": path,
            "size": len(content),
            "sha256": _sha256(content),
            "origin": origin or f"{PUBLISHER}/{path}",
            "route": route,
        }

    def pins(repo_id=REPO, revision="a" * 40, **sources):
        return {"format": 1, "repo_id": repo_id, "revision": revision, "sources": sources}

    whoi = [entry(f"whoi/{year}.zip", str(year).encode()) for year in range(2006, 2036)]
    before = pins(whoi=whoi, zoolake=[entry("zoolake/data.zip", b"z")], syke=[entry("syke/a.zip", b"a")])

    # Nothing a build reads: the same pins, the pins of a later commit, the same files listed in another order.
    assert bs.pins_changes(before, before) == []
    assert bs.pins_changes(before, {**before, "revision": "b" * 40}) == []
    assert (
        bs.pins_changes(before, pins(whoi=whoi[::-1], zoolake=before["sources"]["zoolake"], syke=before["sources"]["syke"]))
        == []
    )

    # Every changed file is a line of its own, thirty of them as well as one: a replaced digest is not to be
    # looked for behind «+25 more».
    replaced = [entry(item["path"], b"other bytes") for item in whoi]
    lines = bs.pins_changes(before, {**before, "sources": {**before["sources"], "whoi": replaced}}, collected=["whoi"])
    assert lines[0] == f"  'whoi', {BY_THIS_RUN}:" and len(lines) == 31
    assert lines[1] == f"    changed:  'whoi/2006.zip': {_digest(b'2006')} -> {_digest(b'other bytes')}"
    assert [line.split("'")[1] for line in lines[1:]] == [item["path"] for item in whoi]

    # A file kept under another address or route is found otherwise by a build, which looks it up by them.
    moved = [
        entry("zoolake/data.zip", b"z", origin=f"{PUBLISHER}/syke/a.zip"),
        entry("zoolake/more.zip", b"m", route="manual"),
    ]
    after = pins("someone/their-own-backup", zoolake=moved, syke=before["sources"]["syke"], ifcb=[entry("ifcb/a.zip", b"i")])
    assert bs.pins_changes(before, after, collected=["ifcb"]) == [
        f"  the repo: '{REPO}' -> 'someone/their-own-backup'",
        f"  'zoolake', {FROM_THE_HUB}:",
        "    kept, recorded otherwise: 'zoolake/data.zip' (another origin)",
        f"    appeared: 'zoolake/more.zip' ({_digest(b'm')})",
        # A source that comes or goes whole replaces no file of another: one line, and its files are counted.
        f"  'ifcb', {BY_THIS_RUN}: new in the pins, with 1 file(s).",
        "  'whoi': no longer in the pins, with the 30 file(s) they named for it.",
    ]

    # A name is quoted as data: one that holds a line break does not start a line of this report.
    forged = pins(
        zoolake=[entry("zoolake/data.zip", b"other"), entry(f"zoolake/x\n  'whoi', {BY_THIS_RUN}:", b"x", route="a\nb")]
    )
    lines = bs.pins_changes(pins(zoolake=[entry("zoolake/data.zip", b"z")]), forged)
    assert len(lines) == 3 and not [line for line in lines if "\n" in line]


def test_what_a_refresh_would_stop_serving_is_judged_by_what_a_build_finds_a_file_with():
    def entry(path, route, origin):
        return {"path": path, "size": 1, "sha256": "0" * 64, "origin": origin, "route": route}

    committed = {
        "sources": {
            "frepj": [
                entry("frepj/images.zip", "download", "https://publisher.example/images.zip"),
                entry("frepj/table.csv", "sidecar", "https://publisher.example/table.csv"),
            ],
            "syke": [entry("syke/0123.zip", "fairdata", "https://etsin.example/dataset/0123")],
        }
    }
    assert bs.hand_supplied_files(committed) == {}
    assert bs.no_longer_served(committed, committed, "frepj") == []

    # The archive handed over, the table still downloaded; and a package saved from a browser under another name.
    by_hand = {
        "sources": {
            "frepj": [
                entry("frepj/images.zip", "manual", "https://publisher.example/landing"),
                entry("frepj/table.csv", "sidecar", "https://publisher.example/table.csv"),
            ],
            "syke": [entry("syke/download.zip", "manual", "https://etsin.example/dataset/0123")],
        }
    }
    assert bs.hand_supplied_files(by_hand) == {"frepj": ["frepj/images.zip"], "syke": ["syke/download.zip"]}
    assert bs.no_longer_served(committed, by_hand, "frepj") == ["frepj/images.zip"], "the table keeps its address"
    assert bs.no_longer_served(committed, by_hand, "syke") == ["syke/0123.zip"]

    # An address is what counts, not the name its file is stored under; and a package is found by its name.
    renamed = {
        "sources": {
            "frepj": [
                entry("frepj/2024-images.zip", "download", "https://publisher.example/images.zip"),
                entry("frepj/table.csv", "sidecar", "https://publisher.example/v2/table.csv"),
            ],
            "syke": [entry("syke/0123.zip", "fairdata", "another landing page")],
        }
    }
    assert bs.no_longer_served(committed, renamed, "frepj") == ["frepj/table.csv"]
    assert bs.no_longer_served(committed, renamed, "syke") == []
    assert bs.no_longer_served(committed, {"sources": {}}, "frepj") == ["frepj/images.zip", "frepj/table.csv"]


def _pins(sources, repo_id=REPO, revision="1" * 40):
    entries = {
        name: [{"path": f"{name}/{file}", "sha256": sha256} for file, sha256 in files.items()]
        for name, files in sources.items()
    }
    return {"repo_id": repo_id, "revision": revision, "sources": entries}


def test_pins_are_compared_by_what_a_build_reads_from_them():
    committed = _pins({"whoi": {"a.zip": "aa"}, "zoolake": {"z.zip": "bb"}})

    assert bs.pins_differences(committed, _pins({"whoi": {"a.zip": "aa"}, "zoolake": {"z.zip": "bb"}}, revision="2" * 40)) == []
    assert bs.pins_differences(committed, _pins({"whoi": {"a.zip": "aa"}, "zoolake": {"z.zip": "cc"}})) == [
        "the files of 1 source(s) changed (zoolake)"
    ]
    assert bs.pins_differences(committed, _pins({"whoi": {"a.zip": "aa"}, "isiisnet": {"i.tar": "dd"}})) == [
        "1 source(s) of the backup are not in them (isiisnet)",
        "1 source(s) they describe are no longer in the backup (zoolake)",
    ]
    assert bs.pins_differences(committed, _pins({"whoi": {"a.zip": "aa"}}, repo_id="someone/their-own-backup")) == [
        f"they name {REPO}, and this backup is someone/their-own-backup"
    ]
    # A log line, not a register: past five names the rest are counted.
    many = _pins({f"source{index}": {"a.zip": "aa"} for index in range(8)})
    assert bs.pins_differences(_pins({}), many) == [
        "8 source(s) of the backup are not in them (source0, source1, source2, source3, source4, +3 more)"
    ]


# --- (c) The guards -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings, why",
    [
        ({"dry_run": True}, "dry_run=true: a dry run uploads nothing, so there is no commit to pin."),
        (
            {"push_to_hub": False},
            "push_to_hub=false: the pins name a commit of the Hub repo, and a run that only stages files makes none.",
        ),
        ({"dry_run": True, "push_to_hub": False}, "dry_run=true: a dry run uploads nothing, so there is no commit to pin."),
    ],
    ids=["a dry run", "a run that only stages", "both"],
)
def test_update_pins_is_refused_up_front_on_a_run_that_makes_no_commit(tmp_path, monkeypatch, settings, why):
    monkeypatch.setattr(bs.mk, "instantiate_selected", lambda *args: pytest.fail("no importer may be built"))
    api = recording_api()
    pins_path = tmp_path / "pins.json"
    cfg = _cfg(tmp_path, ["whoi"], **{"push_to_hub": True, **settings}, update_pins=True, pins_path=str(pins_path))

    with pytest.raises(ValueError, match=re.escape(f"update_pins=true cannot go with {why}")):
        bs.backup_sources(cfg, api=api)

    assert api.mock_calls == []
    assert not pins_path.exists() and not (tmp_path / "staging").exists()


def test_a_run_with_a_failed_source_writes_no_pins_and_says_why(tmp_path, monkeypatch, info):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    asking = _pushing(tmp_path, update_pins=True, pins_path=str(pins_path))
    bs.backup_sources(asking, api=api)
    written = pins_path.read_bytes()

    # whoi's archive is gone at its publisher; zoolake's was replaced, and that one IS uploaded.
    (publishers / "whoi" / "2006.zip").unlink()
    _publish_again(publishers / "zoolake" / "data.zip", _zip_bytes({"z.png": b"4444"}))
    info.clear()
    with pytest.raises(RuntimeError, match=r"1 source\(s\) could not be backed up"):
        bs.backup_sources(asking, api=api)

    assert _sha256(api.files["zoolake/data.zip"]) == _sha256(_zip_bytes({"z.png": b"4444"})), "the others kept their backup"
    assert pins_path.read_bytes() == written
    assert (
        f"The backup pins ({pins_path}) were not compared or written: 1 source(s) failed (whoi), so commit "
        f"{api.head[:12]} may hold some of their files replaced while the manifest keeps their old record. Once they "
        f"pass, refresh the pins with `pz_backup_sources 'sources=[]' update_pins=true pins_path={pins_path}`."
    ) in _warnings(info)
    assert "Wrote the backup pins" not in info.text and "are current" not in info.text and "STALE" not in info.text
    assert len(_tree_checks(api)) == 1, "only the first run listed a commit: this one has no pins to hold against it"

    # Without the request the same run says the same, less the part about writing.
    info.clear()
    with pytest.raises(RuntimeError, match=r"1 source\(s\) could not be backed up"):
        bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path)), api=api)
    assert any(
        warning.startswith(f"The backup pins ({pins_path}) were not compared: 1 source(s) failed (whoi), ")
        for warning in _warnings(info)
    )


def test_a_first_run_with_a_failed_source_creates_no_pins(tmp_path, monkeypatch, info):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    (publishers / "whoi" / "notes.csv").unlink()
    pins_path = tmp_path / "pins.json"

    with pytest.raises(RuntimeError, match=r"(?s)1 source\(s\) could not be backed up.*whoi: FileNotFoundError"):
        bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=FakeApi(tmp_path))

    assert not pins_path.exists()


def _flip_last_byte(data):
    return data[:-1] + bytes([data[-1] ^ 1])


@pytest.mark.parametrize(
    "path, on_the_hub, staged, says",
    [
        (
            "zoolake/data.zip",
            _flip_last_byte,
            "as uploaded",
            lambda before, after: f"sha256 {_sha256(after)} at that commit, {_sha256(before)} in the manifest",
        ),
        (
            "zoolake/data.zip",
            lambda data: data + b"and more",
            "as uploaded",
            lambda before, after: f"{len(after)} bytes at that commit, {len(before)} in the manifest",
        ),
        ("zoolake/data.zip", None, "as uploaded", lambda before, after: "not in the repo at that commit"),
        (
            "whoi/notes.csv",
            lambda data: data.upper(),
            "as uploaded",
            lambda before, after: "not the bytes of the staged file the manifest describes",
        ),
        # A plain git file is listed with its size and its git id alone. Without a staged copy of the manifest's
        # file to compute that id from, a file of the same size would pass on its size: it is read instead.
        (
            "whoi/notes.csv",
            lambda data: data.upper(),
            "gone",
            lambda before, after: f"sha256 {_sha256(after)} at that commit, {_sha256(before)} in the manifest",
        ),
        (
            "whoi/notes.csv",
            lambda data: data.upper(),
            "other bytes",
            lambda before, after: f"sha256 {_sha256(after)} at that commit, {_sha256(before)} in the manifest",
        ),
    ],
    ids=[
        "other content in an archive",
        "another size",
        "the file is gone",
        "other content in a plain git file",
        "other content in a plain git file, and no staged copy",
        "other content in a plain git file, and other bytes staged",
    ],
)
def test_pins_the_commit_does_not_bear_out_are_not_written_and_the_file_is_named(
    tmp_path, monkeypatch, path, on_the_hub, staged, says
):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path), api=api)
    # The repo changes behind the manifest's back: the manifest still says what the run uploaded.
    before = api.files[path]
    after = None if on_the_hub is None else on_the_hub(before)
    if after is None:
        del api.files[path]
    else:
        assert after != before
        api.files[path] = after
    # What became of the copies the run staged: freed (delete_after_upload, another machine), or replaced since.
    if staged == "gone":
        shutil.rmtree(tmp_path / "staging")
    elif staged == "other bytes":
        _publish_again(tmp_path / "staging" / path, after)
        later = (tmp_path / "staging" / path).stat().st_mtime + 100
        os.utime(tmp_path / "staging" / path, (later, later))
    pins_path = tmp_path / "pins.json"
    downloads = len(api.downloads)

    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path)), api=api)

    assert str(refusal.value) == (
        f"The backup pins ({pins_path}) were NOT written: the repo at commit {api.head} is not what the manifest "
        f"describes: {path}: {says(before, after)}. Run the backup of those sources again, then refresh the pins."
    )
    assert not pins_path.exists()
    assert _tree_checks(api) == [(None, True, api.head)], "one listing, of the whole tree, at the commit to be pinned"
    # Read for the check: the manifest, as on every run, and the plain git files no staged copy could vouch for,
    # each at the commit to be pinned. An archive is never downloaded: its listing gives its sha256.
    unvouched = sorted(WHOI) if staged == "gone" else ["notes.csv"] if staged == "other bytes" else []
    assert sorted(api.downloads[downloads:]) == sorted(
        [("manifest.json", api.head), *((f"whoi/{name}", api.head) for name in unvouched if not name.endswith(".zip"))]
    )

    # Which is the way out: the source's own run puts the file back, and the pins are then borne out.
    bs.backup_sources(_pushing(tmp_path, update_pins=True, pins_path=str(pins_path)), api=api)
    assert api.files[path] == before
    assert pins_path.read_text(encoding="utf-8") == source_backup.render_backup_pins(_pins_of(api))


def test_the_pins_are_held_against_the_commit_they_name_not_against_the_branch(tmp_path, monkeypatch):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path), api=api)
    then, manifest_then = _pins_of(api), api.files["manifest.json"]
    staging = tmp_path / "staging"
    assert bs.tree_problems(api, then, manifest_bytes=manifest_then, staging_root=staging, token=None) == []

    # The backup moves on. The older pins are still true of the commit they name, and no longer of the head.
    _publish_again(publishers / "zoolake" / "data.zip", _zip_bytes({"z.png": b"55555"}))
    bs.backup_sources(_pushing(tmp_path), api=api)
    assert api.head != then["revision"]
    assert bs.tree_problems(api, then, manifest_bytes=manifest_then, staging_root=staging, token=None) == []
    assert api.listings[-1] == (None, True, then["revision"])
    at_head = bs.tree_problems(
        api, {**then, "revision": api.head}, manifest_bytes=manifest_then, staging_root=staging, token=None
    )
    assert [problem.split(":")[0] for problem in at_head] == ["zoolake/data.zip", "manifest.json"]

    # The manifest is a file of that commit too: pins derived from another one are not this commit's.
    now, manifest_now = _pins_of(api), api.files["manifest.json"]
    assert bs.tree_problems(api, now, manifest_bytes=manifest_now, staging_root=staging, token=None) == []
    assert bs.tree_problems(api, now, manifest_bytes=manifest_now + b"\n", staging_root=staging, token=None) == [
        "manifest.json: not the manifest the pins were derived from"
    ]
    del api.files["manifest.json"]
    assert bs.tree_problems(api, now, manifest_bytes=manifest_now, staging_root=staging, token=None) == [
        "manifest.json: not in the repo at that commit"
    ]


def test_a_manifest_no_pins_can_be_derived_from_is_reported_and_never_written(tmp_path, monkeypatch, info):
    # Two files of one source with the same content cannot be pinned: they would share a download directory.
    same = _zip_bytes({"a.png": b"1"})
    _publishers(tmp_path, monkeypatch, whoi={"first.zip": same, "second.zip": same})
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"

    outcomes = bs.backup_sources(_pushing(tmp_path, ["whoi"], pins_path=str(pins_path)), api=api)

    assert outcomes["whoi"].startswith("uploaded: 2 file(s)"), "the backup itself is fine"
    [warning] = _warnings(info)
    assert warning.startswith(
        f"The backup pins ({pins_path}) could not be compared with the backup: no pins can be derived from this manifest ("
    )
    assert "whoi/second.zip" in warning

    with pytest.raises(RuntimeError, match=r"were NOT written: no pins can be derived from this manifest \(.*whoi/second\.zip"):
        bs.backup_sources(_pushing(tmp_path, ["whoi"], update_pins=True, pins_path=str(pins_path)), api=api)
    assert not pins_path.exists() and _tree_checks(api) == []


def test_a_file_a_stopped_run_replaced_is_not_pinned_by_the_record_the_manifest_still_holds(tmp_path, monkeypatch, info):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    asking = _pushing(tmp_path, update_pins=True, pins_path=str(pins_path))
    bs.backup_sources(asking, api=api)
    written = pins_path.read_bytes()

    # The publisher corrects a row of its table: a plain git file, of the same size. The next run uploads it and
    # is stopped (Ctrl-C) before it uploads the manifest, which goes on describing the file it replaced.
    old, new = WHOI["notes.csv"], WHOI["notes.csv"].replace(b"diatom", b"ciliat")
    assert len(new) == len(old) and new != old
    _publish_again(publishers / "whoi" / "notes.csv", new)
    later = (publishers / "whoi" / "notes.csv").stat().st_mtime + 100
    os.utime(publishers / "whoi" / "notes.csv", (later, later))

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as interrupted:
        interrupted.setattr(bs, "sync_root_files", stopped)
        with pytest.raises(KeyboardInterrupt):
            bs.backup_sources(_pushing(tmp_path), api=api)
    assert api.files["whoi/notes.csv"] == new and _sha256(old) in api.files["manifest.json"].decode()

    # The command every report gives. The staged copy is the new file, so it cannot vouch for the manifest's
    # record: the file is read at the commit, and is not the one the pins would name.
    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path)), api=api)
    assert str(refusal.value) == (
        f"The backup pins ({pins_path}) were NOT written: the repo at commit {api.head} is not what the manifest "
        f"describes: whoi/notes.csv: sha256 {_sha256(new)} at that commit, {_sha256(old)} in the manifest. Run the "
        "backup of those sources again, then refresh the pins."
    )
    assert pins_path.read_bytes() == written and api.downloads[-1] == ("whoi/notes.csv", api.head)

    # The way out it names: the source's own run records what it uploaded, and the pins are then borne out.
    bs.backup_sources(asking, api=api)
    [pinned] = [entry for entry in source_backup.load_backup_pins(pins_path)["sources"]["whoi"] if "notes" in entry["path"]]
    assert pinned["sha256"] == _sha256(new) == _sha256(api.files["whoi/notes.csv"])


def test_a_plain_git_file_that_cannot_be_downloaded_for_the_check_refuses_the_pins_and_quotes_no_address(
    tmp_path, monkeypatch, info
):
    made_up_token = "made-up-token-of-this-test"

    class CutOff(FakeApi):
        """A Hub that lists the repo and serves its manifest, and drops the transfer of any other file."""

        def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
            if filename == "manifest.json":
                return super().hf_hub_download(repo_id, filename, repo_type=repo_type, revision=revision, token=token)
            self.downloads.append((filename, revision, token))
            raise requests.ConnectionError(f"Connection reset by peer while downloading {SIGNED_URL} as {token}")

    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = CutOff(tmp_path)
    bs.backup_sources(_pushing(tmp_path, delete_after_upload=True), api=api)
    pins_path = tmp_path / "pins.json"
    info.clear()

    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(
            _pushing(tmp_path, sources=[], update_pins=True, pins_path=str(pins_path), hf_token=made_up_token), api=api
        )

    assert str(refusal.value) == (
        f"The backup pins ({pins_path}) were NOT written: the repo at commit {api.head} is not what the manifest "
        "describes: whoi/notes.csv: could not be downloaded at that commit to be compared with the manifest "
        "(ConnectionError). Run the backup of those sources again, then refresh the pins."
    )
    assert not pins_path.exists()
    # Asked for at the commit to be pinned, with the run's token; and neither that token nor the signed address
    # the transfer failed on is in what the run said or raised.
    assert api.downloads[-1] == ("whoi/notes.csv", api.head, made_up_token)
    said = info.text + "".join(traceback.format_exception(refusal.value))
    assert not [secret for secret in (made_up_token, *SIGNED_URL_SECRETS) if secret in said]


def test_a_source_that_yields_no_file_fails_and_keeps_its_folder_on_the_hub_and_its_pins(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    pins_path = tmp_path / "pins.json"
    asking = _pushing(tmp_path, update_pins=True, pins_path=str(pins_path))
    bs.backup_sources(asking, api=api)
    written, held, commits = pins_path.read_bytes(), dict(api.files), len(api.commits)

    # An override leaves zoolake's importer without a target (`dataset_import.download_uris=[]` among
    # import_overrides does). The dry run calls that a problem; synced, it would empty zoolake's folder on the Hub.
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake={})
    with pytest.raises(RuntimeError, match=r"(?s)^Dry run: .*\n  - zoolake: no file to back up$"):
        bs.backup_sources(_pushing(tmp_path, ["zoolake"], dry_run=True), api=api)

    info.clear()
    with pytest.raises(RuntimeError) as failure:
        bs.backup_sources(asking, api=api)

    assert str(failure.value) == (
        "1 source(s) could not be backed up; the others were:\n  - zoolake: RuntimeError: no file to back up: its "
        "importer names no file to copy under this configuration, and a source synced without one would lose every "
        "file the Hub holds for it."
    )
    assert re.search(r"╰─ zoolake +FAILED", info.text) and re.search(r"╰─ whoi +unchanged on the Hub", info.text)
    assert api.files == held and len(api.commits) == commits, "the Hub is as it was, zoolake's archive included"
    assert pins_path.read_bytes() == written
    assert any(
        warning.startswith(f"The backup pins ({pins_path}) were not compared or written: 1 source(s) failed (zoolake), ")
        for warning in _warnings(info)
    )

    # Staged only, the same source fails the same way: the manifest a later push merges into never records it empty.
    with pytest.raises(RuntimeError, match=r"zoolake: RuntimeError: no file to back up"):
        bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], staging_dir=str(tmp_path / "local")), api=recording_api())
    assert list(json.loads((tmp_path / "local" / "manifest.json").read_text(encoding="utf-8"))["sources"]) == ["whoi"]


@pytest.mark.parametrize("update", [False, True], ids=["a run that only reports", "a run asked to write them"])
def test_a_pins_path_that_names_a_directory_is_refused_before_anything_is_fetched(tmp_path, monkeypatch, update):
    monkeypatch.setattr(bs.mk, "instantiate_selected", lambda *args: pytest.fail("no importer may be built"))
    api = recording_api()
    directory = tmp_path / "pins"
    directory.mkdir()

    with pytest.raises(ValueError) as refusal:
        bs.backup_sources(_pushing(tmp_path, pins_path=str(directory), update_pins=update), api=api)

    assert str(refusal.value) == (
        f"pins_path={directory} is a directory. It names the pins FILE this run compares the backup with, and the one "
        f"update_pins=true writes: give it a file, e.g. pins_path={directory / 'raw_backup_pins.json'}."
    )
    assert api.mock_calls == [] and not (tmp_path / "staging").exists()


def test_pins_that_cannot_be_opened_are_reported_or_refused_and_never_end_the_run_in_a_traceback(tmp_path, monkeypatch, info):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    # A path below a FILE: nothing can be read there, nor written. (A file this account may not read is the same
    # to the run, and cannot be staged here: the tests run as any user, root included.)
    (tmp_path / "notes.txt").write_text("not a directory")
    pins_path = tmp_path / "notes.txt" / "pins.json"
    why = f"the file cannot be read (NotADirectoryError: [Errno 20] Not a directory: '{pins_path}')."

    outcomes = bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path)), api=api)

    assert [outcome.split(":")[0] for outcome in outcomes.values()] == ["uploaded", "uploaded"]
    assert _warnings(info) == [f"The backup pins ({pins_path}) could not be compared with the backup: {why}"]

    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path), update_pins=True), api=api)
    assert str(refusal.value) == f"The backup pins ({pins_path}) were NOT written: {why}"
    assert _tree_checks(api) == []


def _why_no_pins(tripped_on):
    return (
        "no pins can be derived from this manifest (the record of legacy does not list its files as this command "
        f"records them: {tripped_on}). Correct that record in manifest.json on the Hub, or back the source up again, "
        "which writes it anew."
    )


@pytest.mark.parametrize(
    "files, tripped_on",
    [
        (None, "TypeError: 'NoneType' object is not iterable"),
        ("abc", "TypeError: string indices must be integers, not 'str'"),
        ([None], "TypeError: 'NoneType' object is not subscriptable"),
        (5, "TypeError: 'int' object is not iterable"),
    ],
    ids=["null", "a string", "a list of nulls", "a number"],
)
def test_a_manifest_record_without_a_list_of_files_is_reported_or_refused_and_never_ends_the_run_in_a_traceback(
    tmp_path, monkeypatch, info, files, tripped_on
):
    publishers = _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path), api=api)
    # A record this command never writes: left by a hand edit of the manifest on the Hub. The card takes it for a
    # source without a file, and the run gets as far as its pins report, past a source it uploads first.
    manifest = json.loads(api.files["manifest.json"])
    manifest["sources"]["legacy"] = {"title": "A source of long ago", "files": files}
    api.files["manifest.json"] = json.dumps(manifest).encode()
    _publish_again(publishers / "zoolake" / "data.zip", _zip_bytes({"z.png": b"4444"}))
    pins_path = tmp_path / "pins.json"
    why = _why_no_pins(tripped_on)
    info.clear()

    outcomes = bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path)), api=api)

    assert [outcome.split(":")[0] for outcome in outcomes.values()] == ["unchanged on the Hub", "uploaded"]
    assert "| **legacy**<br>A source of long ago | 0 files, 0 Bytes |" in api.files["README.md"].decode()
    assert json.loads(api.files["manifest.json"])["sources"]["legacy"]["files"] == files, "kept as the Hub had it"
    assert _warnings(info) == [f"The backup pins ({pins_path}) could not be compared with the backup: {why}"]

    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path), update_pins=True), api=api)
    assert str(refusal.value) == f"The backup pins ({pins_path}) were NOT written: {why}"
    assert not pins_path.exists() and _tree_checks(api) == []


@pytest.mark.parametrize("files", ["abc", [None], 5], ids=["a string", "a list of nulls", "a number"])
def test_a_source_whose_record_on_the_hub_lists_no_files_is_backed_up_again_and_its_record_written_anew(
    tmp_path, monkeypatch, info, files
):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path), api=api)
    written = api.files["manifest.json"]
    manifest = json.loads(written)
    manifest["sources"]["zoolake"]["files"] = files
    api.files["manifest.json"] = json.dumps(manifest).encode()
    pins_path = tmp_path / "pins.json"

    # What the refusal of such a record tells its reader to do: back the source up again.
    outcomes = bs.backup_sources(_pushing(tmp_path, pins_path=str(pins_path), update_pins=True), api=api)

    assert [outcome.split(":")[0] for outcome in outcomes.values()] == ["unchanged on the Hub", "unchanged on the Hub"]
    assert api.files["manifest.json"] == written, "the record is the one the first run wrote"
    assert json.loads(pins_path.read_text(encoding="utf-8")) == _pins_of(api)


@pytest.mark.parametrize(
    "files, tripped_on",
    [
        (None, "TypeError: 'NoneType' object is not iterable"),
        ("abc", "TypeError: string indices must be integers, not 'str'"),
        ([None], "TypeError: 'NoneType' object is not subscriptable"),
    ],
    ids=["null", "a string", "a list of nulls"],
)
@pytest.mark.parametrize("update", [False, True], ids=["reported", "refused"])
def test_the_pins_report_names_the_record_whose_files_it_cannot_read(tmp_path, info, files, tripped_on, update):
    # The report itself, whatever stands where a record lists its files.
    manifest = {
        "repo_id": REPO,
        "sources": {"whoi": {"files": []}, "legacy": {"files": files}, "older": {"files": files}},
    }
    manifest_bytes = json.dumps(manifest).encode()
    pins_path = tmp_path / "pins.json"
    cfg = _pushing(tmp_path, pins_path=str(pins_path), update_pins=update)
    api = recording_api()
    why = _why_no_pins(tripped_on).replace("the record of legacy does", "the record of legacy, older does")

    def report():
        bs.refresh_pins(api, cfg, manifest, manifest_bytes, revision="c" * 40, failures={}, token=None)

    if update:
        with pytest.raises(RuntimeError) as refusal:
            report()
        assert str(refusal.value) == f"The backup pins ({pins_path}) were NOT written: {why}"
    else:
        report()
        assert _warnings(info) == [f"The backup pins ({pins_path}) could not be compared with the backup: {why}"]
    assert api.mock_calls == [] and not pins_path.exists()


# ... the packaged file ...................................................................


def test_the_pins_every_build_reads_are_not_pointed_at_another_repo(tmp_path, monkeypatch, packaged):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    bs.backup_sources(_pushing(tmp_path, update_pins=True), api=FakeApi(tmp_path))
    before = packaged.read_bytes()
    assert source_backup.load_backup_pins()["repo_id"] == REPO

    # Someone backs the sources up to a repo of their own, with the same command.
    (tmp_path / "theirs").mkdir()
    theirs = FakeApi(tmp_path / "theirs")
    own = {"repo_id": "someone/their-own-backup", "staging_dir": str(tmp_path / "their-staging"), "update_pins": True}
    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, **own), api=theirs)

    assert str(refusal.value) == (
        f"The backup pins ({packaged}) were NOT written: they are the pins every build reads, and they name {REPO}, "
        "not someone/their-own-backup. Give pins_path to write the pins of another repo to a file of their own."
    )
    assert packaged.read_bytes() == before
    assert "whoi/2006.zip" in theirs.files and "manifest.json" in theirs.files, (
        "the backup went through: only the pins were refused"
    )

    # A file named explicitly is the caller's own, whatever it holds (here a copy of the packaged pins): it takes
    # the other repo's pins, and the packaged one stays.
    their_pins = tmp_path / "their-pins.json"
    their_pins.write_bytes(before)
    bs.backup_sources(_pushing(tmp_path, **own, pins_path=str(their_pins)), api=theirs)
    assert their_pins.read_text(encoding="utf-8") == source_backup.render_backup_pins(_pins_of(theirs))
    assert source_backup.load_backup_pins(their_pins)["repo_id"] == "someone/their-own-backup"
    assert packaged.read_bytes() == before


def test_the_pins_every_build_reads_do_not_lose_a_source(tmp_path, monkeypatch, packaged):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    bs.backup_sources(_pushing(tmp_path, update_pins=True), api=FakeApi(tmp_path))
    before = packaged.read_bytes()

    # The repo is started over and holds zoolake only: pins derived from it would stop every build of whoi.
    (tmp_path / "again").mkdir()
    again = FakeApi(tmp_path / "again")
    fresh = {"staging_dir": str(tmp_path / "fresh-staging"), "update_pins": True}
    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, ["zoolake"], **fresh), api=again)

    assert str(refusal.value) == (
        f"The backup pins ({packaged}) were NOT written: they are the pins every build reads, and the manifest no "
        "longer holds 1 source(s) they describe (whoi): a build of those would stop. Give pins_path to write these "
        "pins to a file of their own."
    )
    assert packaged.read_bytes() == before

    # Not so for a file named explicitly, even one that described both sources until now.
    elsewhere = tmp_path / "zoolake-only.json"
    elsewhere.write_bytes(before)
    bs.backup_sources(_pushing(tmp_path, ["zoolake"], **fresh, pins_path=str(elsewhere)), api=again)
    assert list(source_backup.load_backup_pins(elsewhere)["sources"]) == ["zoolake"]
    assert packaged.read_bytes() == before

    # A source MORE is no such loss: once whoi is backed up there too, the packaged pins follow the repo.
    bs.backup_sources(_pushing(tmp_path, **fresh), api=again)
    assert packaged.read_text(encoding="utf-8") == source_backup.render_backup_pins(_pins_of(again))
    assert list(source_backup.load_backup_pins()["sources"]) == ["whoi", "zoolake"]


def test_the_pins_every_build_reads_do_not_keep_a_source_without_its_files(tmp_path, monkeypatch, packaged):
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)
    bs.backup_sources(_pushing(tmp_path, update_pins=True), api=api)
    before = packaged.read_bytes()

    # The manifest comes to record zoolake without a file. This command no longer writes such a record (a
    # source that yields no file fails); an earlier version of it did, and a hand edit can.
    manifest = json.loads(api.files["manifest.json"])
    manifest["sources"]["zoolake"]["files"] = []
    emptied = (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    edit = [CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=emptied)]
    api.create_commit(repo_id=REPO, repo_type="dataset", operations=edit, commit_message="Empty zoolake", token=None)

    with pytest.raises(RuntimeError) as refusal:
        bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True), api=api)

    assert str(refusal.value) == (
        f"The backup pins ({packaged}) were NOT written: they are the pins every build reads, and the manifest no "
        "longer records a file for 1 source(s) they describe (zoolake): a default build of those would download "
        "everything from the publishers, and raw_files_from=backup_only would refuse them. Give pins_path to write "
        "these pins to a file of their own."
    )
    assert packaged.read_bytes() == before

    # A file named explicitly is the caller's own: it takes the pins as the manifest gives them.
    elsewhere = tmp_path / "emptied.json"
    elsewhere.write_bytes(before)
    bs.backup_sources(_pushing(tmp_path, sources=[], update_pins=True, pins_path=str(elsewhere)), api=api)
    assert source_backup.load_backup_pins(elsewhere)["sources"]["zoolake"] == []
    assert packaged.read_bytes() == before


# --- (d) The packaged file and a run that did not ask -------------------------------------


def _packaged_state():
    siblings = sorted(path.name for path in THE_PACKAGED_PINS.parent.glob("raw_backup_pins*"))
    return THE_PACKAGED_PINS.read_bytes(), THE_PACKAGED_PINS.stat().st_mtime_ns, siblings


def test_a_run_that_does_not_ask_for_them_never_touches_the_packaged_pins(tmp_path, monkeypatch, info):
    # The real file, and no stand-in: it is what such a run compares the backup with.
    assert source_backup.DEFAULT_PINS_PATH == THE_PACKAGED_PINS
    before = _packaged_state()
    _publishers(tmp_path, monkeypatch, whoi=WHOI, zoolake=ZOOLAKE)
    api = FakeApi(tmp_path)

    bs.backup_sources(_pushing(tmp_path), api=api)  # uploads, then reports on the pins
    bs.backup_sources(_pushing(tmp_path), api=api)  # finds nothing to upload, reports all the same
    bs.backup_sources(_pushing(tmp_path, sources=[]), api=api)  # no source at all
    bs.backup_sources(
        _cfg(tmp_path, ["whoi", "zoolake"], staging_dir=str(tmp_path / "local")), api=recording_api()
    )  # stages only

    assert info.text.count(f"The backup pins ({THE_PACKAGED_PINS}) ") == 3, "each pushing run compared the packaged file"
    assert "Wrote the backup pins" not in info.text
    assert _packaged_state() == before
    assert _tree_checks(api) == []
