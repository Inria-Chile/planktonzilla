"""
(c) Inria

Network-free tests for ``planktonzilla.dataset_import.source_backup``, the read side of
the Hub backup, and for the doubles the rest of the suite reaches it through.

They pin:

  (a) the pins file: every rule of the validator, one at a time, with errors that name
      the file and the offending entry; and the committed file itself, which must be
      exactly what ``render_backup_pins`` writes;
  (b) a source's slice of the pins: which entry stands for a publisher URL (an exact
      match, and only on the routes whose origin IS that URL), by route, by name;
  (c) checking a local file against its pin: size first, and without reading the file
      when the size already settles it;
  (d) ``fetch_backup_file``: where the file lands, that a verified copy costs no
      request, that a copy or a transfer that is not the pinned file is never returned,
      that every download starts from an emptied directory, which cause each failure of
      the Hub has, which are final and which are retried, that a fault of this machine
      or a bug is raised as it is, and that no message carries a token or a signed
      address;
  (e) the memory of an outage: what is remembered, for how long and for whom, and that
      a remembered answer costs no request;
  (f) ``prune_backup_copies``: the copies no pin names any more, and nothing else;
  (g) ``probe_backup_file``: what the Hub can confirm without a download, which failure
      gets a second request, and that no failure of the Hub makes it raise;
  (h) the tar shards: the member name the packer and the reader share, and a reader
      that yields regular files only and never touches the disk;
  (i) the fixtures of ``conftest.py`` (no test reaches the real Hub through this module,
      finds a saved login, inherits an outage or waits), and ``backup_doubles.FakeHub``
      held against the REAL client: the installed ``huggingface_hub`` runs in this
      process over a transport that answers from memory, and the double must do exactly
      what it does;
  (j) a client older than the installed one: the module imports and tells the failures
      apart where the exception classes of recent releases do not exist.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import ast
import bz2
import dataclasses
import errno
import functools
import gzip
import hashlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import json
import logging
import lzma
import os
import re
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import types
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub import errors as hub_errors
from tqdm import tqdm

from planktonzilla.dataset_import import source_backup as sb

from . import conftest
from .backup_doubles import (
    ALLOWANCE_USED_UP,
    AMBIENT_TOKEN,
    ASKING,
    BAD_REQUEST,
    CUT,
    DOWNLOAD,
    FORBIDDEN,
    GATED,
    METADATA,
    MISSING,
    NO_REPO,
    NOT_GRANTED,
    OFFLINE,
    PROXY_REFUSED,
    RATE_LIMITED,
    REPO_ID,
    REVISION,
    SERVER_ERROR,
    SIGNED_URL,
    SIGNED_URL_SECRETS,
    STORAGE_ERROR,
    STORAGE_RATE_LIMITED,
    TIMED_OUT,
    TRANSFER,
    UNAUTHORIZED,
    UNREACHABLE,
    FakeClock,
    FakeHub,
    HubFailure,
    Pinned,
    TransportError,
    device_member,
    directory_member,
    fifo_member,
    hardlink_member,
    http,
    local_fault,
    signed_url_error,
    sparse_member,
    symlink_member,
    tar_shard,
    write_pins,
    write_shard,
)

ARCHIVE = b"PK\x03\x04 a pretend archive " * 64
TABLE = b"id\tname\n1\tCopepoda\n"
A_ZIP = "alpha/a.zip"
NOTES = "alpha/tables/notes.tsv"

# A token that is nobody's, and recognisable should it ever show up in a message; and another account's.
TOKEN = "test-token"
OTHER_TOKEN = "test-token-of-another-account"

ABSENT = object()


# --- Helpers ------------------------------------------------------------------------------


def _pins() -> dict:
    """Valid pins for two sources, written out by hand: the validator is not asked to vouch for its own input."""
    return {
        "format": 1,
        "repo_id": "plankton-tests/raw-backup",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "sources": {
            "alpha": [
                {
                    "path": "alpha/a.zip",
                    "size": 1472,
                    "sha256": "aa" * 32,
                    "origin": "https://publisher.example/alpha/a.zip",
                    "route": "download",
                },
                {
                    "path": "alpha/tables/notes.tsv",
                    "size": 0,
                    "sha256": "bb" * 32,
                    "origin": "https://publisher.example/notes.tsv",
                    "route": "sidecar",
                },
                {
                    "path": "alpha/vignettes-00000-of-00001.tar",
                    "size": 10240,
                    "sha256": "cc" * 32,
                    "origin": "https://ecotaxa.example/api/object_set/1/query",
                    "route": "ecotaxa-vault",
                },
            ],
            "beta": [
                {
                    "path": "beta/b.zip",
                    "size": 7,
                    "sha256": "dd" * 32,
                    "origin": "https://etsin.example/dataset/b",
                    "route": "fairdata",
                }
            ],
        },
    }


def _top(key, value) -> dict:
    """The valid pins with one top-level key replaced, or removed."""
    pins = _pins()
    if value is ABSENT:
        del pins[key]
    else:
        pins[key] = value
    return pins


def _file(key, value, *, source="alpha", index=0) -> dict:
    """The valid pins with one key of one file replaced, or removed."""
    pins = _pins()
    if value is ABSENT:
        del pins["sources"][source][index][key]
    else:
        pins["sources"][source][index][key] = value
    return pins


def _refusal(pins, where="configs/other_pins.json") -> str:
    """The validator's refusal of ``pins``; every refusal must name the file it is about."""
    with pytest.raises(ValueError) as refused:
        sb.validate_backup_pins(pins, where=where)
    message = str(refused.value)
    assert where in message
    return message


def _entry(data: bytes, path: str = A_ZIP) -> sb.BackupEntry:
    return sb.BackupEntry(
        path=path,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        origin="https://publisher.example/a",
        route="download",
    )


@pytest.fixture
def hub(monkeypatch):
    """A backup of one source's two files (one in LFS, one small), installed over the guard, with no token around."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    return _new_hub().install(monkeypatch)


def _new_hub() -> FakeHub:
    hub = FakeHub()
    hub.add(A_ZIP, ARCHIVE)
    hub.add(NOTES, TABLE, route="sidecar", small=True)
    return hub


def _no_sleep(seconds):
    pytest.fail(f"slept {seconds} s although nothing was worth waiting for")


def _fetch(hub, directory, path=A_ZIP, **kwargs) -> Path:
    kwargs.setdefault("sleep", _no_sleep)
    return sb.fetch_backup_file(hub.backup("alpha"), hub.entry(path), directory, **kwargs)


def _probe(hub, path=A_ZIP, **kwargs) -> sb.BackupProbe:
    kwargs.setdefault("sleep", _no_sleep)
    return sb.probe_backup_file(hub.backup("alpha"), hub.entry(path), **kwargs)


def _where(directory, entry) -> Path:
    """Where the file of ``entry`` lands in ``directory``, as the docstring states it."""
    return Path(directory) / entry.sha256[:16] / entry.path


def _left_in(directory) -> list:
    """Every file under ``directory``, as paths relative to it: what a fetch left behind."""
    directory = Path(directory)
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if not path.is_dir())


def _rot(path: Path, data: bytes) -> None:
    """Replace a file's bytes the way a failing disk does: without a trace in its mtime.

    The client believes its own record of a file that was not written to since, and then
    hands the file back unasked. Keeping the mtime makes that the certain case here
    rather than a matter of how fast the test ran.
    """
    before = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not let the test make a symlink")


def _installed_version():
    try:
        return importlib.metadata.version("planktonzilla")
    except importlib.metadata.PackageNotFoundError:
        return None


# --- (a) The pins file ----------------------------------------------------------------------


def test_valid_pins_are_returned_as_they_are():
    pins = _pins()
    assert sb.validate_backup_pins(pins) is pins


@pytest.mark.parametrize("pins", [None, [], "pins", 1])
def test_the_top_level_must_be_a_mapping(pins):
    assert "mapping" in _refusal(pins)


@pytest.mark.parametrize("value", [ABSENT, None, 0, 2, "1"])
def test_only_the_format_this_code_reads_is_accepted(value):
    assert "format" in _refusal(_top("format", value))


@pytest.mark.parametrize("value", [True, 1.0], ids=repr)
def test_the_format_is_the_number_one_and_nothing_that_merely_equals_it(value):
    # Both compare equal to 1, and neither is what this code writes: the file would not come back as rendered.
    assert value == sb.PINS_FORMAT
    assert "format" in _refusal(_top("format", value))


@pytest.mark.parametrize("value", [ABSENT, None, 5, "", "raw-backup", "owner/name/extra", "owner/na me", "/name", "owner/"])
def test_the_repo_id_must_be_an_owner_and_a_name(value):
    assert "repo_id" in _refusal(_top("repo_id", value))


@pytest.mark.parametrize("value", ["../..", "-owner/name", "owner/name-", "owner/.name", "owner/name.git", "ow--ner/name"])
def test_a_repo_id_the_hub_client_would_refuse_is_refused_with_the_pins(value):
    # An owner and a name by their shape, and a name the client rejects before it sends anything: found here,
    # the mistake names the pins file; left to the first download, it would stop a build that had already begun.
    with pytest.raises(hub_errors.HFValidationError):
        huggingface_hub.utils.validate_repo_id(value)

    message = _refusal(_top("repo_id", value))

    assert message.startswith("Invalid backup pins (configs/other_pins.json)") and repr(value) in message


@pytest.mark.parametrize("value", [None, 5, "", "ee" * 31, "ee" * 33, "EE" * 32, "g" * 64], ids=repr)
def test_the_manifest_s_sha256_when_given_is_64_lowercase_hex_characters(value):
    assert sb.validate_backup_pins(_top("manifest_sha256", "ee" * 32))
    assert "manifest_sha256" in _refusal(_top("manifest_sha256", value))


@pytest.mark.parametrize("value", [None, 20261217, ["2026-12-17"]], ids=repr)
def test_the_manifest_s_date_when_given_is_a_string(value):
    assert sb.validate_backup_pins(_top("manifest_updated", "2026-12-17"))
    assert "manifest_updated" in _refusal(_top("manifest_updated", value))


@pytest.mark.parametrize(
    "value",
    [
        ABSENT,
        None,
        7,
        "main",
        "refs/pr/1",
        "v1.0",
        REVISION[:12],
        REVISION[:39],
        REVISION + "0",
        REVISION.upper(),
        "g" * 40,
    ],
)
def test_the_revision_must_be_a_full_commit_id_never_a_name_that_can_move(value):
    # A branch or a tag where the commit belongs would let the files change under their checksums.
    message = _refusal(_top("revision", value))
    assert "revision" in message and "commit" in message


@pytest.mark.parametrize("value", [ABSENT, None, [], "alpha"])
def test_the_sources_must_be_a_mapping(value):
    assert "sources" in _refusal(_top("sources", value))


@pytest.mark.parametrize("name", ["", "alpha/beta", ".", "..", 7])
def test_a_source_name_is_one_folder_name(name):
    pins = _pins()
    pins["sources"][name] = []
    assert repr(name) in _refusal(pins)


@pytest.mark.parametrize("files", [None, {}, "alpha/a.zip"])
def test_the_files_of_a_source_must_be_a_list(files):
    pins = _pins()
    pins["sources"]["beta"] = files
    assert "«beta»" in _refusal(pins)


def test_a_source_may_have_no_file_at_all():
    pins = _pins()
    pins["sources"]["gamma"] = []
    assert sb.source_backup(sb.validate_backup_pins(pins), "gamma").entries == ()


@pytest.mark.parametrize("key", sb.ENTRY_KEYS)
def test_a_file_must_have_every_key(key):
    message = _refusal(_file(key, ABSENT, source="alpha", index=1))
    assert "«alpha» file 1" in message and "keys" in message


def test_a_file_must_have_no_other_key():
    # The manifest's files carry more than the pins do; pins that kept a stray key would no longer be what
    # ``render_backup_pins`` writes.
    message = _refusal(_file("note", "kept by mistake"))
    assert "«alpha» file 0" in message and "keys" in message


@pytest.mark.parametrize("entry", [None, "alpha/a.zip", ["alpha/a.zip", 1472]])
def test_a_file_must_be_a_mapping(entry):
    pins = _pins()
    pins["sources"]["alpha"][2] = entry
    assert "«alpha» file 2" in _refusal(pins)


@pytest.mark.parametrize(
    "path",
    [
        5,
        "",
        "/alpha/a.zip",
        "alpha/../beta/b.zip",
        "alpha/./a.zip",
        "alpha//a.zip",
        "alpha/",
        "alpha\\a.zip",
        # A backslash INSIDE the source's own folder: where it is a separator, the path names another place
        # than the one that was checked.
        "alpha/a\\b.zip",
        "alpha/..\\b.zip",
        "alpha/a\x00.zip",
        "a.zip",
        "alpha",
        "beta/a.zip",
        "alphabet/a.zip",
    ],
)
def test_a_path_must_be_plain_relative_and_inside_its_own_source_folder(path):
    # A path that leaves its source's folder would let one source's pins name another's file.
    message = _refusal(_file("path", path))
    assert "«alpha» file 0" in message and "path" in message


# Segments that Windows reads as naming a drive. The client reads every segment of a file's name that way, on
# every system, so that a file fetched on one cannot leave its directory on another.
DRIVE_LIKE_PATHS = ["alpha/c:archive.zip", "alpha/tables/C:notes.tsv", "alpha/c:", "alpha/1:a.zip", "alpha/é:a.zip"]


@pytest.mark.parametrize("path", DRIVE_LIKE_PATHS)
def test_a_path_the_hub_client_would_refuse_to_download_is_refused_with_the_pins(path):
    # The client checks the name before it sends anything and raises a plain ValueError. Left to the first
    # download, that would read as a transfer that failed: retried with its waits, then held against the
    # whole repo, in every build, although the Hub was asked nothing. Found here, it names the pins file.
    message = _refusal(_file("path", path))
    assert "«alpha» file 0" in message and repr(path) in message and "not a plain relative path" in message


def test_no_path_the_pins_accept_is_one_the_installed_client_refuses_to_download():
    refuse = getattr(importlib.import_module("huggingface_hub._local_folder"), "_validate_relative_filename", None)
    if refuse is None:
        pytest.skip("this client checks no file name before it downloads")
    with pytest.raises(ValueError, match="Invalid filename"):
        refuse("alpha/c:archive.zip")
    accepted = []
    spellings = ["ab:c.zip", ":a.zip", "a.zip:", "a:b:c", "..a/b...zip", "~/a.zip", "$HOME/a.zip", "con", "a b.zip", "é/ü.zip"]
    for path in [A_ZIP, *DRIVE_LIKE_PATHS, *(f"alpha/{spelling}" for spelling in spellings)]:
        try:
            sb.validate_backup_pins(_file("path", path))
        except ValueError:
            continue
        refuse(path)
        accepted.append(path)
    # A colon anywhere else in a name is no drive: the rule refuses what the client refuses, and no more than that.
    assert {A_ZIP, "alpha/ab:c.zip", "alpha/:a.zip", "alpha/a.zip:", "alpha/con"} <= set(accepted)
    assert not set(accepted) & set(DRIVE_LIKE_PATHS)


def test_a_path_may_be_listed_only_once():
    pins = _pins()
    pins["sources"]["alpha"][1]["path"] = "alpha/a.zip"
    message = _refusal(pins)
    assert "«alpha» file 1" in message and "alpha/a.zip" in message and "twice" in message


def test_two_files_of_one_source_cannot_share_a_download_directory():
    # The directory a file is fetched into is named after the first 16 hex of its sha256 and is emptied before
    # the fetch: a second file of the same content (or of a checksum that begins alike) would remove the first.
    pins = _pins()
    pins["sources"]["alpha"][2]["sha256"] = "aa" * 8 + "ee" * 24
    message = _refusal(pins)
    assert "«alpha» file 2" in message and "alpha/a.zip" in message and "download directory" in message


def test_two_sources_may_hold_files_of_the_same_content():
    # Each source keeps its copies in a directory of its own, so the same bytes in two sources do not meet.
    pins = _pins()
    pins["sources"]["beta"][0]["sha256"] = pins["sources"]["alpha"][0]["sha256"]
    assert sb.validate_backup_pins(pins) is pins


@pytest.mark.parametrize("size", [-1, 1.5, 1472.0, "1472", True, None])
def test_a_size_is_a_whole_number_of_bytes(size):
    message = _refusal(_file("size", size))
    assert "alpha/a.zip" in message and "size" in message


def test_an_empty_file_can_be_pinned():
    assert sb.validate_backup_pins(_file("size", 0))


@pytest.mark.parametrize("sha256", [None, 5, "", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "sha256:" + "a" * 57])
def test_a_sha256_is_64_lowercase_hex_characters(sha256):
    message = _refusal(_file("sha256", sha256))
    assert "alpha/a.zip" in message and "sha256" in message


@pytest.mark.parametrize("key", ["origin", "route"])
@pytest.mark.parametrize("value", [None, 5, ["download"]])
def test_origin_and_route_are_strings(key, value):
    message = _refusal(_file(key, value))
    assert "alpha/a.zip" in message and key in message


def test_a_route_is_not_empty():
    message = _refusal(_file("route", ""))
    assert "alpha/a.zip" in message and "route" in message


def test_a_refusal_names_the_file_of_the_source_it_is_about():
    message = _refusal(_file("size", -7, source="beta", index=0), where="/etc/planktonzilla/pins.json")
    assert message.startswith("Invalid backup pins (/etc/planktonzilla/pins.json)")
    assert "«beta» file 0" in message and "beta/b.zip" in message and "-7" in message


def test_pins_are_loaded_from_a_path_given_as_text_or_as_a_path(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(_pins()), encoding="utf-8")
    assert sb.load_backup_pins(path) == _pins()
    assert sb.load_backup_pins(str(path)) == _pins()


def test_the_pins_file_is_read_anew_each_time(tmp_path):
    # An importer is given a path, and a path can be given other content between two builds.
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(_pins()), encoding="utf-8")
    sb.load_backup_pins(path)
    path.write_text(json.dumps(_top("repo_id", "someone/else")), encoding="utf-8")
    assert sb.load_backup_pins(path)["repo_id"] == "someone/else"


def test_a_missing_pins_file_is_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        sb.load_backup_pins(tmp_path / "nowhere.json")


@pytest.mark.parametrize("text", ["", "{", '{"format": 1,}', "format: 1"])
def test_a_pins_file_that_is_not_json_is_refused_by_name(tmp_path, text):
    path = tmp_path / "pins.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        sb.load_backup_pins(path)
    assert str(path) in str(refused.value) and "JSON" in str(refused.value)


@pytest.mark.parametrize("encoding", ["utf-16", "latin-1"])
def test_a_pins_file_in_another_encoding_is_refused_by_name(tmp_path, encoding):
    # What a Windows shell writes by default (UTF-16), or an editor set to a legacy code page.
    path = tmp_path / "pins.json"
    path.write_bytes(json.dumps(_top("repo_id", "plancton-tests/dépôt"), ensure_ascii=False).encode(encoding))
    with pytest.raises(ValueError) as refused:
        sb.load_backup_pins(path)
    assert str(path) in str(refused.value)


def test_a_pins_file_with_invalid_pins_is_refused_by_name(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(_top("revision", "main")), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        sb.load_backup_pins(path)
    assert str(path) in str(refused.value) and "revision" in str(refused.value)


def test_the_committed_pins_load_and_are_the_default():
    assert sb.DEFAULT_PINS_PATH == Path(sb.__file__).parent / "raw_backup_pins.json"
    pins = sb.load_backup_pins()
    assert pins == sb.load_backup_pins(sb.DEFAULT_PINS_PATH)
    assert pins["format"] == sb.PINS_FORMAT
    for source in pins["sources"]:
        backup = sb.source_backup(pins, source)
        assert (backup.repo_id, backup.revision, backup.source) == (pins["repo_id"], pins["revision"], source)
        assert backup.entries, f"«{source}» is pinned with no file"


def test_the_committed_pins_are_byte_for_byte_what_the_renderer_writes():
    # One function writes the file, so regenerating unchanged pins changes no byte. A hand edit breaks this.
    assert sb.render_backup_pins(sb.load_backup_pins()).encode("utf-8") == sb.DEFAULT_PINS_PATH.read_bytes()


def test_the_committed_pins_can_be_looked_up_without_ambiguity():
    pins = sb.load_backup_pins()
    seen = {}
    for source in pins["sources"]:
        entries = sb.source_backup(pins, source).entries
        names = [entry.name for entry in entries]
        urls = [entry.origin for entry in entries if entry.route in sb.URL_ROUTES]
        # ``named`` and ``for_origin`` answer with ONE entry: two candidates would make them pick silently.
        assert len(set(names)) == len(names), f"«{source}» pins two files of the same name"
        assert len(set(urls)) == len(urls), f"«{source}» pins two files for one publisher URL"
        # A file's download directory is named after the first 16 hex of its sha256 and is emptied
        # before the file is fetched: two files in one directory would remove each other.
        for entry in entries:
            first_there = seen.setdefault(entry.sha256[:16], entry.path)
            assert first_there == entry.path, "two pinned files share a download directory"


def test_the_pin_of_the_bundled_archive_describes_the_archive_in_this_repository():
    pins = sb.load_backup_pins()
    bundled = [entry for source in pins["sources"] for entry in sb.source_backup(pins, source).for_route("bundled")]
    assert bundled, "no source is pinned as bundled any more: this test has lost its subject"
    for entry in bundled:
        assert sb.pin_problem(sb.DEFAULT_PINS_PATH.parent / "public_data" / entry.name, entry) is None


def _manifest() -> dict:
    """A backup manifest as ``pz_backup_sources`` writes one, cut down to two sources."""

    def described(path, data, origin, route):
        return {
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "origin": origin,
            "route": route,
            "note": "the manifest says more about a file than the pins keep",
        }

    return {
        "format": 1,
        "repo_id": "plankton-tests/raw-backup",
        "updated": "2026-12-17",
        "generated_by": "pz_backup_sources",
        "sources": {
            "zeta": {
                "title": "Zeta, the source that sorts last and comes first",
                "license": "CC-BY-4.0",
                "files": [
                    described("zeta/z.zip", b"zeta", "https://publisher.example/z.zip", "download"),
                    described("zeta/a.tsv", b"table", "https://publisher.example/a.tsv", "sidecar"),
                ],
            },
            "alpha": {
                "title": "Alpha",
                "citation_apa": "Alpha et al. (2020) «Plancton»",
                "files": [described("alpha/a.zip", ARCHIVE, "the archive shipped with planktonzilla «lensless»", "bundled")],
            },
        },
    }


def test_pins_are_derived_from_a_manifest_keeping_its_order_and_only_the_pinned_keys():
    manifest = _manifest()
    pins = sb.pins_from_manifest(manifest, manifest_sha256="ee" * 32, revision=REVISION)

    assert list(pins) == ["format", "repo_id", "revision", "manifest_updated", "manifest_sha256", "sources"]
    assert (pins["format"], pins["repo_id"], pins["revision"]) == (sb.PINS_FORMAT, "plankton-tests/raw-backup", REVISION)
    assert (pins["manifest_updated"], pins["manifest_sha256"]) == ("2026-12-17", "ee" * 32)
    # The manifest's order is the registry's, not the alphabet's.
    assert list(pins["sources"]) == ["zeta", "alpha"]
    assert [item["path"] for item in pins["sources"]["zeta"]] == ["zeta/z.zip", "zeta/a.tsv"]
    for source, record in manifest["sources"].items():
        for item, described in zip(pins["sources"][source], record["files"], strict=True):
            assert list(item) == list(sb.ENTRY_KEYS)
            assert item == {key: described[key] for key in sb.ENTRY_KEYS}


def test_pins_derived_from_a_manifest_are_valid_and_stable_through_the_file():
    pins = sb.pins_from_manifest(_manifest(), manifest_sha256="ee" * 32, revision=REVISION)
    text = sb.render_backup_pins(pins)
    assert json.loads(text) == pins
    assert sb.render_backup_pins(json.loads(text)) == text
    assert sb.source_backup(pins, "zeta").for_origin("https://publisher.example/a.tsv").path == "zeta/a.tsv"


def test_the_pins_file_is_written_readably_and_ends_with_a_newline():
    text = sb.render_backup_pins(sb.pins_from_manifest(_manifest(), manifest_sha256="ee" * 32, revision=REVISION))
    assert text.endswith("\n}\n") and text.startswith('{\n "format": 1,\n "repo_id": "plankton-tests/raw-backup",\n')
    # Kept as written, not escaped: the origins are read by people.
    assert "«lensless»" in text


def test_pins_derived_from_a_manifest_without_a_date_carry_none():
    # A null where the date belongs would not be valid pins: the key is left out, as the validator allows.
    manifest = _manifest()
    del manifest["updated"]

    pins = sb.pins_from_manifest(manifest, manifest_sha256="ee" * 32, revision=REVISION)

    assert list(pins) == ["format", "repo_id", "revision", "manifest_sha256", "sources"]
    assert json.loads(sb.render_backup_pins(pins)) == pins


def test_pins_are_not_derived_for_a_revision_that_can_move():
    with pytest.raises(ValueError) as refused:
        sb.pins_from_manifest(_manifest(), manifest_sha256="ee" * 32, revision="main")
    assert "manifest.json" in str(refused.value) and "revision" in str(refused.value)


def test_invalid_pins_are_not_rendered():
    with pytest.raises(ValueError):
        sb.render_backup_pins(_top("revision", "main"))


def test_a_source_the_pins_do_not_describe_is_refused_with_the_ones_they_do():
    with pytest.raises(ValueError) as refused:
        sb.source_backup(_pins(), "gamma")
    message = str(refused.value)
    assert "«gamma»" in message and "alpha, beta" in message and "backup_source" in message


def test_the_pins_helper_writes_a_file_the_module_loads(tmp_path):
    sources = {
        "alpha": {"a.zip": ARCHIVE, "notes.tsv": Pinned(TABLE, origin="https://publisher.example/n.tsv", route="sidecar")},
        "beta": {"b.zip": b"beta"},
    }
    path, backups = write_pins(tmp_path, sources)

    pins = sb.load_backup_pins(path)
    assert path.read_bytes() == sb.render_backup_pins(pins).encode("utf-8")
    assert (pins["repo_id"], pins["revision"]) == (REPO_ID, REVISION)
    assert list(backups) == ["alpha", "beta"] and backups["alpha"] == sb.source_backup(pins, "alpha")
    archive, notes = backups["alpha"].entries
    assert (archive.path, archive.size, archive.sha256) == ("alpha/a.zip", len(ARCHIVE), hashlib.sha256(ARCHIVE).hexdigest())
    assert (notes.origin, notes.route) == ("https://publisher.example/n.tsv", "sidecar")
    assert FakeHub.holding(sources).write_pins(tmp_path / "again").read_bytes() == path.read_bytes()


# --- (b) A source's slice of the pins -------------------------------------------------------


def test_the_constants_other_modules_build_on():
    assert sb.PINS_FORMAT == 1
    assert sb.RAW_FILES_FROM == ("backup", "backup_only", "origin")
    assert sb.ENTRY_KEYS == ("path", "size", "sha256", "origin", "route")
    assert sb.URL_ROUTES == ("download", "sidecar")
    assert (sb.MANIFEST_ROUTE, sb.SHARD_ROUTE) == ("ecotaxa-manifest", "ecotaxa-vault")
    assert (sb.ACCESS, sb.UNREACHABLE, sb.FILE) == ("access", "unreachable", "file")
    # A quarter of an hour for a refusal, five minutes for a Hub that did not answer.
    assert (sb.ACCESS_COOL_DOWN, sb.UNREACHABLE_COOL_DOWN) == (900, 300)


def test_a_source_s_slice_holds_its_files_in_the_pins_order():
    backup = sb.source_backup(_pins(), "alpha")
    assert (backup.repo_id, backup.revision, backup.source) == ("plankton-tests/raw-backup", REVISION, "alpha")
    assert [entry.path for entry in backup.entries] == [
        "alpha/a.zip",
        "alpha/tables/notes.tsv",
        "alpha/vignettes-00000-of-00001.tar",
    ]
    first = backup.entries[0]
    assert (first.size, first.sha256, first.origin, first.route) == (
        1472,
        "aa" * 32,
        "https://publisher.example/alpha/a.zip",
        "download",
    )
    assert sb.source_backup(_pins(), "beta").entries[0].path == "beta/b.zip"


def test_an_entry_s_name_is_the_last_segment_of_its_path():
    assert [entry.name for entry in sb.source_backup(_pins(), "alpha").entries] == [
        "a.zip",
        "notes.tsv",
        "vignettes-00000-of-00001.tar",
    ]


def test_entries_and_slices_cannot_be_changed():
    backup = sb.source_backup(_pins(), "alpha")
    with pytest.raises(dataclasses.FrozenInstanceError):
        backup.revision = "main"
    with pytest.raises(dataclasses.FrozenInstanceError):
        backup.entries[0].sha256 = "00" * 32


def test_the_backup_copy_of_a_publisher_url_is_found_by_that_exact_url():
    backup = sb.source_backup(_pins(), "alpha")
    assert backup.for_origin("https://publisher.example/alpha/a.zip") is backup.entries[0]
    assert backup.for_origin("https://publisher.example/notes.tsv") is backup.entries[1]


@pytest.mark.parametrize(
    "url",
    [
        "https://publisher.example/alpha/a.zip/",
        "https://publisher.example/alpha/a.zip?download=1",
        "https://publisher.example/alpha/a.zip#fragment",
        "http://publisher.example/alpha/a.zip",
        "https://PUBLISHER.example/alpha/a.zip",
        "https://publisher.example/alpha/A.zip",
        "https://publisher.example/alpha/a.zi",
        "publisher.example/alpha/a.zip",
        " https://publisher.example/alpha/a.zip",
        "",
    ],
)
def test_a_url_that_differs_by_anything_is_another_file(url):
    # Another URL is another request, which may well answer with another file.
    assert sb.source_backup(_pins(), "alpha").for_origin(url) is None


def test_only_the_routes_whose_origin_is_the_file_s_own_url_stand_for_a_url():
    # An API endpoint or a landing page is where a file came from, never an address that serves it.
    assert sb.source_backup(_pins(), "alpha").for_origin("https://ecotaxa.example/api/object_set/1/query") is None
    assert sb.source_backup(_pins(), "beta").for_origin("https://etsin.example/dataset/b") is None


def test_entries_are_listed_by_route_in_the_pins_order():
    pins = _pins()
    pins["sources"]["alpha"].append(
        {
            "path": "alpha/b.zip",
            "size": 1,
            "sha256": "ee" * 32,
            "origin": "https://publisher.example/b.zip",
            "route": "download",
        }
    )
    backup = sb.source_backup(pins, "alpha")
    assert [entry.path for entry in backup.for_route("download")] == ["alpha/a.zip", "alpha/b.zip"]
    assert backup.for_route(sb.SHARD_ROUTE) == (backup.entries[2],)
    assert backup.for_route("manual") == ()


def test_an_entry_is_found_by_its_file_name():
    backup = sb.source_backup(_pins(), "alpha")
    assert backup.named("notes.tsv") is backup.entries[1]
    assert backup.named("tables/notes.tsv") is None
    assert backup.named("NOTES.TSV") is None
    assert backup.named("b.zip") is None


def test_the_url_of_an_entry_is_its_address_at_the_pinned_revision():
    backup = sb.source_backup(_pins(), "alpha")
    assert backup.url(backup.entries[1]) == (
        f"{hub_constants.ENDPOINT}/datasets/plankton-tests/raw-backup/resolve/{REVISION}/alpha/tables/notes.tsv"
    )


def test_a_backup_is_described_by_its_repo_and_short_commit():
    assert sb.source_backup(_pins(), "alpha").description == "plankton-tests/raw-backup@0123456789ab"


# --- (c) A local file against its pin -------------------------------------------------------


def test_a_file_s_sha256_is_computed_over_all_of_it(tmp_path, monkeypatch):
    # Read in chunks: with a chunk of 7 bytes the file takes many, and its last one is short.
    monkeypatch.setattr(sb, "CHUNK_BYTES", 7)
    path = tmp_path / "file.bin"
    path.write_bytes(ARCHIVE)
    assert sb.file_sha256(path) == hashlib.sha256(ARCHIVE).hexdigest()
    path.write_bytes(b"")
    assert sb.file_sha256(path) == hashlib.sha256(b"").hexdigest()


def test_the_pinned_file_has_no_problem(tmp_path):
    path = tmp_path / "a.zip"
    path.write_bytes(ARCHIVE)
    assert sb.pin_problem(path, _entry(ARCHIVE)) is None
    assert sb.pin_problem(str(path), _entry(ARCHIVE)) is None


def test_a_wrong_size_settles_it_without_reading_the_file(tmp_path, monkeypatch):
    # The size costs a stat, and settles nearly every wrong file without hashing tens of gigabytes.
    path = tmp_path / "a.zip"
    path.write_bytes(b"0123456789")

    def read(*args, **kwargs):
        pytest.fail("the file was read although its size had settled it")

    with monkeypatch.context() as patched:
        patched.setattr(sb, "file_sha256", read)
        patched.setattr("builtins.open", read)
        problem = sb.pin_problem(path, _entry(b"0123456789abc"))
    assert "10" in problem and "13" in problem


def test_other_bytes_of_the_right_size_are_told_apart_by_the_sha256(tmp_path):
    path = tmp_path / "a.zip"
    path.write_bytes(bytes(len(ARCHIVE)))
    problem = sb.pin_problem(path, _entry(ARCHIVE))
    assert problem is not None and "sha256" in problem


# --- (d) Fetching a pinned file --------------------------------------------------------------


def test_a_file_lands_under_its_checksum_and_is_the_pinned_one(hub, tmp_path):
    entry = hub.entry(A_ZIP)
    fetched = _fetch(hub, tmp_path / "backup")

    assert isinstance(fetched, Path)
    assert fetched == tmp_path / "backup" / entry.sha256[:16] / "alpha" / "a.zip"
    assert fetched.read_bytes() == ARCHIVE
    (call,) = hub.calls
    assert call.function == DOWNLOAD and call.outcome == "written"
    assert (call.repo_id, call.repo_type, call.revision, call.filename) == (REPO_ID, "dataset", REVISION, A_ZIP)
    assert call.local_dir == tmp_path / "backup" / entry.sha256[:16]


def test_a_file_in_a_subfolder_of_its_source_lands_the_same_way(hub, tmp_path):
    fetched = _fetch(hub, str(tmp_path), NOTES)
    assert fetched == _where(tmp_path, hub.entry(NOTES)) and fetched.read_bytes() == TABLE


def test_each_file_has_a_directory_of_its_own(hub, tmp_path):
    # ``datasets`` keys an extraction on the archive's path: other bytes must never turn up at a path already used.
    first, second = _fetch(hub, tmp_path), _fetch(hub, tmp_path, NOTES)
    assert first.relative_to(tmp_path).parts[0] != second.relative_to(tmp_path).parts[0]
    hub.add(A_ZIP, ARCHIVE + b"a later edition")
    assert _fetch(hub, tmp_path) != first


def test_a_verified_copy_is_reused_without_any_request(hub, tmp_path):
    first = _fetch(hub, tmp_path)
    hub.fail(UNREACHABLE)
    assert _fetch(hub, tmp_path) == first
    assert len(hub.calls) == 1


def test_a_copy_is_recognised_by_its_bytes_not_by_who_put_it_there(hub, tmp_path):
    target = _where(tmp_path, hub.entry(A_ZIP))
    target.parent.mkdir(parents=True)
    target.write_bytes(ARCHIVE)
    assert _fetch(hub, tmp_path) == target
    assert hub.calls == []


def test_the_path_is_the_same_text_fetched_or_reused_through_a_symlink(hub, tmp_path):
    # ``datasets`` extracts what it is handed and keys the extraction on that path as spelled: two
    # spellings of one archive would be extracted twice. The client answers with the RESOLVED one.
    (tmp_path / "disk").mkdir()
    _symlink(tmp_path / "data", tmp_path / "disk")
    entry = hub.entry(A_ZIP)

    fetched = _fetch(hub, tmp_path / "data")
    reused = _fetch(hub, tmp_path / "data")

    assert str(fetched) == str(reused) == str(tmp_path / "data" / entry.sha256[:16] / entry.path)
    assert (tmp_path / "disk" / entry.sha256[:16] / entry.path).read_bytes() == ARCHIVE
    assert len(hub.calls) == 1


def test_a_relative_directory_gives_the_same_absolute_path_fetched_or_reused(hub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    entry = hub.entry(A_ZIP)
    expected = os.path.abspath(os.path.join("copies", entry.sha256[:16], entry.path))

    assert str(_fetch(hub, "copies")) == expected
    assert str(_fetch(hub, Path("copies"))) == expected
    assert len(hub.calls) == 1


@pytest.mark.parametrize("damaged", [bytes(len(ARCHIVE)), ARCHIVE[:-1], b""], ids=["other-bytes", "truncated", "empty"])
def test_a_copy_that_is_not_the_pinned_file_is_discarded_and_fetched_again(hub, tmp_path, caplog, damaged):
    target = _fetch(hub, tmp_path)
    _rot(target, damaged)
    caplog.set_level(logging.WARNING, logger=sb.logger.name)
    caplog.clear()

    assert _fetch(hub, tmp_path) == target
    assert target.read_bytes() == ARCHIVE
    # Said, with what is wrong with it: a copy that keeps rotting is a disk to look at.
    [said] = [record.getMessage() for record in caplog.records]
    assert said.startswith(
        f"The copy of «{A_ZIP}» of the backup {REPO_ID}@{REVISION[:12]} at {target} is not the pinned file ("
    )
    assert said.endswith("); fetching it again.") and sb.pin_problem(target, hub.entry(A_ZIP)) is None
    _first, second = hub.calls
    # Really transferred: the client, asked with the bad copy still in place, would have handed it back.
    assert second.outcome == "written"
    assert second.force_download is False


@pytest.mark.parametrize("failure", [GATED, UNREACHABLE, SERVER_ERROR, MISSING], ids=str)
def test_a_bad_copy_is_never_handed_back_when_the_hub_cannot_serve_a_good_one(hub, tmp_path, failure):
    target = _fetch(hub, tmp_path)
    _rot(target, bytes(len(ARCHIVE)))
    hub.fail(failure)

    with pytest.raises(sb.BackupUnavailableError):
        _fetch(hub, tmp_path)
    assert not target.exists()
    assert [call.outcome for call in hub.calls] == ["written", "raised"]


def test_force_fetches_again_although_the_copy_is_good(hub, tmp_path):
    target = _fetch(hub, tmp_path)
    assert _fetch(hub, tmp_path, force=True) == target

    assert target.read_bytes() == ARCHIVE
    assert [call.outcome for call in hub.calls] == ["written", "written"]
    # Never the client's own force: with it every refusal becomes a bare ValueError, and a gated repo
    # could no longer be told from a glitch.
    assert [call.force_download for call in hub.calls] == [False, False]


def test_a_forced_fetch_reports_a_gated_repo_as_such(hub, tmp_path):
    _fetch(hub, tmp_path)
    hub.fail(GATED)
    with pytest.raises(sb.BackupUnavailableError) as refused:
        _fetch(hub, tmp_path, force=True)
    assert refused.value.cause == sb.ACCESS and "gated" in refused.value.reason
    assert len(hub.calls) == 2


def test_a_forced_fetch_during_an_outage_does_not_cost_the_copy_there_is(hub, tmp_path):
    # ``force`` discards the copy before it asks for another. With an outage on record there is no asking,
    # so nothing may be discarded: the one good copy would be gone, and no way to get it back.
    target = _fetch(hub, tmp_path)
    hub.fail(UNREACHABLE, path=NOTES)
    with pytest.raises(sb.BackupUnavailableError):
        _fetch(hub, tmp_path, NOTES)

    with pytest.raises(sb.BackupUnavailableError) as refused:
        _fetch(hub, tmp_path, force=True)

    assert refused.value.remembered and refused.value.cause == sb.UNREACHABLE
    assert target.read_bytes() == ARCHIVE
    assert len(hub.calls) == 2
    # And without ``force`` that copy is served, outage or not.
    assert _fetch(hub, tmp_path) == target


@pytest.mark.parametrize(("given", "passed"), [(TOKEN, TOKEN), ("", None), (None, None)])
def test_the_token_is_passed_on_and_an_empty_one_is_no_token(hub, tmp_path, given, passed):
    # None lets the client find HF_TOKEN or the saved login by itself; an empty string would be sent as a token.
    _fetch(hub, tmp_path, token=given)
    sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), token=given)
    assert [call.token for call in hub.calls] == [passed, passed]


# One token as a variable may hold it: read from a file that ends in a newline, from an env file with CRLF
# line ends, pasted with a blank, or wrapped by whatever printed it.
DIRTY_SPELLINGS = [
    TOKEN + "\n",
    TOKEN + "\r\n",
    TOKEN + "\r",
    TOKEN + " ",
    "\t" + TOKEN,
    "test-\r\ntoken",
    " \n" + TOKEN + " \r\n",
]
BLANK_TOKENS = ["\n", "\r\n", " ", " \t\r\n "]


@pytest.mark.parametrize("spelled", DIRTY_SPELLINGS, ids=repr)
def test_a_token_reaches_the_client_without_the_line_ends_and_blanks_it_came_with(hub, tmp_path, spelled):
    # The client cleans a token it finds by itself and sends one it is HANDED as it came. A line end in the
    # ``Authorization`` header is refused by the HTTP layer, in an error that quotes the header in full.
    _fetch(hub, tmp_path, token=spelled)
    _probe(hub, token=spelled)
    assert [call.token for call in hub.calls] == [TOKEN, TOKEN]


@pytest.mark.parametrize("blank", BLANK_TOKENS, ids=repr)
def test_a_token_that_is_nothing_but_blanks_is_no_token(hub, tmp_path, blank):
    _fetch(hub, tmp_path, token=blank)
    _probe(hub, token=blank)
    assert [call.token for call in hub.calls] == [None, None]


@pytest.mark.parametrize(
    ("given", "cleaned"),
    [
        (None, None),
        ("", None),
        (TOKEN, TOKEN),
        *[(spelled, TOKEN) for spelled in DIRTY_SPELLINGS],
        *[(blank, None) for blank in BLANK_TOKENS],
        # Only CR and LF go from the middle: a blank there is part of what was given, and not this code's to judge.
        ("test token", "test token"),
        ("test\ttoken\n", "test\ttoken"),
    ],
    ids=repr,
)
def test_a_cleaned_token_has_no_line_end_anywhere_and_no_blank_around_it(given, cleaned):
    assert sb.clean_token(given) == cleaned


def test_a_token_is_cleaned_exactly_as_the_installed_client_cleans_the_ones_it_finds_by_itself():
    # ``HF_TOKEN=<token>\n`` works when the client reads the variable. It must work the same handed over.
    theirs = getattr(importlib.import_module("huggingface_hub.utils._auth"), "_clean_token", None)
    if theirs is None:
        pytest.skip("this client has no ``_clean_token`` to hold ours against")
    for spelled in [TOKEN, "", "test token", "\x0b" + TOKEN + "\x0c", "te\nst\r-to\r\nken", *DIRTY_SPELLINGS, *BLANK_TOKENS]:
        assert sb.clean_token(spelled) == theirs(spelled), repr(spelled)


def test_the_progress_bar_is_the_client_s_own_unless_silenced(hub, tmp_path):
    _fetch(hub, tmp_path / "shown")
    _fetch(hub, tmp_path / "also-shown", show_progress=True)
    _fetch(hub, tmp_path / "silent", show_progress=False)

    shown, also_shown, silent = (call.tqdm_class for call in hub.calls)
    assert shown is None and also_shown is None
    # FakeHub has just driven this class through a whole transfer, as the client does; built the same
    # way once more, it must still be a bar that draws nothing.
    with silent(unit="B", unit_scale=True, total=len(ARCHIVE), initial=0, desc="a.zip") as bar:
        bar.update(len(ARCHIVE))
        assert bar.disable is True


def test_requests_identify_themselves_as_planktonzilla(hub, tmp_path):
    _fetch(hub, tmp_path)
    sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP))
    assert [(call.library_name, call.library_version) for call in hub.calls] == [("planktonzilla", _installed_version())] * 2


@pytest.mark.parametrize("held", [bytes(len(ARCHIVE)), b"another file altogether"], ids=["same-size", "other-size"])
def test_a_backup_that_holds_other_bytes_than_pinned_is_refused(hub, tmp_path, held):
    hub.replace(A_ZIP, held)

    with pytest.raises(sb.BackupPinMismatchError) as refused:
        _fetch(hub, tmp_path, attempts=5)

    error = refused.value
    assert isinstance(error, sb.BackupUnavailableError)
    assert (error.cause, error.whole_backup, error.remembered) == (sb.FILE, False, False)
    assert A_ZIP in str(error) and error.reason in str(error)
    if len(held) != len(ARCHIVE):
        assert str(len(held)) in error.reason and str(len(ARCHIVE)) in error.reason
    else:
        assert "sha256" in error.reason
    # One transfer from an empty directory is all the evidence needed: asking again would fetch the same bytes.
    assert len(hub.calls) == 1 and hub.calls[0].force_download is False
    assert _left_in(tmp_path) == []
    # It is this file that is wrong, not the backup that is out of reach: the next file is asked for.
    assert sb.remembered_outage(hub.backup("alpha")) is None
    assert _fetch(hub, tmp_path, NOTES).read_bytes() == TABLE


def test_what_a_killed_run_left_behind_is_removed_and_the_file_fetched_from_the_start(hub, tmp_path):
    # The client writes each download to a temporary file of a new name. A run that is killed leaves its
    # own behind, and no later call of the client reads it or removes it: it would stay for good, at up to
    # the size of the file, were the directory not emptied before the first attempt.
    entry = hub.entry(A_ZIP)
    leftover = hub.leave_killed_download(tmp_path / entry.sha256[:16], A_ZIP)
    assert leftover.stat().st_size == len(ARCHIVE) // 2

    fetched = _fetch(hub, tmp_path)

    assert fetched == _where(tmp_path, entry) and fetched.read_bytes() == ARCHIVE
    assert not leftover.exists()
    assert not [left for left in _left_in(tmp_path) if left.endswith(".incomplete")]
    assert [call.outcome for call in hub.calls] == ["written"]


def test_everything_in_the_file_s_directory_goes_before_the_first_attempt(hub, tmp_path):
    entry = hub.entry(A_ZIP)
    target = _fetch(hub, tmp_path)
    local_dir = tmp_path / entry.sha256[:16]
    _rot(target, bytes(len(ARCHIVE)))
    hub.leave_killed_download(local_dir, A_ZIP)
    (local_dir / "alpha" / "a.zip.part").write_bytes(b"left by something else")
    (local_dir / "notes").mkdir()
    (local_dir / "notes" / "todo.txt").write_bytes(b"nobody's")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "kept.bin").write_bytes(b"not this directory's")
    _symlink(local_dir / "link", tmp_path / "elsewhere")

    assert _fetch(hub, tmp_path) == target

    # The file and the record the client has just written, and nothing from before.
    assert _left_in(local_dir) == [".cache/huggingface/download/alpha/a.zip.metadata", "alpha/a.zip"]
    assert target.read_bytes() == ARCHIVE
    # A link went as a link: what it pointed to was never in this directory.
    assert (tmp_path / "elsewhere" / "kept.bin").read_bytes() == b"not this directory's"
    assert [call.outcome for call in hub.calls] == ["written", "written"]


def test_wrong_bytes_cost_one_download_whatever_an_earlier_run_left(hub, tmp_path):
    # Nothing of an earlier transfer goes into this one, so there is no local cause to rule out with a
    # second download: the same bytes would come again, 35 GB of them for the largest archive.
    entry = hub.entry(A_ZIP)
    hub.leave_killed_download(tmp_path / entry.sha256[:16], A_ZIP)
    hub.corrupt(A_ZIP, times=None)

    with pytest.raises(sb.BackupPinMismatchError):
        _fetch(hub, tmp_path, attempts=5)

    assert [call.outcome for call in hub.calls] == ["written"]
    assert _left_in(tmp_path) == []


def test_a_failed_transfer_leaves_nothing_for_the_next_attempt_to_build_on(hub, tmp_path, backup_waits):
    hub.fail(CUT, times=1)

    fetched = sb.fetch_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), tmp_path)

    assert fetched.read_bytes() == ARCHIVE
    assert [call.outcome for call in hub.calls] == ["raised", "written"]
    assert not [left for left in _left_in(tmp_path) if left.endswith(".incomplete")]
    assert backup_waits == [5]


def _somebody_s_work(directory: Path) -> Path:
    """A directory that is nobody's to empty, with a file and a folder in it."""
    (directory / "thesis").mkdir(parents=True)
    (directory / "thesis" / "chapter-1.tex").write_bytes(b"not this code's to remove")
    (directory / "notes.txt").write_bytes(b"nor this")
    return directory


def test_a_download_directory_that_is_a_symlink_is_not_followed_and_what_it_leads_to_is_not_touched(hub, tmp_path, caplog):
    # Emptying a directory goes through whatever stands in its place. Whoever can write where the copies are
    # kept could put a link there, and the next fetch would delete what the link leads to. So the link goes,
    # as the link it is, the file lands in a directory of its own, and the run says what it found.
    entry = hub.entry(A_ZIP)
    behind = _somebody_s_work(tmp_path / "somebody-s-work")
    local_dir = tmp_path / "copies" / entry.sha256[:16]
    local_dir.parent.mkdir()
    _symlink(local_dir, behind)
    caplog.set_level(logging.WARNING, logger=sb.logger.name)

    fetched = _fetch(hub, tmp_path / "copies")

    assert fetched == _where(tmp_path / "copies", entry) and fetched.read_bytes() == ARCHIVE
    assert local_dir.is_dir() and not local_dir.is_symlink()
    assert _left_in(behind) == ["notes.txt", "thesis/chapter-1.tex"]
    assert (behind / "thesis" / "chapter-1.tex").read_bytes() == b"not this code's to remove"
    assert [record.getMessage() for record in caplog.records] == [
        f"The download directory of «{A_ZIP}» of the backup {REPO_ID}@{REVISION[:12]}, {local_dir}, was a symbolic link to "
        f"{behind}: the link is removed, nothing behind it was touched, and the file is fetched into a directory of its "
        "own. To keep the backup copies on another disk, link their parent directory instead."
    ]
    assert [call.outcome for call in hub.calls] == ["written"]
    # Said once: the next run finds a directory like any other, and the copy in it.
    caplog.clear()
    assert _fetch(hub, tmp_path / "copies") == fetched
    assert caplog.records == [] and len(hub.calls) == 1


@pytest.mark.parametrize("leads_to", ["a copy that is not the pinned file", "a file", "nothing"])
def test_a_link_in_the_place_of_a_download_directory_goes_whatever_it_leads_to(hub, tmp_path, caplog, leads_to):
    entry = hub.entry(A_ZIP)
    elsewhere = tmp_path / "elsewhere"
    local_dir = tmp_path / "copies" / entry.sha256[:16]
    local_dir.parent.mkdir()
    if leads_to == "a copy that is not the pinned file":
        # The one case in which the directory behind the link looks like this code's own.
        (elsewhere / "alpha").mkdir(parents=True)
        (elsewhere / "alpha" / "a.zip").write_bytes(b"what an earlier pin named")
    elif leads_to == "a file":
        elsewhere.write_bytes(b"a file, where a directory was expected")
    _symlink(local_dir, elsewhere)
    before = {path: path.read_bytes() for path in elsewhere.rglob("*") if path.is_file()} if elsewhere.is_dir() else {}
    caplog.set_level(logging.WARNING, logger=sb.logger.name)

    fetched = _fetch(hub, tmp_path / "copies")

    assert fetched.read_bytes() == ARCHIVE and not local_dir.is_symlink()
    assert {path: path.read_bytes() for path in before} == before
    if leads_to == "a file":
        assert elsewhere.read_bytes() == b"a file, where a directory was expected"
    assert len([record for record in caplog.records if "was a symbolic link to" in record.getMessage()]) == 1


def test_a_verified_copy_reached_through_a_linked_download_directory_is_reused_and_nothing_is_removed(hub, tmp_path, caplog):
    # Nothing is emptied for a copy that is the pinned file, so there is nothing to protect: the bytes were
    # hashed, wherever they are kept. The link is replaced only by a fetch.
    entry = hub.entry(A_ZIP)
    behind = _somebody_s_work(tmp_path / "another-disk")
    (behind / "alpha").mkdir()
    (behind / "alpha" / "a.zip").write_bytes(ARCHIVE)
    local_dir = tmp_path / "copies" / entry.sha256[:16]
    local_dir.parent.mkdir()
    _symlink(local_dir, behind)
    caplog.set_level(logging.WARNING, logger=sb.logger.name)

    assert _fetch(hub, tmp_path / "copies") == _where(tmp_path / "copies", entry)

    assert local_dir.is_symlink() and hub.calls == [] and caplog.records == []
    assert _left_in(behind) == ["alpha/a.zip", "notes.txt", "thesis/chapter-1.tex"]
    # A forced fetch has to empty the directory, and does not empty this one.
    fetched = _fetch(hub, tmp_path / "copies", force=True)
    assert fetched.read_bytes() == ARCHIVE and not local_dir.is_symlink()
    assert _left_in(behind) == ["alpha/a.zip", "notes.txt", "thesis/chapter-1.tex"]


def test_the_copies_are_kept_on_another_disk_by_linking_their_parent_directory(hub, tmp_path, caplog):
    # Only a file's own directory is looked at: the directory the copies are kept in may be a link, as may
    # any directory above it, and a copy that is not the pinned file is replaced there, on the other disk.
    entry = hub.entry(A_ZIP)
    (tmp_path / "other-disk").mkdir()
    _symlink(tmp_path / "copies", tmp_path / "other-disk")
    caplog.set_level(logging.WARNING, logger=sb.logger.name)
    target = _fetch(hub, tmp_path / "copies")
    _rot(target, bytes(len(ARCHIVE)))

    assert _fetch(hub, tmp_path / "copies") == target == _where(tmp_path / "copies", entry)

    assert (tmp_path / "copies").is_symlink()
    assert (tmp_path / "other-disk" / entry.sha256[:16] / "alpha" / "a.zip").read_bytes() == ARCHIVE
    assert not [record for record in caplog.records if "symbolic link" in record.getMessage()]
    assert [call.outcome for call in hub.calls] == ["written", "written"]


@pytest.mark.parametrize("stuck", ["a file", "a directory"])
def test_a_directory_that_cannot_be_emptied_is_this_machine_s_fault_and_stops_the_fetch(hub, tmp_path, monkeypatch, stuck):
    # Carrying on would leave the client a file to hand back unasked, the same wrong one each time. And the
    # publisher's copy would land on the same disk: this is no reason to fall back.
    entry = hub.entry(A_ZIP)
    target = _fetch(hub, tmp_path)
    _rot(target, bytes(len(ARCHIVE)))
    refusal = PermissionError(errno.EACCES, "Permission denied")
    stray, unlink = tmp_path / entry.sha256[:16] / "stray.bin", os.unlink

    def refuse(*args, **kwargs):
        raise refusal

    def refuse_the_stray(path, *args, **kwargs):
        # ``sb.os`` is THE os module: refused for every path, the removal of the client's bookkeeping in the
        # subdirectories would fail first, and the stray's own removal would not be what is tested.
        if os.fspath(path) == str(stray):
            raise refusal
        return unlink(path, *args, **kwargs)

    if stuck == "a file":
        stray.write_bytes(b"")
        monkeypatch.setattr(sb.os, "unlink", refuse_the_stray)
    else:
        monkeypatch.setattr(sb.shutil, "rmtree", refuse)
    hub.max_calls = 5

    with pytest.raises(PermissionError) as raised:
        _fetch(hub, tmp_path)

    assert raised.value is refusal and not isinstance(raised.value, sb.BackupUnavailableError)
    # Where it happened, for whoever has to remove it by hand.
    assert any(str(tmp_path / entry.sha256[:16]) in note for note in raised.value.__notes__)
    # The Hub was not asked a second time, and nothing was recorded against it.
    assert [call.outcome for call in hub.calls] == ["written"]
    assert sb.remembered_outage(hub.backup("alpha")) is None


def test_a_stray_file_and_links_directly_in_a_download_directory_go_and_what_the_links_lead_to_stays(hub, tmp_path):
    # The pinned file itself sits a folder down (its path is <source>/<name>), so what lies directly in the
    # directory was put there by somebody else: it goes like the rest, a link as the link it is.
    entry = hub.entry(A_ZIP)
    target = _fetch(hub, tmp_path / "copies")
    directory = tmp_path / "copies" / entry.sha256[:16]
    elsewhere = _somebody_s_work(tmp_path / "elsewhere")
    (directory / "stray.bin").write_bytes(b"left by something else")
    _symlink(directory / "a-link-to-a-directory", elsewhere)
    (directory / "a-link-to-a-file").symlink_to(elsewhere / "notes.txt")
    _rot(target, bytes(len(ARCHIVE)))

    assert _fetch(hub, tmp_path / "copies") == target and target.read_bytes() == ARCHIVE

    assert sorted(child.name for child in directory.iterdir()) == [".cache", "alpha"]
    assert _left_in(elsewhere) == ["notes.txt", "thesis/chapter-1.tex"]
    assert (elsewhere / "notes.txt").read_bytes() == b"nor this"


REPO_URL = f"https://huggingface.co/datasets/{REPO_ID}"
# The remedy, and the two facts that explain a refusal to somebody who has done all of it.
GATED_REMEDY = ("gated", REPO_URL, "hf auth login", "HF_TOKEN", "takes precedence over a saved login", "fine-grained")
# What each answer to the question about the file is raised as by the client, the cause it has, and what the
# reason must at least say. A 403, 400, 500 or 429 there reaches the module wrapped as "could not locate the
# file", with the HTTP error as its cause: it is that error which is classified.
FINAL = [
    pytest.param(GATED, hub_errors.GatedRepoError, sb.ACCESS, GATED_REMEDY, id="gated-401"),
    pytest.param(NOT_GRANTED, hub_errors.GatedRepoError, sb.ACCESS, GATED_REMEDY, id="gated-403"),
    pytest.param(NO_REPO, hub_errors.RepositoryNotFoundError, sb.ACCESS, (REPO_ID, "hf auth login", "HF_TOKEN"), id="no-repo"),
    pytest.param(
        ALLOWANCE_USED_UP, hub_errors.EgressLimitError, sb.ACCESS, ("allowance", "used up", "1.2 TB"), id="allowance-used-up"
    ),
    pytest.param(UNAUTHORIZED, hub_errors.HfHubHTTPError, sb.ACCESS, ("401", "token"), id="unauthorized"),
    pytest.param(FORBIDDEN, hub_errors.LocalEntryNotFoundError, sb.ACCESS, ("403", "token"), id="forbidden"),
    pytest.param(MISSING, hub_errors.RemoteEntryNotFoundError, sb.FILE, (A_ZIP, f"{REPO_ID}@{REVISION[:12]}"), id="missing"),
    pytest.param(BAD_REQUEST, hub_errors.LocalEntryNotFoundError, sb.FILE, ("400",), id="bad-request"),
    pytest.param(
        UNREACHABLE, hub_errors.LocalEntryNotFoundError, sb.UNREACHABLE, ("could not be reached", "refused"), id="unreachable"
    ),
    pytest.param(
        TIMED_OUT, hub_errors.LocalEntryNotFoundError, sb.UNREACHABLE, ("could not be reached", "timed out"), id="timed-out"
    ),
    pytest.param(OFFLINE, hub_errors.LocalEntryNotFoundError, sb.UNREACHABLE, ("offline", "HF_HUB_OFFLINE"), id="offline"),
    pytest.param(SERVER_ERROR, hub_errors.LocalEntryNotFoundError, sb.UNREACHABLE, ("500",), id="hub-500"),
    pytest.param(RATE_LIMITED, hub_errors.LocalEntryNotFoundError, sb.UNREACHABLE, ("429",), id="hub-429"),
]


@pytest.mark.parametrize(("failure", "raised", "cause", "said"), FINAL)
def test_an_answer_that_a_retry_cannot_change_is_final(hub, tmp_path, failure, raised, cause, said):
    hub.fail(failure)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=5)

    error = failed.value
    assert not isinstance(error, sb.BackupPinMismatchError)
    assert type(error.__cause__) is raised
    assert (error.cause, error.remembered, error.whole_backup) == (cause, False, cause != sb.FILE)
    assert all(part in error.reason for part in said), error.reason
    assert "\n" not in error.reason
    assert A_ZIP in str(error) and f"{REPO_ID}@{REVISION[:12]}" in str(error) and error.reason in str(error)
    # Asked once, and nothing slept through (``_no_sleep``): the client has already retried what it could.
    assert len(hub.calls) == 1
    assert _left_in(tmp_path) == []
    # What is not about this file is remembered, in the words just used; what is about it says nothing of the rest.
    expected = None if cause == sb.FILE else (cause, error.reason)
    assert sb.remembered_outage(hub.backup("alpha")) == expected


def test_offline_mode_is_told_apart_where_the_client_left_it_as_the_context_only(hub, tmp_path):
    # Raised while the first one was being handled, without ``from``: Python keeps that one as the context
    # alone. The client chains with ``from`` today, and what it is told apart by must not hang on that.
    try:
        raise hub_errors.OfflineModeIsEnabled("Cannot reach the Hub: offline mode is enabled.")
    except hub_errors.OfflineModeIsEnabled:
        try:
            raise hub_errors.LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub.")
        except hub_errors.LocalEntryNotFoundError as error:
            unlocated = error
    assert unlocated.__cause__ is None and isinstance(unlocated.__context__, hub_errors.OfflineModeIsEnabled)
    hub.fail(unlocated)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=5)

    assert (failed.value.cause, failed.value.lasting) == (sb.UNREACHABLE, True)
    assert "offline mode" in failed.value.reason and "unset HF_HUB_OFFLINE" in failed.value.reason
    assert len(hub.calls) == 1


def test_a_missing_file_does_not_condemn_the_rest_of_the_backup(hub, tmp_path):
    hub.remove(A_ZIP)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path)
    assert failed.value.cause == sb.FILE and failed.value.whole_backup is False
    assert _fetch(hub, tmp_path, NOTES).read_bytes() == TABLE


def test_a_revision_the_hub_no_longer_has_reads_as_a_missing_file(hub, tmp_path):
    gone = dataclasses.replace(hub.backup("alpha"), revision="9" * 40)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        sb.fetch_backup_file(gone, hub.entry(A_ZIP), tmp_path, sleep=_no_sleep)
    assert failed.value.cause == sb.FILE and "revision" in failed.value.reason
    assert len(hub.calls) == 1


def _refused_by_a_proxy_mid_way():
    return http.ProxyError("502 Bad Gateway")


# What another attempt can get past: a failure on the wire or in mid-transfer, whatever raised it, and the
# storage host's own 5xx and 429. Each stands for a class of the client's errors, or for none it knows.
TRANSIENT = {
    "cut-mid-transfer": CUT,
    "storage-500": STORAGE_ERROR,
    "storage-429": STORAGE_RATE_LIMITED,
    "a-proxy-that-refuses": PROXY_REFUSED,
    "a-proxy-that-fails-mid-way": _refused_by_a_proxy_mid_way,
    "an-exception-of-no-known-class": TransportError("connection reset by peer"),
    "the-transfer-library-s-own-error": RuntimeError("Data processing error: CAS service error"),
    "an-os-error-without-errno": OSError("Consistency check failed: file should be of size 1472 but has size 100"),
    "a-reset-connection": ConnectionResetError(errno.ECONNRESET, "Connection reset by peer"),
    "a-broken-pipe": BrokenPipeError(errno.EPIPE, "Broken pipe"),
    "a-timeout-of-the-system": TimeoutError(errno.ETIMEDOUT, "Connection timed out"),
}


@pytest.mark.parametrize("failure", list(TRANSIENT.values()), ids=list(TRANSIENT))
def test_a_failure_that_a_retry_can_get_past_is_retried(hub, tmp_path, failure):
    hub.fail(failure, times=2)
    sleeps = []

    fetched = _fetch(hub, tmp_path, attempts=3, sleep=sleeps.append)

    assert fetched.read_bytes() == ARCHIVE
    assert [call.outcome for call in hub.calls] == ["raised", "raised", "written"]
    # A little longer each time.
    assert sleeps == [5, 10]
    # It got through: nothing is held against the Hub.
    assert sb.remembered_outage(hub.backup("alpha")) is None


@pytest.mark.parametrize("failure", list(TRANSIENT.values()), ids=list(TRANSIENT))
def test_a_failure_that_outlasts_every_attempt_is_an_unreachable_hub(hub, tmp_path, failure):
    hub.fail(failure)
    sleeps = []

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=3, sleep=sleeps.append)

    error = failed.value
    assert not isinstance(error, sb.BackupPinMismatchError)
    assert (error.cause, error.remembered, error.whole_backup) == (sb.UNREACHABLE, False, True)
    assert "\n" not in error.reason
    assert len(hub.calls) == 3 and len(sleeps) == 2
    assert _left_in(tmp_path) == []
    # No file of the repo would fare better for a while: the next one is not sent to wait for the same end.
    assert sb.remembered_outage(hub.backup("alpha")) == (sb.UNREACHABLE, error.reason)


def test_a_wait_between_attempts_never_exceeds_a_minute(hub, tmp_path):
    hub.fail(CUT)
    hub.max_calls = 20
    sleeps = []
    with pytest.raises(sb.BackupUnavailableError):
        _fetch(hub, tmp_path, attempts=15, sleep=sleeps.append)
    assert len(hub.calls) == 15 and len(sleeps) == 14
    assert sleeps[:3] == [5, 10, 15] and max(sleeps) == 60


def test_a_transfer_of_the_wrong_length_is_retried(hub, tmp_path):
    hub.corrupt(A_ZIP, times=1, data=ARCHIVE[:100])
    sleeps = []
    assert _fetch(hub, tmp_path, sleep=sleeps.append).read_bytes() == ARCHIVE
    assert len(hub.calls) == 2 and len(sleeps) == 1


@pytest.mark.parametrize("attempts", [1, 0, None])
def test_one_attempt_means_no_retry_and_no_sleep(hub, tmp_path, attempts):
    # ``max_download_retries`` may be left unset in an importer's config: that is one attempt, not an error.
    hub.fail(CUT)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=attempts)
    assert failed.value.cause == sb.UNREACHABLE
    assert len(hub.calls) == 1


@pytest.mark.parametrize("attempts", [1, 0, None])
def test_one_attempt_is_enough_when_the_hub_serves_the_file(hub, tmp_path, attempts):
    assert _fetch(hub, tmp_path, attempts=attempts).read_bytes() == ARCHIVE


LOCAL_FAULTS = {
    "a-full-disk": errno.ENOSPC,
    "a-quota": errno.EDQUOT,
    "a-read-only-file-system": errno.EROFS,
    "a-directory-nobody-may-write-to": errno.EACCES,
    "an-operation-not-permitted": errno.EPERM,
}


@pytest.mark.parametrize("code", list(LOCAL_FAULTS.values()), ids=list(LOCAL_FAULTS))
def test_a_fault_of_this_machine_is_raised_as_it_is_and_at_once(hub, tmp_path, code):
    # The publisher's copy would land on the same disk: falling back, or trying again, helps nobody.
    fault = local_fault(code)
    hub.fail(fault)

    with pytest.raises(OSError) as raised:
        _fetch(hub, tmp_path, attempts=5)

    assert raised.value is fault and raised.value.errno == code
    assert not isinstance(raised.value, sb.BackupUnavailableError)
    assert len(hub.calls) == 1
    # And the Hub is not blamed for it: the next file is asked for as if nothing had happened.
    assert sb.remembered_outage(hub.backup("alpha")) is None


def _natively(raised, code: int) -> Exception:
    """An error of the operating system as native transfer code reports it: the number in the message, and no errno."""
    return raised(f"I/O error: I/O error: {os.strerror(code)} (os error {code})")


natively = pytest.mark.skipif(os.name != "posix", reason="the number native code prints is an errno on POSIX only")


@natively
@pytest.mark.parametrize("raised", [OSError, RuntimeError])
@pytest.mark.parametrize("code", list(LOCAL_FAULTS.values()), ids=list(LOCAL_FAULTS))
def test_a_fault_of_this_machine_reported_by_native_code_is_raised_as_it_is_and_at_once(hub, tmp_path, code, raised):
    # A file in Xet storage is transferred by native code. A disk that fills under it is no ``OSError`` with
    # an errno: read by the errno alone, it would be retried to the last attempt and then blamed on the Hub.
    fault = _natively(raised, code)
    assert getattr(fault, "errno", None) is None
    hub.fail(fault)

    with pytest.raises(raised) as failed:
        _fetch(hub, tmp_path, attempts=5)

    assert failed.value is fault and not isinstance(failed.value, sb.BackupUnavailableError)
    assert len(hub.calls) == 1
    assert sb.remembered_outage(hub.backup("alpha")) is None


@natively
def test_native_transfer_code_does_report_an_error_of_the_system_that_way(tmp_path):
    # What the reading of the message rests on, observed on the library itself; hashing a file asks no server.
    hf_xet = pytest.importorskip("hf_xet")
    if not hasattr(hf_xet, "hash_files"):
        pytest.skip("this hf_xet has no function that fails on a local file without a server")

    with pytest.raises(OSError) as raised:
        hf_xet.hash_files([str(tmp_path / "absent.bin")])

    assert raised.value.errno is None and f"(os error {errno.ENOENT})" in str(raised.value)
    assert sb._os_error_numbers(raised.value) == {errno.ENOENT}
    assert not sb._is_local_fault(raised.value)


def _a_refusal_that_happens_to_carry_an_errno():
    # The client's HTTP errors are ``OSError`` too. Whatever number one carries is not this machine's.
    error = STORAGE_ERROR.error(SIGNED_URL, "GET")
    error.errno = errno.EACCES
    return error


def _a_refusal_that_quotes_an_error_of_some_other_system():
    request = http.Request("GET", SIGNED_URL)
    said = f"500 Server Error: the storage host says «No space left on device (os error {errno.ENOSPC})»"
    return hub_errors.HfHubHTTPError(said, response=http.Response(500, request=request))


@pytest.mark.parametrize(
    "failure",
    [
        OSError(errno.EIO, "Input/output error"),
        OSError(errno.ENOENT, "No such file or directory"),
        OSError(errno.ECONNREFUSED, "Connection refused"),
        _a_refusal_that_happens_to_carry_an_errno,
        # The client hands the transfer of a file kept in Xet storage to native code, which reports a refusal
        # of that storage as a ``PermissionError`` with a message and no errno. The number decides, not the class.
        PermissionError("the storage refused the token it was given"),
        FileNotFoundError("the storage holds no such object"),
        # And what native code reports of the system is this machine's fault only by its number.
        _natively(OSError, errno.ECONNRESET),
        _natively(RuntimeError, errno.ENOENT),
        _a_refusal_that_quotes_an_error_of_some_other_system,
    ],
    ids=[
        "an-io-error",
        "a-missing-file",
        "a-refused-connection",
        "an-http-error-with-an-errno",
        "a-permission-error-without-an-errno",
        "a-file-not-found-without-an-errno",
        "a-connection-reset-in-native-code",
        "a-missing-file-in-native-code",
        "an-http-error-that-quotes-a-full-disk",
    ],
)
def test_an_os_error_of_any_other_kind_is_still_the_backup_s_failure(hub, tmp_path, failure):
    hub.fail(failure)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=2, sleep=lambda seconds: None)
    assert failed.value.cause == sb.UNREACHABLE
    assert len(hub.calls) == 2


BUGS = {
    "a-type-error": TypeError("hf_hub_download() got an unexpected keyword argument 'tqdm_class'"),
    "an-attribute-error": AttributeError("'NoneType' object has no attribute 'commit_hash'"),
    "an-assertion": AssertionError("etag must have been retrieved from server"),
    "a-name-error": NameError("name 'constants' is not defined"),
    "an-unbound-local": UnboundLocalError("cannot access local variable 'url' where it is not associated with a value"),
    "the-client-s-validation-error": hub_errors.HFValidationError("Repo id must be a string, not <class 'NoneType'>"),
}


@pytest.mark.parametrize("bug", list(BUGS.values()), ids=list(BUGS))
def test_a_bug_is_raised_as_it_is_and_never_becomes_a_fallback(hub, tmp_path, bug):
    # Reported as "the backup could not serve it", a mistake in this code or a client whose API has moved
    # would send every build to the publishers for good, with a warning nobody reads.
    hub.fail(bug)

    with pytest.raises(type(bug)) as raised:
        _fetch(hub, tmp_path, attempts=5)
    assert raised.value is bug and len(hub.calls) == 1

    with pytest.raises(type(bug)) as raised:
        _probe(hub, attempts=5)
    assert raised.value is bug and len(hub.calls) == 2
    assert sb.remembered_outage(hub.backup("alpha")) is None


def test_an_error_about_a_value_is_not_taken_for_a_bug(hub, tmp_path):
    # Only the client's own validation error is. A plain ``ValueError`` is what a transfer raises for half
    # a dozen reasons of the network's.
    hub.fail(ValueError("The file is too large to be downloaded using the regular download method."))
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=1)
    assert failed.value.cause == sb.UNREACHABLE


def test_an_interrupt_is_not_a_failure_of_the_hub(hub, tmp_path):
    hub.fail(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _fetch(hub, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _probe(hub)
    assert sb.remembered_outage(hub.backup("alpha")) is None


def _refused_at_a_signed_address(request):
    return http.ConnectError(f"All connection attempts failed for {SIGNED_URL}", request=request)


def _cut_short() -> TransportError:
    """A failure whose own words give nothing away."""
    return TransportError("the transfer was cut short")


def _with_the_address_in_its_context() -> TransportError:
    # Raised while the error that quotes the address was being handled, without ``from``: Python keeps that one
    # as the context, and a traceback prints it («During handling of the above exception, ...»).
    error = _cut_short()
    error.__context__ = signed_url_error()
    return error


def _with_the_address_in_a_note() -> TransportError:
    error = _cut_short()
    error.add_note(f"while downloading {SIGNED_URL}")
    return error


def _with_the_address_in_a_group() -> ExceptionGroup:
    return ExceptionGroup("the parts of the transfer failed", [_cut_short(), signed_url_error()])


def _header_refused() -> Exception:
    """What the HTTP layer says of an ``Authorization`` header it refuses to send: all of it, as ``h11`` words it."""
    return http.LocalProtocolError(f"Illegal header value {('Bearer ' + TOKEN).encode() + bytes(1)!r}")


# Whether the error the client raised can be kept as the cause of the module's: only one that quotes no
# signed address and no credential, itself or through what it was raised from.
LEAKY = [
    pytest.param(lambda hub: hub.fail(signed_url_error), False, id="a-transport-error-quoting-the-address"),
    pytest.param(lambda hub: hub.corrupt(A_ZIP, times=None, data=ARCHIVE[:100]), False, id="the-client-s-own-size-check"),
    pytest.param(lambda hub: hub.fail(STORAGE_ERROR), False, id="an-http-error-of-the-storage-host"),
    pytest.param(
        lambda hub: hub.fail(HubFailure("refused", no_answer=_refused_at_a_signed_address)),
        False,
        id="an-unreachable-hub-quoting-it",
    ),
    # A traceback prints more of an error than what it was raised FROM: each of these is looked into as well.
    pytest.param(lambda hub: hub.fail(_with_the_address_in_its_context), False, id="the-address-in-the-context-only"),
    pytest.param(lambda hub: hub.fail(_with_the_address_in_a_note), False, id="the-address-in-a-note-only"),
    pytest.param(lambda hub: hub.fail(_with_the_address_in_a_group), False, id="the-address-in-a-member-of-a-group-only"),
    # The token, which only an error about the header it travels in has a reason to quote.
    pytest.param(lambda hub: hub.fail(_header_refused), False, id="a-header-the-http-layer-refused"),
    pytest.param(
        lambda hub: hub.fail(lambda: _not_located(_header_refused())), False, id="a-file-not-located-for-such-a-header"
    ),
    pytest.param(
        lambda hub: hub.fail(TransportError(f"the proxy would not pass on «Authorization: Bearer {TOKEN}»")),
        False,
        id="a-transport-error-quoting-the-header",
    ),
    pytest.param(
        lambda hub: hub.fail(TransportError(f"the credentials {TOKEN} were not accepted")),
        False,
        id="a-transport-error-quoting-the-token-in-use",
    ),
    pytest.param(lambda hub: hub.fail(GATED), True, id="a-gated-repo"),
    pytest.param(lambda hub: hub.fail(CUT), True, id="a-cut-transfer"),
    pytest.param(lambda hub: hub.fail(_cut_short), True, id="an-error-that-quotes-nothing"),
]


def _said(error, caplog) -> str:
    """Everything the module itself said about a failed fetch: the error, its reason, its own log lines.

    Not the client's log lines, which are the client's to keep clean.
    """
    logged = [record.getMessage() for record in caplog.records if record.name == sb.logger.name]
    assert logged, "the module logged nothing: this check has lost half of its subject"
    return "\n".join([str(error), error.reason, *logged])


@pytest.mark.parametrize(("arrange", "chained"), LEAKY)
def test_no_message_carries_the_token_or_a_signed_address(hub, tmp_path, caplog, arrange, chained):
    arrange(hub)
    caplog.set_level(logging.DEBUG, logger=sb.logger.name)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, token=TOKEN, attempts=2, sleep=lambda seconds: None)

    said = _said(failed.value, caplog)
    assert TOKEN not in said
    for secret in SIGNED_URL_SECRETS:
        assert secret not in said, said


@pytest.mark.parametrize(("arrange", "chained"), LEAKY)
def test_the_traceback_of_a_failed_fetch_prints_no_signed_address_either(hub, tmp_path, arrange, chained):
    # A traceback prints the whole chain of an error, each link in its own words: the original error is kept
    # as the cause for whoever debugs, unless its words are the ones that had to be scrubbed.
    arrange(hub)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, token=TOKEN, attempts=2, sleep=lambda seconds: None)

    printed = "".join(traceback.format_exception(failed.value))
    assert failed.value.reason in printed
    assert TOKEN not in printed and not any(secret in printed for secret in SIGNED_URL_SECRETS), printed
    assert (failed.value.__cause__ is not None) is chained
    if not chained:
        assert failed.value.__context__ is None


HEADER_REMEDY = "the token in use cannot be sent as an HTTP header: check HF_TOKEN, or hf_token, for stray characters"


@pytest.mark.parametrize(
    "refused",
    [_header_refused, lambda: _not_located(_header_refused())],
    ids=["as-it-is", "as-the-cause-of-a-file-not-located"],
)
def test_a_header_the_http_layer_refuses_is_the_credential_s_fault_and_no_outage_of_the_hub(hub, tmp_path, caplog, refused):
    # Nothing was sent, so nothing can be said of the Hub, and asking again would build the same header. The
    # reason is written here and quotes nobody: the client's words are the header, token and all.
    hub.fail(refused)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, token=TOKEN, attempts=5)
    error, backup = failed.value, hub.backup("alpha")
    assert sb.remembered_outage(backup, TOKEN) == (sb.ACCESS, HEADER_REMEDY)
    sb.forget_outages()
    probe = _probe(hub, token=TOKEN, attempts=2)

    assert (error.cause, error.reason, error.remembered, error.lasting) == (sb.ACCESS, HEADER_REMEDY, False, False)
    assert str(error) == f"Could not fetch «{A_ZIP}» of the backup {REPO_ID}@{REVISION[:12]}: {HEADER_REMEDY}."
    assert (probe.ok, probe.cause, probe.detail, probe.remembered) == (False, sb.ACCESS, HEADER_REMEDY, False)
    assert sb.remembered_outage(backup, TOKEN) == (sb.ACCESS, HEADER_REMEDY)
    # Each asked once, and nothing slept through (``_no_sleep``).
    assert [call.function for call in hub.calls] == [DOWNLOAD, METADATA]
    assert error.__cause__ is None and error.__context__ is None
    printed = "".join(traceback.format_exception(error))
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert logged, "nothing was logged: this check has lost half of its subject"
    for text in (printed, logged):
        assert TOKEN not in text and "Bearer" not in text and "Illegal header" not in text, text


def test_another_error_of_the_protocol_is_a_failure_on_the_wire_like_any_other(hub, tmp_path):
    # Only the refused header is told apart, by the words «Illegal header»: the class alone says too little.
    hub.fail(lambda: http.LocalProtocolError("Too little data for declared Content-Length"), times=1)
    sleeps = []
    assert _fetch(hub, tmp_path, token=TOKEN, attempts=2, sleep=sleeps.append).read_bytes() == ARCHIVE
    assert sleeps == [5]
    assert sb.remembered_outage(hub.backup("alpha"), TOKEN) is None


def test_the_http_layer_refuses_a_header_in_the_words_and_under_the_name_the_module_tells_it_by():
    # The module imports no HTTP library: it goes by the NAME of the class, which is the same at every layer
    # (h11, httpcore, httpx), and by these words of h11, which the layers above pass on. A token cannot bring a
    # line end this far (it is cleaned first), but a NUL or a form feed in it is refused in the same way.
    h11 = pytest.importorskip("h11")
    for value in ("Bearer made-up\n", "Bearer made\x00up", "Bearer made\x0cup"):
        with pytest.raises(h11.LocalProtocolError, match="Illegal header value") as refused:
            h11.Request(method="HEAD", target="/", headers=[("Host", "hub.example"), ("Authorization", value)])
        assert type(refused.value).__name__ == type(_header_refused()).__name__ == "LocalProtocolError"
        assert repr(value.encode()) in str(refused.value)


# A made-up token in the shape of the Hub's own, which is NOT the one in use: only its shape can give it away.
HUB_SHAPED_TOKEN = "hf_" + "MadeUpForThisTestOnly" * 2
CREDENTIALS_QUOTED = [
    pytest.param(
        "the proxy would not pass on Authorization: Bearer {secret} to the Hub", "made-up/credential+of=a.proxy", id="a-header"
    ),
    pytest.param(
        "headers={{'authorization': 'bearer {secret}'}} were refused",
        "made-up/credential+of=a.proxy",
        id="a-header-in-lower-case",
    ),
    pytest.param(
        "Illegal header value b'Bearer {secret}\\r\\n' at the proxy", "made-up/credential+of=a.proxy", id="a-header-as-bytes"
    ),
    pytest.param("the saved login {secret} is not valid for this endpoint", HUB_SHAPED_TOKEN, id="a-token-by-its-shape"),
    pytest.param("no such token:{secret}.", HUB_SHAPED_TOKEN, id="a-token-by-its-shape-between-other-signs"),
]


@pytest.mark.parametrize(("words", "secret"), CREDENTIALS_QUOTED)
def test_a_credential_quoted_by_somebody_else_s_error_is_not_relayed(hub, tmp_path, caplog, words, secret):
    # Defence in depth: whatever follows «Bearer», and whatever looks like a Hub token, goes from a relayed
    # text whoever's credential it is; and an error that quotes one is not kept as the cause.
    hub.fail(TransportError(words.format(secret=secret)))
    caplog.set_level(logging.DEBUG, logger=sb.logger.name)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=2, sleep=lambda seconds: None)
    sb.forget_outages()
    probe = _probe(hub, attempts=1)

    # Everything else the error said is still there.
    shown = f"TransportError: {words.format(secret='…')}"
    assert failed.value.reason == f"the transfer failed ({shown})"
    assert probe.detail == f"the Hub could not be reached ({shown})"
    said = "\n".join([_said(failed.value, caplog), "".join(traceback.format_exception(failed.value))])
    assert secret not in said and secret[:12] not in said, said
    assert failed.value.__cause__ is None and failed.value.__context__ is None


def test_a_name_that_only_begins_like_a_hub_token_is_left_alone(hub, tmp_path):
    # Letters and digits only after the prefix: the names of the client's own functions are full of underscores.
    words = "hf_hub_download gave up in _hf_hub_download_to_local_dir; see hf_xet_high_performance_transfers"
    named = TransportError(words)
    hub.fail(named)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=1)
    assert failed.value.reason == f"the transfer failed (TransportError: {words})"
    assert failed.value.__cause__ is named


@pytest.mark.parametrize(("token", "kept"), [("1234567", True), ("12345678", False)])
def test_the_token_in_use_is_removed_from_the_client_s_words_unless_it_is_too_short_to_tell(hub, tmp_path, token, kept):
    # Whatever it looks like. But a few characters turn up in any message by chance, and are no secret then.
    received = TransportError(f"received {token} of 99999999 bytes")
    hub.fail(received)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, token=token, attempts=1)
    shown = token if kept else "…"
    assert failed.value.reason == f"the transfer failed (TransportError: received {shown} of 99999999 bytes)"
    assert (failed.value.__cause__ is received) is kept


def test_the_token_as_it_was_given_is_removed_like_the_one_that_was_sent(hub, tmp_path):
    # The line end it came with is folded out of a reason, and with it the means to recognise the token later.
    given = "test-\r\ntoken"
    hub.fail(TransportError(f"could not send '{given}' (nor '{TOKEN}')"))
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, token=given, attempts=1)
    assert failed.value.reason == "the transfer failed (TransportError: could not send '…' (nor '…'))"
    assert failed.value.__cause__ is None
    assert [call.token for call in hub.calls] == [TOKEN]


def test_an_address_keeps_everything_but_its_query_string(hub, tmp_path):
    # What is left says where the transfer failed, which is worth knowing and gives nothing away.
    hub.fail(signed_url_error)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=1)
    assert SIGNED_URL.partition("?")[0] in failed.value.reason


def test_a_question_mark_that_only_ends_a_sentence_is_no_address(hub, tmp_path):
    question = TransportError("Is the proxy up? Nobody answered")
    hub.fail(question)
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=1)
    assert "Is the proxy up? Nobody answered" in failed.value.reason
    # Nothing had to be scrubbed, so the original error is still there for a traceback.
    assert failed.value.__cause__ is question


def test_a_reason_is_one_short_line(hub, tmp_path):
    hub.fail(TransportError("the first line\nthe second line\n" + "and a very long tail " * 500))
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path, attempts=1)
    assert "the first line the second line" in failed.value.reason
    assert "\n" not in failed.value.reason and len(failed.value.reason) < 500


LONG_REPO_ID = "plankton-tests/" + "a-very-long-name-" * 4 + "x" * 13
LONG_PATH = "alpha/" + "/".join(["a-folder-with-a-long-name"] * 12) + "/archive.zip"
# The reasons that tell the reader what to DO, and the last words of each: what a cut to a fixed length
# would take first, were the client's own several lines quoted in the middle.
WITH_A_REMEDY = [
    pytest.param(GATED, ("hf auth login", "HF_TOKEN", "fine-grained", "gated repos"), id="gated"),
    pytest.param(NO_REPO, ("hf auth login", "HF_TOKEN", "if it is private"), id="no-repo"),
    pytest.param(OFFLINE, ("unset HF_HUB_OFFLINE", "to use the backup"), id="offline"),
    pytest.param(FORBIDDEN, ("403", "check the token in use"), id="forbidden"),
    pytest.param(
        dataclasses.replace(ALLOWANCE_USED_UP, message="You have downloaded a great deal. " * 200),
        ("allowance", "used up", "until the allowance renews or is raised", "You have downloaded a great deal"),
        id="allowance-used-up",
    ),
]


@pytest.mark.parametrize(("failure", "said"), WITH_A_REMEDY)
def test_a_reason_never_loses_its_remedy_to_its_length(tmp_path, monkeypatch, failure, said):
    assert len(LONG_REPO_ID) == 96, "the longest name the Hub allows"
    hub = FakeHub(repo_id=LONG_REPO_ID)
    entry = hub.add(LONG_PATH, ARCHIVE)
    hub.install(monkeypatch).fail(failure)
    backup = hub.backup("alpha")

    with pytest.raises(sb.BackupUnavailableError) as failed:
        sb.fetch_backup_file(backup, entry, tmp_path, sleep=_no_sleep)
    probe = sb.probe_backup_file(dataclasses.replace(backup, repo_id=LONG_REPO_ID), entry, token=TOKEN, sleep=_no_sleep)

    for reason in (failed.value.reason, probe.detail):
        assert all(part in reason for part in said), reason
        assert "\n" not in reason and len(reason) < 1000
        if failure in (GATED, NO_REPO, FORBIDDEN):
            assert f"https://huggingface.co/datasets/{LONG_REPO_ID}" in reason


def test_the_allowance_reason_carries_the_hub_s_own_explanation_on_one_line(hub, tmp_path):
    explained = "You've downloaded 1.2 TB over the last 30 days,\ncompared to your account's egress allowance of 1 TB."
    hub.fail(dataclasses.replace(ALLOWANCE_USED_UP, message=explained))
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, tmp_path)
    reason = failed.value.reason
    assert "download allowance" in reason and "used up" in reason
    assert "1.2 TB over the last 30 days, compared to your account's egress allowance of 1 TB" in reason
    assert "\n" not in reason and not reason.endswith(".")


@pytest.mark.parametrize("cause", [sb.ACCESS, sb.UNREACHABLE])
def test_a_backup_error_that_is_not_about_the_file_speaks_for_the_whole_backup(cause):
    error = sb.BackupUnavailableError("Could not fetch it: no reason.", reason="no reason", cause=cause)
    assert (error.cause, error.whole_backup, error.remembered) == (cause, True, False)


def test_a_backup_error_carries_its_reason_its_cause_and_whether_the_hub_was_asked():
    error = sb.BackupUnavailableError("Could not fetch it: no reason.", reason="no reason")
    assert isinstance(error, RuntimeError) and str(error) == "Could not fetch it: no reason."
    assert (error.reason, error.cause, error.remembered, error.whole_backup) == ("no reason", sb.FILE, False, False)
    assert sb.BackupUnavailableError("m", reason="r", cause=sb.ACCESS, remembered=True).remembered is True
    assert error.lasting is False
    assert sb.BackupUnavailableError("m", reason="r", cause=sb.UNREACHABLE, lasting=True).lasting is True
    assert issubclass(sb.BackupPinMismatchError, sb.BackupUnavailableError)
    mismatch = sb.BackupPinMismatchError("m", reason="r")
    assert (mismatch.cause, mismatch.whole_backup) == (sb.FILE, False)


def test_the_reach_of_a_failure_follows_from_its_cause_and_cannot_be_set():
    # One fact, kept in one place: an error told both «about this file» and «the whole backup» would be
    # believed by whichever caller read the other attribute.
    with pytest.raises(TypeError):
        sb.BackupUnavailableError("m", reason="r", whole_backup=True)
    with pytest.raises(TypeError):
        sb.BackupProbe(ok=False, detail="d", whole_backup=True)
    error = sb.BackupUnavailableError("m", reason="r", cause=sb.ACCESS)
    with pytest.raises(AttributeError):
        error.whole_backup = False
    with pytest.raises(AttributeError):
        sb.BackupProbe(ok=False, detail="d", cause=sb.ACCESS).whole_backup = False


# --- (e) The memory of an outage -----------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """The clock the memory goes by, in the test's hands."""
    return FakeClock().install(monkeypatch)


def _fail_a_fetch(hub, directory, path=A_ZIP, **kwargs) -> sb.BackupUnavailableError:
    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch(hub, directory, path, **kwargs)
    return failed.value


@pytest.mark.parametrize(("failure", "cause"), [(GATED, sb.ACCESS), (UNREACHABLE, sb.UNREACHABLE)], ids=str)
def test_an_outage_is_remembered_and_the_next_file_is_answered_without_a_request(hub, tmp_path, clock, failure, cause):
    # A source of nine files must not wait nine times for the same refusal: seconds each for a gated repo,
    # minutes each for a Hub that does not answer.
    hub.fail(failure)
    first = _fail_a_fetch(hub, tmp_path)
    assert (first.cause, first.remembered) == (cause, False)
    clock.advance(60)

    second = _fail_a_fetch(hub, tmp_path, NOTES)

    assert len(hub.calls) == 1
    assert (second.cause, second.reason, second.remembered, second.whole_backup) == (cause, first.reason, True, True)
    assert not isinstance(second, sb.BackupPinMismatchError)
    # It names the file that was wanted now, and says that this is an answer from a minute ago.
    assert NOTES in str(second) and first.reason in str(second)
    assert "not asked again" in str(second) and "a minute old" in str(second)
    trusted = "14 minutes" if cause == sb.ACCESS else "4 minutes"
    assert f"trusted for another {trusted}" in str(second)
    assert second.__cause__ is None


@pytest.mark.parametrize(("failure", "cause"), [(GATED, sb.ACCESS), (UNREACHABLE, sb.UNREACHABLE)], ids=str)
def test_a_fetch_and_a_probe_share_one_memory(hub, tmp_path, clock, caplog, failure, cause):
    hub.fail(failure)
    caplog.set_level(logging.INFO, logger=sb.logger.name)

    asked = _probe(hub, attempts=1)
    remembered = _probe(hub, NOTES)
    refused = _fail_a_fetch(hub, tmp_path)

    assert len(hub.calls) == 1
    assert (asked.ok, asked.cause, asked.remembered) == (False, cause, False)
    # The verdict of the probe that asked, word for word: a report of twenty sources can show it once.
    assert remembered == sb.BackupProbe(ok=False, detail=asked.detail, cause=cause, remembered=True)
    assert remembered.whole_backup
    assert (refused.cause, refused.reason, refused.remembered) == (cause, asked.detail, True)
    # That the Hub was not asked is said where a run is followed, in the log.
    logged = [
        record.getMessage() for record in caplog.records if record.name == sb.logger.name and NOTES in record.getMessage()
    ]
    assert len(logged) == 1 and "The Hub was not asked again" in logged[0] and asked.detail in logged[0]


@pytest.mark.parametrize(
    ("failure", "lasting"),
    [(OFFLINE, True), (UNREACHABLE, False), (TIMED_OUT, False), (SERVER_ERROR, False), (CUT, False), (GATED, False)],
    ids=str,
)
def test_only_offline_mode_is_an_outage_that_no_wait_in_this_process_can_end(hub, tmp_path, clock, failure, lasting):
    # The client reads HF_HUB_OFFLINE once, when it is imported. A caller that waits for an unreachable Hub (an
    # importer does, for a file whose fallback is ruinous) has to be told that this is not one that passes,
    # also when the answer comes from the memory.
    hub.fail(failure)

    first = _fail_a_fetch(hub, tmp_path, attempts=1)
    again = _fail_a_fetch(hub, tmp_path, NOTES)

    assert (first.remembered, again.remembered) == (False, True)
    assert (first.lasting, again.lasting) == (lasting, lasting)
    assert len(hub.calls) == 1


def test_offline_mode_met_by_a_probe_is_as_lasting_for_the_fetch_that_follows(hub, tmp_path, clock):
    # The pre-flight asked, the run fetches: the run must not wait for what the pre-flight was told.
    hub.fail(OFFLINE)

    assert _probe(hub).cause == sb.UNREACHABLE
    error = _fail_a_fetch(hub, tmp_path)

    assert (error.cause, error.remembered, error.lasting) == (sb.UNREACHABLE, True, True)
    assert [call.function for call in hub.calls] == [METADATA]
    # And once the record has expired, the next outage is judged on its own.
    clock.advance(sb.UNREACHABLE_COOL_DOWN)
    hub.recover()
    hub.fail(UNREACHABLE)
    assert _fail_a_fetch(hub, tmp_path).lasting is False
    assert _fail_a_fetch(hub, tmp_path, NOTES).lasting is False


def test_an_outage_met_by_a_fetch_answers_the_next_probe(hub, tmp_path, clock):
    hub.fail(UNREACHABLE)
    failed = _fail_a_fetch(hub, tmp_path)
    probe = _probe(hub, NOTES)
    assert (probe.ok, probe.detail, probe.cause, probe.remembered) == (False, failed.reason, sb.UNREACHABLE, True)
    assert len(hub.calls) == 1


@pytest.mark.parametrize(
    ("failure", "cause", "cool_down"),
    [
        (GATED, sb.ACCESS, 900),
        (ALLOWANCE_USED_UP, sb.ACCESS, 900),
        (UNREACHABLE, sb.UNREACHABLE, 300),
        (CUT, sb.UNREACHABLE, 300),
    ],
    ids=str,
)
def test_an_outage_is_trusted_for_its_cool_down_and_not_a_second_longer(hub, tmp_path, clock, failure, cause, cool_down):
    hub.fail(failure)
    first = _fail_a_fetch(hub, tmp_path, attempts=1)
    backup = hub.backup("alpha")

    clock.advance(cool_down - 1)
    assert sb.remembered_outage(backup) == (cause, first.reason)
    assert _fail_a_fetch(hub, tmp_path).remembered is True
    assert len(hub.calls) == 1

    clock.advance(1)
    assert sb.remembered_outage(backup) is None
    # The Hub is asked again, and what it answers now is what counts.
    hub.recover()
    assert _fetch(hub, tmp_path).read_bytes() == ARCHIVE
    assert len(hub.calls) == 2 and sb.remembered_outage(backup) is None


def test_an_answer_from_memory_does_not_renew_the_memory(hub, tmp_path, clock):
    # Else a run that keeps asking would keep the backup switched off for as long as it runs.
    hub.fail(UNREACHABLE)
    _fail_a_fetch(hub, tmp_path)
    for _ in range(5):
        clock.advance(50)
        assert _fail_a_fetch(hub, tmp_path).remembered is True
        assert _probe(hub).remembered is True
    clock.advance(50)

    assert _fail_a_fetch(hub, tmp_path).remembered is False
    assert len(hub.calls) == 2


def test_an_outage_that_is_still_there_after_its_cool_down_is_remembered_afresh(hub, tmp_path, clock):
    hub.fail(GATED)
    _fail_a_fetch(hub, tmp_path)
    clock.advance(sb.ACCESS_COOL_DOWN)
    assert _fail_a_fetch(hub, tmp_path).remembered is False
    clock.advance(sb.ACCESS_COOL_DOWN - 1)
    assert _fail_a_fetch(hub, tmp_path).remembered is True
    assert len(hub.calls) == 2


def test_the_cool_downs_can_be_shortened(hub, tmp_path, clock, monkeypatch):
    monkeypatch.setattr(sb, "ACCESS_COOL_DOWN", 10)
    monkeypatch.setattr(sb, "UNREACHABLE_COOL_DOWN", 3)
    hub.fail(GATED, times=1).fail(UNREACHABLE, times=1)

    _fail_a_fetch(hub, tmp_path)
    clock.advance(9)
    assert _fail_a_fetch(hub, tmp_path).cause == sb.ACCESS and len(hub.calls) == 1
    clock.advance(1)
    assert _fail_a_fetch(hub, tmp_path).remembered is False and len(hub.calls) == 2
    clock.advance(2)
    assert _fail_a_fetch(hub, tmp_path).cause == sb.UNREACHABLE and len(hub.calls) == 2
    clock.advance(1)
    assert _fetch(hub, tmp_path).read_bytes() == ARCHIVE


def test_a_verified_copy_is_served_whatever_is_remembered(hub, tmp_path, clock):
    target = _fetch(hub, tmp_path)
    hub.fail(GATED)
    _fail_a_fetch(hub, tmp_path, NOTES)

    assert _fetch(hub, tmp_path) == target
    assert [call.filename for call in hub.calls] == [A_ZIP, NOTES]
    # Serving it asked the Hub nothing, so it says nothing about the outage either.
    assert sb.remembered_outage(hub.backup("alpha")) is not None


def test_a_copy_that_is_not_the_pinned_one_is_not_served_during_an_outage(hub, tmp_path, clock):
    target = _fetch(hub, tmp_path)
    _rot(target, bytes(len(ARCHIVE)))
    hub.fail(UNREACHABLE)
    _fail_a_fetch(hub, tmp_path, NOTES)

    refused = _fail_a_fetch(hub, tmp_path)

    assert refused.remembered and len(hub.calls) == 2


@pytest.mark.parametrize(
    "arrange",
    [lambda hub: hub.fail(MISSING, path=A_ZIP), lambda hub: hub.fail(BAD_REQUEST, path=A_ZIP), lambda hub: hub.corrupt(A_ZIP)],
    ids=["missing", "another-status", "wrong-bytes"],
)
def test_a_failure_about_one_file_is_never_remembered(hub, tmp_path, arrange):
    arrange(hub)
    failed = _fail_a_fetch(hub, tmp_path)
    assert failed.cause == sb.FILE and sb.remembered_outage(hub.backup("alpha")) is None
    # The next file is asked for, and served.
    assert _fetch(hub, tmp_path, NOTES).read_bytes() == TABLE
    assert _probe(hub, NOTES).ok


@pytest.mark.parametrize("arrange", [lambda hub: hub.remove(A_ZIP), lambda hub: hub.replace(A_ZIP, ARCHIVE + b"!")], ids=str)
def test_a_probe_that_fails_about_one_file_is_never_remembered(hub, arrange):
    arrange(hub)
    probe = _probe(hub)
    assert (probe.ok, probe.cause, probe.whole_backup) == (False, sb.FILE, False)
    assert sb.remembered_outage(hub.backup("alpha")) is None
    assert _probe(hub, NOTES).ok and len(hub.calls) == 2


def test_an_outage_is_remembered_for_the_account_that_met_it(hub, tmp_path, clock):
    # Another token is another account, which the gated repo may well let in.
    backup = hub.backup("alpha")
    hub.fail(GATED, times=1)
    refused = _fail_a_fetch(hub, tmp_path, token=TOKEN)

    assert sb.remembered_outage(backup, TOKEN) == (sb.ACCESS, refused.reason)
    assert sb.remembered_outage(backup, OTHER_TOKEN) is None and sb.remembered_outage(backup) is None
    assert _fetch(hub, tmp_path, token=OTHER_TOKEN).read_bytes() == ARCHIVE
    assert _probe(hub, NOTES, token=None).ok
    assert _fail_a_fetch(hub, tmp_path, NOTES, token=TOKEN).remembered is True
    assert [call.token for call in hub.calls] == [TOKEN, OTHER_TOKEN, None]


@pytest.mark.parametrize("no_token", [None, "", *BLANK_TOKENS], ids=repr)
def test_no_token_and_an_empty_one_are_one_account(hub, tmp_path, clock, no_token):
    # All leave the client to find a token by itself, so all meet the same answer.
    hub.fail(GATED)
    _fail_a_fetch(hub, tmp_path, token=no_token)
    backup = hub.backup("alpha")
    remembered = sb.remembered_outage(backup, None)
    assert remembered is not None and sb.remembered_outage(backup, "") == remembered
    assert all(sb.remembered_outage(backup, blank) == remembered for blank in BLANK_TOKENS)
    assert sb.remembered_outage(backup, TOKEN) is None
    assert _fail_a_fetch(hub, tmp_path, token=None).remembered and _fail_a_fetch(hub, tmp_path, token="").remembered


@pytest.mark.parametrize("spelled", DIRTY_SPELLINGS, ids=repr)
def test_a_token_and_the_same_one_with_a_line_end_or_a_blank_are_one_account(hub, tmp_path, clock, spelled):
    # They are sent as the same header, so the Hub gives both the same answer: what one met, the other need
    # not ask for, and whoever asks the memory may spell the token either way.
    backup = hub.backup("alpha")
    hub.fail(GATED)
    refused = _fail_a_fetch(hub, tmp_path, token=spelled)

    assert sb.remembered_outage(backup, TOKEN) == (sb.ACCESS, refused.reason) == sb.remembered_outage(backup, spelled)
    assert sb.remembered_outage(backup, OTHER_TOKEN) is None and sb.remembered_outage(backup) is None
    assert _fail_a_fetch(hub, tmp_path, NOTES, token=TOKEN).remembered and _probe(hub, token=spelled).remembered
    assert [call.token for call in hub.calls] == [TOKEN]


def test_an_outage_is_remembered_for_the_repo_that_met_it(tmp_path, monkeypatch, clock):
    # A pins file may name another backup repo: one repo's refusal says nothing about the other's files.
    hubs = {
        "plankton-tests/gated": FakeHub(repo_id="plankton-tests/gated"),
        "plankton-tests/open": FakeHub(repo_id="plankton-tests/open"),
    }
    for hub in hubs.values():
        hub.add(A_ZIP, ARCHIVE)
    monkeypatch.setattr(
        sb, "hf_hub_download", lambda repo_id, *args, **kwargs: hubs[repo_id].hf_hub_download(repo_id, *args, **kwargs)
    )
    gated, open_ = hubs["plankton-tests/gated"], hubs["plankton-tests/open"]
    gated.fail(GATED)

    with pytest.raises(sb.BackupUnavailableError):
        sb.fetch_backup_file(gated.backup("alpha"), gated.entry(A_ZIP), tmp_path / "gated", sleep=_no_sleep)

    assert sb.remembered_outage(gated.backup("alpha")) is not None and sb.remembered_outage(open_.backup("alpha")) is None
    fetched = sb.fetch_backup_file(open_.backup("alpha"), open_.entry(A_ZIP), tmp_path / "open", sleep=_no_sleep)
    assert fetched.read_bytes() == ARCHIVE and len(open_.calls) == 1


def test_another_revision_of_the_same_repo_meets_the_same_outage(hub, tmp_path, clock):
    # What is refused is the account at the repo, whichever commit of it the pins name.
    hub.fail(GATED)
    _fail_a_fetch(hub, tmp_path)
    other = dataclasses.replace(hub.backup("alpha"), revision="9" * 40, source="beta")
    assert sb.remembered_outage(other) is not None
    assert sb.probe_backup_file(other, hub.entry(A_ZIP), sleep=_no_sleep).remembered is True


@pytest.mark.parametrize("ask", ["a fetch", "a probe"])
def test_a_success_forgets_an_outage_recorded_while_it_was_under_way(hub, tmp_path, monkeypatch, clock, ask):
    # Importers probe from several threads: one request can fail, and be recorded, while another is on its way
    # to a good answer. The good answer is the later news. Here the first happens inside the second.
    backup = hub.backup("alpha")
    hub.fail(UNREACHABLE, path=NOTES)
    happened = []

    def meanwhile(function):
        def asked(*args, **kwargs):
            if not happened:
                happened.append(True)
                assert not sb.probe_backup_file(backup, hub.entry(NOTES), attempts=1, sleep=_no_sleep).ok
                assert sb.remembered_outage(backup) is not None
            return function(*args, **kwargs)

        return asked

    monkeypatch.setattr(sb, "hf_hub_download", meanwhile(hub.hf_hub_download))
    monkeypatch.setattr(sb, "get_hf_file_metadata", meanwhile(hub.get_hf_file_metadata))

    if ask == "a fetch":
        assert _fetch(hub, tmp_path).read_bytes() == ARCHIVE
    else:
        assert _probe(hub).ok

    assert happened and sb.remembered_outage(backup) is None


def test_a_success_forgets_only_its_own_account_s_outage(hub, tmp_path, clock):
    hub.fail(GATED, times=1)
    _fail_a_fetch(hub, tmp_path, token=TOKEN)
    assert _fetch(hub, tmp_path, token=OTHER_TOKEN).read_bytes() == ARCHIVE
    assert sb.remembered_outage(hub.backup("alpha"), TOKEN) is not None


def test_every_outage_can_be_forgotten_at_once(hub, tmp_path, clock):
    hub.fail(GATED, times=2)
    _fail_a_fetch(hub, tmp_path, token=TOKEN)
    _fail_a_fetch(hub, tmp_path, token=OTHER_TOKEN)
    backup = hub.backup("alpha")
    assert sb.remembered_outage(backup, TOKEN) and sb.remembered_outage(backup, OTHER_TOKEN)

    assert sb.forget_outages() is None

    assert sb.remembered_outage(backup, TOKEN) is None and sb.remembered_outage(backup, OTHER_TOKEN) is None
    assert _fetch(hub, tmp_path, token=TOKEN).read_bytes() == ARCHIVE


def test_the_memory_keeps_a_digest_of_the_token_and_never_the_token(hub, tmp_path, clock, caplog):
    # It lives as long as the process, and whatever prints it (a debugger, a failed assertion) prints all of it.
    caplog.set_level(logging.DEBUG, logger=sb.logger.name)
    hub.fail(GATED)
    first = _fail_a_fetch(hub, tmp_path, token=TOKEN)
    second = _fail_a_fetch(hub, tmp_path, NOTES, token=TOKEN)
    probe = _probe(hub, token=TOKEN)

    assert second.remembered and probe.remembered
    assert sb._outages, "nothing is remembered: this check has lost its subject"
    assert TOKEN not in repr(sb._outages)
    for key in sb._outages:
        assert all(TOKEN not in str(part) for part in key)
    said = "\n".join(
        [
            str(first),
            first.reason,
            str(second),
            second.reason,
            probe.detail,
            repr(sb.remembered_outage(hub.backup("alpha"), TOKEN)),
        ]
    )
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert TOKEN not in said and TOKEN not in logged


def test_the_memory_goes_by_a_clock_that_does_not_jump_with_the_wall_clock():
    # A laptop that slept, or a clock that was set, must neither end an outage early nor keep it for days.
    assert inspect.getattr_static(sb, "_now") is time.monotonic


def test_nothing_is_remembered_when_a_test_starts(hub, tmp_path):
    # ``conftest.py`` empties the memory before every test: this one would otherwise be answered by whichever
    # test last scripted a refusal, since all of them ask the same synthetic repo.
    assert sb._outages == {}
    assert _fetch(hub, tmp_path).read_bytes() == ARCHIVE


# --- (f) Removing the copies no pin names any more -------------------------------------------------


def _copy_directory(directory: Path, name: str) -> Path:
    """A download directory as a fetch leaves one, under ``name``."""
    (directory / name / "alpha").mkdir(parents=True)
    (directory / name / "alpha" / "a.zip").write_bytes(b"an archive nobody asks for any more")
    (directory / name / ".cache" / "huggingface" / "download").mkdir(parents=True)
    return directory / name


def test_the_copies_no_pin_names_any_more_are_removed_and_reported(hub, tmp_path, caplog):
    # New pins put the new file in a new directory, and nothing would ever look at the old one again.
    caplog.set_level(logging.INFO, logger=sb.logger.name)
    kept = _fetch(hub, tmp_path)
    notes = _fetch(hub, tmp_path, NOTES)
    stale = [_copy_directory(tmp_path, name) for name in ("ffffffffffffffff", "0123456789abcdef")]

    removed = sb.prune_backup_copies(hub.backup("alpha"), tmp_path)

    assert removed == sorted(stale) and all(isinstance(path, Path) for path in removed)
    assert not any(path.exists() for path in stale)
    assert kept.read_bytes() == ARCHIVE and notes.read_bytes() == TABLE
    logged = [record for record in caplog.records if record.name == sb.logger.name and "Removed" in record.getMessage()]
    assert [record.levelno for record in logged] == [logging.INFO, logging.INFO]
    assert all(str(path) in record.getMessage() for path, record in zip(removed, logged, strict=True))
    # Nothing was asked of the Hub for it, and a second pass finds nothing to do.
    assert len(hub.calls) == 2
    assert sb.prune_backup_copies(hub.backup("alpha"), str(tmp_path)) == []


def test_only_what_is_named_like_a_copy_directory_is_removed(hub, tmp_path):
    backup = hub.backup("alpha")
    not_ours = [
        "abcdef012345678",  # 15 characters
        "abcdef01234567890",  # 17
        "ABCDEF0123456789",  # not lowercase
        "abcdef012345678g",  # not hex
        "abcdef01-2345678",
        ".cache",
        "extracted",
    ]
    for name in not_ours:
        _copy_directory(tmp_path, name)
    (tmp_path / "aaaaaaaaaaaaaaaa").write_bytes(b"a FILE of such a name")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "kept.bin").write_bytes(b"somebody else's")
    _symlink(tmp_path / "bbbbbbbbbbbbbbbb", tmp_path / "elsewhere")
    nested = _copy_directory(tmp_path / "extracted", "cccccccccccccccc")
    stale = _copy_directory(tmp_path, "dddddddddddddddd")
    before = sorted(path.name for path in tmp_path.iterdir())

    assert sb.prune_backup_copies(backup, tmp_path) == [stale]

    assert sorted(path.name for path in tmp_path.iterdir()) == [name for name in before if name != stale.name]
    assert (tmp_path / "bbbbbbbbbbbbbbbb").is_symlink() and (tmp_path / "elsewhere" / "kept.bin").exists()
    assert nested.is_dir()


def test_a_directory_is_kept_for_every_file_the_source_still_pins(hub, tmp_path):
    for entry in hub.backup("alpha").entries:
        _copy_directory(tmp_path, entry.sha256[:16])
    beta = FakeHub({"beta/b.zip": b"another source's file"})
    _copy_directory(tmp_path, beta.entry("beta/b.zip").sha256[:16])

    removed = sb.prune_backup_copies(hub.backup("alpha"), tmp_path)

    # The directory holds ONE source's copies: what another source pins is, here, a copy nobody names.
    assert [path.name for path in removed] == [beta.entry("beta/b.zip").sha256[:16]]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        entry.sha256[:16] for entry in hub.backup("alpha").entries
    )


def test_pruning_a_directory_that_is_not_there_is_no_error(hub, tmp_path):
    assert sb.prune_backup_copies(hub.backup("alpha"), tmp_path / "never" / "made") == []
    assert not (tmp_path / "never").exists()


# --- (g) Asking the Hub about a file without downloading it ----------------------------------


def test_the_hub_confirms_the_sha256_of_a_large_file_in_one_request(hub):
    backup, entry = hub.backup("alpha"), hub.entry(A_ZIP)
    probe = sb.probe_backup_file(backup, entry, sleep=_no_sleep)

    assert probe == sb.BackupProbe(ok=True, detail=probe.detail, cause=None, remembered=False)
    assert probe.whole_backup is False
    assert "sha256 confirmed" in probe.detail
    (call,) = hub.calls
    assert call.function == METADATA and call.url == backup.url(entry)
    assert call.timeout == 30


def test_the_hub_can_only_confirm_the_size_of_a_small_file(hub):
    # Plain git files have a git blob id for an etag; only LFS and Xet files disclose their sha256.
    probe = _probe(hub, NOTES)
    assert probe.ok and not probe.whole_backup
    # The verdict must not claim more than was checked.
    assert "size confirmed" in probe.detail and "sha256" not in probe.detail
    assert [call.function for call in hub.calls] == [METADATA]


def test_a_probe_takes_its_time_limit_from_the_caller(hub):
    _probe(hub, timeout=2.5)
    assert hub.calls[0].timeout == 2.5


@pytest.mark.parametrize("path", [A_ZIP, NOTES])
def test_another_size_on_the_hub_fails_the_probe(hub, path):
    pinned = hub.entry(path).size
    hub.replace(path, hub.files[path] + b"!")
    probe = _probe(hub, path)
    assert not probe.ok and (probe.cause, probe.whole_backup) == (sb.FILE, False)
    assert str(pinned) in probe.detail and str(pinned + 1) in probe.detail


def test_another_sha256_on_the_hub_fails_the_probe(hub):
    hub.replace(A_ZIP, bytes(len(ARCHIVE)))
    probe = _probe(hub)
    assert not probe.ok and (probe.cause, probe.whole_backup) == (sb.FILE, False) and "sha256" in probe.detail


def test_a_verdict_cannot_be_changed_and_a_good_one_never_speaks_for_the_whole_backup():
    probe = sb.BackupProbe(ok=False, detail="d", cause=sb.UNREACHABLE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        probe.ok = True
    assert probe.whole_backup and sb.BackupProbe(ok=False, detail="d", cause=sb.ACCESS).whole_backup
    assert not sb.BackupProbe(ok=False, detail="d", cause=sb.FILE).whole_backup
    assert not sb.BackupProbe(ok=True, detail="d").whole_backup
    assert not sb.BackupProbe(ok=True, detail="d", cause=sb.ACCESS).whole_backup


# What the one request of a probe meets, the cause it has, what the verdict must at least say, and whether
# asking once more could have got past it (then it was asked twice).
PROBE_FAILURES = [
    pytest.param(GATED, sb.ACCESS, GATED_REMEDY, False, id="gated-401"),
    pytest.param(NOT_GRANTED, sb.ACCESS, GATED_REMEDY, False, id="gated-403"),
    pytest.param(NO_REPO, sb.ACCESS, (REPO_ID, "hf auth login"), False, id="no-repo"),
    pytest.param(ALLOWANCE_USED_UP, sb.ACCESS, ("allowance", "used up", "1.2 TB"), False, id="allowance-used-up"),
    pytest.param(UNAUTHORIZED, sb.ACCESS, ("401", "token"), False, id="unauthorized"),
    pytest.param(FORBIDDEN, sb.ACCESS, ("403", "token"), False, id="forbidden"),
    pytest.param(MISSING, sb.FILE, (A_ZIP,), False, id="missing"),
    pytest.param(BAD_REQUEST, sb.FILE, ("400",), False, id="bad-request"),
    pytest.param(OFFLINE, sb.UNREACHABLE, ("offline", "HF_HUB_OFFLINE"), False, id="offline"),
    pytest.param(SERVER_ERROR, sb.UNREACHABLE, ("500",), True, id="http-500"),
    pytest.param(RATE_LIMITED, sb.UNREACHABLE, ("429",), True, id="http-429"),
    pytest.param(UNREACHABLE, sb.UNREACHABLE, ("could not be reached", "Connection refused"), True, id="unreachable"),
    pytest.param(TIMED_OUT, sb.UNREACHABLE, ("could not be reached", "timed out"), True, id="timed-out"),
    pytest.param(PROXY_REFUSED, sb.UNREACHABLE, ("could not be reached", "ProxyError"), True, id="proxy-refused"),
    pytest.param(
        TransportError("no route to host"), sb.UNREACHABLE, ("could not be reached", "no route to host"), True, id="transport"
    ),
    pytest.param(
        signed_url_error, sb.UNREACHABLE, ("could not be reached", SIGNED_URL.partition("?")[0]), True, id="signed-address"
    ),
    # No disk is written to by a probe: an error of the system is the network's here, whatever its number.
    pytest.param(
        local_fault(errno.EACCES), sb.UNREACHABLE, ("could not be reached", "Permission denied"), True, id="no-socket"
    ),
]


@pytest.mark.parametrize(("failure", "cause", "said", "worth_asking_again"), PROBE_FAILURES)
def test_a_probe_reports_a_failing_hub_and_never_raises(hub, failure, cause, said, worth_asking_again):
    hub.fail(failure)
    sleeps = []

    probe = _probe(hub, token=TOKEN, sleep=sleeps.append)

    assert isinstance(probe, sb.BackupProbe) and probe.ok is False
    assert (probe.cause, probe.remembered, probe.whole_backup) == (cause, False, cause != sb.FILE)
    assert all(part in probe.detail for part in said), probe.detail
    assert "\n" not in probe.detail and TOKEN not in probe.detail
    assert not any(secret in probe.detail for secret in SIGNED_URL_SECRETS)
    # A refusal, a missing file and offline mode are answers; anything else may have been a hiccup.
    assert [call.function for call in hub.calls] == [METADATA] * (2 if worth_asking_again else 1)
    assert sleeps == ([2] if worth_asking_again else [])
    expected = None if cause == sb.FILE else (cause, probe.detail)
    assert sb.remembered_outage(hub.backup("alpha"), TOKEN) == expected


@pytest.mark.parametrize("failure", [case.values[0] for case in FINAL], ids=[case.id for case in FINAL])
def test_a_fetch_and_a_probe_say_the_same_of_the_same_answer(hub, tmp_path, failure):
    # A download wraps most answers to its first request in "could not locate the file"; a probe gets them as
    # they are. One condition must have one cause and one wording, whichever function met it.
    hub.fail(failure)

    fetched = _fail_a_fetch(hub, tmp_path)
    sb.forget_outages()
    probed = _probe(hub, attempts=1)

    assert (probed.cause, probed.detail) == (fetched.cause, fetched.reason)


def test_one_hiccup_does_not_cost_a_probe_its_answer(hub, backup_waits):
    # The metadata request is the one request the client does not retry by itself, and a pre-flight sends one
    # for every pinned file: a single reset connection must not switch the backup off for five minutes.
    hub.fail(UNREACHABLE, times=1)

    probe = sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP))

    assert probe.ok and probe.remembered is False and "sha256 confirmed" in probe.detail
    assert [call.outcome for call in hub.calls] == ["raised", "answered"]
    assert backup_waits == [2]
    assert sb.remembered_outage(hub.backup("alpha")) is None


def test_a_probe_that_fails_twice_gives_its_verdict_and_the_outage_is_remembered(hub, backup_waits):
    hub.fail(SERVER_ERROR)

    probe = sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP))
    again = sb.probe_backup_file(hub.backup("alpha"), hub.entry(NOTES))

    assert (probe.ok, probe.cause, probe.remembered) == (False, sb.UNREACHABLE, False)
    assert (again.ok, again.cause, again.detail, again.remembered) == (False, sb.UNREACHABLE, probe.detail, True)
    assert len(hub.calls) == 2 and backup_waits == [2]


def test_a_hiccup_followed_by_a_refusal_is_a_refusal(hub):
    hub.fail(TIMED_OUT, times=1).fail(GATED)
    sleeps = []
    probe = _probe(hub, sleep=sleeps.append)
    assert (probe.cause, len(hub.calls), sleeps) == (sb.ACCESS, 2, [2])
    assert sb.remembered_outage(hub.backup("alpha")) == (sb.ACCESS, probe.detail)


@pytest.mark.parametrize(("attempts", "requests"), [(None, 1), (0, 1), (1, 1), (2, 2), (4, 4)])
def test_a_probe_asks_as_often_as_it_is_allowed_and_no_more(hub, attempts, requests):
    hub.fail(UNREACHABLE)
    sleeps = []
    probe = _probe(hub, attempts=attempts, sleep=sleeps.append)
    assert not probe.ok and probe.cause == sb.UNREACHABLE
    assert len(hub.calls) == requests and sleeps == [2] * (requests - 1)


def test_a_probe_that_is_answered_at_once_does_not_wait(hub):
    assert _probe(hub, attempts=5).ok
    assert len(hub.calls) == 1


def test_a_probe_of_a_file_the_backup_lacks_says_so(hub):
    hub.remove(A_ZIP)
    probe = _probe(hub)
    assert not probe.ok and not probe.whole_backup and A_ZIP in probe.detail
    assert _probe(hub, NOTES).ok


# --- (h) Tar shards ---------------------------------------------------------------------------


PLAIN_VAULT_PATHS = ["0001/12345.jpg", "12345.jpg", "63756/sub dir/4568 (1).jpg", "a/..b/c...jpg", "é/ü.jpg"]
UNSAFE_VAULT_PATHS = [
    "../escape.jpg",
    "/abs/1.jpg",
    "a/../../b.jpg",
    "a/../b.jpg",
    "a/..",
    "..",
    "a\\b.jpg",
    "a/\x00.jpg",
    "",
    ".",
    "/",
    "./",
    None,
]
# Other spellings of one plain path, and the member name they all share.
SPELLED_VAULT_PATHS = [
    ("a//b.jpg", "a/b.jpg"),
    ("a/./b.jpg", "a/b.jpg"),
    ("./a/b.jpg", "a/b.jpg"),
    ("a/b.jpg/", "a/b.jpg"),
    ("a/.//b.jpg", "a/b.jpg"),
]


@pytest.mark.parametrize("path", PLAIN_VAULT_PATHS)
def test_a_plain_vault_path_is_its_member_name(path):
    assert sb.shard_member_name(path) == path


@pytest.mark.parametrize("unsafe", UNSAFE_VAULT_PATHS)
def test_a_vault_path_that_could_leave_a_directory_is_refused(unsafe):
    with pytest.raises(ValueError):
        sb.shard_member_name(unsafe)


@pytest.mark.parametrize("no_text", [None, float("nan"), 12345, 1.5, b"0001/12345.jpg", Path("0001/12345.jpg")], ids=repr)
def test_a_vault_path_that_is_no_text_is_refused_like_an_unsafe_one(no_text):
    # A manifest read as a table has ``NaN`` where a cell is empty. The reader skips a row whose name is
    # refused, and it knows one refusal: a ``TypeError`` out of here would stop a build of two million rows.
    with pytest.raises(ValueError, match="not a plain relative path"):
        sb.shard_member_name(no_text)


@pytest.mark.parametrize(("spelled", "member"), SPELLED_VAULT_PATHS)
def test_spellings_of_one_path_share_one_member_name(spelled, member):
    # An empty or «.» segment leads nowhere, so it is dropped and not refused. The shards of the backup were
    # packed under the names this gives: the reader must go on finding a vignette where the packer put it.
    assert sb.shard_member_name(spelled) == member
    assert sb.shard_member_name(member) == member


def test_the_packer_and_the_reader_name_a_member_alike():
    # One definition for both, the docstring says: two that drift apart would pack a vignette under one name
    # and look for it under another.
    from planktonzilla.planktonzilla_dataset import backup_sources  # a heavy import, kept to the tests that need it

    def named(function, path):
        try:
            return function(path)
        except ValueError:
            return ValueError

    for path in [*PLAIN_VAULT_PATHS, *UNSAFE_VAULT_PATHS, *(spelled for spelled, _ in SPELLED_VAULT_PATHS)]:
        assert named(backup_sources.safe_member_name, path) == named(sb.shard_member_name, path), repr(path)


def test_the_shard_helper_writes_what_the_packer_writes(tmp_path):
    from planktonzilla.planktonzilla_dataset import backup_sources  # a heavy import, kept to the tests that need it

    files = {"0002/b.jpg": b"second", "0001/a.jpg": b"first", "0001/" + "n" * 150 + ".jpg": b"a long name", "empty.jpg": b""}
    on_disk = {}
    for index, (name, data) in enumerate(files.items()):
        on_disk[name] = tmp_path / "vault" / f"{index}.bin"
        on_disk[name].parent.mkdir(exist_ok=True)
        on_disk[name].write_bytes(data)

    (packed,) = backup_sources.pack_shards(on_disk, tmp_path / "staging", prefix="vignettes", max_bytes=10**9)

    assert tar_shard(files) == packed.read_bytes()
    assert write_shard(tmp_path / "helper" / "shard.tar", files).read_bytes() == packed.read_bytes()


def test_the_shard_helper_lays_members_out_as_the_packer_does(tmp_path):
    long_name = "n" * 150 + ".jpg"
    shard = write_shard(tmp_path / "shard.tar", {"b.jpg": b"bb", long_name: b"long", "a.jpg": b"a"})
    with tarfile.open(shard, "r:") as archive:
        members = archive.getmembers()

    assert [member.name for member in members] == ["a.jpg", "b.jpg", long_name]
    assert {(member.mtime, member.mode, member.uid, member.gid, member.uname, member.gname) for member in members} == {
        (0, 0o644, 0, 0, "", "")
    }
    # PAX, the packer's format: a long name travels in an extended header, not in a GNU «LongLink» record.
    assert members[-1].pax_headers.get("path") == long_name and b"@LongLink" not in shard.read_bytes()
    # The same members give the same bytes, in whatever order they were handed over.
    assert tar_shard({"b.jpg": b"bb", "a.jpg": b"a"}) == tar_shard({"a.jpg": b"a", "b.jpg": b"bb"})
    assert tar_shard({"b.jpg": b"bb", "a.jpg": b"a"}, sort=False) != tar_shard({"a.jpg": b"a", "b.jpg": b"bb"})


def test_a_shard_s_files_come_in_its_order_with_their_sizes_and_bytes(tmp_path):
    files = {"0002/b.jpg": b"the second vignette", "0001/a.jpg": b"the first", "0003/empty.jpg": b""}
    shard = write_shard(tmp_path / "shard.tar", files, sort=False)

    read = [(name, size, stream.read()) for name, size, stream in sb.iter_shard_files(shard)]

    assert read == [(name, len(data), data) for name, data in files.items()]
    assert [name for name, _size, _stream in sb.iter_shard_files(str(shard))] == list(files)


def test_a_member_that_is_not_wanted_need_not_be_read(tmp_path):
    files = {f"{index:04d}.jpg": bytes([index]) * 2000 for index in range(20)}
    shard = write_shard(tmp_path / "shard.tar", files)
    wanted = {name: stream.read() for name, _size, stream in sb.iter_shard_files(shard) if name.endswith("7.jpg")}
    assert wanted == {"0007.jpg": files["0007.jpg"], "0017.jpg": files["0017.jpg"]}


def test_an_empty_shard_has_no_file(tmp_path):
    assert list(sb.iter_shard_files(write_shard(tmp_path / "empty.tar", {}))) == []


def test_member_names_longer_than_a_tar_header_holds_are_read_whole(tmp_path):
    # 100 characters is all a classic header has for a name; the packer writes PAX, which has no limit.
    one_long_segment = "v" * 150 + ".jpg"
    deep = "/".join(["segment"] * 40) + "/vignette.jpg"
    files = {one_long_segment: b"long", deep: b"deep", "short.jpg": b"short"}
    shard = write_shard(tmp_path / "shard.tar", files)

    assert {name: stream.read() for name, _size, stream in sb.iter_shard_files(shard)} == files


def test_only_regular_files_are_yielded(tmp_path):
    members = {
        "0001/a.jpg": b"a vignette",
        "0001/link-to-passwd": symlink_member("/etc/passwd"),
        "0001/link-up": symlink_member("../../outside"),
        "0001/same-as-a.jpg": hardlink_member("0001/a.jpg"),
        "0002": directory_member(),
        "0002/null": device_member(),
        "0002/pipe": fifo_member(),
        "0002/b.jpg": b"another vignette",
    }
    shard = write_shard(tmp_path / "shard.tar", members)
    with tarfile.open(shard) as archive:
        assert len(archive.getmembers()) == len(members)

    read = {name: stream.read() for name, _size, stream in sb.iter_shard_files(shard)}

    assert read == {"0001/a.jpg": b"a vignette", "0002/b.jpg": b"another vignette"}


def test_a_sparse_member_is_not_yielded(tmp_path):
    # A regular file by its type, whose size is what its headers claim: a terabyte of hole in a shard of a few
    # kilobytes, which a reader copying it out would write to the disk as zeros. The packer writes none.
    members = {"0001/a.jpg": b"a vignette", "0001/hole.jpg": sparse_member(2**40), "0002/b.jpg": b"another"}
    shard = write_shard(tmp_path / "shard.tar", members)
    assert shard.stat().st_size < 20_000
    with tarfile.open(shard) as archive:
        assert [(member.name, member.isreg(), member.size) for member in archive if member.issparse()] == [
            ("0001/hole.jpg", True, 2**40)
        ]

    # Names and sizes only: should the member ever be yielded again, this must fail and not read a terabyte.
    yielded = [(name, size) for name, size, _stream in sb.iter_shard_files(shard)]

    assert yielded == [("0001/a.jpg", 10), ("0002/b.jpg", 7)]


def test_hostile_names_are_handed_over_as_text_and_nothing_is_written(tmp_path, monkeypatch):
    outside = tmp_path / "outside" / "absolute.jpg"
    members = {"../escape.jpg": b"up", str(outside): b"absolute", "a/../../b.jpg": b"sideways", "ok.jpg": b"fine"}
    shard = write_shard(tmp_path / "shards" / "shard.tar", members, sort=False)
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    before = sorted(tmp_path.rglob("*"))

    read = [(name, stream.read()) for name, _size, stream in sb.iter_shard_files(shard)]

    assert read == list(members.items())
    assert sorted(tmp_path.rglob("*")) == before
    assert not outside.exists() and not (tmp_path / "escape.jpg").exists()


@pytest.mark.parametrize(
    ("compress", "suffix"), [(gzip.compress, ".tar.gz"), (bz2.compress, ".tar.bz2"), (lzma.compress, ".tar.xz")]
)
def test_a_compressed_archive_is_not_a_shard(tmp_path, compress, suffix):
    # The shards are plain tar. A compressed file under a shard's name is not what was pinned, and reading one
    # would mean decompressing data from the network to find out what it is.
    path = tmp_path / f"shard{suffix}"
    path.write_bytes(compress(tar_shard({"a.jpg": b"a vignette"})))
    with pytest.raises(tarfile.ReadError):
        list(sb.iter_shard_files(path))


def test_a_file_that_is_no_archive_is_not_a_shard(tmp_path):
    path = tmp_path / "shard.tar"
    path.write_bytes(b"<html>503 Service Unavailable</html>" * 100)
    with pytest.raises(tarfile.ReadError):
        list(sb.iter_shard_files(path))


def test_the_members_already_passed_are_not_kept_in_memory(tmp_path, monkeypatch):
    # A shard holds hundreds of thousands of members, and ``tarfile`` remembers every one it has seen.
    shard = write_shard(tmp_path / "shard.tar", {f"{index:04d}.jpg": b"x" for index in range(300)})
    opened = []
    open_archive = tarfile.open

    def spy(*args, **kwargs):
        opened.append(open_archive(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(sb.tarfile, "open", spy)

    kept = [len(opened[0].members) for _name, _size, _stream in sb.iter_shard_files(shard)]

    assert len(kept) == 300 and max(kept) <= 1


# --- (i) The fixtures of conftest.py, and the doubles against the real client ------------------


def test_the_guard_refuses_a_download_and_says_which(real_hub_guard, tmp_path):
    backup = sb.source_backup(_pins(), "alpha")

    with pytest.raises(pytest.fail.Exception) as refused:
        sb.fetch_backup_file(backup, backup.entries[0], tmp_path, token=TOKEN, sleep=_no_sleep)

    message = str(refused.value)
    assert "source_backup.hf_hub_download" in message and "«alpha/a.zip»" in message and "plankton-tests/raw-backup" in message
    assert "FakeHub" in message and "origin" in message and TOKEN not in message
    # Not an ``Exception``: the code around this very call catches those, to fall back to the publisher.
    assert not isinstance(refused.value, Exception)
    assert real_hub_guard == [message]
    real_hub_guard.clear()


def test_the_guard_refuses_a_probe_and_says_which(real_hub_guard):
    backup = sb.source_backup(_pins(), "alpha")

    with pytest.raises(pytest.fail.Exception) as refused:
        sb.probe_backup_file(backup, backup.entries[1], token=TOKEN)

    message = str(refused.value)
    assert "source_backup.get_hf_file_metadata" in message and backup.url(backup.entries[1]) in message
    assert TOKEN not in message and not isinstance(refused.value, Exception)
    real_hub_guard.clear()


FIXTURES_PROBE = """
import os
from pathlib import Path

import huggingface_hub
from huggingface_hub import constants

from planktonzilla.dataset_import import source_backup as sb

ENTRY = sb.BackupEntry("alpha/a.zip", 1, "a" * 64, "https://publisher.example/a.zip", "download")
BACKUP = sb.SourceBackup("plankton-tests/raw-backup", "0" * 40, "alpha", (ENTRY,))


def test_reaches_the_hub(tmp_path):
    sb.fetch_backup_file(BACKUP, ENTRY, tmp_path)


def test_reaches_the_hub_and_swallows_the_refusal(tmp_path):
    try:
        sb.fetch_backup_file(BACKUP, ENTRY, tmp_path)
    except BaseException:
        pass


def test_reaches_nothing(tmp_path):
    assert sb.pin_problem(__file__, ENTRY)


def _unreachable(*args, **kwargs):
    raise ConnectionResetError("Connection reset by peer")


def test_leaves_an_outage_behind_and_waits_for_nothing(tmp_path, monkeypatch, backup_waits):
    monkeypatch.setattr(sb, "hf_hub_download", _unreachable)
    try:
        sb.fetch_backup_file(BACKUP, ENTRY, tmp_path)
    except sb.BackupUnavailableError as error:
        assert error.cause == sb.UNREACHABLE
    assert sb.remembered_outage(BACKUP) is not None
    assert backup_waits == [5, 10]


def test_finds_no_outage_left_by_the_test_before(backup_waits):
    assert sb.remembered_outage(BACKUP) is None
    assert backup_waits == []


def test_finds_no_saved_login_and_exchanges_no_token():
    assert "HF_OIDC_RESOURCE" not in os.environ
    assert not Path(constants.HF_TOKEN_PATH).exists() and not Path(constants.HF_STORED_TOKENS_PATH).exists()
    assert huggingface_hub.get_token() is None
"""

# A file named as one of the two that read the real Hub, with the credentials of whoever runs them.
REAL_HUB_PROBE = """
import os

import huggingface_hub
from huggingface_hub import constants


def test_finds_the_login_saved_on_this_machine(monkeypatch):
    assert constants.HF_TOKEN_PATH == os.path.join(os.environ["HF_HOME"], "token")
    assert os.environ["HF_OIDC_RESOURCE"], "and the environment as it is"
    # The exchange it asks for would go to the network: out of the way, for this one look at the login.
    monkeypatch.delenv("HF_OIDC_RESOURCE")
    assert huggingface_hub.get_token() == "a-login-saved-on-this-machine"
"""


def test_the_fixtures_of_conftest_hold_for_a_test_that_knows_nothing_of_them(tmp_path):
    # They are fixtures, so what they do to a test that never asks for them only shows in a run of its own:
    # here, of a file outside this repository's tests, with a saved login to find and a token to exchange.
    # Offline, so that nothing the client is left to do by itself can reach the Hub.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_fixtures_probe.py").write_text(FIXTURES_PROBE, encoding="utf-8")
    (tmp_path / "test_train.py").write_text(REAL_HUB_PROBE, encoding="utf-8")
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "token").write_text("a-login-saved-on-this-machine\n", encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    environment.update(
        PYTHONIOENCODING="utf-8",
        HF_HOME=str(tmp_path / "home"),
        HF_OIDC_RESOURCE="repo:plankton-tests/raw-backup",
        HF_HUB_OFFLINE="1",
    )
    environment.pop("HF_TOKEN_PATH", None)

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q", "-rfE", str(tmp_path)],
        cwd=root,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        timeout=600,
    )

    report = run.stdout + run.stderr
    verdicts = {
        (line.split(" ", 1)[0], line.split("::", 1)[1].split(" ", 1)[0])
        for line in report.splitlines()
        if line.startswith(("FAILED ", "ERROR ")) and "::" in line
    }
    # The test that reaches the Hub fails where it does so; the one that swallows the refusal fails as it ends;
    # the others are left alone, and find neither an outage, nor a login, nor anything to wait for. But for the
    # one in a file that reads the real Hub: it finds the login where the client keeps it.
    assert verdicts == {("FAILED", "test_reaches_the_hub"), ("ERROR", "test_reaches_the_hub_and_swallows_the_refusal")}, report
    assert "1 failed, 6 passed, 1 error" in report, report
    assert "source_backup.hf_hub_download was called for «alpha/a.zip» of plankton-tests/raw-backup" in report, report
    assert "a-login-saved-on-this-machine" not in report
    assert (tmp_path / "home" / "token").read_text(encoding="utf-8") == "a-login-saved-on-this-machine\n"


def test_no_test_finds_the_login_saved_on_this_machine(no_saved_hub_login, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    assert hub_constants.HF_TOKEN_PATH == str(no_saved_hub_login) and not no_saved_hub_login.exists()
    assert Path(hub_constants.HF_STORED_TOKENS_PATH).parent == no_saved_hub_login.parent
    assert "HF_OIDC_RESOURCE" not in os.environ
    assert huggingface_hub.get_token() is None

    # A test that wants a login to be found writes one of its own there, and the client finds that one.
    no_saved_hub_login.parent.mkdir(parents=True)
    no_saved_hub_login.write_text(TOKEN, encoding="utf-8")
    assert huggingface_hub.get_token() == TOKEN


# The tests that read the gated dataset of the real Hub with whatever credentials the client finds, by the module
# they are in: anonymous, ten of them fail (one parametrisation in the first, nine in the second).
READING_THE_REAL_HUB = {
    "test_datasets.py": ["test_dataset_prepare_datasets"],
    "test_train.py": ["test_training", "test_training_custom_losses", "test_the_test_split_is_only_read_when_asked_for"],
}


def test_the_tests_that_read_the_real_hub_keep_the_credentials_of_this_machine_by_their_module(request):
    # They are not run here: they need the network. The rule of both fixtures goes by the module, so the module is
    # what is held against it, and the tests are held to being where the rule looks for them.
    tests = Path(__file__).parent
    for module, names in READING_THE_REAL_HUB.items():
        text = (tests / module).read_text(encoding="utf-8")
        assert all(f"\ndef {name}(" in text for name in names), module
        assert conftest.reads_the_real_hub(types.SimpleNamespace(path=tests / module)), module
    assert set(conftest.REAL_HUB_MODULES) == set(READING_THE_REAL_HUB)
    assert not conftest.reads_the_real_hub(request.node)
    assert hub_constants.HF_TOKEN_PATH != os.path.join(hub_constants.HF_HOME, "token"), "and this test is not one of them"


# A token as a developer's shell holds one, and another under the variable's older name: nobody's, and
# recognisable wherever they turn up.
EXPORTED_TOKEN = "a-token-a-developer-exported"
OLDER_EXPORTED_TOKEN = "another-under-the-older-name"


@pytest.mark.parametrize(
    "held",
    [
        {},
        {"HF_TOKEN": ""},
        {"HF_TOKEN": EXPORTED_TOKEN},
        {"HUGGING_FACE_HUB_TOKEN": OLDER_EXPORTED_TOKEN},
        {"HF_TOKEN": EXPORTED_TOKEN, "HUGGING_FACE_HUB_TOKEN": OLDER_EXPORTED_TOKEN},
    ],
    ids=["no-token", "an-empty-one", "HF_TOKEN", "the-older-name", "both"],
)
def test_a_token_of_the_environment_is_a_placeholder_for_the_length_of_a_test_and_only_where_one_is_set(monkeypatch, held):
    # What ``conftest.no_ambient_hub_token`` does for every test, done here by hand to an environment of this
    # test's making. A variable that is not set stays unset: the suite has to pass with a token and without.
    for name in conftest.TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in held.items():
        monkeypatch.setenv(name, value)

    with pytest.MonkeyPatch.context() as for_one_test:
        hidden = conftest.hide_ambient_token(for_one_test)
        during = {name: os.environ.get(name) for name in conftest.TOKEN_VARIABLES}
        found = huggingface_hub.get_token()
    after = {name: os.environ.get(name) for name in conftest.TOKEN_VARIABLES}

    assert hidden == [name for name in conftest.TOKEN_VARIABLES if held.get(name)]
    assert during == {
        name: conftest.PLACEHOLDER_TOKEN if held.get(name) else held.get(name) for name in conftest.TOKEN_VARIABLES
    }
    assert found == (conftest.PLACEHOLDER_TOKEN if hidden else None)
    assert after == {name: held.get(name) for name in conftest.TOKEN_VARIABLES}, "and the environment is back afterwards"
    assert conftest.PLACEHOLDER_TOKEN not in (EXPORTED_TOKEN, OLDER_EXPORTED_TOKEN) and conftest.PLACEHOLDER_TOKEN


def test_this_very_test_finds_no_token_of_the_environment():
    # Names only, should it fail: the value is the one thing this test must not print.
    assert not [name for name in conftest.TOKEN_VARIABLES if os.environ.get(name) not in (None, "", conftest.PLACEHOLDER_TOKEN)]


TOKEN_PROBE = """
import os

from planktonzilla.dataset_import import source_backup as sb
from tests.conftest import PLACEHOLDER_TOKEN

ENTRY = sb.BackupEntry("alpha/a.zip", 1, "a" * 64, "https://publisher.example/a.zip", "download")
BACKUP = sb.SourceBackup("plankton-tests/raw-backup", "0" * 40, "alpha", (ENTRY,))


def test_hands_the_token_of_the_environment_to_the_hub(tmp_path):
    sb.fetch_backup_file(BACKUP, ENTRY, tmp_path, token=os.environ["HF_TOKEN"])


def test_finds_a_placeholder_in_each_variable():
    assert os.environ["HF_TOKEN"] == os.environ["HUGGING_FACE_HUB_TOKEN"] == PLACEHOLDER_TOKEN
"""

KEPT_TOKEN_PROBE = """
import os


def test_finds_the_environment_as_it_is():
    assert os.environ["HF_TOKEN"].startswith("a-token-") and os.environ["HUGGING_FACE_HUB_TOKEN"].startswith("another-")
"""


def test_a_failing_test_prints_no_token_of_the_environment(tmp_path):
    # An importer hands the Hub the token its config read from HF_TOKEN, and pytest prints the arguments of
    # the frames of a test that fails: here of the guard's refusal, which is called with the token. The
    # client's own pytest plugin would redact it, where the client is recent enough to have one and nobody
    # switched it off: it is switched off here, so that what is shown is that the token never entered the test.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_token_probe.py").write_text(TOKEN_PROBE, encoding="utf-8")
    # One of the two files that are run by hand with the token of whoever runs them, by its name.
    (tmp_path / "test_datasets.py").write_text(KEPT_TOKEN_PROBE, encoding="utf-8")
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HOME": str(tmp_path / "home")}
    environment.update(HF_TOKEN=EXPORTED_TOKEN, HUGGING_FACE_HUB_TOKEN=OLDER_EXPORTED_TOKEN)

    plugins = ["-p", "tests.conftest", "-p", "no:huggingface_hub", "-p", "no:cacheprovider"]
    run = subprocess.run(
        [sys.executable, "-m", "pytest", *plugins, "-q", "-rfE", "--tb=long", "--showlocals", str(tmp_path)],
        cwd=root,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        timeout=600,
    )

    report = run.stdout + run.stderr
    assert "1 failed, 2 passed" in report, report
    assert "FAILED" in report and "test_hands_the_token_of_the_environment_to_the_hub" in report, report
    assert EXPORTED_TOKEN not in report and OLDER_EXPORTED_TOKEN not in report
    # The arguments WERE printed, with what stood in the variable's place: this check has not lost its subject.
    assert f"'token': '{conftest.PLACEHOLDER_TOKEN}'" in report, report


def test_the_pauses_of_the_module_are_written_down_instead_of_slept(hub, tmp_path, monkeypatch, backup_waits):
    # Neither function is given a ``sleep`` here, as an importer gives none; and the module has no other way
    # of waiting than the one it is given.
    monkeypatch.setattr(time, "sleep", lambda seconds: pytest.fail(f"the module slept {seconds} s by itself"))
    hub.fail(CUT, times=2, on=DOWNLOAD).fail(TIMED_OUT, times=1, on=METADATA)

    assert sb.fetch_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), tmp_path).read_bytes() == ARCHIVE
    assert sb.probe_backup_file(hub.backup("alpha"), hub.entry(NOTES)).ok

    assert backup_waits == [5, 10, sb.PROBE_RETRY_WAIT]


def test_the_module_itself_waits_by_the_clock_unless_told_otherwise(monkeypatch):
    # What the fixture above replaces for the length of a test: read on a copy of the module it never touched.
    fresh = _module_against(monkeypatch, hub_errors)
    assert fresh.fetch_backup_file.__kwdefaults__["sleep"] is time.sleep
    assert fresh.probe_backup_file.__kwdefaults__["sleep"] is time.sleep
    assert (fresh.fetch_backup_file.__kwdefaults__["attempts"], fresh.probe_backup_file.__kwdefaults__["attempts"]) == (3, 2)


def test_the_guard_covers_every_way_the_module_reaches_the_hub():
    # The guard and FakeHub replace two names of the module. Another route to the network (a third function of
    # the client, an HTTP library of its own) would pass both unseen: extend them before extending this list.
    imported = set()
    for node in ast.walk(ast.parse(Path(sb.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.update(f"{'.' * node.level}{node.module or ''}.{alias.name}" for alias in node.names)

    from_the_client = {name for name in imported if name.split(".")[0] == "huggingface_hub"}
    assert from_the_client == {
        "huggingface_hub.errors",
        "huggingface_hub.get_hf_file_metadata",
        "huggingface_hub.hf_hub_download",
        "huggingface_hub.hf_hub_url",
        # Checks the spelling of a name and sends nothing.
        "huggingface_hub.utils.validate_repo_id",
    }, "source_backup uses something else of huggingface_hub: guard it in conftest.py and give FakeHub a double of it first"
    network = {"requests", "httpx", "httpx2", "urllib", "urllib3", "http", "socket", "aiohttp", "fsspec", "datasets"}
    assert not {name for name in imported if name.split(".")[0] in network}
    # And nothing of the importer, which imports this module.
    assert not {name for name in imported if "dataset_importer" in name}


def test_fakehub_records_a_token_of_the_environment_as_a_placeholder(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "a-token-set-in-the-environment")
    hub = _new_hub().install(monkeypatch)

    _fetch(hub, tmp_path, token="a-token-set-in-the-environment")
    sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), token="a-token-set-in-the-environment")

    assert [call.token for call in hub.calls] == [AMBIENT_TOKEN, AMBIENT_TOKEN]
    assert "a-token-set-in-the-environment" not in repr(hub.calls)


def test_fakehub_looks_for_no_saved_login(tmp_path, monkeypatch):
    # To know a saved login a double would have to ask the client for it, and the client may exchange or refresh
    # a token over the network, and write the saved login back, before it answers. The two variables are enough.
    saved_login = tmp_path / "saved-login"
    saved_login.write_text("a-token-saved-by-a-login\n", encoding="utf-8")
    monkeypatch.setattr(hub_constants, "HF_TOKEN_PATH", str(saved_login))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: pytest.fail("a test double asked the client for a token"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    hub = _new_hub().install(monkeypatch)

    _fetch(hub, tmp_path / "data", token="a-token-saved-by-a-login")
    sb.probe_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), token="a-token-saved-by-a-login")

    assert [call.token for call in hub.calls] == ["a-token-saved-by-a-login", "a-token-saved-by-a-login"]
    assert saved_login.read_text(encoding="utf-8") == "a-token-saved-by-a-login\n"


def test_fakehub_fails_as_often_as_told_and_only_where_told(hub, tmp_path):
    hub.fail(MISSING, path=NOTES)
    hub.fail(CUT, path=A_ZIP, times=1, on=DOWNLOAD)

    assert _probe(hub).ok
    assert not _probe(hub, NOTES).ok
    with pytest.raises(sb.BackupUnavailableError):
        _fetch(hub, tmp_path, attempts=1)
    # The Hub would serve the file now. The module remembers that it did not, and is the one to be told.
    sb.forget_outages()
    assert _fetch(hub, tmp_path, attempts=1).read_bytes() == ARCHIVE

    hub.recover()
    assert _probe(hub, NOTES).ok
    assert [call.outcome for call in hub.calls] == ["answered", "raised", "raised", "written", "answered"]


def test_fakehub_recovers_while_the_module_goes_on_remembering(hub, tmp_path):
    hub.fail(GATED)
    assert not _probe(hub).ok

    hub.recover()

    assert _probe(hub).remembered and len(hub.calls) == 1
    sb.forget_outages()
    assert _probe(hub).ok and len(hub.calls) == 2


def test_fakehub_raises_what_this_machine_s_disk_raises_under_a_transfer(hub, tmp_path):
    for code, raised in ((errno.ENOSPC, OSError), (errno.EACCES, PermissionError), (errno.EROFS, OSError)):
        fault = local_fault(code)
        assert type(fault) is raised and fault.errno == code and fault.strerror == os.strerror(code)
        assert not isinstance(fault, hub_errors.HfHubHTTPError)

    fault = local_fault(errno.ENOSPC)
    hub.fail(fault, times=1, on=DOWNLOAD)
    with pytest.raises(OSError) as raised:
        hub.hf_hub_download(REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=tmp_path)
    # The question about the file was answered, the transfer was under way, and nothing of it is left.
    assert raised.value is fault and _left_in(tmp_path) == []
    assert Path(hub.hf_hub_download(REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=tmp_path)).is_file()


def test_the_fake_clock_moves_only_when_it_is_told_to(monkeypatch):
    the_module_s_own = sb._now
    with monkeypatch.context() as patched:
        clock = FakeClock().install(patched)
        assert sb._now is clock and clock() == clock() == 1000.0
        clock.advance(sb.ACCESS_COOL_DOWN)
        assert sb._now() == 1000.0 + sb.ACCESS_COOL_DOWN
        assert FakeClock(now=5.0)() == 5.0
    assert sb._now is the_module_s_own


def test_fakehub_refuses_what_it_has_no_behaviour_for(hub, tmp_path):
    with pytest.raises(pytest.fail.Exception, match="not modelled"):
        hub.hf_hub_download(REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION)
    with pytest.raises(pytest.fail.Exception, match="not modelled"):
        hub.hf_hub_download(REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=tmp_path, local_files_only=True)
    with pytest.raises(TypeError):
        hub.hf_hub_download(REPO_ID, A_ZIP, local_dir=tmp_path, no_such_argument=1)


def test_fakehub_fails_a_test_whose_code_asks_for_ever(hub):
    url = hub.backup("alpha").url(hub.entry(A_ZIP))
    hub.max_calls = 3
    for _ in range(3):
        hub.get_hf_file_metadata(url)
    with pytest.raises(pytest.fail.Exception, match="looping"):
        hub.get_hf_file_metadata(url)


class _Wire:
    """The Hub as the real client meets it: HTTP answers, made from a :class:`FakeHub`'s files.

    The same Hub a second time, one level down: FakeHub stands in for two functions of
    the client, this answers the client's requests. Holding one against the other is
    what keeps the double honest.
    """

    def __init__(self):
        self.hub = None
        self.failure = None
        self.requests = []
        self.downloads = []
        # Called when the request for a file's bytes arrives, which is while the client's transfer is under way.
        self.on_transfer = None
        # False: the answer about a small file names no ETag, which nothing obliges a server to send.
        self.etag_named = True
        self._transferring = None

    def __call__(self, request):
        if request.url.path == "/api/agent-harnesses":
            # Not about any file: the client's occasional look at who is calling it. It copes with a 404.
            return http.Response(404, request=request)
        self.requests.append(request)
        stage = ASKING if request.method == "HEAD" else TRANSFER
        if stage == TRANSFER and self.on_transfer is not None:
            self.on_transfer()
        if self.failure is not None and self.failure.stage == stage:
            response = self.failure.response(request)
            if response is None:
                raise self.failure.no_answer(request)
            return response
        if stage == TRANSFER:
            body = self.hub.transfer(self._transferring)
            return http.Response(200, headers={"Content-Length": str(len(body))}, content=body, request=request)

        # /datasets/<owner>/<name>/resolve/<revision>/<path of the file>
        _, kind, owner, name, _resolve, revision, *segments = request.url.path.split("/")
        path = "/".join(segments)
        if kind != "datasets" or f"{owner}/{name}" != self.hub.repo_id:
            return NO_REPO.response(request)
        if revision != self.hub.revision or path not in self.hub.files:
            return MISSING.response(request)
        self._transferring = path
        etag, size = self.hub.etag(path), str(len(self.hub.files[path]))
        headers = {hub_constants.HUGGINGFACE_HEADER_X_REPO_COMMIT: self.hub.revision}
        if len(etag) == 64:
            # An LFS file: the Hub describes it in headers and redirects to where its bytes are.
            headers[hub_constants.HUGGINGFACE_HEADER_X_LINKED_ETAG] = f'"{etag}"'
            headers[hub_constants.HUGGINGFACE_HEADER_X_LINKED_SIZE] = size
            return http.Response(302, headers={**headers, "Location": SIGNED_URL}, request=request)
        named = {"ETag": f'"{etag}"'} if self.etag_named else {}
        return http.Response(200, headers={**headers, **named, "Content-Length": size}, request=request)


def _no_socket(*args, **kwargs):
    pytest.fail("the real client opened a socket: a request got past the transport that answers from memory")


@pytest.fixture
def wire(monkeypatch, caplog):
    """The installed client, set to run in this process against a Hub that lives in memory.

    Its HTTP session is given a transport that answers from a :class:`_Wire`, so
    everything from the request it builds to the exception it raises is the real
    client's code, and no socket is opened (one that is fails the test). No token of the
    environment can enter a request either: there is none to find, in a variable here and
    in a saved login for every test (``no_saved_hub_login`` in conftest.py).
    """
    # The client lets its session be replaced and has no way to ask for the factory in use, which must be
    # put back afterwards. Imported here: should that private module move, only the tests on the wire say so.
    from huggingface_hub.utils import _http as hub_http

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(socket.socket, "connect", _no_socket)
    # Between its own retries the client waits, and it reports each one.
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    caplog.set_level(logging.CRITICAL, logger="huggingface_hub")

    wire = _Wire()
    factory_in_use = hub_http._GLOBAL_CLIENT_FACTORY
    # The hooks of the client's own session, so that a request is prepared and refused (offline mode) as usual.
    hooks = huggingface_hub.get_session().event_hooks
    huggingface_hub.set_client_factory(
        lambda: http.Client(transport=http.MockTransport(wire), event_hooks=hooks, follow_redirects=True, timeout=None)
    )
    yield wire
    huggingface_hub.set_client_factory(factory_in_use)


# The part of a temporary file's name that no two downloads share.
_DRAWN_FOR_ONE_DOWNLOAD = re.compile(r"\.[0-9a-f]{8}\.incomplete$")


def _partials(folder) -> list:
    """The temporary files of downloads in ``folder``: name (less the part drawn for one download) and size."""
    if folder is None or not folder.is_dir():
        return []
    return sorted(
        (_DRAWN_FOR_ONE_DOWNLOAD.sub(".<drawn>.incomplete", left.name), left.stat().st_size)
        for left in folder.glob("*.incomplete")
    )


class _Bar:
    """A progress class that writes down what is done to it; a subclass with a list for ``made`` keeps its bars.

    A subclass with a folder for ``beside`` also writes down the temporary files that are in it when the bar
    is made, which is when a transfer is about to write its first byte.
    """

    made = None
    beside = None

    def __init__(self, **kwargs):
        self.made_with = kwargs
        self.advanced = 0
        self.closed = False
        self.partials = _partials(self.beside)
        self.made.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *raised):
        self.closed = True

    def update(self, amount=1):
        self.advanced += amount

    def close(self):
        self.closed = True


def _quiet_bar() -> type:
    """A progress class of its own for one download, which draws nothing."""
    return type("Bar", (_Bar,), {"made": []})


LOCAL_STATES = (
    "nothing",
    "the file",
    "another file",
    "the file, recorded",
    "another file, recorded",
    "the file, written to since it was recorded",
    "another file, written to since it was recorded",
    "the file, recorded for another commit",
    "another file, recorded for another commit",
    "another file, with a record nobody can read",
    "what a killed download left",
)


def _put(local_dir: Path, state: str, hub: FakeHub, path: str) -> None:
    """Bring a download directory into ``state``, by hand and the same way for the client and for the double."""
    if state == "nothing":
        return
    if state == "what a killed download left":
        hub.leave_killed_download(local_dir, path)
        return
    target = local_dir / path
    record = local_dir / ".cache" / "huggingface" / "download" / f"{path}.metadata"
    target.parent.mkdir(parents=True)
    target.write_bytes(hub.files[path] if state.startswith("the file") else bytes(byte ^ 0xFF for byte in hub.files[path]))
    if "record" not in state:
        return
    record.parent.mkdir(parents=True)
    now = time.time()
    if "nobody can read" in state:
        record.write_text("not a record\n", encoding="utf-8")
        return
    commit, etag = ("f" * 40, "e" * 64) if "another commit" in state else (hub.revision, hub.etag(path))
    record.write_text(f"{commit}\n{etag}\n{now}\n", encoding="utf-8")
    written = now + 60 if "written to since" in state else now - 60
    os.utime(target, (written, written))


def _status(error):
    return getattr(getattr(error, "response", None), "status_code", None)


def _observed(download, base: Path, local_dir: Path, path: str) -> tuple:
    """Everything a caller can tell about one download: what came back or was raised, what is on disk after, and
    what was done to the progress class it was given (and which temporary files were there when it was)."""
    target = local_dir / path
    record = local_dir / ".cache" / "huggingface" / "download" / f"{path}.metadata"
    bar = type("Bar", (_Bar,), {"made": [], "beside": record.parent})
    try:
        returned = Path(download(tqdm_class=bar))
    except Exception as error:
        cause = error.__cause__
        result = ("raised", type(error), _status(error), str(error), type(cause), _status(cause))
    else:
        result = ("returned", returned.relative_to(base.resolve()).as_posix(), returned.read_bytes())
    on_disk = (
        local_dir.exists(),
        target.read_bytes() if target.is_file() else None,
        record.read_text(encoding="utf-8").splitlines()[:2] if record.is_file() else None,
        _partials(record.parent),
    )
    progress = [(sorted(made.made_with.items()), made.advanced, made.closed, made.partials) for made in bar.made]
    return result, on_disk, progress


SITUATIONS = [
    None,
    "wrong bytes of the right length",
    "a transfer of another length",
    "another repo",
    "another revision",
    GATED,
    NOT_GRANTED,
    NO_REPO,
    MISSING,
    ALLOWANCE_USED_UP,
    UNAUTHORIZED,
    FORBIDDEN,
    BAD_REQUEST,
    SERVER_ERROR,
    RATE_LIMITED,
    UNREACHABLE,
    TIMED_OUT,
    PROXY_REFUSED,
    OFFLINE,
    CUT,
    STORAGE_ERROR,
    STORAGE_RATE_LIMITED,
]


def _arranged(situation, hub: FakeHub, path: str) -> tuple:
    """Bring ``hub`` into ``situation``; returns the repo and revision to ask for, and the wire's failure if any."""
    repo_id, revision = hub.repo_id, hub.revision
    if situation == "wrong bytes of the right length":
        hub.corrupt(path, times=None)
    elif situation == "a transfer of another length":
        hub.corrupt(path, times=None, data=b"short")
    elif situation == "another repo":
        repo_id = "someone/else"
    elif situation == "another revision":
        revision = "9" * 40
    return repo_id, revision, situation if isinstance(situation, HubFailure) else None


def _named(situation) -> str:
    return str(situation).replace(" ", "-")


@pytest.mark.parametrize("situation", SITUATIONS, ids=_named)
def test_fakehub_downloads_exactly_as_the_real_client_does(wire, tmp_path, monkeypatch, situation):
    # Both kinds of file, every state a download directory can be found in, forced or not: forty-four downloads
    # by the client and as many by the double, which must come out alike to the last message and the last file.
    differences = []
    for number, (path, state, forced) in enumerate(itertools.product((A_ZIP, NOTES), LOCAL_STATES, (False, True))):
        seen = {}
        for who in ("client", "double"):
            hub = _new_hub()
            repo_id, revision, failure = _arranged(situation, hub, path)
            base = tmp_path / f"{number}-{who}"
            local_dir = base / "copies"
            _put(local_dir, state, hub, path)
            if who == "client":
                wire.hub, wire.failure = hub, failure
                function = huggingface_hub.hf_hub_download
            else:
                if failure is not None:
                    hub.fail(failure)
                function = hub.hf_hub_download
            # Offline mode is a setting of the client, not an answer of the Hub: the client is put in it, the
            # double is told to do as the client then does.
            monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", who == "client" and failure is OFFLINE)
            download = functools.partial(
                function,
                repo_id,
                path,
                repo_type="dataset",
                revision=revision,
                local_dir=local_dir,
                token=TOKEN,
                force_download=forced,
            )
            seen[who] = _observed(download, base, local_dir, path)
        if seen["client"] != seen["double"]:
            differences.append(
                f"{path}, {state}, force_download={forced}:\n  client: {seen['client']}\n  double: {seen['double']}"
            )
    assert not differences, "\n".join(differences)


@pytest.mark.parametrize("situation", [situation for situation in SITUATIONS if not isinstance(situation, str)], ids=_named)
def test_fakehub_answers_about_a_file_exactly_as_the_real_client_does(wire, monkeypatch, situation):
    differences = []
    for path in (A_ZIP, NOTES, "alpha/absent.bin", "beta/elsewhere.zip"):
        seen = {}
        for who in ("client", "double"):
            hub = _new_hub()
            url = hub.backup("alpha").url(hub.entry(A_ZIP)).replace(A_ZIP, path)
            if who == "client":
                wire.hub, wire.failure = hub, situation
                ask = huggingface_hub.get_hf_file_metadata
            else:
                if situation is not None:
                    hub.fail(situation)
                ask = hub.get_hf_file_metadata
            monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", who == "client" and situation is OFFLINE)
            try:
                answer = ask(url, token=TOKEN, timeout=30, library_name="planktonzilla", library_version="0")
            except Exception as error:
                seen[who] = ("raised", type(error), _status(error), str(error), type(error.__cause__))
            else:
                seen[who] = ("answered", type(answer), answer.commit_hash, answer.etag, answer.size, answer.location)
        if seen["client"] != seen["double"]:
            differences.append(f"{path}:\n  client: {seen['client']}\n  double: {seen['double']}")
    assert not differences, "\n".join(differences)


def test_fakehub_resolves_a_symlinked_directory_as_the_real_client_does(wire, tmp_path):
    # The client answers with the RESOLVED path, which is why the module returns a spelling of its own.
    (tmp_path / "disk").mkdir()
    _symlink(tmp_path / "data", tmp_path / "disk")
    wire.hub = _new_hub()
    for who, download in (("client", huggingface_hub.hf_hub_download), ("double", _new_hub().hf_hub_download)):
        returned = download(
            REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=tmp_path / "data" / who, token=TOKEN
        )
        assert returned == str(tmp_path.resolve() / "disk" / who / "alpha" / "a.zip")


def test_fakehub_leaves_what_the_real_client_leaves_when_it_is_killed_in_mid_transfer(wire, tmp_path):
    # Killed, the client cleans nothing up: what it leaves is what is on disk while its transfer is under way.
    wire.hub = _new_hub()
    seen = []

    def on_disk(local_dir):
        record = local_dir / ".cache" / "huggingface" / "download" / f"{A_ZIP}.metadata"
        return (local_dir / A_ZIP).exists(), record.exists(), _partials(record.parent)

    wire.on_transfer = lambda: seen.append(on_disk(tmp_path / "client"))
    huggingface_hub.hf_hub_download(
        REPO_ID,
        A_ZIP,
        repo_type="dataset",
        revision=REVISION,
        local_dir=tmp_path / "client",
        token=TOKEN,
        tqdm_class=_quiet_bar(),
    )
    left = wire.hub.leave_killed_download(tmp_path / "double", A_ZIP, received=b"")

    # Neither the file nor a record of it, and one temporary file, named as the client names its own.
    assert seen == [on_disk(tmp_path / "double")]
    assert seen[0][:2] == (False, False) and len(seen[0][2]) == 1
    assert left.is_file() and left.parent == tmp_path / "double" / ".cache" / "huggingface" / "download" / "alpha"
    # By default it holds the first half of the file, and each one left is a file of its own.
    half = wire.hub.leave_killed_download(tmp_path / "double", A_ZIP)
    assert half != left and half.read_bytes() == ARCHIVE[: len(ARCHIVE) // 2]
    assert len(_partials(left.parent)) == 2 and not (tmp_path / "double" / A_ZIP).exists()


@pytest.fixture
def backup_on_the_wire(wire, monkeypatch):
    """``source_backup`` with the REAL client back in place of the guard, and the Hub in memory behind it.

    ``wire.downloads`` lists the files the module asked the client to download, one entry
    a call: the client makes several requests for one call, and may repeat them.
    """
    wire.hub = _new_hub()

    def download(repo_id, filename, **kwargs):
        wire.downloads.append(filename)
        return huggingface_hub.hf_hub_download(repo_id, filename, **kwargs)

    monkeypatch.setattr(sb, "hf_hub_download", download)
    monkeypatch.setattr(sb, "get_hf_file_metadata", huggingface_hub.get_hf_file_metadata)
    return wire


def _fetch_for_real(wire, directory, path=A_ZIP, **kwargs) -> Path:
    kwargs.setdefault("sleep", _no_sleep)
    kwargs.setdefault("token", TOKEN)
    return sb.fetch_backup_file(wire.hub.backup("alpha"), wire.hub.entry(path), directory, show_progress=False, **kwargs)


def _user_agent() -> str:
    """How the client spells this library's name and version, at the head of its User-Agent."""
    version = _installed_version()
    return "planktonzilla" if version is None else f"planktonzilla/{version}"


def test_through_the_real_client_a_file_is_fetched_verified_and_then_reused(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    entry = wire.hub.entry(A_ZIP)

    fetched = _fetch_for_real(wire, tmp_path)

    assert fetched == _where(tmp_path, entry) and fetched.read_bytes() == ARCHIVE
    asked, transferred = wire.requests
    assert (asked.method, str(asked.url)) == ("HEAD", wire.hub.backup("alpha").url(entry))
    assert (transferred.method, str(transferred.url)) == ("GET", SIGNED_URL)
    # The Hub is shown the token; the storage host it redirects to is not.
    assert asked.headers["authorization"] == f"Bearer {TOKEN}" and "authorization" not in transferred.headers
    assert asked.headers["user-agent"].split(";")[0] == _user_agent()

    assert _fetch_for_real(wire, tmp_path) == fetched
    assert len(wire.requests) == 2 and wire.downloads == [A_ZIP]


def test_through_the_real_client_a_small_file_is_fetched_from_the_hub_itself(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    fetched = _fetch_for_real(wire, tmp_path, NOTES)
    assert fetched == _where(tmp_path, wire.hub.entry(NOTES)) and fetched.read_bytes() == TABLE
    hub_host = http.URL(hub_constants.ENDPOINT).host
    assert [(request.method, request.url.host) for request in wire.requests] == [("HEAD", hub_host), ("GET", hub_host)]


def test_through_the_real_client_an_empty_token_sends_no_credentials(backup_on_the_wire, tmp_path):
    # Passed on as it is, an empty token would be sent as one, and refused.
    wire = backup_on_the_wire
    _fetch_for_real(wire, tmp_path, token="")
    sb.probe_backup_file(wire.hub.backup("alpha"), wire.hub.entry(A_ZIP), token="")
    assert len(wire.requests) == 3
    assert not any("authorization" in request.headers for request in wire.requests)


def test_through_the_real_client_a_silenced_fetch_draws_no_bar(backup_on_the_wire, tmp_path, capfd):
    wire = backup_on_the_wire
    capfd.readouterr()

    _fetch_for_real(wire, tmp_path / "silent")
    silent = capfd.readouterr().err
    # The control: a bar the client is handed and that was not told to keep quiet does draw, captured or not.
    huggingface_hub.hf_hub_download(
        REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=tmp_path / "drawn", token=TOKEN, tqdm_class=tqdm
    )
    drawn = capfd.readouterr().err

    assert "%|" in drawn
    assert "%|" not in silent


def test_through_the_real_client_a_bad_copy_is_replaced_by_the_pinned_file(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    target = _fetch_for_real(wire, tmp_path)
    _rot(target, bytes(len(ARCHIVE)))

    assert _fetch_for_real(wire, tmp_path) == target
    assert target.read_bytes() == ARCHIVE
    assert [request.method for request in wire.requests] == ["HEAD", "GET", "HEAD", "GET"]


def test_through_the_real_client_a_forced_fetch_transfers_again(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    target = _fetch_for_real(wire, tmp_path)
    assert _fetch_for_real(wire, tmp_path, force=True) == target and target.read_bytes() == ARCHIVE
    assert [request.method for request in wire.requests] == ["HEAD", "GET", "HEAD", "GET"]


@pytest.mark.parametrize(("failure", "raised", "cause", "said"), FINAL)
def test_through_the_real_client_a_final_answer_is_reported_after_one_call(
    backup_on_the_wire, tmp_path, monkeypatch, failure, raised, cause, said
):
    wire = backup_on_the_wire
    wire.failure = failure
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", failure is OFFLINE)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch_for_real(wire, tmp_path, attempts=3)

    assert type(failed.value.__cause__) is raised
    assert failed.value.cause == cause and not failed.value.remembered
    assert all(part in failed.value.reason for part in said), failed.value.reason
    # One call of the client, however many requests the client made of it, and nothing was transferred.
    assert wire.downloads == [A_ZIP]
    assert {request.method for request in wire.requests} <= {"HEAD"}
    assert not _where(tmp_path, wire.hub.entry(A_ZIP)).exists()


def test_through_the_real_client_an_outage_is_remembered_and_no_request_follows(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    backup = wire.hub.backup("alpha")
    wire.failure = NOT_GRANTED
    with pytest.raises(sb.BackupUnavailableError):
        _fetch_for_real(wire, tmp_path)
    asked = len(wire.requests)

    # Access is granted in the meantime, and nothing here can know it before the cool-down is over.
    wire.failure = None
    with pytest.raises(sb.BackupUnavailableError) as again:
        _fetch_for_real(wire, tmp_path, NOTES)
    probe = sb.probe_backup_file(backup, wire.hub.entry(A_ZIP), token=TOKEN)

    assert again.value.remembered and again.value.cause == sb.ACCESS
    assert probe.remembered and probe.cause == sb.ACCESS and not probe.ok
    assert asked == 1 and len(wire.requests) == 1 and wire.downloads == [A_ZIP]

    sb.forget_outages()
    assert _fetch_for_real(wire, tmp_path, NOTES).read_bytes() == TABLE
    assert sb.remembered_outage(backup, TOKEN) is None


def test_through_the_real_client_a_cut_transfer_is_retried(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    wire.failure = CUT
    sleeps = []

    def recover_after_the_first_attempt(seconds):
        sleeps.append(seconds)
        wire.failure = None

    fetched = _fetch_for_real(wire, tmp_path, sleep=recover_after_the_first_attempt)

    assert fetched.read_bytes() == ARCHIVE
    assert wire.downloads == [A_ZIP, A_ZIP] and len(sleeps) == 1


def test_through_the_real_client_wrong_bytes_are_refused_after_one_download_and_nothing_is_left(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    wire.hub.corrupt(A_ZIP, times=None)

    with pytest.raises(sb.BackupPinMismatchError):
        _fetch_for_real(wire, tmp_path, attempts=3)

    assert [request.method for request in wire.requests] == ["HEAD", "GET"] and wire.downloads == [A_ZIP]
    # Neither the file nor the record the client wrote of it: with the record left, the client would hand
    # the next call whatever is at the path without a question.
    assert _left_in(tmp_path) == []
    assert sb.remembered_outage(wire.hub.backup("alpha"), TOKEN) is None


def test_through_the_real_client_what_a_killed_run_left_is_removed_and_would_not_be_otherwise(backup_on_the_wire, tmp_path):
    wire = backup_on_the_wire
    entry = wire.hub.entry(A_ZIP)

    # The client by itself: it downloads beside the leftover, and the leftover is there for good.
    alone = tmp_path / "the-client-alone"
    kept = wire.hub.leave_killed_download(alone, A_ZIP)
    huggingface_hub.hf_hub_download(
        REPO_ID, A_ZIP, repo_type="dataset", revision=REVISION, local_dir=alone, token=TOKEN, tqdm_class=_quiet_bar()
    )
    assert kept.read_bytes() == ARCHIVE[: len(ARCHIVE) // 2] and (alone / A_ZIP).read_bytes() == ARCHIVE

    leftover = wire.hub.leave_killed_download(tmp_path / "data" / entry.sha256[:16], A_ZIP)
    fetched = _fetch_for_real(wire, tmp_path / "data")

    assert fetched.read_bytes() == ARCHIVE and not leftover.exists()
    assert [name for name in _left_in(tmp_path / "data") if name.endswith(".incomplete")] == []
    # Fetched whole: the half that was there is not what the client asked the rest of.
    assert [(request.method, request.headers.get("range")) for request in wire.requests[-2:]] == [("HEAD", None), ("GET", None)]


def test_through_the_real_client_a_failed_transfer_gives_no_signed_address_away(backup_on_the_wire, tmp_path, caplog):
    # The client's own check of what arrived names the file by the END of the address it came from, when the
    # storage host gives the file no name: forty characters of a signed query string.
    wire = backup_on_the_wire
    wire.hub.corrupt(A_ZIP, times=None, data=ARCHIVE[:100])
    caplog.set_level(logging.DEBUG, logger=sb.logger.name)

    with pytest.raises(sb.BackupUnavailableError) as failed:
        _fetch_for_real(wire, tmp_path, attempts=2, sleep=lambda seconds: None)

    said = _said(failed.value, caplog)
    assert "Consistency check failed" in failed.value.reason
    assert TOKEN not in said and not any(secret in said for secret in SIGNED_URL_SECRETS), said


def test_through_the_real_client_a_probe_asks_once_and_downloads_nothing(backup_on_the_wire):
    wire = backup_on_the_wire
    backup = wire.hub.backup("alpha")

    large = sb.probe_backup_file(backup, wire.hub.entry(A_ZIP), token=TOKEN)
    small = sb.probe_backup_file(backup, wire.hub.entry(NOTES), token=TOKEN)

    assert large.ok and "sha256 confirmed" in large.detail
    assert small.ok and "size confirmed" in small.detail
    assert [request.method for request in wire.requests] == ["HEAD", "HEAD"]
    assert wire.requests[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert wire.requests[0].headers["user-agent"].split(";")[0] == _user_agent()


def test_through_the_real_client_a_probe_of_a_file_named_without_an_etag_confirms_its_size(backup_on_the_wire):
    # The client then reports no ETag at all (None, not an empty one): the size is all the Hub confirmed, and
    # the verdict says so rather than stop the pre-flight.
    wire = backup_on_the_wire
    wire.etag_named = False

    probe = sb.probe_backup_file(wire.hub.backup("alpha"), wire.hub.entry(NOTES), token=TOKEN)

    assert probe.ok and probe.cause is None and probe.detail.endswith(", size confirmed by the Hub"), probe.detail
    [asked] = wire.requests
    assert asked.method == "HEAD"


@pytest.mark.parametrize(
    ("failure", "cause", "said", "worth_asking_again"),
    [case for case in PROBE_FAILURES if isinstance(case.values[0], HubFailure)],
)
def test_through_the_real_client_a_probe_reports_a_failing_hub(
    backup_on_the_wire, monkeypatch, backup_waits, failure, cause, said, worth_asking_again
):
    wire = backup_on_the_wire
    wire.failure = failure
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", failure is OFFLINE)

    probe = sb.probe_backup_file(wire.hub.backup("alpha"), wire.hub.entry(A_ZIP), token=TOKEN)

    assert probe.ok is False and probe.cause == cause and not probe.remembered
    assert all(part in probe.detail for part in said), probe.detail
    # The client does not ask this question twice by itself. The module does, once, and only when the
    # answer was of the kind that changes; offline mode sends no request at all.
    sent = 0 if failure is OFFLINE else 2 if worth_asking_again else 1
    assert [request.method for request in wire.requests] == ["HEAD"] * sent
    assert backup_waits == ([sb.PROBE_RETRY_WAIT] if worth_asking_again else [])


def test_through_the_real_client_one_hiccup_does_not_cost_a_probe_its_answer(backup_on_the_wire):
    wire = backup_on_the_wire
    wire.failure = SERVER_ERROR
    waits = []

    def recover(seconds):
        waits.append(seconds)
        wire.failure = None

    probe = sb.probe_backup_file(wire.hub.backup("alpha"), wire.hub.entry(A_ZIP), token=TOKEN, sleep=recover)

    assert probe.ok and waits == [sb.PROBE_RETRY_WAIT]
    assert [request.method for request in wire.requests] == ["HEAD", "HEAD"]
    assert sb.remembered_outage(wire.hub.backup("alpha"), TOKEN) is None


# --- (j) A client older than the one this was written against ---------------------------------

# The two names of the client's exceptions that a release of a year ago does not have.
RECENT_NAMES = ("EgressLimitError", "RemoteEntryNotFoundError")


def _module_against(monkeypatch, errors):
    """A copy of ``source_backup`` of its own, imported with ``errors`` where the client keeps its exceptions."""
    monkeypatch.setattr(huggingface_hub, "errors", errors)
    spec = importlib.util.spec_from_file_location("source_backup_against_another_client", sb.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def older(monkeypatch):
    """``(module, hub)``: the module imported against a client that lacks the recent names, and a FakeHub under it.

    The exceptions the hub raises are still the installed client's, so a test that needs
    what the OLDER client raised (the base class, a bare status) scripts that exception.
    """
    module = _module_against(
        monkeypatch,
        types.SimpleNamespace(**{name: value for name, value in vars(hub_errors).items() if name not in RECENT_NAMES}),
    )
    hub = _new_hub()
    monkeypatch.setattr(module, DOWNLOAD, hub.hf_hub_download)
    monkeypatch.setattr(module, METADATA, hub.get_hf_file_metadata)
    return module, hub


def _not_located(cause: BaseException) -> hub_errors.LocalEntryNotFoundError:
    """What a download raises when its question about the file met ``cause``."""
    error = hub_errors.LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub.")
    error.__cause__ = cause
    return error


def _answered(status: int, raised=hub_errors.HfHubHTTPError) -> hub_errors.HfHubHTTPError:
    """The client's error for an answer of that status: by default, as it is when the client has no class for it."""
    request = http.Request("HEAD", f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{A_ZIP}")
    return raised(f"{status} Client Error for url: {request.url}", response=http.Response(status, request=request))


def test_the_module_names_no_exception_that_an_older_client_lacks():
    # ``hub_errors.EgressLimitError`` in the module would be an ``AttributeError`` under such a client: at
    # import, or worse, in the middle of telling a refusal from an outage.
    named = {
        node.attr
        for node in ast.walk(ast.parse(Path(sb.__file__).read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "hub_errors"
    }
    assert named and not named & set(RECENT_NAMES)
    assert all(hasattr(hub_errors, name) for name in named)


def test_the_module_imports_and_works_under_a_client_that_lacks_the_recent_names(older, tmp_path):
    module, hub = older
    assert not any(hasattr(module.hub_errors, name) for name in RECENT_NAMES)

    fetched = module.fetch_backup_file(hub.backup("alpha"), hub.entry(A_ZIP), tmp_path, sleep=_no_sleep)

    assert fetched.read_bytes() == ARCHIVE
    assert module.probe_backup_file(hub.backup("alpha"), hub.entry(NOTES), sleep=_no_sleep).ok


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(lambda: MISSING, id="the-class-of-today"),
        pytest.param(lambda: hub_errors.EntryNotFoundError("404 Client Error. Entry Not Found"), id="the-class-it-used-to-be"),
        pytest.param(lambda: _answered(404, hub_errors.RevisionNotFoundError), id="no-such-revision"),
    ],
)
def test_under_an_older_client_a_missing_file_is_a_missing_file(older, tmp_path, missing):
    module, hub = older
    backup, entry = hub.backup("alpha"), hub.entry(A_ZIP)
    hub.fail(missing())

    with pytest.raises(module.BackupUnavailableError) as failed:
        module.fetch_backup_file(backup, entry, tmp_path, sleep=_no_sleep)
    probe = module.probe_backup_file(backup, entry, sleep=_no_sleep)

    assert failed.value.cause == module.FILE and "holds no «alpha/a.zip»" in failed.value.reason
    assert (probe.ok, probe.cause, probe.detail) == (False, module.FILE, failed.value.reason)
    assert len(hub.downloads) == 1 and len(hub.probes) == 1
    assert module.remembered_outage(backup) is None


@pytest.mark.parametrize("failure", [UNREACHABLE, TIMED_OUT, OFFLINE, SERVER_ERROR], ids=str)
def test_under_an_older_client_a_hub_that_could_not_be_asked_is_not_a_missing_file(older, tmp_path, failure):
    # What a download raises for it has always been a kind of "entry not found": read in the wrong order,
    # an outage of the whole Hub would be filed under one file, and never remembered.
    module, hub = older
    backup = hub.backup("alpha")
    hub.fail(failure)

    with pytest.raises(module.BackupUnavailableError) as failed:
        module.fetch_backup_file(backup, hub.entry(A_ZIP), tmp_path, sleep=_no_sleep)

    assert isinstance(failed.value.__cause__, hub_errors.EntryNotFoundError)
    assert failed.value.cause == module.UNREACHABLE and failed.value.whole_backup
    assert len(hub.downloads) == 1
    assert module.remembered_outage(backup) == (module.UNREACHABLE, failed.value.reason)


def test_under_an_older_client_a_used_up_allowance_is_told_by_its_status(older, tmp_path):
    # Without a class for it the client raises its plain HTTP error from a metadata request, and from a
    # download the "could not locate the file" it has for every answer it does not know.
    module, hub = older
    backup, entry = hub.backup("alpha"), hub.entry(A_ZIP)
    hub.fail(lambda: _answered(402), on=METADATA)
    hub.fail(lambda: _not_located(_answered(402)), on=DOWNLOAD)

    probe = module.probe_backup_file(backup, entry, token=TOKEN, sleep=_no_sleep)
    with pytest.raises(module.BackupUnavailableError) as failed:
        module.fetch_backup_file(backup, entry, tmp_path, token=OTHER_TOKEN, sleep=_no_sleep)

    assert (probe.ok, probe.cause) == (False, module.ACCESS) and "allowance" in probe.detail and "used up" in probe.detail
    assert failed.value.cause == module.ACCESS and failed.value.reason == probe.detail
    assert len(hub.probes) == 1 and len(hub.downloads) == 1
    assert (
        module.remembered_outage(backup, TOKEN)
        == module.remembered_outage(backup, OTHER_TOKEN)
        == (module.ACCESS, probe.detail)
    )


def test_the_installed_client_has_the_recent_names_and_they_are_what_the_module_takes_them_for():
    # The day one of them is renamed again, the lookups by name would go quiet instead of failing.
    assert issubclass(hub_errors.EgressLimitError, hub_errors.HfHubHTTPError)
    assert issubclass(hub_errors.RemoteEntryNotFoundError, hub_errors.EntryNotFoundError)
    assert issubclass(hub_errors.LocalEntryNotFoundError, hub_errors.EntryNotFoundError)
    assert not issubclass(hub_errors.LocalEntryNotFoundError, hub_errors.RemoteEntryNotFoundError)
