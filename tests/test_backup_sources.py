"""
(c) Inria

Network-free tests for ``planktonzilla.planktonzilla_dataset.backup_sources`` (the
``pz_backup_sources`` entry point).

They pin:

  (a) the config: it inherits the build's registry intact and targets
      project-oceania/raw-plankton-datasets, public, uploading by default;
  (b) what each kind of download target contributes, against fakes and against every
      real importer the registry composes;
  (c) that downloads are byte-exact and resumable, and that a short or mixed file is
      never kept;
  (d) the Tara Pacific vignettes: unmodified, named by vault path, in deterministic shards;
  (e) the Hub sync: nothing uploaded twice, stale files removed, no empty commit;
  (f) the manifest and the card: provenance, license and citation per source, and no
      local path in anything published.

All network and Hub access is faked. Beside them stand the tests of the network guard
of ``conftest.py``: the requests it lets go ahead are for this machine alone, a server
on 127.0.0.1 that a test starts itself or a port where nothing need answer.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import asyncio
import bz2
import contextlib
import datetime
import gzip
import hashlib
import io
import json
import logging
import lzma
import os
import re
import subprocess
import sys
import tarfile
import threading
import tomllib
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import aiohttp
import httpx2
import hydra
import pytest
import requests
from datasets.utils.file_utils import hash_url_to_filename
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_url
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import (
    GatedRepoError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_api import RepoFile, RepoFolder
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from planktonzilla.dataset_import import dataset_importer as di
from planktonzilla.dataset_import import ecotaxa_client, source_backup
from planktonzilla.dataset_import.dataset_importer import ProbeResult
from planktonzilla.dataset_import.tara_pacific_importer import manifest_paths
from planktonzilla.planktonzilla_dataset import backup_sources as bs
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.planktonzilla_dataset.frepj_tables import FREPJ_TABLE_MANIFEST

from .backup_doubles import GATED, MISSING

try:
    import httpx
except ImportError:  # Guarded by conftest.py where it is installed; nothing of this project needs it.
    httpx = None

CONTENT = bytes(range(256)) * 64  # 16 KiB that no compression or framing check mistakes for anything


# --- Helpers ------------------------------------------------------------------------------


def _compose(config_name, overrides=()):
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_backup_sources")
    return hydra.compose(config_name=config_name, overrides=list(overrides))


def _zip_bytes(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _tar_bytes(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _git_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _hf_error(cls, message="not found"):
    return cls(message, response=MagicMock())


class FakeResponse:
    """A streamed ``requests`` response; ``cut_after`` drops the connection after that many bytes."""

    def __init__(self, status=200, body=b"", headers=None, *, url=None, cut_after=None):
        self.status_code = status
        self.ok = status < 400
        self.headers = requests.structures.CaseInsensitiveDict(headers or {})
        self.url = url
        self._body = body
        self._cut_after = cut_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        body = self._body if self._cut_after is None else self._body[: self._cut_after]
        for start in range(0, len(body), 1000):
            yield body[start : start + 1000]
        if self._cut_after is not None:
            raise requests.ConnectionError("connection reset by peer")


class FakeSession:
    """Answers from ``script``: a list of responses (or exceptions) used in order, or a
    callable ``(method, url, headers) -> response``. Records every request."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def _answer(self, method, url, headers):
        headers = dict(headers or {})
        self.calls.append((method, url, headers))
        answer = self.script(method, url, headers) if callable(self.script) else self.script.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def get(self, url, **kwargs):
        return self._answer("GET", url, kwargs.get("headers"))

    def head(self, url, **kwargs):
        return self._answer("HEAD", url, kwargs.get("headers"))

    def close(self):
        pass


def range_server(content, *, name="archive.tar.gz", etag='"v1"', honour_range=True, cut_first_at=None):
    """A server holding ``content``: whole-body GETs, and 206 answers to an unconditional
    Range or one whose If-Range still matches. The first whole-body GET can be cut short."""
    pending_cut = {"at": cut_first_at}

    def respond(method, url, headers):
        whole = {"ETag": etag, "Content-Disposition": f'attachment; filename="{name}"', "Content-Length": str(len(content))}
        if method == "HEAD":
            return FakeResponse(200, b"", whole)
        if "Range" in headers and honour_range and headers.get("If-Range") in (None, etag):
            start = int(headers["Range"].removeprefix("bytes=").rstrip("-"))
            body = content[start:]
            ranged = {"ETag": etag, "Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}"}
            return FakeResponse(206, body, {**ranged, "Content-Length": str(len(body))})
        cut, pending_cut["at"] = pending_cut["at"], None
        return FakeResponse(200, content, whole, cut_after=cut)

    return respond


def _download(url, staging, session, **kwargs):
    kwargs.setdefault("sleep", lambda seconds: None)
    return bs.download_unmodified(
        url, staging, user_agent="test-agent/1.0", timeout=5, session=session, show_progress=False, **kwargs
    )


class FakeImporter(SimpleNamespace):
    """The attributes and methods of a DatasetImporter that a backup reads."""

    def __init__(self, tmp_path, *, targets=(), sidecars=(), sidecar_files=None, **attributes):
        defaults = {
            "raw_dir": tmp_path / "data" / "fake_raw_download",
            "data_dir": tmp_path / "data",
            "http_user_agent": "test-agent/1.0",
            "http_timeout": 5,
            "force_download": False,
            "show_progress": False,
            "manual_download_url": None,
            "source_url": "https://example.org/landing",
            "human_readable_name": "An example dataset",
            "license": "cc-by-4.0",
            "citation_apa": "Doe, J. (2020). An example dataset. Example Repository.",
            "citation_bibtex": "@misc{doe2020,\n  title = {An example dataset}\n}",
            "fairdata_api_base": "https://fairdata.example.org/api",
            "fairdata_poll_attempts": 1,
            "fairdata_poll_interval": 0,
        }
        super().__init__(**{**defaults, **attributes})
        self._targets = list(targets)
        self._sidecars = list(sidecars)
        self._sidecar_files = dict(sidecar_files or {})

    def download_targets(self):
        return [*self._targets, *self._sidecars]

    def sidecar_targets(self):
        return list(self._sidecars)

    def ensure_sidecars(self):
        return dict(self._sidecar_files)


class FakeTara(SimpleNamespace):
    """The attributes and methods of a TaraPacificDatasetImporter that a backup reads."""

    def __init__(self, tmp_path, rows, *, class_map, projects=(101,), **attributes):
        data = tmp_path / "data"
        defaults = {
            "SOURCE_NAME": "tara_pacific_test",
            "projects": tuple(projects),
            "manifests_dir": data / "tara_pacific_manifests",
            "imagefolder_dir": data / "tarapacifictest_imagefolder",
            "class_map": class_map,
            "http_user_agent": "test-agent/1.0",
            "ecotaxa_image_workers": 2,
            "ecotaxa_image_timeout": 5,
            "max_download_retries": 1,
            "show_progress": False,
            "ecotaxa_max_missing_images": 0,
        }
        super().__init__(**{**defaults, **attributes})
        self._rows = rows

    def ensure_sidecars(self):
        for path in manifest_paths(self.manifests_dir, self.projects):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("objid\tclassif_id\timg_file_name\n", encoding="utf-8")
        return {}

    def load_manifest(self):
        return list(self._rows)


def fake_vault(monkeypatch, served, failing=()):
    """Replace the vault fetch: write ``served[url]`` to each destination, fail ``failing``."""
    requested = []

    def download(jobs, *, session, user_agent, workers, timeout, retries, show_progress, desc):
        failures = []
        for url, destination in jobs:
            requested.append(url)
            if url in failing:
                failures.append(f"{url}: HTTP 404")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(served[url])
        return len(jobs) - len(failures), 0, failures

    monkeypatch.setattr(ecotaxa_client, "download_vault_images", download)
    return requested


LFS_SUFFIXES = (".zip", ".gz", ".tar")


class FakeApi:
    """The HfApi calls a backup makes, over an in-memory repo. Archives are listed as LFS
    files (with their sha256), everything else as plain git blobs, as on the Hub.

    The repo has a history: every commit keeps the files it held, so a read AT a commit
    answers with that commit's files, as the Hub does. ``files`` is the head; a test may
    also edit it by hand, which stands for a change nobody recorded in the manifest.
    """

    def __init__(self, tmp_path, *, exists=False, private=False, gated=False):
        self.tmp_path = tmp_path
        self.exists, self.private, self.gated = exists, private, gated
        self.files = {}
        self.commits = []
        self.created = []
        self.history = {}
        self.downloads = []
        self.listings = []

    @property
    def head(self):
        """The head commit's id: 40 hex characters that differ from their first one on, as a short id must."""
        return hashlib.sha1(f"commit {len(self.commits)}".encode(), usedforsecurity=False).hexdigest()

    def _at(self, revision):
        """The files at ``revision``; no revision is the branch, i.e. the head."""
        if revision is None or revision == self.head:
            return self.files
        if revision not in self.history:
            raise _hf_error(RevisionNotFoundError)
        return self.history[revision]

    def _not_found(self, path, revision):
        """The error the client raises for a path the repo does not hold, built by the client's own code."""
        return MISSING.error(hf_hub_url("project-oceania/raw-plankton-datasets", path, repo_type="dataset", revision=revision))

    def create_repo(self, repo_id, *, repo_type, private, exist_ok, token):
        assert repo_type == "dataset" and exist_ok
        self.created.append((repo_id, private))
        if not self.exists:
            self.exists, self.private = True, private

    def repo_info(self, repo_id, *, repo_type, token):
        if not self.exists:
            raise _hf_error(RepositoryNotFoundError)
        return SimpleNamespace(private=self.private, gated=self.gated, sha=self.head)

    def list_repo_tree(self, repo_id, path_in_repo=None, *, recursive=False, revision=None, repo_type=None, token=None):
        """Folders and files as the client returns them: ``RepoFolder`` and ``RepoFile`` objects."""
        self.listings.append((path_in_repo, recursive, revision))
        if not self.exists:
            raise _hf_error(RepositoryNotFoundError)
        files = self._at(revision)
        prefix = f"{path_in_repo}/" if path_in_repo else ""
        inside = [path for path in sorted(files) if path.startswith(prefix)]
        if path_in_repo and not inside:
            raise self._not_found(path_in_repo, revision)
        folders = sorted({path[: path.index("/", len(prefix))] for path in inside if "/" in path[len(prefix) :]})
        for folder in folders:
            yield RepoFolder(path=folder, oid=_git_sha1(folder.encode()))
        for path in inside:
            if not recursive and "/" in path[len(prefix) :]:
                continue
            data = files[path]
            if path.endswith(LFS_SUFFIXES):
                lfs = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data), "pointerSize": 134}
                yield RepoFile(path=path, size=len(data), oid=_git_sha1(b"pointer"), lfs=lfs)
            else:
                yield RepoFile(path=path, size=len(data), oid=_git_sha1(data))

    def create_commit(self, *, repo_id, repo_type, operations, commit_message, token):
        operations = list(operations)
        self.history[self.head] = dict(self.files)
        for operation in operations:
            if isinstance(operation, CommitOperationAdd):
                source = operation.path_or_fileobj
                self.files[operation.path_in_repo] = source if isinstance(source, bytes) else Path(source).read_bytes()
            else:
                del self.files[operation.path_in_repo]
        self.commits.append((commit_message, [(type(operation).__name__, operation.path_in_repo) for operation in operations]))
        return SimpleNamespace(oid=self.head)

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
        """A download AT a commit. ``revision`` has no default: a read of the branch is a mistake here."""
        self.downloads.append((filename, revision))
        assert re.fullmatch(r"[0-9a-f]{40}", revision), f"not a commit id: {revision!r}"
        files = self._at(revision)
        if filename not in files:
            raise self._not_found(filename, revision)
        path = self.tmp_path / "downloaded" / revision / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[filename])
        return str(path)


def recording_api():
    """An HfApi stand-in that answers nothing and records every call, for runs that must
    never reach the Hub: the test then asserts ``api.mock_calls == []``, which also
    catches a call that the per-source error handling swallowed."""
    return create_autospec(HfApi, instance=True)


def _backup_file(tmp_path, name, data, route="download"):
    path = tmp_path / "staged" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return bs.BackupFile(name, path, f"https://example.org/{name}", route, len(data), hashlib.sha256(data).hexdigest())


def _cfg(tmp_path, names, **overrides):
    """A backup config with the keys of configs/backup_sources.yaml (pinned below)."""
    values = {
        "datasets": [{"name": name, "import_name": name, "cleanup": False} for name in names],
        "sources": "all",
        "exclude": [],
        "data_dir": str(tmp_path / "data"),
        "refresh": "reuse",
        "import_overrides": [],
        "repo_id": "project-oceania/raw-plankton-datasets",
        "push_to_hub": False,
        "push_as_private": False,
        "hf_token": None,
        "staging_dir": str(tmp_path / "staging"),
        "delete_after_upload": False,
        "dry_run": False,
        "check_timeout": 5,
        "download_timeout": 5,
        "download_attempts": 1,
        "shard_max_bytes": 10**9,
        "commit_max_bytes": 10**9,
        "notes": {},
    }
    values.update(overrides)
    return OmegaConf.create(values)


def _with_importers(monkeypatch, importers):
    monkeypatch.setattr(
        bs.mk, "instantiate_selected", lambda selected, cfg: [(entry, importers[entry["name"]]) for entry in selected]
    )


# --- (a) The configuration ---------------------------------------------------------------


def test_config_targets_the_public_backup_repo_and_inherits_the_build_registry(tmp_path):
    cfg = _compose("backup_sources", [f"data_dir={tmp_path}"])
    assert cfg.repo_id == "project-oceania/raw-plankton-datasets"
    assert cfg.push_to_hub is True
    assert cfg.push_as_private is False
    assert cfg.sources == "all" and list(cfg.exclude) == []
    assert cfg.refresh == "reuse" and list(cfg.import_overrides) == []
    assert cfg.staging_dir == f"{tmp_path}/raw_backup"
    assert cfg.dry_run is False and cfg.delete_after_upload is False
    assert set(_cfg(tmp_path, []).keys()) <= set(cfg.keys())

    build = _compose("generate_planktonzilla", [f"data_dir={tmp_path}"])
    registry = OmegaConf.to_container(build.datasets, resolve=True)
    assert OmegaConf.to_container(cfg.datasets, resolve=True) == registry
    assert len(registry) == 21
    assert set(cfg.notes) <= {entry["name"] for entry in registry}


def test_the_entry_point_is_declared():
    scripts = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["pz_backup_sources"] == "planktonzilla.planktonzilla_dataset.backup_sources:main"


def test_the_cli_composes_backup_sources(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(bs, "backup_sources", lambda cfg: seen.setdefault("cfg", cfg))
    argv = ["pz_backup_sources", f"data_dir={tmp_path}", "dry_run=true", f"hydra.run.dir={tmp_path / 'hydra'}"]
    monkeypatch.setattr(sys, "argv", argv)
    GlobalHydra.instance().clear()
    bs.main()
    cfg = seen["cfg"]
    assert (cfg.task_name, cfg.repo_id, cfg.dry_run) == ("backup_sources", "project-oceania/raw-plankton-datasets", True)


REGISTRY = [
    {"name": "whoi", "import_name": "whoi-plankton", "cleanup": True},
    {"name": "zoolake", "import_name": "zoolake", "cleanup": False},
    {"name": "frepj", "import_name": "frepj", "cleanup": False},
]


def test_selection_keeps_registry_order_and_applies_exclude():
    cfg = OmegaConf.create({"datasets": REGISTRY, "sources": ["frepj", "whoi"], "exclude": []})
    assert [entry["name"] for entry in bs.select_backup_sources(cfg)] == ["whoi", "frepj"]
    cfg = OmegaConf.create({"datasets": REGISTRY, "sources": "all", "exclude": ["zoolake"]})
    assert [entry["name"] for entry in bs.select_backup_sources(cfg)] == ["whoi", "frepj"]


def test_selection_rejects_unknown_names():
    with pytest.raises(ValueError, match="exclude: nope"):
        bs.select_backup_sources(OmegaConf.create({"datasets": REGISTRY, "sources": "all", "exclude": ["nope"]}))
    with pytest.raises(ValueError, match="import_name"):
        bs.select_backup_sources(OmegaConf.create({"datasets": REGISTRY, "sources": ["whoi-plankton"], "exclude": []}))


@pytest.mark.parametrize("route", ["backup", "backup_only", "anything-else"])
def test_a_run_asked_for_another_route_than_the_publishers_is_refused_up_front(tmp_path, monkeypatch, route):
    monkeypatch.setattr(bs.mk, "instantiate_selected", lambda selected, cfg: pytest.fail("no importer may be built"))
    api = recording_api()
    with pytest.raises(ValueError, match=rf"raw_files_from='{route}' cannot be honoured.*never copied from itself"):
        bs.backup_sources(_cfg(tmp_path, ["zoolake"], raw_files_from=route, push_to_hub=True), api=api)
    assert api.mock_calls == [] and not (tmp_path / "staging").exists()


def test_the_tools_config_has_no_importer_node_of_its_own(tmp_path):
    # What the refusal below rests on: a `dataset_import` node on this command is always one somebody typed.
    assert "dataset_import" not in _compose("backup_sources", [f"data_dir={tmp_path}"])


# Made up for the test, in the shape of a Hub token: nobody's.
MADE_UP_TOKEN = "hf_madeUpForThisTestAndNobodys0123"


@pytest.mark.parametrize("key, typed", [("raw_files_from", "origin"), ("hf_token", MADE_UP_TOKEN)], ids=["a route", "a token"])
def test_an_importer_setting_typed_on_the_tools_own_line_is_refused_before_anything_is_built(tmp_path, monkeypatch, key, typed):
    # `dataset_import.raw_files_from=origin` is refused by Hydra, which suggests the `+`. With it the line
    # composes into a node the tool never reads: each importer is composed from its own source's block, and
    # the setting would be dropped without a word.
    cfg = _compose("backup_sources", [f"data_dir={tmp_path}", f"+dataset_import.{key}={typed}"])
    assert list(cfg.dataset_import) == [key] and cfg.push_to_hub is True
    monkeypatch.setattr(bs.mk, "instantiate_selected", lambda *args: pytest.fail("no importer may be built"))
    api = recording_api()

    with pytest.raises(ValueError) as refusal:
        bs.backup_sources(cfg, api=api)

    assert str(refusal.value) == (
        f"The configuration of this run holds a `dataset_import` node (dataset_import.{key}), which pz_backup_sources "
        "does not read: it composes every source's importer from that source's own overrides, so a setting typed as "
        "+dataset_import.<key>=<value> on its command line changes nothing. There is no route to choose: the importers "
        "always take their raw files from the publishers (raw_files_from=origin), whatever the configuration says. Any "
        "other setting of the importers goes, spelled dataset_import.<key>=<value>, inside import_overrides=[...] (for "
        "every source) or inside the extra_overrides of a registry entry (for that source). The account the run reads "
        "and writes the Hub with is its hf_token: HF_TOKEN unless the command line sets it, else the login "
        "`hf auth login` saved."
    )
    assert MADE_UP_TOKEN not in str(refusal.value), "a setting is named by its key: its value may be a token"
    assert api.mock_calls == [] and not (tmp_path / "raw_backup").exists()


@pytest.mark.parametrize("route", [None, "origin"])
def test_a_run_that_names_the_publishers_or_nothing_goes_ahead(tmp_path, monkeypatch, route):
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a.jpg": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    outcomes = bs.backup_sources(_cfg(tmp_path, ["zoolake"], raw_files_from=route), api=recording_api())
    assert outcomes["zoolake"].startswith("staged: 1 file(s)")


def test_the_tool_builds_its_importers_on_the_publisher_route_whatever_the_run_says(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(bs.mk, "instantiate_selected", lambda selected, cfg: seen.append((list(selected), cfg)) or "built")

    # A hand-built config without the key, and one that asks for the backup: the same answer.
    for given in ({}, {"raw_files_from": "backup_only"}):
        cfg = _cfg(tmp_path, ["zoolake"], import_overrides=["dataset_import.raw_files_from=backup"], **given)
        before = OmegaConf.to_container(cfg)
        assert bs.origin_importers(list(cfg.datasets), cfg) == "built"
        selected, forced = seen.pop()
        assert [entry["name"] for entry in selected] == ["zoolake"]
        assert forced.raw_files_from == "origin"
        # The caller's config is not the one that was changed.
        assert forced is not cfg and OmegaConf.to_container(cfg) == before


def test_the_publisher_route_wins_over_every_override_of_a_composed_run(tmp_path, monkeypatch):
    # The real thing end to end: a composed (struct) config, a user override that asks
    # for the backup, real importers. The run-level setting is the last override of each
    # block, which is the one Hydra keeps.
    blocks = []
    compose = mk.hydra.compose

    def recording_compose(*args, **kwargs):
        blocks.append(list(kwargs["overrides"]))
        return compose(*args, **kwargs)

    cfg = _compose(
        "backup_sources",
        [f"data_dir={tmp_path}", "sources=[whoi,zoolake]", 'import_overrides=["dataset_import.raw_files_from=backup_only"]'],
    )
    monkeypatch.setattr(mk.hydra, "compose", recording_compose)
    importers = bs.origin_importers(bs.select_backup_sources(cfg), cfg)

    assert [entry["name"] for entry, _ in importers] == ["whoi", "zoolake"]
    for block in blocks:
        assert block[-2:] == ["dataset_import.raw_files_from=backup_only", "dataset_import.raw_files_from=origin"]
    for entry, importer in importers:
        assert importer.raw_files_from == "origin" and importer.backup is None, entry["name"]
        assert all(kind != "backup" for kind, _ in importer.download_targets()), entry["name"]
        bs.refuse_backup_route(entry["name"], importer)  # what the tool builds never trips its own guard
    assert cfg.get("raw_files_from") is None and list(cfg.import_overrides) == ["dataset_import.raw_files_from=backup_only"]


def test_every_registry_source_has_something_to_back_up(tmp_path):
    # From the publishers: what there is to back up is what THEY serve, and an importer
    # left on its default route would name the copies already in the backup instead. The
    # tool's own helper is what selects that route, so the registry is built through it.
    cfg = _compose("backup_sources", [f"data_dir={tmp_path}"])
    importers = dict((entry["name"], importer) for entry, importer in bs.origin_importers(bs.select_backup_sources(cfg), cfg))
    assert len(importers) == 21
    targets = {name: bs.backup_targets(importer) for name, importer in importers.items()}
    for name, found in targets.items():
        assert found, name
        assert {kind for kind, _ in found} <= {"url", "file", "fairdata", "bundled"}, (name, found)

    # The one bundled file is lensless's; the bundled sidecars (FREPJ's crosswalk, the
    # Tara Pacific class map) are planktonzilla's own files and never part of a backup.
    assert [kind for name, found in targets.items() for kind, _ in found if kind == "bundled"] == ["bundled"]
    [(kind, location)] = targets["lensless"]
    lensless = Path(root) / "planktonzilla" / "dataset_import" / "public_data" / "lensless_dataset.zip"
    assert kind == "bundled" and Path(location).resolve() == lensless.resolve()
    assert bs._repository_url(location) == (
        "https://github.com/Inria-Chile/planktonzilla/blob/main/planktonzilla/dataset_import/public_data/lensless_dataset.zip"
    )

    assert targets["sykezooscan2024"] == [("fairdata", "6fa42787-9772-41a5-a6fc-0dde489ed908")]
    assert len(targets["whoi"]) == 9
    assert ("url", di.GlobalUVP5NetDatasetImporter.OBJECTS_URL) in targets["global_uvp5"]
    assert {entry["url"] for entry in FREPJ_TABLE_MANIFEST} <= {location for kind, location in targets["frepj"]}
    for name in ("tara_pacific_bongo", "tara_pacific_decknet", "tara_pacific_hsn", "tara_pacific_manta"):
        assert targets[name] == [("url", ecotaxa_client.project_url(project)) for project in importers[name].projects]


# --- (b) File names, staging and the build's cache -------------------------------------


@pytest.mark.parametrize(
    "header, expected",
    [
        ('attachment; filename="PlanktonSet.tar.gz"', "PlanktonSet.tar.gz"),
        ("attachment; filename*=UTF-8''na%C3%AFve%20set.zip; filename=\"naive.zip\"", "naïve set.zip"),
        ('attachment; filename="../../etc/passwd"', "passwd"),
        ('attachment; filename=".hidden.zip"', "hidden.zip"),
        ("attachment; filename=plain.zip", "plain.zip"),
        ("inline", None),
        (None, None),
    ],
)
def test_filename_from_disposition(header, expected):
    assert bs.filename_from_disposition(header) == expected


@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "https://darchive.mblwhoilibrary.org/bitstreams/5bf89ef0-0155-5ac2-923b-f2a8578c963a/download",
            "5bf89ef0-0155-5ac2-923b-f2a8578c963a",
        ),
        ("https://example.org/data/archive%20v2.zip?token=abc", "archive v2.zip"),
        ("https://example.org/", None),
        (None, None),
    ],
)
def test_name_from_url(url, expected):
    assert bs.name_from_url(url) == expected


def test_a_name_with_an_extension_wins():
    response = SimpleNamespace(
        headers={"Content-Disposition": 'attachment; filename="data"'}, url="https://cdn.example.org/x/a.zip"
    )
    assert bs.name_for_response(response, "https://example.org/get/download") == "a.zip"
    nameless = SimpleNamespace(headers={}, url=None)
    assert bs.name_for_response(nameless, "https://example.org/") == bs._url_key("https://example.org/")


def test_sniff_suffix_names_archives_saved_without_one(tmp_path):
    samples = {
        ".zip": _zip_bytes({"a.txt": b"x"}),
        ".gz": gzip.compress(b"x"),
        ".tar": _tar_bytes({"a.txt": b"x"}),
        ".bz2": bz2.compress(b"x"),
        ".xz": lzma.compress(b"x"),
        "": b"plain text",
    }
    for index, (suffix, data) in enumerate(samples.items()):
        path = tmp_path / f"blob{index}"
        path.write_bytes(data)
        assert bs.sniff_suffix(path) == suffix
        assert bs.with_sniffed_suffix("download", path) == f"download{suffix}"
        assert bs.with_sniffed_suffix("named.bin", path) == "named.bin"


def test_completeness_problem_spots_cut_archives(tmp_path):
    samples = {
        "a.tar.gz": gzip.compress(os.urandom(4000)),
        "a.zip": _zip_bytes({"a.txt": os.urandom(3000)}),
        "a.tar": _tar_bytes({"a.txt": b"y" * 3000}),
    }
    for name, data in samples.items():
        whole = tmp_path / f"whole-{name}"
        whole.write_bytes(data)
        assert bs.completeness_problem(whole, name) is None, name
        cut = tmp_path / f"cut-{name}"
        cut.write_bytes(data[:1536])
        assert bs.completeness_problem(cut, name), name
    other = tmp_path / "notes.txt"
    other.write_bytes(b"abc")
    assert bs.completeness_problem(other, "notes.txt") is None


def test_stage_file_links_and_follows_a_replaced_source(tmp_path):
    source = tmp_path / "raw" / "archive.zip"
    source.parent.mkdir()
    source.write_bytes(b"v1")
    staging = tmp_path / "staging"
    staged = bs.stage_file(source, staging)
    assert staged == staging / "archive.zip" and os.path.samefile(staged, source)
    assert bs.stage_file(source, staging) == staged

    replacement = tmp_path / "raw" / "new"
    replacement.write_bytes(b"version two")
    os.replace(replacement, source)
    staged = bs.stage_file(source, staging)
    assert staged.read_bytes() == b"version two" and os.path.samefile(staged, source)


def test_stage_file_copies_when_it_cannot_link(tmp_path, monkeypatch):
    source = tmp_path / "a.bin"
    source.write_bytes(b"data")

    def refuse(*args):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr(bs.os, "link", refuse)
    staged = bs.stage_file(source, tmp_path / "staging")
    assert staged.read_bytes() == b"data" and not os.path.samefile(staged, source)
    assert not list((tmp_path / "staging").glob(".*.part"))
    with pytest.raises(FileNotFoundError):
        bs.stage_file(tmp_path / "missing.bin", tmp_path / "staging")


def test_find_local_copy_reads_the_build_cache_with_or_without_an_etag(tmp_path):
    url = "https://example.org/a.zip"
    raw = tmp_path / "raw"
    raw.mkdir()
    blob = raw / hash_url_to_filename(url, etag='"abc"')
    blob.write_bytes(b"cached")
    (raw / f"{hash_url_to_filename(url)}.incomplete").write_bytes(b"partial")
    (raw / f"{blob.name}.json").write_text("{}")
    (raw / f"{blob.name}.lock").write_text("")
    (raw / hash_url_to_filename("https://example.org/other.zip")).write_bytes(b"other")
    assert bs.find_local_copy(url, tmp_path / "staging", [tmp_path / "absent", raw]) == (blob, None)

    newer = raw / hash_url_to_filename(url)
    newer.write_bytes(b"newer")
    later = blob.stat().st_mtime_ns + 10**9
    os.utime(newer, ns=(later, later))
    assert bs.find_local_copy(url, tmp_path / "staging", [raw]) == (newer, None)
    assert bs.find_local_copy("https://example.org/nowhere.zip", tmp_path / "staging", [raw]) == (None, None)


def test_hash_cache_reads_a_file_once(tmp_path, monkeypatch):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    cache = bs.HashCache(tmp_path / "cache.json")
    assert cache.sha256(path) == hashlib.sha256(b"abc").hexdigest()
    cache.save()
    monkeypatch.setattr(bs, "file_sha256", lambda path: pytest.fail("the digest is cached"))
    assert bs.HashCache(tmp_path / "cache.json").sha256(path) == hashlib.sha256(b"abc").hexdigest()


# --- (c) Downloads -------------------------------------------------------------------------


def test_a_download_keeps_the_served_bytes_under_the_served_name(tmp_path):
    url = "https://example.org/get?id=1"
    session = FakeSession(range_server(CONTENT, name="PlanktonSet.tar.gz"))
    path, name = _download(url, tmp_path, session)
    assert (name, path, path.read_bytes() == CONTENT) == ("PlanktonSet.tar.gz", tmp_path / name, True)
    _, _, headers = session.calls[0]
    assert headers["Accept-Encoding"] == "identity" and headers["User-Agent"] == "test-agent/1.0"
    assert "Range" not in headers
    assert not list(tmp_path.glob(".*.part")) and not (tmp_path / f".{bs._url_key(url)}.json").exists()
    assert json.loads((tmp_path / ".downloads.json").read_text()) == {url: name}


def test_an_interrupted_download_resumes_with_a_conditional_range(tmp_path):
    session = FakeSession(range_server(CONTENT, cut_first_at=5000))
    sleeps = []
    path, _ = _download("https://example.org/a.tar.gz", tmp_path, session, sleep=sleeps.append)
    assert path.read_bytes() == CONTENT
    assert len(session.calls) == 2
    assert (session.calls[1][2]["Range"], session.calls[1][2]["If-Range"]) == ("bytes=5000-", '"v1"')
    assert sleeps == [10]


def test_a_server_that_ignores_range_restarts_the_file(tmp_path):
    session = FakeSession(range_server(CONTENT, cut_first_at=5000, honour_range=False))
    path, _ = _download("https://example.org/a.tar.gz", tmp_path, session)
    assert path.read_bytes() == CONTENT
    assert session.calls[1][2]["Range"] == "bytes=5000-"


def test_a_file_changed_between_attempts_is_taken_whole_from_its_new_version(tmp_path):
    new = CONTENT[::-1]
    session = FakeSession(
        [
            FakeResponse(200, CONTENT, {"Content-Length": str(len(CONTENT)), "ETag": '"v1"'}, cut_after=4000),
            FakeResponse(200, new, {"Content-Length": str(len(new)), "ETag": '"v2"'}),
        ]
    )
    path, _ = _download("https://example.org/a.bin", tmp_path, session)
    assert path.read_bytes() == new
    assert session.calls[1][2]["If-Range"] == '"v1"'


def test_a_weak_etag_is_not_used_to_resume(tmp_path):
    modified = "Sat, 12 Dec 2026 10:00:00 GMT"
    session = FakeSession(
        [
            FakeResponse(
                200, CONTENT, {"Content-Length": str(len(CONTENT)), "ETag": 'W/"w"', "Last-Modified": modified}, cut_after=3000
            ),
            FakeResponse(206, CONTENT[3000:], {"Content-Range": f"bytes 3000-{len(CONTENT) - 1}/{len(CONTENT)}"}),
        ]
    )
    path, _ = _download("https://example.org/a.bin", tmp_path, session)
    assert path.read_bytes() == CONTENT and session.calls[1][2]["If-Range"] == modified


def test_http_416_discards_the_partial_copy(tmp_path):
    session = FakeSession(
        [
            FakeResponse(200, CONTENT, {"Content-Length": str(len(CONTENT))}, cut_after=4000),
            FakeResponse(416),
            FakeResponse(200, CONTENT, {"Content-Length": str(len(CONTENT))}),
        ]
    )
    path, _ = _download("https://example.org/a.bin", tmp_path, session)
    assert path.read_bytes() == CONTENT
    assert "Range" in session.calls[1][2] and "Range" not in session.calls[2][2]


def test_a_range_answered_from_another_offset_restarts(tmp_path):
    # Asked for the bytes from 4000, the server sends 12,384 bytes from offset 100: appended,
    # they would make a file of exactly the declared size with the wrong bytes in it.
    misplaced = CONTENT[100 : 100 + len(CONTENT) - 4000]
    session = FakeSession(
        [
            FakeResponse(200, CONTENT, {"Content-Length": str(len(CONTENT))}, cut_after=4000),
            FakeResponse(206, misplaced, {"Content-Range": f"bytes 100-{100 + len(misplaced) - 1}/{len(CONTENT)}"}),
            FakeResponse(200, CONTENT, {"Content-Length": str(len(CONTENT))}),
        ]
    )
    path, _ = _download("https://example.org/a.bin", tmp_path, session)
    assert path.read_bytes() == CONTENT
    assert "Range" not in session.calls[2][2]


def test_a_body_shorter_than_declared_is_never_kept(tmp_path):
    session = FakeSession(lambda method, url, headers: FakeResponse(200, CONTENT[:100], {"Content-Length": str(len(CONTENT))}))
    sleeps = []
    with pytest.raises(RuntimeError, match=r"after 3 attempts.*stopped at 100 of 16384 bytes"):
        _download("https://example.org/a.bin", tmp_path, session, attempts=3, sleep=sleeps.append)
    assert sleeps == [10, 20]
    assert [path.name for path in tmp_path.iterdir() if not path.name.startswith(".")] == []


def test_without_a_declared_size_a_cut_archive_is_fetched_again(tmp_path):
    data = gzip.compress(os.urandom(20000))
    disposition = {"Content-Disposition": 'attachment; filename="t.tar.gz"'}
    session = FakeSession([FakeResponse(200, data[: len(data) // 2], disposition), FakeResponse(200, data, disposition)])
    path, name = _download("https://example.org/t", tmp_path, session)
    assert name == "t.tar.gz" and path.read_bytes() == data


def test_a_compressed_transfer_is_judged_by_its_content_not_its_length(tmp_path):
    data = _zip_bytes({"a.txt": b"hello" * 100})
    headers = {"Content-Encoding": "gzip", "Content-Length": "10", "Content-Disposition": 'attachment; filename="a.zip"'}
    path, _ = _download("https://example.org/a.zip", tmp_path, FakeSession([FakeResponse(200, data, headers)]))
    assert path.read_bytes() == data


def test_two_urls_with_one_name_keep_both_files(tmp_path):
    first, second = "https://one.example.org/data.zip", "https://two.example.org/data.zip"
    one, two = _zip_bytes({"a": b"1"}), _zip_bytes({"b": b"2"})
    session = FakeSession(
        [FakeResponse(200, one, {"Content-Length": str(len(one))}), FakeResponse(200, two, {"Content-Length": str(len(two))})]
    )
    assert _download(first, tmp_path, session)[1] == "data.zip"
    assert _download(second, tmp_path, session)[1] == f"{bs._url_key(second)[:8]}-data.zip"
    assert (tmp_path / "data.zip").read_bytes() == one


def test_an_endpoint_url_gets_the_archive_extension(tmp_path):
    url = "https://darchive.mblwhoilibrary.org/bitstreams/5bf89ef0-0155-5ac2-923b-f2a8578c963a/download"
    data = _zip_bytes({"a": b"1"})
    _, name = _download(url, tmp_path, FakeSession([FakeResponse(200, data, {"Content-Length": str(len(data))})]))
    assert name == "5bf89ef0-0155-5ac2-923b-f2a8578c963a.zip"


def test_obtain_url_links_the_builds_download_and_asks_the_server_its_name(tmp_path):
    url = "https://example.org/get/download"
    raw = tmp_path / "raw"
    raw.mkdir()
    blob = raw / hash_url_to_filename(url, etag='"e"')
    blob.write_bytes(CONTENT)
    session = FakeSession([FakeResponse(200, b"", {"Content-Disposition": 'attachment; filename="Zoo.zip"'})])
    got = bs.obtain_url(
        url, tmp_path / "staging", user_agent=None, timeout=5, cache_dirs=[raw], session=session, show_progress=False
    )
    assert (got.name, got.route, got.origin) == ("Zoo.zip", "download", url)
    assert os.path.samefile(got.local_path, blob)
    assert [method for method, _, _ in session.calls] == ["HEAD"]

    # The next run needs neither the server nor the cache.
    again = bs.obtain_url(url, tmp_path / "staging", user_agent=None, timeout=5, session=FakeSession([]), show_progress=False)
    assert (again.name, again.local_path) == ("Zoo.zip", got.local_path)


def test_obtain_url_names_a_cached_download_from_its_url_when_the_server_is_silent(tmp_path):
    url = "https://example.org/files/table.csv"
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / hash_url_to_filename(url)).write_bytes(b"a,b\n")
    session = FakeSession([requests.ConnectionError("no route to host")])
    got = bs.obtain_url(
        url, tmp_path / "staging", user_agent=None, timeout=5, cache_dirs=[raw], session=session, show_progress=False
    )
    assert got.name == "table.csv" and got.local_path.read_bytes() == b"a,b\n"


def test_obtain_url_downloads_again_when_forced(tmp_path):
    url = "https://example.org/a.zip"
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / hash_url_to_filename(url)).write_bytes(b"old")
    data = _zip_bytes({"new": b"1"})
    session = FakeSession([FakeResponse(200, data, {"Content-Length": str(len(data))})])
    got = bs.obtain_url(
        url,
        tmp_path / "staging",
        user_agent=None,
        timeout=5,
        cache_dirs=[raw],
        force=True,
        session=session,
        show_progress=False,
    )
    assert got.local_path.read_bytes() == data


# --- (b) What each kind of target contributes --------------------------------------------


def test_a_hand_downloaded_archive_is_linked_and_attributed_to_its_download_page(tmp_path):
    manual = tmp_path / "manual_downloads" / "0127422.2.3.tar.gz"
    manual.parent.mkdir()
    manual.write_bytes(b"made by hand")
    importer = FakeImporter(tmp_path, targets=[("file", str(manual))], manual_download_url="ftp://ftp.example.org/0127422/")
    files = bs.collect_source({"name": "planktonset1.0"}, importer, tmp_path / "staging" / "planktonset1.0", timeout=5)
    assert [(f.name, f.route, f.origin) for f in files] == [("0127422.2.3.tar.gz", "manual", "ftp://ftp.example.org/0127422/")]
    assert os.path.samefile(files[0].local_path, manual)


def test_mirrors_are_not_copied(tmp_path):
    data = _zip_bytes({"a": b"1"})
    session = FakeSession([FakeResponse(200, data, {"Content-Length": str(len(data))})])
    mirror = "https://huggingface.co/datasets/someone/copy/resolve/abc/a.tar.gz"
    importer = FakeImporter(tmp_path, targets=[("mirror", mirror), ("url", "https://publisher.example.org/a.zip")])
    files = bs.collect_source({"name": "x"}, importer, tmp_path / "staging" / "x", timeout=5, session=session)
    assert [f.name for f in files] == ["a.zip"]
    assert [url for _, url, _ in session.calls] == ["https://publisher.example.org/a.zip"]
    assert bs.backup_targets(importer) == [("url", "https://publisher.example.org/a.zip")]


def test_a_bundled_file_is_attributed_to_the_repository_never_to_a_local_path(tmp_path, monkeypatch):
    monkeypatch.setattr(bs, "root", tmp_path / "repo")
    bundled = tmp_path / "repo" / "planktonzilla" / "dataset_import" / "public_data" / "lensless_dataset.zip"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"zip")
    importer = FakeImporter(tmp_path, targets=[("bundled", str(bundled))])
    [backup] = bs.collect_source({"name": "lensless"}, importer, tmp_path / "staging" / "lensless", timeout=5)
    assert backup.route == "bundled"
    assert backup.origin == (
        "https://github.com/Inria-Chile/planktonzilla/blob/main/planktonzilla/dataset_import/public_data/lensless_dataset.zip"
    )
    elsewhere = tmp_path / "elsewhere.zip"
    elsewhere.write_bytes(b"x")
    assert bs._repository_url(elsewhere) == "https://github.com/Inria-Chile/planktonzilla (elsewhere.zip)"


def test_a_fairdata_package_on_disk_is_reused_without_asking_fairdata(tmp_path, monkeypatch):
    importer = FakeImporter(tmp_path, targets=[("fairdata", "6fa42787")])
    importer.raw_dir.mkdir(parents=True)
    (importer.raw_dir / "6fa42787.zip").write_bytes(b"package")
    monkeypatch.setattr(bs, "resolve_fairdata_download_url", lambda *a, **k: pytest.fail("must not ask Fairdata"))
    [backup] = bs.collect_source({"name": "sykezooscan2024"}, importer, tmp_path / "staging" / "s", timeout=5)
    assert (backup.name, backup.route, backup.origin) == ("6fa42787.zip", "fairdata", "https://example.org/landing")


def test_a_fairdata_package_is_resolved_and_fetched_as_the_importer_does(tmp_path, monkeypatch):
    calls = []

    def resolve(pid, **kwargs):
        calls.append((pid, kwargs["user_agent"], kwargs["source_url"], kwargs["api_base"]))
        return "https://download.example.org/once?token=t"

    importer = FakeImporter(tmp_path, targets=[("fairdata", "6fa42787")])

    def fetch(url):
        importer.raw_dir.mkdir(parents=True, exist_ok=True)
        target = importer.raw_dir / "6fa42787.zip"
        target.write_bytes(b"fresh package")
        return target

    importer._fetch_single_use = fetch
    monkeypatch.setattr(bs, "resolve_fairdata_download_url", resolve)
    [backup] = bs.collect_source({"name": "sykezooscan2024"}, importer, tmp_path / "staging" / "s", timeout=5)
    assert backup.local_path.read_bytes() == b"fresh package"
    assert calls == [("6fa42787", "test-agent/1.0", "https://example.org/landing", "https://fairdata.example.org/api")]


def test_fetched_sidecars_are_kept_and_bundled_ones_are_not(tmp_path):
    tables = tmp_path / "data" / "frepj_tables"
    tables.mkdir(parents=True)
    (tables / "Table_S1.csv").write_text("a,b\n")
    (tables / "Table_S3.csv").write_text("c,d\n")
    crosswalk = tmp_path / "crosswalk.csv"
    crosswalk.write_text("x\n")
    manifest = [
        {"name": "Table_S1.csv", "url": "https://figshare.example.org/files/1", "md5": "0"},
        {"name": "Table_S3.csv", "url": "https://figshare.example.org/files/3", "md5": "0"},
    ]
    archive = tmp_path / "frepj.zip"
    archive.write_bytes(b"zip")
    importer = FakeImporter(
        tmp_path,
        targets=[("file", str(archive))],
        sidecars=[*(("url", entry["url"]) for entry in manifest), ("bundled", str(crosswalk))],
        sidecar_files={
            "Table_S1.csv": tables / "Table_S1.csv",
            "Table_S3.csv": tables / "Table_S3.csv",
            "crosswalk": crosswalk,
        },
        SIDECAR_MANIFEST=manifest,
    )
    files = bs.collect_source({"name": "frepj"}, importer, tmp_path / "staging" / "frepj", timeout=5)
    assert [(f.name, f.route, f.origin) for f in files] == [
        ("frepj.zip", "manual", "https://example.org/landing"),
        ("Table_S1.csv", "sidecar", "https://figshare.example.org/files/1"),
        ("Table_S3.csv", "sidecar", "https://figshare.example.org/files/3"),
    ]
    assert bs.backup_targets(importer) == [("file", str(archive)), *(("url", entry["url"]) for entry in manifest)]


def test_two_files_with_one_name_are_refused(tmp_path):
    first, second = tmp_path / "a" / "same.zip", tmp_path / "b" / "same.zip"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"one")
    second.write_bytes(b"second file")
    importer = FakeImporter(tmp_path, targets=[("file", str(first)), ("bundled", str(second))])
    with pytest.raises(RuntimeError, match=r"same\.zip"):
        bs.collect_source({"name": "x"}, importer, tmp_path / "staging" / "x", timeout=5)


def test_an_unknown_target_kind_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="weird"):
        bs.collect_source({"name": "x"}, FakeImporter(tmp_path, targets=[("weird", "x")]), tmp_path / "s", timeout=5)


def _pinned_backup():
    entry = source_backup.BackupEntry(
        path="zoolake/data.zip", size=3, sha256="a" * 64, origin="https://example.org/data.zip", route="download"
    )
    return source_backup.SourceBackup(repo_id="o/r", revision="1" * 40, source="zoolake", entries=(entry,))


def _importers_that_read_the_backup(tmp_path):
    backup = _pinned_backup()
    copy_in_backup = ("backup", backup.url(backup.entries[0]))
    return {
        "a backup in use": FakeImporter(tmp_path, targets=[("url", "https://example.org/data.zip")], backup=backup),
        "a backup target": FakeImporter(tmp_path, targets=[copy_in_backup]),
        "a backup sidecar": FakeImporter(
            tmp_path, targets=[("url", "https://example.org/data.zip")], sidecars=[copy_in_backup]
        ),
        # An importer whose download_targets() does not list its sidecars, as one that overrides it without
        # super() does (Lensless; the Fairdata base on its PID branch): only sidecar_targets() gives it away.
        "a backup sidecar only": FakeImporter(
            tmp_path,
            targets=[("url", "https://example.org/data.zip")],
            sidecars=[copy_in_backup],
            download_targets=lambda: [("url", "https://example.org/data.zip")],
        ),
    }


# What gives each importer away, in the words of the refusal.
_READS_THE_BACKUP_BY = {
    "a backup in use": f"it reads {_pinned_backup().description}",
    "a backup target": "download_targets() lists 1 file(s) of the backup",
    "a backup sidecar": "sidecar_targets() lists 1 file(s) of the backup",
    "a backup sidecar only": "sidecar_targets() lists 1 file(s) of the backup",
}


@pytest.mark.parametrize("case", ["a backup in use", "a backup target", "a backup sidecar", "a backup sidecar only"])
def test_a_source_whose_importer_reads_the_backup_is_refused_not_staged_without_those_files(tmp_path, monkeypatch, case):
    importer = _importers_that_read_the_backup(tmp_path)[case]
    monkeypatch.setattr(bs, "obtain_url", lambda *a, **k: pytest.fail("nothing may be fetched for a refused source"))
    monkeypatch.setattr(bs, "probe_url", lambda *a, **k: pytest.fail("nothing may be probed for a refused source"))

    with pytest.raises(
        RuntimeError, match=r"«zoolake».*takes its files from the Hub backup.*never copied from itself"
    ) as refused:
        bs.collect_source({"name": "zoolake"}, importer, tmp_path / "staging" / "zoolake", timeout=5)
    assert _READS_THE_BACKUP_BY[case] in str(refused.value)
    assert not (tmp_path / "staging").exists()

    # The dry run's probe refuses it the same way, and so the dry run as a whole.
    cfg = _cfg(tmp_path, ["zoolake"], dry_run=True)
    with pytest.raises(RuntimeError, match=r"«zoolake».*takes its files from the Hub backup"):
        bs._probe_source({"name": "zoolake"}, importer, cfg)
    _with_importers(monkeypatch, {"zoolake": importer})
    with pytest.raises(RuntimeError, match=r"«zoolake».*takes its files from the Hub backup"):
        bs.backup_sources(cfg, api=FakeApi(tmp_path))


def test_a_refused_source_is_reported_as_failed_and_keeps_what_the_hub_holds_for_it(tmp_path, monkeypatch):
    # Dropping the backup target instead of refusing the source would stage it without
    # that file, and the sync would then delete the file from the Hub.
    good = tmp_path / "manual" / "w.zip"
    good.parent.mkdir()
    good.write_bytes(_zip_bytes({"a": b"1"}))
    importers = {
        "whoi": FakeImporter(tmp_path, targets=[("file", str(good))]),
        "zoolake": _importers_that_read_the_backup(tmp_path)["a backup target"],
    }
    _with_importers(monkeypatch, importers)
    api = FakeApi(tmp_path, exists=True)
    api.files["zoolake/data.zip"] = b"what an earlier run uploaded"
    with pytest.raises(RuntimeError, match=r"(?s)1 source\(s\) could not be backed up.*zoolake: RuntimeError"):
        bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], push_to_hub=True), api=api)
    assert api.files["zoolake/data.zip"] == b"what an earlier run uploaded" and "whoi/w.zip" in api.files


def test_the_guard_passes_importers_that_know_nothing_of_a_backup(tmp_path):
    # The stand-ins the rest of this file is built on, and a mock, whose every attribute
    # exists and is truthy: none of them is an importer with a backup in use.
    bs.refuse_backup_route("x", FakeImporter(tmp_path, targets=[("url", "https://example.org/a.zip")]))
    bs.refuse_backup_route("x", FakeTara(tmp_path, [], class_map={}))
    bs.refuse_backup_route("x", SimpleNamespace(backup=None))
    bs.refuse_backup_route("x", SimpleNamespace(backup=MagicMock()))


# --- (d) Tara Pacific -------------------------------------------------------------------------


def test_tara_vignettes_are_kept_unmodified_under_their_vault_paths(tmp_path, monkeypatch):
    rows = [
        {"objid": 1, "classif_id": 10, "img_file_name": "0001/1.jpg"},  # imported: the build holds it
        {"objid": 2, "classif_id": 99, "img_file_name": "0001/2.png"},  # taxon not imported: from the vault
        {"objid": 3, "classif_id": 10, "img_file_name": "0002/3.jpg"},  # imported, not on disk: from the vault
        {"objid": 4, "classif_id": 10, "img_file_name": ""},  # no image
    ]
    importer = FakeTara(tmp_path, rows, class_map={10: "Copepoda"})
    built = importer.imagefolder_dir / "Copepoda" / "1.jpg"
    built.parent.mkdir(parents=True)
    built.write_bytes(b"vignette one")
    served = {
        ecotaxa_client.vault_url("0001/2.png"): b"vignette two",
        ecotaxa_client.vault_url("0002/3.jpg"): b"vignette three",
    }
    requested = fake_vault(monkeypatch, served)
    staging = tmp_path / "staging" / "tara"

    files = bs.collect_ecotaxa_source(importer, staging, shard_max_bytes=10**9)
    assert sorted(requested) == sorted(served)
    [manifest] = [f for f in files if f.route == "ecotaxa-manifest"]
    assert (manifest.name, manifest.origin) == ("ecotaxa_project_101.tsv", f"{ecotaxa_client.API_BASE}/object_set/101/query")
    [shard] = [f for f in files if f.route == "ecotaxa-vault"]
    assert (shard.name, shard.origin) == ("vignettes-00000-of-00001.tar", ecotaxa_client.VAULT_BASE)
    with tarfile.open(shard.local_path) as tar:
        members = tar.getmembers()
        assert {member.name: tar.extractfile(member).read() for member in members} == {
            "0001/1.jpg": b"vignette one",
            "0001/2.png": b"vignette two",
            "0002/3.jpg": b"vignette three",
        }
        assert all((member.mtime, member.uid, member.gid, member.mode) == (0, 0, 0, 0o644) for member in members)

    # A second run fetches nothing and leaves the shard as it is.
    requested.clear()
    before = shard.local_path.stat().st_mtime_ns
    again = bs.collect_ecotaxa_source(importer, staging, shard_max_bytes=10**9)
    assert requested == [] and again[-1].local_path.stat().st_mtime_ns == before


def test_redownload_takes_every_vignette_from_the_vault_and_none_from_the_imagefolder(tmp_path, monkeypatch):
    rows = [
        {"objid": 1, "classif_id": 10, "img_file_name": "0001/1.jpg"},  # the build holds it
        {"objid": 2, "classif_id": 99, "img_file_name": "0001/2.png"},  # taxon not imported
    ]
    importer = FakeTara(tmp_path, rows, class_map={10: "Copepoda"})
    built = importer.imagefolder_dir / "Copepoda" / "1.jpg"
    built.parent.mkdir(parents=True)
    # What a build on the default route leaves there: the backup's copy, not EcoTaxa's.
    built.write_bytes(b"vignette one, as the backup has it")
    # Beside the manifests it was laid out from, which come back the same here: the imagefolder stays (see below).
    importer.ensure_sidecars()
    served = {
        ecotaxa_client.vault_url("0001/1.jpg"): b"vignette one, as EcoTaxa serves it",
        ecotaxa_client.vault_url("0001/2.png"): b"vignette two",
    }
    requested = fake_vault(monkeypatch, served)

    files = bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9, redownload=True)
    assert sorted(requested) == sorted(served)
    [shard] = [f for f in files if f.route == "ecotaxa-vault"]
    with tarfile.open(shard.local_path) as tar:
        assert tar.extractfile("0001/1.jpg").read() == b"vignette one, as EcoTaxa serves it"

    # Interrupted and run again, it resumes: what this command already fetched from the vault stays.
    requested.clear()
    bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9, redownload=True)
    assert requested == []

    # Without it the imagefolder's copy is the one taken, as before.
    other = tmp_path / "other-staging"
    bs.collect_ecotaxa_source(importer, other, shard_max_bytes=10**9)
    assert requested == [ecotaxa_client.vault_url("0001/2.png")]


MANIFEST_HEADER = "objid\tclassif_id\timg_file_name\n"


@pytest.mark.parametrize(
    "on_disk, served, vignette, redownload, replaced",
    [
        (["a", "b"], ["a", "b"], True, True, None),
        (["a", "b"], ["a", "B"], True, True, "102"),
        (["a", None], ["a", "b"], True, True, "102"),
        (["a", "b"], ["A", "B"], True, True, "101, 102"),
        (["a", "b"], ["A", RuntimeError("EcoTaxa does not answer")], True, True, "101"),
        (["a", "b"], ["A", "b"], False, True, None),
        (["a", "b"], ["A", "b"], True, False, None),
    ],
    ids=[
        "the same manifests",
        "another manifest for one project",
        "a manifest that was not on disk",
        "another manifest for both",
        "the paging stopped after one was replaced",
        "no vignette in the imagefolder",
        "not asked to download again",
    ],
)
def test_redownload_removes_the_builds_imagefolder_exactly_when_a_manifest_it_was_laid_out_from_was_replaced(
    tmp_path, monkeypatch, caplog, on_disk, served, vignette, redownload, replaced
):
    """The manifests are the build's own, beside its imagefolder: one replaced under the other is the next build's labels."""
    caplog.set_level(logging.INFO, logger=bs.__name__)
    rows = [{"objid": 1, "classif_id": 99, "img_file_name": "0001/1.jpg"}]
    importer = FakeTara(tmp_path, rows, class_map={10: "Copepoda"}, projects=(101, 102))
    paths = manifest_paths(importer.manifests_dir, importer.projects)
    importer.manifests_dir.mkdir(parents=True)
    for path, rows_on_disk in zip(paths, on_disk):
        if rows_on_disk is not None:
            path.write_text(MANIFEST_HEADER + rows_on_disk, encoding="utf-8")
    # A class directory alone is what a build interrupted before its first vignette leaves: nothing was laid out yet.
    built = importer.imagefolder_dir / "Copepoda"
    built.mkdir(parents=True)
    if vignette:
        (built / "7.jpg").write_bytes(b"a vignette the build placed")

    def page_again():
        # What the importer does under refresh=redownload: every manifest is written anew, in project order.
        for path, answer in zip(paths, served):
            if isinstance(answer, Exception):
                raise answer
            path.write_text(MANIFEST_HEADER + answer, encoding="utf-8")
        return {}

    importer.ensure_sidecars = page_again
    fake_vault(monkeypatch, {ecotaxa_client.vault_url("0001/1.jpg"): b"vignette one"})
    stopped = any(isinstance(answer, Exception) for answer in served)

    if stopped:
        with pytest.raises(RuntimeError, match="EcoTaxa does not answer"):
            bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9, redownload=redownload)
    else:
        bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9, redownload=redownload)

    warnings = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    if replaced is None:
        assert built.is_dir() and (built / "7.jpg").exists() == vignette
        assert warnings == []
    else:
        assert not importer.imagefolder_dir.exists()
        assert warnings == [
            f"«tara_pacific_test»: refresh=redownload paged the manifest(s) of EcoTaxa project(s) {replaced} again, and "
            f"what EcoTaxa serves now is not what this run found in «{importer.manifests_dir}». The imagefolder "
            f"«{importer.imagefolder_dir}» was laid out from what was there, so it was removed: the next build would "
            "have reused it, with its objects under the class directories of a manifest that is gone. That build now "
            "lays the imagefolder out again, from the manifests on disk."
        ]


def test_an_imagefolder_that_cannot_be_removed_fails_the_source_and_says_to_remove_it_by_hand(tmp_path, monkeypatch):
    # Run again, the command would find the new manifest on disk and nothing to tell it the imagefolder is older.
    importer = FakeTara(tmp_path, [], class_map={10: "Copepoda"})
    built = importer.imagefolder_dir / "Copepoda" / "7.jpg"
    built.parent.mkdir(parents=True)
    built.write_bytes(b"a vignette the build placed")

    def refuse(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(bs.shutil, "rmtree", refuse)

    with pytest.raises(RuntimeError) as failure:
        bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9, redownload=True)

    assert str(failure.value) == (
        f"refresh=redownload replaced the manifest(s) of EcoTaxa project(s) 101 in «{importer.manifests_dir}», and the "
        f"imagefolder «{importer.imagefolder_dir}», laid out from what was there before, could not be removed "
        f"(PermissionError: [Errno 13] Permission denied: '{importer.imagefolder_dir}'). Remove it by hand before the "
        "next build, which would otherwise reuse it."
    )
    assert built.exists()


@pytest.mark.parametrize(
    ("attributes", "expected"), [({}, False), ({"force_download": False}, False), ({"force_download": True}, True)]
)
def test_collect_source_passes_refresh_redownload_on_to_the_vignettes(tmp_path, monkeypatch, attributes, expected):
    # `refresh=redownload` reaches an importer as force_download; a stand-in may have no such attribute.
    seen = {}

    def collect(importer, staging, *, shard_max_bytes, redownload=False):
        seen.update(redownload=redownload, shard_max_bytes=shard_max_bytes)
        return []

    monkeypatch.setattr(bs, "TaraPacificDatasetImporter", FakeTara)
    monkeypatch.setattr(bs, "collect_ecotaxa_source", collect)
    importer = FakeTara(tmp_path, [], class_map={}, **attributes)
    assert bs.collect_source({"name": "tara"}, importer, tmp_path / "s", timeout=5, shard_max_bytes=123) == []
    assert seen == {"redownload": expected, "shard_max_bytes": 123}


def test_shards_are_deterministic_and_follow_their_content(tmp_path):
    members = {}
    for index in range(5):
        path = tmp_path / "src" / f"{index}.jpg"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(bytes([index]) * (700 + index))
        members[f"dir/{index}.jpg"] = path
    one = bs.pack_shards(members, tmp_path / "one", prefix="vignettes", max_bytes=3100)
    assert [path.name for path in one] == [f"vignettes-{index:05d}-of-00003.tar" for index in range(3)]
    two = bs.pack_shards(members, tmp_path / "two", prefix="vignettes", max_bytes=3100)
    assert [path.read_bytes() for path in one] == [path.read_bytes() for path in two]

    os.utime(members["dir/0.jpg"], ns=(10**18, 10**18))  # touched, same bytes: rebuilt identically
    assert [path.read_bytes() for path in bs.pack_shards(members, tmp_path / "one", prefix="vignettes", max_bytes=3100)] == [
        path.read_bytes() for path in two
    ]

    del members["dir/3.jpg"], members["dir/4.jpg"]
    fewer = bs.pack_shards(members, tmp_path / "one", prefix="vignettes", max_bytes=3100)
    assert sorted(path.name for path in (tmp_path / "one").glob("vignettes-*.tar")) == [path.name for path in fewer]
    assert len(fewer) == 2


@pytest.mark.parametrize("unsafe", ["../escape.jpg", "/abs/1.jpg", "a/../../b.jpg", "a\\b.jpg", "a/\x00.jpg", ""])
def test_unsafe_vault_paths_are_refused(unsafe):
    with pytest.raises(ValueError):
        bs.safe_member_name(unsafe)


def test_safe_vault_paths_are_kept():
    assert bs.safe_member_name("0001/12345.jpg") == "0001/12345.jpg"


def test_the_packer_and_the_reader_share_one_definition_of_a_member_name():
    # The Tara Pacific importer finds a vignette in a shard under the name this gives its
    # manifest row; two definitions could drift apart, one cannot.
    assert bs.safe_member_name is source_backup.shard_member_name


def test_missing_vignettes_beyond_the_tolerance_fail_the_source(tmp_path, monkeypatch):
    rows = [
        {"objid": 1, "classif_id": 99, "img_file_name": "0001/1.jpg"},
        {"objid": 2, "classif_id": 99, "img_file_name": "0001/2.jpg"},
    ]
    importer = FakeTara(tmp_path, rows, class_map={})
    present, missing = (ecotaxa_client.vault_url(row["img_file_name"]) for row in rows)
    fake_vault(monkeypatch, {present: b"one"}, failing={missing})
    with pytest.raises(RuntimeError, match="1 vignette"):
        bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9)
    importer.ecotaxa_max_missing_images = 1
    files = bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9)
    (shard,) = (item for item in files if item.route == "ecotaxa-vault")
    with tarfile.open(shard.local_path) as tar:
        assert tar.getnames() == ["0001/1.jpg"]
    # The backup says what it lacks: the vignette the vault did not serve is listed.
    (listing,) = (item for item in files if item.route == "ecotaxa-missing")
    assert listing.name == bs.MISSING_VIGNETTES_NAME
    assert listing.local_path.read_text() == "0001/2.jpg\n"
    record = {"files": [{"route": item.route, "origin": item.origin} for item in files]}
    assert f"those it did not are listed in {bs.MISSING_VIGNETTES_NAME}" in bs.provenance_text(record)
    # Once the vault serves it, the listing goes.
    fake_vault(monkeypatch, {present: b"one", missing: b"two"})
    files = bs.collect_ecotaxa_source(importer, tmp_path / "staging", shard_max_bytes=10**9)
    (shard,) = (item for item in files if item.route == "ecotaxa-vault")
    with tarfile.open(shard.local_path) as tar:
        assert tar.getnames() == ["0001/1.jpg", "0001/2.jpg"]
    assert not any(item.route == "ecotaxa-missing" for item in files)
    assert not (tmp_path / "staging" / bs.MISSING_VIGNETTES_NAME).exists()
    record = {"files": [{"route": item.route, "origin": item.origin} for item in files]}
    assert "every vignette, as the EcoTaxa vault serves it" in bs.provenance_text(record)


# --- (e) The Hub ----------------------------------------------------------------------------


def test_git_blob_sha1_matches_git():
    import tempfile

    with tempfile.NamedTemporaryFile() as handle:
        assert bs.git_blob_sha1(Path(handle.name)) == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_same_on_hub_compares_content(tmp_path):
    backup = _backup_file(tmp_path, "a.zip", b"payload")
    sha256 = hashlib.sha256(b"payload").hexdigest()
    assert bs.same_on_hub(backup, SimpleNamespace(size=7, lfs={"sha256": sha256}, blob_id="x"))
    assert bs.same_on_hub(backup, SimpleNamespace(size=7, lfs=SimpleNamespace(sha256=sha256), blob_id="x"))
    assert not bs.same_on_hub(backup, SimpleNamespace(size=7, lfs={"sha256": "0" * 64}, blob_id="x"))
    assert not bs.same_on_hub(backup, SimpleNamespace(size=8, lfs={"sha256": sha256}, blob_id="x"))
    assert bs.same_on_hub(backup, SimpleNamespace(size=7, lfs=None, blob_id=_git_sha1(b"payload")))
    assert not bs.same_on_hub(backup, SimpleNamespace(size=7, lfs=None, blob_id=_git_sha1(b"Payload")))
    assert not bs.same_on_hub(backup, None)


def test_sync_uploads_once_then_only_what_changed(tmp_path):
    api = FakeApi(tmp_path, exists=True)
    files = [_backup_file(tmp_path, "a.zip", b"A" * 10), _backup_file(tmp_path, "notes.csv", b"x,y\n")]
    assert len(bs.sync_source(api, "o/r", "zoolake", files, token=None, commit_max_bytes=10**9)) == 1
    assert set(api.files) == {"zoolake/a.zip", "zoolake/notes.csv"}
    assert bs.sync_source(api, "o/r", "zoolake", files, token=None, commit_max_bytes=10**9) == []
    assert len(api.commits) == 1
    changed = [_backup_file(tmp_path, "a.zip", b"B" * 10), files[1]]
    bs.sync_source(api, "o/r", "zoolake", changed, token=None, commit_max_bytes=10**9)
    assert api.commits[-1][1] == [("CommitOperationAdd", "zoolake/a.zip")]


def test_sync_batches_a_large_source_and_removes_stale_files_last(tmp_path):
    api = FakeApi(tmp_path, exists=True)
    api.files = {"whoi/old.zip": b"old", "zoolake/keep.zip": b"another source"}
    files = [_backup_file(tmp_path, f"{index}.zip", bytes([index]) * 60) for index in range(3)]
    assert len(bs.sync_source(api, "o/r", "whoi", files, token=None, commit_max_bytes=100)) == 3
    assert [operations for _, operations in api.commits] == [
        [("CommitOperationAdd", "whoi/0.zip")],
        [("CommitOperationAdd", "whoi/1.zip")],
        [("CommitOperationAdd", "whoi/2.zip"), ("CommitOperationDelete", "whoi/old.zip")],
    ]
    assert "part 3 of 3" in api.commits[-1][0] and "zoolake/keep.zip" in api.files

    api.files["whoi/stale.csv"] = b"s"
    bs.sync_source(api, "o/r", "whoi", files, token=None, commit_max_bytes=100)
    assert api.commits[-1][1] == [("CommitOperationDelete", "whoi/stale.csv")]


def test_root_files_are_committed_only_when_they_change(tmp_path):
    api = FakeApi(tmp_path, exists=True)
    contents = {"README.md": b"card", "manifest.json": b"{}"}
    assert bs.sync_root_files(api, "o/r", contents, token=None) is not None
    assert bs.sync_root_files(api, "o/r", contents, token=None) is None
    bs.sync_root_files(api, "o/r", {**contents, "README.md": b"card v2"}, token=None)
    assert api.commits[-1][1] == [("CommitOperationAdd", "README.md")]


def test_ensure_repo_creates_a_public_repo_and_reports_what_it_will_not_change(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger=bs.__name__)
    api = FakeApi(tmp_path)
    bs.ensure_repo(api, "project-oceania/raw-plankton-datasets", private=False, token=None)
    assert api.created == [("project-oceania/raw-plankton-datasets", False)] and api.private is False
    assert not caplog.records

    existing = FakeApi(tmp_path, exists=True, private=True, gated="auto")
    bs.ensure_repo(existing, "o/r", private=False, token=None)
    assert existing.private is True
    assert "is private, not public" in caplog.text and "gated" in caplog.text


def test_a_renamed_repo_is_never_created_again_under_its_old_name(tmp_path):
    class Renamed(FakeApi):
        def repo_info(self, repo_id, *, repo_type, token):
            return SimpleNamespace(private=False, gated="manual", sha=self.head, id="new-owner/raw")

    api = Renamed(tmp_path, exists=True)
    with pytest.raises(ValueError, match="repo_id=new-owner/raw"):
        bs.ensure_repo(api, "old-owner/raw", private=False, token=None)
    assert api.created == []


def test_a_repo_that_refuses_access_is_never_created(tmp_path):
    class Refusing(FakeApi):
        def repo_info(self, repo_id, *, repo_type, token):
            raise _hf_error(GatedRepoError)

    api = Refusing(tmp_path, exists=True)
    with pytest.raises(GatedRepoError):
        bs.ensure_repo(api, "o/r", private=False, token=None)
    assert api.created == []


def test_a_gated_repo_is_reported_as_serving_the_builds_it_admits(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger=bs.__name__)
    bs.ensure_repo(FakeApi(tmp_path, exists=True, gated="manual"), "o/r", private=False, token=None)
    [record] = caplog.records
    message = record.getMessage()
    assert record.levelno == logging.WARNING and message.startswith("o/r is gated (manual)")
    assert "raw_files_from" in message and "granted access" in message
    assert message.endswith("any other build falls back to the publishers, or stops under raw_files_from=backup_only.")
    # A gated repo is not called useless to a build: builds read it, authenticated.
    assert "archive mirror" not in message and "anonymously" not in message


def test_the_remote_manifest_is_empty_until_written(tmp_path):
    assert bs.read_remote_manifest(FakeApi(tmp_path), "o/r", token=None) == {}
    api = FakeApi(tmp_path, exists=True)
    api.files["manifest.json"] = b'{"sources": {"zoolake": {}}}'
    assert bs.read_remote_manifest(api, "o/r", token=None) == {"sources": {"zoolake": {}}}


def test_the_remote_manifest_is_read_at_the_head_commit_not_at_the_branch(tmp_path):
    api = FakeApi(tmp_path, exists=True)
    api.create_commit(
        repo_id="o/r",
        repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=b'{"sources": {"whoi": {}}}')],
        commit_message="first",
        token=None,
    )
    assert bs.read_remote_manifest(api, "o/r", token=None) == {"sources": {"whoi": {}}}
    # One request, for the commit `repo_info` reported: a full commit id, never a branch
    # name, which the client would answer from its cache when the Hub does not answer.
    [(filename, revision)] = api.downloads
    assert filename == "manifest.json" and revision == api.head and re.fullmatch(r"[0-9a-f]{40}", revision)


def test_a_repo_without_a_manifest_is_told_from_a_manifest_that_could_not_be_asked_for(tmp_path):
    # The Hub's own "no such file": the client raises RemoteEntryNotFoundError, and there is nothing to merge into.
    empty = FakeApi(tmp_path, exists=True)
    with pytest.raises(RemoteEntryNotFoundError):
        empty.hf_hub_download("o/r", "manifest.json", repo_type="dataset", revision=empty.head, token=None)
    assert bs.read_remote_manifest(empty, "o/r", token=None) == {}

    # Nobody answering is not that answer, though the client's error for it is an
    # EntryNotFoundError too: taken for an empty manifest, it would make the run upload
    # a manifest that holds its own sources only.
    class Unreachable(FakeApi):
        def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
            raise LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub.")

    with pytest.raises(LocalEntryNotFoundError):
        bs.read_remote_manifest(Unreachable(tmp_path, exists=True), "o/r", token=None)

    # Neither is a refusal, nor a Hub that fails to say which commit is the head.
    class Refusing(FakeApi):
        def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
            raise GATED.error(hf_hub_url(repo_id, filename, repo_type="dataset", revision=revision))

    with pytest.raises(GatedRepoError):
        bs.read_remote_manifest(Refusing(tmp_path, exists=True), "o/r", token=None)

    class HeadUnknown(FakeApi):
        def repo_info(self, repo_id, *, repo_type, token):
            raise requests.ConnectionError("no route to host")

    with pytest.raises(requests.ConnectionError):
        bs.read_remote_manifest(HeadUnknown(tmp_path, exists=True), "o/r", token=None)

    # A gated repo turns the very first question away with an error that IS a
    # RepositoryNotFoundError to the client: it is not the repo that does not exist yet.
    class Shut(FakeApi):
        def repo_info(self, repo_id, *, repo_type, token):
            raise GATED.error(f"https://huggingface.co/api/datasets/{repo_id}", "GET")

    assert issubclass(GatedRepoError, RepositoryNotFoundError)
    with pytest.raises(GatedRepoError):
        bs.read_remote_manifest(Shut(tmp_path, exists=True), "o/r", token=None)


def test_a_run_that_cannot_read_the_manifest_stops_before_it_replaces_it(tmp_path, monkeypatch):
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})

    class Unreachable(FakeApi):
        def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
            raise LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub.")

    api = Unreachable(tmp_path, exists=True)
    api.files["manifest.json"] = b'{"sources": {"whoi": {"files": []}}}'
    with pytest.raises(LocalEntryNotFoundError):
        bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], sources=["zoolake"], push_to_hub=True), api=api)
    assert api.commits == [] and api.files == {"manifest.json": b'{"sources": {"whoi": {"files": []}}}'}


@pytest.mark.parametrize(
    "held, problem",
    [
        (b'{"sources": {"whoi": {"files": [', "it is not valid JSON (Expecting value: line 1 column 33 (char 32))"),
        (b"[]", "it is valid JSON but not an object"),
        (
            b"\xff\xfe{\x00}\x00",
            "it is not valid JSON ('utf-8' codec can't decode byte 0xff in position 0: invalid start byte)",
        ),
        # A hand edit: merged into, a list ends the run in a traceback, and null is read as no source at all.
        (b'{"sources": [{"whoi": {"files": []}}]}', 'its "sources" is not a JSON object of one record per source'),
        (b'{"sources": null}', 'its "sources" is not a JSON object of one record per source'),
    ],
    ids=["cut short", "not an object", "not UTF-8", "sources a list", "sources null"],
)
def test_a_manifest_that_is_there_and_cannot_be_parsed_stops_the_run_before_it_replaces_it(
    tmp_path, monkeypatch, held, problem
):
    # Taken for "no manifest yet", it would be merged into as an empty one: the run over zoolake would
    # upload a manifest and a card that hold zoolake alone, and whoi's record would be gone.
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    api = FakeApi(tmp_path, exists=True)
    api.files["manifest.json"] = held

    with pytest.raises(RuntimeError) as failure:
        bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], sources=["zoolake"], push_to_hub=True), api=api)

    read_from = tmp_path / "downloaded" / api.head / "manifest.json"
    assert str(failure.value) == (
        f"The manifest of project-oceania/raw-plankton-datasets at commit {api.head} cannot be used: {problem}. "
        f""
        f"It was read from {read_from}. A run merges its sources into that manifest"
        f" and uploads the result, so with this one the card "
        "and the manifest would lose every other source: nothing was uploaded. Restore manifest.json on the Hub from "
        "the repo's history, or delete that local copy if it alone is damaged, and run again."
    )
    assert api.commits == [] and api.files == {"manifest.json": held}


def test_a_manifest_copy_that_cannot_be_opened_is_not_an_empty_manifest(tmp_path):
    class Unreadable(FakeApi):
        def hf_hub_download(self, repo_id, filename, *, repo_type, revision, token):
            # What the client hands back from its cache without asking the Hub: a path, whatever became of the file.
            return str(self.tmp_path / "cache" / "gone" / filename)

    api = Unreadable(tmp_path, exists=True)
    api.files["manifest.json"] = b'{"sources": {"whoi": {"files": []}}}'
    with pytest.raises(FileNotFoundError):
        bs.read_remote_manifest(api, "o/r", token=None)


# --- (f) Manifest and card ----------------------------------------------------------------


def _record(name, files, **extra):
    return {
        "title": f"{name} title",
        "landing_page": f"https://example.org/{name}",
        "license": "cc-by-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "citation_apa": f"Doe, J. (2020). {name}.",
        "citation_bibtex": "@misc{x,\n  title = {X}\n}",
        "retrieved": "2026-12-13",
        "note": None,
        "files": files,
        **extra,
    }


def _files(*routes_and_origins):
    return [
        {"path": f"s/{index}", "size": 1, "sha256": "0" * 64, "origin": origin, "route": route}
        for index, (route, origin) in enumerate(routes_and_origins)
    ]


def test_source_record_takes_the_projects_license_and_holds_no_local_path(tmp_path):
    importer = FakeImporter(tmp_path, license="other", citation_apa="Sosik, H. M.   (2015).\n   WHOI-Plankton.")
    files = [_backup_file(tmp_path, "a.zip", b"a")]
    record = bs.source_record({"name": "whoi"}, importer, files, retrieved="2026-12-13", note="check the terms")
    assert (record["license"], record["license_url"]) == (
        constants.DATASET_LICENSES["whoi"]["license"],
        constants.DATASET_LICENSES["whoi"]["license_url"],
    )
    assert record["citation_apa"] == "Sosik, H. M. (2015). WHOI-Plankton."
    assert record["files"] == [
        {
            "path": "whoi/a.zip",
            "size": 1,
            "sha256": hashlib.sha256(b"a").hexdigest(),
            "origin": "https://example.org/a.zip",
            "route": "download",
        }
    ]
    assert str(tmp_path) not in json.dumps(record)


def test_merge_manifest_replaces_this_runs_sources_and_keeps_the_others():
    existing = {"updated": "2026-12-01", "sources": {"zoolake": _record("zoolake", []), "whoi": _record("whoi", [])}}
    whoi = _record("whoi", _files(("download", "https://example.org/a.zip")))
    merged = bs.merge_manifest(existing, {"whoi": whoi}, repo_id="o/r", updated="2026-12-13", order=["whoi", "zoolake"])
    assert list(merged["sources"]) == ["whoi", "zoolake"]
    assert merged["sources"] == {"whoi": whoi, "zoolake": existing["sources"]["zoolake"]}
    assert (merged["updated"], merged["repo_id"], merged["format"]) == ("2026-12-13", "o/r", bs.MANIFEST_FORMAT)
    # Nothing new: the same manifest, so nothing to commit.
    assert bs.merge_manifest(merged, {"whoi": whoi}, repo_id="o/r", updated="2026-12-20", order=["whoi", "zoolake"]) == merged


def test_provenance_names_each_route():
    text = bs.provenance_text(
        {
            "files": _files(
                ("download", "https://a.example.org/1.zip"),
                ("download", "https://a.example.org/2.zip"),
                ("sidecar", "https://figshare.com/ndownloader/files/1"),
            ),
            "landing_page": "https://example.org",
            "retrieved": "2026-12-13",
        }
    )
    assert text == (
        "Downloaded from 2 URLs (see Files); plus 1 table(s) from figshare.com. Landing page: https://example.org. "
        "Retrieved 2026-12-13."
    )
    assert "Fairdata" in bs.provenance_text({"files": _files(("fairdata", "https://etsin.example.org"))})
    assert bs.provenance_text({"files": _files(("manual", "ftp://ftp.example.org/x/"))}).startswith(
        "A copy downloaded by hand from ftp://ftp.example.org/x/"
    )
    assert "not the publisher's original" in bs.provenance_text({"files": _files(("bundled", "https://github.com/x"))})
    tara = bs.provenance_text(
        {
            "files": _files(
                ("ecotaxa-manifest", bs.manifest_origin(11370)),
                ("ecotaxa-manifest", bs.manifest_origin(11369)),
                ("ecotaxa-vault", ecotaxa_client.VAULT_BASE),
            )
        }
    )
    assert "EcoTaxa project(s) 11370, 11369" in tara and "not a publisher file" in tara
    assert bs.provenance_text({"files": []}) == "Not recorded."


def test_the_card_tables_each_source_with_provenance_license_and_citation():
    manifest = {
        "sources": {
            "zoolake": _record(
                "zoolake",
                [
                    {
                        "path": "zoolake/data.zip",
                        "size": 2048,
                        "sha256": "a" * 64,
                        "origin": "https://zenodo.example.org/data.zip",
                        "route": "download",
                    }
                ],
                license="cc0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            ),
            "lensless": _record(
                "lensless", _files(("bundled", "https://github.com/x/lensless.zip")), citation_apa="A | B (2020)."
            ),
            "extra": _record("extra", [], license="other", license_url=None),
        }
    }
    card = bs.render_card(
        manifest,
        repo_id="project-oceania/raw-plankton-datasets",
        order=["lensless", "zoolake"],
        notes={"lensless": "Not the original."},
    )
    front = card.split("---\n")[1]
    assert front.startswith("license:\n- cc-by-4.0\n- cc0-1.0\n- other\n") and "viewer: false" in front

    table = card.split("| Dataset | Files | Provenance | License | Citation |\n")[1].split("\n\n")[0]
    rows = table.splitlines()[1:]
    assert [row.split(" | ")[0].removeprefix("| ").split("<br>")[0] for row in rows] == [
        "**lensless**",
        "**zoolake**",
        "**extra**",
    ]
    assert "A \\| B (2020)." in rows[0] and "not the publisher's original" in rows[0] and "See the notes." in rows[0]
    assert "[cc0-1.0](https://creativecommons.org/publicdomain/zero/1.0/)" in rows[1]
    assert "Downloaded from https://zenodo.example.org/data.zip" in rows[1] and "Doe, J. (2020). zoolake." in rows[1]
    assert "| other |" in rows[2]

    assert "- **lensless**: Not the original." in card
    assert (
        "|"
        " [`zoolake/data.zip`](https://huggingface.co/datasets/project-oceania/raw-plankton-datasets/blob/main/zoolake/data.zip)"
        " | 2,048 |" in card
    )
    assert card.count("```bibtex") == 3


# --- The run -------------------------------------------------------------------------------------


def test_a_local_run_stages_files_card_and_manifest(tmp_path, monkeypatch):
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a.jpg": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    api = recording_api()
    outcomes = bs.backup_sources(_cfg(tmp_path, ["zoolake"]), api=api)
    assert api.mock_calls == []  # push_to_hub=false: the Hub is never reached
    assert outcomes["zoolake"].startswith("staged: 1 file(s)")
    staging = tmp_path / "staging"
    assert os.path.samefile(staging / "zoolake" / "z.zip", archive)
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert [item["path"] for item in manifest["sources"]["zoolake"]["files"]] == ["zoolake/z.zip"]
    card = (staging / "README.md").read_text(encoding="utf-8")
    assert "| **zoolake**<br>An example dataset |" in card
    for published in (card, json.dumps(manifest)):
        assert str(tmp_path) not in published


def test_a_run_uploads_and_a_second_run_changes_nothing(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=bs.__name__)
    today = {"day": datetime.date(2026, 12, 13)}
    monkeypatch.setattr(bs, "date", SimpleNamespace(today=lambda: today["day"]))
    archive = tmp_path / "manual" / "0127422.2.3.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(gzip.compress(b"a tar"))
    other = tmp_path / "manual" / "z.zip"
    other.write_bytes(_zip_bytes({"a": b"1"}))
    importers = {
        "planktonset1.0": FakeImporter(tmp_path, targets=[("file", str(archive))], SUPPORTS_ARCHIVE_MIRRORS=True),
        "zoolake": FakeImporter(tmp_path, targets=[("file", str(other))]),
    }
    _with_importers(monkeypatch, importers)
    api = FakeApi(tmp_path)
    cfg = _cfg(tmp_path, ["planktonset1.0", "zoolake"], push_to_hub=True, notes={"planktonset1.0": "Made by hand."})

    outcomes = bs.backup_sources(cfg, api=api)
    assert api.created == [("project-oceania/raw-plankton-datasets", False)]
    assert set(api.files) == {"planktonset1.0/0127422.2.3.tar.gz", "zoolake/z.zip", "README.md", "manifest.json"}
    assert outcomes["zoolake"].startswith("uploaded: 1 file(s)")
    manifest = json.loads(api.files["manifest.json"])
    assert manifest["updated"] == "2026-12-13" and list(manifest["sources"]) == ["planktonset1.0", "zoolake"]
    assert manifest["sources"]["planktonset1.0"]["note"] == "Made by hand."
    card = api.files["README.md"].decode()
    assert "- **planktonset1.0**: Made by hand." in card
    for published in (card, api.files["manifest.json"].decode()):
        assert str(tmp_path) not in published
    # The run says how the pins a build reads stand against what it just uploaded, and how
    # to bring them up to date. It prints no `archive_mirrors` entry: the repo is gated,
    # and an anonymous mirror download from it cannot work.
    assert f"is at commit {api.head}" in caplog.text
    assert "The backup pins" in caplog.text and "are STALE" in caplog.text
    assert "pz_backup_sources 'sources=[]' update_pins=true" in caplog.text
    assert "archive_mirrors" not in caplog.text

    commits = len(api.commits)
    today["day"] = datetime.date(2026, 12, 14)
    outcomes = bs.backup_sources(cfg, api=api)
    assert len(api.commits) == commits
    assert outcomes["zoolake"].startswith("unchanged on the Hub")
    assert json.loads(api.files["manifest.json"])["sources"]["zoolake"]["retrieved"] == "2026-12-13"


def test_a_run_over_some_sources_keeps_the_others_in_the_card(tmp_path, monkeypatch):
    first, second = tmp_path / "manual" / "a.zip", tmp_path / "manual" / "b.zip"
    first.parent.mkdir()
    first.write_bytes(_zip_bytes({"a": b"1"}))
    second.write_bytes(_zip_bytes({"b": b"2"}))
    importers = {
        "whoi": FakeImporter(tmp_path, targets=[("file", str(first))]),
        "zoolake": FakeImporter(tmp_path, targets=[("file", str(second))]),
    }
    _with_importers(monkeypatch, importers)
    api = FakeApi(tmp_path)
    bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], push_to_hub=True), api=api)
    bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"], push_to_hub=True, sources=["zoolake"]), api=api)
    assert list(json.loads(api.files["manifest.json"])["sources"]) == ["whoi", "zoolake"]
    assert "**whoi**" in api.files["README.md"].decode() and "whoi/a.zip" in api.files


def test_one_failing_source_does_not_cost_the_others_their_backup(tmp_path, monkeypatch):
    good = tmp_path / "manual" / "z.zip"
    good.parent.mkdir()
    good.write_bytes(b"zip")
    importers = {
        "whoi": FakeImporter(tmp_path, targets=[("file", str(tmp_path / "missing.zip"))]),
        "zoolake": FakeImporter(tmp_path, targets=[("file", str(good))]),
    }
    _with_importers(monkeypatch, importers)
    api = recording_api()
    with pytest.raises(RuntimeError, match=r"(?s)1 source\(s\) could not be backed up.*whoi: FileNotFoundError"):
        bs.backup_sources(_cfg(tmp_path, ["whoi", "zoolake"]), api=api)
    assert api.mock_calls == []
    manifest = json.loads((tmp_path / "staging" / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest["sources"]) == ["zoolake"]


def test_delete_after_upload_frees_only_the_staged_copies(tmp_path, monkeypatch):
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    api = FakeApi(tmp_path)
    bs.backup_sources(_cfg(tmp_path, ["zoolake"], push_to_hub=True, delete_after_upload=True), api=api)
    assert not (tmp_path / "staging" / "zoolake").exists()
    assert archive.exists() and "zoolake/z.zip" in api.files


def test_a_dry_run_probes_what_it_would_download_and_touches_nothing(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=bs.__name__)
    cached, remote, gone = "https://example.org/cached.zip", "https://example.org/remote.zip", "https://example.org/gone.zip"
    zoolake = FakeImporter(tmp_path, targets=[("url", cached), ("url", remote)])
    zoolake.raw_dir.mkdir(parents=True)
    (zoolake.raw_dir / hash_url_to_filename(cached)).write_bytes(b"x" * 100)
    fairdata = FakeImporter(tmp_path / "fd", targets=[("fairdata", "6fa4")])
    fairdata.raw_dir.mkdir(parents=True)
    (fairdata.raw_dir / "6fa4.zip").write_bytes(b"package")
    probed = []

    def probe(url, *, timeout, session, user_agent):
        probed.append((url, user_agent))
        return ProbeResult("url", url, url != gone, "HTTP 404" if url == gone else "HTTP 200", size=5000)

    monkeypatch.setattr(bs, "probe_url", probe)
    monkeypatch.setattr(bs, "probe_fairdata_package", lambda *a, **k: pytest.fail("the package is on disk"))
    _with_importers(
        monkeypatch,
        {"zoolake": zoolake, "sykezooscan2024": fairdata, "whoi": FakeImporter(tmp_path, targets=[("url", gone)])},
    )
    api = FakeApi(tmp_path)
    with pytest.raises(RuntimeError, match=r"gone\.zip"):
        bs.backup_sources(_cfg(tmp_path, ["zoolake", "sykezooscan2024", "whoi"], dry_run=True, push_to_hub=True), api=api)
    assert sorted(probed) == [(gone, "test-agent/1.0"), (remote, "test-agent/1.0")]
    assert not (tmp_path / "staging").exists() and api.created == [] and api.commits == []
    assert "A real run creates it, public" in caplog.text

    assert bs.backup_sources(_cfg(tmp_path, ["zoolake", "sykezooscan2024"], dry_run=True), api=api) == {}


# --- No test reaches the network -----------------------------------------------------------------


def test_a_run_handed_no_hub_client_fails_the_test_instead_of_building_a_real_one(tmp_path, monkeypatch, real_hub_guard):
    # Left to itself the tool builds HfApi() for cfg.repo_id, with whatever credentials this machine holds, and a
    # pushing run deletes from that repo whatever it did not stage: conftest.py refuses the client being built.
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip_bytes({"a.jpg": b"1"}))
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    runs = {
        "a pushing run": lambda: bs.backup_sources(_cfg(tmp_path, ["zoolake"], push_to_hub=True)),
        "a dry run": lambda: bs.plan_backup([], _cfg(tmp_path, [], dry_run=True)),
    }

    for name, run in runs.items():
        with pytest.raises(pytest.fail.Exception) as refused:
            run()
        message = str(refused.value)
        assert "backup_sources.HfApi() was called" in message and "api=FakeApi(tmp_path)" in message, name
        assert not isinstance(refused.value, Exception), "no `except Exception` of the tool may take it for a failing Hub"
    assert len(real_hub_guard) == 2 and not (tmp_path / "staging").exists()
    real_hub_guard.clear()


def test_a_request_sent_through_requests_fails_the_test_and_is_named_without_its_query(no_real_http):
    with pytest.raises(pytest.fail.Exception) as refused:
        requests.get("https://publisher.example/data.zip?signature=not-for-any-log", timeout=5)

    assert str(refused.value) == (
        "This test was about to send a real HTTP request to https://publisher.example/data.zip. No test may use the network."
    )
    assert not isinstance(refused.value, Exception)
    assert no_real_http == ["https://publisher.example/data.zip"]
    no_real_http.clear()


# One GET through each client the guard of conftest.py stands in the way of: the status and the body of the answer.
# None of them reads the proxy or the credentials of this machine (``trust_env``): a test names its own proxy.


def _get_through_requests(url, proxy=None):
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(url, proxies={"http": proxy, "https": proxy} if proxy else None, timeout=5)
        return response.status_code, response.content


def _get_through(client):
    def get(url, proxy=None):
        with client.Client(trust_env=False, proxy=proxy) as session:
            response = session.get(url, timeout=5)
            return response.status_code, response.content

    return get


def _get_asynchronously_through(client):
    def get(url, proxy=None):
        async def send():
            async with client.AsyncClient(trust_env=False, proxy=proxy) as session:
                response = await session.get(url, timeout=5)
                return response.status_code, response.content

        return asyncio.run(send())

    return get


def _get_through_aiohttp(url, proxy=None):
    async def send():
        async with (
            aiohttp.ClientSession(trust_env=False) as session,
            session.get(url, proxy=proxy, timeout=aiohttp.ClientTimeout(total=5)) as response,
        ):
            return response.status, await response.read()

    return asyncio.run(send())


_NO_HTTPX = pytest.mark.skipif(httpx is None, reason="httpx is not installed here, and conftest.py guards it only where it is")
THE_OTHER_CLIENTS = [
    pytest.param(_get_through(httpx2), id="httpx2"),
    pytest.param(_get_asynchronously_through(httpx2), id="httpx2-async"),
    pytest.param(_get_through(httpx), id="httpx", marks=_NO_HTTPX),
    pytest.param(_get_asynchronously_through(httpx), id="httpx-async", marks=_NO_HTTPX),
    pytest.param(_get_through_aiohttp, id="aiohttp"),
]
EVERY_CLIENT = [pytest.param(_get_through_requests, id="requests"), *THE_OTHER_CLIENTS]


@pytest.mark.parametrize("get", THE_OTHER_CLIENTS)
def test_a_request_sent_through_httpx2_httpx_or_aiohttp_fails_the_test_and_is_named_without_its_query(no_real_http, get):
    # httpx2 is what the Hub's client speaks (an HfApi, push_to_hub, load_dataset of a Hub repo), aiohttp what the
    # importers' DownloadManager does under datasets and fsspec: the same refusal as the one of requests above. Under
    # the DownloadManager, fsspec drops it on its way back; the probe of the guards below has that case.
    with pytest.raises(pytest.fail.Exception) as refused:
        get("https://publisher.example/data.zip?signature=not-for-any-log")

    assert str(refused.value) == (
        "This test was about to send a real HTTP request to https://publisher.example/data.zip. No test may use the network."
    )
    assert not isinstance(refused.value, Exception)
    assert no_real_http == ["https://publisher.example/data.zip"]
    no_real_http.clear()


def test_a_request_of_the_hubs_own_client_fails_the_test_whichever_http_client_it_speaks(no_real_http, monkeypatch):
    # The Hub's client speaks httpx2 today, through a client of its own making; the guard stands in httpx2's way. Were
    # the Hub's client to speak another, its requests would leave unrefused, and this test would say so. Offline mode
    # would refuse the request itself, before the guard: it is off here whatever the machine running the tests says.
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    with pytest.raises(pytest.fail.Exception) as refused:
        HfApi(endpoint="https://hub.example", token=False).dataset_info("someorg/somerepo")

    assert str(refused.value) == (
        "This test was about to send a real HTTP request to https://hub.example/api/datasets/someorg/somerepo. "
        "No test may use the network."
    )
    assert no_real_http == ["https://hub.example/api/datasets/someorg/somerepo"]
    no_real_http.clear()


@pytest.mark.parametrize("get", EVERY_CLIENT)
def test_a_request_is_judged_by_the_host_it_is_for_not_by_a_proxy_on_this_machine_it_would_leave_through(no_real_http, get):
    # Where HTTPS leaves through a proxy on this machine, every connection goes to a loopback address: a guard that
    # judged by the connection would let every request out. Nothing listens on port 9 here, so a request let
    # through fails on its own, and never as a refusal.
    with pytest.raises(pytest.fail.Exception):
        get("https://publisher.example/data.zip?signature=not-for-any-log", proxy="http://127.0.0.1:9")

    assert no_real_http == ["https://publisher.example/data.zip"]
    no_real_http.clear()


@pytest.fixture()
def server_on_this_machine():
    """A server on 127.0.0.1, in a thread of the test, that answers every GET: yields an address of it, with a query."""

    class Answer(BaseHTTPRequestHandler):
        def do_GET(self):
            body = f"answered here: {self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # Not on the test's stderr.
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Answer) as server:
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        yield f"http://127.0.0.1:{server.server_address[1]}/data.zip?signature=local"
        server.shutdown()
        serving.join(timeout=10)


@pytest.mark.parametrize("get", EVERY_CLIENT)
def test_a_request_to_a_server_on_this_machine_goes_through_and_gets_its_answer(no_real_http, server_on_this_machine, get):
    # A test may start a server of its own and point a client at it: a Hub client at a stand-in of the Hub, say.
    assert get(server_on_this_machine) == (200, b"answered here: /data.zip?signature=local")
    assert no_real_http == []


@pytest.mark.parametrize("address", ["http://localhost:9/data.zip", "http://[::1]:9/data.zip"], ids=["localhost", "::1"])
@pytest.mark.parametrize("get", EVERY_CLIENT)
def test_a_request_for_this_machine_by_its_other_names_goes_ahead_too(no_real_http, get, address):
    # Whether it gets an answer is no matter here: nothing need listen on port 9, and some machines have no IPv6 at
    # all. What fails it on its own is an Exception; a refusal is not one, and would fail the test.
    with contextlib.suppress(Exception):
        get(address)
    assert no_real_http == []


@pytest.mark.parametrize(
    "address",
    [
        "https://someone:not-for-any-log@publisher.example/data.zip?signature=not-for-any-log",
        "https://not-for-any-log@publisher.example/data.zip?signature=not-for-any-log",
        "https://publisher.example/data.zip#not-for-any-log",
    ],
    ids=["user and password", "user alone", "fragment"],
)
@pytest.mark.parametrize("get", EVERY_CLIENT)
def test_a_refused_request_is_named_without_the_user_password_or_fragment_of_its_address(no_real_http, get, address):
    # The refusal is printed, in a CI log among other places: what may be a credential stays out of it, as the query
    # does. requests and httpx2 keep a user and password in the address the request is for, and a fragment; aiohttp
    # drops them.
    with pytest.raises(pytest.fail.Exception) as refused:
        get(address)

    assert str(refused.value) == (
        "This test was about to send a real HTTP request to https://publisher.example/data.zip. No test may use the network."
    )
    assert no_real_http == ["https://publisher.example/data.zip"]
    no_real_http.clear()


@pytest.mark.parametrize(
    ("address", "named"),
    [
        ("http://localhost.publisher.example/data.zip", "http://localhost.publisher.example/data.zip"),
        ("http://127.0.0.1.publisher.example/data.zip", "http://127.0.0.1.publisher.example/data.zip"),
        ("http://localhost:9@publisher.example/data.zip", "http://publisher.example/data.zip"),
    ],
    ids=["localhost.publisher.example", "127.0.0.1.publisher.example", "localhost:9@publisher.example"],
)
@pytest.mark.parametrize("get", EVERY_CLIENT)
def test_a_request_for_a_host_that_only_looks_like_this_machine_is_refused(no_real_http, get, address, named):
    # Judged by the whole host the request is for: this machine's name at the start of another host's, or before the
    # «@» of a user and password, does not make it this machine.
    with pytest.raises(pytest.fail.Exception):
        get(address)

    assert no_real_http == [named]
    no_real_http.clear()


GUARDS_PROBE = """
import datasets
import httpx2
import requests
from datasets.download import DownloadConfig, DownloadManager

from planktonzilla.planktonzilla_dataset import backup_sources as bs


def test_builds_the_tools_hub_client():
    bs.HfApi()


def test_sends_a_request():
    requests.get("https://publisher.example/data.zip", timeout=5)


def test_sends_a_request_and_swallows_the_refusal():
    try:
        requests.get("https://publisher.example/data.zip", timeout=5)
    except BaseException:
        pass


def test_sends_a_request_through_httpx2():
    httpx2.get("https://publisher.example/data.zip", timeout=5)


def test_sends_a_request_through_httpx2_and_swallows_the_refusal():
    try:
        httpx2.get("https://publisher.example/data.zip", timeout=5)
    except BaseException:
        pass


class Unprintable(Exception):
    def __str__(self):
        raise RuntimeError("this exception cannot be printed")


def test_swallows_the_refusal_then_fails_with_an_exception_that_cannot_be_printed():
    try:
        requests.get("https://publisher.example/unprintable.zip", timeout=5)
    except BaseException:
        pass
    raise Unprintable()


def test_swallows_a_refusal_then_fails_on_one_whose_address_begins_as_the_first_does():
    try:
        requests.get("https://publisher.example/data.zip", timeout=5)
    except BaseException:
        pass
    requests.get("https://publisher.example/data.zip.sha256", timeout=5)


def download_manager(tmp_path, monkeypatch):
    # The importers' own: datasets, then fsspec, then aiohttp, in an event loop of fsspec. This run sets HF_HUB_OFFLINE,
    # and datasets would refuse the download itself, before any request.
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", False)
    return DownloadManager(download_config=DownloadConfig(cache_dir=str(tmp_path)))


def test_downloads_through_the_importers_download_manager(tmp_path, monkeypatch):
    download_manager(tmp_path, monkeypatch).download("https://publisher.example/archive.zip?signature=not-for-any-log")


def test_downloads_through_the_importers_download_manager_and_swallows_what_came_of_the_refusal(tmp_path, monkeypatch):
    try:
        download_manager(tmp_path, monkeypatch).download("https://publisher.example/archive.zip?signature=not-for-any-log")
    except Exception:
        pass
"""

# In a file named as one of the two that read the real Hub on purpose: nothing is refused there. Nothing is sent
# either: the test only looks at what it was left.
REAL_HUB_GUARDS_PROBE = """
import aiohttp
import httpx2
import huggingface_hub
import requests

from planktonzilla.planktonzilla_dataset import backup_sources as bs


def test_is_left_the_tools_hub_client_and_the_network():
    assert bs.HfApi is huggingface_hub.HfApi
    assert requests.adapters.HTTPAdapter.send.__qualname__ == "HTTPAdapter.send"
    assert httpx2.HTTPTransport.handle_request.__qualname__ == "HTTPTransport.handle_request"
    assert httpx2.AsyncHTTPTransport.handle_async_request.__qualname__ == "AsyncHTTPTransport.handle_async_request"
    assert aiohttp.BaseConnector.connect.__qualname__ == "BaseConnector.connect"
"""


def test_the_network_guards_of_conftest_hold_for_every_test_but_those_that_read_the_real_hub(tmp_path):
    # They are fixtures, so what they do to a test that never asks for them only shows in a run of its own: here, of
    # files outside this repository's tests. The rule that exempts the files reading the real Hub is the one the
    # token fixtures of conftest.py go by.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_guards_probe.py").write_text(GUARDS_PROBE, encoding="utf-8")
    (tmp_path / "test_datasets.py").write_text(REAL_HUB_GUARDS_PROBE, encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    environment.update(PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")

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
    # Each test that reaches out fails where it does so, once, whichever client it sends through; one that swallows the
    # refusal fails as it ends. Under the importers' DownloadManager, fsspec drops the refusal: the test fails on what
    # the code made of the None it was handed instead, or as it ends where that was swallowed.
    assert verdicts == {
        ("FAILED", "test_builds_the_tools_hub_client"),
        ("FAILED", "test_sends_a_request"),
        ("ERROR", "test_sends_a_request_and_swallows_the_refusal"),
        ("FAILED", "test_sends_a_request_through_httpx2"),
        ("ERROR", "test_sends_a_request_through_httpx2_and_swallows_the_refusal"),
        ("FAILED", "test_swallows_the_refusal_then_fails_with_an_exception_that_cannot_be_printed"),
        ("FAILED", "test_swallows_a_refusal_then_fails_on_one_whose_address_begins_as_the_first_does"),
        ("FAILED", "test_downloads_through_the_importers_download_manager"),
        ("ERROR", "test_downloads_through_the_importers_download_manager_and_swallows_what_came_of_the_refusal"),
    }, report
    assert "6 failed, 4 passed, 3 errors" in report, report
    assert "backup_sources.HfApi() was called" in report and "real HTTP request to https://publisher.example/data.zip" in report
    # The refusal fsspec dropped is in the report all the same, as it would have read, and so is each one a test
    # swallowed before it failed on something that does not name it: an exception that cannot be printed, which names
    # nothing, or the refusal of an address that only begins as the swallowed one does. Three times, since no report
    # repeats a refusal its failure names already. The exception that cannot be printed does not end the run either:
    # every test above has a verdict.
    assert report.count("Refused by no_real_http") == 3, report
    for address in ("https://publisher.example/archive.zip", "https://publisher.example/unprintable.zip"):
        assert f"This test was about to send a real HTTP request to {address}. No test may use the network." in report, report
    assert "<exception str() failed>" in report and "INTERNALERROR" not in report, report


# A request through each client, for an address that holds a user, a password and a signed query, and a refusal that
# no test catches. The address is put together from pieces: a traceback quotes the lines of the test that failed.
PRINTED_REFUSALS_PROBE = """
import asyncio

import aiohttp
import httpx2
import requests

USER, PASSWORD, SIGNATURE = "made" + "-up-user", "made" + "-up-password", "made" + "-up-signature"
ADDRESS = f"https://{USER}:{PASSWORD}@publisher.example/data.zip?signature={SIGNATURE}"


def test_sends_a_request_through_requests():
    requests.get(ADDRESS, timeout=5)


def test_sends_a_request_through_httpx2():
    httpx2.get(ADDRESS, timeout=5)


def test_sends_a_request_through_httpx2_asynchronously():
    async def send():
        async with httpx2.AsyncClient() as client:
            await client.get(ADDRESS, timeout=5)

    asyncio.run(send())


def test_sends_a_request_through_aiohttp():
    async def send():
        async with aiohttp.ClientSession() as session, session.get(ADDRESS) as response:
            await response.read()

    asyncio.run(send())
"""


def test_the_report_of_a_refused_request_holds_no_user_password_or_query_of_its_address(tmp_path):
    # With the traceback of a test that failed, pytest prints the arguments of the frame that raised: the URL of the
    # request, were that frame handed it. The run is as CI's: -v, and pytest's own way of printing tracebacks.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_printed_refusals_probe.py").write_text(PRINTED_REFUSALS_PROBE, encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    environment.update(PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-v", "-rfE", str(tmp_path)],
        cwd=root,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        timeout=600,
    )

    report = run.stdout + run.stderr
    failed = {line.split("::", 1)[1].split(" ", 1)[0] for line in report.splitlines() if line.startswith("FAILED ")}
    assert failed == {
        "test_sends_a_request_through_requests",
        "test_sends_a_request_through_httpx2",
        "test_sends_a_request_through_httpx2_asynchronously",
        "test_sends_a_request_through_aiohttp",
    }, report
    assert "4 failed" in report, report
    named = (
        "This test was about to send a real HTTP request to https://publisher.example/data.zip. No test may use the network."
    )
    assert report.count(named) >= 4, report
    for piece in ("made" + "-up-user", "made" + "-up-password", "made" + "-up-signature"):
        assert piece not in report, report
