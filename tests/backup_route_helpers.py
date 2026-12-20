"""
(c) Inria

The publishers' side of an import, for tests of an importer that takes its raw files
from the Hub backup.

``backup_doubles.FakeHub`` is the Hub. A test of the backup ROUTE needs the other side
as well, because what it pins is which of the two an importer asks, and in what shape:

  * :class:`Publisher` stands in for what ``datasets``' ``DownloadManager.download``
    fetches, and leaves the blob in the download cache under the name ``datasets``
    gives it, so the next importer finds it there as it would a real download;
  * :class:`Web` stands in for ``requests.get``: the routes an importer drives itself
    (an ``archive_mirrors`` entry, NCEI's generator, a Fairdata single-use link);
  * :class:`Probes` stands in for the pre-flight probes of all of those;
  * :func:`compose_importer` instantiates a real ``configs/dataset_import`` config
    against a FakeHub's pins, and :func:`pin_urls` gives the FakeHub a copy of files
    that publishers serve at given URLs.

Nothing here reaches the network. An address nobody scripted fails the test.
"""

import gzip
import io
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

import hydra
import pytest
from datasets.utils.file_utils import hash_url_to_filename
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import planktonzilla.dataset_import.dataset_importer as di

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# The stand-in for a Hub token wherever a test needs one: never a real credential.
FAKE_TOKEN = "test-token"


# --- Archives ----------------------------------------------------------------------------


def zip_bytes(members: dict) -> bytes:
    """A real zip of ``{member name: bytes}``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def targz_bytes(members: dict) -> bytes:
    """A real, well-framed ``.tar.gz`` of ``{member name: bytes}``."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0)


def tree(root) -> dict:
    """``{relative posix path: bytes}`` of every file under ``root``: what an extraction holds."""
    root = Path(root)
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def linked_directory(link: Path, target: Path) -> Path:
    """``link``, made a symbolic link to the directory ``target`` (made too): a ``data_dir`` on another disk.

    ``datasets`` keys an extraction on ``os.path.abspath`` of the archive, which leaves a
    link as it is spelled: a path handed to ``extract`` in its resolved spelling would be
    extracted a second time. Skips the test where the platform makes no link.
    """
    target.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not let the test make a symlink")
    return link


# --- The registry and its configs --------------------------------------------------------


def registry() -> list[tuple[str, str]]:
    """``(registry name, config stem)`` of every source ``pz_planktonzilla`` builds, in order."""
    entries = OmegaConf.load(CONFIG_DIR / "generate_planktonzilla.yaml").datasets
    return [(entry["name"], entry["import_name"]) for entry in entries]


def compose_importer(stem: str, data_dir, *overrides: str, raw_files_from=None, pins=None):
    """Instantiate ``configs/dataset_import/<stem>.yaml`` against ``data_dir``.

    ``paths.data_dir`` is overridden too, so that no manual archive path can point into
    the repository's own ``data/``.

    Args:
        stem: The config's file name without its suffix.
        data_dir: The importer's data directory; relative is allowed and kept relative.
        overrides: Further Hydra overrides, applied last.
        raw_files_from: The route; None leaves the config's own (``backup``).
        pins: A pins file to read in place of the packaged one, e.g. a FakeHub's.
    """
    selected = [
        f"dataset_import={stem}",
        "dataset_import.push_to_hub=False",
        "dataset_import.show_progress=False",
        f"paths.data_dir={data_dir}",
        f"dataset_import.data_dir={data_dir}",
    ]
    if raw_files_from is not None:
        selected.append(f"dataset_import.raw_files_from={raw_files_from}")
    if pins is not None:
        selected.append(f"dataset_import.backup_pins={pins}")
    GlobalHydra.instance().clear()
    try:
        with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
            cfg = hydra.compose(config_name="import_dataset", overrides=[*selected, *overrides])
            return hydra.utils.instantiate(cfg.dataset_import)
    finally:
        GlobalHydra.instance().clear()


def pin_urls(hub, source: str, files: dict, *, route: str = "download") -> list:
    """Give ``hub`` a pinned copy of ``{publisher URL: bytes}`` under ``source``; returns the pins, in order.

    Each copy is named after its position and the URL's last segment, as distinct URLs
    may end alike (whoi's nine all end in ``index.php``).
    """
    entries = []
    for index, (url, data) in enumerate(files.items()):
        name = url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0] or "file"
        entries.append(hub.add(f"{source}/{index:02d}-{name}", data, origin=url, route=route))
    return entries


# --- What the publishers serve -----------------------------------------------------------


class Publisher:
    """What publishers serve to ``datasets``: stands in for ``DownloadManager.download``.

    A download writes the file into the manager's cache directory under the name
    ``datasets`` gives a URL with no ETag, and returns ``os.path.abspath`` of it, in the
    structure it was asked in. Both are what the real method does, and both matter: an
    importer looks in that cache for a file an earlier run fetched, and it hands the
    paths on to ``extract``.

    Attributes:
        files: ``{url: bytes}``. A URL not in it fails the test.
        download_calls: The argument of every ``download`` call, as it was given.
        extract_calls: The argument of every ``extract`` call, as it was given.
    """

    def __init__(self, files: Optional[dict] = None):
        self.files = dict(files or {})
        self.download_calls = []
        self.extract_calls = []

    @property
    def asked(self) -> list:
        """Every URL a download was asked for, flattened, in order."""
        return [url for call in self.download_calls for url in ([call] if isinstance(call, str) else call)]

    def blob(self, cache_dir, url: str) -> Path:
        """Where a download of ``url`` lands in the ``datasets`` cache at ``cache_dir``."""
        return Path(cache_dir) / hash_url_to_filename(url)

    def leave_download(self, cache_dir, url: str, data: Optional[bytes] = None) -> Path:
        """Put a completed download of ``url`` in ``cache_dir``, as an earlier run left it."""
        blob = self.blob(cache_dir, url)
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(self.files[url] if data is None else data)
        return blob

    def install(self, monkeypatch, *, extract: bool = True) -> "Publisher":
        """Take the place of ``DownloadManager.download`` until the test ends.

        Args:
            extract: True leaves the real ``DownloadManager.extract`` at work (and
                records what it is given); False replaces it with one that returns its
                argument unchanged, for a test about what reaches it and nothing else.
        """
        publisher = self
        real_extract = di.DownloadManager.extract

        def download(manager, url_or_urls):
            publisher.download_calls.append(url_or_urls)
            if isinstance(url_or_urls, str):
                return publisher._serve(manager, url_or_urls)
            if not isinstance(url_or_urls, list):
                # What datasets would stringify into one bogus "URL": see _downloadable_uris.
                pytest.fail(f"Publisher: download was handed a {type(url_or_urls).__name__}, not a str or a list")
            return [publisher._serve(manager, url) for url in url_or_urls]

        def recording_extract(manager, paths):
            publisher.extract_calls.append(paths)
            return real_extract(manager, paths) if extract else paths

        monkeypatch.setattr(di.DownloadManager, "download", download)
        monkeypatch.setattr(di.DownloadManager, "extract", recording_extract)
        return self

    def _serve(self, manager, url: str) -> str:
        if url not in self.files:
            pytest.fail(f"Publisher: nothing is served at {url}; the test did not expect this download")
        blob = self.leave_download(manager.download_config.cache_dir, url)
        return os.path.abspath(blob)


class Streamed:
    """A streaming ``requests`` response that delivers ``data``, with or without a declared length."""

    def __init__(self, data: bytes, *, declared: bool = True):
        self._data = data
        self.headers = {"Content-Length": str(len(data))} if declared else {}
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=None):
        middle = len(self._data) // 2
        yield from (self._data[:middle], self._data[middle:])


class Web:
    """What an importer fetches with ``requests.get`` itself: mirrors, NCEI's generator, a Fairdata link.

    Attributes:
        pages: ``{url: bytes or an exception}``. Bytes are streamed; an exception is
            raised, as a host that is down raises one. A URL not in it fails the test.
        requests: Every URL asked for, in order.
    """

    def __init__(self, pages: Optional[dict] = None):
        self.pages = dict(pages or {})
        self.requests = []

    def install(self, monkeypatch) -> "Web":
        """Take the place of the importer module's ``requests.get``; its retries then wait for nothing."""
        monkeypatch.setattr(di.requests, "get", self.get)
        monkeypatch.setattr(di.time, "sleep", lambda seconds: None)
        return self

    def get(self, url, **kwargs):
        self.requests.append(url)
        if url not in self.pages:
            pytest.fail(f"Web: nothing answers at {url}; the test did not expect this request")
        page = self.pages[url]
        if isinstance(page, BaseException):
            raise page
        return Streamed(page)


class Probes:
    """The pre-flight probes of everything that is not the backup, recorded and answered from a script.

    Stands in for ``probe_url``, ``probe_archive_mirror`` and ``probe_fairdata_package``
    of the importer module. The backup's own probe is the FakeHub's to answer.

    Attributes:
        down: Locations that fail (a URL, a mirror's URL, a Fairdata PID).
        asked: ``(kind, location)`` of every probe made, in order.
    """

    DETAIL_UP = "reachable (test double)"
    DETAIL_DOWN = "HTTP 503 (test double)"
    SIZE = 1234

    def __init__(self, down=()):
        self.down = set(down)
        self.asked = []

    def install(self, monkeypatch) -> "Probes":
        monkeypatch.setattr(di, "probe_url", lambda url, **kwargs: self._answer("url", url))
        monkeypatch.setattr(di, "probe_archive_mirror", lambda mirror, **kwargs: self._answer("mirror", mirror.url))
        monkeypatch.setattr(di, "probe_fairdata_package", lambda pid, **kwargs: self._answer("fairdata", pid))
        return self

    def result(self, kind: str, location: str) -> di.ProbeResult:
        """What a probe of ``location`` answers, for a test to compare a report with."""
        if location in self.down:
            return di.ProbeResult(kind=kind, location=location, ok=False, detail=self.DETAIL_DOWN)
        return di.ProbeResult(kind=kind, location=location, ok=True, detail=self.DETAIL_UP, size=self.SIZE)

    def _answer(self, kind: str, location: str) -> di.ProbeResult:
        self.asked.append((kind, location))
        return self.result(kind, location)
