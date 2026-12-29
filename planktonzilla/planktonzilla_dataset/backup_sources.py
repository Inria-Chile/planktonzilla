"""
(c) Inria

Back up the public source datasets, unmodified, to one Hugging Face dataset repo — the
``pz_backup_sources`` entry point.

Each source is copied as its publisher serves it, from the same Hydra configuration the
build uses: the ``datasets`` registry of ``generate_planktonzilla.yaml``, each source's
``configs/dataset_import/*.yaml``, and any ``extra_overrides`` a machine sets there (a
hand-downloaded archive, say). The backup therefore holds what a build would download,
obtained the way the build obtains it: through each source's importer::

    pz_backup_sources dry_run=true             # what would be copied, and is it reachable?
    pz_backup_sources                          # copy every source to project-oceania/raw-plankton-datasets
    pz_backup_sources sources=[zoolake,frepj]  # only these; the card still lists every source
    pz_backup_sources push_to_hub=false        # stage the files and the card locally only

The repo holds one folder per source, named after its registry ``name``, with the files
under the names their publisher gives them; ``README.md``, the dataset card, whose table
gives every source's provenance, license and citation; and ``manifest.json``, the same
facts plus every file's size, sha256 and origin. A run merges its sources into the
manifest already on the Hub, so a run over some sources keeps the others' entries.

The repo is gated, and it is what a build reads first: every importer takes its raw
files from here (``raw_files_from``, authenticated as an account that was granted
access), pinned by ``planktonzilla/dataset_import/raw_backup_pins.json``: the repo, one
commit, and each file's size and sha256. That is why this command reads the PUBLISHERS
and nothing else, whatever the configuration says: its importers are always built with
``raw_files_from=origin``, because a backup copied from itself would only confirm what it
already holds. After a run that pushed without a failure the log says whether those pins
still describe the repo, and ``update_pins=true`` rewrites them from the manifest, once
it has said, file by file, what the new pins change for a build::

    pz_backup_sources 'sources=[]' update_pins=true   # copy nothing, pin what the Hub holds

What is copied, by kind of download target (``DatasetImporter.download_targets``):

  * ``url``      downloaded byte for byte under the server's file name, resumed with an
                 HTTP Range request where the server allows it, and checked for
                 completeness. A file a build already downloaded FROM ITS PUBLISHER (the
                 ``datasets`` cache in the importer's ``raw_dir``) is hard-linked, not
                 fetched again. A build on the default route has no such file: it took
                 the archive from this backup and keeps that copy elsewhere, where this
                 command never looks, so the publisher is asked again.
  * ``file``     a hand-downloaded archive configured for the source: hard-linked.
  * ``fairdata`` the package the build downloads through the Fairdata API.
  * ``bundled``  a file shipped in this repository (lensless): hard-linked, and the card
                 says it is not the publisher's original.
  * ``mirror``   skipped: a mirror is a public copy of an archive this backup already holds.

plus each source's fetched sidecars (FREPJ's tables). The Tara Pacific sources have no
archive: their images exist only as one EcoTaxa vault file per object. Their folders hold
the per-object manifests and every vignette the manifests name, unmodified, in tar shards
whose member names are the vault paths; any vignette the vault did not serve (only as many
as the importer's ``ecotaxa_max_missing_images`` allows, 0 by default) is named in
``missing-vignettes.txt``. Manifests and vignettes a build left in ``data_dir`` are
reused, and after a build on the default route those are this backup's own bytes: packing
them again gives the same shards, and nothing is uploaded. ``refresh=redownload`` is how
such a source is copied from EcoTaxa itself again. It pages the manifests again, into the
build's own ``data_dir``: when one comes back other than it was, the imagefolder the build
laid out from the old one is removed, with a warning, and the next build lays it out again
from the manifests then on disk.

Uploads are one commit per source (several for a large one), and a file the Hub already
holds with the same content is not uploaded again, so a second run uploads only the files
that changed.
"""

import concurrent.futures
import copy
import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
import zlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional
from urllib.parse import quote, unquote, urlparse

import hydra
import pyrootutils
import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from humanize import naturalsize
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from planktonzilla.dataset_import import ecotaxa_client, source_backup, tara_pacific_layout
from planktonzilla.dataset_import.dataset_importer import (
    METADATA_PROBE_TIMEOUT,
    ProbeResult,
    cached_blobs,
    file_sha256,
    probe_fairdata_package,
    probe_local_file,
    probe_url,
    resolve_fairdata_download_url,
)
from planktonzilla.dataset_import.metadata import MetadataContext, MetadataExtractor
from planktonzilla.dataset_import.tara_pacific_importer import TaraPacificDatasetImporter, manifest_paths
from planktonzilla.planktonzilla_dataset import constants
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.utils.logger import get_pylogger

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

logger = get_pylogger(__name__)

REPOSITORY_URL = "https://github.com/Inria-Chile/planktonzilla"
CARD_NAME = "README.md"
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1
CHUNK_BYTES = 1024 * 1024

# Path segments that name an endpoint rather than a file, skipped when a file name has to
# be derived from a URL (darchive's ".../bitstreams/<uuid>/download").
GENERIC_URL_SEGMENTS = frozenset({"", "download", "content", "file", "files", "data", "view", "raw"})

# Directories under data_dir where the build leaves completed downloads in the `datasets`
# cache layout (<dir>/<sha256 of the URL>), besides each importer's raw_dir:
# GlobalUVP5NetDatasetImporter fetches its objects metadata into data_dir/global_uvp5_aux.
EXTRA_CACHE_DIRNAMES = ("global_uvp5_aux",)

# Tar shards of EcoTaxa vignettes: every member gets these, so the same files always make
# the same bytes. Bump SHARD_LAYOUT when the packing changes, so old shards are rebuilt.
SHARD_LAYOUT = "pax-sorted-v1"
SHARD_MTIME = 0
# The vault paths of the vignettes a Tara Pacific source's manifests name but the vault did
# not serve, one per line; written only when there are some, so the folder says what it lacks.
MISSING_VIGNETTES_NAME = "missing-vignettes.txt"


@dataclass
class BackupFile:
    """One file of a source's backup: where it is on disk and where it came from.

    ``origin`` is public (it goes into the card and the manifest): a URL or a description,
    never a local path. ``route`` says how the file was obtained: ``download``,
    ``fairdata``, ``manual``, ``bundled``, ``sidecar``, ``ecotaxa-manifest`` or
    ``ecotaxa-vault``.
    """

    name: str
    local_path: Path
    origin: str
    route: str
    size: int = 0
    sha256: str = ""


# --- Which sources --------------------------------------------------------------------


def select_backup_sources(cfg) -> list:
    """Registry entries to back up, in registry order: ``sources`` minus ``exclude``.

    ``sources`` is read exactly as ``pz_planktonzilla`` reads it (``all``, a list, or one
    bare name), so an ``import_name`` given by mistake is called out the same way.
    """
    selected = mk.select_sources(cfg)
    known = {entry["name"] for entry in cfg.datasets}
    excluded = {str(name) for name in (cfg.get("exclude") or [])}
    unknown = sorted(excluded - known)
    if unknown:
        raise ValueError(f"Unknown source(s) in exclude: {', '.join(unknown)}. Valid names: {', '.join(sorted(known))}.")
    return [entry for entry in selected if entry["name"] not in excluded]


def origin_importers(selected, cfg) -> list:
    """Every selected source's importer, built to read its PUBLISHER whatever ``cfg`` says.

    A backup is copied from the publishers, never from itself: on the default route an
    importer names the backup's own files as its targets. So the run-level
    ``raw_files_from`` is set to ``origin`` on a COPY of ``cfg``, where
    ``instantiate_selected`` gives it the last word over a registry entry's
    ``extra_overrides`` and the user's ``import_overrides`` alike; the caller's ``cfg``
    is left as it was. The run, the dry run and the tests of the registry all build
    their importers here, so there is one place where that holds.
    """
    forced = copy.deepcopy(cfg)
    with open_dict(forced):
        forced.raw_files_from = "origin"
    return mk.instantiate_selected(selected, forced)


def refuse_backup_route(name: str, importer) -> None:
    """Raise if ``importer`` would hand a backup of «name» files of the backup itself.

    Refused, not skipped: a run that left such a target out would stage the source
    WITHOUT that file, and ``sync_source`` deletes from the Hub whatever a run did not
    stage. Importers from :func:`origin_importers` never trip this; it is there for one
    built any other way.

    Raises:
        RuntimeError: Naming the source and what gives the importer away.
    """
    signs = []
    if isinstance(getattr(importer, "backup", None), source_backup.SourceBackup):
        signs.append(f"it reads {importer.backup.description}")
    for method in ("download_targets", "sidecar_targets"):
        # Read with a default, like every attribute of an importer here: the Tara
        # Pacific sources are also collected through stand-ins that list no targets.
        targets = getattr(importer, method, None)
        listed = [location for kind, location in (targets() if callable(targets) else ()) if kind == "backup"]
        if listed:
            signs.append(f"{method}() lists {len(listed)} file(s) of the backup, first {listed[0]}")
    if signs:
        raise RuntimeError(
            f"«{name}»: this importer takes its files from the Hub backup ({'; '.join(signs)}), and a backup is never "
            "copied from itself. Build it with raw_files_from=origin, as origin_importers() does."
        )


# --- File names -------------------------------------------------------------------------

_DISPOSITION_STAR = re.compile(r"filename\*\s*=\s*([^;]+)", re.IGNORECASE)
_DISPOSITION_PLAIN = re.compile(r'filename\s*=\s*(?:"([^"]*)"|([^;]+))', re.IGNORECASE)
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-\d+/(\d+|\*)", re.IGNORECASE)


def safe_file_name(raw: Optional[str]) -> Optional[str]:
    """``raw`` reduced to one plain file name, or None when nothing usable is left.

    A server-provided name is untrusted: only its last path component is kept, without
    control characters or leading dots, so it can neither leave the source's folder nor
    hide in it.
    """
    if not raw:
        return None
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(character for character in name if character.isprintable()).strip().lstrip(".")
    return name[:200] or None


def filename_from_disposition(value: Optional[str]) -> Optional[str]:
    """The file name a ``Content-Disposition`` header gives, RFC 5987 ``filename*`` first."""
    if not value:
        return None
    star = _DISPOSITION_STAR.search(value)
    if star:
        charset, _, encoded = star.group(1).strip().strip('"').partition("''")
        if encoded:
            try:
                return safe_file_name(unquote(encoded, encoding=charset or "utf-8", errors="strict"))
            except (LookupError, UnicodeDecodeError):
                pass
    plain = _DISPOSITION_PLAIN.search(value)
    if plain:
        return safe_file_name(plain.group(1) if plain.group(1) is not None else plain.group(2).strip())
    return None


def name_from_url(url: Optional[str]) -> Optional[str]:
    """The last path segment of ``url`` that names a file rather than an endpoint."""
    if not url:
        return None
    for segment in reversed(urlparse(url).path.split("/")):
        if unquote(segment).lower() not in GENERIC_URL_SEGMENTS:
            return safe_file_name(unquote(segment))
    return None


def _url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def name_for_response(response, url: str) -> str:
    """The name a download is stored under: the server's, else one taken from the URL.

    Candidates in order: ``Content-Disposition``, the requested URL, the URL after
    redirects. The first that has an extension wins, then the first at all, then a key
    derived from the URL.
    """
    candidates = [
        filename_from_disposition(response.headers.get("Content-Disposition")),
        name_from_url(url),
        name_from_url(getattr(response, "url", None)),
    ]
    candidates = [candidate for candidate in candidates if candidate]
    with_suffix = [candidate for candidate in candidates if Path(candidate).suffix]
    return (with_suffix or candidates or [_url_key(url)])[0]


def sniff_suffix(path: Path) -> str:
    """An extension for an archive saved without one, from its first bytes; "" if unknown."""
    with open(path, "rb") as handle:
        head = handle.read(512)
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        return ".zip"
    if head.startswith(b"\x1f\x8b"):
        return ".gz"
    if head[257:262] == b"ustar":
        return ".tar"
    if head.startswith(b"BZh"):
        return ".bz2"
    if head.startswith(b"\xfd7zXZ\x00"):
        return ".xz"
    return ""


def with_sniffed_suffix(name: str, path: Path) -> str:
    """``name``, given an extension from the file's content when it has none."""
    return name if Path(name).suffix else name + sniff_suffix(path)


# --- Staging and the local caches --------------------------------------------------------


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, value: dict) -> None:
    _write_text(path, json.dumps(value, indent=1, sort_keys=True))


class HashCache:
    """sha256 digests of staged files, keyed by inode, size and mtime.

    A re-run then reads only what changed rather than every archive again. Hard links
    share an inode, so a file staged by linking is not read twice either.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries = _read_json(self.path)

    @staticmethod
    def _key(path: Path) -> str:
        status = Path(path).stat()
        return f"{status.st_dev}:{status.st_ino}:{status.st_size}:{status.st_mtime_ns}"

    def sha256(self, path: Path) -> str:
        key = self._key(path)
        cached = self.entries.get(key)
        if isinstance(cached, str) and re.fullmatch(r"[0-9a-f]{64}", cached):
            return cached
        digest = file_sha256(Path(path))
        self.entries[key] = digest
        return digest

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(self.path, self.entries)


def stage_file(source: Path, staging: Path, name: Optional[str] = None) -> Path:
    """Put ``source`` into ``staging`` as ``name`` by hard link, or by copy across filesystems.

    Linking costs no disk and no time, and leaves the original where the build expects
    it. A copy made on an earlier run is kept while its size and mtime still match.
    """
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"{source} is not a file")
    staging.mkdir(parents=True, exist_ok=True)
    destination = staging / (name or source.name)
    if destination.exists():
        if os.path.samefile(source, destination):
            return destination
        here, there = source.stat(), destination.stat()
        if (here.st_size, int(here.st_mtime)) == (there.st_size, int(there.st_mtime)):
            return destination
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        logger.info(f"Cannot hard-link {source} into {staging} (another filesystem?); copying it instead.")
        partial = destination.with_name(f".{destination.name}.part")
        shutil.copy2(source, partial)
        os.replace(partial, destination)
    return destination


def _downloads_state(staging: Path) -> dict:
    """``{url: file name}`` for the downloads completed into ``staging``."""
    return _read_json(staging / ".downloads.json")


def _record_download(staging: Path, url: str, name: str) -> None:
    state = _downloads_state(staging)
    state[url] = name
    _write_json(staging / ".downloads.json", state)


def _claim_name(staging: Path, url: str, candidate: str) -> str:
    """``candidate``, prefixed with a key of the URL if another URL's download has it."""
    taken = {name for other, name in _downloads_state(staging).items() if other != url}
    return f"{_url_key(url)[:8]}-{candidate}" if candidate in taken else candidate


def cache_dirs_for(importer) -> list[Path]:
    """Where the build may already hold completed downloads of this importer's URLs."""
    return [Path(importer.raw_dir), *(Path(importer.data_dir) / name for name in EXTRA_CACHE_DIRNAMES)]


def find_local_copy(url: str, staging: Path, cache_dirs) -> tuple[Optional[Path], Optional[str]]:
    """A complete copy of ``url`` already on disk, as ``(path, name)``.

    ``name`` is set when the copy is one of this backup's own downloads, and None when it
    is a blob in the build's ``datasets`` cache (see :func:`cached_blobs`), the newest
    one when there are several.
    """
    name = _downloads_state(staging).get(url)
    if name and (staging / name).is_file():
        return staging / name, name
    for directory in cache_dirs:
        blobs = cached_blobs(Path(directory), url)
        if blobs:
            return blobs[0], None
    return None, None


# --- Downloading -------------------------------------------------------------------------


def completeness_problem(path: Path, name: str) -> Optional[str]:
    """Why an archive whose size the server never disclosed looks cut short, or None.

    Only the formats whose end can be recognised are checked: a gzip stream must
    terminate, a zip must have its central directory, a tar its end-of-archive blocks.
    """
    lowered = name.lower()
    if lowered.endswith((".gz", ".tgz")):
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            with open(path, "rb") as handle:
                while not decompressor.eof:
                    chunk = handle.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    decompressor.decompress(chunk)
        except zlib.error as e:
            return f"the gzip stream is corrupt ({e})"
        return None if decompressor.eof else "the gzip stream ends before its last block"
    if lowered.endswith(".zip"):
        try:
            with zipfile.ZipFile(path) as archive:
                archive.infolist()
        except zipfile.BadZipFile as e:
            return f"the zip has no readable central directory ({e})"
        return None
    if lowered.endswith(".tar"):
        size = path.stat().st_size
        with open(path, "rb") as handle:
            handle.seek(max(0, size - 1024))
            tail = handle.read(1024)
        if size % 512 or len(tail) < 1024 or tail.strip(b"\0"):
            return "the tar archive has no end-of-archive blocks"
    return None


def _content_range(response) -> tuple[Optional[int], Optional[int]]:
    """``(first byte, total size)`` from a 206 answer's ``Content-Range``."""
    match = _CONTENT_RANGE.match(response.headers.get("Content-Range") or "")
    if not match:
        return None, None
    return int(match.group(1)), None if match.group(2) == "*" else int(match.group(2))


def download_unmodified(
    url: str,
    staging: Path,
    *,
    user_agent: Optional[str],
    timeout,
    attempts: int = 5,
    session=None,
    show_progress: bool = True,
    backoff: float = 10,
    sleep=time.sleep,
) -> tuple[Path, str]:
    """Download ``url`` into ``staging`` exactly as served; return ``(path, name)``.

    The body goes to a ``.part`` file, renamed only once complete, so a file that exists
    under its final name is a whole download. An interrupted attempt is resumed with a
    Range request, conditional on the file being unchanged (``If-Range``); a server that
    answers with the whole body instead restarts it from the first byte. Transfer
    compression is declined (``Accept-Encoding: identity``), so the bytes written are
    the file's. A download is complete when it matches the declared size, or, when no
    size was declared, when its archive format ends properly.

    Raises:
        RuntimeError: When every attempt failed, naming the last reason.
    """
    staging.mkdir(parents=True, exist_ok=True)
    key = _url_key(url)
    partial = staging / f".{key}.part"
    meta_path = staging / f".{key}.json"
    meta = _read_json(meta_path) if partial.exists() else {}
    owns_session = session is None
    session = session or requests.Session()
    last = None
    try:
        for attempt in range(1, attempts + 1):
            offset = partial.stat().st_size if partial.exists() and meta.get("name") else 0
            headers = {"Accept-Encoding": "identity"}
            if user_agent:
                headers["User-Agent"] = user_agent
            if offset:
                headers["Range"] = f"bytes={offset}-"
                if meta.get("validator"):
                    headers["If-Range"] = meta["validator"]
            try:
                with session.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as response:
                    if offset and response.status_code == 416:
                        partial.unlink(missing_ok=True)
                        raise RuntimeError("the server cannot resume from the partial copy (HTTP 416); starting over")
                    response.raise_for_status()
                    start, total = _content_range(response)
                    if response.status_code == 206 and start != offset:
                        partial.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"asked for the bytes from {offset}, the server sent them from {start}; starting over"
                        )
                    resumed = bool(offset) and response.status_code == 206
                    if not resumed:
                        total = int(response.headers.get("Content-Length") or 0) or None
                        meta = {
                            "url": url,
                            "name": name_for_response(response, url),
                            # An ETag only if strong: If-Range ignores a weak one.
                            "validator": next(
                                (
                                    value
                                    for value in (response.headers.get("ETag"), response.headers.get("Last-Modified"))
                                    if value and not value.startswith("W/")
                                ),
                                None,
                            ),
                        }
                        _write_json(meta_path, meta)
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        # The server compressed the transfer anyway: requests decodes it, so the
                        # declared length is not the file's. Completeness is checked below instead.
                        total = None
                    with (
                        open(partial, "ab" if resumed else "wb") as handle,
                        tqdm(
                            total=total,
                            initial=offset if resumed else 0,
                            unit="B",
                            unit_scale=True,
                            desc=meta.get("name") or key,
                            disable=not show_progress,
                            leave=False,
                        ) as progress,
                    ):
                        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                            handle.write(chunk)
                            progress.update(len(chunk))

                size = partial.stat().st_size
                if total is not None and size != total:
                    raise RuntimeError(f"stopped at {size} of {total} bytes")
                if not size:
                    raise RuntimeError("the server sent an empty body")
                name = meta.get("name") or key
                if total is None:
                    problem = completeness_problem(partial, name)
                    if problem:
                        raise RuntimeError(f"{problem}, and the server declared no size: the download was cut short")
                name = _claim_name(staging, url, with_sniffed_suffix(name, partial))
                final = staging / name
                os.replace(partial, final)
                meta_path.unlink(missing_ok=True)
                _record_download(staging, url, name)
                logger.info(f"Downloaded {name} ({naturalsize(size)}) from {url}.")
                return final, name
            except (requests.RequestException, OSError, RuntimeError) as e:
                last = f"{type(e).__name__}: {e}"
                logger.warning(f"Attempt {attempt}/{attempts} for {url} failed — {last}")
                if attempt < attempts:
                    sleep(backoff * attempt)
    finally:
        if owns_session:
            session.close()
    raise RuntimeError(f"Could not download {url} after {attempts} attempts. Last failure: {last}")


def remote_name(url: str, *, user_agent: Optional[str], timeout, session=None) -> Optional[str]:
    """The name the server gives ``url``, from a HEAD request; None if it does not answer."""
    try:
        response = (session or requests).head(
            url, allow_redirects=True, timeout=timeout, headers={"User-Agent": user_agent} if user_agent else {}
        )
    except requests.RequestException:
        return None
    return name_for_response(response, url) if response.ok else None


def obtain_url(
    url: str,
    staging: Path,
    *,
    user_agent: Optional[str],
    timeout,
    attempts: int = 5,
    cache_dirs=(),
    force: bool = False,
    session=None,
    show_progress: bool = True,
    name_timeout=30,
) -> BackupFile:
    """One URL's file in ``staging``: reused from disk when complete there, else downloaded.

    A blob from the build's cache has no name of its own, so the server is asked for it
    with one HEAD request (``name_timeout``), the URL supplying it when that fails.
    """
    staging.mkdir(parents=True, exist_ok=True)
    if force:
        (staging / f".{_url_key(url)}.part").unlink(missing_ok=True)
    else:
        found, name = find_local_copy(url, staging, cache_dirs)
        if found is not None and name is not None:
            logger.info(f"Reusing {name}, already copied from {url}.")
            return BackupFile(name, found, url, "download")
        if found is not None:
            name = remote_name(url, user_agent=user_agent, timeout=name_timeout, session=session) or name_from_url(url)
            name = _claim_name(staging, url, with_sniffed_suffix(name or _url_key(url), found))
            staged = stage_file(found, staging, name)
            _record_download(staging, url, name)
            logger.info(f"Reusing the build's download of {url} as {name}.")
            return BackupFile(name, staged, url, "download")
    path, name = download_unmodified(
        url, staging, user_agent=user_agent, timeout=timeout, attempts=attempts, session=session, show_progress=show_progress
    )
    return BackupFile(name, path, url, "download")


# --- What each source contributes -----------------------------------------------------


def backup_targets(importer) -> list[tuple[str, str]]:
    """The download targets a backup of this source copies: no mirror, no bundled sidecar.

    Same shape as ``download_targets``. A hand-downloaded archive configured for the
    source still shadows its URLs, exactly as in a build. Sidecars fetched from a URL
    are kept; a bundled one (FREPJ's crosswalk, the Tara Pacific class map) is
    planktonzilla's own file, not the publisher's.
    """
    sidecars = list(importer.sidecar_targets())
    targets = [target for target in importer.download_targets() if target[0] != "mirror" and target not in sidecars]
    return targets + [target for target in sidecars if target[0] == "url"]


def _repository_url(location) -> str:
    """A bundled file's public address: its path in the planktonzilla repository."""
    path = Path(location).resolve()
    try:
        relative = path.relative_to(Path(root).resolve())
    except ValueError:
        return f"{REPOSITORY_URL} ({path.name})"
    return f"{REPOSITORY_URL}/blob/main/{relative.as_posix()}"


def obtain_fairdata(importer, pid: str, staging: Path) -> BackupFile:
    """The Fairdata package of ``pid``: the one already in ``raw_dir``, or a fresh one.

    Resolution asks Fairdata to package the dataset, so it is skipped while the package
    is on disk. The fetch is the importer's own: its URL works for one download only.
    """
    package = Path(importer.raw_dir) / f"{pid}.zip"
    if importer.force_download or not package.is_file():
        url = resolve_fairdata_download_url(
            pid,
            api_base=importer.fairdata_api_base,
            timeout=importer.http_timeout,
            poll_attempts=importer.fairdata_poll_attempts,
            poll_interval=importer.fairdata_poll_interval,
            source_url=importer.source_url,
            user_agent=importer.http_user_agent,
        )
        package = importer._fetch_single_use(url)
    else:
        logger.info(f"Reusing the Fairdata package already at {package}.")
    staged = stage_file(package, staging, f"{pid}.zip")
    return BackupFile(staged.name, staged, importer.source_url or f"Fairdata dataset {pid}", "fairdata")


def collect_sidecars(importer, staging: Path, sidecars) -> list[BackupFile]:
    """The sidecar files this source fetches from a URL, obtained and verified by the importer."""
    fetched = [location for kind, location in sidecars if kind == "url"]
    if not fetched:
        return []
    bundled = {Path(location).resolve() for kind, location in sidecars if kind == "bundled"}
    origins = {
        entry["name"]: entry["url"]
        for entry in (getattr(importer, "SIDECAR_MANIFEST", None) or [])
        if "name" in entry and "url" in entry
    }
    files = []
    for _, path in sorted(importer.ensure_sidecars().items()):
        path = Path(path)
        if path.resolve() in bundled:
            continue
        staged = stage_file(path, staging)
        files.append(BackupFile(staged.name, staged, origins.get(path.name) or ", ".join(fetched), "sidecar"))
    return files


def collect_metadata_files(importer, staging: Path, files: list) -> list[BackupFile]:
    """The metadata files this source's importer keeps in the backup, built beside its ``files``."""
    if not isinstance(importer, MetadataExtractor):
        return []
    archives = [backup_file.local_path for backup_file in files]
    context = MetadataContext(importer, refresh=bool(getattr(importer, "force_download", False)))  # refresh=redownload
    return [
        BackupFile(name, path, origin, "sidecar")
        for name, path, origin in importer.backup_metadata_files(context, archives, staging)
    ]


# One definition for the packer here and the reader in the Tara Pacific importer: a vignette
# is found in a shard under exactly the name it was packed with.
safe_member_name = source_backup.shard_member_name


def _shard_plan(members: dict, max_bytes: int) -> list[list[str]]:
    """Sorted members cut into consecutive shards of about ``max_bytes`` each."""
    plan, current, used = [], [], 0
    for member in sorted(members):
        size = members[member].stat().st_size
        cost = 512 + -(-size // 512) * 512
        if current and used + cost > max_bytes:
            plan.append(current)
            current, used = [], 0
        current.append(member)
        used += cost
    if current:
        plan.append(current)
    return plan


def pack_shards(members: dict, staging: Path, *, prefix: str, max_bytes: int) -> list[Path]:
    """Pack ``{member name: file}`` into deterministic tar shards in ``staging``.

    Members are sorted and every one gets the same owner, mode and mtime, so the same
    files always give the same bytes and an unchanged source uploads nothing. The shards
    are rebuilt only when the plan changes: other members, sizes or mtimes.
    """
    staging.mkdir(parents=True, exist_ok=True)
    plan = _shard_plan(members, max_bytes)
    names = [f"{prefix}-{index:05d}-of-{len(plan):05d}.tar" for index in range(len(plan))]
    paths = [staging / name for name in names]
    described = [
        [[member, members[member].stat().st_size, members[member].stat().st_mtime_ns] for member in shard] for shard in plan
    ]
    fingerprint = hashlib.sha256(json.dumps([SHARD_LAYOUT, described]).encode("utf-8")).hexdigest()
    state_path = staging / f".{prefix}-shards.json"
    if _read_json(state_path).get("fingerprint") == fingerprint and all(path.is_file() for path in paths):
        logger.info(f"Reusing {len(paths)} tar shard(s) in {staging}: their content is unchanged.")
        return paths

    for stale in staging.glob(f"{prefix}-*-of-*.tar"):
        if stale.name not in names:
            stale.unlink()
    for path, shard in zip(paths, plan):
        partial = path.with_name(f".{path.name}.part")
        with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as tar:
            for member in shard:
                source = members[member]
                info = tarfile.TarInfo(member)
                info.size = source.stat().st_size
                info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = SHARD_MTIME, 0o644, 0, 0, "", ""
                with open(source, "rb") as handle:
                    tar.addfile(info, handle)
        os.replace(partial, path)
    _write_json(state_path, {"fingerprint": fingerprint, "shards": names})
    logger.info(f"Packed {len(members)} file(s) into {len(paths)} tar shard(s) in {staging}.")
    return paths


def manifest_origin(project_id) -> str:
    """Where a Tara Pacific manifest's rows come from: EcoTaxa's object query, without its paging."""
    return f"{ecotaxa_client.API_BASE}/object_set/{project_id}/query"


def _manifest_digests(importer) -> dict:
    """``{project id: sha256 of its manifest on disk}`` of a Tara Pacific source, None for a manifest that is absent."""
    paths = manifest_paths(importer.manifests_dir, importer.projects)
    return {project_id: file_sha256(path) if path.is_file() else None for project_id, path in zip(importer.projects, paths)}


def _remove_imagefolder_of_replaced_manifests(importer, before: dict) -> None:
    """Remove the build's imagefolder when the manifests on disk are no longer those of ``before``.

    The manifests live in the BUILD's ``data_dir``, beside the imagefolder that was laid
    out from them, and a build reuses that imagefolder on a count of its vignettes
    alone. A manifest paged again under ``refresh=redownload`` may give an object
    another class directory, or drop it: under the old imagefolder the next build would
    label that object by a manifest that is gone, and say nothing. So the two change
    together, by the rule ``pz_planktonzilla refresh=redownload`` applies itself: the
    imagefolder goes, and the next build lays it out again from the manifests on disk.
    Nothing is lost to this command, which under that setting takes no vignette from it.

    An imagefolder that holds no vignette was laid out from nothing and is left alone,
    as is one whose manifests came back byte for byte.

    Raises:
        RuntimeError: When the imagefolder cannot be removed, naming it and the remedy:
            a re-run would find the new manifests on disk and nothing left to compare.
    """
    after = _manifest_digests(importer)
    replaced = [project_id for project_id in after if after[project_id] != before[project_id]]
    imagefolder = Path(importer.imagefolder_dir)
    if not replaced or not (imagefolder.is_dir() and any(imagefolder.rglob(f"*{tara_pacific_layout.IMAGE_SUFFIX}"))):
        return
    projects = ", ".join(str(project_id) for project_id in replaced)
    try:
        shutil.rmtree(imagefolder)
    except OSError as e:
        raise RuntimeError(
            f"refresh=redownload replaced the manifest(s) of EcoTaxa project(s) {projects} in «{importer.manifests_dir}», "
            f"and the imagefolder «{imagefolder}», laid out from what was there before, could not be removed "
            f"({type(e).__name__}: {e}). Remove it by hand before the next build, which would otherwise reuse it."
        ) from e
    logger.warning(
        f"«{importer.SOURCE_NAME}»: refresh=redownload paged the manifest(s) of EcoTaxa project(s) {projects} again, and "
        f"what EcoTaxa serves now is not what this run found in «{importer.manifests_dir}». The imagefolder "
        f"«{imagefolder}» was laid out from what was there, so it was removed: the next build would have reused it, with "
        "its objects under the class directories of a manifest that is gone. That build now lays the imagefolder out "
        "again, from the manifests on disk."
    )


def collect_ecotaxa_source(importer, staging: Path, *, shard_max_bytes: int, redownload: bool = False) -> list[BackupFile]:
    """A Tara Pacific source: its EcoTaxa manifests, and every vignette they name, in shards.

    EcoTaxa serves no file for these projects. The vignettes are the vault's own files,
    copied unmodified; the manifests are the importer's TSV of each object's record, read
    page by page from EcoTaxa's API — planktonzilla's rendering, kept because the
    vignettes mean little without it, and labelled as such in the card. A vignette the
    build has already fetched into its imagefolder is taken from there: the importer
    writes the vault's bytes unchanged, only under another name. The rest, including
    objects whose taxon the build does not import, are fetched from the vault. The ones
    the vault does not serve, as many as ``ecotaxa_max_missing_images`` tolerates, are
    named in ``missing-vignettes.txt``, so the backup says what it lacks.

    An imagefolder built on the default route holds the vignettes of this very backup,
    which is harmless (packed again they give the same shards) but is not a copy from
    EcoTaxa. ``redownload`` takes no vignette from the imagefolder: every one the manifests
    name is fetched from the vault, unless an earlier run of this command already left
    it in ``staging``. The importer re-pages the manifests under the same setting, into
    the build's own ``data_dir``; when a manifest it brings is not the one that was
    there, the imagefolder laid out from the old one is removed, with a warning, for
    the next build to lay out again (:func:`_remove_imagefolder_of_replaced_manifests`).
    """
    before = _manifest_digests(importer) if redownload else None
    try:
        importer.ensure_sidecars()
    finally:
        # Also when the importer stopped at a later project: the manifests it had replaced by then are on disk.
        if redownload:
            _remove_imagefolder_of_replaced_manifests(importer, before)
    files = []
    for project_id, path in zip(importer.projects, manifest_paths(importer.manifests_dir, importer.projects)):
        staged = stage_file(path, staging)
        files.append(BackupFile(staged.name, staged, manifest_origin(project_id), "ecotaxa-manifest"))

    members, jobs, reused = {}, [], 0
    vault_dir = staging / ".vault"
    for row in importer.load_manifest():
        file_name = row.get("img_file_name")
        if not file_name:
            continue
        member = safe_member_name(file_name)
        if member in members:
            continue
        class_dir = importer.class_map.get(row.get("classif_id"))
        built = importer.imagefolder_dir / class_dir / tara_pacific_layout.image_file_name(row["objid"]) if class_dir else None
        if built is not None and built.is_file() and not redownload:
            members[member] = built
            reused += 1
            continue
        destination = vault_dir / member
        members[member] = destination
        if not destination.is_file():
            jobs.append((ecotaxa_client.vault_url(file_name), destination))

    failures = []
    if jobs:
        with requests.Session() as session:
            _, _, failures = ecotaxa_client.download_vault_images(
                jobs,
                session=session,
                user_agent=importer.http_user_agent,
                workers=importer.ecotaxa_image_workers,
                timeout=importer.ecotaxa_image_timeout,
                retries=importer.max_download_retries,
                show_progress=importer.show_progress,
                desc=f"{importer.SOURCE_NAME} vignettes",
            )
        if len(failures) > importer.ecotaxa_max_missing_images:
            raise RuntimeError(
                f"{len(failures)} vignette(s) could not be fetched, more than ecotaxa_max_missing_images="
                f"{importer.ecotaxa_max_missing_images} allows; first: {failures[0]}. Re-run: the fetch resumes."
            )
    missing = sorted(member for member, path in members.items() if not path.is_file())
    members = {member: path for member, path in members.items() if path.is_file()}
    if not members:
        raise RuntimeError("the manifests name no vignette that could be obtained")
    logger.info(
        f"«{importer.SOURCE_NAME}»: {len(members)} vignette(s), {reused} taken from the imagefolder, "
        f"{len(jobs) - len(failures)} from the vault, {len(missing)} missing."
    )
    shards = pack_shards(members, staging, prefix="vignettes", max_bytes=shard_max_bytes)
    files.extend(BackupFile(shard.name, shard, ecotaxa_client.VAULT_BASE, "ecotaxa-vault") for shard in shards)
    listing = staging / MISSING_VIGNETTES_NAME
    if missing:
        _write_text(listing, "".join(f"{member}\n" for member in missing))
        files.append(BackupFile(listing.name, listing, ecotaxa_client.VAULT_BASE, "ecotaxa-missing"))
    else:
        listing.unlink(missing_ok=True)
    return files


def collect_source(
    entry,
    importer,
    staging: Path,
    *,
    timeout,
    attempts: int = 5,
    shard_max_bytes: int = 2_000_000_000,
    session=None,
    name_timeout=30,
) -> list[BackupFile]:
    """Every file of one source, staged under ``staging``, unmodified."""
    name = entry["name"]
    refuse_backup_route(name, importer)
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    if isinstance(importer, TaraPacificDatasetImporter):
        files = collect_ecotaxa_source(
            importer,
            staging,
            shard_max_bytes=shard_max_bytes,
            # `refresh=redownload`, as the importer was handed it.
            redownload=bool(getattr(importer, "force_download", False)),
        )
    else:
        files = []
        sidecars = list(importer.sidecar_targets())
        for kind, location in importer.download_targets():
            if kind == "mirror" or (kind, location) in sidecars:
                continue
            if kind == "url":
                files.append(
                    obtain_url(
                        location,
                        staging,
                        user_agent=importer.http_user_agent,
                        timeout=timeout,
                        attempts=attempts,
                        cache_dirs=cache_dirs_for(importer),
                        force=importer.force_download,
                        session=session,
                        show_progress=importer.show_progress,
                        name_timeout=name_timeout,
                    )
                )
            elif kind == "file":
                staged = stage_file(Path(location), staging)
                files.append(
                    BackupFile(staged.name, staged, importer.manual_download_url or importer.source_url or "", "manual")
                )
            elif kind == "fairdata":
                files.append(obtain_fairdata(importer, location, staging))
            elif kind == "bundled":
                staged = stage_file(Path(location), staging)
                files.append(BackupFile(staged.name, staged, _repository_url(location), "bundled"))
            else:
                raise ValueError(f"«{name}»: unknown download target kind {kind!r} for {location}")
        files.extend(collect_sidecars(importer, staging, sidecars))
        files.extend(collect_metadata_files(importer, staging, files))

    seen = {}
    for backup_file in files:
        if backup_file.name in seen:
            raise RuntimeError(
                f"«{name}»: two files would be stored as {backup_file.name!r} "
                f"({seen[backup_file.name]} and {backup_file.origin})"
            )
        seen[backup_file.name] = backup_file.origin
    return files


# --- The Hub ------------------------------------------------------------------------------


def git_blob_sha1(path: Path) -> str:
    """The git object id of a file: how the Hub identifies one that is not in LFS."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {Path(path).stat().st_size}\0".encode())
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lfs_sha256(entry) -> Optional[str]:
    lfs = getattr(entry, "lfs", None)
    if not lfs:
        return None
    return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)


def same_on_hub(backup_file: BackupFile, entry) -> bool:
    """Whether the Hub's ``entry`` already holds exactly this file's bytes."""
    if entry is None or getattr(entry, "size", None) != backup_file.size:
        return False
    sha256 = _lfs_sha256(entry)
    if sha256:
        return sha256 == backup_file.sha256
    blob_id = getattr(entry, "blob_id", None)
    return bool(blob_id) and blob_id == git_blob_sha1(backup_file.local_path)


def remote_tree(api, repo_id: str, folder: Optional[str], *, token, recursive: bool = True) -> dict:
    """``{path: file entry}`` of what the Hub holds under ``folder`` (the root when None)."""
    try:
        entries = api.list_repo_tree(repo_id, path_in_repo=folder, recursive=recursive, repo_type="dataset", token=token)
        return {entry.path: entry for entry in entries if hasattr(entry, "blob_id")}
    except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
        return {}


def _batches(files: list, max_bytes: int) -> list[list]:
    batches, current, used = [], [], 0
    for backup_file in files:
        if current and used + backup_file.size > max_bytes:
            batches.append(current)
            current, used = [], 0
        current.append(backup_file)
        used += backup_file.size
    if current:
        batches.append(current)
    return batches


def sync_source(api, repo_id: str, source: str, files: list, *, token, commit_max_bytes: int) -> list[str]:
    """Make the Hub's ``source/`` folder hold exactly ``files``; return the commits made.

    Files the Hub already holds with the same content are left alone, and files it holds
    that this run did not produce are deleted, in the last commit. A source larger than
    ``commit_max_bytes`` is uploaded in several commits, so an interruption loses at most
    one of them.
    """
    remote = remote_tree(api, repo_id, source, token=token)
    wanted = {f"{source}/{backup_file.name}": backup_file for backup_file in files}
    additions = [backup_file for path, backup_file in sorted(wanted.items()) if not same_on_hub(backup_file, remote.get(path))]
    deletions = sorted(set(remote) - set(wanted))
    if not additions and not deletions:
        logger.info(f"«{source}»: the Hub already holds these {len(files)} file(s); nothing to upload.")
        return []

    batches = _batches(additions, commit_max_bytes) or [[]]
    commits = []
    for index, batch in enumerate(batches, 1):
        operations = [
            CommitOperationAdd(path_in_repo=f"{source}/{backup_file.name}", path_or_fileobj=str(backup_file.local_path))
            for backup_file in batch
        ]
        if index == len(batches):
            operations += [CommitOperationDelete(path_in_repo=path) for path in deletions]
        volume = naturalsize(sum(backup_file.size for backup_file in batch))
        message = f"{source}: {len(batch)} file(s), {volume}"
        if index == len(batches) and deletions:
            message += f"; remove {len(deletions)} file(s) the source no longer has"
        if len(batches) > 1:
            message += f" (part {index} of {len(batches)})"
        info = api.create_commit(
            repo_id=repo_id, repo_type="dataset", operations=operations, commit_message=message, token=token
        )
        commits.append(info.oid)
        logger.info(f"«{source}»: committed {message} as {info.oid[:12]}.")
    return commits


def sync_root_files(api, repo_id: str, contents: dict, *, token) -> Optional[str]:
    """Upload the root files in ``contents`` (``{name: bytes}``) that differ from the Hub's."""
    remote = remote_tree(api, repo_id, None, token=token, recursive=False)
    changed = []
    for name, data in sorted(contents.items()):
        entry = remote.get(name)
        blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        if entry is None or getattr(entry, "blob_id", None) != blob_id:
            changed.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=data))
    if not changed:
        logger.info("The card and the manifest on the Hub are up to date.")
        return None
    names = ", ".join(operation.path_in_repo for operation in changed)
    info = api.create_commit(
        repo_id=repo_id, repo_type="dataset", operations=changed, commit_message=f"Update {names}", token=token
    )
    return info.oid


def ensure_repo(api, repo_id: str, *, private: bool, token) -> None:
    """Create the dataset repo if it does not exist; report the settings that decide who can read it.

    An existing repo's visibility is never changed here. A build reads the backup
    authenticated (``raw_files_from``), so a gated or private repo serves it all the
    same, but only to the accounts it admits: both are reported, since everyone else's
    build downloads from the publishers instead, or stops when it was told to read the
    backup alone (``raw_files_from=backup_only``).
    """
    try:
        info = api.repo_info(repo_id, repo_type="dataset", token=token)
    except GatedRepoError:  # a subclass of the next one, and a repo that exists: never a reason to create
        raise
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True, token=token)
        info = api.repo_info(repo_id, repo_type="dataset", token=token)
    # A renamed repo answers at its old name, but creating that name (which create_repo would do, exist_ok
    # or not) makes an empty repo there and takes the redirection away from every build that uses it.
    current = getattr(info, "id", None)
    if current and current.lower() != repo_id.lower():
        raise ValueError(f"{repo_id} is now called {current}: run again with repo_id={current}.")
    if bool(getattr(info, "private", False)) != bool(private):
        wanted = "private" if private else "public"
        actual = "private" if info.private else "public"
        logger.warning(f"{repo_id} is {actual}, not {wanted} as configured. Its visibility is left as it is.")
    if getattr(info, "gated", False):
        logger.warning(
            f"{repo_id} is gated ({info.gated}): it serves a build (raw_files_from) only for an account that was "
            "granted access, through its token; any other build falls back to the publishers, or stops under "
            "raw_files_from=backup_only."
        )


def read_remote_manifest(api, repo_id: str, *, token) -> dict:
    """The manifest the Hub holds NOW, or {} when the repo or the file does not exist yet.

    A run merges its sources into what this returns and uploads the result, so a wrong
    answer here costs the other sources their records. Two things keep it right:

    * It is read at the head COMMIT, not at the branch. Asked for a branch, the client
      answers a failed request with the copy an earlier run left in its cache, which is
      the manifest as it was before that run's upload. At a commit the cache can only
      hold that commit's file. The commit comes from ``repo_info``, which fails loudly.
    * Only the Hub saying so means "not there yet". The client raises a subclass of
      ``EntryNotFoundError`` for a network failure too (nothing cached, nobody
      answering), and an empty manifest in its place would make the run upload one that
      holds its own sources only. Whatever is not the Hub's own "no such file" (or "no
      such repo", before the first run creates it) propagates: so does a gated repo's
      refusal, which the client raises as a kind of "no such repo".

    For the same reason a manifest that IS there is never read as an empty one. The
    local manifest of a staging-only run may be read leniently (:func:`_read_json`):
    this one may not.

    Raises:
        OSError: If the copy the client returned cannot be opened.
        RuntimeError: If it is not valid JSON, not a JSON object, or holds a ``sources``
            that is not one (a hand edit, which the merge would take for no source at
            all, or fail on after the uploads); the message names the repo, the commit
            and the copy that was read.
    """
    try:
        head = api.repo_info(repo_id, repo_type="dataset", token=token).sha
    except GatedRepoError:
        raise
    except RepositoryNotFoundError:
        return {}
    try:
        path = api.hf_hub_download(repo_id, MANIFEST_NAME, repo_type="dataset", revision=head, token=token)
    except RemoteEntryNotFoundError:
        return {}
    problem = cause = None
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:  # bytes that are not UTF-8 text, or text that is not JSON
        problem, cause = f"it is not valid JSON ({e})", e
    else:
        if not isinstance(manifest, dict):
            problem = "it is valid JSON but not an object"
        elif "sources" in manifest and not isinstance(manifest["sources"], dict):
            problem = 'its "sources" is not a JSON object of one record per source'
        else:
            return manifest
    raise RuntimeError(
        f"The manifest of {repo_id} at commit {head} cannot be used: {problem}. It was read from {path}. A run merges "
        "its sources into that manifest and uploads the result, so with this one the card and the manifest would lose "
        f"every other source: nothing was uploaded. Restore {MANIFEST_NAME} on the Hub from the repo's history, or "
        "delete that local copy if it alone is damaged, and run again."
    ) from cause


# --- Manifest and card ---------------------------------------------------------------


def source_record(entry, importer, files: list, *, retrieved: str, note: Optional[str]) -> dict:
    """What the manifest records about one source: its metadata and its files."""
    name = entry["name"]
    known = constants.DATASET_LICENSES.get(name, {})
    return {
        "title": importer.human_readable_name,
        "landing_page": importer.source_url,
        "license": known.get("license") or importer.license,
        "license_url": known.get("license_url"),
        "citation_apa": " ".join((importer.citation_apa or "").split()),
        "citation_bibtex": (importer.citation_bibtex or "").strip(),
        "retrieved": retrieved,
        "note": note,
        "files": [
            {
                "path": f"{name}/{backup_file.name}",
                "size": backup_file.size,
                "sha256": backup_file.sha256,
                "origin": backup_file.origin,
                "route": backup_file.route,
            }
            for backup_file in files
        ],
    }


def merge_manifest(existing: dict, records: dict, *, repo_id: str, updated: str, order=()) -> dict:
    """``existing`` with this run's ``records`` replacing those sources' entries.

    Sources are listed in ``order`` (the registry's), any others after them, sorted, so
    the same content always serialises to the same bytes. ``updated`` is kept from
    ``existing`` when no source's entry changed: a run that finds nothing new leaves the
    manifest, and so the repo, untouched.
    """
    existing = existing if isinstance(existing, dict) else {}
    before = {name: record for name, record in (existing.get("sources") or {}).items() if isinstance(record, dict)}
    merged = {**before, **records}
    names = [name for name in order if name in merged] + sorted(name for name in merged if name not in order)
    if merged == before and existing.get("updated"):
        updated = existing["updated"]
    return {
        "format": MANIFEST_FORMAT,
        "repo_id": repo_id,
        "updated": updated,
        "generated_by": f"pz_backup_sources, {REPOSITORY_URL}",
        "sources": {name: merged[name] for name in names},
    }


def _cell(text) -> str:
    """Text made safe for one Markdown table cell."""
    return " ".join(str(text or "").split()).replace("|", "\\|")


def _recorded_files(record: dict) -> list:
    """The file entries of a manifest record, read as this command writes them: a list of objects.

    A hand edit of the manifest on the Hub can leave anything there (null, a string, a
    number, a list of nulls). The card and the comparison with this run's files read
    such a record as one without a file, so the run, whose uploads are done by then,
    goes on to its pins report, which names the record and says how to correct it.
    """
    files = record.get("files")
    return [item for item in files if isinstance(item, dict)] if isinstance(files, list) else []


def provenance_text(record: dict) -> str:
    """One sentence on where a source's files came from, from their routes."""
    by_route = {}
    for item in _recorded_files(record):
        by_route.setdefault(item.get("route"), []).append(item)
    parts = []
    downloads = sorted({item.get("origin") for item in by_route.get("download", []) if item.get("origin")})
    if len(downloads) == 1:
        parts.append(f"Downloaded from {downloads[0]}")
    elif downloads:
        parts.append(f"Downloaded from {len(downloads)} URLs (see Files)")
    if "fairdata" in by_route:
        parts.append("The package the Fairdata Download API builds for this dataset")
    if "manual" in by_route:
        origin = by_route["manual"][0].get("origin")
        parts.append(f"A copy downloaded by hand from {origin}" if origin else "A copy downloaded by hand")
    if "bundled" in by_route:
        parts.append("The copy bundled in the planktonzilla repository, not the publisher's original")
    if "sidecar" in by_route:
        hosts = sorted({urlparse(item.get("origin") or "").netloc or "?" for item in by_route["sidecar"]})
        parts.append(f"plus {len(by_route['sidecar'])} table(s) from {', '.join(hosts)}")
    if "ecotaxa-manifest" in by_route:
        projects = [
            re.search(r"/(?:object_set|projects)/(\d+)", item.get("origin") or "") for item in by_route["ecotaxa-manifest"]
        ]
        projects = [match.group(1) for match in projects if match]
        vignettes = (
            f"every vignette the EcoTaxa vault served (those it did not are listed in {MISSING_VIGNETTES_NAME})"
            if "ecotaxa-missing" in by_route
            else "every vignette, as the EcoTaxa vault serves it"
        )
        parts.append(
            f"EcoTaxa project(s) {', '.join(projects) or '?'}, which serve no download file: {vignettes}, in tar shards "
            "whose member names are the vault paths; and the per-object records, read from EcoTaxa's API and written "
            "as TSV by planktonzilla (its rendering, not a publisher file)"
        )
    text = "; ".join(parts) or "Not recorded"
    if record.get("landing_page"):
        text += f". Landing page: {record['landing_page']}"
    if record.get("retrieved"):
        text += f". Retrieved {record['retrieved']}"
    return text + "."


def render_card(manifest: dict, *, repo_id: str, order=(), notes=None) -> str:
    """The dataset card: front matter, the sources table, files, notes and BibTeX.

    ``order`` lists source names in the order to show them (the registry's); sources the
    manifest holds beyond it follow, sorted. ``notes`` (``{name: text}``) override the
    notes recorded in the manifest.
    """
    sources = manifest.get("sources") or {}
    names = [name for name in order if name in sources] + sorted(name for name in sources if name not in order)
    notes = notes or {}
    licenses = sorted({sources[name].get("license") for name in names if sources[name].get("license")})
    lines = ["---"]
    lines += ["license:", *(f"- {license_id}" for license_id in licenses)] if licenses else ["license: other"]
    lines += [
        "pretty_name: Raw plankton datasets",
        "viewer: false",
        "tags:",
        "- plankton",
        "- biology",
        "- image-classification",
    ]
    lines += ["---", "", "# Raw plankton datasets", ""]
    # One list item is one line of the card; a paragraph split over several literals is
    # parenthesized, so it reads as one item.
    lines += [
        (
            f"Copies of the public plankton image datasets that [planktonzilla]({REPOSITORY_URL}) builds on, one folder "
            "per source. Each file is the one its publisher serves, byte for byte, unless the table or a note below says "
            "otherwise. The copies keep these datasets available when a publisher's server is down or a dataset moves."
        ),
        "",
        (
            "This collection adds no terms of its own: each dataset keeps its license, given in the table. Cite the "
            "original publication of every dataset you use."
        ),
        "",
        "## Sources",
        "",
        "| Dataset | Files | Provenance | License | Citation |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in names:
        record = sources[name]
        files = _recorded_files(record)
        total = sum(int(item.get("size") or 0) for item in files)
        dataset = f"**{_cell(name)}**" + (f"<br>{_cell(record.get('title'))}" if record.get("title") else "")
        count = f"{len(files)} file{'s' if len(files) != 1 else ''}, {naturalsize(total)}"
        provenance = provenance_text(record)
        if notes.get(name) or record.get("note"):
            provenance += " See the notes."
        license_id = record.get("license") or "not recorded"
        license_cell = f"[{_cell(license_id)}]({record['license_url']})" if record.get("license_url") else _cell(license_id)
        lines.append(f"| {dataset} | {count} | {_cell(provenance)} | {license_cell} | {_cell(record.get('citation_apa'))} |")

    lines += ["", "## Files", "", "| File | Bytes | sha256 | Origin |", "| --- | ---: | --- | --- |"]
    for name in names:
        for item in _recorded_files(sources[name]):
            path = item.get("path") or ""
            link = f"https://huggingface.co/datasets/{repo_id}/blob/main/{quote(path)}"
            lines.append(
                f"| [`{_cell(path)}`]({link}) | {int(item.get('size') or 0):,} | `{_cell(item.get('sha256'))}` "
                f"| {_cell(item.get('origin'))} |"
            )

    noted = [(name, notes.get(name) or sources[name].get("note")) for name in names]
    noted = [(name, text) for name, text in noted if text]
    if noted:
        lines += ["", "## Notes", ""]
        lines += [f"- **{name}**: {' '.join(str(text).split())}" for name, text in noted]

    lines += ["", "## Citations", ""]
    for name in names:
        bibtex = sources[name].get("citation_bibtex")
        if bibtex:
            lines += [f"<details><summary>{name}</summary>", "", "```bibtex", bibtex, "```", "", "</details>", ""]

    lines += [
        "## How this collection is made",
        "",
        (
            f"`pz_backup_sources`, in [planktonzilla]({REPOSITORY_URL}), composes each source's importer from the "
            "configuration the build uses, and copies, unmodified, the files a build of that source downloads from "
            "its publisher. "
            f"[`{MANIFEST_NAME}`](https://huggingface.co/datasets/{repo_id}/blob/main/{MANIFEST_NAME}) lists every file "
            "with its size, sha256 and origin. A file the Hub already holds with the same content is never uploaded "
            "again, so a new commit in a source's folder means one of its files changed."
        ),
        "",
    ]
    return "\n".join(lines)


# --- The run -------------------------------------------------------------------------------


def _notes(cfg) -> dict:
    notes = cfg.get("notes") or {}
    if not isinstance(notes, dict):
        notes = OmegaConf.to_container(notes, resolve=True) or {}
    return {str(name): str(text) for name, text in notes.items() if text}


def _probe_source(entry, importer, cfg) -> list[ProbeResult]:
    """Probe every target a backup of this source copies, without downloading anything."""
    refuse_backup_route(entry["name"], importer)
    staging = Path(cfg.staging_dir) / entry["name"]
    results = []
    with requests.Session() as session:
        for kind, location in backup_targets(importer):
            if kind == "url" and not importer.force_download:
                found, _ = find_local_copy(location, staging, cache_dirs_for(importer))
                if found is not None:
                    detail = f"already on disk ({naturalsize(found.stat().st_size)}): nothing to download"
                    results.append(ProbeResult(kind="url", location=location, ok=True, detail=detail))
                    continue
            if kind == "url":
                results.append(
                    probe_url(location, timeout=cfg.check_timeout, session=session, user_agent=importer.http_user_agent)
                )
            elif kind == "fairdata":
                package = Path(importer.raw_dir) / f"{location}.zip"
                if package.is_file() and not importer.force_download:
                    detail = f"package already on disk ({naturalsize(package.stat().st_size)}): nothing to download"
                    results.append(ProbeResult(kind="fairdata", location=location, ok=True, detail=detail))
                    continue
                results.append(
                    probe_fairdata_package(
                        location,
                        api_base=importer.fairdata_api_base,
                        timeout=cfg.check_timeout,
                        session=session,
                        user_agent=importer.http_user_agent,
                    )
                )
            else:
                results.append(probe_local_file(location, kind=kind))
        if isinstance(importer, MetadataExtractor):
            for url, file_name in importer.backup_metadata_urls():
                cached = importer.metadata_cache_dir / file_name
                if cached.is_file() and not importer.force_download:
                    detail = f"already on disk ({naturalsize(cached.stat().st_size)}): nothing to download"
                    results.append(ProbeResult(kind="url", location=url, ok=True, detail=detail))
                    continue
                timeout = max(cfg.check_timeout, METADATA_PROBE_TIMEOUT)
                results.append(probe_url(url, timeout=timeout, session=session, user_agent=importer.http_user_agent))
    return results


def plan_backup(importers, cfg, *, api=None) -> list[str]:
    """``dry_run=true``: report what each source would contribute; return the problems.

    Nothing is downloaded or uploaded. Each URL is probed as the download identifies
    itself, unless a complete copy is already on disk.
    """
    api = api or HfApi()
    # Cleaned as the client cleans a token it finds itself (``source_backup.clean_token``), and not quoted.
    given = cfg.get("hf_token")
    token = source_backup.clean_token(given)
    try:
        info = api.repo_info(cfg.repo_id, repo_type="dataset", token=token)
        visibility = "private" if getattr(info, "private", False) else "public"
        gated = f", gated ({info.gated})" if getattr(info, "gated", False) else ""
        logger.info(f"Target {cfg.repo_id}: exists, {visibility}{gated}.")
    except RepositoryNotFoundError:
        wanted = "private" if cfg.push_as_private else "public"
        logger.info(f"Target {cfg.repo_id}: does not exist, or this token cannot see it. A real run creates it, {wanted}.")
    except Exception as e:  # a dry run reports, it does not stop on the Hub being unreachable
        logger.warning(f"Target {cfg.repo_id}: could not be checked ({source_backup.hub_error_text(e, (given, token))}).")

    problems, total = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(importers)))) as executor:
        probed = list(executor.map(lambda item: _probe_source(item[0], item[1], cfg), importers))
    for (entry, importer), results in zip(importers, probed):
        name = entry["name"]
        logger.info(f"╰─ {name}")
        if isinstance(importer, TaraPacificDatasetImporter) and getattr(importer, "force_download", False):
            logger.info("   vignettes: every one fetched from the vault (refresh=redownload takes none from the imagefolder)")
        elif isinstance(importer, TaraPacificDatasetImporter):
            logger.info("   vignettes: taken from the build's imagefolder where it holds them, the rest fetched from the vault")
        for result in results:
            mark = "ok " if result.ok else "FAIL"
            size = f", {naturalsize(result.size)}" if result.size else ""
            logger.info(f"   {mark} {result.kind:8s} {result.location} — {result.detail}{size}")
            if result.warning:
                logger.warning(f"   {result.location}: {result.warning}")
            if not result.ok:
                problems.append(f"{name}: {result.location} — {result.detail}")
            total += result.size or 0
        if not results:
            problems.append(f"{name}: no file to back up")
    logger.info(f"Would download at most {naturalsize(total)} (sizes the servers disclose; files already on disk excluded).")
    return problems


# --- The pins ------------------------------------------------------------------------------
#
# A build does not read the backup's branch: it reads the files named in a pins file
# (``source_backup``), each at one commit, by size and sha256. A run that changes the
# backup therefore changes nothing for a build until the pins are derived again from the
# manifest it uploaded, which is what ``update_pins=true`` does.

# Quoted: zsh, the default shell on macOS, reads bare brackets as a pattern and refuses the line.
REFRESH_PINS_COMMAND = "pz_backup_sources 'sources=[]' update_pins=true"
# The ``repo_id`` of configs/backup_sources.yaml, which is the repo that command works on as it stands. A run on
# another repo is told to name it: pasted without it, the command would derive the default repo's pins.
DEFAULT_REPO_ID = "project-oceania/raw-plankton-datasets"


def refuse_unusable_settings(cfg) -> None:
    """Reject, before anything is composed or fetched, the settings this command cannot honour.

    Raises:
        ValueError: For a ``raw_files_from`` other than ``origin``, for a
            ``dataset_import`` node on the run (named by its keys, never their values:
            one may be a token), for ``update_pins`` on a run that makes no commit to
            pin, and for a ``pins_path`` that names a directory (found out otherwise
            at the end of the run, after every upload).
    """
    route = cfg.get("raw_files_from")
    if route not in (None, "origin"):
        raise ValueError(
            f"pz_backup_sources copies every source from its publisher: raw_files_from={route!r} cannot be honoured, "
            "because a backup is never copied from itself. Leave it unset (the importers are built with "
            "raw_files_from=origin whatever the configuration says)."
        )
    # No such node is in the tool's own config, as in no build command's: one appears when an importer's setting is
    # typed on the command line (+dataset_import.<key>=<value>, the form Hydra suggests for the plain key). It
    # composes without a word, and no importer is built from it: each is composed from its own source's block.
    node = cfg.get("dataset_import")
    if node is not None:
        keys = [f"dataset_import.{key}" for key in node] if isinstance(node, DictConfig) else []
        more = f", +{len(keys) - 3} more" if len(keys) > 3 else ""
        found = f" ({', '.join(keys[:3])}{more})" if keys else ""
        raise ValueError(
            f"The configuration of this run holds a `dataset_import` node{found}, which pz_backup_sources does not "
            "read: it composes every source's importer from that source's own overrides, so a setting typed as "
            "+dataset_import.<key>=<value> on its command line changes nothing. There is no route to choose: the "
            "importers always take their raw files from the publishers (raw_files_from=origin), whatever the "
            "configuration says. Any other setting of the importers goes, spelled dataset_import.<key>=<value>, inside "
            "import_overrides=[...] (for every source) or inside the extra_overrides of a registry entry (for that "
            "source). The account the run reads and writes the Hub with is its hf_token: HF_TOKEN unless the command "
            "line sets it, else the login `hf auth login` saved."
        )
    if cfg.get("update_pins", False) and cfg.dry_run:
        raise ValueError(
            "update_pins=true cannot go with dry_run=true: a dry run uploads nothing, so there is no commit to pin."
        )
    if cfg.get("update_pins", False) and not cfg.push_to_hub:
        raise ValueError(
            "update_pins=true cannot go with push_to_hub=false: the pins name a commit of the Hub repo, and a run that "
            "only stages files makes none."
        )
    pins_path = cfg.get("pins_path")
    if pins_path and Path(pins_path).is_dir():
        raise ValueError(
            f"pins_path={pins_path} is a directory. It names the pins FILE this run compares the backup with, and the "
            f"one update_pins=true writes: give it a file, e.g. pins_path={Path(pins_path) / 'raw_backup_pins.json'}."
        )


def _listed(names) -> str:
    """Up to five names, and how many more there are: a line of a log, not a register."""
    names = list(names)
    return ", ".join(names[:5]) + (f", +{len(names) - 5} more" if len(names) > 5 else "")


def pins_differences(committed: dict, derived: dict) -> list[str]:
    """How ``derived`` differs from ``committed`` in what a build reads; empty when the pins are current.

    The revision is left out on purpose: a commit that touches only the card moves it
    and changes no file, so pins naming the older commit serve the very same bytes.
    """
    if committed["repo_id"] != derived["repo_id"]:
        return [f"they name {committed['repo_id']}, and this backup is {derived['repo_id']}"]
    before, after = committed["sources"], derived["sources"]
    differences = []
    added = [name for name in after if name not in before]
    removed = [name for name in before if name not in after]
    changed = [name for name in after if name in before and after[name] != before[name]]
    if added:
        differences.append(f"{len(added)} source(s) of the backup are not in them ({_listed(added)})")
    if removed:
        differences.append(f"{len(removed)} source(s) they describe are no longer in the backup ({_listed(removed)})")
    if changed:
        differences.append(f"the files of {len(changed)} source(s) changed ({_listed(changed)})")
    return differences


def pins_changes(committed: dict, derived: dict, *, collected=()) -> list[str]:
    """What writing ``derived`` over ``committed`` changes in what a build reads, as lines to log; empty when nothing.

    The pins are all a build trusts a file by, and a refresh takes them from whatever
    the Hub holds: a file somebody replaced there, with its record in the manifest, is
    pinned like any other. So every file of a source both pins describe is told on a
    line of its own, and none is summed up, since one replaced digest among many is
    exactly what a reader has to be able to see: the files whose size or sha256
    changed, those that appeared, those that vanished, and those kept under another
    address or route, which is what a build looks a file up by. A source that comes or
    goes whole replaces no file of another, and is one line.

    Each source says whether this run backed it up itself (``collected``: its files
    were collected and hashed on this machine) or took its record as the manifest on
    the Hub held it, which is then all there is to vouch for it. Names are written as
    data (``repr``): they come from that manifest, and one holding a line break must
    not start a line here. The revision is left out, as in :func:`pins_differences`.
    """
    lines = []
    if committed["repo_id"] != derived["repo_id"]:
        lines.append(f"  the repo: {committed['repo_id']!r} -> {derived['repo_id']!r}")
    before, after = committed["sources"], derived["sources"]
    for name, entries in after.items():
        how = (
            "backed up by this run (its files were collected and hashed here)"
            if name in collected
            else "NOT backed up by this run (its record is the manifest's, as it was found on the Hub)"
        )
        if name not in before:
            lines.append(f"  {name!r}, {how}: new in the pins, with {len(entries)} file(s).")
            continue
        old = {entry["path"]: entry for entry in before[name]}
        found = []
        for entry in entries:
            path, was = entry["path"], old.get(entry["path"])
            now = f"{entry['size']} bytes, sha256 {entry['sha256'][:16]}…"
            if was is None:
                found.append(f"    appeared: {path!r} ({now})")
            elif (was["size"], was["sha256"]) != (entry["size"], entry["sha256"]):
                found.append(f"    changed:  {path!r}: {was['size']} bytes, sha256 {was['sha256'][:16]}… -> {now}")
            elif was != entry:
                route = [f"route {was['route']!r} -> {entry['route']!r}"] if was["route"] != entry["route"] else []
                origin = ["another origin"] if was["origin"] != entry["origin"] else []
                found.append(f"    kept, recorded otherwise: {path!r} ({'; '.join(route + origin)})")
        paths = {entry["path"] for entry in entries}
        found += [
            f"    vanished: {path!r} ({was['size']} bytes, sha256 {was['sha256'][:16]}…)"
            for path, was in old.items()
            if path not in paths
        ]
        if found:
            lines += [f"  {name!r}, {how}:", *found]
    lines += [
        f"  {name!r}: no longer in the pins, with the {len(entries)} file(s) they named for it."
        for name, entries in before.items()
        if name not in after
    ]
    return lines


def hand_supplied_files(pins: dict) -> dict[str, list[str]]:
    """``{source: [path, ...]}`` for the files of ``pins`` that reached the backup as a copy supplied by hand.

    A source backed up while ``manual_download_local_file_names`` named an archive is
    recorded with that archive in place of the publisher's download, by the route
    ``manual``: the hand-supplied copy shadows the download here as it does in a build.
    A build never takes such a file from the backup. It finds a file there by the
    address its publisher serves it at (``SourceBackup.for_origin``), and a copy made by
    hand has none. Pins that describe this state still name the source, so no guard
    refuses them and no build stops: the build goes back to the publisher for the file
    instead.
    """
    found = {}
    for name, entries in pins["sources"].items():
        paths = [entry["path"] for entry in entries if entry["route"] == "manual"]
        if paths:
            found[name] = paths
    return found


def no_longer_served(committed: dict, derived: dict, name: str) -> list[str]:
    """The files of source ``name`` that a build finds in the backup under ``committed`` and would not under ``derived``.

    By what a build looks a file up with: the address its publisher serves it at, for a
    file that was downloaded from one, and its name, for a Fairdata package. As paths
    of the backup, in the committed pins' order.
    """
    after = derived["sources"].get(name, [])
    addresses = {entry["origin"] for entry in after if entry["route"] in source_backup.URL_ROUTES}
    packages = {entry["path"].rsplit("/", 1)[-1] for entry in after if entry["route"] == "fairdata"}
    lost = []
    for entry in committed["sources"].get(name, []):
        by_address = entry["route"] in source_backup.URL_ROUTES and entry["origin"] not in addresses
        by_name = entry["route"] == "fairdata" and entry["path"].rsplit("/", 1)[-1] not in packages
        if by_address or by_name:
            lost.append(entry["path"])
    return lost


def _warn_of_hand_supplied_files(pins: dict, committed: Optional[dict], pins_path: Path) -> None:
    """Say, whenever the pins are compared, which sources the backup holds as a copy made by hand and what that costs.

    ``committed`` are the pins at ``pins_path``, which the message names: they are the
    committed ones only when the run was given no path of its own.
    """
    by_hand = hand_supplied_files(pins)
    if not by_hand:
        return
    paths = [path for found in by_hand.values() for path in found]
    them = "them" if len(by_hand) > 1 else "it"
    lost = [] if committed is None else [path for name in by_hand for path in no_longer_served(committed, pins, name)]
    given_up = (
        f" The pins at {pins_path} serve {len(lost)} file(s) from the backup that pins derived from this state would not "
        f"({_listed(lost)})."
        if lost
        else ""
    )
    logger.warning(
        f"{len(paths)} file(s) of the backup are copies supplied by hand ({_listed(paths)}), not downloads from a "
        "publisher. A build never takes such a copy from the backup, since it finds a file there by the address its "
        f"publisher serves it at: under pins that describe this state, a default build of {_listed(by_hand)} "
        f"downloads from the publisher and raw_files_from=backup_only refuses {them}.{given_up} For the backup to "
        f"serve {them}, back {them} up from the publisher, without manual_download_local_file_names."
    )


def tree_problems(api, pins: dict, *, manifest_bytes: bytes, staging_root: Path, token) -> list[str]:
    """Every way the repo, AT the commit ``pins`` name, is not what they say; empty when it holds exactly that.

    The pins come from the manifest, and the manifest says what this run meant to
    upload. Before they are written they are held against what the commit really
    contains, in one recursive listing of its tree: each file's size, and its sha256
    where the Hub discloses one (a file in LFS). A plain git file discloses only its git
    blob id. That id is compared with the staged copy's when the manifest's file is
    still staged, and with the manifest's own, whose bytes this run has. Where no such
    copy is at hand (staging freed, another machine, a later run that staged other
    bytes) the file itself is downloaded at that commit and hashed: a file of the right
    size and other content would otherwise pass, and outside LFS a file is small by the
    Hub's own rule. A download that fails is a problem like any other: pins that could
    not be checked are not written.
    """
    listing = api.list_repo_tree(pins["repo_id"], recursive=True, revision=pins["revision"], repo_type="dataset", token=token)
    held = {item.path: item for item in listing if hasattr(item, "blob_id")}  # folders have none

    problems = []
    for entries in pins["sources"].values():
        for entry in entries:
            path, item = entry["path"], held.get(entry["path"])
            if item is None:
                problems.append(f"{path}: not in the repo at that commit")
                continue
            if item.size != entry["size"]:
                problems.append(f"{path}: {item.size} bytes at that commit, {entry['size']} in the manifest")
                continue
            sha256 = _lfs_sha256(item)
            if sha256:
                if sha256 != entry["sha256"]:
                    problems.append(f"{path}: sha256 {sha256} at that commit, {entry['sha256']} in the manifest")
                continue
            staged = Path(staging_root) / path
            if staged.is_file() and staged.stat().st_size == entry["size"] and file_sha256(staged) == entry["sha256"]:
                if git_blob_sha1(staged) != item.blob_id:
                    problems.append(f"{path}: not the bytes of the staged file the manifest describes")
                continue
            try:
                fetched = api.hf_hub_download(
                    pins["repo_id"], path, repo_type="dataset", revision=pins["revision"], token=token
                )
                sha256 = file_sha256(Path(fetched))
            except Exception as e:  # whatever kept the file from being read, the pins were not checked
                # Its class and not its words: the client's errors quote the address they failed on.
                problems.append(
                    f"{path}: could not be downloaded at that commit to be compared with the manifest ({type(e).__name__})"
                )
                continue
            if sha256 != entry["sha256"]:
                problems.append(f"{path}: sha256 {sha256} at that commit, {entry['sha256']} in the manifest")

    manifest_item = held.get(MANIFEST_NAME)
    if manifest_item is None:
        problems.append(f"{MANIFEST_NAME}: not in the repo at that commit")
    elif _lfs_sha256(manifest_item):
        if _lfs_sha256(manifest_item) != hashlib.sha256(manifest_bytes).hexdigest():
            problems.append(f"{MANIFEST_NAME}: not the manifest the pins were derived from")
    elif (
        manifest_item.blob_id
        != hashlib.sha1(f"blob {len(manifest_bytes)}\0".encode() + manifest_bytes, usedforsecurity=False).hexdigest()
    ):
        problems.append(f"{MANIFEST_NAME}: not the manifest the pins were derived from")
    return problems


def refresh_pins(
    api, cfg, manifest: dict, manifest_bytes: bytes, *, revision: str, failures: dict, token, collected=()
) -> None:
    """Say whether the pins still describe the backup and, with ``update_pins``, write them.

    Called once the run has pushed everything it was going to. The pins are derived from
    the manifest this run uploaded (or found unchanged) and the commit that followed, so
    a refresh changes only what the backup changed.

    Nothing is written unless ``update_pins`` is set, and then only when every guard
    holds. The first is the run itself: after a source failed, the head commit may hold
    some of that source's files replaced while the manifest still carries its old
    record, and pins derived from the two would name files the commit does not hold.

    The guards hold the pins against the Hub, and the Hub is not the publishers: what
    the pins about to be written change for a build is therefore said before the write,
    at WARNING and file by file (:func:`pins_changes`), with the sources this run backed
    up itself (``collected``) told from those whose record it took from the Hub. It is
    said and not refused: whether the pins are committed is the reader's decision.

    Raises:
        RuntimeError: Under ``update_pins``, when the pins cannot be written: the
            message says which guard refused. A failed source is not raised here, the
            run raises for it itself.
    """
    update = bool(cfg.get("update_pins", False))
    explicit = cfg.get("pins_path")
    pins_path = Path(explicit) if explicit else source_backup.DEFAULT_PINS_PATH
    elsewhere = f" repo_id={cfg.repo_id}" if cfg.repo_id != DEFAULT_REPO_ID else ""
    command = REFRESH_PINS_COMMAND + elsewhere + (f" pins_path={explicit}" if explicit else "")

    if failures:
        logger.warning(
            f"The backup pins ({pins_path}) were not compared{' or written' if update else ''}: {len(failures)} "
            f"source(s) failed ({', '.join(failures)}), so commit {revision[:12]} may hold some of their files replaced "
            f"while the manifest keeps their old record. Once they pass, refresh the pins with `{command}`."
        )
        return

    def refuse(reason: str) -> None:
        """The one way out of a refresh that cannot be trusted: loud under ``update_pins``, a warning otherwise."""
        if update:
            raise RuntimeError(f"The backup pins ({pins_path}) were NOT written: {reason}")
        logger.warning(f"The backup pins ({pins_path}) could not be compared with the backup: {reason}")

    try:
        pins = source_backup.pins_from_manifest(
            manifest, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), revision=revision
        )
    except (KeyError, ValueError) as e:
        refuse(f"no pins can be derived from this manifest ({e}).")
        return
    except (TypeError, AttributeError) as e:
        # A record this command never writes (a hand edit of the manifest on the Hub: `files: null`, a string).
        odd = []
        for name, record in manifest["sources"].items():
            files = record.get("files", []) if isinstance(record, dict) else None
            if not (isinstance(files, list) and all(isinstance(item, dict) for item in files)):
                odd.append(name)
        refuse(
            f"no pins can be derived from this manifest (the record of {_listed(odd)} does not list its files as this "
            f"command records them: {type(e).__name__}: {e}). Correct that record in {MANIFEST_NAME} on the Hub, or "
            "back the source up again, which writes it anew."
        )
        return

    committed, absent = None, False
    try:
        committed = source_backup.load_backup_pins(pins_path)
    except FileNotFoundError:
        state, absent = "do not exist yet", True
    except ValueError as e:
        state = f"cannot be read ({e})"
    except OSError as e:
        # A path below a file, a file this account may not open: there is nothing to compare, and under
        # update_pins nothing is written over what could not be read. Said here, in the words of the other
        # refusals, where the error itself would end a run that had pushed everything in a traceback.
        refuse(f"the file cannot be read ({type(e).__name__}: {e}).")
        return
    else:
        differences = pins_differences(committed, pins)
        state = f"are STALE: {'; '.join(differences)}" if differences else None

    if state is None:
        logger.info(
            f"The backup pins ({pins_path}) are current: they name {pins['repo_id']} and, for every source, the files "
            f"of commit {revision[:12]} (pinned at {committed['revision'][:12]})."
        )
    elif not update:
        logger.warning(
            f"The backup pins ({pins_path}) {state}. Builds keep reading what those pins name until they are "
            f"refreshed: `{command}` derives them from the manifest on the Hub (it copies nothing), and the file is "
            "then committed."
        )
    # After the line that says how to refresh, and before anything is written: what a refresh would cost.
    _warn_of_hand_supplied_files(pins, committed, pins_path)
    if not update:
        return

    problems = tree_problems(api, pins, manifest_bytes=manifest_bytes, staging_root=Path(cfg.staging_dir), token=token)
    if problems:
        more = f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
        refuse(
            f"the repo at commit {revision} is not what the manifest describes: {'; '.join(problems[:3])}{more}. "
            "Run the backup of those sources again, then refresh the pins."
        )
        return
    # The packaged file is the one every default build reads at importer construction:
    # pins for another repo, or without a source the registry names, would stop them all,
    # and pins that keep a source and none of its files would send its builds to the
    # publishers for everything. A pins file named explicitly is the caller's own,
    # whatever it holds.
    if not explicit and committed is not None:
        if pins["repo_id"] != committed["repo_id"]:
            refuse(
                f"they are the pins every build reads, and they name {committed['repo_id']}, not {pins['repo_id']}. "
                "Give pins_path to write the pins of another repo to a file of their own."
            )
            return
        dropped = [name for name in committed["sources"] if name not in pins["sources"]]
        if dropped:
            refuse(
                f"they are the pins every build reads, and the manifest no longer holds {len(dropped)} source(s) they "
                f"describe ({_listed(dropped)}): a build of those would stop. Give pins_path to write these pins to "
                "a file of their own."
            )
            return
        emptied = [name for name, entries in committed["sources"].items() if entries and not pins["sources"][name]]
        if emptied:
            refuse(
                f"they are the pins every build reads, and the manifest no longer records a file for {len(emptied)} "
                f"source(s) they describe ({_listed(emptied)}): a default build of those would download everything "
                "from the publishers, and raw_files_from=backup_only would refuse them. Give pins_path to write these "
                "pins to a file of their own."
            )
            return

    text = source_backup.render_backup_pins(pins)
    if pins_path.is_file() and pins_path.read_bytes() == text.encode("utf-8"):
        logger.info(f"The backup pins ({pins_path}) already say exactly this: nothing written.")
        return
    if absent:
        logger.info(
            f"The backup pins ({pins_path}) do not exist yet: this run writes them new, and there are no earlier pins "
            "to hold them against."
        )
    elif committed is None:
        logger.warning(
            f"The backup pins ({pins_path}) {state}: this run replaces them as a whole, and what that changes for a "
            "build could not be worked out."
        )
    else:
        changes = pins_changes(committed, pins, collected=collected)
        if changes:
            logger.warning(
                f"This run replaces the backup pins ({pins_path}), and what a build reads through them changes. "
                "Against the pins that were there:\n" + "\n".join(changes) + "\nA build accepts a file by these pins "
                "alone: read these lines against what was meant to change before the file is committed."
            )
    pins_path.parent.mkdir(parents=True, exist_ok=True)
    _write_text(pins_path, text)
    count = sum(len(entries) for entries in pins["sources"].values())
    logger.info(
        f"Wrote the backup pins to {pins_path}: {count} file(s) of {len(pins['sources'])} source(s) in "
        f"{pins['repo_id']} at commit {revision}. Commit the file for builds to read this state of the backup."
    )


def backup_sources(cfg, *, api=None) -> dict:
    """Back up the selected sources; return ``{name: outcome}``.

    Each source is collected, hashed and uploaded on its own: one failing source is
    reported and the run goes on with the next. The card and the manifest are written
    to ``staging_dir`` and, with ``push_to_hub``, uploaded last. Raises at the end if any
    source failed, naming each.
    """
    refuse_unusable_settings(cfg)
    selected = select_backup_sources(cfg)
    importers = origin_importers(selected, cfg)
    order = [entry["name"] for entry in cfg.datasets]
    notes = _notes(cfg)
    api = api or HfApi()
    # Cleaned as the client cleans a token it finds itself (``source_backup.clean_token``): every Hub call
    # below is sent the cleaned one, and no failure reported here quotes either spelling.
    given = cfg.get("hf_token")
    token = source_backup.clean_token(given)

    if cfg.dry_run:
        problems = plan_backup(importers, cfg, api=api)
        if problems:
            raise RuntimeError("Dry run: some sources could not be backed up now:\n  - " + "\n  - ".join(problems))
        logger.info("Dry run: every selected source can be backed up. Nothing was downloaded or uploaded.")
        return {}

    staging_root = Path(cfg.staging_dir)
    staging_root.mkdir(parents=True, exist_ok=True)
    if cfg.push_to_hub:
        ensure_repo(api, cfg.repo_id, private=cfg.push_as_private, token=token)
        existing = read_remote_manifest(api, cfg.repo_id, token=token)
    else:
        existing = _read_json(staging_root / MANIFEST_NAME)
    previous = existing.get("sources") or {}

    hashes = HashCache(staging_root / ".sha256-cache.json")
    today = date.today().isoformat()
    records, outcomes, failures = {}, {}, {}
    for entry, importer in importers:
        name = entry["name"]
        logger.info(f"Backing up «{name}».")
        try:
            files = collect_source(
                entry,
                importer,
                staging_root / name,
                timeout=(30, cfg.download_timeout),
                attempts=cfg.download_attempts,
                shard_max_bytes=cfg.shard_max_bytes,
                name_timeout=cfg.check_timeout,
            )
            if not files:
                # The dry run's own check, in its words. Synced, the empty list would delete the source's folder
                # on the Hub and record the source without a file, and pins derived from that would name none.
                raise RuntimeError(
                    "no file to back up: its importer names no file to copy under this configuration, and a source "
                    "synced without one would lose every file the Hub holds for it."
                )
            for backup_file in files:
                backup_file.size = backup_file.local_path.stat().st_size
                backup_file.sha256 = hashes.sha256(backup_file.local_path)
            hashes.save()
            commits = []
            if cfg.push_to_hub:
                commits = sync_source(api, cfg.repo_id, name, files, token=token, commit_max_bytes=cfg.commit_max_bytes)
            record = source_record(entry, importer, files, retrieved=today, note=notes.get(name))
            earlier = previous.get(name) or {}
            same_files = [(item["path"], item["sha256"]) for item in record["files"]] == [
                (item.get("path"), item.get("sha256")) for item in _recorded_files(earlier)
            ]
            if same_files and earlier.get("retrieved"):
                record["retrieved"] = earlier["retrieved"]
            records[name] = record
            volume = naturalsize(sum(backup_file.size for backup_file in files))
            if not cfg.push_to_hub:
                outcomes[name] = f"staged: {len(files)} file(s), {volume}"
            elif commits:
                outcomes[name] = f"uploaded: {len(files)} file(s), {volume}, in {len(commits)} commit(s)"
            else:
                outcomes[name] = f"unchanged on the Hub: {len(files)} file(s), {volume}"
            if cfg.push_to_hub and cfg.delete_after_upload:
                shutil.rmtree(staging_root / name, ignore_errors=True)
        except Exception as e:  # one source's failure must not cost the others their backup
            # On one line, without a credential or the query string of an address (a publisher's may hold one).
            reason = source_backup.hub_error_text(e, (given, token))
            logger.error(f"«{name}» could not be backed up: {reason}")
            failures[name] = reason
            outcomes[name] = "FAILED"

    manifest = merge_manifest(existing, records, repo_id=cfg.repo_id, updated=today, order=order)
    card = render_card(manifest, repo_id=cfg.repo_id, order=order, notes=notes)
    manifest_bytes = (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    (staging_root / CARD_NAME).write_text(card, encoding="utf-8")
    (staging_root / MANIFEST_NAME).write_bytes(manifest_bytes)
    if cfg.push_to_hub:
        sync_root_files(api, cfg.repo_id, {CARD_NAME: card.encode("utf-8"), MANIFEST_NAME: manifest_bytes}, token=token)

    logger.info("Backup summary:")
    for name, outcome in outcomes.items():
        logger.info(f"╰─ {name:22s} {outcome}")
    logger.info(f"Card and manifest: {staging_root / CARD_NAME}, {staging_root / MANIFEST_NAME}.")
    if cfg.push_to_hub:
        revision = api.repo_info(cfg.repo_id, repo_type="dataset", token=token).sha
        logger.info(f"https://huggingface.co/datasets/{cfg.repo_id} is at commit {revision}.")
        refresh_pins(
            api, cfg, manifest, manifest_bytes, revision=revision, failures=failures, token=token, collected=set(records)
        )
    if failures:
        raise RuntimeError(
            f"{len(failures)} source(s) could not be backed up; the others were:\n  - "
            + "\n  - ".join(f"{name}: {reason}" for name, reason in failures.items())
        )
    return outcomes


@hydra.main(
    version_base="1.3",
    config_path=str(root / "configs"),
    config_name="backup_sources.yaml",
)
def main(cfg: DictConfig) -> None:
    """Hydra ``pz_backup_sources`` entry point; see the module docstring.

    An error of the run that quotes a credential (one of the tool's own Hub calls, say)
    ends it as an error that says what failed without it (``source_backup.credentials_kept_out``).
    """
    given = cfg.get("hf_token")
    with source_backup.credentials_kept_out("Backing up the raw sources", (given, source_backup.clean_token(given))):
        backup_sources(cfg)


if __name__ == "__main__":
    main()
