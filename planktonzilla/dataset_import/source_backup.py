"""
(c) Inria

Read side of the Hub backup: the pinned copy of every source's files on the Hub.

``pz_backup_sources`` copies each source's raw files, unmodified, to one Hugging Face
dataset repo (one folder per registry ``name``) and describes them in its
``manifest.json``. This module is how an import READS that copy back:

  * ``raw_backup_pins.json``, committed beside this file, names the repo, ONE commit of
    it, and for every file its path, size, sha256, where it came from (``origin``) and
    how (``route``). An import asks for the file at that commit and accepts it only when
    both the size and the sha256 match, so a build made today and a build made in a year
    read the same bytes, and a file that was replaced, truncated or tampered with is
    refused rather than imported.
  * :func:`fetch_backup_file` downloads one pinned file and :func:`probe_backup_file`
    asks the Hub about it without downloading. Both go through ``huggingface_hub``, so
    they authenticate the way every other Hub call of this project does (an explicit
    token, else ``HF_TOKEN`` or the login saved by ``hf auth login``) and identify
    themselves as planktonzilla. Nothing resumes: an interrupted file is fetched again
    from the start, and :func:`prune_backup_copies` removes the copies no pin names
    any more.
  * :func:`iter_shard_files` reads the tar shards the Tara Pacific vignettes are packed
    into, and :func:`shard_member_name` is the one definition of a member's name that
    the packer and the reader share.

The repo is GATED: a file request without a token, or with the token of an account that
was not granted access, is refused. That is an expected, reportable condition here and
never a crash with a bare status code: :class:`BackupUnavailableError` says which file,
why, and what kind of failure it is (:data:`ACCESS`, :data:`UNREACHABLE` or
:data:`FILE`), so a caller can take the publisher's copy instead. The first two are not
about the file asked for, and every other file would be answered alike: such an outage is
REMEMBERED here for a while (:func:`remembered_outage`), so that a source of nine files
does not wait nine times for the same refusal.

What is not the backup's failure is not reported as one. A full disk, a directory that
cannot be written to and a programming error leave :func:`fetch_backup_file` as the
exceptions they are: a publisher's copy would not fit on that disk either, and a bug that
reads as "the backup is unavailable" would turn into a silent, permanent fallback.

Nothing in this module writes to the Hub, and it deliberately imports nothing from
``dataset_importer``, which imports it.
"""

import contextlib
import errno
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import tarfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Iterator, Optional

from huggingface_hub import errors as hub_errors
from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.utils import validate_repo_id
from humanize import naturaldelta, naturalsize
from tqdm.auto import tqdm

from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# --- The pins file ---------------------------------------------------------------------

PINS_FORMAT = 1

# Shipped in the package, like tara_pacific_classes.tsv: the IMPORTER reads it, so an
# installed planktonzilla carries the description of the backup it was written against.
DEFAULT_PINS_PATH = Path(__file__).parent / "raw_backup_pins.json"

# Where an import takes its raw files from (``dataset_import.raw_files_from``):
#   backup       the pinned backup copy; a file the backup cannot serve comes from its
#                publisher instead, with a warning that says why.
#   backup_only  the pinned backup copy or an error; no request reaches a publisher.
#   origin       the publisher only, as if there were no backup.
RAW_FILES_FROM = ("backup", "backup_only", "origin")

ENTRY_KEYS = ("path", "size", "sha256", "origin", "route")

# The routes whose ``origin`` is the URL the publisher serves that very file at, so a
# download of that URL and the backup copy are interchangeable. Every other route's
# origin is a landing page or an API endpoint (``fairdata``, ``ecotaxa-*``), or the
# file never had a URL (``bundled``, ``manual``).
URL_ROUTES = ("download", "sidecar")

# The routes of a Tara Pacific source: the importer's per-object manifests, and the
# vignettes of the EcoTaxa vault packed into tar shards.
MANIFEST_ROUTE = "ecotaxa-manifest"
SHARD_ROUTE = "ecotaxa-vault"

# The three causes a failure of the backup can have. The first two are not about the
# file that was asked for: every other file of the repo would be answered alike.
#   ACCESS       the repo refuses this account (gated, not found, a 401 or 403, the
#                account's download allowance used up), until someone acts.
#   UNREACHABLE  no usable answer (no connection, offline mode, a 5xx, a 429, a transfer
#                that kept failing): it passes by itself. All but offline mode, which is a
#                setting of this very process: that one failure is flagged ``lasting``.
#   FILE         about this one file: absent at the pinned revision, or not the pinned bytes.
ACCESS = "access"
UNREACHABLE = "unreachable"
FILE = "file"

# How long, in seconds, an outage of each kind is remembered (see ``remembered_outage``).
# A refusal lasts until someone is granted access or logs in, so it is asked about again
# only every quarter of an hour; a Hub that did not answer is given five minutes, long
# enough for the files of one source not to queue behind the same dead connection, short
# enough for a hiccup at the start of a build not to cost the sources imported hours later.
ACCESS_COOL_DOWN = 900
UNREACHABLE_COOL_DOWN = 300

# Seconds a probe waits before it asks once more about a file (see ``probe_backup_file``).
PROBE_RETRY_WAIT = 2

_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")
# The name of one file's download directory: the first 16 hex characters of its sha256.
_COPY_DIRECTORY = re.compile(r"[0-9a-f]{16}")
# A question mark that something follows: the one that only ends a sentence is left alone.
_URL_QUERY = re.compile(r"\?[^\s'\"<>]+")
# ``huggingface_hub`` quotes a long address as «(…)» and its last 40 characters. For a signed address
# those are the END of its query string: a piece of the signature, with no «?» left to tell it by.
_URL_TAIL = re.compile(r"\(…\)[^\s'\"<>()]*")
# A credential as an ``Authorization`` header carries it, quoted by whatever refused the header: the run
# that follows «Bearer», up to the whitespace, the quote or the backslash (of an escaped character) that ends it.
_BEARER = re.compile(r"(Bearer)\s+[^\s'\"\\]+", re.IGNORECASE)
# And what looks like a Hub token wherever it stands. Letters and digits only after the prefix: with the
# underscore among them, ``hf_hub_download`` and its like would be taken for one.
_HUB_TOKEN = re.compile(r"hf_[A-Za-z0-9]{20,}")
# A token shorter than this is not looked for in a text: a few characters turn up in any message by chance.
_SHORTEST_TOKEN_SCRUBBED = 8

CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class BackupEntry:
    """One pinned file of one source's backup.

    Attributes:
        path: Its path in the repo, ``<source>/<file name>``.
        size: Its size in bytes.
        sha256: Its sha256, lowercase hex.
        origin: Where ``pz_backup_sources`` got it: the publisher's URL for a file the
            publisher serves as is (see :data:`URL_ROUTES`), else a landing page, an
            API endpoint or a description.
        route: How it got there (``download``, ``sidecar``, ``fairdata``, ``bundled``,
            ``manual``, ``ecotaxa-manifest``, ``ecotaxa-vault``, ``ecotaxa-missing``).
    """

    path: str
    size: int
    sha256: str
    origin: str
    route: str

    @property
    def name(self) -> str:
        """The file's own name: the last segment of :attr:`path`."""
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class SourceBackup:
    """One source's slice of the pins: where its files are, and which ones."""

    repo_id: str
    revision: str
    source: str
    entries: tuple[BackupEntry, ...]

    def for_origin(self, url: str) -> Optional[BackupEntry]:
        """The backup copy of the file the publisher serves at ``url``, if there is one.

        An exact string match, on purpose: the pins record the URL the file was really
        downloaded from, and a URL that differs by one character is another request,
        which may well answer with another file.
        """
        for entry in self.entries:
            if entry.route in URL_ROUTES and entry.origin == url:
                return entry
        return None

    def for_route(self, route: str) -> tuple[BackupEntry, ...]:
        """Every entry that reached the backup by ``route``, in the pins' order."""
        return tuple(entry for entry in self.entries if entry.route == route)

    def named(self, file_name: str) -> Optional[BackupEntry]:
        """The entry whose file is called ``file_name``, if there is one."""
        for entry in self.entries:
            if entry.name == file_name:
                return entry
        return None

    def url(self, entry: BackupEntry) -> str:
        """The address of ``entry`` at the pinned revision: what a report shows a reader."""
        return hf_hub_url(self.repo_id, entry.path, repo_type="dataset", revision=self.revision)

    @property
    def description(self) -> str:
        """``<repo>@<short commit>``, for messages."""
        return f"{self.repo_id}@{self.revision[:12]}"


class BackupUnavailableError(RuntimeError):
    """The backup could not serve a file.

    Attributes:
        reason: One line saying why, fit for a log line or a report cell.
        cause: :data:`ACCESS`, :data:`UNREACHABLE` or :data:`FILE`.
        remembered: True when the Hub was not asked: the answer is the one it gave a
            moment ago for this repo, kept by the outage memory. ``reason`` and ``cause``
            are then those of that answer, and the message says how long it is trusted.
        lasting: True when waiting inside this process cannot change the answer (the Hub
            client is in offline mode, which it reads once, when it is imported). A
            caller that would wait for an :data:`UNREACHABLE` Hub must not wait for this
            one. Kept by the outage memory with the answer, so it is also set on an
            error that is ``remembered``.
    """

    def __init__(self, message: str, *, reason: str, cause: str = FILE, remembered: bool = False, lasting: bool = False):
        super().__init__(message)
        self.reason = reason
        self.cause = cause
        self.remembered = remembered
        self.lasting = lasting

    @property
    def whole_backup(self) -> bool:
        """True when the cause is not about this file, so every other file of the backup would fare the same."""
        return self.cause != FILE


class BackupPinMismatchError(BackupUnavailableError):
    """The backup served a file, and it is not the pinned one."""


@dataclass(frozen=True)
class BackupProbe:
    """What the Hub answered about one pinned file, without downloading it.

    Attributes:
        ok: True when the Hub holds the pinned file.
        detail: One line: what was confirmed, or why not.
        cause: For a failed probe, :data:`ACCESS`, :data:`UNREACHABLE` or :data:`FILE`.
        remembered: True when the Hub was not asked, as for :class:`BackupUnavailableError`.
    """

    ok: bool
    detail: str
    cause: Optional[str] = None
    remembered: bool = False

    @property
    def whole_backup(self) -> bool:
        """True for a failure that is not about this file: no other file of the backup needs asking about."""
        return not self.ok and self.cause in (ACCESS, UNREACHABLE)


def _fail(where, message: str) -> None:
    raise ValueError(f"Invalid backup pins ({where}): {message}")


def validate_backup_pins(pins, *, where="pins") -> dict:
    """Check a pins mapping and return it; ``where`` names its file in the error.

    Strict, because the pins decide which bytes a build accepts: a branch name where a
    commit belongs would let the files change under their checksums, and a path that
    leaves its source's folder would let one source's pins name another's file.

    Raises:
        ValueError: Naming ``where`` and the first thing that is wrong.
    """
    if not isinstance(pins, dict):
        _fail(where, "the top level must be a mapping")
    # The type as well as the value: ``True`` and ``1.0`` both equal 1, and neither is what this code writes.
    if type(pins.get("format")) is not int or pins["format"] != PINS_FORMAT:
        _fail(where, f"format is {pins.get('format')!r}; this planktonzilla reads format {PINS_FORMAT}")
    repo_id, revision, sources = pins.get("repo_id"), pins.get("revision"), pins.get("sources")
    if not isinstance(repo_id, str) or not _REPO_ID.fullmatch(repo_id):
        _fail(where, f"repo_id must be «owner/name», not {repo_id!r}")
    try:
        # The client refuses such a name before it sends anything, and it would do so at the first file of
        # a build: «../..» and «-x/y» are an owner and a name to the pattern above.
        validate_repo_id(repo_id)
    except hub_errors.HFValidationError as e:
        _fail(where, f"repo_id {repo_id!r} is not a name the Hub accepts ({_plain(e)})")
    if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
        _fail(where, f"revision must be a full 40-character commit id, not {revision!r}: a branch or a tag can move")
    # Both say which manifest the pins were derived from. No build reads them, a person comparing two pins
    # files does: a value of another shape is a hand edit.
    if "manifest_sha256" in pins:
        manifest_sha256 = pins["manifest_sha256"]
        if not isinstance(manifest_sha256, str) or not _SHA256.fullmatch(manifest_sha256):
            _fail(where, f"manifest_sha256 must be 64 lowercase hex characters, not {manifest_sha256!r}")
    if "manifest_updated" in pins and not isinstance(pins["manifest_updated"], str):
        _fail(where, f"manifest_updated must be a string, not {pins['manifest_updated']!r}")
    if not isinstance(sources, dict):
        _fail(where, "sources must be a mapping of source name to its files")

    for source, entries in sources.items():
        if not isinstance(source, str) or not source or "/" in source or source in (".", ".."):
            _fail(where, f"{source!r} is not a source name")
        if not isinstance(entries, list):
            _fail(where, f"the files of «{source}» must be a list")
        seen, directories = set(), {}
        for index, entry in enumerate(entries):
            what = f"«{source}» file {index}"
            if not isinstance(entry, dict) or set(entry) != set(ENTRY_KEYS):
                _fail(where, f"{what} must have exactly the keys {', '.join(ENTRY_KEYS)}")
            path, size, sha256 = entry["path"], entry["size"], entry["sha256"]
            if not isinstance(path, str) or not _plain_relative(path) or not path.startswith(f"{source}/"):
                _fail(where, f"{what}: path {path!r} is not a plain relative path inside «{source}/»")
            if path in seen:
                _fail(where, f"{what}: path {path!r} is listed twice")
            seen.add(path)
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                _fail(where, f"{what} ({path}): size must be a whole number of bytes, not {size!r}")
            if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
                _fail(where, f"{what} ({path}): sha256 must be 64 lowercase hex characters")
            # A file is downloaded into a directory named after the start of its checksum, which is emptied
            # before the file is fetched (see ``fetch_backup_file``): two files of one source in one such
            # directory would remove each other, and the build would find the first one gone.
            if directories.setdefault(sha256[:16], path) != path:
                _fail(
                    where,
                    f"{what} ({path}) has the content of {directories[sha256[:16]]!r}, or a sha256 that begins alike: "
                    "two files of one source cannot share a download directory",
                )
            for key in ("origin", "route"):
                if not isinstance(entry[key], str):
                    _fail(where, f"{what} ({path}): {key} must be a string")
            if not entry["route"]:
                _fail(where, f"{what} ({path}): route is empty")
    return pins


def _plain_relative(path: str) -> bool:
    """True for a POSIX path that names a file below the directory it is joined to, on any system.

    The last rule is the Hub client's own (``_validate_relative_filename`` of
    ``huggingface_hub``): it reads every segment of a file's name as Windows would, and
    refuses one that names a drive («c:archive.zip») before it asks the Hub anything,
    with a plain ``ValueError``. A pin of such a path would validate here and then fail
    every download, in the words of a transfer that failed. The second character is
    looked at as well as ``PureWindowsPath``, which takes only a letter for a drive
    before Python 3.12: pins must not validate on one interpreter and fail on another.
    """
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        return False
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return not any(part[1:2] == ":" or PureWindowsPath(part).drive or PureWindowsPath(part).root for part in parts)


def load_backup_pins(path=None) -> dict:
    """The pins file at ``path`` (default: the committed one), parsed and validated.

    Raises:
        FileNotFoundError: If the file is absent.
        ValueError: If it is not valid JSON or not valid pins; the message names the file.
    """
    pins_path = Path(path) if path else DEFAULT_PINS_PATH
    try:
        pins = json.loads(pins_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as e:
        # A file in another encoding (UTF-16 is what a Windows shell redirect writes) fails before the JSON
        # parser sees it, with an error that says which byte and not which file.
        raise ValueError(f"Invalid backup pins ({pins_path}): not valid JSON, the file is not UTF-8 text ({e})") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid backup pins ({pins_path}): not valid JSON ({e})") from e
    return validate_backup_pins(pins, where=str(pins_path))


def source_backup(pins: dict, source: str) -> SourceBackup:
    """The slice of ``pins`` that describes ``source``'s files.

    Raises:
        ValueError: If the pins know no such source; the message lists the ones they do.
    """
    sources = pins["sources"]
    if source not in sources:
        raise ValueError(
            f"The backup pins hold no source named «{source}». They describe: {', '.join(sources) or 'nothing'}. "
            "backup_source must be the source's registry name, which is its folder in the backup repo."
        )
    entries = tuple(BackupEntry(**{key: entry[key] for key in ENTRY_KEYS}) for entry in sources[source])
    return SourceBackup(repo_id=pins["repo_id"], revision=pins["revision"], source=source, entries=entries)


def render_backup_pins(pins: dict) -> str:
    """The exact text of a pins file: what is committed, byte for byte.

    One function writes it, so regenerating unchanged pins changes no byte and a diff of
    the committed file shows only what really moved.
    """
    return json.dumps(validate_backup_pins(pins), indent=1, ensure_ascii=False) + "\n"


def pins_from_manifest(manifest: dict, *, manifest_sha256: str, revision: str) -> dict:
    """The pins that describe the backup whose ``manifest.json`` is ``manifest``.

    Args:
        manifest: The backup repo's parsed ``manifest.json``.
        manifest_sha256: The sha256 of that file's bytes, recorded so a reader can tell
            which manifest the pins were derived from.
        revision: The commit of the repo that holds exactly these files.

    Sources and files keep the manifest's order, which is the registry's.
    """
    pins = {"format": PINS_FORMAT, "repo_id": manifest["repo_id"], "revision": revision}
    # A manifest that carries no date gives pins that carry none: a null there would not be valid pins.
    if manifest.get("updated") is not None:
        pins["manifest_updated"] = manifest["updated"]
    pins["manifest_sha256"] = manifest_sha256
    pins["sources"] = {
        name: [{key: item[key] for key in ENTRY_KEYS} for item in record.get("files", [])]
        for name, record in manifest["sources"].items()
    }
    return validate_backup_pins(pins, where="derived from manifest.json")


# --- Checking a local file against its pin ----------------------------------------------


def file_sha256(path: Path) -> str:
    """The sha256 of the file at ``path``, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_problem(path: Path, entry: BackupEntry) -> Optional[str]:
    """Why the file at ``path`` is not the pinned ``entry``, or None when it is.

    The size is compared first: it costs a ``stat``, and it settles nearly every wrong
    file without reading tens of gigabytes to hash them.
    """
    size = Path(path).stat().st_size
    if size != entry.size:
        return f"it is {size} bytes and the pin says {entry.size}"
    digest = file_sha256(path)
    if digest != entry.sha256:
        return f"its sha256 is {digest[:16]}… and the pin says {entry.sha256[:16]}…"
    return None


# --- The token ------------------------------------------------------------------------------


def clean_token(token: Optional[str]) -> Optional[str]:
    """``token`` as the Hub client sends one it found by itself: no CR or LF anywhere, no whitespace around it.

    ``huggingface_hub`` cleans the tokens it resolves (``HF_TOKEN``, the saved login) in
    exactly this way, and sends one it is HANDED as it came. A variable that ends in a
    newline (a secret mounted from a file, an env file with CRLF line ends, a pasted
    value) is therefore a working token when the client reads it and, handed over, an
    ``Authorization`` header the HTTP layer refuses to send, in an error that quotes the
    header in full. :func:`fetch_backup_file` and :func:`probe_backup_file` are handed
    their token, so they clean it first, and so does the memory of an outage: the two
    spellings of one token are one account. Nothing left is no token, None, which leaves
    the client to find one.
    """
    if isinstance(token, str):
        token = token.replace("\r", "").replace("\n", "").strip()
    return token or None


# What is said, in place of the client's words, of a token the HTTP layer refused to put in a header.
UNSENDABLE_TOKEN = "the token in use cannot be sent as an HTTP header: check HF_TOKEN, or hf_token, for stray characters"


def hub_error_text(error: BaseException, tokens: tuple = ()) -> str:
    """An exception from a Hub call as one line that is safe to print: ``<class>: <what it says>``.

    For the messages that put a caught error in their own words (a pre-flight check, a
    push that is tried again, a source that could not be backed up). What the error
    says is scrubbed as :func:`_scrubbed` scrubs it, before its line ends are folded,
    and it is not cut: the messages this text goes into never cut the error.

    An error that is, or was raised from, a header the HTTP layer refused says only
    :data:`UNSENDABLE_TOKEN`, after its class. Such an error quotes the header as a
    bytes literal, and a token that holds a character no header may (a form feed, say)
    is spelled there with an escape that cuts it in two: no pattern can tell where the
    rest of it ends.

    ``tokens`` are the tokens in use, as given and as cleaned; None among them is no token.
    """
    name = type(error).__name__
    if any(_could_not_build_the_request(link) for link in _links(error)):
        return f"{name}: {UNSENDABLE_TOKEN}"
    text = _plain(error, limit=None, tokens=tokens)
    return f"{name}: {text}" if text else name


def quotes_a_credential(error: BaseException, tokens: tuple = ()) -> bool:
    """True when ``error``, or anything it was raised from, quotes a credential, in its message or in a note.

    A credential is one of ``tokens`` (the ones in use, as given and as cleaned), the run
    that follows «Bearer», whatever looks like a Hub token, or a header the HTTP layer
    refused, whose value is the token. The whole chain is read because a traceback
    prints it, each link in its own words.

    An address, signed or not, is no credential here: an error that quotes only the
    query string of a URL is left to propagate as it always did.
    """
    for link in _links(error):
        if _could_not_build_the_request(link):
            return True
        if any(_without_credentials(text, tokens) != text for text in (str(link), *getattr(link, "__notes__", ()))):
            return True
    return False


@contextlib.contextmanager
def credentials_kept_out(what: str, tokens: tuple = ()):
    """Run a Hub call whose error must carry no credential into a log or a traceback.

    An error that quotes none (:func:`quotes_a_credential`) propagates as it is, the very
    same object, so a caller that tells one error from another still can. One that does
    is replaced by a ``RuntimeError`` that says ``<what> failed:`` and then what the error
    said, without the credential (:func:`hub_error_text`). It is raised ``from None``, so
    that neither the original nor anything it was raised from is printed with it. Only an
    ``Exception`` is looked at: an interrupt is never replaced.

    Args:
        what: What the call does, as the start of a sentence (``Pushing to «org/name»``).
        tokens: The tokens in use, as given and as cleaned; None among them is no token.
    """
    try:
        yield
    except Exception as e:
        if not quotes_a_credential(e, tokens):
            raise
        raise RuntimeError(f"{what} failed: {hub_error_text(e, tokens)}") from None


# --- Outages, and the memory of them ------------------------------------------------------


@dataclass(frozen=True)
class _Outage:
    cause: str
    reason: str
    since: float
    # Whether waiting inside this process can change the answer (see ``_Failure.lasting``).
    lasting: bool = False


# The clock the memory goes by, looked up at every use so that a test can put its own in its place.
_now = time.monotonic

# Process-wide, because the importers of one build are separate objects and all of them ask the same
# repo: the first refusal has to reach the next source's importer too. Importers probe from a pool of
# threads, hence the lock.
_outages: dict[tuple[str, str], _Outage] = {}
_outages_lock = threading.Lock()


def _outage_key(repo_id: str, token) -> tuple[str, str]:
    """What an outage is remembered under: the repo, and WHO asked.

    Another token is another account, which the repo may well let in. Only a digest of
    the token is kept: the memory lives as long as the process, and nothing that prints
    it may print a credential. No token at all is whatever the client finds by itself.
    The token is cleaned first (:func:`clean_token`), as it is before it is sent.
    """
    token = clean_token(token)
    account = hashlib.sha256(token.encode("utf-8")).hexdigest() if isinstance(token, str) and token else ""
    return repo_id, account


def _cool_down(cause: str) -> float:
    return ACCESS_COOL_DOWN if cause == ACCESS else UNREACHABLE_COOL_DOWN


def _live_outage(repo_id: str, token) -> Optional[_Outage]:
    """The outage on record for this repo and this token, while it is still trusted."""
    key = _outage_key(repo_id, token)
    with _outages_lock:
        outage = _outages.get(key)
        if outage is not None and _now() - outage.since >= _cool_down(outage.cause):
            del _outages[key]
            outage = None
    return outage


def _remember(repo_id: str, token, failure: "_Failure") -> None:
    with _outages_lock:
        _outages[_outage_key(repo_id, token)] = _Outage(failure.cause, failure.reason, _now(), failure.lasting)


def _forget(repo_id: str, token) -> None:
    with _outages_lock:
        _outages.pop(_outage_key(repo_id, token), None)


def _not_asked_again(outage: _Outage) -> str:
    """What a remembered answer adds to its reason: that the Hub was not asked, and for how long it will not be."""
    age = _now() - outage.since
    return (
        f"The Hub was not asked again: that answer is {naturaldelta(age)} old and is trusted for another "
        f"{naturaldelta(max(0.0, _cool_down(outage.cause) - age))}"
    )


def remembered_outage(backup: SourceBackup, token: Optional[str] = None) -> Optional[tuple[str, str]]:
    """The outage on record for ``backup``'s repo and this token, as ``(cause, reason)``, or None.

    An :data:`ACCESS` or :data:`UNREACHABLE` failure is not about the file that met it,
    so the next request for any file of the repo would only meet it again: after a wait
    of seconds for a refusal, of minutes for a Hub that does not answer (the client
    retries by itself before it gives up). So :func:`fetch_backup_file` and
    :func:`probe_backup_file` record such a failure, and for :data:`ACCESS_COOL_DOWN` or
    :data:`UNREACHABLE_COOL_DOWN` seconds answer from the record instead of asking: the
    same cause and reason, flagged ``remembered``. A success forgets the record, and it
    expires by itself, so a build that started without access picks the backup up once
    access is granted. A :data:`FILE` failure is never recorded: it says nothing about
    the next file.
    """
    outage = _live_outage(backup.repo_id, token)
    return None if outage is None else (outage.cause, outage.reason)


def forget_outages() -> None:
    """Forget every remembered outage: the next request asks the Hub, whatever it answered before."""
    with _outages_lock:
        _outages.clear()


# --- The Hub --------------------------------------------------------------------------


def _library_version() -> Optional[str]:
    try:
        return importlib.metadata.version("planktonzilla")
    except importlib.metadata.PackageNotFoundError:
        return None


class _NoProgress(tqdm):
    """A progress bar that draws nothing, for ``show_progress=False``.

    ``huggingface_hub`` has no per-call switch for its bars, only a process-wide one,
    and flipping that would silence every other Hub call of the run.
    """

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def _scrubbed(text: str, tokens: tuple = ()) -> str:
    """``text`` without the query string of any URL in it, and without any credential.

    The Hub redirects a large file to a short-lived SIGNED address, and a transport error
    quotes the address it failed on. What the client leaves of an address it has
    shortened goes too (see ``_URL_TAIL``).

    A credential is quoted more rarely, and in full: the HTTP layer that refuses a header
    says which, value and all. So what follows «Bearer» goes, and whatever looks like a
    Hub token (see ``_BEARER`` and ``_HUB_TOKEN``). ``tokens`` are the ones in use, for a
    caller that knows them: each goes wherever it stands, whatever it looks like, and so do
    the escaped spellings a ``repr`` gives of it (see ``_token_spellings``).
    """
    # The tokens in use first, while they are whole: no pattern below may take a piece of one and leave the rest.
    text = _without_tokens(text, tokens)
    text = _URL_QUERY.sub("?…", _URL_TAIL.sub("(…)", text))
    return _without_credential_patterns(text)


def _token_spellings(token: str) -> list[str]:
    """``token`` and the escaped spellings a ``repr`` gives of it, longest first.

    An error that quotes a value it refused quotes it as Python spells it: the HTTP layer
    quotes a header as a bytes literal, in which a form feed is ``\\x0c`` and a letter
    outside ASCII is the escapes of its UTF-8 bytes.
    """
    spellings = {token, repr(token)[1:-1], repr(token.encode("utf-8", "backslashreplace"))[2:-1]}
    return sorted(spellings, key=len, reverse=True)


def _without_tokens(text: str, tokens: tuple = ()) -> str:
    """``text`` without any of ``tokens``, in any of their spellings (see ``_token_spellings``)."""
    for token in tokens:
        if isinstance(token, str) and len(token) >= _SHORTEST_TOKEN_SCRUBBED:
            for spelling in _token_spellings(token):
                text = text.replace(spelling, "…")
    return text


def _without_credential_patterns(text: str) -> str:
    """``text`` without what follows «Bearer» and without what looks like a Hub token."""
    return _HUB_TOKEN.sub("…", _BEARER.sub(r"\1 …", text))


def _without_credentials(text: str, tokens: tuple = ()) -> str:
    """``text`` without any credential: the ``tokens`` in use, and what the two patterns find. Addresses stay."""
    return _without_credential_patterns(_without_tokens(text, tokens))


def _plain(text, limit: Optional[int] = 240, tokens: tuple = ()) -> str:
    """``text`` (or an exception's) as one line that is safe to print, cut after ``limit`` characters (None: never)."""
    # Scrubbed as it came, before its line ends are folded and before it is cut: a token that was given with a
    # line end in it, or one cut in two, would no longer be recognised, and part of it printed.
    text = " ".join(_scrubbed(str(text), tokens).split())
    return text if limit is None or len(text) <= limit else text[:limit] + "…"


def _one_line(error: BaseException, tokens: tuple = ()) -> str:
    """An exception as one short line that is safe to print: its class, and what it says."""
    text = _plain(error, tokens=tokens)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _links(error: Optional[BaseException]) -> Iterator[BaseException]:
    """``error`` and every exception it was raised from, each once: what a traceback prints of it.

    The causes, the contexts and, for a group, the exceptions it holds.
    """
    seen, pending = set(), [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending += [current.__cause__, current.__context__, *getattr(current, "exceptions", ())]


def _quotes_a_signed_address(error: BaseException, tokens: tuple = ()) -> bool:
    """True when ``error``, or anything it was raised from, says something that had to be scrubbed.

    A traceback prints the whole chain of an exception, each link in its own words: an
    error raised FROM such a one would carry the signed address into every log that
    prints the traceback, however carefully its own message was written.

    The same holds for an error that quotes a credential, and nothing more is needed for
    it: the question asked is whether scrubbing changes the text, and ``_scrubbed``
    removes what follows «Bearer», what looks like a Hub token and the ``tokens`` in use.
    """
    return any(
        _scrubbed(text, tokens) != text
        for current in _links(error)
        for text in (str(current), *getattr(current, "__notes__", ()))
    )


def _status_code(error: BaseException) -> Optional[int]:
    return getattr(getattr(error, "response", None), "status_code", None)


# A full disk, a quota, a read-only or unwritable directory.
_LOCAL_FAULTS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM})
# What a mistake in this code, or a client whose API has moved, raises.
_BUGS = (TypeError, AttributeError, AssertionError, NameError, hub_errors.HFValidationError)
# How native code spells an error of the operating system: the number is in the message.
_OS_ERROR = re.compile(r"\(os error (\d+)\)")


def _os_error_numbers(error: BaseException) -> set[int]:
    """The errno ``error`` carries, or names in its message when it carries none.

    A file kept in Xet storage is transferred by native code (``hf_xet``), and what the
    operating system refuses there does not come back as Python raises it: a full disk is
    an ``OSError`` whose ``errno`` is None and whose message ends in «No space left on
    device (os error 28)». Read by its ``errno`` alone it would be one more failed
    transfer, tried again until the attempts run out and then blamed on the Hub. Only
    where that number IS an errno: on Windows it is a code of another list.
    """
    if isinstance(error, OSError) and error.errno is not None:
        return {error.errno}
    if isinstance(error, (OSError, RuntimeError)) and os.name == "posix":
        return {int(number) for number in _OS_ERROR.findall(str(error))}
    return set()


def _is_local_fault(error: BaseException) -> bool:
    """True for an error that speaks of this machine's disk, not of the Hub.

    The client's HTTP errors are ``OSError`` too, and whatever number one of them carries
    or quotes is not an errno of this machine.
    """
    return not isinstance(error, hub_errors.HfHubHTTPError) and not _LOCAL_FAULTS.isdisjoint(_os_error_numbers(error))


@dataclass(frozen=True)
class _Failure:
    """Why a Hub call failed: its cause, a reason fit to print, and whether asking again can help.

    ``retry`` is about the next few seconds: another attempt of the same call may get
    past it. ``lasting`` is about the whole process: no wait inside it, however long,
    can change the answer, so a caller that is patient with an unreachable Hub must give
    up at once.
    """

    cause: str
    reason: str
    retry: bool = False
    lasting: bool = False


def _could_not_build_the_request(error: Optional[BaseException]) -> bool:
    """True when the HTTP layer refused a header of the request before sending anything.

    ``h11`` raises a ``LocalProtocolError`` that says «Illegal header value» and quotes
    the value, and ``httpcore`` and ``httpx`` pass it on as their own class of the same
    name. The one header whose value is not this code's or the client's is
    ``Authorization``: the token, when it holds a character no header may (a NUL, a
    form feed; CR, LF and the whitespace around a token are removed before it is sent,
    see :func:`clean_token`). Told by the NAME of the class and by those words, so that
    this module imports no HTTP library and every other protocol error stays what it is.
    """
    return error is not None and type(error).__name__ == "LocalProtocolError" and "Illegal header" in str(error)


def _classify(
    error: BaseException, backup: SourceBackup, entry: BackupEntry, *, transfer: bool = False, tokens: tuple = ()
) -> _Failure:
    """Why a Hub call failed.

    The classes are the ones ``huggingface_hub`` 2.x raises, checked against the live
    Hub: a gated repo answers 401 without a (valid) token and 403 to an account that has
    not been granted access, both as ``GatedRepoError``; a file OR a revision that does
    not exist is a 404 (the two are indistinguishable); and a Hub the download could not
    ask is a ``LocalEntryNotFoundError``, raised from whatever the question met.

    The dependency is declared without a version, so this must go on working with a
    client that is older than the one it was written against. Two names are recent. The
    404 used to be ``EntryNotFoundError`` itself and is now a subclass of it, as
    ``LocalEntryNotFoundError`` has always been: the ORDER of the checks below tells the
    two apart under either client, where naming the new class would not import under the
    old one, and reading the base class first would file an outage under "not in the
    backup". And the class for a used-up allowance is looked up by name, with the status
    to go by where there is no such class.

    ``transfer`` says the error left a download as it is: then the question about the
    file had been answered, and it is the transfer that failed. ``tokens`` are the ones
    in use, as given and as sent: wherever the reason quotes the client, they are
    scrubbed from its words like any other credential (see ``_scrubbed``).
    """
    repo_url = f"https://huggingface.co/datasets/{backup.repo_id}"
    status = _status_code(error) if isinstance(error, hub_errors.HfHubHTTPError) else None
    allowance = getattr(hub_errors, "EgressLimitError", None)
    # The reasons that carry a remedy are worded here, short, and never quote the client: its messages
    # run to several lines with the address in the middle, and cut to a line they lose the remedy first.
    if isinstance(error, hub_errors.GatedRepoError):
        return _Failure(
            ACCESS,
            f"the repo {backup.repo_id} is gated and this request was not let in: request access at {repo_url}, then "
            "log in with that account (`hf auth login`) or set HF_TOKEN. HF_TOKEN takes precedence over a saved "
            "login, and a fine-grained token must itself be allowed to read gated repos",
        )
    if isinstance(error, hub_errors.RepositoryNotFoundError):
        return _Failure(
            ACCESS,
            f"the Hub knows no dataset repo {backup.repo_id} that this account can see ({repo_url}); "
            "log in with `hf auth login` or set HF_TOKEN if it is private",
        )
    if (allowance is not None and isinstance(error, allowance)) or status == 402:
        said = _plain(getattr(error, "server_message", None) or error, 300, tokens).rstrip(".")
        return _Failure(
            ACCESS,
            "the download allowance of the Hugging Face account in use is used up, and the Hub serves it no file "
            f"until the allowance renews or is raised; the Hub says: {said}",
        )
    cause = error.__cause__ or error.__context__
    if _could_not_build_the_request(error) or (
        isinstance(error, hub_errors.LocalEntryNotFoundError) and _could_not_build_the_request(cause)
    ):
        # A fault of the credential, not of the Hub, which was asked nothing: asking again would build the
        # same header. The client's words are not quoted here, since what they quote is the header.
        return _Failure(ACCESS, UNSENDABLE_TOKEN)
    if isinstance(error, hub_errors.OfflineModeIsEnabled) or (
        isinstance(error, hub_errors.LocalEntryNotFoundError) and isinstance(cause, hub_errors.OfflineModeIsEnabled)
    ):
        # ``lasting``: the client reads the variable once, when it is imported. No wait in this process ends it.
        return _Failure(
            UNREACHABLE,
            "the Hub client is in offline mode and asked the Hub nothing: unset HF_HUB_OFFLINE (and "
            "TRANSFORMERS_OFFLINE) to use the backup",
            lasting=True,
        )
    if isinstance(error, hub_errors.LocalEntryNotFoundError):
        # The download's first request, the one that asks about the file, did not get a usable answer, and
        # the client has already asked again as often as it thinks worthwhile. When the Hub DID answer,
        # with an HTTP error that is neither "gated" nor "not found", that answer is the cause: it is read
        # as the same answer to a probe would be, so that one condition has one name and one wording.
        if isinstance(cause, hub_errors.HfHubHTTPError) and _status_code(cause) is not None:
            return replace(_classify(cause, backup, entry, tokens=tokens), retry=False)
        detail = f" ({_one_line(cause, tokens)})" if cause is not None else ""
        return _Failure(UNREACHABLE, f"the Hub could not be reached{detail}")
    if isinstance(error, (hub_errors.EntryNotFoundError, hub_errors.RevisionNotFoundError)):
        return _Failure(FILE, f"{backup.description} holds no «{entry.path}» (or that revision is gone)")
    if status is not None:
        if status in (401, 403):
            return _Failure(ACCESS, f"the Hub refused the request (HTTP {status}) for {repo_url}; check the token in use")
        if status == 429 or status >= 500:
            return _Failure(UNREACHABLE, f"the Hub answered HTTP {status}", retry=True)
        return _Failure(FILE, f"the Hub answered HTTP {status}")
    # Anything else happened on the wire: a timeout, a reset connection, a proxy that refuses, a transfer
    # cut short (the client's "consistency check failed"). The kind of failure another attempt gets past.
    happened = "the transfer failed" if transfer else "the Hub could not be reached"
    return _Failure(UNREACHABLE, f"{happened} ({_one_line(error, tokens)})", retry=True)


def fetch_backup_file(
    backup: SourceBackup,
    entry: BackupEntry,
    directory,
    *,
    token: Optional[str] = None,
    force: bool = False,
    attempts: int = 3,
    show_progress: bool = True,
    sleep=time.sleep,
) -> Path:
    """Download one pinned file of the backup into ``directory`` and verify it.

    The file lands at ``<directory>/<first 16 hex of its sha256>/<entry.path>``. The
    checksum is part of the path for the reason ``_fetch_from_mirrors`` documents:
    ``datasets`` keys its extraction cache on an archive's PATH and reuses whatever
    non-empty extraction it finds there, so new pins at an old path would be "extracted"
    from the previous archive's leftovers.

    A copy already there is reused when it matches the pin, with no network request at
    all, whatever the Hub's state. Otherwise the file is downloaded from its first byte:
    the client keeps nothing of an interrupted transfer that a later call could build on.
    It writes each download to a temporary file of a new name and deletes it when the
    call fails, so the one thing a run that was KILLED leaves behind is a partial file
    nothing will ever read. The file's own directory is therefore EMPTIED before the
    first attempt: a copy that is not the pinned file, the client's bookkeeping, such
    leftovers. A downloaded file that does not match its pin is removed and refused at
    once: a transfer from an empty directory has no local cause for wrong bytes, and
    asking again would fetch the same ones.

    The path returned is ``os.path.abspath`` of that location, and the SAME string
    whether the file was just fetched or was already there. ``datasets`` is handed this
    path to extract: it joins a relative path onto a base directory of its own, and it
    keys the extraction on ``os.path.abspath`` of the path, symlinks unresolved. The
    client, for its part, returns a symlink-resolved path. Passing its spelling on after
    a fetch and ours on a reuse would extract a 35 GB archive a second time for anyone
    whose data directory is reached through a symlink.

    Args:
        backup: The source's backup (repo and revision).
        entry: The file wanted.
        directory: Where the importer keeps its backup copies.
        token: A Hub token, cleaned before use (:func:`clean_token`); None, or nothing
            left of it, lets ``huggingface_hub`` use ``HF_TOKEN`` or the saved login.
        force: Fetch even when a matching copy is on disk.
        attempts: Tries for a failure that a retry can get past (a 5xx, a 429, a
            failure in mid-transfer); None or 0 is one try. A refusal, a missing file and
            a Hub that could not be asked are final for the call: the client has
            already retried the last of these.
        show_progress: Draw the transfer's progress bar.
        sleep: Injected so tests do not wait.

    Returns:
        The local path of the verified file.

    Raises:
        BackupPinMismatchError: If the Hub serves bytes that do not match the pin.
        BackupUnavailableError: If the file could not be obtained; ``reason`` says why
            and ``cause`` what kind of failure it is. An :data:`ACCESS` or
            :data:`UNREACHABLE` one is remembered (see :func:`remembered_outage`), and
            for as long as it is, a call that would have to ask the Hub raises it again
            at once, ``remembered``, without asking. ``lasting`` says that no wait inside
            this process can change the answer (offline mode).
        OSError: A full disk, a quota, a read-only or unwritable directory (errno
            ENOSPC, EDQUOT, EROFS, EACCES, EPERM), or anything that keeps the file's
            directory from being emptied. Raised as it is and at once, like a
            ``TypeError``, ``AttributeError``, ``AssertionError``, ``NameError`` or the
            client's ``HFValidationError``: none of them is a failure of the backup, and
            a caller that falls back to the publisher on ``BackupUnavailableError``
            must not fall back on these. The native transfer of a file in Xet storage
            reports the same faults with no errno, as an ``OSError`` or a
            ``RuntimeError`` that names the number in its message: that one is raised
            as it is too.
    """
    # Before anything else: the token as it was given must reach neither a header nor the outage memory.
    given, token = token, clean_token(token)
    local_dir = Path(os.path.abspath(Path(directory) / entry.sha256[:16]))
    target = local_dir / entry.path
    what = f"«{entry.path}» of the backup {backup.description}"

    stale = None
    if target.is_file() and not force:
        stale = pin_problem(target, entry)
        if stale is None:
            logger.info(f"Reusing the verified backup copy at {target}.")
            return target

    # From here on the Hub has to be asked, so the memory of its last answer comes first, and before
    # anything is removed: ``force`` is about to discard a copy that may well be good, and an outage must
    # not cost the one copy there is.
    outage = _live_outage(backup.repo_id, token)
    if outage is not None:
        raise BackupUnavailableError(
            f"Could not fetch {what}: {outage.reason}. {_not_asked_again(outage)}.",
            reason=outage.reason,
            cause=outage.cause,
            remembered=True,
            lasting=outage.lasting,
        )

    if stale is not None:
        logger.warning(f"The copy of {what} at {target} is not the pinned file ({stale}); fetching it again.")
    # Emptied, and the file is then asked for in the ordinary way. Never ``force_download=True``: with it
    # the client answers a refused or failed request with a bare ``ValueError("Force download failed
    # ...")`` whose cause is the real error, so a gated repo or an outage would no longer be told apart
    # from a glitch. And never with a stale file left in place: the client hands back, unasked, a file it
    # has a record of, and whatever file is at the path when the Hub cannot be asked.
    _empty(local_dir, what)

    attempts = max(1, int(attempts or 1))
    for attempt in range(1, attempts + 1):
        logger.info(f"Fetching {what} ({naturalsize(entry.size)}) to {target}.")
        failure = original = None
        try:
            hf_hub_download(
                backup.repo_id,
                entry.path,
                repo_type="dataset",
                revision=backup.revision,
                local_dir=local_dir,
                token=token,
                library_name="planktonzilla",
                library_version=_library_version(),
                tqdm_class=None if show_progress else _NoProgress,
            )
        except Exception as e:
            if isinstance(e, _BUGS) or _is_local_fault(e):
                raise
            failure, original = _classify(e, backup, entry, transfer=True, tokens=(token, given)), e
        if failure is None:
            break
        if failure.retry and attempt < attempts:
            logger.warning(
                f"Fetching {what} failed ({failure.reason}); attempt {attempt + 1} of {attempts} follows, from the start."
            )
            sleep(min(60, 5 * attempt))
            continue
        if failure.cause != FILE:
            _remember(backup.repo_id, token, failure)
        # Raised here, outside the handler, so that the error carries the original one only when it is
        # told to: as its cause, unless that would put a signed address or a credential back into the
        # traceback.
        message = f"Could not fetch {what}: {failure.reason}."
        unavailable = BackupUnavailableError(message, reason=failure.reason, cause=failure.cause, lasting=failure.lasting)
        if _quotes_a_signed_address(original, (token, given)):
            raise unavailable
        raise unavailable from original

    # ``target`` is checked and returned, not the path the client answers with: the two name the same
    # file, in the two spellings the docstring tells apart.
    problem = pin_problem(target, entry) if target.is_file() else "the download left no file there"
    if problem is not None:
        _empty(local_dir, what)
        reason = f"the backup serves a file that is not the pinned one ({problem})"
        raise BackupPinMismatchError(f"Refusing {what}: {reason}.", reason=reason)
    _forget(backup.repo_id, token)
    return target


def _empty(local_dir: Path, what: str) -> None:
    """Remove everything in one file's download directory: the file, the client's bookkeeping, any leftover.

    The directory is named after the file's own checksum (see :func:`fetch_backup_file`),
    so it holds that one file and nothing a caller could miss. Its content goes and the
    directory stays, which also works where it is a mount point.

    A directory that is itself a SYMLINK is not followed. Whoever can write where the
    copies are kept could point such a link at anything, and emptying would then delete
    what it leads to, which was never this directory's. The link is removed as the link
    it is, with a warning, and the client makes a directory of its own in its place. To
    keep the copies on another disk, link their PARENT directory (or one further up):
    only the file's own directory is looked at.

    What cannot be removed is an error, and the caller's to see: carrying on would leave
    the client a file to hand back, and ask for the same one for ever.
    """
    if not os.path.lexists(local_dir):
        return
    try:
        if os.path.islink(local_dir):
            led_to = os.readlink(local_dir)
            os.unlink(local_dir)
            logger.warning(
                f"The download directory of {what}, {local_dir}, was a symbolic link to {led_to}: the link is removed, "
                "nothing behind it was touched, and the file is fetched into a directory of its own. To keep the backup "
                "copies on another disk, link their parent directory instead."
            )
            return
        with os.scandir(local_dir) as found:
            children = list(found)
        for child in children:
            # A link is removed as the link it is: what it points to was never this directory's.
            if child.is_dir(follow_symlinks=False):
                shutil.rmtree(child.path)
            else:
                os.unlink(child.path)
    except OSError as e:
        e.add_note(f"While emptying {local_dir}, the download directory of {what}: remove it by hand, then run again.")
        raise


def prune_backup_copies(backup: SourceBackup, directory) -> list[Path]:
    """Remove from ``directory`` the download directories that no pin of ``backup`` names any more.

    A file's download directory is named after its checksum, so new pins put the new
    file in a new directory and nothing would ever look at the old one again: 35 GB of
    it, for the largest archive. Removed is every DIRECT child of ``directory`` that is a
    directory, is named like one of these (16 lowercase hex characters) and is not the
    directory of one of ``backup.entries``. Anything else is left alone, a symlink of
    such a name included: where it leads is somebody else's to remove.

    Args:
        backup: The source whose copies ``directory`` holds.
        directory: Where the importer keeps its backup copies; it need not exist.

    Returns:
        The directories removed, sorted by name.
    """
    pinned = {entry.sha256[:16] for entry in backup.entries}
    try:
        children = sorted(Path(directory).iterdir())
    except FileNotFoundError:
        return []
    removed = []
    for child in children:
        if child.name in pinned or not _COPY_DIRECTORY.fullmatch(child.name) or child.is_symlink() or not child.is_dir():
            continue
        shutil.rmtree(child)
        logger.info(f"Removed {child}: the backup copy of a file that the pins of «{backup.source}» no longer name.")
        removed.append(child)
    return removed


def probe_backup_file(
    backup: SourceBackup,
    entry: BackupEntry,
    *,
    token: Optional[str] = None,
    timeout: float = 30,
    attempts: int = 2,
    sleep=time.sleep,
) -> BackupProbe:
    """Ask the Hub about one pinned file without downloading it.

    One metadata request. The answer is good when the Hub holds a file of the pinned
    size at the pinned revision; for a file stored through LFS or Xet (every one of any
    size) the Hub also discloses the sha256, which must then be the pinned one.

    A failure that asking again can get past (one on the wire, a 5xx, a 429) is given
    one more chance after a short wait. This is the one request the client does not
    retry by itself, a pre-flight sends one for every pinned file, and what a single
    hiccup would otherwise cost is the backup, for as long as an outage is remembered.
    A refusal, a missing file and offline mode are answers: they are not asked for twice.

    Never raises for a network or HTTP problem: the verdict says what went wrong, and
    its ``cause`` what kind of failure it is. While an outage of the repo is remembered
    (see :func:`remembered_outage`) the Hub is not asked at all, and the verdict is that
    outage's, ``remembered``, in the very words of the answer it repeats: a report of
    twenty sources can then show the outage once. A programming error (a ``TypeError``,
    the client's ``HFValidationError``...) is raised as it is, as by
    :func:`fetch_backup_file`: it is no verdict on the backup.

    Args:
        backup: The source's backup (repo and revision).
        entry: The file asked about.
        token: A Hub token, cleaned before use (:func:`clean_token`); None, or nothing
            left of it, lets ``huggingface_hub`` use ``HF_TOKEN`` or the saved login.
        timeout: Seconds the Hub is given to answer one request.
        attempts: Requests in all when the failures are of the kind asking again can
            get past; None or 0 is one.
        sleep: Injected so tests do not wait.
    """
    given, token = token, clean_token(token)
    what = f"«{entry.path}» of the backup {backup.description}"
    outage = _live_outage(backup.repo_id, token)
    if outage is not None:
        logger.info(f"Not asking the Hub about {what}: {outage.reason}. {_not_asked_again(outage)}.")
        return BackupProbe(ok=False, detail=outage.reason, cause=outage.cause, remembered=True)

    attempts = max(1, int(attempts or 1))
    for attempt in range(1, attempts + 1):
        failure = None
        try:
            metadata = get_hf_file_metadata(
                backup.url(entry),
                token=token,
                timeout=timeout,
                library_name="planktonzilla",
                library_version=_library_version(),
            )
        except _BUGS:
            raise
        except Exception as e:
            # No disk is written to here, so an ``OSError`` of any errno is the network's (a sandbox that
            # allows no socket says "permission denied"), and a verdict like every other failure.
            failure = _classify(e, backup, entry, tokens=(token, given))
        if failure is None:
            break
        if failure.retry and attempt < attempts:
            logger.info(f"Asking the Hub about {what} failed ({failure.reason}); asking again.")
            sleep(PROBE_RETRY_WAIT)
            continue
        if failure.cause != FILE:
            _remember(backup.repo_id, token, failure)
        return BackupProbe(ok=False, detail=failure.reason, cause=failure.cause)

    if metadata.size != entry.size:
        detail = f"the Hub holds {metadata.size} bytes there and the pin says {entry.size}"
        return BackupProbe(ok=False, detail=detail, cause=FILE)
    etag = (metadata.etag or "").strip('"').lower()
    if _SHA256.fullmatch(etag) and etag != entry.sha256:
        return BackupProbe(ok=False, detail="the Hub's sha256 for this file is not the pinned one", cause=FILE)
    _forget(backup.repo_id, token)
    confirmed = "sha256" if _SHA256.fullmatch(etag) else "size"
    return BackupProbe(ok=True, detail=f"{naturalsize(entry.size)}, {confirmed} confirmed by the Hub")


# --- Tar shards (the Tara Pacific vignettes) ------------------------------------------


def shard_member_name(file_name: str) -> str:
    """An EcoTaxa vault path as the name of its tar member; refuses one that could leave a directory.

    The single definition shared by the packer (``pz_backup_sources``) and the reader
    (the Tara Pacific importer): a vignette is found in a shard under exactly the name
    this function gives its manifest row's ``img_file_name``.

    Raises:
        ValueError: If ``file_name`` is not a plain relative path. That includes what is
            no text at all: the ``None`` or ``NaN`` a table has where a cell is empty.
    """
    parts = PurePosixPath(file_name).parts if isinstance(file_name, str) else ()
    if (
        not parts
        or file_name.startswith("/")
        or "\\" in file_name
        or "\x00" in file_name
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError(f"refusing the vault path {file_name!r}: not a plain relative path")
    return PurePosixPath(*parts).as_posix()


def iter_shard_files(path) -> Iterator[tuple[str, int, IO[bytes]]]:
    """Every regular file in the tar shard at ``path``, as ``(member name, size, stream)``.

    One pass, in the shard's order. The stream is only readable until the next item is
    asked for, and a member the caller does not want costs a seek, not a read.

    A shard is DATA from the network, so nothing here trusts it: only regular files are
    yielded (no links, devices or directories), nothing is extracted, and the member name
    is handed over as a string for the caller to look up — it must never be used as a
    path. A sparse file is not yielded either: it is the one regular file whose size owes
    nothing to the bytes in the shard (a few kilobytes can announce a terabyte of zeros),
    and the packer writes none. A shard holds hundreds of thousands of members, so the
    ``TarInfo`` objects ``tarfile`` would otherwise keep for the whole pass are dropped as
    it goes.
    """
    # "r:" and not "r": the shards are plain tar, and a compressed file is not one.
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if member.isreg() and not member.issparse():
                stream = archive.extractfile(member)
                if stream is not None:
                    yield member.name, member.size, stream
            archive.members = []
