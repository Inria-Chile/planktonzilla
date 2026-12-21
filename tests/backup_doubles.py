"""
(c) Inria

Doubles for the Hub backup: a Hub that lives in memory, pins for synthetic
sources, and tar shards packed the way ``pz_backup_sources`` packs them.

``planktonzilla.dataset_import.source_backup`` reaches the Hub through two functions of
``huggingface_hub`` and nothing else. :class:`FakeHub` stands in for both, and behaves
like the installed client (2.x) as far as a caller can tell. That is more than "write
the file and return its path": each rule below is one a caller's logic can hinge on, was
read in the client's source, and is held against the REAL client, run in process, by
``test_source_backup.py`` (same outcome, same exception and message, same files left
behind, over every failure below and every state of the download directory).

  * A download creates ``local_dir`` and its bookkeeping folders BEFORE it asks the Hub
    anything, so even a refused request leaves a directory behind.
  * Nothing resumes. Every download writes, from the first byte, to a temporary file
    whose name no other download has, moves it into place when it is complete and
    removes it when the transfer fails. Only a run that was KILLED leaves one behind
    (:meth:`FakeHub.leave_killed_download`), and no later call reads or removes it.
  * A file at the destination whose bookkeeping names the commit asked for is handed
    back with no request at all, whatever it contains, unless it was written to more
    than a second after the bookkeeping.
  * When the Hub cannot be asked (no access, no connection, a 5xx) and a file is at the
    destination, the client hands THAT file back, whatever it contains.
  * The same failure looks different from the two functions: an unreachable Hub is a
    ``LocalEntryNotFoundError`` from the download and the raw transport error from the
    metadata request.
  * With ``force_download=True`` every such failure is a bare ``ValueError`` whose
    cause is the real error.
  * The path returned is the RESOLVED one, through any symlink.

Failures are raised with the client's own classes, built by the client's own code
(:class:`HubFailure`), so code that tells them apart with ``isinstance`` is exercised
for real. What each one looks like to a caller:

    ======================  ===========================  ============================
    failure                 a download raises            a metadata request raises
    ======================  ===========================  ============================
    GATED, NOT_GRANTED      GatedRepoError (401, 403)    the same
    NO_REPO                 RepositoryNotFoundError      the same
    MISSING                 RemoteEntryNotFoundError     the same
    ALLOWANCE_USED_UP       EgressLimitError (402)       the same
    UNAUTHORIZED            HfHubHTTPError (401)         the same
    FORBIDDEN               LocalEntryNotFoundError      HfHubHTTPError (403)
    BAD_REQUEST             LocalEntryNotFoundError      BadRequestError (400)
    SERVER_ERROR            LocalEntryNotFoundError      HfHubHTTPError (500)
    RATE_LIMITED            LocalEntryNotFoundError      HfHubHTTPError (429)
    UNREACHABLE, TIMED_OUT  LocalEntryNotFoundError      the transport error itself
    PROXY_REFUSED           the transport error itself   the same
    OFFLINE                 LocalEntryNotFoundError      OfflineModeIsEnabled
    CUT                     the transport error itself   (a metadata request has no
    STORAGE_ERROR           HfHubHTTPError (500)          transfer: these never
    STORAGE_RATE_LIMITED    HfHubHTTPError (429)          reach it)
    ======================  ===========================  ============================

A ``LocalEntryNotFoundError`` is raised FROM what the request met: the HTTP error of that
status, or the transport error. What is no answer of the Hub at all is given to
:meth:`FakeHub.fail` as the exception itself: :func:`local_fault` for a full disk or a
directory nobody may write to, a ``TypeError`` for a bug.

The transfer modelled is the HTTP one. A file the Hub keeps in Xet storage is
transferred by native code (``hf_xet``) when that is installed, and what fails there is
none of the classes above: a ``RuntimeError``, or an ``OSError`` that carries a message
and no errno. A test of such a failure scripts the exception itself.

``source_backup`` remembers a refusal and an unreachable Hub, and for some minutes
answers from that memory without asking. ``conftest.py`` empties the memory before every
test; within one, :class:`FakeClock` is the clock it goes by.

Nothing here reaches the network, and nothing here keeps a real credential: a token
that is the one of the environment is recorded as :data:`AMBIENT_TOKEN`, so no assertion
message can print it.
"""

import base64
import hashlib
import importlib
import inspect
import io
import os
import re
import tarfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union
from urllib.parse import unquote

import huggingface_hub
import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub import errors as hub_errors
from huggingface_hub.utils import hf_raise_for_status

from planktonzilla.dataset_import import source_backup

# The HTTP library the INSTALLED client is built on, asked of the client itself. It has
# been requests, then httpx, and is httpx2 in 2.x; httpx and httpx2 are both installed
# here and their classes are unrelated, so an ``httpx.ConnectError`` written down by
# hand would be a class the client never raises.
http = importlib.import_module(hub_errors.HfHubHTTPError.__mro__[1].__module__.partition(".")[0])

REPO_ID = "plankton-tests/raw-backup"
REVISION = "0123456789abcdef0123456789abcdef01234567"

# What a call record holds in place of a token found in the environment (``HF_TOKEN`` or
# its older name): the importer configs read ``HF_TOKEN``, so a test that composes one
# hands the token of the environment to the fake. (``conftest.py`` has put a placeholder
# in the variable by then; a record must not depend on that, nor show what it is.)
AMBIENT_TOKEN = "<the token of this environment>"

# The address the Hub redirects a large file's transfer to: short-lived and SIGNED, so
# nothing of its query string may reach a message or a log. It is as long as real ones
# are, because the client shortens a long address to its LAST 40 characters when it
# quotes one, and of a signed address those are the end of the signature.
SIGNED_URL = (
    "https://cdn.example/repos/9f/3c/blob?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Expires=3600&X-Amz-Signature=SECRET&token=abc"
)
SIGNED_URL_SECRETS = ("X-Amz-Signature", "SECRET", "token=abc")

DOWNLOAD = "hf_hub_download"
METADATA = "get_hf_file_metadata"

# The two requests of a download. ASKING is the one that asks the Hub about the file
# (it is also the only request of the metadata function); TRANSFER brings the bytes.
ASKING = "asking"
TRANSFER = "transfer"

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256_ETAG = re.compile(r"[0-9a-f]{64}")

# The client's own words, for the errors it composes itself.
_NOT_LOCATED = (
    "An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local "
    "cache. Please check your connection and try again or make sure your Internet connection is on."
)
_FORCE_FAILED = "Force download failed due to the above error."
_FORCE_OFFLINE = "Cannot pass 'force_download=True' when offline mode is enabled."
_WRONG_SIZE = (
    "Consistency check failed: file should be of size {expected} but has size {actual} ({shown}).\n"
    "This is usually due to network issues while downloading the file. Please retry with `force_download=True`."
)


# --- Failures ----------------------------------------------------------------------------


@dataclass(frozen=True)
class HubFailure:
    """One way the Hub lets a request down, described as it happens ON THE WIRE.

    The wire is described, and not an exception, because the client does not raise one
    thing per failure: what a caller sees depends on the function, on
    ``force_download`` and on what is on disk. :class:`FakeHub` applies those rules.

    Attributes:
        name: For test ids and messages.
        stage: :data:`ASKING` or :data:`TRANSFER`: the request that fails.
        status: The HTTP status of the Hub's answer; None when there is no answer.
        code: The answer's ``X-Error-Code``, which is what the client reads to tell a
            gated repo from a missing file.
        message: The answer's ``X-Error-Message``.
        no_answer: Given the request, the transport error raised instead of an answer.
    """

    name: str
    stage: str = ASKING
    status: Optional[int] = None
    code: Optional[str] = None
    message: Optional[str] = None
    no_answer: Optional[Callable] = None

    def response(self, request):
        """The Hub's answer to ``request``, or None when this failure is the absence of one."""
        if self.status is None:
            return None
        headers = {key: value for key, value in (("X-Error-Code", self.code), ("X-Error-Message", self.message)) if value}
        return http.Response(self.status, headers=headers, request=request)

    def error(self, url: str, method: str = "HEAD") -> Exception:
        """The exception the client's request to ``url`` raises, built by the client's own code."""
        request = http.Request(method, url)
        response = self.response(request)
        if response is None:
            return self.no_answer(request)
        try:
            hf_raise_for_status(response)
        except hub_errors.HfHubHTTPError as error:
            return error
        raise AssertionError(f"HTTP {self.status} is not an answer the client raises for")

    def __str__(self) -> str:
        return self.name


# No token, or a token the Hub does not know, on a gated repo.
GATED = HubFailure(
    "gated",
    status=401,
    code="GatedRepo",
    message="Access to this dataset is restricted. You must be authenticated and have access to it. Please log in.",
)
# A valid token of an account that was not granted access.
NOT_GRANTED = HubFailure(
    "not-granted",
    status=403,
    code="GatedRepo",
    message="Access to this dataset is restricted and you are not in the authorized list. Visit the repo to ask for access.",
)
NO_REPO = HubFailure("no-repo", status=404, code="RepoNotFound", message="Repository not found")
# The file is not at that revision, or the revision itself is gone: one answer for both.
MISSING = HubFailure("missing", status=404, code="EntryNotFound", message="Entry not found")
# The account in use has downloaded more than it is allowed to: the Hub serves it no file until that changes.
ALLOWANCE_USED_UP = HubFailure(
    "allowance-used-up",
    status=402,
    code="EgressLimitReached",
    message=(
        "You've downloaded 1.2 TB over the last 30 days, compared to your account's egress allowance of 1 TB. "
        "Upgrade to PRO for a higher allowance."
    ),
)
# A 401 and a 403 that are not about a gated repo: a malformed token, a blocked address.
UNAUTHORIZED = HubFailure("unauthorized", status=401, message="Invalid credentials in Authorization header")
FORBIDDEN = HubFailure("forbidden", status=403, message="Forbidden")
# An answer that is none of the above and no outage either: a status the Hub gives one request, not a repo.
BAD_REQUEST = HubFailure("bad-request", status=400, message="Bad request")
# The Hub itself answers 500 or 429 to the question about the file. A download keeps
# asking (5 times, with backoff) and then reports that it could not locate the file.
SERVER_ERROR = HubFailure("server-error", status=500)
RATE_LIMITED = HubFailure("rate-limited", status=429)
UNREACHABLE = HubFailure(
    "unreachable", no_answer=lambda request: http.ConnectError("[Errno 111] Connection refused", request=request)
)
TIMED_OUT = HubFailure("timed-out", no_answer=lambda request: http.ReadTimeout("The read operation timed out", request=request))
# A proxy between this machine and the Hub refuses to pass the request on. The one failure to connect
# that a download does not rewrap.
PROXY_REFUSED = HubFailure("proxy-refused", no_answer=lambda request: http.ProxyError("403 Forbidden", request=request))
# ``HF_HUB_OFFLINE=1``: the client refuses to send the request at all.
OFFLINE = HubFailure(
    "offline",
    no_answer=lambda request: hub_errors.OfflineModeIsEnabled(
        f"Cannot reach {request.url}: offline mode is enabled. "
        "To disable it, please unset the `HF_HUB_OFFLINE` environment variable."
    ),
)
# The Hub answered, the transfer started, and the connection died under it.
CUT = HubFailure(
    "cut",
    stage=TRANSFER,
    no_answer=lambda request: http.ReadError("peer closed connection without sending complete message body", request=request),
)
# The Hub answered, and the storage host it redirected to did not serve the bytes.
STORAGE_ERROR = HubFailure("storage-error", stage=TRANSFER, status=500)
STORAGE_RATE_LIMITED = HubFailure("storage-rate-limited", stage=TRANSFER, status=429)


class TransportError(Exception):
    """A failure of no class the client knows: a plain ``Exception``, as a transfer library may raise."""


def signed_url_error() -> TransportError:
    """A transport error that quotes the signed address it failed on, as real ones do."""
    return TransportError(f"Connection reset by peer while downloading {SIGNED_URL}")


def local_fault(code: int) -> OSError:
    """What this machine's own disk raises under a download: ``local_fault(errno.ENOSPC)`` is a full disk.

    The class is the one Python gives that errno (``PermissionError`` for ``EACCES``), as
    it is when the client's write fails. It is no failure of the Hub, and
    ``source_backup`` must not report it as one.
    """
    return OSError(code, os.strerror(code))


class FakeClock:
    """The clock ``source_backup`` remembers outages by, in a test's hands: it moves when told to, and no test sleeps.

    ``clock = FakeClock().install(monkeypatch)``, then ``clock.advance(source_backup.ACCESS_COOL_DOWN)``
    is a quarter of an hour gone by.
    """

    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        """Let ``seconds`` go by."""
        self.now += seconds

    def install(self, monkeypatch) -> "FakeClock":
        """Take the place of the module's clock until the test ends."""
        monkeypatch.setattr(source_backup, "_now", self)
        return self


@dataclass
class _Scripted:
    failure: object
    path: Optional[str]
    remaining: Optional[int]
    functions: tuple

    def stage(self, function: str) -> str:
        if isinstance(self.failure, HubFailure):
            return self.failure.stage
        # An exception given as such is raised as it is, where nothing rewrites it: the
        # transfer of a download, the one request of the metadata function.
        return TRANSFER if function == DOWNLOAD else ASKING

    def error(self, url: str, method: str) -> BaseException:
        if isinstance(self.failure, HubFailure):
            return self.failure.error(url, method)
        return self.failure if isinstance(self.failure, BaseException) else self.failure()


# --- The Hub -----------------------------------------------------------------------------


@dataclass
class HubCall:
    """One call of one of the two functions, as :class:`FakeHub` received it.

    Attributes:
        function: :data:`DOWNLOAD` or :data:`METADATA`.
        repo_id, repo_type, revision, filename: The file asked for; for a metadata call
            they are read back from its ``url``, and are None when it names no dataset file.
        local_dir: Where a download was told to put the file, as given (not resolved).
        token: The token given, or :data:`AMBIENT_TOKEN` in place of the environment's.
        force_download, tqdm_class: The download's arguments of those names.
        library_name, library_version: How the caller identified itself.
        url, timeout: The metadata call's arguments of those names.
        outcome: ``written`` (the bytes were delivered), ``reused`` (a file on disk was
            handed back and nothing was written), ``answered`` (metadata) or ``raised``.
    """

    function: str
    repo_id: Optional[str] = None
    repo_type: Optional[str] = None
    revision: Optional[str] = None
    filename: Optional[str] = None
    local_dir: Optional[Path] = None
    token: object = None
    force_download: bool = False
    tqdm_class: Optional[type] = None
    library_name: Optional[str] = None
    library_version: Optional[str] = None
    url: Optional[str] = None
    timeout: Optional[float] = None
    outcome: str = "raised"


@dataclass(frozen=True)
class Pinned:
    """One synthetic file for :func:`write_pins` and :meth:`FakeHub.holding`, where bare bytes say too little.

    Attributes:
        data: Its bytes; the pin's size and sha256 are computed from them.
        origin: The pin's origin; None for ``https://publisher.example/<path in the repo>``.
        route: The pin's route.
        small: True for a file the Hub stores in plain git rather than LFS: its etag is
            a git blob id, so the Hub can confirm its size and not its sha256.
    """

    data: bytes
    origin: Optional[str] = None
    route: str = "download"
    small: bool = False


class FakeHub:
    """The backup repo, in memory: its files at one revision, and the pins that describe them.

    ``add`` puts a file in the repo AND pins it, so the pins describe what the repo
    holds until a test says otherwise: ``replace`` and ``remove`` change the repo and
    leave the pins alone (the backup no longer matches its pins), ``corrupt`` spoils
    transfers, ``fail`` makes requests fail.

    Attributes:
        repo_id, revision: The repo's coordinates.
        files: ``{path in the repo: bytes}``, what the repo holds now. A file held by
            its pin alone (:meth:`of_pins`) is not in it: the repo can answer about it
            and cannot deliver it.
        calls: Every call received, in order (see :attr:`downloads`, :attr:`probes`).
        max_calls: More calls than this fail the test: code that asks for ever is
            looping, and a failed test is a better report of it than a hung one.
    """

    def __init__(self, files: Optional[dict] = None, *, repo_id: str = REPO_ID, revision: str = REVISION):
        self.repo_id = repo_id
        self.revision = revision
        self.files = {}
        self.calls = []
        self.max_calls = 100
        self._entries = {}
        self._described = {}
        self._small = set()
        self._scripted = []
        self._spoiled = {}
        # Importers ask about several files at once, from a pool of threads.
        self._lock = threading.RLock()
        for path, data in (files or {}).items():
            self.add(path, data)

    @classmethod
    def holding(cls, sources: dict, *, repo_id: str = REPO_ID, revision: str = REVISION) -> "FakeHub":
        """A Hub holding ``{source: {file name: bytes or Pinned}}``, each file at ``<source>/<file name>``."""
        hub = cls(repo_id=repo_id, revision=revision)
        for source, files in sources.items():
            for name, spec in files.items():
                spec = spec if isinstance(spec, Pinned) else Pinned(spec)
                hub.add(f"{source}/{name}", spec.data, origin=spec.origin, route=spec.route, small=spec.small)
        return hub

    @classmethod
    def of_pins(cls, pins: dict, *, small=()) -> "FakeHub":
        """A Hub holding every file ``pins`` names, each known BY ITS PIN ALONE: its size and sha256, no bytes.

        For pins of real archives (the packaged file names tens of gigabytes): the Hub
        answers a question about any of them as it would for the file itself, which is
        all a pre-flight asks, and a download of one fails the test. :meth:`pins` gives
        ``pins`` back, entry for entry.

        Args:
            pins: A pins mapping, as ``source_backup.load_backup_pins`` returns it.
            small: Paths the Hub keeps in plain git rather than LFS. Its etag for those
                is a git blob id, which no pin can foretell, so it confirms their size only.
        """
        pins = source_backup.validate_backup_pins(pins, where="FakeHub.of_pins")
        hub = cls(repo_id=pins["repo_id"], revision=pins["revision"])
        for source in pins["sources"]:
            for entry in source_backup.source_backup(pins, source).entries:
                hub._entries[entry.path] = hub._described[entry.path] = entry
        unknown = set(small) - set(hub._described)
        if unknown:
            pytest.fail(f"FakeHub.of_pins: no pin names {sorted(unknown)}")
        hub._small.update(small)
        return hub

    # ... What the repo holds, and its pins .................................................

    def add(
        self, path: str, data: bytes, *, origin: Optional[str] = None, route: str = "download", small: bool = False
    ) -> source_backup.BackupEntry:
        """Put ``data`` at ``path`` (``<source>/<file name>``) and pin it; returns the pin."""
        entry = source_backup.BackupEntry(
            path=path,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            origin=f"https://publisher.example/{path}" if origin is None else origin,
            route=route,
        )
        self.files[path] = data
        self._entries[path] = entry
        self._described.pop(path, None)
        (self._small.add if small else self._small.discard)(path)
        return entry

    def replace(self, path: str, data: bytes) -> None:
        """The repo now holds ``data`` at ``path``; its pin still describes the old bytes."""
        self._described.pop(path, None)
        self.files[path] = data

    def remove(self, path: str) -> None:
        """The repo no longer holds ``path``; its pin stays."""
        if self._described.pop(path, None) is None:
            del self.files[path]

    def corrupt(self, path: str, *, times: Optional[int] = 1, data: Optional[bytes] = None) -> None:
        """The next ``times`` transfers of ``path`` (None: all) deliver other bytes than the repo holds.

        By default bytes of the right length, the damage only a checksum catches. Given
        ``data`` of another length the transfer fails instead, as it does in the client,
        which compares what arrived with the size the Hub announced.
        """
        self._spoiled[path] = [times, data]

    def transfer(self, path: str) -> bytes:
        """The bytes ONE transfer of ``path`` delivers: what the repo holds, unless :meth:`corrupt` spoiled it."""
        with self._lock:
            held = self.files[path]
            spoiled = self._spoiled.get(path)
            if spoiled is None or spoiled[0] == 0:
                return held
            if spoiled[0] is not None:
                spoiled[0] -= 1
            if spoiled[1] is not None:
                return spoiled[1]
            if not held:
                pytest.fail(f"FakeHub: «{path}» is empty, there is nothing to corrupt in it.")
            return bytes(byte ^ 0xFF for byte in held)

    def etag(self, path: str) -> str:
        """The Hub's etag of what it holds at ``path``: the sha256 for an LFS file, a git blob id for a small one."""
        described = self._described.get(path)
        if described is not None:
            # No bytes to hash for a blob id: any 40 hex digits tell a caller what a real one does, which is nothing.
            small_id = hashlib.sha1(described.sha256.encode(), usedforsecurity=False).hexdigest()
            return small_id if path in self._small else described.sha256
        data = self.files[path]
        if path in self._small:
            return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
        return hashlib.sha256(data).hexdigest()

    def size(self, path: str) -> int:
        """How many bytes the Hub says it holds at ``path``."""
        described = self._described.get(path)
        return len(self.files[path]) if described is None else described.size

    def entry(self, path: str) -> source_backup.BackupEntry:
        """The pin of ``path``."""
        return self._entries[path]

    def backup(self, source: str) -> source_backup.SourceBackup:
        """The pins of one source, as the importer's ``SourceBackup``."""
        return source_backup.source_backup(self.pins(), source)

    def backups(self) -> dict:
        """``{source: SourceBackup}`` for every source pinned."""
        return {source: self.backup(source) for source in self.pins()["sources"]}

    def pins(self) -> dict:
        """The pins mapping: every file added, grouped by source in the order they were added."""
        sources = {}
        for path, entry in self._entries.items():
            item = {key: getattr(entry, key) for key in source_backup.ENTRY_KEYS}
            sources.setdefault(path.split("/", 1)[0], []).append(item)
        pins = {"format": source_backup.PINS_FORMAT, "repo_id": self.repo_id, "revision": self.revision, "sources": sources}
        return source_backup.validate_backup_pins(pins, where="FakeHub")

    def write_pins(self, directory, file_name: str = "raw_backup_pins.json") -> Path:
        """Write the pins file into ``directory``, as the committed one is written; returns its path."""
        path = Path(directory) / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        # Bytes, so that no platform rewrites the line ends of a file compared byte for byte.
        path.write_bytes(source_backup.render_backup_pins(self.pins()).encode("utf-8"))
        return path

    # ... Failures ...........................................................................

    def fail(
        self,
        failure: Union[HubFailure, BaseException, Callable],
        *,
        path: Optional[str] = None,
        times: Optional[int] = None,
        on: Union[str, tuple] = (DOWNLOAD, METADATA),
    ) -> "FakeHub":
        """Make requests fail.

        Args:
            failure: A :class:`HubFailure` (``GATED``, ``UNREACHABLE``, ``MISSING``,
                ``CUT``, ...), which each function turns into the exception the client
                raises for it (the table at the top of this file); or an exception, or
                a callable that makes one, raised exactly as given by the transfer of a
                download or by a metadata request.
            path: The file it concerns; None for every file of the repo.
            times: How many requests fail before the Hub recovers; None for all.
            on: :data:`DOWNLOAD`, :data:`METADATA` or both.
        """
        functions = (on,) if isinstance(on, str) else tuple(on)
        self._scripted.append(_Scripted(failure, path, times, functions))
        return self

    def recover(self) -> None:
        """Forget every failure and every spoiled transfer.

        The Hub is well again; ``source_backup`` may still REMEMBER that it was not, and
        go on answering from that memory. A test that wants the next request to reach
        the Hub lets the cool-down go by (:class:`FakeClock`) or calls
        ``source_backup.forget_outages()``.
        """
        self._scripted.clear()
        self._spoiled.clear()

    # ... The two functions ..................................................................

    def install(self, monkeypatch) -> "FakeHub":
        """Stand in for the two Hub functions of ``source_backup`` until the test ends."""
        monkeypatch.setattr(source_backup, DOWNLOAD, self.hf_hub_download)
        monkeypatch.setattr(source_backup, METADATA, self.get_hf_file_metadata)
        return self

    @property
    def downloads(self) -> list:
        """The download calls, in order."""
        return [call for call in self.calls if call.function == DOWNLOAD]

    @property
    def probes(self) -> list:
        """The metadata calls, in order."""
        return [call for call in self.calls if call.function == METADATA]

    def hf_hub_download(self, *args, **kwargs) -> str:
        """``huggingface_hub.hf_hub_download`` into a ``local_dir``."""
        asked = _bind(huggingface_hub.hf_hub_download, args, kwargs, DOWNLOAD_NOT_MODELLED)
        filename = asked["filename"]
        repo_type = asked["repo_type"] or "model"
        revision = asked["revision"] or hub_constants.DEFAULT_REVISION
        forced = bool(asked["force_download"])
        call = HubCall(
            DOWNLOAD,
            repo_id=asked["repo_id"],
            repo_type=repo_type,
            revision=revision,
            filename=filename,
            local_dir=None if asked["local_dir"] is None else Path(asked["local_dir"]),
            token=_shown(asked["token"]),
            force_download=forced,
            tqdm_class=asked["tqdm_class"],
            library_name=asked["library_name"],
            library_version=asked["library_version"],
        )
        self._record(call)
        if call.local_dir is None:
            pytest.fail(
                "FakeHub: hf_hub_download without local_dir would write to the user's shared cache; it is not modelled."
            )

        local_dir = call.local_dir.expanduser().resolve()
        target = local_dir.joinpath(*filename.split("/"))
        bookkeeping = local_dir.joinpath(".cache", "huggingface", "download", *f"{filename}.metadata".split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        bookkeeping.parent.mkdir(parents=True, exist_ok=True)

        known = _read_bookkeeping(bookkeeping, target)
        if not forced and target.is_file() and known is not None and known[0] == revision and _COMMIT.fullmatch(revision):
            return _done(call, "reused", target)

        url = huggingface_hub.hf_hub_url(asked["repo_id"], filename, repo_type=repo_type, revision=revision)
        try:
            etag = self._ask(DOWNLOAD, call, url)
        except (hub_errors.RemoteEntryNotFoundError, hub_errors.RevisionNotFoundError, http.ProxyError):
            raise
        except _HUB_NOT_ASKED as error:
            if target.is_file() and not forced:
                return _done(call, "reused", target)
            if forced:
                offline = isinstance(error, hub_errors.OfflineModeIsEnabled)
                raise ValueError(_FORCE_OFFLINE if offline else _FORCE_FAILED) from error
            unauthorized = isinstance(error, hub_errors.HfHubHTTPError) and error.response.status_code == 401
            if unauthorized or isinstance(error, (hub_errors.RepositoryNotFoundError, hub_errors.EgressLimitError)):
                raise
            raise hub_errors.LocalEntryNotFoundError(_NOT_LOCATED) from error

        if not forced and target.is_file():
            same_etag = known is not None and known[1] == etag
            same_bytes = known is None and _SHA256_ETAG.fullmatch(etag) and _sha256(target.read_bytes()) == etag
            if same_etag or same_bytes:
                _write_bookkeeping(bookkeeping, self.revision, etag)
                return _done(call, "reused", target)

        if filename in self._described:
            pytest.fail(f"FakeHub: «{filename}» is held by its pin alone (of_pins): it can be asked about, not downloaded.")

        bytes_url = _bytes_url(url, etag)
        # Into a temporary file of this call's own, moved into place when complete: no reader sees half a
        # file, and nothing of a failed transfer is left for a later call to find, let alone to resume.
        partial = _partial_path(bookkeeping, etag)
        try:
            with partial.open("wb") as received:
                scripted = self._take(DOWNLOAD, filename, TRANSFER)
                if scripted is not None:
                    raise scripted.error(bytes_url, "GET")
                expected = len(self.files[filename])
                data = self.transfer(filename)
                # The client names the file as the storage host does (a Content-Disposition
                # header), and by the address it asked when the host names none. That second,
                # rarer case is the one modelled: it is the one that can leak a signed address.
                shown = bytes_url if len(bytes_url) <= 40 else f"(…){bytes_url[-40:]}"
                if asked["tqdm_class"] is not None:  # None is the client's own bar, which is not this double's business
                    with asked["tqdm_class"](unit="B", unit_scale=True, total=len(data), initial=0, desc=shown) as bar:
                        received.write(data)
                        bar.update(len(data))
                else:
                    received.write(data)
                if len(data) != expected:
                    raise OSError(_WRONG_SIZE.format(expected=expected, actual=len(data), shown=shown))
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        _write_bookkeeping(bookkeeping, self.revision, etag)
        return _done(call, "written", target)

    def leave_killed_download(self, local_dir, path: str, *, received: Optional[bytes] = None) -> Path:
        """Leave in ``local_dir`` what a download of ``path`` leaves when its process is KILLED in mid-transfer.

        That is the client's bookkeeping folders and the temporary file the transfer
        was writing to, holding ``received`` (default: the first half of the file), and
        neither the file nor a record of it. A failed call removes its temporary file; a
        killed one cannot, and no later call does it for it: each one writes to a
        temporary file of a new name. Returns the path of the one left behind.

        ``local_dir`` is what the client was given, which for ``source_backup`` is
        ``<directory>/<first 16 hex of the file's sha256>``.
        """
        local_dir = Path(local_dir)
        bookkeeping = local_dir.joinpath(".cache", "huggingface", "download", *f"{path}.metadata".split("/"))
        local_dir.joinpath(*path.split("/")).parent.mkdir(parents=True, exist_ok=True)
        bookkeeping.parent.mkdir(parents=True, exist_ok=True)
        partial = _partial_path(bookkeeping, self.etag(path))
        partial.write_bytes(self.files[path][: len(self.files[path]) // 2] if received is None else received)
        return partial

    def get_hf_file_metadata(self, *args, **kwargs):
        """``huggingface_hub.get_hf_file_metadata``."""
        asked = _bind(huggingface_hub.get_hf_file_metadata, args, kwargs, METADATA_NOT_MODELLED)
        url = asked["url"]
        repo_id, repo_type, revision, filename = _locate(url)
        call = HubCall(
            METADATA,
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            filename=filename,
            token=_shown(asked["token"]),
            library_name=asked["library_name"],
            library_version=asked["library_version"],
            url=url,
            timeout=asked["timeout"],
        )
        self._record(call)
        etag = self._ask(METADATA, call, url)
        call.outcome = "answered"
        return huggingface_hub.HfFileMetadata(
            commit_hash=self.revision,
            etag=etag,
            location=_bytes_url(url, etag),
            size=self.size(filename),
            xet_file_data=None,
        )

    # ... Internals ..........................................................................

    def _record(self, call: HubCall) -> None:
        with self._lock:
            self.calls.append(call)
            too_many = len(self.calls) > self.max_calls
        if too_many:
            pytest.fail(f"FakeHub: more than {self.max_calls} Hub calls, the last one {call}; the code under test is looping.")

    def _ask(self, function: str, call: HubCall, url: str) -> str:
        """Answer the request that asks about a file: its etag, or the failure raised as that request raises it."""
        scripted = self._take(function, call.filename, ASKING)
        if scripted is not None:
            raise scripted.error(url, "HEAD")
        if call.repo_type != "dataset" or call.repo_id != self.repo_id:
            raise NO_REPO.error(url)
        if call.revision != self.revision or not (call.filename in self.files or call.filename in self._described):
            raise MISSING.error(url)
        return self.etag(call.filename)

    def _take(self, function: str, path: Optional[str], stage: str) -> Optional[_Scripted]:
        with self._lock:
            for scripted in self._scripted:
                concerns = scripted.path is None or scripted.path == path
                due = concerns and function in scripted.functions and scripted.stage(function) == stage
                if due and scripted.remaining != 0:
                    if scripted.remaining is not None:
                        scripted.remaining -= 1
                    return scripted
        return None


# What the client's question about a file may raise that a download does not pass on as it is.
_HUB_NOT_ASKED = (
    http.NetworkError,
    http.TimeoutException,
    http.RemoteProtocolError,
    hub_errors.OfflineModeIsEnabled,
    hub_errors.HfHubHTTPError,
)

# Arguments the client accepts and this double has no behaviour for. Passing one fails
# the test rather than being silently ignored, so nobody builds on a guess.
DOWNLOAD_NOT_MODELLED = ("subfolder", "cache_dir", "user_agent", "local_files_only", "headers", "endpoint", "dry_run")
METADATA_NOT_MODELLED = ("user_agent", "headers", "endpoint", "retry_on_errors")


def _bind(function, args, kwargs, not_modelled) -> dict:
    """The call's arguments by name, bound to the REAL function's signature.

    A call the real function would reject (an unknown keyword, a missing argument) is
    rejected here in the same way, with a ``TypeError``.
    """
    signature = inspect.signature(function)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    for name in not_modelled:
        if bound.arguments[name] != signature.parameters[name].default:
            pytest.fail(f"FakeHub: {function.__name__}({name}=...) is not modelled.")
    return bound.arguments


def _done(call: HubCall, outcome: str, target: Path) -> str:
    call.outcome = outcome
    return str(target)


def _shown(token):
    """``token`` as a call record may hold it: never a credential of the environment."""
    if not isinstance(token, str) or not token:
        return token
    # The variables, and never the client's own ``get_token()``: that one also looks for a saved login, and
    # to answer it may exchange or refresh a token over the network and write the saved login back.
    ambient = {os.environ.get(name, "").strip() for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")} - {""}
    return AMBIENT_TOKEN if token.strip() in ambient else token


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bytes_url(url: str, etag: str) -> str:
    """Where a file's bytes come from: a large (LFS) file is redirected to a signed address, a small one is not."""
    return SIGNED_URL if _SHA256_ETAG.fullmatch(etag) else url


def _partial_path(bookkeeping: Path, etag: str) -> Path:
    """Where ONE download of a file writes until it is complete, named as the client names it.

    Beside the file's record, under a name made of the record's, the file's etag and
    eight characters drawn for this call alone.
    """
    record = base64.urlsafe_b64encode(hashlib.sha1(bookkeeping.name.encode(), usedforsecurity=False).digest()).decode()
    return bookkeeping.with_name(f"{record}.{etag}.{uuid.uuid4().hex[:8]}.incomplete")


def _read_bookkeeping(path: Path, target: Path) -> Optional[tuple]:
    """``(commit, etag)`` as the client recorded them for the file at ``target``, while it still believes them.

    It stops believing its record when the file is newer than the record by more than a
    second: somebody wrote to the file since. A record it cannot read, it deletes.
    """
    try:
        commit, etag, written = path.read_text(encoding="utf-8").splitlines()[:3]
        written = float(written)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        path.unlink(missing_ok=True)
        return None
    try:
        return (commit, etag) if target.stat().st_mtime - 1 <= written else None
    except FileNotFoundError:
        return None


def _write_bookkeeping(path: Path, commit: str, etag: str) -> None:
    path.write_text(f"{commit}\n{etag}\n{time.time()}\n", encoding="utf-8")


def _locate(url: str) -> tuple:
    """``(repo_id, repo_type, revision, filename)`` of a dataset file's resolve URL; Nones for any other address."""
    prefix = f"{hub_constants.ENDPOINT}/datasets/"
    parts = url[len(prefix) :].split("/", 4) if url.startswith(prefix) else []
    if len(parts) != 5 or parts[2] != "resolve":
        return None, None, None, None
    return f"{parts[0]}/{parts[1]}", "dataset", unquote(parts[3]), unquote(parts[4])


# --- Pins --------------------------------------------------------------------------------


def write_pins(
    directory, sources: dict, *, repo_id: str = REPO_ID, revision: str = REVISION, file_name: str = "raw_backup_pins.json"
) -> tuple:
    """Write a valid pins file for synthetic sources; returns ``(its path, {source: SourceBackup})``.

    Args:
        directory: Where to write it (a ``tmp_path``).
        sources: ``{source: {file name: bytes or Pinned}}``. Each file is pinned at
            ``<source>/<file name>`` with the size and sha256 of its bytes.
        repo_id, revision: The backup repo the pins name.
        file_name: The file's name in ``directory``.

    An importer takes the path as its ``backup_pins``. A test that also needs the Hub
    builds ``FakeHub.holding(sources)`` and uses its ``write_pins``: same pins.
    """
    hub = FakeHub.holding(sources, repo_id=repo_id, revision=revision)
    return hub.write_pins(directory, file_name), hub.backups()


# --- Tar shards --------------------------------------------------------------------------


def tar_shard(members: dict, *, sort: bool = True) -> bytes:
    """A tar shard as ``pz_backup_sources`` packs one, plus whatever a hostile one could hold.

    Args:
        members: ``{member name: bytes}`` for regular files. The name is written as it
            is, so ``"../escape"`` and ``"/abs"`` are members like any other. A value
            made by :func:`symlink_member`, :func:`hardlink_member`,
            :func:`directory_member`, :func:`device_member`, :func:`fifo_member` or
            :func:`sparse_member` is written as that kind of member under the key's name.
        sort: Sort the members by name, as the packer does. False keeps the mapping's order.

    The packer's layout: PAX format, members sorted, and one owner, mode and mtime for
    all, so the same files always give the same bytes.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(members) if sort else members:
            content = members[name]
            info = content if isinstance(content, tarfile.TarInfo) else tarfile.TarInfo()
            info.name = name
            info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = 0, 0o644, 0, 0, "", ""
            if isinstance(content, tarfile.TarInfo):
                # Zeros for whatever the member stores in the shard (nothing, but for a sparse one).
                tar.addfile(info, io.BytesIO(bytes(info.size)) if info.size else None)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def write_shard(path, members: dict, *, sort: bool = True) -> Path:
    """Write :func:`tar_shard` of ``members`` to ``path``; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tar_shard(members, sort=sort))
    return path


def _special_member(kind: bytes, linkname: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo()
    info.type, info.linkname = kind, linkname
    return info


def symlink_member(target: str) -> tarfile.TarInfo:
    """A symbolic link to ``target``, for :func:`tar_shard`."""
    return _special_member(tarfile.SYMTYPE, target)


def hardlink_member(target: str) -> tarfile.TarInfo:
    """A hard link to the member named ``target``, for :func:`tar_shard`."""
    return _special_member(tarfile.LNKTYPE, target)


def directory_member() -> tarfile.TarInfo:
    """A directory, for :func:`tar_shard`."""
    return _special_member(tarfile.DIRTYPE)


def device_member() -> tarfile.TarInfo:
    """A character device (``/dev/null``'s numbers), for :func:`tar_shard`."""
    info = _special_member(tarfile.CHRTYPE)
    info.devmajor, info.devminor = 1, 3
    return info


def fifo_member() -> tarfile.TarInfo:
    """A named pipe, for :func:`tar_shard`."""
    return _special_member(tarfile.FIFOTYPE)


def sparse_member(announced_size: int) -> tarfile.TarInfo:
    """A sparse file announced as ``announced_size`` bytes, of which the shard stores one block, for :func:`tar_shard`.

    A regular file by its type, and the one kind whose size owes nothing to the bytes
    in the shard: read to its end it yields ``announced_size`` bytes, nearly all of them
    the zeros of its hole. NEVER read one to the end in a test.
    """
    info = _special_member(tarfile.REGTYPE)
    info.size = 512
    # GNU's sparse format 0.1, which travels in PAX headers.
    info.pax_headers = {
        "GNU.sparse.size": str(announced_size),
        "GNU.sparse.numblocks": "1",
        "GNU.sparse.map": f"{announced_size - 512},512",
    }
    return info
