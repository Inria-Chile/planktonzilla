"""
(c) Inria
"""

import itertools
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import httpx2
import pytest
import requests
from huggingface_hub import constants as hub_constants
from hydra.core.global_hydra import GlobalHydra

from planktonzilla.dataset_import import source_backup
from planktonzilla.dataset_import.dataset_importer import DatasetImporter
from planktonzilla.dataset_import.metadata import MetadataExtractor
from planktonzilla.planktonzilla_dataset import backup_sources

try:
    import httpx
except ImportError:  # Brought by some dependencies, not by this project, which speaks none of it: guarded where it is.
    httpx = None

try:
    from huggingface_hub.utils import _detect_agent as hub_agent_detection
except ImportError:  # A client from before it named, in its user agent, the AI agent it runs under.
    hub_agent_detection = None


@pytest.fixture(autouse=True)
def _reset_global_hydra():
    """Clear the GlobalHydra singleton after every test.

    Several tests follow the pattern ``hydra.initialize(...)`` ... work ...
    ``GlobalHydra.instance().clear()``. If anything between those two lines raises,
    the trailing clear is skipped and GlobalHydra stays initialized — and the next
    Hydra-using test (e.g. the ``@hydra.main`` training tests) then fails with
    "GlobalHydra is already initialized", so one upstream failure cascades into many.
    Clearing in a teardown finalizer makes that leak impossible regardless of how a
    test exits. ``clear()`` is a no-op when nothing is initialized, so this is safe
    for tests that never touch Hydra.
    """
    yield
    GlobalHydra.instance().clear()


@pytest.fixture()
def hydra_conf_path():
    return "./../configs"


@pytest.fixture(autouse=True)
def real_hub_guard(request, monkeypatch):
    """Fail any test that reaches the real Hugging Face Hub through ``source_backup``, or builds the tool a client of it.

    Every import takes its raw files from the Hub backup unless told otherwise, the repo
    behind it is gated, and a developer's container has ``HF_TOKEN`` set. A test that
    builds a real source and forgets to choose its route would download tens of
    gigabytes on that machine and get a 401 on the next one. So the two functions through
    which ``source_backup`` talks to the Hub are a refusal in every test:

      * a test OF the backup route puts ``tests.backup_doubles.FakeHub`` over the refusal
        (``FakeHub(...).install(monkeypatch)``), or replaces
        ``source_backup.fetch_backup_file`` / ``probe_backup_file``;
      * a test of the publisher route says so (``raw_files_from="origin"``).

    The Hub client of ``pz_backup_sources`` is a refusal too, when it is built: the tool
    makes its own (``api or HfApi()``) when it is handed none, and that client talks to
    the repo the config names with whatever credentials it finds, so a run left to it
    would read the real backup and, pushing, delete from it what the test did not stage.
    A test of the tool hands it a stand-in (``api=FakeApi(tmp_path)`` of
    ``test_backup_sources.py``). The files that read the real Hub on purpose
    (:func:`reads_the_real_hub`) are left that client.

    The refusal is ``pytest.fail``, whose exception is not an ``Exception``: the code
    around these calls catches ``Exception`` to turn a failing Hub into a fallback to
    the publisher, and would file an ordinary error as one more reason to fall back. A
    refusal that was swallowed all the same (``except BaseException``, a bare thread)
    fails the test when it ends.

    Yields the list of refusals so far, for the tests of the guard itself: one that
    trips it on purpose empties the list.
    """
    refused = []

    def refusing(function):
        def refuse(*args, **kwargs):
            # The file's coordinates only, never the arguments as they came: one of them is the token.
            if function == "hf_hub_download":
                repo_id = kwargs.get("repo_id", args[0] if args else "?")
                filename = kwargs.get("filename", args[1] if len(args) > 1 else "?")
                asked = f"«{filename}» of {repo_id}"
            else:
                asked = str(kwargs.get("url", args[0] if args else "?")).split("?", 1)[0]
            message = (
                f"This test reached the real Hugging Face Hub: source_backup.{function} was called for {asked}. "
                "No test may use the network. To test the backup route, install tests.backup_doubles.FakeHub "
                "(FakeHub(...).install(monkeypatch)) or replace source_backup.fetch_backup_file / probe_backup_file; "
                'to test the publisher route, build the importer with raw_files_from="origin".'
            )
            refused.append(message)
            pytest.fail(message)

        return refuse

    def refusing_client(*args, **kwargs):
        # Nothing of what it was given, which may hold a token.
        message = (
            "This test was about to build a client of the real Hugging Face Hub: backup_sources.HfApi() was called, "
            "because pz_backup_sources was handed no client of its own. No test may use the network. Pass the tool "
            "a stand-in for the Hub, api=FakeApi(tmp_path) of tests/test_backup_sources.py, wherever it takes one "
            "(backup_sources(cfg, api=...), plan_backup(importers, cfg, api=...))."
        )
        refused.append(message)
        pytest.fail(message)

    for function in ("hf_hub_download", "get_hf_file_metadata"):
        monkeypatch.setattr(source_backup, function, refusing(function))
    if not reads_the_real_hub(request.node):
        monkeypatch.setattr(backup_sources, "HfApi", refusing_client)
    failed_before = request.session.testsfailed
    yield refused
    # A test already reported as failed is not failed a second time here.
    if refused and request.session.testsfailed == failed_before:
        pytest.fail(f"{refused[0]} (The failure raised at that moment was swallowed by the code under test.)")


@pytest.fixture(autouse=True)
def no_remembered_outage():
    """Start every test with nothing remembered about the backup.

    ``source_backup`` remembers, for the whole process, that the backup repo refused a
    request or could not be reached, and answers the next request from that memory
    without asking. The memory is keyed by the repo, and every test that uses
    ``tests.backup_doubles`` asks the same synthetic one: left alone, the refusal one test
    scripts would be the answer the next test gets, whatever it scripted, and which test
    fails would depend on the order they ran in.

    A test OF the memory needs no opt-out: it starts empty, like every other, and puts a
    clock of its own in place of the module's (``tests.backup_doubles.FakeClock``).
    """
    source_backup.forget_outages()
    yield
    source_backup.forget_outages()


@pytest.fixture(autouse=True)
def backup_waits(monkeypatch):
    """Let no test wait while ``source_backup`` waits: its pauses are written down instead of slept.

    Before it asks the Hub again, ``fetch_backup_file`` waits several seconds and
    ``probe_backup_file`` two, through a ``sleep`` argument that an importer has no
    reason to pass. Its default is bound when the function is defined, so replacing
    ``time.sleep`` in a test changes nothing, and every test of a failure that is worth
    another attempt would really wait. Here the DEFAULT of both functions is a list's
    ``append`` for the length of the test; a caller that passes its own ``sleep`` is
    served as usual.

    Yields that list: the seconds each pause would have lasted, in order.
    """
    waited = []
    for function in (source_backup.fetch_backup_file, source_backup.probe_backup_file):
        monkeypatch.setitem(function.__kwdefaults__, "sleep", waited.append)
    yield waited


# What a test finds where the environment holds a Hub token: in the shape of one, and nobody's.
PLACEHOLDER_TOKEN = "hf_" + "x" * 34
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
# The two files that are run by hand, against the real Hub and with the credentials of whoever runs them: a
# token in the environment, or the login ``hf auth login`` saved. Neither is in the selection CI runs.
REAL_HUB_MODULES = ("test_datasets.py", "test_train.py")


def reads_the_real_hub(node) -> bool:
    """True for a test of :data:`REAL_HUB_MODULES`, which the two fixtures below leave the credentials of this machine.

    One rule for both, so that a module cannot be given its token and denied its login,
    or the other way round: the gated dataset those tests read refuses an anonymous
    client, and a placeholder token too.
    """
    return node.path.name in REAL_HUB_MODULES


def hide_ambient_token(monkeypatch) -> list:
    """Put :data:`PLACEHOLDER_TOKEN` in the place of every token variable that is set, until the test ends.

    A variable that is not set stays unset, so that a test sees the same state of the
    environment it would have seen (a token, or none) and the suite passes or fails alike
    with and without one. Returns the names of the variables replaced.
    """
    hidden = [name for name in TOKEN_VARIABLES if os.environ.get(name)]
    for name in hidden:
        monkeypatch.setenv(name, PLACEHOLDER_TOKEN)
    return hidden


@pytest.fixture(autouse=True)
def no_ambient_hub_token(request, monkeypatch):
    """Keep the Hub token of this environment out of every test, and so out of what pytest prints of one.

    The importer configs read ``HF_TOKEN``, so a test that composes one hands the token
    to whatever it calls, and a test that FAILS has the arguments of every frame of its
    traceback printed: the token among them, on the developer's terminal or in a CI log.
    The messages of the guard above and of the doubles are written not to hold it; the
    arguments pytest prints are nobody's to write. ``huggingface_hub`` ships a pytest
    plugin that redacts tokens from reports, but only recent releases do, and it can be
    switched off: a token that never enters the test needs no redaction.

    No test of the selection CI runs has a use for the real token: none may reach the
    network. The files that read the real Hub (:func:`reads_the_real_hub`) are left the
    environment as it is.
    """
    if not reads_the_real_hub(request.node):
        hide_ambient_token(monkeypatch)


_LOGIN_HOMES = itertools.count()


@pytest.fixture(autouse=True)
def no_saved_hub_login(request, monkeypatch, tmp_path_factory):
    """Keep every test away from the Hub login saved on this machine, but those that read the real Hub.

    Asked for a token and given none, ``huggingface_hub`` falls back to the login that
    ``hf auth login`` saved, and that is more than a read: a login made in a browser is
    REFRESHED over the network when it is close to expiry, and written back. A test that
    leaves the token to the client (the importers do, whenever ``HF_TOKEN`` is unset)
    would therefore pass or fail by who runs it, send a developer's credentials to
    whatever stands in for the Hub, and could rewrite their login. So the two files the
    client keeps a login in are, for every test, files of a directory of its own that do
    not exist. ``HF_OIDC_RESOURCE`` goes for the same reason: where it is set (a CI job
    with a trusted publisher) the client exchanges a token over the network before it
    looks anywhere else.

    The environment's ``HF_TOKEN`` is the business of :func:`no_ambient_hub_token`: where
    it is set it stays set, to a placeholder, since the importer configs read it, and the
    doubles record it under a name of their own.

    The files that read the real Hub (:func:`reads_the_real_hub`) are left all of it: they
    read a gated dataset with whatever credentials the client finds, which for many a
    developer is the saved login alone.

    Yields the path of the absent token file, for a test that wants a saved login to be
    found: it makes the file's directory and writes a token of its own there. In a file
    that reads the real Hub, the path of the login file in use, untouched.
    """
    if reads_the_real_hub(request.node):
        yield Path(hub_constants.HF_TOKEN_PATH)
        return
    home = tmp_path_factory.getbasetemp() / "hub-logins" / str(next(_LOGIN_HOMES))
    monkeypatch.setattr(hub_constants, "HF_TOKEN_PATH", str(home / "token"))
    # ``raising=False``: a client from before logins could be refreshed has no such file to keep away from.
    monkeypatch.setattr(hub_constants, "HF_STORED_TOKENS_PATH", str(home / "stored_tokens"), raising=False)
    monkeypatch.delenv("HF_OIDC_RESOURCE", raising=False)
    yield home / "token"


@pytest.fixture(autouse=True)
def no_agent_list_lookup(monkeypatch):
    """Keep the Hub's client from asking the Hub, by itself, for its list of AI agents.

    ``huggingface_hub`` names in its user agent the AI agent (a coding assistant) it runs
    under, if any, and tells them apart by a list it asks the Hub for, without a token, at
    ``{ENDPOINT}/api/agent-harnesses``: the first time a process builds the headers of a
    request or colours a message, unless ``HF_HOME`` holds a copy less than a day old.
    Whether a test sends that request therefore depends on the machine it runs on: not
    where the copy is fresh (a developer who used the client today), but on a CI runner,
    which starts with none, the first test of the run that calls the client sends it, to
    ``huggingface_hub.constants.ENDPOINT``: to a Hub of the test's own on 127.0.0.1, where
    the test pointed it there, which then counts a request the test never made; to the real
    Hub otherwise. So every test finds the list looked up already, and empty: the client
    names no agent, and asks the Hub for nothing it was not told to. The files that read
    the real Hub are no exception: they read a dataset, which the list has no part in.
    """
    if hub_agent_detection is not None:
        monkeypatch.setattr(hub_agent_detection, "_registry", {"standardEnvVars": [], "harnesses": {}})


# The hosts a test may still send a request to: this machine, where a test runs a server of its own.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# The clients that leave by an ``HTTPTransport``: httpx2, which ``huggingface_hub`` speaks, and httpx where it is installed.
HTTPX_CLIENTS = tuple(client for client in (httpx2, httpx) if client is not None)
# Where :func:`no_real_http` keeps the addresses it refused a test, for that test's report.
REFUSED_ADDRESSES = pytest.StashKey[list]()


def address_of(url) -> str:
    """How :func:`no_real_http` names a request for ``url``.

    Its query, which may be signed, and its fragment are left out, and so are a user and
    password before its host.
    """
    parts = urlsplit(str(url))
    # Before the last «@» of the authority stand a user and its password; the host and the port follow it.
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def refusal(address: str) -> str:
    """What :func:`no_real_http` says of a request it refused, for ``address`` as :func:`address_of` gives it."""
    return f"This test was about to send a real HTTP request to {address}. No test may use the network."


def swallowed(address: str) -> str:
    """What :func:`no_real_http` says, as a test ends, of a refusal the code under test swallowed."""
    return f"A real HTTP request to {address} was attempted, and its refusal swallowed by the code under test."


@pytest.fixture(autouse=True)
def no_real_http(request, monkeypatch):
    """Fail a test that would send a real HTTP request, through any of the clients this project's code leaves by.

    The publishers, EcoTaxa, Fairdata and the Hub are doubles wherever a test needs them,
    and so are the probes of them. Whatever goes around a double (a probe nobody replaced,
    a download in what should be a dry run, a client of the Hub nobody handed in) would
    reach the real host, so the door each client leaves by is a refusal while a test runs:

      * ``requests`` (the probes, the backup tool's downloads, EcoTaxa's client,
        Fairdata's resolver): ``HTTPAdapter.send``;
      * ``httpx2``, which ``huggingface_hub`` speaks (an ``HfApi``, ``push_to_hub``,
        ``load_dataset`` or ``DatasetCard.load`` of a Hub repo), and ``httpx`` where it is
        installed: ``HTTPTransport.handle_request`` and
        ``AsyncHTTPTransport.handle_async_request``. A transport a test hands its client
        (``MockTransport``) is none of these, and answers as the test scripted it;
      * ``aiohttp``, under the importers' ``DownloadManager`` (``datasets``, then
        ``fsspec``): ``BaseConnector.connect``, whose refusal ``fsspec`` drops (see
        below).

    Nothing of this project's own code speaks ``urllib`` or opens a socket itself; a
    library that does is not stopped here: ``open_clip``, for weights it has no Hub copy
    of, or ``ftplib``, which ``scripts/mirror_planktonset1.py`` speaks (its tests replace
    ``ftplib.FTP``).

    "While a test runs" is from this fixture's setup to its teardown: the test itself,
    and the fixtures of function scope it uses (all but a few of pytest and of this file,
    set up before this one, that send nothing). A fixture of module or session scope is
    set up before them, even for a test that asks for this one by name, and torn down
    after them, and the top-level code of a test file runs as the file is collected,
    before any test: none of these is stopped, here or by :func:`real_hub_guard` (a
    fixture of function scope too), so none of them may send a request.

    Each door is judged by the address the request is FOR, never by the connection it
    would open: where HTTPS leaves through a proxy on this machine, as it does in some
    containers, every connection goes to a loopback address, and a guard that let those
    through would let everything out. A request for this machine itself goes ahead,
    whichever client sends it: a test may start a server there and point a client at it.
    It is told by its whole host, as the client reads it, which must be one of
    :data:`LOOPBACK_HOSTS` (``127.0.0.1``, ``::1``, ``localhost``): a host whose name
    only begins with one of those, ``localhost.publisher.example`` say, is refused.

    :func:`real_hub_guard` stands in front of this one for ``source_backup`` and
    ``pz_backup_sources``: it refuses their way to the Hub before any request is made,
    with a message that names the double to use instead. A client of the Hub built
    anywhere else is stopped here, at its first request.

    The refusal is ``pytest.fail``, whose exception is not an ``Exception``: it fails the
    test where the request was sent, with a message that names the address. The frame
    that raises it is handed that address alone: pytest prints, with the traceback of a
    test that fails, the arguments of the frame that raised, and the request's own URL
    may hold a user and password or a signed query. Under the importers'
    ``DownloadManager`` it does not get that far. ``fsspec`` sends the request in an
    event loop of its own, catches what it raises with ``except Exception``, drops what
    goes through that, and hands its caller ``None`` for an answer: the code under test
    is given an ordinary error in place of the refusal (an ``AttributeError``, a
    ``TypeError``), which an ``except Exception`` does swallow. The address is named all
    the same: a test that fails has the refusals its failure does not name added to its
    report (:func:`pytest_runtest_makereport`), and one that would pass fails when it
    ends. The files that read the real Hub (:func:`reads_the_real_hub`) are left the
    network, which they use on purpose.

    Yields the addresses refused so far, as :func:`address_of` names them (without a user
    and password, a query, which may be signed, or a fragment): a test of the guard itself
    trips it on purpose and empties the list.
    """
    sent = []
    request.node.stash[REFUSED_ADDRESSES] = sent
    if reads_the_real_hub(request.node):
        yield sent
        return

    def fail_for(address):
        # The frame whose arguments pytest prints with the traceback: the address as address_of names it, and no URL.
        sent.append(address)
        pytest.fail(refusal(address))

    def refuse(url, host):
        # ``host`` as read from ``url`` (by the client, or by ``urlsplit`` for requests, which reads it the same way):
        # lowercased, an IPv6 address without its brackets.
        if host not in LOOPBACK_HOSTS:
            fail_for(address_of(url))

    def through_requests(send):
        def guarded_send(adapter, prepared, **kwargs):
            refuse(prepared.url, urlsplit(prepared.url).hostname)
            return send(adapter, prepared, **kwargs)

        return guarded_send

    def through_transport(handle_request):
        def guarded_handle_request(transport, http_request):
            refuse(http_request.url, http_request.url.host)
            return handle_request(transport, http_request)

        return guarded_handle_request

    def through_async_transport(handle_async_request):
        async def guarded_handle_async_request(transport, http_request):
            refuse(http_request.url, http_request.url.host)
            return await handle_async_request(transport, http_request)

        return guarded_handle_async_request

    def through_aiohttp(connect):
        async def guarded_connect(connector, client_request, *args, **kwargs):
            refuse(client_request.url, client_request.url.host)
            return await connect(connector, client_request, *args, **kwargs)

        return guarded_connect

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", through_requests(requests.adapters.HTTPAdapter.send))
    for client in HTTPX_CLIENTS:
        transport, async_transport = client.HTTPTransport, client.AsyncHTTPTransport
        monkeypatch.setattr(transport, "handle_request", through_transport(transport.handle_request))
        monkeypatch.setattr(
            async_transport, "handle_async_request", through_async_transport(async_transport.handle_async_request)
        )
    monkeypatch.setattr(aiohttp.BaseConnector, "connect", through_aiohttp(aiohttp.BaseConnector.connect))
    failed_before = request.session.testsfailed
    yield sent
    # A test already reported as failed is not failed a second time here.
    if sent and request.session.testsfailed == failed_before:
        pytest.fail(swallowed(sent[0]))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Add to the report of a test that failed every refusal of :func:`no_real_http` that its failure does not name.

    A refusal that reached the test is its failure, and names the address itself. One
    that ``fsspec`` dropped (under the importers' ``DownloadManager``) did not: the test
    fails, if it does, on what the code under test made of the ``None`` it was handed
    instead, with a traceback that says nothing of the network. Its report then holds the
    refusals as they would have read, right after the traceback.

    A hook that raised would end the whole run, every test after this one untried: the
    failure is read only where there is a refusal to look for in it, and an exception
    that cannot be printed (pytest reports it as ``<exception str() failed>``) names none.
    """
    report = yield
    refused = item.stash.get(REFUSED_ADDRESSES, [])
    if not (report.failed and refused):
        return report
    try:
        failure = str(call.excinfo.value) if call.excinfo is not None else ""
    except Exception:
        failure = ""

    def named(address):
        # In one of the two sentences of no_real_http, whole: an address that only begins another one is not named by it.
        return refusal(address) in failure or swallowed(address) in failure

    unnamed = [address for address in refused if not named(address)]
    if unnamed:
        report.sections.insert(0, ("Refused by no_real_http", "\n".join(refusal(address) for address in unnamed)))
    return report


@pytest.fixture
def no_metadata_probes(monkeypatch):
    """Leave ``metadata_urls`` out of the pre-flight, for the tests of the routes of the raw files.

    What the pre-flight asks for metadata is tested in ``test_metadata_preflight.py``.
    """
    monkeypatch.setattr(DatasetImporter, "_probe_metadata_urls", lambda self, probed, **kwargs: [])


@pytest.fixture
def no_metadata_extraction(monkeypatch):
    """Switch off the metadata step of ``import_dataset``, for the tests of the raw files and the imagefolder.

    The extractors are tested in ``test_metadata_*.py``.
    """
    monkeypatch.setattr(MetadataExtractor, "ensure_metadata", lambda self, *, refresh=False: None)
