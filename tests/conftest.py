"""
(c) Inria
"""

import itertools
import os
from pathlib import Path

import pytest
import requests
from huggingface_hub import constants as hub_constants
from hydra.core.global_hydra import GlobalHydra

from planktonzilla.dataset_import import source_backup
from planktonzilla.planktonzilla_dataset import backup_sources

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


@pytest.fixture(autouse=True)
def no_real_http(request, monkeypatch):
    """Fail a test that would send a real request through ``requests``.

    The publishers, EcoTaxa and Fairdata are doubles wherever a test needs them, and so
    are the probes of them. Whatever goes around a double (a probe nobody replaced, a
    download in what should be a dry run) would reach the real host, so the one door
    every ``requests`` call leaves by is a refusal, in every test. The Hub's client
    does not leave by it: :func:`real_hub_guard` stands in its way. The refusal is
    ``pytest.fail``, which no ``except Exception`` of the code under test swallows; one
    that was swallowed all the same fails the test when it ends. The files that read the
    real Hub (:func:`reads_the_real_hub`) are left the network, which they use on purpose.

    Yields the addresses refused so far, without their query (which may be signed): a
    test of the guard itself trips it on purpose and empties the list.
    """
    sent = []
    if reads_the_real_hub(request.node):
        yield sent
        return

    def refuse(adapter, prepared, **kwargs):
        sent.append(prepared.url.split("?", 1)[0])
        pytest.fail(f"This test was about to send a real HTTP request to {sent[-1]}. No test may use the network.")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)
    failed_before = request.session.testsfailed
    yield sent
    # A test already reported as failed is not failed a second time here.
    if sent and request.session.testsfailed == failed_before:
        pytest.fail(f"A real HTTP request to {sent[0]} was attempted, and its refusal swallowed by the code under test.")
