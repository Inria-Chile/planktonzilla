"""
(c) Inria

The Hub token wherever a run hands it to the Hub client: cleaned before it is sent, and
quoted by no message.

``configs/*.yaml`` read ``hf_token`` from ``HF_TOKEN``, and ``huggingface_hub`` cleans
only the tokens it finds itself: one it is handed goes out as it came. A ``HF_TOKEN`` that
ends in a newline (a secret mounted from a file, an env file with CRLF line ends) was
therefore a header the HTTP layer refused, in an error that quoted it, and that error
reached the pre-flight report, a warning or a traceback. ``test_source_backup.py`` and
``test_backup_route.py`` pin this for the backup route. This file pins it for:

  (a) the helpers ``source_backup`` shares with every other caller: ``hub_error_text``,
      ``quotes_a_credential``, ``credentials_kept_out`` and the escaped spellings
      ``_scrubbed`` removes;
  (b) the pre-flight's checks of ``base`` and of the push target, and the version tag,
      against a Hub that runs on 127.0.0.1 and records what it was sent;
  (c) the pushes of ``pz_planktonzilla``, ``pz_generate_planktonzilla`` and
      ``pz_update_planktonzilla``, and the token the build hands its importers;
  (d) the FREPJ publishing helper, an importer's own push and ``pz_backup_sources``.

The patterns remove on their own a token shaped like a Hub token, and whatever follows
«Bearer». A site that forgot to pass the tokens in use would pass every test that echoes
only those, so each site is also shown refusing ``OPAQUE``, quoted bare: a token that
neither pattern finds, which only the tokens in use remove.

No test reaches the network, and every token here is made up.
"""

import http.server
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import huggingface_hub
import hydra
import pytest
from huggingface_hub import HfApi
from huggingface_hub import constants as hub_constants
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from planktonzilla.dataset_import import dataset_importer as di
from planktonzilla.dataset_import import source_backup
from planktonzilla.planktonzilla_dataset import backup_sources as bs
from planktonzilla.planktonzilla_dataset import frepj_publish as fp
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.planktonzilla_dataset import update_planktonzilla as up

from .test_backup_sources import FakeApi, FakeImporter, _with_importers, recording_api
from .test_backup_sources import _cfg as _backup_cfg
from .test_gen_planktonzilla_hydra import _write_taxonomy_csv
from .test_make_planktonzilla_hydra import _compose, _compose_generate, _drive
from .test_update_planktonzilla_hydra import _drive_update_main
from .test_update_planktonzilla_hydra import _write_taxonomy_csv as _write_update_taxonomy_csv

# Made up, in the shape of a Hub token, and spelled in pieces so that no line of this file holds it whole.
MADE_UP = "hf_" + "MadeUpTokenHygieneCheck" + "0123456789"
# Made up, in the shape of an OAuth token, which neither pattern finds: the underscore after «hf_oauth» ends the run
# of letters and digits that looks like a Hub token. Quoted bare (after no «Bearer»), only the tokens in use remove
# it, so a test that echoes it shows that a site passes them. Spelled in pieces, as MADE_UP is.
OPAQUE = "hf_oauth_" + "MadeUpOpaque" + "Credential0123"
# The same token as a run reads it from a file that ends in a line end, or from an env file with CRLF line ends.
DIRTY = (MADE_UP + "\n", " " + MADE_UP + "\r\n")
# A token the cleaning keeps and the HTTP layer refuses: a form feed EARLY in it, where an escape cuts it in two.
FORM_FEED_TAIL = "CDEFGHIJKLMNOPQRSTUVWXYZ0123"
UNSENDABLE = "hf_ab\x0c" + FORM_FEED_TAIL
# What is said in place of the client's words about such a token, as the backup route already says it.
REMEDY = "the token in use cannot be sent as an HTTP header: check HF_TOKEN, or hf_token, for stray characters"

# Where the runs of a test of its own start, so that ``-p tests.conftest`` finds the fixtures of this repository.
ROOT = Path(__file__).resolve().parents[1]
REPO = "someorg/somerepo"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _holds_no_token(text: str) -> None:
    """``text`` holds no piece of the made-up tokens, the unsendable one included."""
    pieces = (MADE_UP, "MadeUpTokenHygieneCheck", OPAQUE, "MadeUpOpaque", "Credential0123", UNSENDABLE, FORM_FEED_TAIL)
    for piece in (*pieces, "Bearer", "Illegal header"):
        assert piece not in text, f"{piece!r} in {text!r}"


def _bare(token) -> str:
    """What a server says that refuses ``token`` and quotes it bare: after no «Bearer», where no pattern looks."""
    return f"401 Unauthorized: the token {token} is refused"


def _refusing_bare(*args, token=None, **kwargs):
    """A Hub call that refuses the token it was sent, in words that quote it bare."""
    raise OSError(_bare(token))


BARE_REFUSAL = "OSError: 401 Unauthorized: the token … is refused"


def _failing_hub_call(error: BaseException) -> None:
    """A Hub call that fails with ``error``.

    A test calls it inside ``pytest.raises`` rather than write a ``raise`` there: a static
    analysis that does not see ``pytest.raises`` catch the exception of its block takes
    the checks after a ``raise`` for code that never runs.
    """
    raise error


def _formatted(error: BaseException) -> str:
    """What a traceback of ``error`` prints, its whole chain included."""
    return "".join(traceback.format_exception(error))


# --- A Hub on 127.0.0.1 --------------------------------------------------------------------


class LocalHub:
    """What the Hub answers, set by the test, and what it was asked, as the client sent it.

    ``answer`` sets the reply to one method and path: a status, a JSON body (or a function
    of the ``Authorization`` header that returns one) and headers. Anything else is a 404.
    ``requests`` lists ``(method, path, Authorization)`` for every request that arrived.
    """

    def __init__(self):
        self.answers = {}
        self.requests = []

    def answer(self, method, path, status=200, body=None, headers=None):
        self.answers[(method, path)] = (status, {} if body is None else body, dict(headers or {}))

    def handler(self):
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _reply(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                path = self.path.split("?", 1)[0]
                authorization = self.headers.get("Authorization")
                hub.requests.append((self.command, path, authorization))
                status, body, headers = hub.answers.get((self.command, path), (404, {"error": "not found"}, {}))
                data = json.dumps(body(authorization) if callable(body) else body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            # The names ``http.server`` dispatches to, one per method the client sends.
            def do_GET(self):
                self._reply()

            def do_POST(self):
                self._reply()

            def do_DELETE(self):
                self._reply()

            def log_message(self, *args):
                pass

        return Handler


@pytest.fixture
def local_hub(monkeypatch):
    """A Hub on 127.0.0.1, in a thread of its own, that every client built during the test talks to."""
    hub = LocalHub()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), hub.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # ``HfApi`` reads the endpoint when it is built, from here.
    monkeypatch.setattr(hub_constants, "ENDPOINT", f"http://127.0.0.1:{server.server_address[1]}")
    yield hub
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


# A test in a run of its own, with a Hub on 127.0.0.1 as ``local_hub`` sets one up: one call of the client, and what
# the Hub was asked.
AGENT_LIST_PROBE = """
import http.server
import threading

import pytest
from huggingface_hub import HfApi
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import HfHubHTTPError


def test_the_hub_is_asked_only_what_the_test_asks_it(monkeypatch):
    paths = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path.split("?", 1)[0])
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(hub_constants, "ENDPOINT", endpoint)
    try:
        with pytest.raises(HfHubHTTPError):
            HfApi(endpoint=endpoint).dataset_info("someorg/somerepo", token=False)
    finally:
        server.shutdown()
        server.server_close()

    assert paths == ["/api/datasets/someorg/somerepo"]
"""


def test_a_hub_on_127_0_0_1_hears_only_what_the_test_sends_it_whatever_the_hub_cache_holds(tmp_path):
    # The client asks the Hub for its list of AI agents unless the Hub cache holds a copy of the day, and a CI runner
    # starts with no cache at all: a test that counts the requests of its Hub passed on a machine that had used the
    # client that day, and failed in CI. Here the run has a cache of its own, empty, as a CI runner has.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_agent_list_probe.py").write_text(AGENT_LIST_PROBE, encoding="utf-8")
    # The variables that would keep the client from asking (or from reaching the Hub at all) go too.
    left_out = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    environment = {key: value for key, value in os.environ.items() if key not in left_out}
    environment.update(PYTHONIOENCODING="utf-8", HF_HOME=str(tmp_path / "hub-cache"))

    def run(*plugins):
        command = [sys.executable, "-m", "pytest", *plugins, "-p", "no:cacheprovider", "-q", "-rfE", str(tmp_path)]
        done = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, encoding="utf-8", timeout=600)
        return done.returncode, done.stdout + done.stderr

    status, report = run("-p", "tests.conftest")
    assert status == 0, report
    # Without the fixtures of conftest.py the client asks for its list first: this check has not lost its subject.
    status, report = run()
    assert status == 1 and "'/api/agent-harnesses'" in report, report


def _sent(hub) -> set:
    """The ``Authorization`` headers the Hub received."""
    return {authorization for _, _, authorization in hub.requests}


def _echo_after_bearer(authorization):
    return {"error": f"token {authorization} refused"}


def _echo_bare(authorization):
    return {"error": f"the token {authorization.removeprefix('Bearer ')} is refused"}


# --- (a) The helpers -----------------------------------------------------------------------


class LocalProtocolError(Exception):
    """Named as the HTTP layer names the error it raises for a header it will not send."""


def _refused_header(token):
    return LocalProtocolError(f"Illegal header value {('Bearer ' + token).encode()!r}")


def test_the_remedy_for_an_unsendable_token_is_the_one_the_backup_route_gives():
    assert source_backup.UNSENDABLE_TOKEN == REMEDY


def test_hub_error_text_is_one_line_scrubbed_and_not_cut():
    error = OSError(f"first line\nBearer {MADE_UP}\n{'x' * 400} https://h.example/f?sig=secret end")
    text = source_backup.hub_error_text(error, (MADE_UP,))
    assert text.startswith("OSError: first line Bearer … ")
    assert "\n" not in text and "x" * 400 in text and text.endswith("https://h.example/f?… end")
    _holds_no_token(text.replace("Bearer …", ""))
    assert "secret" not in text


def test_hub_error_text_removes_a_token_as_given_wherever_it_stands():
    # A token that looks like no Hub token and follows no «Bearer»: only the tokens in use find it.
    plain = "made-up-plain-token-0123"
    text = source_backup.hub_error_text(ValueError(f"the server said {plain}!"), (None, plain))
    assert text == "ValueError: the server said …!"


def test_hub_error_text_removes_a_token_before_it_folds_the_blanks_inside_it():
    # A tab inside a token is sent as it is, and a server that echoes the token echoes the tab.
    tabbed = "zz-Plain-\tOpaque-Cred-7755"
    text = source_backup.hub_error_text(OSError(f"the token {tabbed} is refused"), (tabbed, source_backup.clean_token(tabbed)))
    assert text == "OSError: the token … is refused"


def test_hub_error_text_of_a_refused_header_says_the_remedy_and_nothing_of_the_client():
    for error in (_refused_header(UNSENDABLE), _refused_header(MADE_UP + "\n")):
        assert source_backup.hub_error_text(error) == f"LocalProtocolError: {REMEDY}"
    # Raised from one, the error says the same after its own class.
    try:
        try:
            raise _refused_header(UNSENDABLE)
        except LocalProtocolError as e:
            raise ConnectionError("the request was not sent") from e
    except ConnectionError as e:
        assert source_backup.hub_error_text(e) == f"ConnectionError: {REMEDY}"


@pytest.mark.parametrize(
    "words",
    ["Authorization: Bearer some-opaque-credential", f"see {MADE_UP} there", "the token made-up-plain-token-0123 is refused"],
    ids=["after Bearer", "shaped like a Hub token", "a token in use"],
)
def test_quotes_a_credential_finds_each_form_of_one(words):
    assert source_backup.quotes_a_credential(OSError(words), ("made-up-plain-token-0123",))


def test_an_opaque_token_quoted_bare_is_found_by_the_tokens_in_use_alone():
    words = f"the token {OPAQUE} is refused"
    assert source_backup._without_credentials(words, ()) == words
    assert source_backup._without_credentials(words, (OPAQUE,)) == "the token … is refused"


def test_quotes_a_credential_finds_a_refused_header():
    # An escape right after «Bearer» ends the run the pattern takes, and what follows looks like no Hub
    # token: only the header the HTTP layer refused tells that the error quotes the token.
    error = _refused_header("\x00opaque-cred-zz9")
    assert source_backup._without_credentials(str(error), ()) == str(error)
    assert source_backup.quotes_a_credential(error)


def test_quotes_a_credential_reads_the_cause_the_context_and_the_notes():
    caused = RuntimeError("push failed")
    caused.__cause__ = OSError(f"Bearer {MADE_UP}")
    context = RuntimeError("push failed")
    context.__context__ = OSError(f"Bearer {MADE_UP}")
    noted = RuntimeError("push failed")
    noted.add_note(f"sent {MADE_UP}")
    grouped = ExceptionGroup("several", [ValueError("fine"), OSError(f"token {MADE_UP}")])
    for error in (caused, context, noted, grouped):
        assert source_backup.quotes_a_credential(error), error


def test_an_address_with_a_query_string_is_no_credential():
    error = OSError("could not reach https://cdn.example/file?X-Amz-Signature=abcdef0123&Expires=1")
    assert not source_backup.quotes_a_credential(error, (MADE_UP,))


def test_credentials_kept_out_lets_an_error_without_one_through_as_the_same_object():
    error = KeyError("no such file")
    with pytest.raises(KeyError) as raised:
        with source_backup.credentials_kept_out("Pushing to «a/b»", (MADE_UP,)):
            _failing_hub_call(error)
    assert raised.value is error


def test_credentials_kept_out_replaces_an_error_that_quotes_one_and_prints_nothing_of_it():
    # Built before the block, so that no line a traceback may quote holds the words of the error.
    quoting = OSError(f"Bearer {MADE_UP} refused\n(after 3 attempts)")
    with pytest.raises(RuntimeError) as raised:
        with source_backup.credentials_kept_out("Pushing to «a/b»", DIRTY):
            _failing_hub_call(quoting)
    error = raised.value
    assert str(error) == "Pushing to «a/b» failed: OSError: Bearer … refused (after 3 attempts)"
    assert error.__cause__ is None and error.__suppress_context__
    _holds_no_token(_formatted(error).replace("Bearer …", ""))


def test_credentials_kept_out_leaves_an_interrupt_alone():
    with pytest.raises(KeyboardInterrupt):
        with source_backup.credentials_kept_out("Pushing to «a/b»", (MADE_UP,)):
            raise KeyboardInterrupt(MADE_UP)


def test_scrubbed_removes_the_escaped_spellings_of_a_token_in_use():
    accented = "hf_jéton-made-up-0123456789"
    quoted = f"Illegal header value {('Bearer ' + UNSENDABLE).encode()!r} and {UNSENDABLE!r} and {accented.encode()!r}"
    scrubbed = source_backup._scrubbed(quoted, (UNSENDABLE, accented))
    assert FORM_FEED_TAIL not in scrubbed and "x0c" not in scrubbed
    assert "jéton" not in scrubbed and "\\xc3\\xa9" not in scrubbed


# --- (b) The pre-flight and the version tag, against a Hub on 127.0.0.1 --------------------


DATASET_INFO = {"id": REPO, "sha": COMMIT, "private": False}
REFS = {"branches": [{"name": "main", "ref": "refs/heads/main", "targetCommit": COMMIT}], "converts": [], "tags": []}


@pytest.mark.parametrize("given", DIRTY, ids=["trailing LF", "blanks and CRLF"])
def test_the_base_check_sends_the_token_cleaned(local_hub, given):
    local_hub.answer("GET", f"/api/datasets/{REPO}", body=DATASET_INFO)

    [check] = mk.check_base_on_hub(REPO, token=given, timeout=5)

    assert check.ok, check.detail
    assert local_hub.requests == [("GET", f"/api/datasets/{REPO}", f"Bearer {MADE_UP}")]


def test_the_base_check_of_an_unsendable_token_says_so_without_quoting_it(local_hub):
    [check] = mk.check_base_on_hub(REPO, token=UNSENDABLE, timeout=5)

    assert not check.ok
    assert REMEDY in check.detail
    _holds_no_token(check.detail)
    assert local_hub.requests == [], "the HTTP layer refuses the header before anything is sent"


@pytest.mark.parametrize("echo", [_echo_after_bearer, _echo_bare], ids=["after Bearer", "bare"])
@pytest.mark.parametrize("token", [MADE_UP, "made-up-plain-token-0123"], ids=["Hub-shaped", "plain"])
def test_the_base_check_quotes_no_token_the_hub_echoes(local_hub, echo, token):
    local_hub.answer("GET", f"/api/datasets/{REPO}", status=500, body=echo)

    [check] = mk.check_base_on_hub(REPO, token=token, timeout=5)

    assert not check.ok and "500" in check.detail
    assert token not in check.detail
    _holds_no_token(check.detail.replace("Bearer …", ""))


def _push_target_cfg(token):
    return OmegaConf.create({"repo_id": REPO, "hf_token": token, "push_revision": None, "version_overwrite": False})


def _answer_push_target(hub, status=200, body=None):
    hub.answer("GET", f"/api/datasets/{REPO}/auth-check/write", status=status, body=body)
    hub.answer("GET", f"/api/datasets/{REPO}/refs", status=status, body=REFS if body is None else body)


@pytest.mark.parametrize("given", DIRTY, ids=["trailing LF", "blanks and CRLF"])
def test_the_push_target_check_sends_the_token_cleaned(local_hub, given):
    _answer_push_target(local_hub)

    checks = mk.check_push_target(_push_target_cfg(given), "1.4.0")

    assert [(check.name, check.ok) for check in checks] == [("push-target", True), ("version-tag", True)]
    assert [path for _, path, _ in local_hub.requests] == [
        f"/api/datasets/{REPO}/auth-check/write",
        f"/api/datasets/{REPO}/refs",
    ]
    assert _sent(local_hub) == {f"Bearer {MADE_UP}"}


def test_the_push_target_check_of_an_unsendable_token_says_so_without_quoting_it(local_hub):
    _answer_push_target(local_hub)

    checks = mk.check_push_target(_push_target_cfg(UNSENDABLE), "1.4.0")

    assert [(check.name, check.ok) for check in checks] == [("push-target", False), ("hub-refs", False)]
    for check in checks:
        assert REMEDY in check.detail
        _holds_no_token(check.detail)
    assert local_hub.requests == []


def test_the_push_target_check_quotes_no_token_the_hub_echoes(local_hub):
    _answer_push_target(local_hub, status=500, body=_echo_after_bearer)

    checks = mk.check_push_target(_push_target_cfg(DIRTY[1]), "1.4.0")

    assert [(check.name, check.ok) for check in checks] == [("push-target", False), ("hub-refs", False)]
    for check in checks:
        assert "500" in check.detail
        _holds_no_token(check.detail.replace("Bearer …", ""))
    assert _sent(local_hub) == {f"Bearer {MADE_UP}"}


def test_the_push_target_check_quotes_no_opaque_token_the_hub_echoes_bare(local_hub):
    _answer_push_target(local_hub, status=500, body=_echo_bare)

    checks = mk.check_push_target(_push_target_cfg(OPAQUE + "\n"), "1.4.0")

    assert [(check.name, check.ok) for check in checks] == [("push-target", False), ("hub-refs", False)]
    for check in checks:
        assert "500" in check.detail and "the token … is refused" in check.detail
        _holds_no_token(check.detail)
    assert _sent(local_hub) == {f"Bearer {OPAQUE}"}


def test_the_push_target_check_takes_a_token_of_blanks_only_for_no_token(local_hub, monkeypatch):
    monkeypatch.setattr(mk, "get_token", lambda: None)  # and no saved login either

    checks = mk.check_push_target(_push_target_cfg(" \r\n"), "1.4.0")

    assert [(check.name, check.ok) for check in checks] == [("push-token", False)]
    assert local_hub.requests == []


TAG_PATH = f"/api/datasets/{REPO}/tag/main"


def test_the_version_tag_is_asked_for_with_the_token_cleaned(local_hub):
    local_hub.answer("POST", TAG_PATH)

    mk.tag_hub_release(REPO, "1.4.0", token=DIRTY[0])

    assert local_hub.requests == [("POST", TAG_PATH, f"Bearer {MADE_UP}")]


def test_a_tag_refused_in_words_that_quote_the_token_keeps_its_advice_and_not_the_token(local_hub):
    local_hub.answer("POST", TAG_PATH, status=409, body=_echo_after_bearer)

    with pytest.raises(RuntimeError, match="do not re-run the build") as raised:
        mk.tag_hub_release(REPO, "1.4.0", token=DIRTY[1])

    assert "version_overwrite=true" in str(raised.value)
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))


def test_a_tag_refused_in_words_that_quote_nothing_is_still_chained_to_the_client_s_error(local_hub):
    local_hub.answer("POST", TAG_PATH, status=409, body={"error": "Tag 1.4.0 already exists"})

    with pytest.raises(RuntimeError, match="already exists") as raised:
        mk.tag_hub_release(REPO, "1.4.0", token=DIRTY[0])

    assert isinstance(raised.value.__cause__, huggingface_hub.errors.HfHubHTTPError)
    assert _sent(local_hub) == {f"Bearer {MADE_UP}"}


def test_moving_a_tag_that_does_not_exist_yet_still_creates_it(local_hub):
    local_hub.answer(
        "DELETE", f"/api/datasets/{REPO}/tag/1.4.0", status=404, body={"error": "no such tag"},
        headers={"X-Error-Code": "RevisionNotFound"},
    )  # fmt: skip
    local_hub.answer("POST", TAG_PATH)

    mk.tag_hub_release(REPO, "1.4.0", token=DIRTY[0], overwrite=True)

    assert local_hub.requests == [
        ("DELETE", f"/api/datasets/{REPO}/tag/1.4.0", f"Bearer {MADE_UP}"),
        ("POST", TAG_PATH, f"Bearer {MADE_UP}"),
    ]


def test_a_tag_refused_in_words_that_quote_an_opaque_token_bare_keeps_its_advice_and_not_the_token(local_hub):
    local_hub.answer("POST", TAG_PATH, status=409, body=_echo_bare)

    with pytest.raises(RuntimeError, match="do not re-run the build") as raised:
        mk.tag_hub_release(REPO, "1.4.0", token=OPAQUE + "\n")

    assert "the token … is refused" in str(raised.value) and "version_overwrite=true" in str(raised.value)
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))
    assert _sent(local_hub) == {f"Bearer {OPAQUE}"}


def test_a_tag_that_could_not_be_moved_in_words_that_quote_an_opaque_token_bare_says_so_without_it(local_hub):
    local_hub.answer("DELETE", f"/api/datasets/{REPO}/tag/1.4.0", status=500, body=_echo_bare)

    with pytest.raises(RuntimeError, match=f"^Deleting the Hub tag «1.4.0» of «{REPO}» failed: HfHubHTTPError: ") as raised:
        mk.tag_hub_release(REPO, "1.4.0", token=OPAQUE + "\n", overwrite=True)

    assert "the token … is refused" in str(raised.value)
    _holds_no_token(_formatted(raised.value))
    # Nothing is tagged after a delete that failed: the request that creates the tag is never sent.
    assert local_hub.requests == [("DELETE", f"/api/datasets/{REPO}/tag/1.4.0", f"Bearer {OPAQUE}")]


# A repo named like a Hub token: the 404 quotes its address, and so looks like it quotes a credential.
TOKEN_SHAPED_REPO = "someorg/hf_" + "RepoNamedLikeAToken" + "0123456789"


@pytest.mark.parametrize(
    ("repo_id", "body"),
    [(REPO, {"error": "no such tag, for Bearer x"}), (TOKEN_SHAPED_REPO, {"error": "no such tag"})],
    ids=["words after Bearer", "a repo named like a Hub token"],
)
def test_moving_a_tag_that_does_not_exist_yet_creates_it_whatever_the_404_says(local_hub, repo_id, body):
    delete, create = f"/api/datasets/{repo_id}/tag/1.4.0", f"/api/datasets/{repo_id}/tag/main"
    local_hub.answer("DELETE", delete, status=404, body=body, headers={"X-Error-Code": "RevisionNotFound"})
    local_hub.answer("POST", create)

    # A clean token, and words that hold none of it: the 404 looks like a credential by its words alone.
    mk.tag_hub_release(repo_id, "1.4.0", token=OPAQUE, overwrite=True)

    assert local_hub.requests == [("DELETE", delete, f"Bearer {OPAQUE}"), ("POST", create, f"Bearer {OPAQUE}")]


# --- (c) The pushes of the build commands ------------------------------------------------


def _quoting_the_token():
    return OSError(f"Bearer {MADE_UP} refused\nfor url https://huggingface.co/api/datasets/{REPO}")


def _make_push_cfg(tmp_path, token):
    csv_path = tmp_path / "taxo.csv"
    _write_taxonomy_csv(str(csv_path), "x", "y")
    cfg = _compose([f"taxonomy_csv_path={csv_path}", f"data_dir={tmp_path}", "push_to_hub=true"], job_name="test_token_mk")
    GlobalHydra.instance().clear()
    cfg.hf_token = token
    return cfg


def _generate_push_cfg(tmp_path, token):
    csv_path = tmp_path / "taxo.csv"
    _write_taxonomy_csv(str(csv_path), "x", "y")
    cfg = _compose_generate([f"taxonomy_csv_path={csv_path}", f"data_dir={tmp_path}", "push_to_hub=true"])
    GlobalHydra.instance().clear()
    cfg.hf_token = token
    return cfg


def _update_push_cfg(tmp_path, token):
    csv_path = tmp_path / "taxo.csv"
    _write_update_taxonomy_csv(str(csv_path), "lensless", "y")
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_token_up")
    cfg = hydra.compose(
        config_name="update_planktonzilla",
        overrides=[f"taxonomy_csv_path={csv_path}", f"data_dir={tmp_path / 'out'}", "push_to_hub=true"],
    )
    GlobalHydra.instance().clear()
    cfg.hf_token = token
    return cfg


COMMANDS = {
    "pz_planktonzilla": (
        _make_push_cfg,
        lambda monkeypatch, cfg, tmp_path, push: _drive(monkeypatch, cfg, tmp_path, mk.main, push),
    ),
    "pz_generate_planktonzilla": (
        _generate_push_cfg,
        lambda monkeypatch, cfg, tmp_path, push: _drive(monkeypatch, cfg, tmp_path, gp.main, push),
    ),
    "pz_update_planktonzilla": (
        _update_push_cfg,
        lambda monkeypatch, cfg, tmp_path, push: _drive_update_main(monkeypatch, cfg, push_mock=push),
    ),
}


@pytest.mark.parametrize("command", COMMANDS)
def test_a_build_pushes_with_the_token_cleaned(tmp_path, monkeypatch, command):
    compose, drive = COMMANDS[command]
    push = MagicMock()

    drive(monkeypatch, compose(tmp_path, DIRTY[1]), tmp_path, push)

    push.assert_called_once()
    assert push.call_args.kwargs["token"] == MADE_UP


@pytest.mark.parametrize("command", COMMANDS)
def test_a_push_that_quotes_the_token_ends_the_run_with_an_error_that_does_not(tmp_path, monkeypatch, caplog, command):
    compose, drive = COMMANDS[command]
    push = MagicMock(side_effect=_quoting_the_token())

    with pytest.raises(RuntimeError, match=r"Pushing to «.*» failed: OSError: Bearer … refused") as raised:
        drive(monkeypatch, compose(tmp_path, DIRTY[0]), tmp_path, push)

    assert push.call_args.kwargs["token"] == MADE_UP
    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))
    _holds_no_token(caplog.text)


@pytest.mark.parametrize("command", COMMANDS)
def test_a_push_that_quotes_nothing_fails_with_the_client_s_own_error(tmp_path, monkeypatch, command):
    compose, drive = COMMANDS[command]
    failure = ConnectionError("the connection was reset")
    push = MagicMock(side_effect=failure)

    with pytest.raises(ConnectionError) as raised:
        drive(monkeypatch, compose(tmp_path, DIRTY[0]), tmp_path, push)

    assert raised.value is failure
    assert push.call_args.kwargs["token"] == MADE_UP


@pytest.mark.parametrize("command", COMMANDS)
def test_a_push_that_quotes_an_opaque_token_bare_ends_the_run_with_an_error_that_does_not(
    tmp_path, monkeypatch, caplog, command
):
    caplog.set_level(logging.DEBUG)
    compose, drive = COMMANDS[command]
    push = MagicMock(side_effect=_refusing_bare)

    with pytest.raises(RuntimeError, match=f"Pushing to «.*» failed: {BARE_REFUSAL}") as raised:
        drive(monkeypatch, compose(tmp_path, OPAQUE + "\n"), tmp_path, push)

    assert push.call_args.kwargs["token"] == OPAQUE
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))
    _holds_no_token(caplog.text)


def _raising(error):
    def call(*args, **kwargs):
        raise error

    return call


def test_a_base_read_from_the_hub_fails_without_quoting_a_credential(monkeypatch):
    monkeypatch.setattr(mk, "load_dataset", _raising(OSError(f"401 Unauthorized: Bearer {MADE_UP}")))

    with pytest.raises(RuntimeError, match=r"Loading the base «someorg/somerepo» from the Hub failed: OSError") as raised:
        mk.load_base(("hub", REPO))

    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))
    # An error that quotes nothing is the client's own, as it always was.
    failure = ConnectionError("the connection was reset")
    monkeypatch.setattr(mk, "load_dataset", _raising(failure))
    with pytest.raises(ConnectionError) as raised:
        mk.load_base(("hub", REPO))
    assert raised.value is failure


def test_the_deprecated_update_that_cannot_load_its_dataset_quotes_no_credential(tmp_path, monkeypatch):
    cfg = _update_push_cfg(tmp_path, None)
    monkeypatch.setattr(up, "load_dataset", _raising(OSError(_bare(MADE_UP))))  # read with the client's own token
    monkeypatch.setattr(up.Dataset, "push_to_hub", lambda *a, **k: pytest.fail("nothing is pushed after a failed load"))

    with pytest.raises(RuntimeError, match=f"^Loading «{cfg.repo_id}» from the Hub failed: {BARE_REFUSAL}$") as raised:
        up.main(cfg)

    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))
    # An error that quotes nothing is the client's own, as it always was.
    failure = ConnectionError("the connection was reset")
    monkeypatch.setattr(up, "load_dataset", _raising(failure))
    with pytest.raises(ConnectionError) as raised:
        up.main(cfg)
    assert raised.value is failure


def test_the_run_s_token_is_handed_to_an_importer_cleaned():
    importer = SimpleNamespace(hf_token=None)
    gp.hand_over_run_token(importer, DIRTY[1], [])
    assert importer.hf_token == MADE_UP


def test_a_run_token_of_blanks_only_is_not_handed_over():
    importer = SimpleNamespace(hf_token="the-importer-s-own-0123")
    gp.hand_over_run_token(importer, " \r\n", [])
    assert importer.hf_token == "the-importer-s-own-0123"


def test_a_token_of_blanks_only_is_no_token_for_the_up_front_check_of_a_push(tmp_path, monkeypatch):
    cfg = _make_push_cfg(tmp_path, " \n")
    monkeypatch.setattr(mk, "get_token", lambda: None)
    monkeypatch.setattr(mk, "instantiate_selected", lambda *a, **k: pytest.fail("nothing may be built before the check"))

    with pytest.raises(RuntimeError, match="no HuggingFace token"):
        mk.main(cfg)


# --- (d) The FREPJ helper, an importer's push and pz_backup_sources ------------------------


def test_the_frepj_helper_cleans_the_token_it_is_given_or_finds(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", DIRTY[1])
    assert fp._resolve_token(DIRTY[0]) == MADE_UP
    assert fp._resolve_token() == MADE_UP
    # An argument of blanks only gives no token, and the environment's is taken.
    assert fp._resolve_token(" \n") == MADE_UP
    monkeypatch.setenv("HF_TOKEN", " \r\n")
    with pytest.raises(ValueError, match="HF_TOKEN is not set"):
        fp._resolve_token()


class _RefusingDataset:
    """A dataset whose every push fails in words that quote the token it was given (after «Bearer», unless told)."""

    def __init__(self, words=None):
        self.tokens = []
        self.words = words or (lambda token: f"401 Unauthorized: Bearer {token} was refused ({token!r})")

    def __bool__(self):
        return True

    def push_to_hub(self, *args, token=None, **kwargs):
        self.tokens.append(token)
        raise OSError(self.words(token))


def test_a_frepj_push_quotes_the_token_in_no_warning_and_no_traceback(caplog):
    caplog.set_level(logging.DEBUG)
    ds = _RefusingDataset()

    with pytest.raises(RuntimeError, match="after 2 attempts") as raised:
        fp._push_dataset(ds, fp.TARGET_REPO_ID, DIRTY[1], private=True, retries=2)

    assert ds.tokens == [MADE_UP, MADE_UP]
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 2 and all("Cause: OSError: 401 Unauthorized" in warning for warning in warnings)
    for message in warnings:
        _holds_no_token(message.replace("Bearer …", ""))
    _holds_no_token(caplog.text.replace("Bearer …", ""))
    _holds_no_token(_formatted(raised.value))


def test_a_frepj_smoke_load_refused_in_words_that_quote_the_token_quotes_nothing(monkeypatch):
    import datasets

    sent = []

    def refusing(repo_id, *, token=None, **kwargs):
        sent.append(token)
        raise _refused_header(token)

    monkeypatch.setattr(datasets, "load_dataset", refusing)
    monkeypatch.setenv("HF_TOKEN", UNSENDABLE + "\n")

    with pytest.raises(RuntimeError, match=f"Smoke-loading «.*» failed: LocalProtocolError: {REMEDY}") as raised:
        fp.smoke_load()

    assert sent == [UNSENDABLE]
    _holds_no_token(_formatted(raised.value))


def test_a_frepj_smoke_load_sends_the_token_cleaned_and_lets_an_error_that_quotes_nothing_through(monkeypatch):
    import datasets

    sent = []
    error = ConnectionError("the Hub could not be reached")

    def unreachable(repo_id, *, token=None, **kwargs):
        sent.append(token)
        raise error

    monkeypatch.setattr(datasets, "load_dataset", unreachable)
    monkeypatch.setenv("HF_TOKEN", DIRTY[0])

    with pytest.raises(ConnectionError) as raised:
        fp.smoke_load()

    assert sent == [MADE_UP]
    assert raised.value is error


def test_a_frepj_tag_refused_in_words_that_quote_the_token_quotes_nothing(monkeypatch):
    sent = []

    class _Api:
        def create_tag(self, repo_id, *, token=None, **kwargs):
            sent.append(token)
            raise OSError(f"403 Forbidden for Bearer {token}")

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setenv("HF_TOKEN", DIRTY[0])

    with pytest.raises(RuntimeError, match=r"Tagging «.*» failed: OSError: 403 Forbidden for Bearer …") as raised:
        fp.tag_release()

    assert sent == [MADE_UP]
    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))


def test_a_frepj_tag_refused_in_words_that_quote_an_opaque_token_bare_quotes_nothing(monkeypatch):
    sent = []

    class _Api:
        def create_tag(self, repo_id, *, token=None, **kwargs):
            sent.append(token)
            _refusing_bare(token=token)

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)

    with pytest.raises(RuntimeError, match=f"^Tagging «{fp.TARGET_REPO_ID}» as «.*» failed: {BARE_REFUSAL}$") as raised:
        fp.tag_release(token=OPAQUE + "\n")

    assert sent == [OPAQUE]
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))


def test_a_frepj_push_quotes_an_opaque_token_bare_in_no_warning_and_no_traceback(caplog):
    caplog.set_level(logging.DEBUG)
    ds = _RefusingDataset(_bare)

    with pytest.raises(RuntimeError, match="after 2 attempts") as raised:
        fp._push_dataset(ds, fp.TARGET_REPO_ID, OPAQUE + "\n", private=True, retries=2)

    assert ds.tokens == [OPAQUE, OPAQUE]
    assert raised.value.__cause__ is None
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 2 and all(f"Cause: {BARE_REFUSAL}." in warning for warning in warnings)
    for text in (*warnings, caplog.text, _formatted(raised.value)):
        _holds_no_token(text)


def test_a_frepj_smoke_load_refused_in_words_that_quote_an_opaque_token_bare_quotes_nothing(monkeypatch):
    import datasets

    sent = []

    def refusing(repo_id, *, token=None, **kwargs):
        sent.append(token)
        _refusing_bare(token=token)

    monkeypatch.setattr(datasets, "load_dataset", refusing)

    with pytest.raises(RuntimeError, match=f"^Smoke-loading «{fp.TARGET_REPO_ID}» failed: {BARE_REFUSAL}$") as raised:
        fp.smoke_load(token=OPAQUE + "\n")

    assert sent == [OPAQUE]
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))


def test_a_frepj_card_push_refused_in_words_that_quote_an_opaque_token_bare_quotes_nothing(monkeypatch):
    sent = {"load": [], "push": []}
    refusals = iter([_refusing_bare, _raising(failure := ConnectionError("the connection was reset"))])

    def load(repo_id, *, repo_type=None, token=None, **kwargs):
        sent["load"].append(token)
        return SimpleNamespace(data=SimpleNamespace(to_dict=lambda: {"configs": ["kept"]}))

    def push_to_hub(self, repo_id, *, repo_type=None, token=None, **kwargs):
        sent["push"].append(token)
        next(refusals)(token=token)

    # Both replaced on the class the helper builds its card from: neither the read nor the push reaches the Hub.
    monkeypatch.setattr(huggingface_hub.DatasetCard, "load", load)
    monkeypatch.setattr(huggingface_hub.DatasetCard, "push_to_hub", push_to_hub)

    with pytest.raises(
        RuntimeError, match=f"^Pushing the dataset card of «{fp.TARGET_REPO_ID}» failed: {BARE_REFUSAL}$"
    ) as raised:
        fp.push_card(token=OPAQUE + "\n")

    assert sent == {"load": [OPAQUE], "push": [OPAQUE]}
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))
    # An error that quotes nothing is the client's own, as it always was.
    with pytest.raises(ConnectionError) as raised:
        fp.push_card(token=OPAQUE + "\n")
    assert raised.value is failure


def test_making_the_frepj_repo_public_refused_in_words_that_quote_an_opaque_token_bare_quotes_nothing(monkeypatch):
    sent = []
    refusals = iter([_refusing_bare, _raising(failure := ConnectionError("the connection was reset"))])

    class _Api:
        def update_repo_settings(self, *, repo_id, repo_type, private, token):
            sent.append(token)
            next(refusals)(token=token)

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)

    with pytest.raises(RuntimeError, match=f"^Making «{fp.TARGET_REPO_ID}» public failed: {BARE_REFUSAL}$") as raised:
        fp.make_public(token=OPAQUE + "\n", confirm_public=True)

    assert sent == [OPAQUE]
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))
    # An error that quotes nothing is the client's own, as it always was.
    with pytest.raises(ConnectionError) as raised:
        fp.make_public(token=OPAQUE + "\n", confirm_public=True)
    assert raised.value is failure


def _lensless_importer(tmp_path):
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_token_importer")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=["dataset_import=lensless", "dataset_import.push_to_hub=False", f"dataset_import.data_dir={tmp_path}"],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()
    return importer


def test_an_importer_pushes_with_the_token_cleaned_at_use(tmp_path, monkeypatch):
    importer = _lensless_importer(tmp_path)
    pushed = []

    class _Dataset:
        def __bool__(self):
            return True

        def push_to_hub(self, *args, token=None, **kwargs):
            pushed.append(token)

    importer.push_to_hub = True
    importer.hf_token = DIRTY[1]  # set after the importer was built, as a build sets the run's
    importer.hf_dataset = _Dataset()
    monkeypatch.setattr(type(importer), "update_dataset_metadata", lambda self: None)

    importer._push_to_hub()

    assert pushed == [MADE_UP]


def test_an_importer_s_failed_push_quotes_the_token_in_no_warning_and_no_traceback(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    importer = _lensless_importer(tmp_path)
    importer.push_to_hub = True
    importer.hf_token = DIRTY[0]
    importer.hf_dataset = _RefusingDataset()
    importer.push_to_hub_retries = 2
    monkeypatch.setattr(type(importer), "update_dataset_metadata", lambda self: pytest.fail("no card for a failed push"))

    with pytest.raises(RuntimeError, match=r"after 2 attempts\. Last error: OSError: 401 Unauthorized") as raised:
        importer._push_to_hub()

    assert importer.hf_dataset.tokens == [MADE_UP, MADE_UP]
    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))
    _holds_no_token(caplog.text.replace("Bearer …", ""))


def test_an_importer_s_failed_push_quotes_an_opaque_token_bare_in_no_warning_and_no_traceback(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    importer = _lensless_importer(tmp_path)
    importer.push_to_hub = True
    importer.hf_token = OPAQUE + "\n"
    importer.hf_dataset = _RefusingDataset(_bare)
    importer.push_to_hub_retries = 2
    monkeypatch.setattr(type(importer), "update_dataset_metadata", lambda self: pytest.fail("no card for a failed push"))

    with pytest.raises(RuntimeError, match=f"after 2 attempts\\. Last error: {BARE_REFUSAL}$") as raised:
        importer._push_to_hub()

    assert importer.hf_dataset.tokens == [OPAQUE, OPAQUE]
    assert raised.value.__cause__ is None
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 2 and all(f"Cause: {BARE_REFUSAL}." in warning for warning in warnings)
    for text in (*warnings, caplog.text, _formatted(raised.value)):
        _holds_no_token(text)


def test_an_importer_reads_its_imagefolder_with_the_token_cleaned(tmp_path, monkeypatch):
    importer = _lensless_importer(tmp_path)
    importer.hf_token = OPAQUE + "\n"  # set after the importer was built, as a build sets the run's
    # An imagefolder already prepared, so that the import goes straight to reading it.
    importer.force_imagefolder_preparation = False
    importer.check_image_file_integrity = False
    (Path(importer.imagefolder_dir) / "train").mkdir(parents=True)
    monkeypatch.setattr(type(importer), "imagefolder_is_complete", lambda self: True)
    sent = []

    class ReadError(Exception):
        """Raised by the stand-in once it has seen the token: what follows the read is not the point here."""

    def load_dataset(path, *, token=None, **kwargs):
        sent.append((path, token))
        raise ReadError

    monkeypatch.setattr(di, "load_dataset", load_dataset)

    with pytest.raises(ReadError):
        importer.import_dataset()

    assert sent == [("imagefolder", OPAQUE)]


def test_an_importer_refuses_to_push_with_a_token_of_blanks_only(tmp_path):
    importer = _lensless_importer(tmp_path)
    importer.push_to_hub = True
    importer.hf_token = " \r\n"

    with pytest.raises(ValueError, match="hf_token is not set"):
        importer._validate()


class _RefusingHub:
    """A stand-in for the backup tool's client that refuses in words that quote the token it was given."""

    def __init__(self, words=None):
        self.tokens = []
        self.words = words or (lambda token: f"Bearer {token} refused")

    def repo_info(self, repo_id, *, repo_type, token):
        self.tokens.append(token)
        raise OSError(f"{self.words(token)} for https://huggingface.co/api/datasets/{repo_id}")


def test_the_backup_dry_run_quotes_the_token_in_no_warning(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    api = _RefusingHub()

    assert bs.plan_backup([], _backup_cfg(tmp_path, [], dry_run=True, hf_token=DIRTY[1]), api=api) == []

    assert api.tokens == [MADE_UP]
    [warning] = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert "could not be checked (OSError: Bearer … refused" in warning
    _holds_no_token(warning.replace("Bearer …", ""))


def test_the_backup_dry_run_quotes_an_opaque_token_bare_in_no_warning(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    api = _RefusingHub(_bare)

    assert bs.plan_backup([], _backup_cfg(tmp_path, [], dry_run=True, hf_token=OPAQUE + "\n"), api=api) == []

    assert api.tokens == [OPAQUE]
    [warning] = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert f"could not be checked ({BARE_REFUSAL} for https://huggingface.co/api/datasets/" in warning
    _holds_no_token(warning)
    _holds_no_token(caplog.text)


def test_a_source_that_could_not_be_backed_up_is_reported_without_the_token(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path)})

    def failing(entry, importer, staging, **kwargs):
        raise OSError(f"401 for https://download.example/z.zip?token={MADE_UP}\nwith Bearer {MADE_UP}")

    monkeypatch.setattr(bs, "collect_source", failing)

    with pytest.raises(RuntimeError, match=r"1 source\(s\) could not be backed up") as raised:
        bs.backup_sources(_backup_cfg(tmp_path, ["zoolake"], hf_token=DIRTY[1]), api=recording_api())

    assert "zoolake: OSError: 401 for https://download.example/z.zip?… with Bearer …" in str(raised.value)
    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))
    _holds_no_token(caplog.text.replace("Bearer …", ""))


def test_the_backup_tool_ends_on_an_error_that_quotes_no_token(tmp_path, monkeypatch):
    def failing(cfg, *, api=None):
        raise OSError(f"Bearer {MADE_UP} refused")

    monkeypatch.setattr(bs, "backup_sources", failing)

    with pytest.raises(RuntimeError, match="Backing up the raw sources failed: OSError: Bearer … refused") as raised:
        bs.main(_backup_cfg(tmp_path, [], hf_token=DIRTY[0]))

    _holds_no_token(_formatted(raised.value).replace("Bearer …", ""))


def test_a_source_that_could_not_be_backed_up_in_words_that_quote_an_opaque_token_bare_is_reported_without_it(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path)})
    monkeypatch.setattr(bs, "collect_source", _raising(OSError(_bare(OPAQUE))))

    with pytest.raises(RuntimeError, match=r"1 source\(s\) could not be backed up") as raised:
        bs.backup_sources(_backup_cfg(tmp_path, ["zoolake"], hf_token=OPAQUE + "\n"), api=recording_api())

    assert f"zoolake: {BARE_REFUSAL}" in str(raised.value)
    assert f"«zoolake» could not be backed up: {BARE_REFUSAL}" in caplog.text
    _holds_no_token(_formatted(raised.value))
    _holds_no_token(caplog.text)


def test_the_backup_tool_ends_on_an_error_that_quotes_an_opaque_token_bare_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr(bs, "backup_sources", _raising(OSError(_bare(OPAQUE))))

    with pytest.raises(RuntimeError, match=f"^Backing up the raw sources failed: {BARE_REFUSAL}$") as raised:
        bs.main(_backup_cfg(tmp_path, [], hf_token=OPAQUE + "\n"))

    assert raised.value.__cause__ is None
    _holds_no_token(_formatted(raised.value))


def test_a_backup_run_sends_every_hub_call_the_token_cleaned(tmp_path, monkeypatch):
    archive = tmp_path / "manual" / "z.zip"
    archive.parent.mkdir()
    archive.write_bytes(b"zip")
    _with_importers(monkeypatch, {"zoolake": FakeImporter(tmp_path, targets=[("file", str(archive))])})
    # The client's own signatures (autospec), answered by the in-memory repo of the backup tool's tests.
    api, repo = recording_api(), FakeApi(tmp_path)
    for name in ("create_repo", "repo_info", "list_repo_tree", "create_commit", "hf_hub_download"):
        getattr(api, name).side_effect = getattr(repo, name)

    outcomes = bs.backup_sources(_backup_cfg(tmp_path, ["zoolake"], push_to_hub=True, hf_token=OPAQUE + "\n"), api=api)

    assert outcomes["zoolake"].startswith("uploaded: 1 file(s)")
    # Every call whose method takes a token: given the cleaned one, and never left to find its own.
    taking = [
        (name, kwargs) for name, _, kwargs in api.mock_calls if "token" in inspect.signature(getattr(HfApi, name)).parameters
    ]
    assert {name for name, _ in taking} == {"create_repo", "repo_info", "list_repo_tree", "create_commit", "hf_hub_download"}
    assert [name for name, kwargs in taking if kwargs.get("token") != OPAQUE] == []
