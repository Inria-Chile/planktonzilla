"""
(c) Inria

The Hub backup across its seams.

Each other test file of the backup holds one piece to what it promises: the pinned
fetch (``test_source_backup.py``), one importer's route (``test_backup_route*.py``,
``test_tara_pacific_backup.py``, ``test_frepj_backup.py``), the run-level key
(``test_raw_files_from_run.py``), the tool that fills the backup
(``test_backup_sources.py``, ``test_backup_pins_refresh.py``). This file holds the
pieces to each other, with nothing between them replaced:

  (a) the round trip of a Tara Pacific source: ``pz_backup_sources`` packs a project's
      manifest and vignettes and writes the pins; a build reads exactly those files
      back and asks EcoTaxa nothing; and the tool, run over the imagefolder that build
      made, packs the very same bytes again, unless it is told to go back to EcoTaxa;
  (b) the registry against the PACKAGED pins: every source of ``pz_planktonzilla`` has
      a backup, takes exactly the files pinned for it, and takes none of them once the
      run says ``raw_files_from=origin``; the backup tool reads publishers whatever
      its configuration says;
  (c) ``pz_planktonzilla`` itself, as the dry run ``check_downloads=all`` over the
      whole registry, in each state a user can meet: the backup served, the backup
      refused, the backup refused under ``backup_only``, and ``origin``;
  (d) the run's token across all of (c): on every request to the Hub, and in no log
      record, no error and no override;
  (e) the remedy every message of the backup gives, ``raw_files_from=<route>``, on the
      command line of each command that can print it, and its refusal in the one place
      where it would be accepted and ignored: among a run's overrides of a source.

The Hub that builds read is ``backup_doubles.FakeHub``; for the packaged pins it holds
every pinned file by its size and checksum alone (``FakeHub.of_pins``), which is all a
pre-flight asks about. The Hub that the tool writes to is the ``FakeApi`` of
``test_backup_sources.py``, EcoTaxa is the ``FakeEcoTaxa`` of
``test_tara_pacific_backup.py``, and the publishers' probes are
``backup_route_helpers.Probes``. No test reaches the network: besides the guard of
``conftest.py`` on the Hub, any request that would leave through ``requests`` fails the
test. None depends on the ``HF_TOKEN`` of the environment, which is removed for every
test here.
"""

import logging
import re
import traceback
from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
import requests
from humanize import naturalsize
from hydra.core.global_hydra import GlobalHydra

from planktonzilla.dataset_import import source_backup
from planktonzilla.dataset_import.import_dataset import build_importer
from planktonzilla.planktonzilla_dataset import backup_sources as bs
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk

from .backup_doubles import DOWNLOAD, GATED, METADATA, REPO_ID, FakeHub
from .backup_route_helpers import FAKE_TOKEN, Probes, compose_importer, registry, tree
from .test_backup_sources import FakeApi
from .test_tara_pacific_backup import FakeEcoTaxa, _build
from .test_tara_pacific_importer import _manifest_row

# Routes of the pins that stand for no file an importer fetches: an archive that ships
# with the package, the list of vignettes EcoTaxa's vault did not serve, a file somebody
# placed by hand.
ROUTES_NO_IMPORTER_READS = ("bundled", "ecotaxa-missing", "manual")

# The kinds of download target that are a request to a publisher.
PUBLISHER_KINDS = ("url", "mirror", "fairdata")

# What stands for a token found in the environment: never a real credential.
AMBIENT = "ambient-test-token"

SOURCES = [name for name, _ in registry()]


# --- Helpers ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    """No test here may behave differently where ``HF_TOKEN`` is set: the run and importer configs read it."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def no_real_http(monkeypatch):
    """Fail a test that would send a real request through ``requests``.

    The probes of the publishers are doubles here, and so is EcoTaxa. Whatever goes
    around them (a probe nobody replaced, a download in what should be a dry run) would
    reach the real host, so the one door every ``requests`` call leaves by is a refusal.
    The refusal is ``pytest.fail``, which no ``except Exception`` of the code under test
    swallows; one that was swallowed all the same fails the test when it ends.
    """
    sent = []

    def refuse(adapter, request, **kwargs):
        sent.append(request.url.split("?", 1)[0])
        pytest.fail(f"This test was about to send a real HTTP request to {sent[-1]}. No test may use the network.")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)
    yield sent
    assert sent == [], "a real HTTP request was attempted, and its refusal swallowed by the code under test"


@pytest.fixture(scope="module")
def packaged_pins():
    """The pins that ship with the package, read once: the backup as a build of today sees it."""
    return source_backup.load_backup_pins()


def _run_cfg(tmp_path, *overrides, config="planktonzilla"):
    """A composed run, as the command composes it, with its data directory under ``tmp_path``.

    The whole registry unless ``overrides`` select. Hydra stays initialised, as inside
    the command, so the run can compose its importers.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_backup_integration")
    return hydra.compose(config_name=config, overrides=[f"data_dir={tmp_path / 'data'}", *overrides])


def _importers(tmp_path, *overrides) -> dict:
    """``{source: importer}`` of the whole registry, built as ``pz_planktonzilla`` builds them."""
    cfg = _run_cfg(tmp_path, *overrides)
    return {entry["name"]: importer for entry, importer in mk.instantiate_selected(mk.select_sources(cfg), cfg)}


def _targets(importer) -> list:
    """Every ``(kind, location)`` an importer would obtain, as its pre-flight lists them."""
    targets = importer.download_targets()
    return targets + [target for target in importer.sidecar_targets() if target not in targets]


def _read_by_importers(pins, source) -> list:
    """The pinned files of ``source`` that an import fetches, as ``BackupEntry``, in the pins' order."""
    entries = source_backup.source_backup(pins, source).entries
    return [entry for entry in entries if entry.route not in ROUTES_NO_IMPORTER_READS]


def _named(checks, name) -> list:
    return [check for check in checks if check.name == name]


# --- (b) The registry against the packaged pins --------------------------------------------


def test_the_packaged_pins_describe_the_registry_and_nothing_else(packaged_pins):
    assert list(packaged_pins["sources"]) == SOURCES and len(SOURCES) == 21


def test_by_default_every_source_takes_exactly_the_files_pinned_for_it(tmp_path, packaged_pins, real_hub_guard):
    importers = _importers(tmp_path)

    assert list(importers) == SOURCES
    for name, importer in importers.items():
        backup = importer.backup
        assert importer.raw_files_from == "backup", name
        assert isinstance(backup, source_backup.SourceBackup), name
        assert (backup.source, backup.repo_id, backup.revision) == (
            name,
            packaged_pins["repo_id"],
            packaged_pins["revision"],
        )
        by_address = {backup.url(entry): entry for entry in backup.entries}
        targets = _targets(importer)
        taken = [by_address[location] for kind, location in targets if kind == "backup"]

        # Each pinned file once, none left out, and nothing asked of a publisher beside them.
        assert sorted(entry.path for entry in taken) == sorted(entry.path for entry in _read_by_importers(packaged_pins, name))
        assert len(taken) == len(set(taken)), name
        assert not [target for target in targets if target[0] in PUBLISHER_KINDS], name
    # Naming the files of the backup asks the Hub nothing.
    assert real_hub_guard == []


def test_on_the_publisher_route_no_source_has_a_backup_or_names_a_file_of_it(tmp_path, packaged_pins):
    importers = _importers(tmp_path, "raw_files_from=origin")

    assert list(importers) == SOURCES
    for name, importer in importers.items():
        assert importer.raw_files_from == "origin" and importer.backup is None, name
        targets = _targets(importer)
        assert targets and not [target for target in targets if target[0] == "backup"], name
        assert not any(packaged_pins["repo_id"] in location for _, location in targets), name


@pytest.mark.parametrize("route", [None, "backup_only"])
def test_the_backup_tool_builds_every_importer_on_the_publisher_route_whatever_its_configuration_says(tmp_path, route):
    # Hand-built or mistaken, the configuration may name any route, at the run's level
    # and in the overrides every importer receives: what the tool copies from is the
    # publishers all the same, and exactly what a build on the publisher route reads.
    overrides = ['import_overrides=["dataset_import.raw_files_from=backup_only"]']
    cfg = _run_cfg(tmp_path, *overrides, *([f"raw_files_from={route}"] if route else []), config="backup_sources")

    built = {entry["name"]: importer for entry, importer in bs.origin_importers(bs.select_backup_sources(cfg), cfg)}

    assert list(built) == SOURCES
    for name, importer in built.items():
        assert importer.raw_files_from == "origin" and importer.backup is None, name
        assert not [target for target in _targets(importer) if target[0] == "backup"], name
        bs.refuse_backup_route(name, importer)  # the tool's own guard has nothing to say
    assert cfg.get("raw_files_from") == route, "the caller's configuration is left as it was"

    build = _importers(tmp_path, "raw_files_from=origin")
    assert {name: _targets(importer) for name, importer in built.items()} == {
        name: _targets(importer) for name, importer in build.items()
    }


# --- (c) pz_planktonzilla as a dry run over the whole registry ------------------------------


def _dry_run(tmp_path, monkeypatch, caplog, *overrides, hub=None, down=()):
    """``pz_planktonzilla dry_run=true check_downloads=all hf_token=...`` over the whole registry.

    The command itself (``main``), on the real importers. Returns what it left behind:

      * ``checks``: the pre-flight's verdicts, as the command reports them;
      * ``error``: the ``RuntimeError`` it ended with, or None when it ran to its end;
      * ``probes``: the publishers' double, with every probe it was asked for;
      * ``blocks``: the override list of every importer the run composed;
      * ``hub``: the FakeHub given, if any.

    Args:
        overrides: Further overrides of the run.
        hub: The backup, already installed. None installs nothing: a request to the Hub
            then meets the guard of ``conftest.py``.
        down: Publisher locations that do not answer.
    """
    caplog.set_level(logging.DEBUG)
    probes = Probes(down=down).install(monkeypatch)

    blocks = []
    compose = mk.hydra.compose

    def recording_compose(*args, **kwargs):
        blocks.append(list(kwargs["overrides"]))
        return compose(*args, **kwargs)

    checks = []
    report = mk.log_preflight

    def recording_report(found):
        checks.extend(found)
        return report(found)

    cfg = _run_cfg(tmp_path, "dry_run=true", "check_downloads=all", f"hf_token={FAKE_TOKEN}", *overrides)
    monkeypatch.setattr(mk.hydra, "compose", recording_compose)
    monkeypatch.setattr(mk, "log_preflight", recording_report)
    monkeypatch.setattr(mk, "atomic_replace", lambda *args, **kwargs: pytest.fail("a dry run writes nothing"))
    error = None
    try:
        mk.main(cfg)
    except RuntimeError as raised:
        error = raised
    assert len(blocks) == len(SOURCES), "one importer composed per source of the registry"
    return SimpleNamespace(checks=checks, error=error, probes=probes, blocks=blocks, hub=hub, log=caplog)


def _source_lines(checks) -> dict:
    """``{source: detail}`` of the one passing download line of each source; fails on any other."""
    lines = {}
    for name in SOURCES:
        [check] = _named(checks, f"download:{name}")
        assert check.ok, f"{name}: {check.detail}"
        lines[name] = check.detail
    return lines


def _at_the_publishers(tmp_path) -> tuple:
    """What a pre-flight of the publisher route asks and says, worked out from the importers of that route.

    Returns:
        A namespace of ``remote``, ``{source: [(kind, location) probed at a publisher]}``;
        ``asked``, all of those sorted; and ``lines``, ``{source: the detail of its
        passing download line}`` when every publisher answers :class:`Probes`'s way.
    """
    remote, lines = {}, {}
    for name, importer in _importers(tmp_path / "publisher-route", "raw_files_from=origin").items():
        targets = _targets(importer)
        remote[name] = [target for target in targets if target[0] in PUBLISHER_KINDS]
        on_disk = sum(Path(location).stat().st_size for kind, location in targets if kind not in PUBLISHER_KINDS)
        lines[name] = f"{len(targets)} target(s) reachable, {naturalsize(len(remote[name]) * Probes.SIZE + on_disk)}"
    asked = sorted(target for targets in remote.values() for target in targets)
    return SimpleNamespace(remote=remote, asked=asked, lines=lines)


def test_with_the_backup_served_every_source_is_checked_there_and_no_publisher_is_asked(
    tmp_path, monkeypatch, caplog, packaged_pins
):
    hub = FakeHub.of_pins(packaged_pins).install(monkeypatch)

    run = _dry_run(tmp_path, monkeypatch, caplog, hub=hub)

    assert run.error is None and "0 blocking failure(s)" in caplog.text and "DRY RUN complete" in caplog.text
    assert _named(run.checks, "backup") == []
    assert not [check for check in run.checks if not check.ok and check.name.startswith(("download", "sidecars", "manual"))]

    where = f"the Hub backup {packaged_pins['repo_id']}@{packaged_pins['revision'][:12]}"
    asked_about = []
    for name, line in _source_lines(run.checks).items():
        pinned = _read_by_importers(packaged_pins, name)
        asked_about += [entry.path for entry in pinned]
        targets = int(re.match(r"(\d+) target\(s\) reachable, ", line)[1])
        if not pinned:
            assert name == "lensless" and "backup" not in line, "its one archive ships with the package"
        elif targets == len(pinned):
            assert (
                line
                == f"{targets} target(s) reachable, {naturalsize(sum(entry.size for entry in pinned))}, all checked in {where}"
            )
        else:
            # The rest ships with the package (FREPJ's crosswalk, the Tara Pacific class map).
            assert line.endswith(f", {len(pinned)} of them checked in {where}"), name

    # One question per pinned file, none of them a download, and not one publisher asked.
    assert asked_about and sorted(call.filename for call in hub.calls) == sorted(asked_about)
    assert {call.function for call in hub.calls} == {METADATA}
    assert run.probes.asked == []


@pytest.mark.parametrize("publishers", ["all up", "one down"])
def test_with_the_backup_refused_the_run_says_so_once_and_reads_as_on_the_publisher_route(
    tmp_path, monkeypatch, caplog, packaged_pins, publishers
):
    publisher_route = _at_the_publishers(tmp_path)
    [(_, down)] = publisher_route.remote["zoolake"]
    hub = FakeHub.of_pins(packaged_pins).install(monkeypatch).fail(GATED)

    run = _dry_run(tmp_path, monkeypatch, caplog, hub=hub, down={down} if publishers == "one down" else ())

    # ONE line for the backup, a warning: it names the repo, why, and every source that goes without.
    [backup] = _named(run.checks, "backup")
    without = [name for name in SOURCES if _read_by_importers(packaged_pins, name)]
    assert (backup.ok, backup.blocking) == (False, False)
    assert backup.detail.startswith(f"https://huggingface.co/datasets/{packaged_pins['repo_id']} — unavailable - ")
    assert "is gated and this request was not let in" in backup.detail
    assert backup.detail.endswith(
        f"a real run takes the files of 20 source(s) from their publisher(s) instead: {', '.join(without)}"
    )
    assert caplog.text.count("[WARN] backup") == 1
    assert not [check for check in run.checks if check.name.startswith("download:") and "backup" in check.detail]

    # Every publisher the publisher route asks, and no other; the Hub at most once per source.
    assert sorted(run.probes.asked) == publisher_route.asked
    assert 1 <= len(hub.calls) <= len(without) and {call.function for call in hub.calls} == {METADATA}

    # And the run ends as it would have without a backup.
    if publishers == "all up":
        assert run.error is None and "0 blocking failure(s)" in caplog.text
        assert _source_lines(run.checks) == publisher_route.lines
    else:
        failed = [check for check in run.checks if not check.ok and check.blocking]
        assert [(check.name, check.detail) for check in failed] == [
            ("download:zoolake", f"1/1 unreachable: {down} — {Probes.DETAIL_DOWN}")
        ]
        assert str(run.error) == (
            "Pre-flight found 1 blocking problem(s), so nothing was downloaded, built or pushed: "
            f"download:zoolake: 1/1 unreachable: {down} — {Probes.DETAIL_DOWN}"
        )


def test_under_backup_only_a_refused_backup_blocks_the_run_and_no_publisher_is_asked(
    tmp_path, monkeypatch, caplog, packaged_pins
):
    hub = FakeHub.of_pins(packaged_pins).install(monkeypatch).fail(GATED)

    run = _dry_run(tmp_path, monkeypatch, caplog, "raw_files_from=backup_only", hub=hub)

    # No publisher to fall back to: the refusal is each source's own failure, and it blocks.
    blocked = [name for name in SOURCES if _read_by_importers(packaged_pins, name)]
    failed = [check for check in run.checks if not check.ok and check.blocking]
    assert [check.name for check in failed] == [f"download:{name}" for name in blocked] and len(blocked) == 20
    folder = f"https://huggingface.co/datasets/{packaged_pins['repo_id']}/resolve/{packaged_pins['revision']}"
    for name, check in zip(blocked, failed):
        # Every pinned file of the source failed, the first of them is shown with the reason and its remedy.
        pinned = _read_by_importers(packaged_pins, name)
        assert re.match(
            rf"{len(pinned)}/\d+ unreachable: {re.escape(folder)}/{re.escape(name)}/\S+ — the repo ", check.detail
        ), name
        assert "is gated and this request was not let in: request access at" in check.detail, name
    assert _named(run.checks, "backup") == []
    assert [check.ok for check in _named(run.checks, "download:lensless")] == [True]

    assert isinstance(run.error, RuntimeError)
    assert str(run.error).startswith("Pre-flight found 20 blocking problem(s), so nothing was downloaded, built or pushed: ")
    assert "is gated and this request was not let in" in str(run.error)
    assert "DRY RUN complete" not in caplog.text

    assert run.probes.asked == []
    assert 1 <= len(hub.calls) <= len(blocked) and {call.function for call in hub.calls} == {METADATA}


def test_on_the_publisher_route_the_hub_is_never_asked_and_the_report_names_no_backup(
    tmp_path, monkeypatch, caplog, real_hub_guard
):
    publisher_route = _at_the_publishers(tmp_path)

    # No FakeHub: a request to the Hub would meet the guard of conftest.py and fail this test.
    run = _dry_run(tmp_path, monkeypatch, caplog, "raw_files_from=origin")

    assert real_hub_guard == []
    assert run.error is None and "0 blocking failure(s)" in caplog.text and "DRY RUN complete" in caplog.text
    assert publisher_route.asked and sorted(run.probes.asked) == publisher_route.asked
    assert _source_lines(run.checks) == publisher_route.lines
    assert _named(run.checks, "backup") == []
    assert not [check for check in run.checks if check.name.startswith("download:") and "backup" in check.detail.lower()]
    assert "Raw files from: origin" in caplog.text


# --- (d) The run's token ---------------------------------------------------------------------


def _shows(secret, run, printed) -> list:
    """Every place where ``secret`` shows in what a run left behind; empty when it shows nowhere."""
    places = []
    if any(secret in override for block in run.blocks for override in block):
        places.append("an override list")
    if any(secret in record.getMessage() for record in run.log.records) or secret in run.log.text:
        places.append("a log record")
    if run.error is not None and secret in "".join(traceback.format_exception(run.error)):
        places.append("the error the run ended with")
    if secret in printed.out or secret in printed.err:
        places.append("what the run printed")
    return places


@pytest.mark.parametrize("state", ["served", "refused", "refused under backup_only", "origin"])
def test_the_runs_token_is_on_every_request_to_the_hub_and_nowhere_else(
    tmp_path, monkeypatch, caplog, capsys, packaged_pins, state
):
    # Another token in the environment: the run's own is the one that reads the backup,
    # and neither of them may show anywhere.
    monkeypatch.setenv("HF_TOKEN", AMBIENT)
    hub = None
    if state != "origin":
        hub = FakeHub.of_pins(packaged_pins).install(monkeypatch)
        if state != "served":
            hub.fail(GATED)
    overrides = {"refused under backup_only": ["raw_files_from=backup_only"], "origin": ["raw_files_from=origin"]}

    run = _dry_run(tmp_path, monkeypatch, caplog, *overrides.get(state, []), hub=hub)

    assert (run.error is not None) == (state == "refused under backup_only")
    printed = capsys.readouterr()
    assert _shows(FAKE_TOKEN, run, printed) == []
    assert _shows(AMBIENT, run, printed) == []
    if hub is not None:
        assert hub.calls and {call.token for call in hub.calls} == {FAKE_TOKEN}


def test_the_token_check_finds_a_token_wherever_one_shows(caplog, capsys):
    # The check above is only worth what it can see.
    caplog.set_level(logging.DEBUG)
    quiet = SimpleNamespace(blocks=[["a=b"]], log=caplog, error=None)
    assert _shows(FAKE_TOKEN, quiet, capsys.readouterr()) == []

    logging.getLogger("somewhere").debug("token=%s", FAKE_TOKEN)
    print(FAKE_TOKEN)
    try:
        try:
            raise ValueError(f"refused {FAKE_TOKEN}")
        except ValueError as cause:
            raise RuntimeError("the run stopped") from cause
    except RuntimeError as error:
        loud = SimpleNamespace(blocks=[["a=b", f"dataset_import.hf_token={FAKE_TOKEN}"]], log=caplog, error=error)
    assert _shows(FAKE_TOKEN, loud, capsys.readouterr()) == [
        "an override list",
        "a log record",
        "the error the run ended with",
        "what the run printed",
    ]


# --- (e) The remedy the messages give, on each command line ---------------------------------


def _single_import(tmp_path, *overrides):
    """The importer ``pz_import_dataset dataset_import=zoolake <overrides>`` builds."""
    GlobalHydra.instance().clear()
    with hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_backup_integration"):
        selected = [
            "dataset_import=zoolake",
            "dataset_import.push_to_hub=False",
            f"paths.data_dir={tmp_path}",
            f"dataset_import.data_dir={tmp_path}",
        ]
        return build_importer(hydra.compose(config_name="import_dataset", overrides=[*selected, *overrides]))


@pytest.mark.parametrize("route", source_backup.RAW_FILES_FROM)
def test_the_key_as_the_messages_spell_it_sets_the_route_of_a_single_import(tmp_path, route):
    # "Set raw_files_from=origin to skip the backup", says an importer that knows nothing of the command
    # it runs under. Undeclared at the top of this command's config, the key would be refused by Hydra
    # with the advice to write `+raw_files_from=origin`, which sets a key that nothing reads.
    importer = _single_import(tmp_path, f"raw_files_from={route}")

    assert importer.raw_files_from == route
    assert (importer.backup is None) == (route == "origin")


def test_a_single_import_given_both_spellings_follows_the_runs_as_a_build_does(tmp_path):
    importer = _single_import(tmp_path, "dataset_import.raw_files_from=backup_only", "raw_files_from=origin")

    assert importer.raw_files_from == "origin" and importer.backup is None


def test_a_single_import_told_nothing_at_the_top_keeps_its_own_route(tmp_path):
    assert _single_import(tmp_path).raw_files_from == "backup"
    assert _single_import(tmp_path, "dataset_import.raw_files_from=backup_only").raw_files_from == "backup_only"
    assert _single_import(tmp_path, "dataset_import.raw_files_from=origin").backup is None


@pytest.mark.parametrize("where", ["import_overrides", "the registry entry"])
@pytest.mark.parametrize("override", ["raw_files_from=origin", "+raw_files_from=origin"])
def test_a_run_refuses_the_key_set_beside_the_importer_rather_than_ignore_it(tmp_path, monkeypatch, where, override):
    # The top of the import configuration is where `pz_import_dataset` reads the key. A run builds its
    # importers from `dataset_import` alone: there the override would compose and change nothing.
    cfg = _run_cfg(
        tmp_path, "sources=[zoolake]", *([f"import_overrides=['{override}']"] if where == "import_overrides" else [])
    )
    [entry] = mk.select_sources(cfg)
    if where != "import_overrides":
        entry = {**entry, "extra_overrides": [override]}

    monkeypatch.setattr(mk.hydra, "compose", lambda **_: pytest.fail("refused before anything is composed"))

    with pytest.raises(ValueError) as refused:
        mk.instantiate_selected([entry], cfg)

    message = str(refused.value)
    assert message.startswith(f"«zoolake»: the override {override!r} sets raw_files_from beside the importer")
    assert "dataset_import.raw_files_from=<route>" in message and "on the command line" in message


def test_the_generator_that_composes_its_own_importers_refuses_it_as_well(tmp_path, monkeypatch):
    monkeypatch.setattr(gp.hydra, "compose", lambda **_: pytest.fail("refused before anything is composed"))
    entry = {"name": "zoolake", "import_name": "zoolake", "cleanup": False, "extra_overrides": ["raw_files_from=origin"]}

    with pytest.raises(ValueError, match="«zoolake»: the override 'raw_files_from=origin' sets raw_files_from beside"):
        gp.import_and_redefine_source(entry, data_dir=str(tmp_path), redefiner=None, num_proc_arg=1)


def test_the_backup_tool_refuses_it_too_and_stays_on_the_publisher_route(tmp_path):
    cfg = _run_cfg(tmp_path, "sources=[zoolake]", "import_overrides=['raw_files_from=backup']", config="backup_sources")

    with pytest.raises(ValueError, match="sets raw_files_from beside the importer"):
        bs.origin_importers(bs.select_backup_sources(cfg), cfg)


def test_a_route_that_does_not_exist_is_refused_on_both_build_command_lines(tmp_path):
    with pytest.raises(
        Exception, match=re.escape("raw_files_from must be one of backup, backup_only, origin; got 'publisher'")
    ):
        _single_import(tmp_path, "raw_files_from=publisher")
    with pytest.raises(ValueError, match=r"raw_files_from must be one of .* got 'publisher'"):
        mk.main(_run_cfg(tmp_path, "dry_run=true", "raw_files_from=publisher"))


# --- (a) The round trip of a Tara Pacific source -----------------------------------------------

SOURCE = "tara_pacific_hsn"

# The vault of the synthetic project: four vignettes, cut into two shards of two.
VAULT = {"a/1.jpg": b"vignette one", "a/2.jpg": b"vignette two, a longer one", "b/3.jpg": b"vignette 3", "b/4.jpg": b"four"}
# A tar member costs its header and its content rounded up to 512 bytes: two of these to a shard.
SHARD_MAX_BYTES = 2048


def _tool_cfg(root, staging, pins_path, *overrides):
    """``pz_backup_sources`` for the one source over ``<root>/data``: it pushes to the ``FakeApi`` and writes the pins."""
    return _run_cfg(
        root,
        f"staging_dir={staging}",
        f"sources=[{SOURCE}]",
        f"repo_id={REPO_ID}",
        f"shard_max_bytes={SHARD_MAX_BYTES}",
        "update_pins=true",
        f"pins_path={pins_path}",
        'import_overrides=["dataset_import.show_progress=False"]',
        *overrides,
        config="backup_sources",
    )


def _staged(staging) -> dict:
    """``{file name: bytes}`` of what the tool staged for the source: its manifest(s) and shards, not its own notes."""
    return {name: data for name, data in tree(Path(staging) / SOURCE).items() if not name.startswith(".")}


@pytest.fixture
def round_trip(tmp_path, monkeypatch):
    """A synthetic EcoTaxa project backed up by the tool, then built from that backup alone.

    Everything is the real thing but the two services: the registry's own importer and
    class map, the tool's own run (collect, pack, hash, push, manifest, pins), the
    importer's own build. Yields what the tests below compare a second backup with.
    """
    reference = compose_importer(SOURCE, tmp_path / "reference", raw_files_from="origin")
    [project] = reference.projects
    (harosa, harosa_dir), (other, other_dir) = list(reference.class_map.items())[:2]
    unknown = max(reference.class_map) + 1
    # Object 4 carries a taxon the class map does not hold: the build does not import it,
    # and the backup holds its vignette all the same.
    rows = [
        _manifest_row(1, harosa, harosa_dir, "a/1.jpg"),
        _manifest_row(2, other, other_dir, "a/2.jpg"),
        _manifest_row(3, harosa, harosa_dir, "b/3.jpg"),
        _manifest_row(4, unknown, "Brand New Taxon", "b/4.jpg"),
    ]
    imported = {
        f"{harosa_dir}/1.jpg": VAULT["a/1.jpg"],
        f"{other_dir}/2.jpg": VAULT["a/2.jpg"],
        f"{harosa_dir}/3.jpg": VAULT["b/3.jpg"],
    }

    # 1. The tool, from EcoTaxa: manifest paged, every vignette from the vault, shards packed and pushed, pins written.
    ecotaxa = FakeEcoTaxa(vault=VAULT, projects={project: rows}).install(monkeypatch)
    (tmp_path / "hub").mkdir()
    api = FakeApi(tmp_path / "hub")
    pins_path = tmp_path / "first" / "pins.json"
    outcomes = bs.backup_sources(_tool_cfg(tmp_path / "first", tmp_path / "first" / "staging", pins_path), api=api)
    assert outcomes[SOURCE].startswith("uploaded: 3 file(s), ")
    assert ecotaxa.vault_requests == sorted(VAULT) and len(ecotaxa.posts) == 1

    # 2. The Hub as that push left it, serving exactly the files the pins name.
    pins = source_backup.load_backup_pins(pins_path)
    assert (pins["repo_id"], pins["revision"]) == (REPO_ID, api.head)
    assert [entry["route"] for entry in pins["sources"][SOURCE]] == [
        source_backup.MANIFEST_ROUTE,
        source_backup.SHARD_ROUTE,
        source_backup.SHARD_ROUTE,
    ]
    hub = FakeHub(repo_id=pins["repo_id"], revision=pins["revision"])
    for entry in pins["sources"][SOURCE]:
        hub.add(entry["path"], api.files[entry["path"]], origin=entry["origin"], route=entry["route"])
    assert hub.pins()["sources"] == pins["sources"], "the pins give the size and sha256 of the very bytes pushed"
    hub.install(monkeypatch)

    # 3. A build on the default route, as pz_planktonzilla composes it, with those pins: EcoTaxa holds nothing now.
    empty_ecotaxa = FakeEcoTaxa().install(monkeypatch)
    build = _run_cfg(
        tmp_path / "build",
        f"sources=[{SOURCE}]",
        f'import_overrides=["dataset_import.backup_pins={pins_path}","dataset_import.show_progress=False"]',
    )
    [(_, importer)] = mk.instantiate_selected(mk.select_sources(build), build)
    assert importer.raw_files_from == "backup" and importer.backup.revision == api.head
    _build(importer)
    assert not empty_ecotaxa.asked, "the whole build came from the backup"
    assert tree(importer.imagefolder_dir) == imported
    assert sorted(call.filename for call in hub.downloads) == sorted(entry["path"] for entry in pins["sources"][SOURCE])
    assert {call.function for call in hub.calls} == {DOWNLOAD}

    yield SimpleNamespace(
        tmp_path=tmp_path,
        api=api,
        hub=hub,
        project=project,
        rows=rows,
        pins_path=pins_path,
        first_staging=tmp_path / "first" / "staging",
        commits=len(api.commits),
        hub_calls=len(hub.calls),
    )


def _second_backup(trip, monkeypatch, name, *overrides, rows=None):
    """The tool again, over the data directory of the build; returns ``(its outcome, its staging, its pins, EcoTaxa)``.

    EcoTaxa answers with ``rows`` for the project; None is the rows the first backup was made from.
    """
    ecotaxa = FakeEcoTaxa(vault=VAULT, projects={trip.project: trip.rows if rows is None else rows}).install(monkeypatch)
    staging, pins_path = trip.tmp_path / name / "staging", trip.tmp_path / name / "pins.json"
    cfg = _tool_cfg(trip.tmp_path / "build", staging, pins_path, *overrides)
    outcomes = bs.backup_sources(cfg, api=trip.api)
    return outcomes[SOURCE], staging, pins_path, ecotaxa


def _same_backup(trip, staging, pins_path) -> None:
    """The second backup is the first one, byte for byte, and pushed nothing."""
    first = _staged(trip.first_staging)
    assert sorted(first) == [
        f"ecotaxa_project_{trip.project}.tsv",
        "vignettes-00000-of-00002.tar",
        "vignettes-00001-of-00002.tar",
    ]
    assert _staged(staging) == first
    assert (staging / bs.MANIFEST_NAME).read_bytes() == (trip.first_staging / bs.MANIFEST_NAME).read_bytes()
    assert pins_path.read_bytes() == trip.pins_path.read_bytes()
    assert len(trip.api.commits) == trip.commits, "nothing changed, so nothing was pushed"
    assert len(trip.hub.calls) == trip.hub_calls, "the tool copies from EcoTaxa and never reads the backup"


def test_a_backup_made_from_an_imagefolder_built_from_the_backup_is_the_same_backup(round_trip, monkeypatch):
    outcome, staging, pins_path, ecotaxa = _second_backup(round_trip, monkeypatch, "second")

    assert outcome.startswith("unchanged on the Hub: 3 file(s), ")
    _same_backup(round_trip, staging, pins_path)
    # The manifest the build left is the one EcoTaxa served, and the imported vignettes are the
    # vault's bytes: only the object the build does not import is asked of the vault again.
    assert ecotaxa.posts == [] and ecotaxa.vault_requests == ["b/4.jpg"]


def test_told_to_download_again_the_tool_goes_back_to_ecotaxa_for_everything(round_trip, monkeypatch):
    outcome, staging, pins_path, ecotaxa = _second_backup(round_trip, monkeypatch, "forced", "refresh=redownload")

    # Not one vignette from the imagefolder, which holds the backup's own: the manifest
    # is paged again and every vignette it names is asked of the vault.
    assert len(ecotaxa.posts) == 1 and ecotaxa.vault_requests == sorted(VAULT)
    assert outcome.startswith("unchanged on the Hub: 3 file(s), ")
    _same_backup(round_trip, staging, pins_path)


def _imagefolder(trip) -> Path:
    """The imagefolder the first build laid out, in its data directory."""
    [imagefolder] = (trip.tmp_path / "build" / "data").glob("*_imagefolder")
    return imagefolder


def _warnings(caplog) -> list:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def _plain_build(trip, monkeypatch, pins_path, hub):
    """A plain build over the data directory of the first one, with the pins at ``pins_path``; returns its importer.

    Decided as ``import_and_redefine_source`` decides it: the manifests first, then the
    imagefolder, laid out only when the importer does not judge the one on disk complete.
    """
    hub.install(monkeypatch)
    FakeEcoTaxa().install(monkeypatch)
    build = _run_cfg(
        trip.tmp_path / "build",
        f"sources=[{SOURCE}]",
        f'import_overrides=["dataset_import.backup_pins={pins_path}","dataset_import.show_progress=False"]',
    )
    [(_, importer)] = mk.instantiate_selected(mk.select_sources(build), build)
    importer.ensure_sidecars()
    if not importer.imagefolder_is_complete():
        importer._download_and_extract()
        importer._prepare_imagefolder()
    return importer


@pytest.mark.parametrize("next_build_reads", ["the refreshed pins", "the pins of the first backup"])
def test_a_redownload_that_brings_another_manifest_removes_the_imagefolder_laid_out_from_the_old_one(
    round_trip, monkeypatch, caplog, next_build_reads
):
    caplog.set_level(logging.INFO)
    trip = round_trip
    imagefolder = _imagefolder(trip)
    laid_out = tree(imagefolder)
    assert len(laid_out) == 3
    # Since the first backup EcoTaxa gave object 1 the taxon of object 2: the same vignettes, another manifest.
    rows = [dict(row) for row in trip.rows]
    rows[0].update(classif_id=rows[1]["classif_id"], display_name=rows[1]["display_name"])

    outcome, _, pins_path, _ = _second_backup(trip, monkeypatch, "forced", "refresh=redownload", rows=rows)

    # The manifest in the build's data directory is the new one, and the imagefolder laid out from the old one is gone.
    assert outcome.startswith("uploaded: 3 file(s), ")
    assert not imagefolder.exists()
    assert _warnings(caplog) == [
        f"«{SOURCE}»: refresh=redownload paged the manifest(s) of EcoTaxa project(s) {trip.project} again, and what "
        f"EcoTaxa serves now is not what this run found in «{imagefolder.parent / 'tara_pacific_manifests'}». The "
        f"imagefolder «{imagefolder}» was laid out from what was there, so it was removed: the next build would have "
        "reused it, with its objects under the class directories of a manifest that is gone. That build now lays the "
        "imagefolder out again, from the manifests on disk."
    ]

    # The next plain build, whichever pins it reads: every object under the class its manifest on disk gives it.
    if next_build_reads == "the refreshed pins":
        pins = source_backup.load_backup_pins(pins_path)
        hub = FakeHub(repo_id=pins["repo_id"], revision=pins["revision"])
        for entry in pins["sources"][SOURCE]:
            hub.add(entry["path"], trip.api.files[entry["path"]], origin=entry["origin"], route=entry["route"])
    else:
        pins_path, hub = trip.pins_path, trip.hub
    importer = _plain_build(trip, monkeypatch, pins_path, hub)

    named = {
        f"{row['objid']}.jpg": importer.class_map[row["classif_id"]]
        for row in importer.load_manifest()
        if row["classif_id"] in importer.class_map
    }
    held = {Path(path).name: Path(path).parent.name for path in tree(importer.imagefolder_dir)}
    assert held == named and sorted(held) == ["1.jpg", "2.jpg", "3.jpg"]
    # With the refreshed pins object 1 moved to its new class; with the old ones the build went back to the old manifest.
    moved = next_build_reads == "the refreshed pins"
    assert (held["1.jpg"] == held["2.jpg"]) == moved and (held["1.jpg"] == held["3.jpg"]) != moved


def test_a_redownload_that_brings_the_same_manifests_leaves_the_imagefolder_in_place_and_says_nothing(
    round_trip, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    imagefolder = _imagefolder(round_trip)
    laid_out = tree(imagefolder)
    assert len(laid_out) == 3

    _, _, _, ecotaxa = _second_backup(round_trip, monkeypatch, "forced", "refresh=redownload")

    assert len(ecotaxa.posts) == 1, "the manifest was paged again"
    assert tree(imagefolder) == laid_out
    assert not [message for message in caplog.messages if "imagefolder" in message and "emov" in message]
    assert _warnings(caplog) == []
