"""
(c) Inria

Where a RUN takes its raw files from: the run-level side of the Hub backup.

``test_backup_route.py`` pins what one importer makes of ``raw_files_from``. This file
pins what the commands that build many of them do with it:

  (a) the run-level key: ``pz_planktonzilla`` (and the deprecated
      ``pz_generate_planktonzilla``) hand ``raw_files_from`` to every importer as the
      LAST override of its block, so the run's choice wins; unset, every block is what
      it always was; a value that is no route is refused before anything is built, and
      so is an importer's setting typed where no run reads it, on the command's own line;
  (b) the token: on both commands the run's ``hf_token`` reaches each importer as an
      attribute, never as an override (the blocks are logged), unless a source names a
      token of its own;
  (c) the pre-flight report: a file checked in the Hub backup is reported as such, an
      outage of the backup as a whole is reported once for the run, and a publisher
      that is down still blocks as it always did;
  (d) the words: what the help page, the run's config and the module docstring say of a
      token typed on the command line and of ``backup_only``.

The Hub is ``backup_doubles.FakeHub`` and the publishers' probes are
``backup_route_helpers.Probes``. No test reaches the network, and none depends on the
``HF_TOKEN`` of the environment: the tests about the token set or unset it themselves.
"""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import hydra
import pytest
import yaml
from humanize import naturalsize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import planktonzilla.dataset_import.dataset_importer as di
from planktonzilla.dataset_import import source_backup
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk

from .backup_doubles import GATED, METADATA, MISSING, UNREACHABLE, FakeHub
from .backup_route_helpers import CONFIG_DIR, FAKE_TOKEN, Probes, compose_importer, pin_urls, zip_bytes
from .test_gen_planktonzilla_hydra import EXPECTED_TABLE, _expected_overrides, _write_taxonomy_csv
from .test_make_planktonzilla_hydra import _drive, _StubImporter

# What stands for a token found in the environment: never a real credential.
AMBIENT = "ambient-test-token"
# Every token a test here puts anywhere: none of them may reach an override or a log line.
TOKENS = (FAKE_TOKEN, AMBIENT, "source-test-token", "overrides-test-token")

REPO = "plankton-tests/raw-backup"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPO_URL = f"https://huggingface.co/datasets/{REPO}"


# --- Helpers ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch):
    """No test here may behave differently where ``HF_TOKEN`` is set: the run and importer configs read it."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


@pytest.fixture(params=["no HF_TOKEN", "HF_TOKEN set"])
def ambient(request, monkeypatch):
    """Both states of the environment, one after the other: the token ``HF_TOKEN`` holds, or None."""
    if request.param == "no HF_TOKEN":
        return None
    monkeypatch.setenv("HF_TOKEN", AMBIENT)
    return AMBIENT


@pytest.fixture
def hub(monkeypatch):
    return FakeHub().install(monkeypatch)


def _run_cfg(tmp_path, *overrides, config="planktonzilla"):
    """A composed run config. Hydra stays initialised, as inside the command, so the run can compose its importers."""
    csv_path = tmp_path / "taxo.csv"
    _write_taxonomy_csv(str(csv_path), "whoi", "y")
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_raw_files_from_run")
    return hydra.compose(
        config_name=config, overrides=[f"taxonomy_csv_path={csv_path}", f"data_dir={tmp_path / 'data'}", *overrides]
    )


def _hand_built_cfg(tmp_path, **values):
    """The few keys ``instantiate_selected`` reads, as a test (or another tool) builds them by hand: no run key at all."""
    return OmegaConf.create({"data_dir": str(tmp_path / "data"), "refresh": "reuse", "import_overrides": [], **values})


def _recorded_blocks(monkeypatch, importer_factory=None):
    """Record the override block of every importer composed from here on.

    With ``importer_factory`` nothing real is composed or instantiated: each importer
    is what the factory returns. Without it the real ones are built.
    """
    blocks = []
    compose = mk.hydra.compose

    def recording_compose(*args, **kwargs):
        if kwargs.get("config_name") != "import_dataset":
            return compose(*args, **kwargs)  # the run's own config, not an importer's
        blocks.append(list(kwargs["overrides"]))
        return MagicMock() if importer_factory is not None else compose(*args, **kwargs)

    monkeypatch.setattr(mk.hydra, "compose", recording_compose)
    if importer_factory is not None:
        monkeypatch.setattr(mk.hydra.utils, "instantiate", lambda *args, **kwargs: importer_factory())
    return blocks


def _entry(name, import_name=None, **extra):
    return {"name": name, "import_name": import_name or name, "cleanup": False, "redefiner": "none", **extra}


def _no_token_anywhere(blocks, caplog):
    """No token of this file in an override or in anything that was logged, at any level."""
    logged = "\n".join(record.getMessage() for record in caplog.records)
    for token in TOKENS:
        assert not any(token in override for block in blocks for override in block), "a token in an override list"
        assert token not in logged and token not in caplog.text, "a token in a log record"


# --- (a) The run-level key ----------------------------------------------------------------


@pytest.mark.parametrize("config", ["planktonzilla", "generate_planktonzilla", "generate_frepj_only", "backup_sources"])
def test_every_run_config_declares_the_key_and_leaves_it_unset(tmp_path, config):
    # Declared, because a composed config is in struct mode: without the declaration
    # `raw_files_from=origin` on the command line would be refused as an unknown key.
    cfg = _run_cfg(tmp_path, config=config)
    assert "raw_files_from" in cfg and cfg.raw_files_from is None
    for route in source_backup.RAW_FILES_FROM:
        assert _run_cfg(tmp_path, f"raw_files_from={route}", config=config).raw_files_from == route


def test_with_the_key_unset_every_block_is_the_one_the_run_always_emitted(tmp_path, monkeypatch):
    cfg = _run_cfg(tmp_path)
    data_dir = str(cfg.data_dir)
    GlobalHydra.instance().clear()

    blocks, _, _ = _drive(monkeypatch, cfg, tmp_path, mk.main)

    assert blocks == [_expected_overrides(data_dir, import_name, cleanup) for _, import_name, cleanup, _ in EXPECTED_TABLE]


@pytest.mark.parametrize("refresh", ["reuse", "rebuild", "redownload"])
def test_a_config_built_by_hand_without_the_key_gets_todays_blocks(tmp_path, monkeypatch, refresh):
    # The pre-flight tests and the backup tool hand this function configs that were
    # never composed and have no such key: for them nothing changes either.
    blocks = _recorded_blocks(monkeypatch, importer_factory=MagicMock)
    selected = [_entry("whoi", "whoi-plankton"), _entry("zoolake", extra_overrides=["dataset_import.num_proc=2"])]
    cfg = _hand_built_cfg(tmp_path, refresh=refresh, import_overrides=["dataset_import.show_progress=False"])
    assert "raw_files_from" not in cfg and "hf_token" not in cfg

    mk.instantiate_selected(selected, cfg)

    assert blocks == [
        gp.build_overrides(
            cfg.data_dir,
            entry["import_name"],
            entry["cleanup"],
            entry.get("extra_overrides", []),
            refresh=refresh,
            import_overrides=["dataset_import.show_progress=False"],
        )
        for entry in selected
    ]
    # By the key: a value (the data_dir, a temporary directory's path) may hold the words.
    assert not any(str(override).split("=", 1)[0].endswith("raw_files_from") for block in blocks for override in block)


@pytest.mark.parametrize("route", source_backup.RAW_FILES_FROM)
@pytest.mark.parametrize("refresh", ["reuse", "redownload"])
def test_the_runs_route_is_the_last_override_of_every_block(tmp_path, monkeypatch, route, refresh):
    blocks = _recorded_blocks(monkeypatch, importer_factory=MagicMock)
    selected = [
        _entry("whoi", "whoi-plankton"),
        _entry("zoolake", extra_overrides=["dataset_import.raw_files_from=backup_only"]),
    ]
    user = ["dataset_import.num_proc=1", "dataset_import.raw_files_from=origin"]
    cfg = _hand_built_cfg(tmp_path, refresh=refresh, import_overrides=user, raw_files_from=route)

    mk.instantiate_selected(selected, cfg)

    for entry, block in zip(selected, blocks):
        without = gp.build_overrides(
            cfg.data_dir,
            entry["import_name"],
            entry["cleanup"],
            entry.get("extra_overrides", []),
            refresh=refresh,
            import_overrides=user,
        )
        # After the registry's extras, the refresh flags AND the user's own overrides.
        assert block == [*without, f"dataset_import.raw_files_from={route}"]
    assert list(cfg.import_overrides) == user, "the run's own list is not the one that grew"


def test_the_command_hands_the_route_to_every_source(tmp_path, monkeypatch):
    cfg = _run_cfg(tmp_path, "raw_files_from=origin", 'import_overrides=["dataset_import.num_proc=1"]')
    data_dir = str(cfg.data_dir)
    GlobalHydra.instance().clear()

    blocks, _, _ = _drive(monkeypatch, cfg, tmp_path, mk.main)

    assert blocks == [
        [
            *_expected_overrides(data_dir, import_name, cleanup),
            "dataset_import.num_proc=1",
            "dataset_import.raw_files_from=origin",
        ]
        for _, import_name, cleanup, _ in EXPECTED_TABLE
    ]


def test_the_runs_route_beats_a_sources_own_in_a_real_composition(tmp_path, monkeypatch):
    # Not only the order of a list: Hydra keeps the LAST of two overrides of one key,
    # which is what makes the last slot the winning one. Real configs, real importers.
    blocks = _recorded_blocks(monkeypatch)
    cfg = _run_cfg(
        tmp_path,
        "sources=[whoi,zoolake]",
        "raw_files_from=origin",
        'import_overrides=["dataset_import.raw_files_from=backup_only"]',
    )

    importers = mk.instantiate_selected(mk.select_sources(cfg), cfg)

    assert [entry["name"] for entry, _ in importers] == ["whoi", "zoolake"]
    for block in blocks:
        assert block[-2:] == ["dataset_import.raw_files_from=backup_only", "dataset_import.raw_files_from=origin"]
    for _, importer in importers:
        assert importer.raw_files_from == "origin" and importer.backup is None


@pytest.mark.parametrize("value", ["mirror", "Backup", "publisher", "true"])
def test_a_value_that_is_no_route_is_refused_before_any_importer_is_built(tmp_path, monkeypatch, value):
    cfg = _run_cfg(tmp_path, f"raw_files_from={value}")
    GlobalHydra.instance().clear()
    monkeypatch.setattr(mk, "instantiate_selected", lambda *args: pytest.fail("no importer may be built"))
    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: pytest.fail("no importer may be composed"))

    with pytest.raises(ValueError, match="raw_files_from must be one of") as refusal:
        mk.main(cfg)

    message = str(refusal.value)
    assert all(route in message for route in source_backup.RAW_FILES_FROM), "the message names every allowed value"
    assert repr(cfg.raw_files_from) in message, "and the one it was given"
    assert not (tmp_path / "data").exists()


def test_the_plan_names_the_route_only_when_the_run_forces_one(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=mk.logger.name)
    plan = {"selected": [], "registry": [], "base_location": None, "output_dir": tmp_path, "dropped": set()}

    mk.log_plan(cfg=_run_cfg(tmp_path), **plan)
    assert "Raw files from" not in caplog.text

    mk.log_plan(cfg=_run_cfg(tmp_path, "raw_files_from=backup_only"), **plan)
    assert "Raw files from: backup_only (for every source of this run)" in caplog.text


# ... the deprecated entry point ..........................................................


def _compose_deprecated(tmp_path, *overrides, config="generate_planktonzilla"):
    cfg = _run_cfg(tmp_path, *overrides, config=config)
    GlobalHydra.instance().clear()
    return cfg, str(cfg.data_dir)


def test_the_deprecated_command_leaves_the_frozen_block_alone_when_the_key_is_unset(tmp_path, monkeypatch):
    cfg, data_dir = _compose_deprecated(tmp_path)

    blocks, _, _ = _drive(monkeypatch, cfg, tmp_path, gp.main)

    assert blocks == [_expected_overrides(data_dir, import_name, cleanup) for _, import_name, cleanup, _ in EXPECTED_TABLE]
    assert all(len(block) == 4 for block in blocks)


@pytest.mark.parametrize("route", source_backup.RAW_FILES_FROM)
def test_the_deprecated_command_forwards_the_key_as_the_last_override(tmp_path, monkeypatch, route):
    cfg, data_dir = _compose_deprecated(tmp_path, f"raw_files_from={route}")

    blocks, _, _ = _drive(monkeypatch, cfg, tmp_path, gp.main)

    assert blocks == [
        [*_expected_overrides(data_dir, import_name, cleanup), f"dataset_import.raw_files_from={route}"]
        for _, import_name, cleanup, _ in EXPECTED_TABLE
    ]


def test_the_deprecated_command_forwards_nothing_else_to_the_import(tmp_path, monkeypatch):
    # Seen at the seam itself: with the key unset the call is the one it always was,
    # without an `import_overrides` argument at all.
    calls = []

    def recording_import(entry, **kwargs):
        calls.append((entry["name"], kwargs))
        raise KeyboardInterrupt  # the first source is enough: nothing is imported, nothing is saved

    monkeypatch.setattr(gp, "import_and_redefine_source", recording_import)
    for overrides, expected in (
        ((), None),
        (("raw_files_from=backup_only",), ["dataset_import.raw_files_from=backup_only"]),
    ):
        cfg, _ = _compose_deprecated(tmp_path, *overrides)
        calls.clear()
        with pytest.raises(KeyboardInterrupt):
            gp.main(cfg)
        [(name, kwargs)] = calls
        assert name == EXPECTED_TABLE[0][0]
        assert set(kwargs) - {"import_overrides"} == {"data_dir", "redefiner", "num_proc_arg"}
        assert kwargs.get("import_overrides") == expected


def test_the_frepj_only_build_takes_the_same_key(tmp_path, monkeypatch):
    cfg, data_dir = _compose_deprecated(tmp_path, "raw_files_from=origin", config="generate_frepj_only")
    calls = []

    def recording_import(entry, **kwargs):
        calls.append((entry["name"], kwargs))
        raise KeyboardInterrupt

    monkeypatch.setattr(gp, "import_and_redefine_source", recording_import)

    with pytest.raises(KeyboardInterrupt):
        gp.main(cfg)

    [(name, kwargs)] = calls
    assert name == "frepj" and kwargs["import_overrides"] == ["dataset_import.raw_files_from=origin"]
    assert gp.build_overrides(data_dir, "frepj", False, import_overrides=kwargs["import_overrides"])[-1] == (
        "dataset_import.raw_files_from=origin"
    )


@pytest.mark.parametrize("config", ["generate_planktonzilla", "generate_frepj_only"])
@pytest.mark.parametrize("value", ["mirror", "Origin", "false", "0", ""])
def test_the_deprecated_command_refuses_a_value_that_is_no_route_in_the_words_of_the_new_one(
    tmp_path, monkeypatch, config, value
):
    # `false`, `0` and an empty value are no route either: they used to be taken for
    # "unset", and the build went on along the default route without a word.
    cfg, _ = _compose_deprecated(tmp_path, f"raw_files_from={value}", config=config)
    new_cfg = _run_cfg(tmp_path, f"raw_files_from={value}")
    GlobalHydra.instance().clear()
    monkeypatch.setattr(gp, "import_and_redefine_source", lambda *args, **kwargs: pytest.fail("no source may be imported"))
    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: pytest.fail("no importer may be composed"))

    with pytest.raises(ValueError, match="raw_files_from must be one of") as refusal:
        gp.main(cfg)

    assert repr(cfg.raw_files_from) in str(refusal.value), "the message names the value it was given"
    with pytest.raises(ValueError) as of_the_new_command:
        mk.main(new_cfg)
    assert str(refusal.value) == str(of_the_new_command.value)
    assert not (tmp_path / "data").exists()


# ... an importer's setting typed beside the run ..........................................

BUILD_COMMANDS = [(mk.main, "planktonzilla"), (gp.main, "generate_planktonzilla"), (gp.main, "generate_frepj_only")]


@pytest.mark.parametrize("config", [config for _, config in BUILD_COMMANDS])
def test_no_build_config_has_an_importer_node_of_its_own(tmp_path, config):
    # What the refusal below rests on: a `dataset_import` node on a run is always one somebody typed.
    assert "dataset_import" not in _run_cfg(tmp_path, config=config)


@pytest.mark.parametrize("main, config", BUILD_COMMANDS)
@pytest.mark.parametrize("key", ["raw_files_from", "force_download", "hf_token"])
def test_an_importer_setting_typed_on_the_commands_own_line_is_refused_before_anything_is_built(
    tmp_path, monkeypatch, main, config, key
):
    # `dataset_import.raw_files_from=origin` is refused by Hydra, which suggests the `+`. With
    # it the line composes into a node no importer is built from: the run used to go on along
    # the route it had, and read the backup while its user believed it was told not to.
    typed = {"raw_files_from": "origin", "force_download": "true", "hf_token": FAKE_TOKEN}[key]
    cfg = _run_cfg(tmp_path, f"+dataset_import.{key}={typed}", config=config)
    assert cfg.raw_files_from is None and list(cfg.dataset_import) == [key]
    GlobalHydra.instance().clear()
    monkeypatch.setattr(mk, "instantiate_selected", lambda *args: pytest.fail("no importer may be built"))
    monkeypatch.setattr(gp, "import_and_redefine_source", lambda *args, **kwargs: pytest.fail("no source may be imported"))
    monkeypatch.setattr(gp.hydra, "compose", lambda *args, **kwargs: pytest.fail("no importer may be composed"))

    with pytest.raises(ValueError, match="`dataset_import`") as refusal:
        main(cfg)

    message = str(refusal.value)
    assert f"(dataset_import.{key})" in message, "the message names the setting that would have been ignored"
    # The two spellings a run does read: the run's own key, and an importer's key where importers are built from.
    assert "raw_files_from=<route> on the command line" in message
    assert "dataset_import.<key>=<value>" in message and "import_overrides" in message and "extra_overrides" in message
    assert FAKE_TOKEN not in message, "a setting is named by its key: its value may be a token"
    assert not (tmp_path / "data").exists()


# --- (b) The token ------------------------------------------------------------------------


def test_the_runs_token_reaches_every_importer_as_an_attribute_and_nothing_else(tmp_path, monkeypatch, caplog, ambient):
    caplog.set_level(logging.DEBUG)
    blocks = _recorded_blocks(monkeypatch)
    # On the command line, so it is this run's whatever HF_TOKEN holds.
    cfg = _run_cfg(tmp_path, "sources=[whoi,zoolake]", "raw_files_from=origin", f"hf_token={FAKE_TOKEN}")

    importers = mk.instantiate_selected(mk.select_sources(cfg), cfg)

    assert [importer.hf_token for _, importer in importers] == [FAKE_TOKEN, FAKE_TOKEN]
    assert len(blocks) == 2
    _no_token_anywhere(blocks, caplog)


def test_without_a_token_of_its_own_the_run_follows_the_environment(tmp_path, monkeypatch, caplog, ambient):
    caplog.set_level(logging.DEBUG)
    blocks = _recorded_blocks(monkeypatch)
    cfg = _run_cfg(tmp_path, "sources=[whoi,zoolake]", "raw_files_from=origin")
    assert cfg.hf_token == ambient

    importers = mk.instantiate_selected(mk.select_sources(cfg), cfg)

    # HF_TOKEN when there is one; else nothing, and the client falls back to the saved login.
    assert [importer.hf_token for _, importer in importers] == [ambient, ambient]
    _no_token_anywhere(blocks, caplog)


def test_a_run_without_a_token_leaves_each_importer_the_one_it_has(tmp_path, monkeypatch, ambient):
    _recorded_blocks(monkeypatch)
    cfg = _run_cfg(tmp_path, "sources=[zoolake]", "raw_files_from=origin", "hf_token=null")

    [(_, importer)] = mk.instantiate_selected(mk.select_sources(cfg), cfg)

    assert importer.hf_token == ambient


@pytest.mark.parametrize("spelling", ["dataset_import.hf_token", "++dataset_import.hf_token"])
def test_a_source_that_names_a_token_of_its_own_keeps_it(tmp_path, monkeypatch, caplog, ambient, spelling):
    caplog.set_level(logging.DEBUG, logger=mk.logger.name)
    _run_cfg(tmp_path)  # Hydra initialised: the importers below are really composed
    own = [f"{spelling}=source-test-token", "dataset_import.raw_files_from=origin"]
    selected = [_entry("whoi", "whoi-plankton", extra_overrides=own), _entry("zoolake")]
    cfg = _hand_built_cfg(tmp_path, hf_token=FAKE_TOKEN, raw_files_from="origin")

    (_, whoi), (_, zoolake) = mk.instantiate_selected(selected, cfg)

    # In the registry's `extra_overrides`: that source's own account, the run's for the other.
    assert (whoi.hf_token, zoolake.hf_token) == ("source-test-token", FAKE_TOKEN)

    # In the user's `import_overrides`: every source's.
    cfg = _hand_built_cfg(
        tmp_path, hf_token=FAKE_TOKEN, raw_files_from="origin", import_overrides=[f"{spelling}=overrides-test-token"]
    )
    importers = mk.instantiate_selected([_entry("whoi", "whoi-plankton"), _entry("zoolake")], cfg)
    assert [importer.hf_token for _, importer in importers] == ["overrides-test-token", "overrides-test-token"]
    assert FAKE_TOKEN not in caplog.text


def test_stand_ins_that_have_no_token_field_are_left_alone(tmp_path, monkeypatch, ambient):
    # The pre-flight is also driven over importers that are not importers: one with the
    # protocol's methods and nothing else, and a mock, whose every attribute "exists".
    made = []

    def factory():
        made.append(
            [_StubImporter(tmp_path / "a"), MagicMock(), SimpleNamespace(hf_token=None), SimpleNamespace(hf_token="x")][
                len(made)
            ]
        )
        return made[-1]

    blocks = _recorded_blocks(monkeypatch, importer_factory=factory)
    cfg = _hand_built_cfg(tmp_path, hf_token=FAKE_TOKEN)

    mk.instantiate_selected([_entry(name) for name in ("stub", "mock", "unset", "set")], cfg)

    stub, mock, unset, already_set = made
    assert not hasattr(stub, "hf_token")
    assert "hf_token" not in vars(mock), "a mock's attribute is not a token field: nothing was assigned to it"
    # What does have the field, holding nothing or a token, is given the run's.
    assert (unset.hf_token, already_set.hf_token) == (FAKE_TOKEN, FAKE_TOKEN)
    assert not any(FAKE_TOKEN in override for block in blocks for override in block)


def test_a_dry_run_logs_no_token(tmp_path, monkeypatch, caplog, ambient):
    caplog.set_level(logging.DEBUG)
    cfg = _run_cfg(tmp_path, "sources=[whoi,zoolake]", "dry_run=true", "raw_files_from=origin", f"hf_token={FAKE_TOKEN}")
    GlobalHydra.instance().clear()
    blocks = _recorded_blocks(monkeypatch, importer_factory=lambda: _StubImporter(tmp_path / "imagefolder"))

    mk.main(cfg)

    assert len(blocks) == 2 and "PRE-FLIGHT" in caplog.text
    _no_token_anywhere(blocks, caplog)


# ... the deprecated entry point ..........................................................


def _stop_there():
    raise KeyboardInterrupt


def _first_importer_built_by(monkeypatch, run):
    """Call ``run`` up to the first step of its first source; returns the importer it composed for it.

    The importer is the real one, built where the deprecated command builds its own
    (``import_and_redefine_source``). The first thing a source's turn does with it is to
    obtain its sidecar inputs: the run is stopped there, before any file is asked for.
    """
    built = []
    instantiate = gp.hydra.utils.instantiate

    def recording_instantiate(*args, **kwargs):
        importer = instantiate(*args, **kwargs)
        importer.ensure_sidecars = _stop_there
        built.append(importer)
        return importer

    with monkeypatch.context() as patch:
        patch.setattr(gp.hydra.utils, "instantiate", recording_instantiate)
        with pytest.raises(KeyboardInterrupt):
            run()
    [importer] = built
    return importer


@pytest.mark.parametrize("config", ["generate_planktonzilla", "generate_frepj_only"])
def test_the_deprecated_command_reads_the_backup_as_the_account_of_the_run(tmp_path, monkeypatch, caplog, ambient, config):
    caplog.set_level(logging.DEBUG)
    hub = FakeHub.of_pins(source_backup.load_backup_pins()).install(monkeypatch)
    probes = Probes().install(monkeypatch)
    blocks = _recorded_blocks(monkeypatch)
    # On the command line, so it is this run's whatever HF_TOKEN holds.
    cfg = _run_cfg(tmp_path, f"hf_token={FAKE_TOKEN}", config=config)

    importer = _first_importer_built_by(monkeypatch, lambda: gp.main(cfg))

    assert importer.hf_token == FAKE_TOKEN
    # Not only a field: it is the account the Hub is asked as, about every file of the source.
    assert importer.backup is not None and all(result.ok for result in importer.probe_downloads(timeout=1))
    assert hub.calls and {call.token for call in hub.calls} == {FAKE_TOKEN}
    assert probes.asked == []
    # As an attribute and nothing else: the block is the frozen one, and no line of the log holds a token.
    first = cfg.datasets[0]
    assert blocks == [_expected_overrides(str(cfg.data_dir), first["import_name"], first["cleanup"])]
    _no_token_anywhere(blocks, caplog)


def test_a_deprecated_run_without_a_token_leaves_the_importer_the_one_it_has(tmp_path, monkeypatch, ambient):
    cfg = _run_cfg(tmp_path, "raw_files_from=origin", "hf_token=null", config="generate_planktonzilla")

    importer = _first_importer_built_by(monkeypatch, lambda: gp.main(cfg))

    # What its own config resolved: HF_TOKEN when there is one; else nothing, and the client's saved login.
    assert importer.hf_token == ambient


@pytest.mark.parametrize("spelling", ["dataset_import.hf_token", "++dataset_import.hf_token"])
def test_in_a_deprecated_run_a_source_that_names_a_token_of_its_own_keeps_it(tmp_path, monkeypatch, caplog, ambient, spelling):
    caplog.set_level(logging.DEBUG, logger=gp.logger.name)
    blocks = _recorded_blocks(monkeypatch)
    _run_cfg(tmp_path)  # Hydra initialised: the importers below are really composed
    data_dir = str(tmp_path / "data")

    def built_for(entry):
        def run():
            gp.import_and_redefine_source(entry, data_dir=data_dir, redefiner=MagicMock(), num_proc_arg=1, hf_token=FAKE_TOKEN)

        return _first_importer_built_by(monkeypatch, run)

    own = [f"{spelling}=source-test-token", "dataset_import.raw_files_from=origin"]
    plain = ["dataset_import.raw_files_from=origin"]
    whoi = built_for(_entry("whoi", "whoi-plankton", extra_overrides=own))
    zoolake = built_for(_entry("zoolake", extra_overrides=plain))

    # In the registry's `extra_overrides`: that source's own account, the run's for the other.
    assert (whoi.hf_token, zoolake.hf_token) == ("source-test-token", FAKE_TOKEN)
    # Neither block grew: the run's token is in no override, and in no line of the log.
    assert blocks == [
        gp.build_overrides(data_dir, "whoi-plankton", False, own),
        gp.build_overrides(data_dir, "zoolake", False, plain),
    ]
    assert FAKE_TOKEN not in caplog.text


def test_an_importer_the_caller_built_is_not_given_a_token_by_the_import(tmp_path):
    # The path of pz_planktonzilla, which builds every importer itself and has by then
    # given each one the run's token, or left it its own: the import takes it as it is.
    handed = SimpleNamespace(hf_token="source-test-token", imagefolder_dir=tmp_path, ensure_sidecars=_stop_there)

    with pytest.raises(KeyboardInterrupt):
        gp.import_and_redefine_source(
            _entry("whoi", "whoi-plankton"),
            data_dir=str(tmp_path / "data"),
            redefiner=MagicMock(),
            num_proc_arg=1,
            importer=handed,
            hf_token=FAKE_TOKEN,
        )

    assert handed.hf_token == "source-test-token"


# --- (c) The pre-flight report ------------------------------------------------------------


def _in_backup(name, size=1000, detail=None, warning=None):
    """A file of the backup as an importer reports it: one the Hub confirmed it holds, unless ``detail`` says otherwise."""
    if detail is None:
        detail = f"{naturalsize(size)}, sha256 confirmed by the Hub"
    location = f"{REPO_URL}/resolve/{COMMIT}/{name}"
    return di.ProbeResult(kind="backup", location=location, ok=True, detail=detail, size=size, warning=warning)


def _at_publisher(url, ok=True, size=1024):
    detail = "HTTP 200, application/zip" if ok else "HTTP 503, text/html"
    return di.ProbeResult(kind="url", location=url, ok=ok, detail=detail, size=size if ok else None)


def _outage(reason="the repo is gated and this account was not granted access", repo_url=REPO_URL):
    """The line every source of a run reports when the backup as a whole is out of reach."""
    return di.ProbeResult(
        kind="backup",
        location=repo_url,
        ok=True,
        detail=reason,
        warning=f"unavailable - {reason}; a real run takes this source's files from their publisher(s) instead",
    )


def _checked(results_by_source, fetch=None, **kwargs):
    """``check_source_downloads`` over one stand-in importer per source; returns ``(checks, total)``."""
    importers = [({"name": name}, _StubImporter(Path("/nowhere"), results)) for name, results in results_by_source.items()]
    fetch = list(results_by_source) if fetch is None else fetch
    return mk.check_source_downloads(importers, fetch, scope="all", timeout=1, **kwargs)


def _named(checks, name):
    return [check for check in checks if check.name == name]


def test_a_sidecar_taken_from_the_backup_counts_as_a_fetched_one(tmp_path):
    bundled = tmp_path / "crosswalk.csv"
    bundled.write_text("a,b\n")
    imagefolder = tmp_path / "imagefolder"
    (imagefolder / "a_class").mkdir(parents=True)
    targets = [
        ("backup", f"{REPO_URL}/resolve/{COMMIT}/frepj/Table_S1.csv"),
        ("backup", f"{REPO_URL}/resolve/{COMMIT}/frepj/Table_S3.csv"),
        ("url", "https://publisher.example/Table_S4.csv"),
        ("bundled", str(bundled)),
    ]
    stub = _StubImporter(imagefolder, sidecar_targets=targets, missing_sidecars=[])

    # A SimpleNamespace, as the report's own tests pass: it reads no route from the run.
    checks, fetch_names = mk.report_source_state([({"name": "frepj"}, stub)], SimpleNamespace(refresh="reuse"))

    [check] = _named(checks, "sidecars:frepj")
    assert check.ok and check.detail == "3 fetched sidecar target(s) satisfied, 1 bundled"
    assert fetch_names == []


def test_a_passing_line_says_the_targets_were_checked_in_the_hub_backup_and_names_it():
    checks, total = _checked({"whoi": [_in_backup("whoi/2006.zip", 1000), _in_backup("whoi/2007.zip", 2000)]})

    [check] = checks
    assert (check.name, check.ok, check.blocking) == ("download:whoi", True, True)
    assert check.detail == f"2 target(s) reachable, 3.0 kB, all checked in the Hub backup {REPO}@{COMMIT[:12]}"
    assert total == 3000


def test_a_passing_line_reads_as_it_always_did_when_no_target_is_in_the_backup():
    urls = ["https://publisher.example/a.zip", "https://publisher.example/b.zip"]

    checks, _ = _checked({"whoi": [_at_publisher(url) for url in urls]})

    assert [(check.name, check.ok, check.detail) for check in checks] == [
        ("download:whoi", True, "2 target(s) reachable, 2.0 kB")
    ]


def test_a_source_with_both_kinds_of_target_says_how_many_were_checked_in_the_backup():
    results = [
        _in_backup("frepj/images.zip", 5000),
        _in_backup("frepj/Table_S1.csv", 100),
        _at_publisher("https://publisher.example/t.csv"),
    ]

    [check] = _checked({"frepj": results})[0]

    assert check.detail == f"3 target(s) reachable, 6.1 kB, 2 of them checked in the Hub backup {REPO}@{COMMIT[:12]}"


def test_a_backup_outage_shared_by_several_sources_is_one_check_for_the_run():
    urls = {name: f"https://{name}.example/archive.zip" for name in ("whoi", "zoolake", "isiisnet")}

    checks, total = _checked({name: [_outage(), _at_publisher(url)] for name, url in urls.items()})

    [backup] = _named(checks, "backup")
    assert (backup.ok, backup.blocking) == (False, False), "a warning: the run goes on without the backup"
    assert backup.detail == (
        f"{REPO_URL} — unavailable - the repo is gated and this account was not granted access; a real run takes the "
        "files of 3 source(s) from their publisher(s) instead: whoi, zoolake, isiisnet"
    )
    assert checks[0] is backup, "first: it explains why every line after it is a publisher's"
    # Each source's own line is the one it has on the publisher route: the outage is neither
    # one of its targets nor repeated under its name.
    for name in urls:
        [own] = _named(checks, f"download:{name}")
        assert (own.ok, own.detail) == (True, "1 target(s) reachable, 1.0 kB")
    assert len(checks) == 4 and total == 3 * 1024


def test_a_file_the_backup_lacks_keeps_its_own_warning_under_its_source():
    lacking = _in_backup(
        "whoi/2007.zip",
        size=None,
        detail="not at the pinned revision",
        warning="unavailable - not at the pinned revision; a real run takes this file from its publisher instead",
    )
    results = [_in_backup("whoi/2006.zip", 1000), lacking, _at_publisher("https://whoi.example/2007.zip")]

    checks, _ = _checked({"whoi": results, "zoolake": [_in_backup("zoolake/data.zip", 500)]})

    assert _named(checks, "backup") == [], "one file is not the backup: nothing is said for the run as a whole"
    passing, warning = _named(checks, "download:whoi")
    # Two files, so two targets: the copy the backup lacks is not a third one that is "reachable".
    assert (
        passing.ok
        and passing.detail == f"2 target(s) reachable, 2.0 kB, 1 of them checked in the Hub backup {REPO}@{COMMIT[:12]}"
    )
    assert (warning.ok, warning.blocking) == (False, False)
    assert warning.detail == f"{lacking.location} — {lacking.warning}"


def test_a_backup_copy_that_only_a_note_stands_for_is_not_counted_as_reachable_either():
    # A Tara Pacific shard the backup lacks: the run walks the vault instead, which no probe stands for.
    lacking = _in_backup(
        "tara_pacific_hsn/vignettes-0001.tar",
        size=None,
        detail="not at the pinned revision",
        warning="unavailable - not at the pinned revision; a real run fetches the vignettes it holds from the EcoTaxa vault "
        "instead, one request each",
    )
    results = [
        _in_backup("tara_pacific_hsn/vignettes-0000.tar", 4000),
        lacking,
        _in_backup("tara_pacific_hsn/manifest.tsv", 96),
    ]

    passing, warning = _named(_checked({"tara_pacific_hsn": results})[0], "download:tara_pacific_hsn")

    assert passing.ok and passing.detail == f"2 target(s) reachable, 4.1 kB, all checked in the Hub backup {REPO}@{COMMIT[:12]}"
    assert (warning.ok, warning.blocking, warning.detail) == (False, False, f"{lacking.location} — {lacking.warning}")


def test_a_mirror_the_run_moves_past_is_counted_as_it_always_was():
    # Only a copy of the BACKUP leaves the count. On the publisher route a pinned mirror
    # that failed is a route that was probed, and its source's line is to the letter the
    # one that route always printed.
    mirror = di.ProbeResult(
        kind="mirror",
        location="https://mirror.example/planktonset.zip",
        ok=True,
        detail="HTTP 503, text/html",
        warning="failed — HTTP 503, text/html; a real run moves on to download_uris",
    )

    checks, total = _checked({"planktonset1.0": [mirror, _at_publisher("https://publisher.example/planktonset.zip")]})

    assert [(check.name, check.ok, check.blocking, check.detail) for check in checks] == [
        ("download:planktonset1.0", True, True, "2 target(s) reachable, 1.0 kB"),
        ("download:planktonset1.0", False, False, f"{mirror.location} — {mirror.warning}"),
    ]
    assert total == 1024


def test_a_publisher_that_is_down_still_blocks_when_the_backup_is_out_of_reach():
    down = "https://zoolake.example/archive.zip"
    results = {
        "whoi": [_outage(), _at_publisher("https://whoi.example/a.zip")],
        "zoolake": [_outage(), _at_publisher(down, ok=False)],
    }

    audit, _ = _checked(results)
    [failed] = _named(audit, "download:zoolake")
    assert (failed.ok, failed.blocking) == (False, True)
    # Counted as on the publisher route: one target, the publisher's, and it is down.
    assert failed.detail == f"1/1 unreachable: {down} — HTTP 503, text/html"
    assert [check.blocking for check in _named(audit, "backup")] == [False]

    # On a real run only a source this run would fetch can stop it, as before.
    gate, _ = _checked(results, fetch=["whoi"], audit=False)
    [reused] = _named(gate, "download:zoolake")
    assert not reused.ok and not reused.blocking and "not blocking" in reused.detail


def test_there_is_one_check_per_backup_however_each_source_was_turned_away():
    # Two sources of one run can be refused in two ways (one timed out, the other was told
    # the Hub is down): it is still one backup the run does without. Another repo is another.
    other_repo = "https://huggingface.co/datasets/another-owner/another-backup"
    results = {
        "whoi": [_outage("the Hub did not answer in time"), _at_publisher("https://whoi.example/a.zip")],
        "zoolake": [_outage("the Hub could not be reached"), _at_publisher("https://zoolake.example/a.zip")],
        "isiisnet": [_outage("the repo does not exist", other_repo), _at_publisher("https://isiisnet.example/a.zip")],
    }

    ours, theirs = _named(_checked(results)[0], "backup")

    assert ours.detail == (
        f"{REPO_URL} — unavailable - the Hub did not answer in time; the Hub could not be reached; a real run takes the "
        "files of 2 source(s) from their publisher(s) instead: whoi, zoolake"
    )
    assert theirs.detail == (
        f"{other_repo} — unavailable - the repo does not exist; a real run takes the files of 1 source(s) from their "
        "publisher(s) instead: isiisnet"
    )


def test_on_a_real_run_the_backup_check_says_taken_from_the_publishers_only_of_the_sources_the_run_fetches():
    urls = {name: f"https://{name}.example/archive.zip" for name in ("whoi", "zoolake", "isiisnet")}
    results = {name: [_outage(), _at_publisher(url)] for name, url in urls.items()}
    unavailable = f"{REPO_URL} — unavailable - the repo is gated and this account was not granted access"
    taken = "a real run takes the files of {} source(s) from their publisher(s) instead: {}"
    reused = "this run fetches nothing for {} source(s) whose imagefolder it reuses: {}"

    # check_downloads=all on a REAL run that fetches zoolake alone: the other two are
    # probed as well, and this run takes nothing of theirs from anywhere.
    gate, total = _checked(results, fetch=["zoolake"], audit=False)
    [backup] = _named(gate, "backup")
    assert backup.detail == f"{unavailable}; {taken.format(1, 'zoolake')}; {reused.format(2, 'whoi, isiisnet')}"
    assert (backup.ok, backup.blocking) == (False, False) and total == 1024

    # A real run that fetches every source it probes, then one that fetches none of them.
    [backup] = _named(_checked(results, audit=False)[0], "backup")
    assert backup.detail == f"{unavailable}; {taken.format(3, 'whoi, zoolake, isiisnet')}"
    [backup] = _named(_checked(results, fetch=[], audit=False)[0], "backup")
    assert backup.detail == f"{unavailable}; {reused.format(3, 'whoi, zoolake, isiisnet')}"

    # A dry run builds nothing and asks about every source: its line is the one it was.
    [backup] = _named(_checked(results, fetch=["zoolake"])[0], "backup")
    assert backup.detail == f"{unavailable}; {taken.format(3, 'whoi, zoolake, isiisnet')}"


def test_a_source_with_nothing_but_the_backup_to_probe_is_not_reported_as_zero_targets():
    # A source whose fallback no probe stands for reports the outage and nothing else.
    checks, _ = _checked({"tara_pacific_hsn": [_outage()], "whoi": [_outage(), _at_publisher("https://whoi.example/a.zip")]})

    [own] = _named(checks, "download:tara_pacific_hsn")
    assert own.ok and own.detail == "no publisher target to probe; see the backup check"
    [backup] = _named(checks, "backup")
    assert "2 source(s)" in backup.detail and backup.detail.endswith(": tara_pacific_hsn, whoi")


def test_reports_built_on_stand_in_results_are_untouched():
    # A result that names no backup at all, a warning included, is reported as it was.
    html = di.ProbeResult(
        kind="url",
        location="https://example.invalid/a.zip",
        ok=True,
        detail="HTTP 200, text/html",
        size=10,
        warning="an HTML page",
    )

    checks, total = _checked({"whoi": [html]})

    assert [(check.name, check.ok, check.blocking, check.detail) for check in checks] == [
        ("download:whoi", True, True, "1 target(s) reachable, 10 Bytes"),
        ("download:whoi", False, False, "https://example.invalid/a.zip — an HTML page"),
    ]
    assert total == 10


# ... real registry importers, end to end ................................................


def _registry_run(tmp_path, hub, *overrides):
    """A ``pz_planktonzilla`` run over whoi and zoolake, every archive of both pinned in ``hub``.

    Returns ``(cfg, importers, urls)``: the composed run, its REAL importers as the
    command builds them, and each source's publisher URLs.
    """
    urls = {
        name: di._as_uri_list(compose_importer(stem, tmp_path / "data", raw_files_from="origin").download_uris)
        for name, stem in (("whoi", "whoi-plankton"), ("zoolake", "zoolake"))
    }
    for name, source_urls in urls.items():
        pin_urls(
            hub, name, {url: zip_bytes({f"{name}/{index}.png": b"x" * (index + 1)}) for index, url in enumerate(source_urls)}
        )
    pins = hub.write_pins(tmp_path / "pins")
    cfg = _run_cfg(
        tmp_path,
        "sources=[whoi,zoolake]",
        "dry_run=true",
        "check_downloads=all",
        f"hf_token={FAKE_TOKEN}",
        f'import_overrides=["dataset_import.backup_pins={pins}","dataset_import.show_progress=False"]',
        *overrides,
    )
    return cfg, mk.instantiate_selected(mk.select_sources(cfg), cfg), urls


def _preflight(cfg, importers):
    """The source part of the pre-flight, as ``run_preflight`` chains it."""
    source_checks, fetch_names = mk.report_source_state(importers, cfg)
    download_checks, total = mk.check_source_downloads(
        importers, fetch_names, scope=cfg.check_downloads, timeout=cfg.check_timeout, audit=bool(cfg.dry_run)
    )
    return source_checks + download_checks, total


def _pinned_bytes(hub, name):
    return sum(entry.size for entry in hub.backup(name).entries)


@pytest.mark.parametrize("route", [None, "backup", "backup_only"])
def test_a_run_that_reads_the_backup_is_probed_in_the_backup(tmp_path, hub, monkeypatch, route, ambient):
    probes = Probes().install(monkeypatch)
    cfg, importers, urls = _registry_run(tmp_path, hub, *([f"raw_files_from={route}"] if route else []))

    checks, total = _preflight(cfg, importers)

    assert not [check for check in checks if not check.ok]
    named = f"all checked in the Hub backup {hub.repo_id}@{hub.revision[:12]}"
    for name in ("whoi", "zoolake"):
        [check] = _named(checks, f"download:{name}")
        assert check.detail == f"{len(urls[name])} target(s) reachable, {naturalsize(_pinned_bytes(hub, name))}, {named}"
    assert total == _pinned_bytes(hub, "whoi") + _pinned_bytes(hub, "zoolake")
    # Ten files asked about on the Hub, as the run's account; no publisher was asked anything.
    assert len(hub.calls) == 10 and {call.function for call in hub.calls} == {METADATA}
    assert {call.token for call in hub.calls} == {FAKE_TOKEN}
    assert probes.asked == []


def test_a_run_without_access_to_the_backup_says_so_once_and_is_probed_at_the_publishers(
    tmp_path, hub, monkeypatch, caplog, ambient
):
    caplog.set_level(logging.INFO, logger=mk.logger.name)
    probes = Probes().install(monkeypatch)
    cfg, importers, urls = _registry_run(tmp_path, hub)
    hub.fail(GATED)

    checks, total = _preflight(cfg, importers)

    [backup] = _named(checks, "backup")
    assert not backup.ok and not backup.blocking
    assert backup.detail.startswith(f"https://huggingface.co/datasets/{hub.repo_id} — unavailable - ")
    assert "gated" in backup.detail
    assert backup.detail.endswith("a real run takes the files of 2 source(s) from their publisher(s) instead: whoi, zoolake")
    # Each source reads exactly as it does on the publisher route, and nothing else warns.
    for name in ("whoi", "zoolake"):
        [check] = _named(checks, f"download:{name}")
        assert (
            check.ok and check.detail == f"{len(urls[name])} target(s) reachable, {naturalsize(len(urls[name]) * Probes.SIZE)}"
        )
    assert [check.name for check in checks if not check.ok] == ["backup"]
    assert total == 10 * Probes.SIZE
    assert sorted(probes.asked) == sorted(("url", url) for name in urls for url in urls[name])
    # At most one request per source (they probe side by side): never one per file.
    assert 1 <= len(hub.calls) <= 2

    # And through the report as the command prints it: one WARN line for the backup.
    mk.log_preflight(checks)
    assert caplog.text.count("[WARN] backup") == 1 and "[FAIL]" not in caplog.text
    assert FAKE_TOKEN not in caplog.text


def test_a_real_run_does_not_say_it_takes_from_the_publisher_the_files_of_a_source_it_reuses(tmp_path, hub, monkeypatch):
    Probes().install(monkeypatch)
    cfg, importers, _ = _registry_run(tmp_path, hub)
    hub.fail(GATED)

    # `check_downloads=all` on a real run whose whoi imagefolder is built: zoolake alone is fetched.
    checks, total = mk.check_source_downloads(importers, ["zoolake"], scope="all", timeout=cfg.check_timeout, audit=False)

    [backup] = _named(checks, "backup")
    assert backup.detail.endswith(
        "; a real run takes the files of 1 source(s) from their publisher(s) instead: zoolake; this run fetches nothing "
        "for 1 source(s) whose imagefolder it reuses: whoi"
    )
    assert not backup.ok and not backup.blocking and total == Probes.SIZE


def test_a_file_the_backup_lacks_is_one_target_of_its_source_and_not_two(tmp_path, hub, monkeypatch):
    probes = Probes().install(monkeypatch)
    cfg, importers, urls = _registry_run(tmp_path, hub)
    lacking = hub.backup("whoi").entries[2]
    hub.fail(MISSING, path=lacking.path)

    checks, total = _preflight(cfg, importers)

    # Nine archives, nine targets: eight in the backup and one at its publisher.
    passing, warning = _named(checks, "download:whoi")
    fetched = _pinned_bytes(hub, "whoi") - lacking.size + Probes.SIZE
    named = f"8 of them checked in the Hub backup {hub.repo_id}@{hub.revision[:12]}"
    assert len(urls["whoi"]) == 9
    assert passing.ok and passing.detail == f"9 target(s) reachable, {naturalsize(fetched)}, {named}"
    assert (warning.ok, warning.blocking) == (False, False)
    assert warning.detail.startswith(f"{hub.backup('whoi').url(lacking)} — unavailable - ")
    assert warning.detail.endswith("; a real run takes this file from its publisher instead")
    assert probes.asked == [("url", lacking.origin)]
    assert total == fetched + _pinned_bytes(hub, "zoolake")


def test_a_publisher_that_is_down_blocks_a_run_that_cannot_reach_the_backup(tmp_path, hub, monkeypatch):
    cfg, importers, urls = _registry_run(tmp_path, hub)
    hub.fail(UNREACHABLE)
    [down] = urls["zoolake"]
    Probes(down={down}).install(monkeypatch)

    checks, _ = _preflight(cfg, importers)

    [failed] = _named(checks, "download:zoolake")
    assert (failed.ok, failed.blocking) == (False, True)
    assert failed.detail == f"1/1 unreachable: {down} — {Probes.DETAIL_DOWN}"
    assert [check.ok for check in _named(checks, "download:whoi")] == [True]
    assert len(_named(checks, "backup")) == 1


def test_under_backup_only_an_unreachable_backup_blocks_and_no_publisher_is_asked(tmp_path, hub, monkeypatch):
    probes = Probes().install(monkeypatch)
    cfg, importers, urls = _registry_run(tmp_path, hub, "raw_files_from=backup_only")
    hub.fail(GATED)

    checks, total = _preflight(cfg, importers)

    assert probes.asked == [] and total == 0
    assert _named(checks, "backup") == [], "there is no publisher to fall back to: every file is a failure of its source"
    for name in ("whoi", "zoolake"):
        [check] = _named(checks, f"download:{name}")
        assert (check.ok, check.blocking) == (False, True)
        assert check.detail.startswith(f"{len(urls[name])}/{len(urls[name])} unreachable: ")
        assert hub.backup(name).url(hub.backup(name).entries[0]) in check.detail and "gated" in check.detail


def test_on_the_publisher_route_the_report_is_the_one_it_always_was(tmp_path, hub, monkeypatch, ambient):
    probes = Probes().install(monkeypatch)
    cfg, importers, urls = _registry_run(tmp_path, hub, "raw_files_from=origin")

    checks, total = _preflight(cfg, importers)

    assert hub.calls == [], "the publisher audit asks the Hub nothing"
    assert [(check.name, check.ok, check.detail) for check in checks if check.name.startswith(("download", "backup"))] == [
        ("download:whoi", True, f"9 target(s) reachable, {naturalsize(9 * Probes.SIZE)}"),
        ("download:zoolake", True, f"1 target(s) reachable, {naturalsize(Probes.SIZE)}"),
    ]
    assert total == 10 * Probes.SIZE
    assert sorted(probes.asked) == sorted(("url", url) for name in urls for url in urls[name])


def test_the_whole_dry_run_goes_through_with_the_backup_out_of_reach(tmp_path, hub, monkeypatch, caplog):
    # The command itself, not its parts: a backup nobody let this account into is a
    # warning of the pre-flight, and the dry run ends as one that could proceed.
    caplog.set_level(logging.INFO, logger=mk.logger.name)
    Probes().install(monkeypatch)
    cfg, _, _ = _registry_run(tmp_path, hub)
    hub.fail(GATED)
    monkeypatch.setattr(mk, "atomic_replace", lambda *args, **kwargs: pytest.fail("a dry run writes nothing"))

    mk.main(cfg)

    assert caplog.text.count("[WARN] backup") == 1
    assert "0 blocking failure(s)" in caplog.text
    assert FAKE_TOKEN not in caplog.text


# --- (d) What the command says of itself --------------------------------------------------


def _said(where) -> str:
    """What one of the three places that describe the run says, as one line of words.

    A comment's ``#``, a docstring's backquotes and every line break are left out, so
    that a sentence reads the same wherever it was wrapped.
    """
    if where == "the module docstring":
        text = mk.__doc__
    elif where == "the help page":
        text = yaml.safe_load((CONFIG_DIR / "hydra" / "help" / "planktonzilla-dataset-help.yaml").read_text())["template"]
    else:
        text = (CONFIG_DIR.parent / where).read_text()
    return " ".join(text.replace("#", " ").replace("`", "").split())


@pytest.mark.parametrize("where", ["the help page", "the module docstring", "configs/planktonzilla.yaml"])
def test_wherever_a_typed_token_is_offered_the_reader_is_told_where_hydra_saves_it(where):
    # `hf_token=<token>` on the command line ends up, in clear, in the three files Hydra
    # writes into the run's output directory. Whoever reads only one of these must learn it.
    said = _said(where)

    assert "hf_token=" in said
    assert "output directory" in said and "prefer HF_TOKEN" in said


@pytest.mark.parametrize("where", ["the help page", "configs/planktonzilla.yaml"])
def test_backup_only_is_described_by_what_the_importers_do(where):
    # A build under backup_only is not a build without publishers: the `ecotaxa` and `whoi`
    # redefiners ask EcoTaxa and WHOI for metadata after the import, whatever the route.
    said = _said(where)

    assert "no importer sends a request to a publisher" in said
    assert "the ecotaxa and whoi redefiners still ask EcoTaxa and WHOI for metadata after the import" in said
    assert "no request reaches a publisher" not in said and "never ask a publisher" not in said
