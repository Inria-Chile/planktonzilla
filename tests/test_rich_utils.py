"""
(c) Inria

What the config tree shows of a credential: whether one is set, and nothing of it.

``pz_import_dataset`` and ``pz_train`` run under ``task_wrapper``, whose ``extras`` prints
the RESOLVED configuration with ``print_config_tree`` and writes the same tree to
``<output_dir>/config_tree.log``. The configuration holds
``hf_token: ${oc.env:HF_TOKEN, null}``, so that tree held the token itself, on the
terminal and in a file of the run's output directory: two things a user pastes into an
issue or hands to a colleague.

These tests pin that a value under a key that names a credential (``token``, or a key
ending in ``_token``) is never rendered, at any depth, with or without ``resolve``; that
nothing else changes (a key that merely contains the word, a tree without credentials,
the configuration object itself, a reference that cannot be resolved); and, through the
composed ``import_dataset`` config, that the tree ``extras`` prints for a real command
holds no token.

Every token here is made up, and obviously so. No test reads the ``HF_TOKEN`` of the
environment: the tests about it set or unset it themselves.
"""

import copy
import logging
import re
from pathlib import Path

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import pytest
import rich
import rich.syntax
import rich.tree
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationKeyError

from planktonzilla.utils.hydra import extras
from planktonzilla.utils.rich_utils import print_config_tree

# What stands for a token: never a real credential, and short enough to fit on a line of
# the tree (Rich crops a line that is wider than the console).
MADE_UP_TOKEN = "zq7xv-made-up-token"
# A piece of it that no other text of these trees holds: not even that much may be shown.
A_PIECE_OF_IT = "zq7xv"
# What the tree shows in place of a credential that is set. Written out, not imported:
# the documentation quotes it, so changing it must fail here.
HIDDEN = "<set, not shown>"

_COLOR_CODES = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture(autouse=True)
def a_wide_console(monkeypatch):
    """One console width for the terminal and for the file, wherever the tests run.

    Rich lays the tree out for the width of its console and crops what does not fit. On
    a narrow one a token would be cut short, and a test that looks for the whole token
    would pass with half of it on the screen.
    """
    monkeypatch.setenv("COLUMNS", "200")


def _plain(text):
    """``text`` without colour codes: with ``FORCE_COLOR`` set they sit between a key and its value."""
    return _COLOR_CODES.sub("", text)


def _cfg(tmp_path, **fields):
    """A configuration with the one key ``print_config_tree`` needs to save its tree, and ``fields``."""
    return OmegaConf.create({"paths": {"output_dir": str(tmp_path)}, **fields})


def _printed(cfg, capsys, resolve=True):
    """Print and save the tree as a run does. Returns it as the terminal got it and as ``config_tree.log`` holds it."""
    capsys.readouterr()
    print_config_tree(cfg, resolve=resolve, save_to_file=True)
    terminal = capsys.readouterr().out
    saved = Path(cfg.paths.output_dir, "config_tree.log").read_text()
    return _plain(terminal), _plain(saved)


def _as_it_was(cfg, capsys, resolve=True):
    """The same two texts, from the tree as it was built before credentials were hidden.

    Every group through ``OmegaConf.to_yaml``, every other field through ``str``: what
    ``print_config_tree`` did for every field, and what its output must still equal for
    a field without a credential that is set.
    """
    tree = rich.tree.Tree("CONFIG", style="dim", guide_style="dim")
    for field in sorted(cfg.keys()):
        branch = tree.add(field, style="dim", guide_style="dim")
        value = cfg[field]
        content = OmegaConf.to_yaml(value, resolve=resolve) if isinstance(value, DictConfig) else str(value)
        branch.add(rich.syntax.Syntax(content, "yaml"))

    capsys.readouterr()
    rich.print(tree)
    terminal = capsys.readouterr().out
    path = Path(cfg.paths.output_dir, "as_it_was.log")
    with open(path, "w") as file:
        rich.print(tree, file=file)
    return _plain(terminal), _plain(path.read_text())


# --- A token is not shown -----------------------------------------------------------------


@pytest.mark.parametrize("resolve", [True, False])
def test_a_literal_token_is_in_neither_the_terminal_output_nor_config_tree_log(tmp_path, capsys, resolve):
    cfg = _cfg(tmp_path, dataset_import={"hf_org_name": "project-oceania", "hf_token": MADE_UP_TOKEN})

    for shown in _printed(cfg, capsys, resolve=resolve):
        assert A_PIECE_OF_IT not in shown
        assert f"hf_token: {HIDDEN}" in shown
        assert "hf_org_name: project-oceania" in shown, "the keys beside it are shown as they were"


def test_a_token_read_from_the_environment_is_not_shown_in_the_resolved_tree(tmp_path, capsys, monkeypatch):
    # The key as configs/dataset_import/default.yaml declares it, and the tree as extras() asks for it.
    monkeypatch.setenv("HF_TOKEN", MADE_UP_TOKEN)
    cfg = _cfg(tmp_path, dataset_import={"hf_org_name": "project-oceania", "hf_token": "${oc.env:HF_TOKEN, null}"})
    assert cfg.dataset_import.hf_token == MADE_UP_TOKEN, "the configuration does hold the token"

    for shown in _printed(cfg, capsys, resolve=True):
        assert A_PIECE_OF_IT not in shown
        assert f"hf_token: {HIDDEN}" in shown
        assert "hf_org_name: project-oceania" in shown


def test_a_reference_under_a_credential_key_is_not_shown_unresolved_either(tmp_path, capsys, monkeypatch):
    # Unresolved, a reference is text of the configuration, and it can carry a literal:
    # here the fallback of a variable that is not set. So it is hidden like any value.
    monkeypatch.delenv("PZ_TEST_NO_SUCH_VARIABLE", raising=False)
    reference = "${oc.env:PZ_TEST_NO_SUCH_VARIABLE, " + MADE_UP_TOKEN + "}"
    cfg = _cfg(tmp_path, hf_token=reference, dataset_import={"hf_token": reference, "mirrors": [{"token": reference}]})

    for shown in _printed(cfg, capsys, resolve=False):
        assert A_PIECE_OF_IT not in shown
        assert "PZ_TEST_NO_SUCH_VARIABLE" not in shown
        assert f"hf_token: {HIDDEN}" in shown and f"token: {HIDDEN}" in shown


# One made-up token at every place a configuration can hold one.
A_TOKEN_AT_EVERY_DEPTH = {
    "a key of a group": {"dataset_import": {"hf_token": MADE_UP_TOKEN}},
    "a key of a group inside a group": {"model": {"hub": {"repo": "a/b", "hub_token": MADE_UP_TOKEN}}},
    "a key inside a list of mappings": {"dataset_import": {"mirrors": [{"repo": "a/b", "token": MADE_UP_TOKEN}]}},
    "a key inside a list inside a list": {"dataset_import": {"mirrors": [[{"token": MADE_UP_TOKEN}]]}},
    "a top-level field": {"hf_token": MADE_UP_TOKEN},
    "a key inside a top-level list of mappings": {"mirrors": [{"repo": "a/b", "token": MADE_UP_TOKEN}]},
    "a group under a credential key": {"hub": {"token": {"value": MADE_UP_TOKEN, "scope": "write"}}},
    "a top-level group under a credential key": {"token": {"value": MADE_UP_TOKEN, "scope": "write"}},
    # Resolved, the reference is replaced by the group it points to, token included.
    "a group reached through a reference": {"hub": {"token": MADE_UP_TOKEN}, "dataset_import": {"hub": "${hub}"}},
}


@pytest.mark.parametrize("resolve", [True, False])
@pytest.mark.parametrize("place", A_TOKEN_AT_EVERY_DEPTH)
def test_a_token_is_hidden_at_every_depth(tmp_path, capsys, place, resolve):
    cfg = _cfg(tmp_path, **A_TOKEN_AT_EVERY_DEPTH[place])

    for shown in _printed(cfg, capsys, resolve=resolve):
        assert A_PIECE_OF_IT not in shown
        assert HIDDEN in shown


@pytest.mark.parametrize("key", ["token", "hf_token", "hub_token", "HF_TOKEN", "Token", "wandb_Token"])
def test_a_key_names_a_credential_whatever_its_case(tmp_path, capsys, key):
    cfg = _cfg(tmp_path, tracking={key: MADE_UP_TOKEN}, **{key: MADE_UP_TOKEN})

    for shown in _printed(cfg, capsys):
        assert A_PIECE_OF_IT not in shown
        assert f"{key}: {HIDDEN}" in shown, "under a group"
        assert f"── {key}\n" in shown and f"└── {HIDDEN}" in shown, "and as a field of its own"


def test_what_stands_for_a_token_tells_nothing_of_the_token(tmp_path, capsys):
    # Not its length, not how it starts, not even that it is empty: one text for every value that is not null.
    values = ["", "x", MADE_UP_TOKEN, MADE_UP_TOKEN * 3, 12345]
    trees = [_printed(_cfg(tmp_path, hf_token=value, dataset_import={"hf_token": value}), capsys) for value in values]

    assert all(tree == trees[0] for tree in trees)
    assert f"hf_token: {HIDDEN}" in trees[0][0] and f"hf_token: {HIDDEN}" in trees[0][1]


# --- A token that is not set is still reported as such --------------------------------------


@pytest.mark.parametrize("resolve", [True, False])
def test_a_token_that_is_null_reads_null(tmp_path, capsys, resolve):
    cfg = _cfg(tmp_path, hf_token=None, dataset_import={"hf_org_name": "project-oceania", "hf_token": None})

    for shown in _printed(cfg, capsys, resolve=resolve):
        assert HIDDEN not in shown
        assert "hf_token: null" in shown
        assert "── hf_token\n" in shown and "└── None" in shown, "a top-level null reads None, as every top-level null does"

    assert _printed(cfg, capsys, resolve=resolve) == _as_it_was(cfg, capsys, resolve=resolve)


def test_a_token_the_environment_does_not_set_reads_null_in_the_resolved_tree(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = _cfg(tmp_path, dataset_import={"hf_token": "${oc.env:HF_TOKEN, null}"})

    for shown in _printed(cfg, capsys, resolve=True):
        assert "hf_token: null" in shown
        assert HIDDEN not in shown


# --- Nothing else changes ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, value, in_yaml",
    [
        ("include_tokens_per_second", True, "true"),
        ("tokenizer", "bert-base-uncased", "bert-base-uncased"),
        ("max_new_tokens", 128, "128"),
        ("tokens", "per-second", "per-second"),
        ("token_type", "bearer", "bearer"),
    ],
)
def test_a_key_that_merely_contains_the_word_is_an_ordinary_setting(tmp_path, capsys, key, value, in_yaml):
    cfg = _cfg(tmp_path, training_arguments={key: value, "inner": [{key: value}]}, **{key: value})

    printed = _printed(cfg, capsys)

    for shown in printed:
        assert HIDDEN not in shown
        assert f"{key}: {in_yaml}" in shown and f"- {key}: {in_yaml}" in shown
        assert f"── {key}\n" in shown and f"└── {value}" in shown
    assert printed == _as_it_was(cfg, capsys)


# A tree without a credential, with the values a YAML dump treats in a way of its own.
NO_CREDENTIAL = {
    "task_name": "import_dataset",
    "tags": ["dev", "${task_name}"],
    "seed": None,
    "dataset_import": {
        "_target_": "planktonzilla.dataset_import.SomeImporter",
        "data_dir": "${paths.output_dir}/data",
        "download_uris": ["https://example.invalid/a.zip", "https://example.invalid/b.zip"],
        "num_proc": None,
        "max_download_retries": 5,
        "looks_like_a_number": "12",
        "looks_like_a_bool": "on",
        "several_lines": "first\nsecond",
        "accented": "«Tara Pacific» è",
        "mirrors": [{"repo": "a/b", "tokenizer": "none"}, {"repo": "c/d", "max_new_tokens": 3}],
        "empty_group": {},
        "empty_list": [],
    },
}


@pytest.mark.parametrize("resolve", [True, False])
def test_a_tree_without_a_credential_is_printed_and_saved_exactly_as_before(tmp_path, capsys, resolve):
    cfg = _cfg(tmp_path, **NO_CREDENTIAL)

    assert _printed(cfg, capsys, resolve=resolve) == _as_it_was(cfg, capsys, resolve=resolve)


@pytest.mark.parametrize("resolve", [True, False])
def test_beside_a_hidden_token_everything_is_rendered_exactly_as_before(tmp_path, capsys, monkeypatch, resolve):
    # The only difference a credential makes is its own value: the tree is the one the
    # old code printed for the same configuration with the placeholder written in it.
    # "odd" resolves to a text that holds "${" and is not a reference, which the tree has
    # always printed as it is: the hidden token beside it must not make that an error.
    monkeypatch.setenv("PZ_TEST_ODD_VALUE", "not a reference: ${x")
    fields = copy.deepcopy(NO_CREDENTIAL)
    fields["dataset_import"]["odd"] = "${oc.env:PZ_TEST_ODD_VALUE}"

    def with_token(value):
        group = {**fields["dataset_import"], "hf_token": value, "mirrors": [{"repo": "a/b", "token": value}]}
        return _cfg(tmp_path, **{**fields, "dataset_import": group, "sources": [{"name": "a", "token": value}]})

    printed = _printed(with_token(MADE_UP_TOKEN), capsys, resolve=resolve)

    assert printed == _as_it_was(with_token(HIDDEN), capsys, resolve=resolve)
    assert A_PIECE_OF_IT not in printed[0] and A_PIECE_OF_IT not in printed[1]


@pytest.mark.parametrize("resolve", [True, False])
def test_the_configuration_itself_is_left_as_it_was(tmp_path, capsys, monkeypatch, resolve):
    # The run goes on with this object: the importer is built from it after the tree is printed.
    monkeypatch.setenv("HF_TOKEN", MADE_UP_TOKEN)
    cfg = _cfg(
        tmp_path,
        hf_token=MADE_UP_TOKEN,
        dataset_import={"hf_token": "${oc.env:HF_TOKEN, null}", "mirrors": [{"repo": "a/b", "token": MADE_UP_TOKEN}]},
        sources=[{"name": "a", "token": MADE_UP_TOKEN}],
    )
    OmegaConf.set_struct(cfg, True)
    before = copy.deepcopy(cfg)

    _printed(cfg, capsys, resolve=resolve)

    assert cfg == before
    assert OmegaConf.to_container(cfg, resolve=False) == OmegaConf.to_container(before, resolve=False)
    assert OmegaConf.is_interpolation(cfg.dataset_import, "hf_token"), "still the reference, not its value"
    assert OmegaConf.is_struct(cfg)
    assert cfg.hf_token == cfg.dataset_import.hf_token == cfg.dataset_import.mirrors[0].token == MADE_UP_TOKEN
    assert cfg.sources[0].token == MADE_UP_TOKEN


@pytest.mark.parametrize("unresolvable", ["data_dir", "hf_token"])
def test_a_reference_that_cannot_be_resolved_fails_as_it_did(tmp_path, capsys, unresolvable):
    group = {"data_dir": "/data", "hf_token": MADE_UP_TOKEN, unresolvable: "${paths.no_such_key}"}
    cfg = _cfg(tmp_path, dataset_import=group)

    with pytest.raises(InterpolationKeyError) as now:
        print_config_tree(cfg, resolve=True)
    with pytest.raises(InterpolationKeyError) as before:
        OmegaConf.to_yaml(cfg.dataset_import, resolve=True)

    assert str(now.value) == str(before.value)
    assert A_PIECE_OF_IT not in str(now.value)
    assert A_PIECE_OF_IT not in capsys.readouterr().out, "nothing of the tree was printed before the error"


def test_a_reference_that_cannot_be_resolved_is_still_printed_as_written_without_resolve(tmp_path, capsys):
    cfg = _cfg(tmp_path, dataset_import={"data_dir": "${paths.no_such_key}", "hf_token": MADE_UP_TOKEN})

    for shown in _printed(cfg, capsys, resolve=False):
        assert "data_dir: ${paths.no_such_key}" in shown
        assert A_PIECE_OF_IT not in shown


# --- The tree a real command prints -------------------------------------------------------------


def _import_dataset_cfg(tmp_path, *overrides):
    """The configuration of ``pz_import_dataset``, composed over ``configs/`` as the command composes it.

    ``paths.output_dir`` and ``paths.work_dir`` are given because they are references to
    the running Hydra job, which a composed configuration does not have.
    ``extras.ignore_warnings=false`` keeps ``extras`` from silencing the warnings of the
    rest of the test session.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    GlobalHydra.instance().clear()
    initialize(config_path="../configs", version_base="1.3", job_name="test_rich_utils")
    return compose(
        config_name="import_dataset",
        overrides=[
            "dataset_import=lensless",
            f"paths.data_dir={tmp_path / 'data'}",
            f"paths.output_dir={run_dir}",
            f"paths.work_dir={tmp_path}",
            "extras.ignore_warnings=false",
            *overrides,
        ],
    )


def test_what_extras_prints_and_saves_for_pz_import_dataset_holds_no_token(tmp_path, capsys, caplog, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", MADE_UP_TOKEN)
    cfg = _import_dataset_cfg(tmp_path)
    assert cfg.extras.print_config is True, "the command prints its configuration by default"
    assert cfg.dataset_import.hf_token == MADE_UP_TOKEN, "and that configuration holds the token of the environment"
    capsys.readouterr()

    with caplog.at_level(logging.DEBUG):
        extras(cfg)

    terminal = _plain(capsys.readouterr().out)
    run_dir = Path(cfg.paths.output_dir)
    saved = {path.name: _plain(path.read_text()) for path in run_dir.iterdir()}
    assert {"config_tree.log", "tags.log"} <= set(saved)
    for where, text in {"the terminal": terminal, "the log": caplog.text, **saved}.items():
        assert A_PIECE_OF_IT not in text, f"the token is in {where}"
    for shown in (terminal, saved["config_tree.log"]):
        assert f"hf_token: {HIDDEN}" in shown
        assert "hf_org_name: project-oceania" in shown, "the rest of the importer's configuration is there"
    # The run goes on with the configuration it was given, token included.
    assert cfg.dataset_import.hf_token == MADE_UP_TOKEN


def test_what_extras_prints_for_pz_import_dataset_says_when_no_token_is_set(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = _import_dataset_cfg(tmp_path)
    capsys.readouterr()

    extras(cfg)

    terminal = _plain(capsys.readouterr().out)
    for shown in (terminal, _plain(Path(cfg.paths.output_dir, "config_tree.log").read_text())):
        assert "hf_token: null" in shown
        assert HIDDEN not in shown


def test_without_its_token_key_the_import_dataset_tree_is_printed_exactly_as_before(tmp_path, capsys, monkeypatch):
    # The whole configuration of a real command, less its one credential: byte for byte the tree of before.
    monkeypatch.setenv("HF_TOKEN", MADE_UP_TOKEN)
    cfg = _import_dataset_cfg(tmp_path, "~dataset_import.hf_token")
    assert "hf_token" not in cfg.dataset_import

    assert _printed(cfg, capsys, resolve=True) == _as_it_was(cfg, capsys, resolve=True)
