"""
(c) Inria
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import pytest
from omegaconf import OmegaConf

import planktonzilla.utils.resolvers  # noqa: F401  -- side-effect: registers the resolvers and removes eval


def test_eval_resolver_removed():
    """Pin that ${eval:...} is no longer a registered OmegaConf resolver.

    The prior implementation registered `eval` as a resolver, which was an
    arbitrary-code-execution vector via configs and CLI overrides. After
    FOCUS-02 the `eval` registration is gone; only the narrow
    `strip_yaml_suffix` resolver remains. Closes CONCERNS.md #7.
    """
    cfg = OmegaConf.create({"x": "${eval:'1+1'}"})
    with pytest.raises(Exception) as exc_info:
        _ = cfg.x
    msg = str(exc_info.value).lower()
    assert "eval" in msg or "resolver" in msg, f"unexpected error message: {exc_info.value}"


def test_strip_yaml_suffix():
    """Pin the narrow strip_yaml_suffix resolver behavior.

    Strips a single trailing ``.yaml`` suffix; pass-through otherwise.
    Replaces the prior ``eval``-based ``[0:-5]`` slicing trick used in
    ``configs/experiment/*.yaml``.
    """
    assert OmegaConf.create({"x": "${strip_yaml_suffix:foo.yaml}"}).x == "foo"
    assert OmegaConf.create({"x": "${strip_yaml_suffix:nosuffix}"}).x == "nosuffix"
    assert OmegaConf.create({"x": "${strip_yaml_suffix:multi.yaml.yaml}"}).x == "multi.yaml"


def test_nonempty_env_reads_a_variable_set_to_nothing_as_unset(monkeypatch):
    """``oc.env`` gives ``""`` for a variable set to nothing; the directories of the paper's presets must not."""
    cfg = OmegaConf.create(
        {
            "here": "/repository/data/",
            "plain": "${nonempty_env:PZ_TEST_DIRECTORY,fallback}",
            "nested": "${nonempty_env:PZ_TEST_COPY,${nonempty_env:PZ_TEST_DIRECTORY,${here}paper}/experiment}",
            "builtin": "${oc.env:PZ_TEST_DIRECTORY,fallback}",
        }
    )
    monkeypatch.delenv("PZ_TEST_DIRECTORY", raising=False)
    monkeypatch.delenv("PZ_TEST_COPY", raising=False)
    assert (cfg.plain, cfg.nested, cfg.builtin) == ("fallback", "/repository/data/paper/experiment", "fallback")

    monkeypatch.setenv("PZ_TEST_DIRECTORY", "")
    monkeypatch.setenv("PZ_TEST_COPY", "")
    assert (cfg.plain, cfg.nested) == ("fallback", "/repository/data/paper/experiment")
    assert cfg.builtin == "", "the built-in resolver is why this one exists"

    monkeypatch.setenv("PZ_TEST_DIRECTORY", "/scratch/paper")
    assert (cfg.plain, cfg.nested) == ("/scratch/paper", "/scratch/paper/experiment")

    monkeypatch.setenv("PZ_TEST_COPY", "/copies/splits")
    assert cfg.nested == "/copies/splits"
