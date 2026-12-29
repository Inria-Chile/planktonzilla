"""
(c) Inria

Network-free tests for the build of the paper's dataset (paper, Section 2.1):
``pz_planktonzilla --config-name planktonzilla_paper``.

``configs/planktonzilla_paper.yaml`` is the default build with two keys set: the fifteen
sources of the published dataset instead of the whole registry, and the taxonomy table that
dataset was built with instead of the curated one. The first half checks that it is exactly
that, and that its dry run plans the build without importing, downloading or writing
anything.

The second half is about knowing afterwards which table a dataset was built with. The two
tables have the same columns, and on 2026-12-27 gave 364 of the 1,482 published classes
another taxonomy, so a build names its table by sha256 in the plan it logs, and writes it in
the ``DatasetInfo`` of the dataset it saves, with the rows the table was applied to.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import hydra
import pytest
from datasets import Dataset, load_from_disk
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from planktonzilla.paper import constants as paper
from planktonzilla.paper import metadata as paper_metadata
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk

from .test_paper_taxonomy_table import PAPER_TABLE, PAPER_TABLE_SHA256

# The sources of the published dataset, in the order of the registry: the order a build
# concatenates them in.
PUBLISHED_SOURCES = [
    "isiisnet",
    "whoi",
    "flowcamnet",
    "lensless",
    "medplanktonset",
    "uvp6net",
    "zoocamnet",
    "zooscan",
    "planktonset1.0",
    "syke_ifcb_2022",
    "planktoscope",
    "global_uvp5",
    "zoolake",
    "jedioceans",
    "sykezooscan2024",
]

PAPER_STAMP = f"Taxonomy table: planktonzilla_taxonomy_paper.csv (sha256 {PAPER_TABLE_SHA256})"


def _compose(config_name, overrides=()):
    """Compose a build config as the command does, and leave Hydra initialised for the importers a run composes."""
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_planktonzilla_paper_preset")
    return hydra.compose(config_name=config_name, overrides=list(overrides))


# --------------------------------------------------------------------------- the preset
def test_the_preset_selects_the_fifteen_published_sources_in_registry_order():
    """One source more or less and the build is not the dataset of Table 1: 17,404,047 images in fifteen sources."""
    cfg = _compose("planktonzilla_paper")

    selected = [entry["name"] for entry in mk.select_sources(cfg)]

    assert selected == PUBLISHED_SOURCES
    assert selected == [entry["name"] for entry in cfg.datasets if entry["name"] in PUBLISHED_SOURCES]
    assert set(selected) == set(paper.SOURCE_KEYS) == set(paper_metadata.bundled_class_counts()["dataset"])
    assert len(selected) < len(cfg.datasets), (
        "the registry holds sources that joined after the paper: the preset is a selection"
    )


def test_the_preset_builds_with_the_table_the_published_dataset_was_built_with():
    """With the curated table the same images get another taxonomy, and nothing in the build would say so."""
    cfg = _compose("planktonzilla_paper")

    assert Path(mk.resolve_taxonomy_csv(cfg)) == PAPER_TABLE
    assert mk.taxonomy_table_sha256(mk.resolve_taxonomy_csv(cfg)) == PAPER_TABLE_SHA256


def test_the_preset_is_the_default_build_but_for_its_sources_and_its_taxonomy_table():
    """A preset that also changed where a build pushes, or what it cleans, would do so unseen under a name that says "paper"."""
    preset = OmegaConf.to_container(_compose("planktonzilla_paper"), resolve=False)
    default = OmegaConf.to_container(_compose("planktonzilla"), resolve=False)

    assert {key for key in preset.keys() | default.keys() if preset.get(key) != default.get(key)} == {
        "sources",
        "taxonomy_csv_path",
    }
    assert (default["sources"], default["taxonomy_csv_path"]) == ("all", None)
    assert preset["push_to_hub"] is False


def test_a_dry_run_of_the_preset_plans_the_fifteen_sources_and_imports_downloads_and_writes_nothing(
    tmp_path, monkeypatch, caplog
):
    """The first command of the guide: it has to say what would be built and with which table, and cost nothing."""
    caplog.set_level(logging.INFO)
    data_dir, output_dir = tmp_path / "data", tmp_path / "out" / "planktonzilla"
    cfg = _compose("planktonzilla_paper", ["dry_run=true", f"data_dir={data_dir}", f"output_dir={output_dir}"])
    monkeypatch.setattr(mk, "import_and_redefine_source", lambda *args, **kwargs: pytest.fail("a dry run must not import"))
    monkeypatch.setattr(mk, "atomic_replace", lambda *args, **kwargs: pytest.fail("a dry run must not save"))

    mk.main(cfg)

    assert f"Rebuilding    : 15/{len(cfg.datasets)} sources ({', '.join(PUBLISHED_SOURCES)})" in caplog.text
    assert f"Taxonomy table: {PAPER_TABLE} (sha256 {PAPER_TABLE_SHA256})" in caplog.text
    assert "1485 (dataset, label) rows, all 18 columns present" in caplog.text
    assert "all 15 rebuilt source(s) appear in the CSV" in caplog.text
    assert "0 blocking failure(s)" in caplog.text
    assert "DRY RUN complete; nothing was modified." in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_a_build_whose_taxonomy_table_is_missing_says_so_in_its_plan_and_stops_before_any_import(tmp_path, caplog):
    """A table that cannot be read has no sha256: the plan must say that and still be printed, the pre-flight refuses."""
    caplog.set_level(logging.INFO)
    missing = tmp_path / "no_such_table.csv"
    cfg = _compose("planktonzilla_paper", ["dry_run=true", f"data_dir={tmp_path}", f"taxonomy_csv_path={missing}"])

    with pytest.raises(RuntimeError, match="taxonomy-csv: missing"):
        mk.main(cfg)

    assert f"Taxonomy table: {missing} (cannot be read)" in caplog.text


# --------------------------------------------------------------------------- which table a build used
def _built(description=""):
    """A dataset as a build has it before it is saved, with what earlier builds wrote in its description."""
    dataset = Dataset.from_dict({"original_label": ["Copepoda", "detritus"]})
    dataset.info.description = description
    return dataset


def test_a_build_from_scratch_records_its_table_for_every_row_in_place_of_what_earlier_builds_recorded():
    """Every row was labelled by this table: a line left from an earlier build would name a table no row has."""
    earlier = "Composite of plankton imaging datasets.\n\nTaxonomy table: old.csv (sha256 0000), applied to every row."

    stamped = mk.stamp_taxonomy_table(
        _built(earlier), "new.csv (sha256 1111)", rebuilt=["whoi"], carried=False, sync_unmatched=None
    )

    assert stamped.info.description == (
        "Composite of plankton imaging datasets.\n\nTaxonomy table: new.csv (sha256 1111), applied to every row."
    )
    assert stamped["original_label"] == ["Copepoda", "detritus"]


def test_a_build_that_re_syncs_the_carried_rows_records_its_table_for_them_too_with_the_policy_it_used():
    """The carried rows were rewritten from this table: the record must say so, and how the unmatched ones were treated."""
    earlier = "Taxonomy table: old.csv (sha256 0000), applied to every row."

    stamped = mk.stamp_taxonomy_table(
        _built(earlier), "new.csv (sha256 1111)", rebuilt=["whoi", "zooscan"], carried=True, sync_unmatched="keep"
    )

    assert stamped.info.description == (
        "Taxonomy table: new.csv (sha256 1111), applied to the rebuilt sources (whoi, zooscan) and the rows carried "
        "over from the base, re-synced with sync_unmatched=keep."
    )


def test_a_build_that_only_re_syncs_a_base_records_its_table_for_the_carried_rows():
    """`sources=[]` on a base re-labels every row and rebuilds none: there is still a table to name."""
    stamped = mk.stamp_taxonomy_table(_built(), "new.csv (sha256 1111)", rebuilt=[], carried=True, sync_unmatched="null")

    assert stamped.info.description == (
        "Taxonomy table: new.csv (sha256 1111), applied to the rows carried over from the base, "
        "re-synced with sync_unmatched=null."
    )


def test_a_build_that_leaves_the_carried_rows_as_they_were_adds_its_table_to_those_already_recorded():
    """The carried rows keep the taxonomy of an earlier table: erasing its line would credit them to the new one."""
    earlier = "Taxonomy table: old.csv (sha256 0000), applied to every row."
    added = (
        "Taxonomy table: new.csv (sha256 1111), applied to the rebuilt sources (whoi) only: "
        "the rows carried over from the base keep the taxonomy they had."
    )

    once = mk.stamp_taxonomy_table(
        _built(earlier), "new.csv (sha256 1111)", rebuilt=["whoi"], carried=True, sync_unmatched=None
    )
    twice = mk.stamp_taxonomy_table(
        _built(once.info.description), "new.csv (sha256 1111)", rebuilt=["whoi"], carried=True, sync_unmatched=None
    )

    assert once.info.description == f"{earlier}\n{added}"
    assert twice.info.description == once.info.description, "the same build run again must not repeat its line"


def test_a_build_that_applied_no_table_to_any_row_leaves_the_record_as_it_was():
    """Dropping a source from a base without re-syncing reads no table: naming one would be a false record."""
    earlier = "Taxonomy table: old.csv (sha256 0000), applied to every row."

    stamped = mk.stamp_taxonomy_table(_built(earlier), "new.csv (sha256 1111)", rebuilt=[], carried=True, sync_unmatched=None)

    assert stamped.info.description == earlier


def test_the_dataset_a_build_saves_names_the_table_it_was_built_with(tmp_path, monkeypatch):
    """The record has to be in the saved artifact, where someone holding only the dataset can read it."""
    output_dir = tmp_path / "out" / "planktonzilla"
    cfg = _compose(
        "planktonzilla_paper", ["sources=[isiisnet,lensless]", f"data_dir={tmp_path / 'data'}", f"output_dir={output_dir}"]
    )
    monkeypatch.setattr(
        gp.hydra.utils,
        "instantiate",
        lambda *args, **kwargs: MagicMock(ensure_sidecars=lambda: {}, fetch_report=gp.FetchReport()),
    )
    monkeypatch.setattr(
        mk, "import_and_redefine_source", lambda entry, **kwargs: Dataset.from_dict({"dataset": [entry["name"]]})
    )
    monkeypatch.setattr(mk, "assert_consolidated_schema", lambda ds, **kwargs: None)
    monkeypatch.setattr(mk, "log_lookup_coverage", lambda *args, **kwargs: None)
    monkeypatch.setattr(mk, "clean_corrupt_examples_optimized", lambda ds, **kwargs: ds)

    mk.main(cfg)

    saved = load_from_disk(str(output_dir))
    assert saved["dataset"] == ["isiisnet", "lensless"]
    assert saved.info.description == f"{PAPER_STAMP}, applied to every row."
    assert json.loads((output_dir / "dataset_info.json").read_text(encoding="utf-8"))["description"] == saved.info.description
