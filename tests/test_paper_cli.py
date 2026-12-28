"""
(c) Inria

Tests of ``pz_paper`` (``planktonzilla.paper.cli``): every command runs, reads and writes where
the others expect it, and says what went wrong. A miniature of the published dataset stands in
for the 17.4 M images; nothing is downloaded and no model is loaded.
"""

import inspect
import io
import json
import logging
import re
import shlex
import shutil
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from planktonzilla.paper import cli
from planktonzilla.paper.constants import (
    CLASSIFIER_MODEL_KEYS,
    CLIP_MODEL_KEYS,
    DATASET_REPO_ID,
    DATASET_REVISION,
    MODELS,
    RANK_NAMES,
    RANKS,
)
from planktonzilla.paper.evaluation import CLASS_NAMES_ENV

REPOSITORY = Path(__file__).resolve().parents[1]

CHAETOCEROS = ("chromista", "heterokontophyta", "bacillariophyceae", "chaetocerotanae", "chaetocerotaceae", "chaetoceros")
LINEAGES = [
    (*CHAETOCEROS, "danicus"),
    (*CHAETOCEROS, "socialis"),
    ("chromista", "heterokontophyta", "bacillariophyceae", "rhizosoleniales", None, None, None),
    ("chromista", "myzozoa", "dinophyceae", None, None, None, None),
    ("animalia", "arthropoda", "copepoda", None, None, None, None),
]
HELD_OUT_ONLY = ("animalia", "cnidaria", "hydrozoa", None, None, None, None)
PER_CLASS = 10  # images of each class in each in-domain source: 6 for training, 2 for validation, 2 for test


def png(value: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8), value % 256, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def miniature(directory: Path, shards: int = 3) -> Path:
    """A stand-in for the published dataset: its layout and columns, 136 images in three sources."""
    rows = []
    for source in ("zooscan", "whoi"):
        for lineage in LINEAGES:
            rows.extend((source, lineage, True) for _ in range(PER_CLASS))
        rows.extend((source, (None,) * 7, False) for _ in range(6))  # detritus
    for lineage in (LINEAGES[0], LINEAGES[4], HELD_OUT_ONLY):
        rows.extend(("planktoscope", lineage, True) for _ in range(8))
    order = np.random.default_rng(0).permutation(len(rows))
    rows = [rows[position] for position in order]

    data = directory / "data"
    data.mkdir(parents=True)
    for shard, part in enumerate(np.array_split(np.arange(len(rows)), shards)):
        chunk = [rows[position] for position in part]
        label = [" ".join(value for value in lineage if value) or "detritus" for _, lineage, _ in chunk]
        columns = {
            "image": pa.array(
                [{"bytes": png(int(position)), "path": None} for position in part],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "dataset": pa.array([source for source, _, _ in chunk]),
            "original_label": pa.array(label),
            **{
                rank: pa.array([lineage[index] for _, lineage, _ in chunk], type=pa.string())
                for index, rank in enumerate(RANKS)
            },
            "proposed_label": pa.array([name.split()[-1] for name in label]),
            "plankton": pa.array([plankton for _, _, plankton in chunk]),
            "root_class": pa.array(["living" if plankton else "non_living" for _, _, plankton in chunk]),
            "qualifier": pa.array([None] * len(chunk), type=pa.string()),
            "Latitude": pa.array(
                [
                    float(position % 120) - 60 if source != "planktoscope" else float("nan")
                    for position, (source, _, _) in zip(part, chunk, strict=True)
                ]
            ),
            "Longitude": pa.array(
                [
                    float(position % 300) - 150 if source != "planktoscope" else float("nan")
                    for position, (source, _, _) in zip(part, chunk, strict=True)
                ]
            ),
            "license": pa.array(["cc-by-4.0"] * len(chunk)),
        }
        pq.write_table(pa.table(columns), data / f"train-{shard:05d}-of-{shards:05d}.parquet")
    return directory


def run(root: Path, *arguments: str) -> int:
    return cli.main(["--root", str(root), *arguments])


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An empty root, and no trace of the user's own settings."""
    monkeypatch.delenv(cli.ROOT_ENV, raising=False)
    monkeypatch.delenv(cli.DATA_ENV, raising=False)
    monkeypatch.delenv(CLASS_NAMES_ENV, raising=False)
    return tmp_path / "paper"


@pytest.fixture
def chained(root, tmp_path):
    """A root on which ``metadata``, ``splits`` and ``materialize`` have run for the miniature."""
    source = miniature(tmp_path / "published")
    assert run(root, "metadata", "--source", str(source)) == 0
    assert run(root, "splits", "--held-out", "planktoscope", "--offline") == 0
    assert run(root, "materialize") == 0
    return root


# ----------------------------------------------------------------------------------------
# The command itself
# ----------------------------------------------------------------------------------------

COMMANDS = [
    "metadata",
    "stats",
    "diversity",
    "figure1",
    "figure3",
    "splits",
    "materialize",
    "export-clip",
    "embed",
    "score",
    "evaluate",
    "tables",
    "score-arrays",
    "cached",
    "figure4",
    "models",
]


def subcommands(parser) -> dict:
    (action,) = [action for action in parser._actions if hasattr(action, "choices") and action.dest == "command"]
    return action.choices


def test_the_console_script_is_registered():
    scripts = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["pz_paper"] == "planktonzilla.paper.cli:main"


def test_every_command_is_there_and_documented(capsys):
    parser = cli.build_parser()
    assert list(subcommands(parser)) == COMMANDS
    for name, sub in subcommands(parser).items():
        assert sub.description, name
        with pytest.raises(SystemExit) as stopped:
            cli.main([name, "--help"])
        assert stopped.value.code == 0
    listed = capsys.readouterr().out
    assert "usage: pz_paper models" in listed
    # The module's own summary names the same commands, in the same order.
    documented = [line.split()[1] for line in cli.__doc__.splitlines() if line.startswith("    pz_paper ")]
    assert documented == COMMANDS


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main([])
    assert stopped.value.code == 2
    assert "command" in capsys.readouterr().err


def test_models_lists_the_models_of_the_tables(root, capsys):
    assert run(root, "models") == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[0] for line in lines] == [model.key for model in MODELS]
    assert sum("hf-hub:" in line for line in lines) == len(CLIP_MODEL_KEYS)
    assert sum("checkpoint not published" in line for line in lines) == len(CLASSIFIER_MODEL_KEYS)
    assert not root.exists()  # listing writes nothing


@pytest.fixture
def http_loggers():
    """The loggers of the Hub's HTTP clients as a new process has them, and as they were once the test is over."""
    loggers = [logging.getLogger(name) for name in cli.HTTP_CLIENT_LOGGERS]
    before = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.NOTSET)
    yield loggers
    for logger, level in zip(loggers, before, strict=True):
        logger.setLevel(level)


def test_the_requests_of_the_hub_clients_are_not_logged_one_by_one(root, http_loggers, monkeypatch):
    """A range of a shard is two lines of the HTTP client at the level the commands log at: they are left out."""
    assert [logger.name for logger in http_loggers] == ["httpx", "httpx2"]
    monkeypatch.setattr(logging.root, "level", logging.INFO)  # what the command sets in a process of its own
    assert all(logger.isEnabledFor(logging.INFO) for logger in http_loggers)

    assert run(root, "models") == 0

    assert not any(logger.isEnabledFor(logging.INFO) for logger in http_loggers)
    assert all(logger.isEnabledFor(logging.WARNING) for logger in http_loggers)  # a refusal or a retry is still said
    assert logging.getLogger("planktonzilla.paper.experiment_data").isEnabledFor(logging.INFO)


def test_a_level_the_application_gave_the_hub_clients_is_kept(root, http_loggers):
    http_loggers[0].setLevel(logging.DEBUG)

    assert run(root, "models") == 0

    assert http_loggers[0].level == logging.DEBUG
    assert http_loggers[1].level == logging.WARNING


# ----------------------------------------------------------------------------------------
# Where things are read and written
# ----------------------------------------------------------------------------------------


def test_the_root_comes_from_the_option_the_environment_or_the_repository(tmp_path, monkeypatch):
    monkeypatch.delenv(cli.ROOT_ENV, raising=False)
    assert cli.Layout().root == Path(cli.__file__).resolve().parents[2] / "data" / "paper"
    monkeypatch.setenv(cli.ROOT_ENV, str(tmp_path / "from_env"))
    assert cli.Layout().root == tmp_path / "from_env"
    assert cli.Layout(tmp_path / "given").root == tmp_path / "given"


def test_the_root_of_an_installed_copy_is_under_the_working_directory(tmp_path, monkeypatch):
    """A wheel in <project>/.venv has the pyproject.toml of that project above it, and took its directory for the root."""
    monkeypatch.delenv(cli.ROOT_ENV, raising=False)
    project = tmp_path / "project"
    installed = project / ".venv" / "lib" / "python3.13" / "site-packages" / "planktonzilla" / "paper" / "cli.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("", encoding="utf-8")
    (project / "pyproject.toml").write_text("[project]\nname = 'another'\n", encoding="utf-8")
    monkeypatch.setattr(cli, "__file__", str(installed))
    assert cli.default_root() == Path("data") / "paper"
    # Nothing above it that marks a project: the working directory as well.
    (project / "pyproject.toml").unlink()
    assert cli.default_root() == Path("data") / "paper"
    # A checkout, whose package is directly under what marks it, keeps its own directory.
    checkout = tmp_path / "checkout"
    module = checkout / "planktonzilla" / "paper" / "cli.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    (checkout / "pyproject.toml").write_text("[project]\nname = 'planktonzilla'\n", encoding="utf-8")
    monkeypatch.setattr(cli, "__file__", str(module))
    assert cli.default_root() == checkout.resolve() / "data" / "paper"
    (tmp_path / "link").symlink_to(checkout)  # and is the same checkout when it is reached through a link
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "link" / "planktonzilla" / "paper" / "cli.py"))
    assert cli.default_root() == checkout.resolve() / "data" / "paper"


def test_the_layout_under_the_root(tmp_path, monkeypatch):
    monkeypatch.delenv(cli.DATA_ENV, raising=False)
    layout = cli.Layout(tmp_path)
    assert layout.metadata() == tmp_path / "metadata" / f"{DATASET_REPO_ID.replace('/', '__')}@{DATASET_REVISION[:12]}"
    assert layout.metadata("some/dir", None) == tmp_path / "metadata" / "some__dir"
    assert [path.name for path in (layout.statistics, layout.diversity, layout.figures, layout.splits, layout.clip)] == [
        "statistics",
        "diversity",
        "figures",
        "splits",
        "clip",
    ]
    assert (layout.experiment, layout.evaluation, layout.cached) == (
        tmp_path / "experiment",
        tmp_path / "evaluation",
        tmp_path / "evaluation_cached",
    )
    # The training configuration reads the same variable (configs/dataset/planktonzilla_paper.yaml).
    monkeypatch.setenv(cli.DATA_ENV, str(tmp_path / "elsewhere"))
    assert layout.experiment == tmp_path / "elsewhere"
    assert "PZ_PAPER_DATA" in (REPOSITORY / "configs" / "dataset" / "planktonzilla_paper.yaml").read_text(encoding="utf-8")


def fake_copy(directory: Path) -> None:
    directory.mkdir(parents=True)
    (directory / "source.json").write_text(
        json.dumps({"source": "x", "revision": None, "num_rows": 0, "shards": []}), encoding="utf-8"
    )


def test_the_metadata_copy_a_command_uses(tmp_path):
    layout = cli.Layout(tmp_path)
    pinned = layout.metadata()
    assert layout.find_metadata() == pinned  # nothing yet: where the pinned revision would be fetched
    fake_copy(tmp_path / "metadata" / "local__copy")
    assert layout.find_metadata() == tmp_path / "metadata" / "local__copy"  # the only copy, whatever it is a copy of
    fake_copy(tmp_path / "metadata" / "another")
    with pytest.raises(SystemExit, match="Several metadata copies"):
        layout.find_metadata()
    fake_copy(pinned)
    assert layout.find_metadata() == pinned  # among several, the pinned revision


# ----------------------------------------------------------------------------------------
# The dataset: statistics and figures
# ----------------------------------------------------------------------------------------


def left_out(caplog) -> list[str]:
    """What `pz_paper stats` logged of the results it could not compute."""
    return [record.getMessage() for record in caplog.records if "left out" in record.getMessage()]


def test_stats_from_the_shipped_class_counts(root, capsys, caplog):
    """Without a metadata copy the statistics come from the table shipped with the package: nothing is fetched."""
    with caplog.at_level(logging.INFO):
        assert run(root, "stats") == 0
    assert left_out(caplog) == [
        "Table 4 and the availability of the geo-environmental variables are read from a copy of the metadata "
        "(`pz_paper metadata`): left out."
    ]
    printed = capsys.readouterr().out
    report = root / "statistics" / "dataset_statistics.md"
    assert report.read_text(encoding="utf-8") in printed
    assert "17,404,047" in printed
    assert {path.name for path in (root / "statistics").iterdir()} >= {
        "dataset_statistics.md",
        "table1_sources.csv",
        "taxa_per_rank.csv",
    }
    assert not (root / "metadata").exists()


def test_diversity_and_the_tree_from_the_shipped_class_counts(root, tmp_path):
    pytest.importorskip("matplotlib")
    assert run(root, "diversity") == 0
    assert {"diversity_long.csv", "shannon_diversity.csv", "shannon_evenness.csv"} <= {
        path.name for path in (root / "diversity").iterdir()
    }
    assert (root / "figures" / "figure2.png").stat().st_size > 0
    assert run(root, "diversity", "--no-figure", "--out", str(tmp_path / "tables")) == 0
    assert (tmp_path / "tables" / "diversity_long.csv").exists()
    assert not (tmp_path / "tables" / "figure2.png").exists()
    assert run(root, "figure3", "--out", str(tmp_path / "tree.png")) == 0
    assert (tmp_path / "tree.png").stat().st_size > 0


def test_a_missing_metadata_copy_is_not_fetched_offline(root):
    """One line, as every refusal of a command: the last of a traceback of twenty before."""
    missing = r"^No metadata copy in .*, and fetching one was turned off\. `pz_paper metadata` writes one\.$"
    with pytest.raises(SystemExit, match=missing):
        run(root, "splits", "--offline")
    pytest.importorskip("matplotlib")
    with pytest.raises(SystemExit, match=missing):
        run(root, "figure1", "--offline")


def test_a_missing_metadata_copy_is_said_to_be_fetched(root, monkeypatch, caplog):
    from planktonzilla.paper.constants import DATASET_REPO_ID, DATASET_REVISION

    fetched = []

    def fetch_metadata(*arguments):
        fetched.append(arguments)
        raise ConnectionError("stands for the network")

    monkeypatch.setattr("planktonzilla.paper.metadata.fetch_metadata", fetch_metadata)
    # The network failed, and not the user: this one keeps its traceback.
    with caplog.at_level(logging.INFO), pytest.raises(ConnectionError, match="stands for the network"):
        run(root, "splits")
    assert fetched == [(cli.Layout(root).metadata(), DATASET_REPO_ID, DATASET_REVISION)]
    assert "other than the images (0.25 GB of its 91 GB go over the network, 136 MB are kept)." in caplog.text


@pytest.mark.parametrize("command", ["stats", "diversity", "figure3"])
def test_a_directory_named_as_the_metadata_that_holds_no_copy_is_refused_in_one_line(root, tmp_path, command):
    pytest.importorskip("matplotlib")
    with pytest.raises(SystemExit, match=rf"^{re.escape(str(tmp_path))} is not a metadata copy .* `pz_paper metadata`\.$"):
        run(root, command, "--metadata", str(tmp_path))


@pytest.mark.parametrize("command", ["stats", "diversity", "figure3", "splits", "figure1"])
def test_a_damaged_metadata_copy_is_named_in_one_line(root, monkeypatch, command):
    pytest.importorskip("matplotlib")
    from planktonzilla.paper.metadata import INFO_FILE

    copy = cli.Layout(root).metadata()
    copy.mkdir(parents=True)
    (copy / INFO_FILE).write_text('{"source": "own', encoding="utf-8")
    monkeypatch.setattr("planktonzilla.paper.metadata.fetch_metadata", lambda *_, **__: pytest.fail("a copy was fetched"))
    with pytest.raises(
        SystemExit, match=rf"^{re.escape(str(copy / INFO_FILE))} is not a whole JSON file \(Unterminated string"
    ):
        run(root, command)


@pytest.mark.parametrize("damage", ["cut", "missing"])
@pytest.mark.parametrize("command", ["stats", "diversity", "figure3", "splits", "figure1"])
def test_a_shard_of_the_metadata_copy_that_did_not_arrive_whole_is_named_in_one_line(root, tmp_path, command, damage):
    """`splits` and `figure1` ended in two tracebacks, where the three others printed the same message alone."""
    pytest.importorskip("matplotlib")
    assert run(root, "metadata", "--source", str(miniature(tmp_path / "published"))) == 0
    shard = max(cli.Layout(root).find_metadata().glob("*.parquet"))
    if damage == "cut":
        shard.write_bytes(shard.read_bytes()[: shard.stat().st_size // 2])
        message = rf"^{re.escape(str(shard))} is not a whole Parquet file "
    else:
        shard.unlink()
        message = (
            rf"^{re.escape(str(shard.parent))} lacks 1 shard\(s\), e\.g\. \['{re.escape(shard.name)}'\]\. Fetch it again\.$"
        )
    with pytest.raises(SystemExit, match=message):
        run(root, command, *(["--no-basemap"] if command == "figure1" else []))


def test_a_source_the_dataset_does_not_have_is_refused_in_one_line(root, tmp_path):
    assert run(root, "metadata", "--source", str(miniature(tmp_path / "published"))) == 0
    with pytest.raises(SystemExit, match=r"nosuch") as refusal:
        run(root, "splits", "--held-out", "nosuch")
    assert "\n" not in str(refusal.value)


def test_a_refusal_without_a_text_is_not_an_exit_without_a_word():
    with pytest.raises(SystemExit, match=r"^TimeoutError\(\)$"), cli._refusals():
        raise TimeoutError
    with pytest.raises(KeyError), cli._refusals():  # an error of the code keeps its traceback
        raise KeyError("n")


def test_a_picture_without_an_extension_is_named_as_it_is_written(chained, tmp_path, capsys):
    """matplotlib adds `.png`: the command printed, and Figure 4 recorded, the name of a file that is not there."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("cartopy")
    cache = notebook_cache(tmp_path / "cache")
    stored = ["--features", str(cache / "ViT-B-16-CLF.npz"), "--class-names", str(cache / "names.json")]
    commands = {
        "one": ["figure1", "--offline", "--no-basemap", "--out"],
        "two": ["diversity", "--out", str(tmp_path / "tables"), "--figure"],
        "three": ["figure3", "--out"],
        "four": ["figure4", *stored, "--backend", "sklearn", "--n-jobs", "1", "--out"],
    }
    for name, command in commands.items():
        capsys.readouterr()
        assert run(chained, *command, str(tmp_path / "drawn" / name)) == 0
        picture = tmp_path / "drawn" / f"{name}.png"
        assert picture.stat().st_size > 0
        assert str(picture) in capsys.readouterr().out
    assert json.loads((tmp_path / "drawn" / "four.json").read_text(encoding="utf-8"))["figures"] == [str(picture)]
    # An extension in capitals is one.
    assert run(chained, "figure3", "--out", str(tmp_path / "drawn" / "FIVE.PNG")) == 0
    assert (tmp_path / "drawn" / "FIVE.PNG").read_bytes().startswith(b"\x89PNG")


def test_a_format_no_picture_can_have_is_refused_before_anything_is_computed(root, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    stored = ["--features", str(cache / "ViT-B-16-CLF.npz"), "--class-names", str(cache / "names.json")]
    monkeypatch.setattr("planktonzilla.paper.tsne.load_features", lambda *_: pytest.fail("the features were read"))
    out = str(tmp_path / "figure.v2")
    for command in (
        ["figure4", *stored, "--out", str(tmp_path / "good.png"), out],
        ["figure3", "--out", out],
        ["figure1", "--offline", "--out", out],
        ["diversity", "--figure", out],
    ):
        with pytest.raises(SystemExit, match=r"figure\.v2: a picture cannot be written as «\.v2»; the formats are .*png"):
            run(root, *command)
    assert not root.exists()


@pytest.mark.parametrize("command", [["figure1", "--offline", "--out"], ["figure3", "--out"], ["diversity", "--figure"]])
def test_a_directory_given_for_the_file_of_a_picture_is_refused(root, tmp_path, monkeypatch, command):
    """It is one for `stats` and `tables`: `figure3 --out .` drew a hidden file, `.png`, or beside the directory."""
    pytest.importorskip("matplotlib")
    (tmp_path / "drawn").mkdir()
    monkeypatch.chdir(tmp_path)
    for given, named in ((".", "figure.png"), ("drawn", "drawn/figure.png"), (str(tmp_path), f"{tmp_path}/figure.png")):
        message = rf"^{re.escape(given)} is a directory: name the file the picture is written to, such as {re.escape(named)}\.$"
        with pytest.raises(SystemExit, match=message):
            run(root, *command, given)
    assert [path.name for path in tmp_path.iterdir()] == ["drawn"]


@pytest.mark.parametrize(
    ("revision", "printed"), [("7fd542ef9fc99e6e850bed06bbd8884f43192347", "7fd542ef9fc9"), ("refs/convert/parquet",) * 2]
)
def test_metadata_prints_what_was_copied(root, monkeypatch, capsys, revision, printed):
    from planktonzilla.paper import metadata

    found = metadata.MetadataInfo("owner/name", revision, 1_136)
    monkeypatch.setattr(metadata, "fetch_metadata", lambda out, *_, **__: out)
    monkeypatch.setattr(metadata, "read_info", lambda _: found)
    assert run(root, "metadata", "--source", "owner/name", "--revision", revision, "--out", "copy") == 0
    assert capsys.readouterr().out == f"1,136 rows of owner/name@{printed} in copy\n"


def test_metadata_of_a_local_copy_feeds_the_statistics(root, tmp_path, capsys, caplog):
    source = miniature(tmp_path / "published")
    assert run(root, "metadata", "--source", str(source)) == 0
    assert "136 rows" in capsys.readouterr().out
    assert [path.name for path in (root / "metadata").iterdir()] == [str(source).strip("/").replace("/", "__")]
    # The only copy under the root is the one the other commands use: what only the copy gives is printed.
    with caplog.at_level(logging.INFO):
        assert run(root, "stats") == 0
    assert left_out(caplog) == []
    printed = capsys.readouterr().out
    assert f"Computed from {source} (136 rows in 3 shards)." in printed
    assert "| images | 136 | 17.4M |" in printed and "17,404,047" not in printed
    assert "| Temperature |" in printed  # Table 4, which is read from the copy's own schema
    # With --bundled the copy is left aside: the counts shipped with the package.
    assert run(root, "stats", "--bundled") == 0
    printed = capsys.readouterr().out
    assert "| images | 17,404,047 | 17.4M |" in printed and "Computed from" not in printed
    # The copy named with --metadata is read in place of the one under the root.
    another = miniature(tmp_path / "another")
    assert run(tmp_path / "other_root", "metadata", "--source", str(another), "--out", str(tmp_path / "copy")) == 0
    capsys.readouterr()
    assert run(root, "stats", "--metadata", str(tmp_path / "copy")) == 0
    assert f"Computed from {another} (136 rows in 3 shards)." in capsys.readouterr().out


@pytest.mark.parametrize(("inside", "given"), [("", "."), ("", "./"), ("data", ".."), ("data", "../")])
def test_a_copy_of_the_directory_one_stands_in_is_found_by_the_other_commands(
    root, tmp_path, monkeypatch, capsys, inside, given
):
    """`--source .` named the copy «.»: it was written into the directory of the copies itself, where none is looked for."""
    source = miniature(tmp_path / "published")
    monkeypatch.chdir(source / inside)

    assert run(root, "metadata", "--source", given) == 0

    assert [path.name for path in (root / "metadata").iterdir()] == [str(source).strip("/").replace("/", "__")]
    assert sorted(path.name for path in root.iterdir()) == ["metadata"]
    capsys.readouterr()
    assert run(root, "stats") == 0
    assert f"Computed from {source} (136 rows in 3 shards)." in capsys.readouterr().out
    assert run(root, "splits", "--held-out", "planktoscope", "--offline") == 0


@pytest.mark.parametrize(
    ("arguments", "refused"),
    [
        (("stats", "--metadata", "somewhere", "--bundled"), "argument --bundled: not allowed with argument --metadata"),
        (("diversity", "--bundled", "--metadata", "somewhere"), "argument --metadata: not allowed with argument --bundled"),
        (("figure3", "--table", "--bundled"), "argument --bundled: not allowed with argument --table"),
        (("figure3", "--metadata", "somewhere", "--table"), "argument --table: not allowed with argument --metadata"),
    ],
)
def test_two_sources_of_the_counts_are_refused(root, capsys, arguments, refused):
    """`--bundled` was ignored beside `--metadata`, and `figure3 --table` ignored both, without a word."""
    with pytest.raises(SystemExit) as stopped:
        run(root, *arguments)
    assert stopped.value.code == 2
    assert refused in capsys.readouterr().err
    assert not root.exists()


def test_figure1_from_a_metadata_copy(chained, capsys):
    pytest.importorskip("matplotlib")
    pytest.importorskip("cartopy")
    assert run(chained, "figure1", "--no-basemap", "--offline") == 0
    assert (chained / "figures" / "figure1.png").stat().st_size > 0
    locations = pl.read_csv(chained / "figures" / "figure1_locations.csv")
    assert locations.height > 0
    assert "Figure 1 written" in capsys.readouterr().out


def test_figure1_passes_on_where_the_coastlines_are(chained, tmp_path, monkeypatch):
    from planktonzilla.paper import world_map

    calls = []
    monkeypatch.setattr(world_map, "plot_figure1", lambda locations, path, **options: calls.append((Path(path), options)))
    assert run(chained, "figure1", "--offline", "--natural-earth-dir", str(tmp_path), "--out", str(tmp_path / "map.pdf")) == 0
    assert run(chained, "figure1", "--offline", "--no-basemap") == 0
    assert calls == [
        (tmp_path / "map.pdf", {"basemap": True, "natural_earth_dir": str(tmp_path)}),
        (chained / "figures" / "figure1.png", {"basemap": False, "natural_earth_dir": None}),
    ]


def test_the_tree_is_drawn_from_the_dataset_or_from_a_taxonomy_table(root, tmp_path, monkeypatch, capsys):
    from planktonzilla.paper import taxonomy_tree

    drawn = []
    monkeypatch.setattr(
        taxonomy_tree,
        "plot_figure3",
        lambda counts, path, **options: drawn.append((counts.height, "n" in counts.columns, Path(path).name, options)),
    )
    table = tmp_path / "table.csv"
    pl.read_csv(taxonomy_tree.TAXONOMY_TABLE, infer_schema_length=0).head(7).write_csv(table)
    assert run(root, "figure3", "--weight", "classes") == 0
    assert run(root, "figure3", "--table", "--out", str(tmp_path / "paper_table.png")) == 0
    assert run(root, "figure3", "--table", str(table), "--out", str(tmp_path / "seven.pdf")) == 0
    assert drawn == [
        (1482, True, "figure3.png", {"weight": "classes"}),  # the published dataset: one row per label, with its images
        (1485, False, "paper_table.png", {"weight": "mappings"}),  # the paper's table: three labels have no image
        (7, False, "seven.pdf", {"weight": "mappings"}),
    ]


def test_a_file_that_is_not_a_taxonomy_table_ends_the_command_with_its_message(root, tmp_path):
    pytest.importorskip("matplotlib")
    (tmp_path / "other.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"other\.csv is not a taxonomy table: it lacks the columns \['Dataset', "):
        run(root, "figure3", "--table", str(tmp_path / "other.csv"))
    with pytest.raises(SystemExit, match=r"No such file or directory.*absent\.csv"):
        run(root, "figure3", "--table", str(tmp_path / "absent.csv"))
    assert not root.exists()


def test_images_cannot_be_asked_of_a_taxonomy_table(root, tmp_path):
    pytest.importorskip("matplotlib")
    with pytest.raises(SystemExit, match="A taxonomy table has no images"):
        run(root, "figure3", "--table", "--weight", "samples", "--out", str(tmp_path / "tree.png"))
    assert not (tmp_path / "tree.png").exists()


# ----------------------------------------------------------------------------------------
# The experimental data
# ----------------------------------------------------------------------------------------


def test_splits_materialize_and_export_chain_without_arguments(chained, capsys):
    capsys.readouterr()
    manifest = json.loads((chained / "splits" / "manifest.json").read_text(encoding="utf-8"))
    samples = {name: entry["samples"] for name, entry in manifest["splits"].items()}
    # Per in-domain source: 50 plankton images, 30 / 10 / 10; the 24 of the held-out source apart.
    assert samples == {"train": 60, "validation": 20, "test": 20, "holdout": 24, "holdout_unseen": 8}
    summary = json.loads((chained / "experiment" / "materialize.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["written"] == {"train": 60, "validation": 20, "test": 20, "holdout": 24}

    assert run(chained, "export-clip", "--shard-size", "25") == 0
    printed = capsys.readouterr().out
    report = json.loads((chained / "clip" / "export.json").read_text(encoding="utf-8"))
    assert {name: entry["samples"] for name, entry in report.items()} == {"train": 60, "validation": 20}
    assert sorted(path.name for path in (chained / "clip" / "train").glob("*.tar")) == [
        "shard_00000.tar",
        "shard_00001.tar",
        "shard_00002.tar",
    ]
    assert f"Hydra override for pz_train_clip: shards_dir={(chained / 'clip').resolve()}\n" in printed


def test_splits_reports_the_split_and_succeeds_on_another_dataset(root, tmp_path, capsys):
    source = miniature(tmp_path / "published")
    run(root, "metadata", "--source", str(source))
    capsys.readouterr()
    # Not the pinned revision: there is no reference to compare with, which is not a failure.
    assert run(root, "splits", "--held-out", "planktoscope", "--out", str(tmp_path / "manifest")) == 0
    printed = capsys.readouterr().out
    assert "Not compared with the reference split" in printed
    assert (tmp_path / "manifest" / "splits.parquet").exists()
    assert not (root / "splits").exists()


def test_a_split_that_differs_from_the_reference_fails(root, tmp_path, monkeypatch, capsys):
    from planktonzilla.paper import splits

    source = miniature(tmp_path / "published")
    run(root, "metadata", "--source", str(source))
    monkeypatch.setattr(splits, "check_reference", lambda manifest: (False, "The split differs from the reference one."))
    assert run(root, "splits", "--held-out", "planktoscope") == 1
    monkeypatch.setattr(splits, "check_reference", lambda manifest: (True, "The split is the reference one."))
    assert run(root, "splits", "--held-out", "planktoscope") == 0


def test_the_data_directory_follows_the_environment(root, tmp_path, monkeypatch):
    source = miniature(tmp_path / "published")
    run(root, "metadata", "--source", str(source))
    run(root, "splits", "--held-out", "planktoscope")
    monkeypatch.setenv(cli.DATA_ENV, str(tmp_path / "datasets"))
    assert run(root, "materialize", "--splits", "test") == 0
    assert (tmp_path / "datasets" / "materialize.json").exists()
    assert not (root / "experiment").exists()


# ----------------------------------------------------------------------------------------
# The evaluation
# ----------------------------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    """Replace the model passes by recorders: what is tested here is what the command asks for."""
    from planktonzilla.paper import evaluation

    calls = {"embed": [], "score": []}
    # A recorder that takes any keyword would hide a command that asks for an argument the
    # function does not have: each call is first bound to the signature of the real one.
    embed_signature = inspect.signature(evaluation.embed_model)
    score_signature = inspect.signature(evaluation.score_model)

    def embed_model(key, **options):
        embed_signature.bind(key, **options)
        calls["embed"].append((key, options))
        return Path(options["out_dir"]) / key

    def score_model(key, **options):
        score_signature.bind(key, **options)
        calls["score"].append((key, options))
        scores = {name: {"f1": 0.5} for name in RANK_NAMES}
        return {"model": key, "partial": False, "sets": {"test": {"zero_shot": {"scores": scores}}}}

    monkeypatch.setattr(evaluation, "embed_model", embed_model)
    monkeypatch.setattr(evaluation, "score_model", score_model)
    return calls


def test_embed_expands_groups_and_passes_the_defaults(root, recorded, capsys):
    assert run(root, "embed", "--model", "clip", "bioclip") == 0
    assert [key for key, _ in recorded["embed"]] == list(CLIP_MODEL_KEYS)  # a group, and no model twice
    options = recorded["embed"][0][1]
    assert Path(options["data_dir"]) == root / "experiment"
    assert Path(options["out_dir"]) == root / "evaluation"
    assert options["prompt_template"] == "a photo of a {label}"
    assert (options["source"], options["kind"], options["checkpoint"], options["limit"], options["overwrite"]) == (
        None,
        None,
        None,
        None,
        False,
    )
    assert (options["batch_size"], options["num_workers"], options["overrides"]) == (128, 8, ())
    assert "«bioclip»" in capsys.readouterr().out
    assert recorded["score"] == []


def test_embed_passes_what_describes_one_model(root, recorded, tmp_path):
    arguments = [
        "--model",
        "supervised-vit-b-16",
        "--checkpoint",
        str(tmp_path / "run"),
        "--override",
        "precision=bf16",
        "--override",
        "seed=1",
    ]
    assert (
        run(
            root,
            "embed",
            *arguments,
            "--no-prompt",
            "--limit",
            "10",
            "--device",
            "cpu",
            "--data",
            str(tmp_path / "d"),
            "--out",
            str(tmp_path / "e"),
        )
        == 0
    )
    ((key, options),) = recorded["embed"]
    assert key == "supervised-vit-b-16"
    assert options["checkpoint"] == str(tmp_path / "run")
    assert options["overrides"] == ("precision=bf16", "seed=1")
    assert (options["prompt_template"], options["limit"], options["device"]) == (None, 10, "cpu")
    assert (options["data_dir"], options["out_dir"]) == (str(tmp_path / "d"), str(tmp_path / "e"))


def test_one_source_cannot_describe_several_models(root, recorded):
    with pytest.raises(SystemExit, match="give a single --model"):
        run(root, "embed", "--model", "classifiers", "--checkpoint", "run")
    assert recorded["embed"] == []


def test_evaluate_embeds_then_scores(root, recorded, capsys):
    assert (
        run(root, "evaluate", "--model", "bioclip2", "--mode", "strict", "--average", "per_dataset", "--seeds", "0", "7") == 0
    )
    assert [key for key, _ in recorded["embed"]] == ["bioclip2"]
    assert "  test            zero_shot  0.500 0.500 0.500 0.500 0.500 0.500 0.500" in capsys.readouterr().out
    ((key, options),) = recorded["score"]
    assert key == "bioclip2"
    assert (options["mode"], options["average"], options["seeds"]) == ("strict", "per_dataset", [0, 7])
    assert Path(options["out_dir"]) == root / "evaluation"


def test_score_uses_the_paper_settings_by_default(root, recorded):
    assert run(root, "score", "--model", "classifiers") == 0
    assert [key for key, _ in recorded["score"]] == list(CLASSIFIER_MODEL_KEYS)
    options = recorded["score"][0][1]
    assert (options["mode"], options["average"], options["seeds"]) == ("published", "pooled", [0, 7, 25, 42, 100])
    assert recorded["embed"] == []


CLASS_NAMES = [" ".join(value for value in lineage if value) for lineage in (*LINEAGES, HELD_OUT_ONLY)]


def notebook_cache(directory: Path, samples: int = 120) -> Path:
    """Arrays as the paper's notebook stored them, for one classifier and one CLIP baseline."""
    from planktonzilla.paper.evaluation import CACHED_ARRAYS

    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    y_true = np.arange(samples) % len(CLASS_NAMES)
    y_pred = np.where(rng.random(samples) < 0.8, y_true, (y_true + 1) % len(CLASS_NAMES))
    centres = rng.normal(size=(len(CLASS_NAMES), 16)) * 5
    features = (centres[y_true] + rng.normal(size=(samples, 16))).astype(np.float16)
    np.savez(
        directory / CACHED_ARRAYS["supervised-vit-b-16"]["predictions"],
        y_true=y_true,
        y_pred=y_pred,
        features=features.astype(np.float32),
    )
    files = CACHED_ARRAYS["bioclip"]
    np.savez(directory / files["predictions"], y_true=y_true, y_preds=y_pred)
    np.savez(directory / files["features"], y_true=y_true, y_preds=y_pred, features=features)
    np.save(directory / files["train_features"], features[::2])
    (directory / "names.json").write_text(json.dumps(CLASS_NAMES), encoding="utf-8")
    return directory


def test_cached_scores_the_notebook_arrays_and_writes_table2(root, tmp_path, capsys):
    cache = notebook_cache(tmp_path / "cache")
    assert run(root, "cached", "--cache", str(cache), "--class-names", str(cache / "names.json")) == 0
    printed = capsys.readouterr().out
    scored = sorted(path.name for path in (root / "evaluation_cached").iterdir() if (path / "scores.json").exists())
    assert scored == ["bioclip", "supervised-vit-b-16"]
    tables = root / "evaluation_cached" / "tables"
    assert {"table2.md", "table2.csv", "table2.tex", "summary.csv", "comparison.csv"} <= {
        path.name for path in tables.iterdir()
    }
    assert (tables / "table2.md").read_text(encoding="utf-8") in printed
    scores = json.loads((root / "evaluation_cached" / "bioclip" / "scores.json").read_text(encoding="utf-8"))
    assert {"zero_shot", "one_shot", "five_shot"} <= set(scores["sets"]["test"])


def test_cached_says_which_files_it_expects(root, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match=r"ViT-B-16 BioCLIP_with_promp_test_results\.npz"):
        run(root, "cached", "--cache", str(tmp_path / "empty"))


def test_arrays_that_are_not_what_a_command_reads_end_it_with_the_message(root, tmp_path):
    """Stored under another member name, of a model without stored arrays, without labels: one line, no traceback."""
    cache = notebook_cache(tmp_path / "cache")
    names = str(cache / "names.json")
    other = tmp_path / "other_names.npz"
    np.savez(other, y_true=np.arange(4), predictions=np.arange(4))

    with pytest.raises(
        SystemExit, match=r"other_names\.npz has none of \['y_pred', 'y_preds'\]; it holds \['y_true', 'predictions'\]"
    ):
        run(root, "score-arrays", "--model", "supervised-vit-b-16", "--predictions", str(other), "--class-names", names)
    with pytest.raises(SystemExit, match="No stored arrays are known for «my-model»; known: bioclip, "):
        run(root, "cached", "--cache", str(cache), "--model", "my-model", "--class-names", names)
    with pytest.raises(SystemExit, match=r"other_names\.npz must hold «features» and «labels» \(or «y_true»\)"):
        run(root, "figure4", "--features", str(other), "--class-names", names)


def test_score_arrays_of_a_model_that_is_not_one_of_the_paper_s(root, tmp_path, capsys):
    """`--kind` is all a ninth model needs: its stored arrays are recorded as its source."""
    cache = notebook_cache(tmp_path / "cache")
    predictions = cache / "ViT-B-16-CLF.npz"
    arguments = ["--predictions", str(predictions), "--class-names", str(cache / "names.json")]

    assert run(root, "score-arrays", "--model", "my-model", "--kind", "classifier", *arguments) == 0

    assert "«my-model»" in capsys.readouterr().out
    scores = json.loads((root / "evaluation_cached" / "my-model" / "scores.json").read_text(encoding="utf-8"))
    assert (scores["kind"], scores["source"]) == ("classifier", str(predictions))
    with pytest.raises(SystemExit, match="«my-model» is not a model of the paper"):  # what it is has to be said
        run(root, "score-arrays", "--model", "my-model", *arguments)
    assert run(root, "score-arrays", "--model", "supervised-vit-b-16", *arguments) == 0
    paper = json.loads((root / "evaluation_cached" / "supervised-vit-b-16" / "scores.json").read_text(encoding="utf-8"))
    assert paper["source"] != str(predictions)  # a model of the paper keeps the source the paper gives it


def test_score_arrays_scores_one_model(root, tmp_path, capsys):
    cache = notebook_cache(tmp_path / "cache")
    names = tmp_path / "names.txt"
    names.write_text("\n".join(CLASS_NAMES), encoding="utf-8")  # one name per line is accepted too
    assert (
        run(
            root,
            "score-arrays",
            "--model",
            "supervised-vit-l-14",
            "--predictions",
            str(cache / "ViT-B-16-CLF.npz"),
            "--class-names",
            str(names),
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "«supervised-vit-l-14»" in printed
    assert "standard" in printed
    assert (root / "evaluation_cached" / "supervised-vit-l-14" / "scores.json").exists()


def test_tables_of_a_mode_that_was_not_scored_ends_with_the_command_to_run(root, tmp_path, capsys):
    """`tables` prints scores and computes none: with nothing of the mode asked for it wrote three empty tables."""
    cache = notebook_cache(tmp_path / "cache")
    scores = tmp_path / "scores"
    run(root, "cached", "--cache", str(cache), "--class-names", str(cache / "names.json"), "--out", str(scores))
    capsys.readouterr()

    with pytest.raises(SystemExit) as refused:
        run(root, "tables", "--evaluation", str(scores), "--mode", "strict")

    assert str(refused.value).startswith(f"No model in {scores} has scores for mode «strict», average «pooled»")
    assert f"`pz_paper cached --cache <directory> --mode strict --out {scores}` or, one model at a time, " in str(refused.value)
    assert not (scores / "tables_strict_pooled").exists()
    # The average reaches the tables like the mode: the pooled scores are not printed in its place.
    with pytest.raises(SystemExit, match="has scores for mode «published», average «per_dataset»"):
        run(root, "tables", "--evaluation", str(scores), "--average", "per_dataset")
    assert capsys.readouterr().out == ""
    # Scored in that mode, the same command prints them.
    arguments = ["--cache", str(cache), "--class-names", str(cache / "names.json"), "--out", str(scores)]
    assert run(root, "cached", *arguments, "--mode", "strict") == 0
    capsys.readouterr()
    assert run(root, "tables", "--evaluation", str(scores), "--mode", "strict") == 0
    assert f"Written to {scores / 'tables_strict_pooled'}" in capsys.readouterr().out


def test_a_scores_file_that_is_not_whole_ends_tables_with_its_name(root, tmp_path, capsys):
    cache = notebook_cache(tmp_path / "cache")
    scores = tmp_path / "scores"
    run(root, "cached", "--cache", str(cache), "--class-names", str(cache / "names.json"), "--out", str(scores))
    capsys.readouterr()
    damaged = scores / "supervised-vit-b-16" / "scores.json"
    damaged.write_text(damaged.read_text(encoding="utf-8")[:300], encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        run(root, "tables", "--evaluation", str(scores))

    assert str(refused.value).startswith(f"{damaged} is not a whole JSON file (")
    assert f"`pz_paper cached --cache <directory> --out {scores}`" in str(refused.value)
    assert capsys.readouterr().out == ""
    # `cached` prints the tables too, of what it has just scored and of what was there.
    arguments = ["cached", "--cache", str(cache), "--class-names", str(cache / "names.json"), "--out", str(scores)]
    with pytest.raises(SystemExit, match=r"supervised-vit-b-16/scores\.json is not a whole JSON file \("):
        run(root, *arguments, "--model", "bioclip")
    assert run(root, *arguments, "--model", "supervised-vit-b-16") == 0


def test_score_ends_with_the_message_of_what_it_refuses(root, tmp_path):
    """It only reads what `embed` and `materialize` wrote, on a cluster perhaps: a copy can lack a file or have a part of it."""
    directory = root / "evaluation" / "bioclip"
    with pytest.raises(SystemExit, match=r"^No embeddings of «bioclip» in .*: run `pz_paper embed --model bioclip` first\.$"):
        run(root, "score", "--model", "bioclip")
    directory.mkdir(parents=True)
    (directory / "embed.json").write_text("", encoding="utf-8")
    with pytest.raises(
        SystemExit, match=rf"^{re.escape(str(directory / 'embed.json'))} is not a whole JSON file \(Expecting value: "
    ):
        run(root, "score", "--model", "bioclip")


def test_the_command_that_tables_names_scores_where_tables_reads(chained, tmp_path, capsys):
    """It named no directory: followed as printed it scored the default one, and `tables` refused again, for ever."""
    from planktonzilla.paper.inference import Embeddings
    from planktonzilla.paper.splits import load_manifest

    test = load_manifest(chained / "splits").rows("test").sort("row_idx")
    labels = test["label"].to_numpy()
    retrained = tmp_path / "evaluation retrained"
    Embeddings(
        features=np.zeros((len(labels), 4), dtype=np.float32),
        labels=labels,
        predictions={"all": labels},
        row_idx=test["row_idx"].to_numpy(),
    ).save(retrained / "supervised-vit-b-16" / "test.npz")
    record = {"model": "supervised-vit-b-16", "label": "a classifier", "kind": "classifier", "source": "a run"}
    (retrained / "supervised-vit-b-16" / "embed.json").write_text(json.dumps(record | {"finished": True}), encoding="utf-8")
    assert run(chained, "score", "--model", "supervised-vit-b-16", "--out", str(retrained)) == 0

    with pytest.raises(SystemExit) as refused:
        run(chained, "tables", "--evaluation", str(retrained), "--mode", "strict")
    (command,) = re.findall(r"`pz_paper (score [^`]*)`", str(refused.value))
    capsys.readouterr()
    assert run(chained, *shlex.split(command)) == 0

    assert run(chained, "tables", "--evaluation", str(retrained), "--mode", "strict") == 0
    assert f"Written to {retrained / 'tables_strict_pooled'}" in capsys.readouterr().out
    assert not (chained / "evaluation").exists()


def test_tables_reads_the_evaluation_directory(root, tmp_path, capsys):
    cache = notebook_cache(tmp_path / "cache")
    run(root, "cached", "--cache", str(cache), "--class-names", str(cache / "names.json"), "--out", str(tmp_path / "scores"))
    capsys.readouterr()
    assert run(root, "tables", "--evaluation", str(tmp_path / "scores"), "--out", str(tmp_path / "tables")) == 0
    printed = capsys.readouterr().out
    assert (tmp_path / "tables" / "table7.md").read_text(encoding="utf-8") in printed
    assert f"Written to {tmp_path / 'tables'}" in printed


def test_class_names_are_read_from_three_layouts(tmp_path):
    as_list, as_object, as_lines = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.txt"
    as_list.write_text(json.dumps(["x y", "z"]), encoding="utf-8")
    as_object.write_text(json.dumps({"names": ["x y", "z"], "source": "somewhere"}), encoding="utf-8")
    as_lines.write_text("x y\nz\n", encoding="utf-8")
    assert cli._class_names(str(as_list)) == cli._class_names(str(as_object)) == cli._class_names(str(as_lines)) == ["x y", "z"]
    assert cli._class_names(None) is None


def test_class_names_are_read_from_a_downloaded_model_configuration(tmp_path):
    """The names are those of a gated model: whoever has access holds them as its ``config.json``, and gives that file."""
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"architecture": "a_classifier", "num_classes": 2, "label_names": ["x y", "z"]}), encoding="utf-8"
    )
    assert cli._class_names(str(config)) == ["x y", "z"]
    padded = tmp_path / "padded.txt"
    padded.write_text("x y\n\nz\n\n", encoding="utf-8")  # a blank line is not a class
    assert cli._class_names(str(padded)) == ["x y", "z"]


@pytest.fixture
def no_hub(monkeypatch):
    """In place of the Hub's download function: one that fails as it does without access to the gated model."""
    import huggingface_hub

    asked = []

    def download(repo_id, filename, **options):
        asked.append((repo_id, filename))
        raise PermissionError("stands for a refused request")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return asked


def test_cached_takes_the_class_names_from_the_file_the_variable_names(root, tmp_path, monkeypatch, no_hub):
    cache = notebook_cache(tmp_path / "cache")
    monkeypatch.setenv(CLASS_NAMES_ENV, str(cache / "names.json"))
    assert run(root, "cached", "--cache", str(cache)) == 0
    assert no_hub == []
    assert (root / "evaluation_cached" / "bioclip" / "scores.json").exists()


@pytest.mark.parametrize("command", ["cached", "score-arrays", "figure4"])
def test_without_class_names_the_commands_end_with_what_to_give(root, tmp_path, no_hub, command):
    """No file, no variable and no access to the gated model: one message, which names the two ways to give a file."""
    cache = notebook_cache(tmp_path / "cache")
    arguments = {
        "cached": ["cached", "--cache", str(cache)],
        "score-arrays": ["score-arrays", "--model", "supervised-vit-l-14", "--predictions", str(cache / "ViT-B-16-CLF.npz")],
        "figure4": ["figure4", "--features", str(cache / "ViT-B-16-CLF.npz")],
    }[command]
    with pytest.raises(SystemExit) as stopped:
        run(root, *arguments)
    message = str(stopped.value)
    assert "could not be fetched (PermissionError)" in message
    assert "--class-names" in message and CLASS_NAMES_ENV in message
    assert len(no_hub) == 1


def test_a_file_that_is_not_a_list_of_class_names_ends_the_command_with_its_message(root, tmp_path, no_hub):
    cache = notebook_cache(tmp_path / "cache")
    twice = tmp_path / "twice.json"
    twice.write_text(json.dumps([CLASS_NAMES[0], *CLASS_NAMES]), encoding="utf-8")
    with pytest.raises(SystemExit, match="twice"):
        run(root, "cached", "--cache", str(cache), "--class-names", str(twice))
    with pytest.raises(SystemExit, match=r"absent\.json"):
        run(root, "cached", "--cache", str(cache), "--class-names", str(tmp_path / "absent.json"))
    assert no_hub == []


# ----------------------------------------------------------------------------------------
# Figure 4
# ----------------------------------------------------------------------------------------


def test_figure4_from_stored_features(root, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    archive = cache / "ViT-B-16-CLF.npz"
    arguments = [
        "figure4",
        "--features",
        str(archive),
        "--class-names",
        str(cache / "names.json"),
        "--backend",
        "sklearn",
        "--n-jobs",
        "1",
    ]
    assert run(root, *arguments) == 0
    printed = capsys.readouterr().out
    figures = root / "figures"
    assert {"figure4.png", "figure4.json", "figure4_embedding.npz", "figure4_categories.csv"} == {
        path.name for path in figures.iterdir()
    }
    assert "Species of Chaetoceros: 40 samples, 40 drawn in 2 categories" in printed
    summary = json.loads((figures / "figure4.json").read_text(encoding="utf-8"))
    assert (summary["samples"], summary["root_samples"], summary["embedded_samples"]) == (120, 80, 80)
    assert (summary["backend"], summary["ranks_read_from"], summary["features"]) == ("sklearn", "position", str(archive))
    assert (summary["seed"], summary["n_jobs"]) == (42, 1)  # what the positions are a function of, with the features
    categories = pl.read_csv(figures / "figure4_categories.csv")
    assert categories.columns == ["panel", "title", "category", "samples"]
    assert categories.filter(pl.col("panel") == 1)["samples"].sum() == 80

    # Drawing again from the stored embedding: other outputs, no new embedding file.
    outputs = [str(tmp_path / "again.png"), str(tmp_path / "again.pdf")]
    assert (
        run(
            root,
            *arguments,
            "--embedding",
            str(figures / "figure4_embedding.npz"),
            "--category-order",
            "name",
            "--out",
            *outputs,
        )
        == 0
    )
    assert all(Path(path).stat().st_size > 0 for path in outputs)
    again = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert again["reused_embedding"] is True
    assert again["n_jobs"] == 1
    assert again["figures"] == outputs
    assert not (tmp_path / "again_embedding.npz").exists()


def test_figure4_follows_another_walk(root, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    arguments = [
        "figure4",
        "--features",
        str(cache / "ViT-B-16-CLF.npz"),
        "--class-names",
        str(cache / "names.json"),
        "--backend",
        "sklearn",
        "--n-jobs",
        "1",
    ]
    assert (
        run(
            root,
            *arguments,
            "--taxon",
            "kingdom=animalia",
            "--taxon",
            "phylum=arthropoda",
            "--out",
            str(tmp_path / "animalia.walk.png"),
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "Phylum of Animalia: 40 samples, 40 drawn in 2 categories" in printed
    assert "Class of Arthropoda: 20 samples, 20 drawn in 1 categories" in printed
    # The four files of a run share its name, dots included: the summary was written as animalia.json, where the
    # run of another name with the same first part would have replaced it.
    assert sorted(path.name for path in tmp_path.glob("animalia*")) == [
        "animalia.walk.json",
        "animalia.walk.png",
        "animalia.walk_categories.csv",
        "animalia.walk_embedding.npz",
    ]


def test_figure4_ends_with_the_message_of_what_it_refuses(root, tmp_path, capsys):
    """A step that is not RANK=NAME, a rank or a taxon no sample has, a file that is not there: the message, no traceback."""
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    arguments = ["figure4", "--features", str(cache / "ViT-B-16-CLF.npz"), "--backend", "sklearn", "--n-jobs", "1"]
    names = ["--class-names", str(cache / "names.json")]

    for step in ("kingdom", "=chromista", "kingdom="):
        with pytest.raises(SystemExit) as stopped:
            run(root, *arguments, *names, "--taxon", step)
        assert stopped.value.code == 2  # refused by the parser, before a file is read
        assert f"argument --taxon: «{step}» is not RANK=NAME, as in kingdom=chromista" in capsys.readouterr().err
    with pytest.raises(SystemExit, match=r"^No sample has kingdom «nosuch»\.$"):
        run(root, *arguments, *names, "--taxon", "kingdom=nosuch")
    with pytest.raises(SystemExit, match=r"^Unknown rank\(s\) \['tribe'\]"):
        run(root, *arguments, *names, "--taxon", "tribe=x")
    with pytest.raises(SystemExit, match=r"No such file or directory: '.*none\.npz'"):
        run(root, *arguments, *names, "--embedding", str(tmp_path / "none.npz"))
    with pytest.raises(SystemExit, match=r"ViT-B-16-CLF\.npz is not an embedding that `pz_paper figure4` stored: it holds "):
        run(root, *arguments, *names, "--embedding", str(cache / "ViT-B-16-CLF.npz"))
    few = tmp_path / "few.json"
    few.write_text(json.dumps(CLASS_NAMES[:3]), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^Labels range over 0\.\.\d+ for 3 class names\.$"):
        run(root, *arguments, "--class-names", str(few))
    assert not (root / "figures").exists() or not list((root / "figures").iterdir())


def test_figure4_computes_with_the_seed_and_the_perplexity_it_is_given(root, tmp_path):
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    arguments = ["--features", str(cache / "ViT-B-16-CLF.npz"), "--class-names", str(cache / "names.json")]
    settings = ["--seed", "7", "--perplexity", "4", "--backend", "sklearn", "--n-jobs", "1"]
    outputs = [str(tmp_path / "one.png"), str(tmp_path / "two.pdf")]

    assert run(root, "figure4", *arguments, *settings, "--out", *outputs) == 0

    summary = json.loads((tmp_path / "one.json").read_text(encoding="utf-8"))  # named after the first picture
    assert (summary["seed"], summary["perplexity"], summary["figures"]) == (7, 4.0, outputs)
    assert not (tmp_path / "two.json").exists()


def test_a_step_of_the_walk_is_split_at_its_first_equals_sign():
    assert cli._taxon_step("species=a=b") == ("species", "a=b")


def test_figure4_needs_an_embedded_model(root):
    pytest.importorskip("matplotlib")
    with pytest.raises(SystemExit, match="pz_paper embed --model supervised-vit-b-16"):
        run(root, "figure4")


def test_figure4_on_a_machine_without_the_images_says_which_folder_it_needs(chained, tmp_path):
    """It named `pz_paper splits`, which writes the manifest elsewhere: run again, `figure4` said the same."""
    pytest.importorskip("matplotlib")
    from planktonzilla.paper.splits import load_manifest

    test = load_manifest(chained / "splits").rows("test")
    archive = chained / "evaluation" / "supervised-vit-b-16" / "test.npz"
    archive.parent.mkdir(parents=True)
    features = np.random.default_rng(0).normal(size=(test.height, 8)).astype(np.float32)
    np.savez(archive, features=features, labels=test["label"].to_numpy(), row_idx=test["row_idx"].to_numpy())
    settings = ["figure4", "--backend", "sklearn", "--n-jobs", "1"]
    (chained / "experiment").rename(tmp_path / "elsewhere")  # where the images are; `splits` and the metadata are here

    with pytest.raises(SystemExit) as refused:
        run(chained, *settings)
    assert str(refused.value).startswith(f"{chained / 'experiment'} holds no manifest/ folder, the split manifest that ")
    assert str(refused.value).endswith("copy that folder alone and name the directory it is in with --data.")
    # What it asks for is enough.
    shutil.copytree(tmp_path / "elsewhere" / "manifest", tmp_path / "copied" / "manifest")
    assert run(chained, *settings, "--data", str(tmp_path / "copied")) == 0
    assert (chained / "figures" / "figure4.png").stat().st_size > 0
    # And what is wrong in it, or in the other files read, ends the command with its message.
    (tmp_path / "copied" / "manifest" / "labels.json").unlink()
    with pytest.raises(SystemExit, match=r"The split manifest in .*copied/manifest is incomplete \(no labels\.json\)"):
        run(chained, *settings, "--data", str(tmp_path / "copied"))
    archive.write_bytes(archive.read_bytes()[:-30])
    with pytest.raises(SystemExit, match=r"supervised-vit-b-16/test\.npz is not a whole \.npz file"):
        run(chained, *settings, "--data", str(tmp_path / "elsewhere"))


def test_figure4_from_an_embedded_model_reads_ranks_from_the_dataset(chained, tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    from planktonzilla.paper import tsne
    from planktonzilla.paper.splits import load_manifest

    manifest = load_manifest(chained / "splits")
    test = manifest.rows("test").sort("row_idx")  # a materialised split is in dataset order
    features = np.random.default_rng(0).normal(size=(test.height, 8)).astype(np.float32)
    archive = chained / "evaluation" / "supervised-vit-b-16" / "test.npz"
    archive.parent.mkdir(parents=True)
    np.savez(archive, features=features, labels=test["label"].to_numpy(), row_idx=test["row_idx"].to_numpy())
    capsys.readouterr()
    given = []
    plot = tsne.plot_figure4

    def recorder(features, labels, names, *arguments, **options):
        given.append((names, options["sample_order"]))
        return plot(features, labels, names, *arguments, **options)

    monkeypatch.setattr(tsne, "plot_figure4", recorder)

    assert run(chained, "figure4", "--backend", "sklearn", "--n-jobs", "1") == 0
    printed = capsys.readouterr().out
    ((names, order),) = given
    assert names == manifest.label_names
    assert order.tolist() == test["order"].to_list() != sorted(order)  # the legends follow the published split
    # 2 test images per class and in-domain source: 16 of Chromista, 12 diatoms, 8 Chaetoceros.
    assert "Phylum of Chromista: 16 samples, 16 drawn in 2 categories" in printed
    assert "Order of Bacillariophyceae: 12 samples, 12 drawn in 2 categories" in printed
    assert "Species of Chaetoceros: 8 samples, 8 drawn in 2 categories" in printed
    summary = json.loads((chained / "figures" / "figure4.json").read_text(encoding="utf-8"))
    assert summary["ranks_read_from"].startswith("rank columns of ")
    assert summary["features"] == str(archive)

    assert run(chained, "figure4", "--backend", "sklearn", "--n-jobs", "1", "--ranks", "position") == 0
    assert json.loads((chained / "figures" / "figure4.json").read_text(encoding="utf-8"))["ranks_read_from"] == "position"
    # Names given are used in place of the manifest's.
    other = [name.replace("chaetoceros", "renamed") for name in manifest.label_names]
    (tmp_path / "names.json").write_text(json.dumps(other), encoding="utf-8")
    settings = ["--backend", "sklearn", "--n-jobs", "1", "--ranks", "position", "--taxon", "kingdom=chromista"]
    assert run(chained, "figure4", *settings, "--class-names", str(tmp_path / "names.json")) == 0
    assert given[-1][0] == other != manifest.label_names


def test_rank_columns_cannot_be_asked_for_without_a_class_table(root, tmp_path):
    pytest.importorskip("matplotlib")
    cache = notebook_cache(tmp_path / "cache")
    with pytest.raises(SystemExit, match="--ranks columns needs the class table"):
        run(
            root,
            "figure4",
            "--features",
            str(cache / "ViT-B-16-CLF.npz"),
            "--class-names",
            str(cache / "names.json"),
            "--ranks",
            "columns",
        )


def test_the_published_order_of_embedded_samples(chained):
    from planktonzilla.paper.splits import load_manifest

    manifest = load_manifest(chained / "splits")
    test = manifest.rows("test")  # in the published order
    shuffled = test.sample(fraction=1.0, shuffle=True, seed=3)
    archive = chained / "order.npz"
    np.savez(
        archive,
        features=np.zeros((test.height, 2)),
        labels=shuffled["label"].to_numpy(),
        row_idx=shuffled["row_idx"].to_numpy(),
    )
    assert cli._published_order(archive, manifest).tolist() == shuffled["order"].to_list()
    # Arrays that do not say which images they are (the notebook's) have no such order.
    np.savez(archive, features=np.zeros((2, 2)), y_true=np.zeros(2))
    assert cli._published_order(archive, manifest) is None
    np.savez(archive, features=np.zeros((1, 2)), labels=np.zeros(1), row_idx=np.array([10**9]))
    assert cli._published_order(archive, manifest) is None
