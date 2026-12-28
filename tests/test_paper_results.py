"""
(c) Inria

Tests of Tables 2, 3 and 7 (planktonzilla.paper.results): built from scores files written here
by hand, in the structure ``planktonzilla.paper.evaluation`` writes, so that every cell of a
table has a known origin.
"""

import json
from pathlib import Path

import polars as pl
import pytest

from planktonzilla.paper import reference, results
from planktonzilla.paper.constants import MODEL_BY_KEY, RANK_NAMES, RANKS

BASELINES = ["bioclip", "bioclip2"]
# The rows of Table 2 under "Standard classification", top to bottom.
TRAINED = [
    "pz-vit-b-16-bioclip",
    "pz-vit-b-16-openai",
    "supervised-vit-b-16",
    "pz-vit-l-14-bioclip2",
    "pz-vit-l-14-laion2b",
    "supervised-vit-l-14",
]
# The rows of each setting of Tables 3 and 7, top to bottom.
HELD_OUT_ROWS = [
    "bioclip",
    "pz-vit-b-16-bioclip",
    "pz-vit-b-16-openai",
    "bioclip2",
    "pz-vit-l-14-laion2b",
    "pz-vit-l-14-bioclip2",
]
FEW_SHOT = ["zero_shot", "one_shot", "five_shot"]


def per_rank(f1s) -> dict:
    """Scores of one setting as the metric returns them; only the F1 matters to the tables."""
    assert len(f1s) == 7
    return {
        rank: {"precision": 0.5, "recall": 0.25, "f1": float(value), "support": 10}
        for rank, value in zip(RANK_NAMES, f1s, strict=True)
    }


def few_shot(f1s, shots: int) -> dict:
    scores = {rank: values | {"f1_std": 0.01} for rank, values in per_rank(f1s).items()}
    return {"scores": scores, "runs": [], "seeds": [0, 7, 25, 42, 100], "shots": shots, "queries": [5] * 5}


def clip_entry(base: float) -> dict:
    """An evaluated set of a CLIP model: zero-shot `base + 0.00r`, one-shot + 0.1, five-shot + 0.2."""
    row = [base + 0.001 * rank for rank in range(7)]
    return {
        "samples": 100,
        "classes": 9,
        "datasets": {"zooscan": 100},
        "zero_shot": per_rank(row),
        "one_shot": few_shot([value + 0.1 for value in row], 1),
        "five_shot": few_shot([value + 0.2 for value in row], 5),
    }


def write_scores(directory: Path, key: str, sets: dict, *, partial: bool = False, name: str = "scores.json") -> dict:
    scores = {
        "model": key,
        "label": MODEL_BY_KEY[key].label if key in MODEL_BY_KEY else key,
        "kind": MODEL_BY_KEY[key].kind if key in MODEL_BY_KEY else "clip",
        "source": "somewhere",
        "mode": "published",
        "average": "pooled",
        "seeds": [0, 7, 25, 42, 100],
        "partial": partial,
        "sets": sets,
    }
    (directory / key).mkdir(parents=True, exist_ok=True)
    (directory / key / name).write_text(json.dumps(scores), encoding="utf-8")
    return scores


@pytest.fixture
def evaluated(tmp_path) -> Path:
    """Three evaluated models: a baseline on all three sets, a trained CLIP model, a classifier."""
    out = tmp_path / "evaluation"
    write_scores(out, "bioclip", {"test": clip_entry(0.30), "holdout": clip_entry(0.40), "holdout_unseen": clip_entry(0.50)})
    write_scores(out, "pz-vit-b-16-openai", {"test": clip_entry(0.60)})
    classifier = {"samples": 100, "classes": 9, "datasets": {}, "standard": per_rank([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])}
    write_scores(out, "supervised-vit-b-16", {"test": classifier})
    return out


def cells(frame: pl.DataFrame, table: str, setting: str, model: str, column: str = "measured") -> list:
    part = frame.filter((pl.col("table") == table) & (pl.col("setting") == setting) & (pl.col("model") == model))
    assert part["rank"].to_list() == list(RANKS)
    return part[column].to_list()


# ----------------------------------------------------------------------------------------
# The layout of the paper
# ----------------------------------------------------------------------------------------


def test_the_rows_of_the_three_tables_are_the_paper_s(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    def rows(table: str) -> list[tuple[str, str]]:
        part = frame.filter(pl.col("table") == table)
        return list(dict.fromkeys(zip(part["setting"].to_list(), part["model"].to_list(), strict=True)))

    assert rows("table2") == [(setting, model) for setting in FEW_SHOT for model in BASELINES] + [
        ("standard", model) for model in TRAINED
    ]
    assert rows("table3") == [(setting, model) for setting in FEW_SHOT for model in HELD_OUT_ROWS]
    assert rows("table7") == rows("table3")
    # 12 rows of seven ranks, and twice 18.
    assert frame.height == 84 + 126 + 126
    assert frame.columns == ["table", "setting", "model", "label", "rank", "measured", "paper", "difference", "partial"]
    assert frame["table"].unique(maintain_order=True).to_list() == ["table2", "table3", "table7"]
    assert frame.filter(pl.col("model") == "supervised-vit-l-14")["label"].unique().to_list() == [
        "ViT-L/14 supervised classifier (LAION-2B + Planktonzilla-17M)"
    ]


def test_each_table_reads_its_own_evaluated_set():
    assert results.TABLE_SETS == {"table2": "test", "table3": "holdout_unseen", "table7": "holdout"}


def test_the_paper_s_values_are_beside_the_measured_ones(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    assert cells(frame, "table2", "zero_shot", "bioclip", "paper") == [0.184, 0.042, 0.022, 0.010, 0.007, 0.005, 0.004]
    assert cells(frame, "table2", "standard", "supervised-vit-l-14", "paper") == [
        0.980,
        0.958,
        0.911,
        0.906,
        0.889,
        0.882,
        0.874,
    ]
    assert cells(frame, "table3", "five_shot", "pz-vit-l-14-bioclip2", "paper") == [
        0.646,
        0.411,
        0.295,
        0.269,
        0.256,
        0.244,
        0.226,
    ]
    # The paper prints the numbers of Table 3 under the caption of Table 7 a second time.
    paper3 = frame.filter(pl.col("table") == "table3")["paper"].to_list()
    assert frame.filter(pl.col("table") == "table7")["paper"].to_list() == paper3
    assert reference.TABLE_7 == reference.TABLE_3


# ----------------------------------------------------------------------------------------
# Where a cell comes from
# ----------------------------------------------------------------------------------------


def test_a_cell_is_the_f1_of_its_table_s_set_and_setting(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    assert cells(frame, "table2", "zero_shot", "bioclip") == pytest.approx([0.300, 0.301, 0.302, 0.303, 0.304, 0.305, 0.306])
    assert cells(frame, "table2", "one_shot", "bioclip") == pytest.approx([0.400, 0.401, 0.402, 0.403, 0.404, 0.405, 0.406])
    assert cells(frame, "table2", "five_shot", "bioclip") == pytest.approx([0.500, 0.501, 0.502, 0.503, 0.504, 0.505, 0.506])
    # Table 3 reads the unseen part of the hold-out, Table 7 all of it.
    assert cells(frame, "table3", "zero_shot", "bioclip") == pytest.approx([0.500 + 0.001 * rank for rank in range(7)])
    assert cells(frame, "table7", "zero_shot", "bioclip") == pytest.approx([0.400 + 0.001 * rank for rank in range(7)])
    assert cells(frame, "table7", "five_shot", "bioclip") == pytest.approx([0.600 + 0.001 * rank for rank in range(7)])


def test_the_standard_cell_of_a_clip_model_is_its_zero_shot_score(evaluated):
    """Table 2 lists the CLIP models trained on Planktonzilla under "standard classification"
    with their zero-shot predictions; a classifier is there with its own."""
    frame = results.comparison(results.load_scores(evaluated))

    assert cells(frame, "table2", "standard", "pz-vit-b-16-openai") == pytest.approx(
        [0.600 + 0.001 * rank for rank in range(7)]
    )
    assert cells(frame, "table2", "standard", "supervised-vit-b-16") == [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]


def test_measured_f1(evaluated):
    scores = results.load_scores(evaluated)

    assert results.measured_f1(None, "table2", "zero_shot") is None
    assert results.measured_f1(scores["bioclip"], "table2", "one_shot") == pytest.approx(
        (0.400, 0.401, 0.402, 0.403, 0.404, 0.405, 0.406)
    )
    assert results.measured_f1(scores["supervised-vit-b-16"], "table2", "standard") == (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    # A set the model was not evaluated on, a setting it does not have.
    assert results.measured_f1(scores["pz-vit-b-16-openai"], "table3", "zero_shot") is None
    assert results.measured_f1(scores["supervised-vit-b-16"], "table2", "zero_shot") is None
    assert results.measured_f1(scores["supervised-vit-b-16"], "table3", "standard") is None


def test_a_model_that_was_not_evaluated_has_empty_cells(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    assert cells(frame, "table2", "zero_shot", "bioclip2") == [None] * 7
    assert cells(frame, "table2", "zero_shot", "bioclip2", "difference") == [None] * 7
    assert cells(frame, "table3", "zero_shot", "pz-vit-b-16-openai") == [None] * 7
    assert cells(frame, "table2", "zero_shot", "bioclip2", "paper") == [0.287, 0.086, 0.046, 0.034, 0.020, 0.016, 0.013]


def test_the_difference_is_measured_minus_paper(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    # 0.300 against the paper's 0.184 at Kingdom, 0.306 against 0.004 at Species.
    difference = cells(frame, "table2", "zero_shot", "bioclip", "difference")
    assert difference[0] == pytest.approx(0.116) and difference[6] == pytest.approx(0.302)
    # 0.9 against 0.979 at Kingdom.
    assert cells(frame, "table2", "standard", "supervised-vit-b-16", "difference")[0] == pytest.approx(-0.079)


# ----------------------------------------------------------------------------------------
# Reading the scores files
# ----------------------------------------------------------------------------------------


def test_load_scores_reads_the_file_of_the_mode_and_average_asked_for(tmp_path):
    out = tmp_path / "evaluation"
    default = write_scores(out, "bioclip", {"test": clip_entry(0.3)})
    strict = write_scores(out, "bioclip", {"test": clip_entry(0.7)}, name="scores_strict_pooled.json")
    write_scores(out, "bioclip2", {"test": clip_entry(0.5)}, name="scores_published_per_dataset.json")
    (out / "tables").mkdir()
    (out / "notes.txt").write_text("not a model", encoding="utf-8")

    assert results.load_scores(out) == {"bioclip": default}
    assert results.load_scores(out, mode="strict") == {"bioclip": strict}
    assert list(results.load_scores(out, average="per_dataset")) == ["bioclip2"]
    assert results.load_scores(out, mode="strict", average="per_dataset") == {}
    assert results.load_scores(tmp_path / "nowhere") == {}


def test_a_scores_file_that_was_cut_is_named_with_the_command_that_computes_it_again(evaluated):
    """The message was the parser's alone, "Expecting value: line 1 column 1 (char 0)", for any of the eight files."""
    damaged = evaluated / "pz-vit-b-16-openai" / "scores.json"
    damaged.write_text(damaged.read_text(encoding="utf-8")[:200], encoding="utf-8")
    (damaged.parent / "embed.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        results.load_scores(evaluated)

    assert str(refused.value).startswith(f"{damaged} is not a whole JSON file (")
    assert f"`pz_paper score --model pz-vit-b-16-openai --out {evaluated}`" in str(refused.value)
    # Other scores of the same models are read as before.
    assert results.load_scores(evaluated, mode="strict") == {}
    # Those of another mode and average are computed with these options.
    (damaged.parent / "scores_strict_per_dataset.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"scores_strict_per_dataset\.json is not a whole JSON file") as refused:
        results.load_scores(evaluated, mode="strict", average="per_dataset")
    options = f"--mode strict --average per_dataset --out {evaluated}"
    assert f"`pz_paper score --model pz-vit-b-16-openai {options}`" in str(refused.value)


def test_a_model_that_is_not_in_the_paper_has_no_row(evaluated):
    write_scores(evaluated, "my-clip", {"test": clip_entry(0.1)})

    scores = results.load_scores(evaluated)
    frame = results.comparison(scores)

    assert "my-clip" in scores
    assert "my-clip" not in frame["model"].to_list() and frame.height == 336


# ----------------------------------------------------------------------------------------
# The tables as files
# ----------------------------------------------------------------------------------------


def test_wide_table_has_a_row_per_setting_and_model_and_a_column_per_rank(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    table2 = results.wide_table(frame, "table2")
    assert table2.columns == ["setting", "model", "label", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
    assert table2.height == 12 and results.wide_table(frame, "table3").height == 18
    assert table2["model"].to_list() == BASELINES * 3 + TRAINED
    first = table2.row(0, named=True)
    assert (first["setting"], first["model"], first["label"]) == ("zero_shot", "bioclip", "ViT-B/16 (BioCLIP)")
    assert [first[rank] for rank in RANKS] == pytest.approx([0.300, 0.301, 0.302, 0.303, 0.304, 0.305, 0.306])
    assert table2.row(1, named=True)["Kingdom"] is None

    paper = results.wide_table(frame, "table2", "paper")
    assert [paper.row(11, named=True)[rank] for rank in RANKS] == [0.980, 0.958, 0.911, 0.906, 0.889, 0.882, 0.874]


def test_markdown_puts_the_paper_s_value_beside_each_measured_one(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    lines = results.to_markdown(frame, "table2").splitlines()

    assert lines[0] == "### Table 2: in-domain test split"
    assert lines[2] == "| Setting | Model | Kingdom | Phylum | Class | Order | Family | Genus | Species |"
    assert lines[3] == "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    assert lines[4] == (
        "| Zero-shot | ViT-B/16 (BioCLIP) | 0.300 (0.184) | 0.301 (0.042) | 0.302 (0.022) | 0.303 (0.010) | "
        "0.304 (0.007) | 0.305 (0.005) | 0.306 (0.004) |"
    )
    # Not evaluated: a dash, and the value to reproduce.
    assert lines[5] == (
        "| Zero-shot | ViT-L/14 (BioCLIP2) | — (0.287) | — (0.086) | — (0.046) | — (0.034) | "
        "— (0.020) | — (0.016) | — (0.013) |"
    )
    # Bold: the best the paper prints for the backbone. Not every model of the table is evaluated, so none of the measured.
    assert lines[12].startswith(
        "| Standard | ViT-B/16 supervised classifier (OpenAI + Planktonzilla-17M) | 0.900 (**0.979**) | 0.800 (**0.954**) |"
    )
    assert len(lines) == 4 + 12
    assert [line.split(" | ")[0] for line in lines[4:]] == ["| Zero-shot"] * 2 + ["| One-shot"] * 2 + ["| Five-shot"] * 2 + [
        "| Standard"
    ] * 6
    assert "†" not in "\n".join(lines)


def test_markdown_of_table_7_says_what_its_paper_column_is(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    table7, table3 = results.to_markdown(frame, "table7"), results.to_markdown(frame, "table3")

    assert table7.splitlines()[0] == "### Table 7: held-out sources, all samples"
    assert "The paper's values here are those it prints for Table 3" in table7
    assert table3.splitlines()[0] == "### Table 3: held-out sources, unseen classes"
    assert "those it prints for Table 3" not in table3
    assert "| Zero-shot | ViT-B/16 (BioCLIP) | 0.400 (0.346) |" in table7
    assert "| Zero-shot | ViT-B/16 (BioCLIP) | 0.500 (0.346) |" in table3


def test_latex_lays_the_measured_values_out_as_the_paper_does(evaluated):
    frame = results.comparison(results.load_scores(evaluated))

    lines = results.to_latex(frame, "table2").splitlines()

    assert lines[:3] == [
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Setting & Model & Kingdom & Phylum & Class & Order & Family & Genus & Species \\\\",
    ]
    assert lines[-2:] == ["\\bottomrule", "\\end{tabular}"]
    assert lines.count("\\midrule") == 4
    rows = [line for line in lines[3:-2] if line != "\\midrule"]
    assert len(rows) == 12 and all(row.count("&") == 8 and row.endswith(" \\\\") for row in rows)
    assert rows[0] == "Zero-shot & ViT-B/16 (BioCLIP) & 0.300 & 0.301 & 0.302 & 0.303 & 0.304 & 0.305 & 0.306 \\\\"
    # The setting is named once, on its first row; a model without scores has dashes.
    assert rows[1] == " & ViT-L/14 (BioCLIP2) & -- & -- & -- & -- & -- & -- & -- \\\\"
    assert [row.split(" & ")[0] for row in rows] == [
        "Zero-shot",
        "",
        "One-shot",
        "",
        "Five-shot",
        "",
        "Standard",
        "",
        "",
        "",
        "",
        "",
    ]
    assert "dagger" not in "\n".join(lines)


# What the PDF of the paper (arXiv v1) prints in a bold font: the model of each setting and backbone, and at which ranks.
ALL_RANKS = list(RANKS)
PAPER_BOLD_TABLE_2 = {("standard", "supervised-vit-b-16"): ALL_RANKS, ("standard", "supervised-vit-l-14"): ALL_RANKS}
PAPER_BOLD_TABLE_3 = {
    ("zero_shot", "pz-vit-b-16-openai"): ALL_RANKS,
    ("zero_shot", "pz-vit-l-14-laion2b"): ["Kingdom", "Phylum", "Class", "Family"],
    ("zero_shot", "pz-vit-l-14-bioclip2"): ["Order", "Family", "Genus", "Species"],  # Family: 0.089 for both
    ("one_shot", "pz-vit-b-16-openai"): ALL_RANKS,
    ("one_shot", "pz-vit-l-14-laion2b"): ["Kingdom"],
    ("one_shot", "pz-vit-l-14-bioclip2"): ALL_RANKS[1:],
    ("five_shot", "pz-vit-b-16-openai"): ALL_RANKS,
    ("five_shot", "pz-vit-l-14-laion2b"): ["Kingdom"],
    ("five_shot", "pz-vit-l-14-bioclip2"): ALL_RANKS[1:],
}


def bold_cells(rows: dict) -> set[tuple[str, str, str]]:
    return {(setting, model, rank) for (setting, model), ranks in rows.items() for rank in ranks}


def scores_of(values: dict, sets: list[str]) -> dict[str, dict]:
    """Scores files whose cells are ``values``, a table as reference.py holds it: ``{model: scores}``."""
    found: dict[str, dict] = {}
    for setting, models in values.items():
        for model, row in models.items():
            entry = found.setdefault(model, {"kind": MODEL_BY_KEY[model].kind, "partial": False, "sets": {}})
            name = setting if setting != "standard" or entry["kind"] == "classifier" else "zero_shot"
            for evaluated_set in sets:
                entry["sets"].setdefault(evaluated_set, {})[name] = per_rank(row)
    return found


def test_the_rule_of_the_bold_gives_the_bold_of_the_paper(tmp_path):
    frame = results.comparison(results.load_scores(tmp_path))  # nothing evaluated

    assert results.best_cells(frame, "table2", "paper") == bold_cells(PAPER_BOLD_TABLE_2)
    assert results.best_cells(frame, "table3", "paper") == bold_cells(PAPER_BOLD_TABLE_3)
    assert results.best_cells(frame, "table7", "paper") == bold_cells(PAPER_BOLD_TABLE_3)
    assert [len(bold_cells(rows)) for rows in (PAPER_BOLD_TABLE_2, PAPER_BOLD_TABLE_3)] == [14, 43]
    # Nothing was measured: nothing measured is the best.
    assert all(results.best_cells(frame, table) == set() for table in reference.TABLES)


def test_the_best_measured_values_are_in_bold_in_both_forms():
    """Scores of its own for each table, so that the bold follows what was measured and not what the paper prints."""
    held_out = {setting: dict(models) for setting, models in reference.TABLE_3.items()}
    held_out["zero_shot"]["bioclip"] = (0.5, *held_out["zero_shot"]["bioclip"][1:])
    # The three decimals decide: 0.10041 prints as the 0.100 of the best, and 0.0996 as well.
    laion = held_out["zero_shot"]["pz-vit-l-14-laion2b"]
    held_out["zero_shot"]["pz-vit-l-14-laion2b"] = (*laion[:3], 0.0996, *laion[4:])
    held_out["zero_shot"]["pz-vit-l-14-bioclip2"] = (0.391, 0.206, 0.123, 0.10041, 0.089, 0.080, 0.070)
    frame = results.comparison(scores_of(held_out, ["holdout_unseen", "holdout"]))

    expected = bold_cells(PAPER_BOLD_TABLE_3) | {
        ("zero_shot", "pz-vit-l-14-laion2b", "Order"),
        ("zero_shot", "bioclip", "Kingdom"),
    }
    expected -= {("zero_shot", "pz-vit-b-16-openai", "Kingdom")}
    assert results.best_cells(frame, "table3") == results.best_cells(frame, "table7") == expected
    assert results.best_cells(frame, "table2") == set(), "nothing of the test split was measured"

    markdown = results.to_markdown(frame, "table3").splitlines()
    assert markdown[4].startswith("| Zero-shot | ViT-B/16 (BioCLIP) | **0.500** (0.346) | 0.102 (0.102) |")
    assert markdown[6].startswith(
        "| Zero-shot | ViT-B/16 (OpenAI + Planktonzilla-17M) | 0.408 (**0.408**) | **0.204** (**0.204**) |"
    )
    assert "| **0.132** (**0.132**) | **0.100** (0.098) |" in markdown[8]
    latex = results.to_latex(frame, "table3").splitlines()
    assert latex[4] == "Zero-shot & ViT-B/16 (BioCLIP) & \\textbf{0.500} & 0.102 & 0.032 & 0.018 & 0.013 & 0.011 & 0.010 \\\\"
    assert "\n".join(latex).count("\\textbf{") == len(expected) == 44


def test_the_bold_of_table_2_is_the_best_of_a_backbone_over_the_whole_table():
    in_domain = {setting: dict(models) for setting, models in reference.TABLE_2.items()}
    in_domain["five_shot"]["bioclip"] = (0.99, *in_domain["five_shot"]["bioclip"][1:])
    frame = results.comparison(scores_of(in_domain, ["test"]))

    expected = bold_cells(PAPER_BOLD_TABLE_2) - {("standard", "supervised-vit-b-16", "Kingdom")}
    assert results.best_cells(frame, "table2") == expected | {("five_shot", "bioclip", "Kingdom")}


@pytest.mark.parametrize("incomplete", ["absent", "partial"])
def test_nothing_is_the_best_among_models_that_were_not_all_evaluated(incomplete):
    scores = scores_of(reference.TABLE_3, ["holdout_unseen"])
    if incomplete == "absent":
        del scores["pz-vit-l-14-laion2b"]
    else:
        scores["pz-vit-l-14-laion2b"]["partial"] = True
    frame = results.comparison(scores)

    # The other backbone is whole, and keeps its bold.
    assert results.best_cells(frame, "table3") == {
        cell for cell in bold_cells(PAPER_BOLD_TABLE_3) if MODEL_BY_KEY[cell[1]].backbone == "ViT-B/16"
    }
    assert results.best_cells(frame, "table3", "paper") == bold_cells(PAPER_BOLD_TABLE_3)


def test_a_partial_run_is_marked_in_every_form_of_the_table(tmp_path):
    out = tmp_path / "evaluation"
    write_scores(out, "bioclip", {"test": clip_entry(0.3)}, partial=True)
    write_scores(out, "bioclip2", {"test": clip_entry(0.4)})
    frame = results.comparison(results.load_scores(out))

    assert set(frame.filter(pl.col("partial"))["model"].to_list()) == {"bioclip"}
    markdown = results.to_markdown(frame, "table2")
    assert "| Zero-shot | ViT-B/16 (BioCLIP) † | 0.300 (0.184) |" in markdown
    assert "| Zero-shot | ViT-L/14 (BioCLIP2) | 0.400 (0.287) |" in markdown
    assert markdown.splitlines()[-1] == (
        "† computed on a part of the data (a run limited to its first images, or splits that were not copied whole): "
        "not comparable with the paper."
    )
    latex = results.to_latex(frame, "table2").splitlines()
    # A comment above the table says what the dagger is; the table itself starts on the next line.
    assert latex[0].startswith("% $^{\\dagger}$ computed on a part of the data") and latex[1] == "\\begin{tabular}{llrrrrrrr}"
    assert latex[5].startswith("Zero-shot & ViT-B/16 (BioCLIP)$^{\\dagger}$ & 0.300 &")
    assert latex[6].startswith(" & ViT-L/14 (BioCLIP2) & 0.400 &")
    assert sum("dagger" in line for line in latex) == 1 + 3, "the comment, and the three rows of the partial model"
    by_table = {row["table"]: row for row in results.summary(frame).iter_rows(named=True)}
    assert by_table["table2"]["partial"] is True


# ----------------------------------------------------------------------------------------
# How far from the paper
# ----------------------------------------------------------------------------------------


def test_summary_counts_the_cells_that_print_the_paper_s_three_decimals(tmp_path):
    """BioCLIP 2 zero-shot on the test split, against the paper's 0.287 0.086 0.046 0.034 0.020 0.016 0.013:
    two cells exact, two within half a unit of the third decimal, three further away."""
    out = tmp_path / "evaluation"
    measured = [0.287, 0.086, 0.0464, 0.0336, 0.0206, 0.017, 0.113]
    write_scores(out, "bioclip2", {"test": {"zero_shot": per_rank(measured)}})

    frame = results.comparison(results.load_scores(out))
    by_table = {row["table"]: row for row in results.summary(frame).iter_rows(named=True)}

    assert list(by_table) == ["table2", "table3", "table7"]
    table2 = by_table["table2"]
    assert (table2["cells"], table2["evaluated"], table2["equal_to_3_decimals"]) == (84, 7, 4)
    # |differences|: 0, 0, 0.0004, 0.0004, 0.0006, 0.001, 0.1
    assert table2["mean_abs_difference"] == pytest.approx((0.0004 + 0.0004 + 0.0006 + 0.001 + 0.1) / 7)
    assert table2["max_abs_difference"] == pytest.approx(0.1)
    assert table2["partial"] is False
    for table in ("table3", "table7"):
        row = by_table[table]
        assert (row["cells"], row["evaluated"], row["equal_to_3_decimals"]) == (126, 0, 0)
        assert row["mean_abs_difference"] is None and row["max_abs_difference"] is None


def test_scores_equal_to_the_paper_s_are_all_counted(tmp_path):
    out = tmp_path / "evaluation"
    for key in BASELINES:
        sets = {
            "test": {
                "zero_shot": per_rank(reference.TABLE_2["zero_shot"][key]),
                "one_shot": few_shot(reference.TABLE_2["one_shot"][key], 1),
                "five_shot": few_shot(reference.TABLE_2["five_shot"][key], 5),
            }
        }
        write_scores(out, key, sets)

    by_table = {
        row["table"]: row for row in results.summary(results.comparison(results.load_scores(out))).iter_rows(named=True)
    }

    assert (by_table["table2"]["evaluated"], by_table["table2"]["equal_to_3_decimals"]) == (42, 42)
    assert by_table["table2"]["max_abs_difference"] == 0.0


# ----------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------


def test_write_tables_writes_every_table_in_three_forms(evaluated):
    out = results.write_tables(evaluated)

    assert out == evaluated / "tables"
    assert sorted(path.name for path in out.iterdir()) == [
        "comparison.csv",
        "summary.csv",
        "table2.csv",
        "table2.md",
        "table2.tex",
        "table3.csv",
        "table3.md",
        "table3.tex",
        "table7.csv",
        "table7.md",
        "table7.tex",
    ]
    frame = results.comparison(results.load_scores(evaluated))
    assert (out / "table2.md").read_text(encoding="utf-8") == results.to_markdown(frame, "table2")
    assert (out / "table7.tex").read_text(encoding="utf-8") == results.to_latex(frame, "table7")

    comparison = pl.read_csv(out / "comparison.csv")
    assert comparison.height == 336 and comparison.columns == frame.columns
    assert comparison["measured"].null_count() == 336 - (21 + 21 + 21 + 7 + 7)
    table2 = pl.read_csv(out / "table2.csv")
    assert table2.height == 12 and table2.columns[3:] == list(RANKS)
    assert table2.filter(pl.col("model") == "supervised-vit-b-16")["Species"].to_list() == [0.3]
    summary = pl.read_csv(out / "summary.csv")
    assert summary.columns == [
        "table",
        "cells",
        "evaluated",
        "mean_abs_difference",
        "max_abs_difference",
        "equal_to_3_decimals",
        "partial",
    ]
    assert dict(zip(summary["table"].to_list(), summary["evaluated"].to_list(), strict=True)) == {
        "table2": 35,
        "table3": 21,
        "table7": 21,
    }
    # Writing the tables again changes nothing, and they are not taken for a model.
    again = results.write_tables(evaluated)
    assert (again / "comparison.csv").read_text(encoding="utf-8") == frame.write_csv()


def test_write_tables_says_which_rows_stay_empty_and_why(evaluated, caplog):
    """A model without scores is not evaluated; one scored on the test split alone lacks the hold-out tables only."""
    with caplog.at_level("INFO", logger="planktonzilla.paper.results"):
        results.write_tables(evaluated)

    said = [record.getMessage() for record in caplog.records]
    (not_evaluated,) = [line for line in said if line.startswith("Not evaluated yet")]
    listed = not_evaluated.removeprefix("Not evaluated yet (empty rows): ").removesuffix(".").split(", ")
    assert listed == sorted(set(MODEL_BY_KEY) - {"bioclip", "pz-vit-b-16-openai", "supervised-vit-b-16"})
    # Scored on the test split and not on the hold-out: evaluated, and named with the two tables it has no row of.
    for table in ("table3", "table7"):
        assert f"{results.TABLE_TITLES[table]}: no scores of pz-vit-b-16-openai for it (empty rows)." in said
    assert not any(line.startswith(results.TABLE_TITLES["table2"]) for line in said)
    assert not any("supervised-vit-b-16" in line or "bioclip," in line for line in said[1:] if "no scores of" in line)


def test_write_tables_of_another_mode_reads_and_writes_apart(evaluated, tmp_path):
    write_scores(evaluated, "bioclip2", {"test": clip_entry(0.7)}, name="scores_strict_pooled.json")

    out = results.write_tables(evaluated, mode="strict")

    assert out == evaluated / "tables_strict_pooled"
    comparison = pl.read_csv(out / "comparison.csv")
    # Only the model scored in that mode: the default scores of the others are not mixed in.
    assert set(comparison.filter(pl.col("measured").is_not_null())["model"].to_list()) == {"bioclip2"}
    assert results.write_tables(evaluated, tmp_path / "elsewhere" / "tables") == tmp_path / "elsewhere" / "tables"
    assert (tmp_path / "elsewhere" / "tables" / "table3.md").exists()


def test_tables_of_scores_that_no_model_has_are_refused_with_the_command_that_computes_them(evaluated, tmp_path):
    """After an evaluation with the defaults, `--average per_dataset` found nothing and wrote three empty tables."""
    (evaluated / "bioclip" / "embed.json").write_text("{}", encoding="utf-8")  # embedded by `pz_paper embed`
    (evaluated / "pz-vit-b-16-openai" / "embed.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError) as refused:
        results.write_tables(evaluated, tmp_path / "tables", average="per_dataset")

    assert str(refused.value) == (
        f"No model in {evaluated} has scores for mode «published», average «per_dataset» "
        "(scores_published_per_dataset.json); 3 have other scores. The tables are printed from scores already computed: "
        f"`pz_paper score --model bioclip pz-vit-b-16-openai --average per_dataset --out {evaluated}` computes them from "
        "the stored features, without a GPU (with the --root or --data of the evaluation, if it was given one); what was "
        "scored from stored arrays (supervised-vit-b-16) has no source to average over. Then run this command again."
    )
    assert not (tmp_path / "tables").exists() and not (evaluated / "tables_published_per_dataset").exists()
    # The other mode of the same directory: stored arrays can be scored again in it.
    with pytest.raises(FileNotFoundError, match="has scores for mode «strict», average «pooled»") as refused:
        results.write_tables(evaluated, mode="strict")
    assert (
        f"`pz_paper score --model bioclip pz-vit-b-16-openai --mode strict --out {evaluated}` computes them from the stored "
        "features, without a GPU (with the --root or --data of the evaluation, if it was given one); what was scored from "
        "stored arrays (supervised-vit-b-16) is scored from them again by `pz_paper cached --cache <directory> --mode strict "
        f"--out {evaluated}` or, one model at a time, `pz_paper score-arrays --model <key> --predictions <file> --mode "
        f"strict --out {evaluated}`, with the --class-names that were given, if any, and with --features and "
        "--train-features for the one-shot and five-shot scores of a CLIP model."
    ) in str(refused.value)
    # Both options at once: the command has both.
    with pytest.raises(FileNotFoundError, match="has scores for mode «strict», average «per_dataset»") as refused:
        results.write_tables(evaluated, mode="strict", average="per_dataset")
    both = f"--mode strict --average per_dataset --out {evaluated}"
    assert f"`pz_paper score --model bioclip pz-vit-b-16-openai {both}` computes" in str(refused.value)
    # Scores of stored arrays alone cannot be averaged per source: no command is named, and none is to be run again.
    stored = tmp_path / "stored"
    classifier = {"samples": 100, "classes": 9, "datasets": {}, "standard": per_rank([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])}
    write_scores(stored, "supervised-vit-b-16", {"test": classifier})
    with pytest.raises(FileNotFoundError) as refused:
        results.write_tables(stored, average="per_dataset")
    assert str(refused.value).endswith(
        "The tables are printed from scores already computed: what was scored from stored arrays (supervised-vit-b-16) "
        "has no source to average over."
    )
    # And the default scores are asked for in the same way when only others exist.
    only_strict = tmp_path / "only_strict"
    write_scores(only_strict, "bioclip2", {"test": clip_entry(0.7)}, name="scores_strict_pooled.json")
    with pytest.raises(
        FileNotFoundError,
        match=r"\(scores\.json\); 1 have other scores.*`pz_paper cached --cache <directory> --out \S+` or, one model at a ",
    ):
        results.write_tables(only_strict)
    # A directory whose name the shell would split is quoted.
    spaced = tmp_path / "two words"
    write_scores(spaced, "bioclip2", {"test": clip_entry(0.7)})
    with pytest.raises(FileNotFoundError, match=f"`pz_paper cached --cache <directory> --mode strict --out '{spaced}'`"):
        results.write_tables(spaced, mode="strict")


def test_the_models_scored_with_other_options_are_named_apart_from_those_not_evaluated(evaluated, caplog):
    write_scores(evaluated, "bioclip2", {"test": clip_entry(0.7)}, name="scores_strict_pooled.json")
    (evaluated / "bioclip" / "embed.json").write_text("{}", encoding="utf-8")

    assert results.scored_otherwise(evaluated, mode="strict") == ["bioclip", "pz-vit-b-16-openai", "supervised-vit-b-16"]
    assert results.scored_otherwise(evaluated) == ["bioclip2"]
    assert results.scored_otherwise(evaluated / "nothing here") == []
    with caplog.at_level("INFO", logger="planktonzilla.paper.results"):
        results.write_tables(evaluated, mode="strict")

    said = [record.getMessage() for record in caplog.records]
    (not_evaluated,) = [line for line in said if line.startswith("Not evaluated yet")]
    for key in ("bioclip", "bioclip2", "pz-vit-b-16-openai", "supervised-vit-b-16"):
        assert key not in not_evaluated.removeprefix("Not evaluated yet (empty rows): ").removesuffix(".").split(", ")
    assert (
        "Scored with other options only (empty rows): bioclip, pz-vit-b-16-openai, supervised-vit-b-16. To have these "
        f"scores: `pz_paper score --model bioclip --mode strict --out {evaluated}` computes them from the stored features, "
        "without a GPU (with the --root or --data of the evaluation, if it was given one); what was scored from stored arrays "
        "(pz-vit-b-16-openai, supervised-vit-b-16) is scored from them again by `pz_paper cached --cache <directory> --mode "
        f"strict --out {evaluated}` or, one model at a time, `pz_paper score-arrays --model <key> --predictions <file> --mode "
        f"strict --out {evaluated}`, with the --class-names that were given, if any, and with --features and "
        "--train-features for the one-shot and five-shot scores of a CLIP model."
    ) in said


def test_a_model_with_some_of_its_rows_is_said_to_lack_the_others(evaluated, caplog):
    """A baseline scored from its predictions without its features has the zero-shot row: «no scores of it» was untrue."""
    zero_shot = {name: value for name, value in clip_entry(0.7).items() if name not in ("one_shot", "five_shot")}
    write_scores(evaluated, "bioclip2", {"test": zero_shot})

    with caplog.at_level("INFO", logger="planktonzilla.paper.results"):
        results.write_tables(evaluated)

    said = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Table")]
    assert said == [
        f"Tables written to {evaluated / 'tables'} from 4 evaluated model(s).",
        "Table 2: in-domain test split: no scores for some rows of bioclip2 (one-shot, five-shot).",
        "Table 3: held-out sources, unseen classes: no scores of bioclip2, pz-vit-b-16-openai for it (empty rows).",
        "Table 7: held-out sources, all samples: no scores of bioclip2, pz-vit-b-16-openai for it (empty rows).",
    ]


def test_a_model_of_ones_own_is_said_to_be_in_none_of_the_tables(evaluated, tmp_path, caplog):
    """Its scores counted as those of an evaluated model, and `pz_paper cached`, which refuses it, was named to fill its row."""
    write_scores(evaluated, "my-own", {"test": clip_entry(0.7)})
    write_scores(evaluated, "my-other", {"test": clip_entry(0.7)}, name="scores_strict_pooled.json")

    with caplog.at_level("INFO", logger="planktonzilla.paper.results"):
        out = results.write_tables(evaluated)

    said = [record.getMessage() for record in caplog.records]
    assert f"Tables written to {out} from 3 evaluated model(s)." in said
    assert (
        "Scored, and in none of the tables, which have the paper's 8 models: my-other, my-own. "
        f"Their scores are in {evaluated}, in a directory for each."
    ) in said
    assert not any("my-o" in line for line in said if "in none of the tables" not in line)
    assert "my-o" not in (out / "comparison.csv").read_text(encoding="utf-8")
    # In another mode, scores of such a model alone do not stand for those of the paper's models.
    with pytest.raises(FileNotFoundError, match=r"has scores for mode «strict», average «pooled» .*; 3 have other scores\."):
        results.write_tables(evaluated, mode="strict")
    # And the arrays of one are scored one model at a time: `pz_paper cached` knows the files of the paper's models. What
    # another model is has to be said: `score-arrays` refuses it otherwise. Without the class names it was scored with it
    # would be scored with the paper's, where they are at hand, and in silence.
    way = results.how_to_score(evaluated, ["my-own", "supervised-vit-b-16"], mode="published", average="pooled")
    assert way == (
        "what was scored from stored arrays (my-own, supervised-vit-b-16) is scored from them again by "
        "`pz_paper score-arrays --model <key> --kind <clip or classifier> --predictions <file> --out "
        f"{evaluated}`, with the --class-names that were given, if any, and with --features and --train-features for the "
        "one-shot and five-shot scores of a CLIP model."
    )


def test_tables_of_nothing_are_all_dashes(tmp_path):
    out = results.write_tables(tmp_path / "empty", tmp_path / "tables")

    comparison = pl.read_csv(out / "comparison.csv")
    assert comparison.height == 336 and comparison["measured"].null_count() == 336
    assert "0." not in (out / "table2.tex").read_text(encoding="utf-8")
    rows = [
        line for line in (out / "table3.md").read_text(encoding="utf-8").splitlines() if line.startswith("| ") and "—" in line
    ]
    assert len(rows) == 18 and all(row.count("—") == 7 for row in rows)
