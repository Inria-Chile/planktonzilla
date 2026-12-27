"""
(c) Inria

Tables 2, 3 and 7, from the scores of the evaluated models, beside the values the paper prints.

A table is a list of settings, each with its models, each with the Macro-F1 at the seven
taxonomic ranks:

Table 2 (in-domain test split)
    zero-, one- and five-shot for the two baselines (BioCLIP, BioCLIP 2), and "standard" for
    the six models trained on Planktonzilla: for a CLIP model its zero-shot prediction, for a
    supervised classifier its largest logit.
Table 3 (held-out sources, classes without a training image)
    zero-, one- and five-shot for the six CLIP models.
Table 7 (held-out sources, all their images; Appendix C)
    the same three settings. The paper prints the numbers of Table 3 under this caption a
    second time, so the "paper" column of this table is not a reference to compare with.

Rows and their order are those of the paper (:mod:`planktonzilla.paper.reference`). A model
that has not been evaluated has an empty row: the table says what is still to be run. The best
values are in bold, by the rule of the paper (:func:`best_cells`).
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path

import polars as pl

from planktonzilla.paper import reference
from planktonzilla.paper.constants import MODEL_BY_KEY, RANKS, SPLIT_HOLDOUT, SPLIT_HOLDOUT_UNSEEN, SPLIT_TEST
from planktonzilla.paper.evaluation import DEFAULT_EVALUATION_DIR, EMBED_FILE, scores_file
from planktonzilla.paper.files import read_json
from planktonzilla.paper.taxonomic_metrics import f1_row
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# Table -> the evaluated set its scores are read from.
TABLE_SETS = {"table2": SPLIT_TEST, "table3": SPLIT_HOLDOUT_UNSEEN, "table7": SPLIT_HOLDOUT}
TABLE_TITLES = {
    "table2": "Table 2: in-domain test split",
    "table3": "Table 3: held-out sources, unseen classes",
    "table7": "Table 7: held-out sources, all samples",
}
SETTING_TITLES = {"zero_shot": "Zero-shot", "one_shot": "One-shot", "five_shot": "Five-shot", "standard": "Standard"}
COMPARISON_FILE = "comparison.csv"
# Said under every table that has a row of a run marked partial (planktonzilla.paper.evaluation).
PARTIAL_NOTE = (
    "computed on a part of the data (a run limited to its first images, or splits that were not copied whole): "
    "not comparable with the paper."
)


def load_scores(
    evaluation_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR, *, mode: str = "published", average: str = "pooled"
) -> dict:
    """The scores of every evaluated model: ``{model key: content of its scores file}``.

    Raises:
        ValueError: A scores file is not whole (a copy that was cut, for instance). The message
            names it and the command that computes it again.
    """
    name = scores_file(mode, average)
    found = {}
    for path in sorted(Path(evaluation_dir).glob(f"*/{name}")):
        try:
            found[path.parent.name] = read_json(path)
        except ValueError as error:
            way = how_to_score(evaluation_dir, [path.parent.name], mode=mode, average=average)
            raise ValueError(f"{error} To have these scores again: {way}") from error
    return found


def scored_otherwise(
    evaluation_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR, *, mode: str = "published", average: str = "pooled"
) -> list[str]:
    """The models that have scores in ``evaluation_dir``, and none of this (mode, average)."""
    directory = Path(evaluation_dir)
    scored = {path.parent.name for path in directory.glob("*/scores*.json")}
    return sorted(scored - {path.parent.name for path in directory.glob(f"*/{scores_file(mode, average)}")})


def how_to_score(evaluation_dir: str | os.PathLike, models: list[str], *, mode: str, average: str) -> str:
    """The commands that compute the scores of a (mode, average) for models that lack them.

    A model that was embedded (it has the record of ``pz_paper embed``) is scored again from
    its stored features. One that was scored from arrays someone stored has only those arrays
    to be scored from, and they name no source to average over; ``pz_paper cached`` knows the
    files of the paper's models alone. ``--out`` is ``evaluation_dir``: without it the commands
    read and write their own default directory, not the one asked about.
    """
    options = ("" if mode == "published" else f" --mode {mode}") + ("" if average == "pooled" else f" --average {average}")
    options += f" --out {shlex.quote(os.fspath(evaluation_dir))}"
    embedded = [key for key in models if (Path(evaluation_dir) / key / EMBED_FILE).exists()]
    stored = [key for key in models if key not in embedded]
    ways = []
    if embedded:
        ways.append(
            f"`pz_paper score --model {' '.join(embedded)}{options}` computes them from the stored features, without a GPU "
            "(with the --root or --data of the evaluation, if it was given one)"
        )
    if stored and average == "pooled":
        papers = set(stored) <= set(MODEL_BY_KEY)  # of another model the command has to be told what it is
        together = f"`pz_paper cached --cache <directory>{options}` or, one model at a time, "
        kind = "" if papers else " --kind <clip or classifier>"
        ways.append(
            f"what was scored from stored arrays ({', '.join(stored)}) is scored from them again by "
            + (together if papers else "")
            + f"`pz_paper score-arrays --model <key>{kind} --predictions <file>{options}`, with the --class-names that "
            "were given, if any, and with --features and --train-features for the one-shot and five-shot scores of a CLIP model"
        )
    elif stored:
        ways.append(f"what was scored from stored arrays ({', '.join(stored)}) has no source to average over")
    return "; ".join(ways) + "."


def measured_f1(scores: dict | None, table: str, setting: str) -> tuple[float, ...] | None:
    """The seven Macro-F1 values a model has for one setting of one table (``None`` if not evaluated)."""
    if scores is None:
        return None
    entry = scores.get("sets", {}).get(TABLE_SETS[table])
    if entry is None:
        return None
    if setting == "standard":
        # What "standard" means depends on the model: a classifier's own prediction, a CLIP
        # model's zero-shot prediction.
        setting = "standard" if scores["kind"] == "classifier" else "zero_shot"
    result = entry.get(setting)
    if result is None:
        return None
    return f1_row(result.get("scores", result))


def comparison(scores_by_model: dict) -> pl.DataFrame:
    """Every cell of the three tables: measured, paper and their difference.

    Returns:
        One row per (table, setting, model, rank), in the paper's order.
    """
    rows = []
    for table, settings in reference.TABLES.items():
        for setting, models in settings.items():
            for key, paper in models.items():
                scores = scores_by_model.get(key)
                measured = measured_f1(scores, table, setting)
                for position, rank in enumerate(RANKS):
                    value = None if measured is None else measured[position]
                    rows.append(
                        {
                            "table": table,
                            "setting": setting,
                            "model": key,
                            "label": MODEL_BY_KEY[key].label,
                            "rank": rank,
                            "measured": value,
                            "paper": paper[position],
                            "difference": None if value is None else value - paper[position],
                            "partial": bool(scores and scores.get("partial")),
                        }
                    )
    schema = {
        "table": pl.String,
        "setting": pl.String,
        "model": pl.String,
        "label": pl.String,
        "rank": pl.String,
        "measured": pl.Float64,
        "paper": pl.Float64,
        "difference": pl.Float64,
        "partial": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def wide_table(frame: pl.DataFrame, table: str, column: str = "measured") -> pl.DataFrame:
    """One table in the paper's layout: a row per (setting, model), a column per rank."""
    part = frame.filter(pl.col("table") == table)
    wide = part.pivot(on="rank", index=["setting", "model", "label"], values=column, maintain_order=True)
    return wide.select("setting", "model", "label", *RANKS)


def best_cells(frame: pl.DataFrame, table: str, column: str = "measured") -> set[tuple[str, str, str]]:
    """The cells of a table that are in bold, as (setting, model, rank).

    "Best results per backbone size are highlighted in bold", say the captions of Tables 3 and
    7: at each rank the best of the models of a backbone, within a setting. The bold of Table 2,
    which its caption does not explain, is the same with its four settings taken together. Two
    values that print the same three decimals are both bold, as in the paper.

    The best of some of the models is not the best result: where one of the models that are
    compared has no value yet, or a value of a partial run, none is marked.

    Args:
        frame: The table of :func:`comparison`.
        table: ``table2``, ``table3`` or ``table7``.
        column: ``measured``, or ``paper`` for the bold the paper itself prints.
    """
    compared: dict[tuple, list[dict]] = {}
    for row in frame.filter(pl.col("table") == table).iter_rows(named=True):
        setting = None if table == "table2" else row["setting"]
        compared.setdefault((setting, MODEL_BY_KEY[row["model"]].backbone, row["rank"]), []).append(row)
    best = set()
    for rows in compared.values():
        if any(row[column] is None or (column == "measured" and row["partial"]) for row in rows):
            continue
        highest = max(round(row[column], 3) for row in rows)
        best |= {(row["setting"], row["model"], row["rank"]) for row in rows if round(row[column], 3) == highest}
    return best


def to_markdown(frame: pl.DataFrame, table: str) -> str:
    """One table as Markdown; each cell is ``measured (paper)``, each of the two in bold where it is the best."""
    part = frame.filter(pl.col("table") == table)
    bold = {column: best_cells(frame, table, column) for column in ("measured", "paper")}

    def printed(row: dict, column: str) -> str:
        if row[column] is None:
            return "—"
        return f"**{row[column]:.3f}**" if (row["setting"], row["model"], row["rank"]) in bold[column] else f"{row[column]:.3f}"

    lines = [f"### {TABLE_TITLES[table]}", ""]
    if table == "table7":
        lines += ["The paper's values here are those it prints for Table 3 (see `planktonzilla.paper.results`).", ""]
    lines += ["| Setting | Model | " + " | ".join(RANKS) + " |", "| --- | --- | " + " | ".join(["---:"] * len(RANKS)) + " |"]
    for (setting, _model, label), group in part.group_by(["setting", "model", "label"], maintain_order=True):
        cells = [f"{printed(row, 'measured')} ({printed(row, 'paper')})" for row in group.iter_rows(named=True)]
        note = " †" if group["partial"].any() else ""
        lines.append(f"| {SETTING_TITLES[setting]} | {label}{note} | " + " | ".join(cells) + " |")
    if part["partial"].any():
        lines += ["", f"† {PARTIAL_NOTE}"]
    return "\n".join(lines) + "\n"


def to_latex(frame: pl.DataFrame, table: str) -> str:
    """One table as a LaTeX ``tabular`` (booktabs) of the measured values, laid out as in the paper, the best in bold.

    A row of a partial run carries a dagger, explained in a comment above the table: this is
    the file that gets pasted into a document, where such a row must not pass for a result.
    """
    part = frame.filter(pl.col("table") == table)
    best = best_cells(frame, table)
    lines = [f"% $^{{\\dagger}}$ {PARTIAL_NOTE}"] if part["partial"].any() else []
    lines += [
        "\\begin{tabular}{ll" + "r" * len(RANKS) + "}",
        "\\toprule",
        "Setting & Model & " + " & ".join(RANKS) + " \\\\",
    ]
    previous = None
    for (setting, model, label), group in part.group_by(["setting", "model", "label"], maintain_order=True):
        if setting != previous:
            lines.append("\\midrule")
        cells = []
        for rank, value in zip(group["rank"], group["measured"], strict=True):
            number = "--" if value is None else f"{value:.3f}"
            cells.append(f"\\textbf{{{number}}}" if (setting, model, rank) in best else number)
        first = SETTING_TITLES[setting] if setting != previous else ""
        note = "$^{\\dagger}$" if group["partial"].any() else ""
        lines.append(f"{first} & {label}{note} & " + " & ".join(cells) + " \\\\")
        previous = setting
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def summary(frame: pl.DataFrame) -> pl.DataFrame:
    """Per table: cells evaluated, and how far they are from the paper's."""
    return (
        frame.group_by("table", maintain_order=True)
        .agg(
            pl.len().alias("cells"),
            pl.col("measured").is_not_null().sum().alias("evaluated"),
            pl.col("difference").abs().mean().alias("mean_abs_difference"),
            pl.col("difference").abs().max().alias("max_abs_difference"),
            (pl.col("difference").abs() <= 0.0005).sum().alias("equal_to_3_decimals"),
            pl.col("partial").any().alias("partial"),
        )
        .sort("table")
    )


def write_tables(
    evaluation_dir: str | os.PathLike = DEFAULT_EVALUATION_DIR,
    out_dir: str | os.PathLike | None = None,
    *,
    mode: str = "published",
    average: str = "pooled",
) -> Path:
    """Write Tables 2, 3 and 7 from the scores found in ``evaluation_dir``.

    Args:
        evaluation_dir: Where ``pz_paper evaluate`` wrote.
        out_dir: Where to write; ``<evaluation_dir>/tables`` by default (``tables_<mode>_<average>``
            for a combination other than the default).
        mode: Which scores to read (see :mod:`planktonzilla.paper.evaluation`).
        average: Likewise.

    Returns:
        The output directory. It holds, per table, ``<table>.csv`` (measured), ``<table>.md``
        (measured beside the paper's) and ``<table>.tex``; ``comparison.csv``, every cell with
        both values; and ``summary.csv``.

    Raises:
        ValueError: A scores file is not whole (:func:`load_scores`).
        FileNotFoundError: No model has scores of this (mode, average) and some have others:
            the tables would be empty, as if nothing had been evaluated. The message names the
            command that computes the scores asked for. Nothing is written.
    """
    found = load_scores(evaluation_dir, mode=mode, average=average)
    # This function reads scores, it computes none: `--mode strict` after an evaluation with the defaults finds nothing.
    others = scored_otherwise(evaluation_dir, mode=mode, average=average)
    # A model of one's own can be scored; the tables have the rows of the paper's models.
    own = sorted({*found, *others} - set(MODEL_BY_KEY))
    scores = {key: found[key] for key in found if key not in own}
    others = [key for key in others if key not in own]
    if others and not scores:
        way = how_to_score(evaluation_dir, others, mode=mode, average=average)
        raise FileNotFoundError(
            f"No model in {evaluation_dir} has scores for mode «{mode}», average «{average}» "
            f"({scores_file(mode, average)}); {len(others)} have other scores. The tables are printed from scores "
            f"already computed: {way}" + (" Then run this command again." if "`pz_paper " in way else "")
        )
    frame = comparison(scores)
    if out_dir is None:
        suffix = "" if (mode, average) == ("published", "pooled") else f"_{mode}_{average}"
        out_dir = Path(evaluation_dir) / f"tables{suffix}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame.write_csv(out_dir / COMPARISON_FILE)
    summary(frame).write_csv(out_dir / "summary.csv")
    for table in reference.TABLES:
        wide_table(frame, table).write_csv(out_dir / f"{table}.csv")
        (out_dir / f"{table}.md").write_text(to_markdown(frame, table), encoding="utf-8")
        (out_dir / f"{table}.tex").write_text(to_latex(frame, table), encoding="utf-8")

    empty = frame.filter(pl.col("measured").is_null())
    missing = sorted(set(empty["model"].to_list()) - set(scores) - set(others))
    logger.info(f"Tables written to {out_dir} from {len(scores)} evaluated model(s).")
    if missing:
        logger.info(f"Not evaluated yet (empty rows): {', '.join(missing)}.")
    if others:
        logger.info(
            f"Scored with other options only (empty rows): {', '.join(others)}. To have these scores: "
            f"{how_to_score(evaluation_dir, others, mode=mode, average=average)}"
        )
    if own:
        logger.info(
            f"Scored, and in none of the tables, which have the paper's {len(MODEL_BY_KEY)} models: {', '.join(own)}. "
            f"Their scores are in {evaluation_dir}, in a directory for each."
        )
    # An evaluated model can lack rows. One scored on the test split alone, as from the arrays the
    # authors stored, has none in the two tables of the hold-out; without its features, no few-shot one.
    for table in reference.TABLES:
        settings: dict[str, list[str]] = {}
        for row in empty.filter((pl.col("table") == table) & pl.col("model").is_in(list(scores))).iter_rows(named=True):
            title = SETTING_TITLES[row["setting"]].lower()
            if title not in settings.setdefault(row["model"], []):
                settings[row["model"]].append(title)
        filled = set(frame.filter(pl.col("table") == table).drop_nulls("measured")["model"])
        without = sorted(set(settings) - filled)
        partly = [f"{key} ({', '.join(settings[key])})" for key in sorted(set(settings) & filled)]
        if without:
            logger.info(f"{TABLE_TITLES[table]}: no scores of {', '.join(without)} for it (empty rows).")
        if partly:
            logger.info(f"{TABLE_TITLES[table]}: no scores for some rows of {', '.join(partly)}.")
    return out_dir
