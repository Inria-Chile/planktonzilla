"""
(c) Inria

``pz_paper``: one command per element of the paper (arXiv:2606.00080).

    pz_paper metadata        a copy of the published dataset without its images (136 MB, not 91 GB)
    pz_paper stats           the counts of sections 2.1 and 2.2, Tables 1 and 8; Table 4 with the metadata copy
    pz_paper diversity       Eq. 1-5 and Figure 2
    pz_paper figure1         the world map of the sampling locations
    pz_paper figure3         the taxonomy tree
    pz_paper splits          section 3.1: which image is in which split (metadata only)
    pz_paper materialize     the images of the splits, as datasets the training and evaluation read
    pz_paper export-clip     WebDataset shards for the CLIP runs (pz_train_clip)
    pz_paper embed           run a model over the evaluated splits and store its outputs
    pz_paper score           per-rank Macro-F1 from the stored outputs
    pz_paper evaluate        embed, then score
    pz_paper tables          Tables 2, 3 and 7 beside the paper's numbers
    pz_paper score-arrays    scores from arrays the paper's notebook stored (one model)
    pz_paper cached          Table 2 from a directory of those arrays
    pz_paper figure4         the t-SNE map of the classifier's features
    pz_paper models          the models of the paper and where each comes from

Everything is read from and written under one directory, ``<repository>/data/paper`` unless
``--root`` or the environment variable ``PZ_PAPER_ROOT`` says otherwise, so that no command has to
be told where the one before it wrote. docs/REPRODUCING_THE_PAPER.md walks through them.

The statistics commands (``stats``, ``diversity``, ``figure3``) need only the number of images
of each label; when no metadata copy has been fetched they use the table shipped with the
package for the pinned revision and download nothing. Two results of ``stats`` are read from the
copy and left out without it: Table 4 and the availability of the geo-environmental variables.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from planktonzilla.paper.constants import (
    CLASSIFIER_MODEL_KEYS,
    CLIP_MODEL_KEYS,
    DATASET_REPO_ID,
    DATASET_REVISION,
    HELD_OUT_DATASETS,
    MODELS,
    SIMPLESHOT_SEEDS,
    SPLIT_SEED,
    ZERO_SHOT_PROMPT,
)
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

ROOT_ENV = "PZ_PAPER_ROOT"
DATA_ENV = "PZ_PAPER_DATA"  # also read by configs/dataset/planktonzilla_paper.yaml
MODEL_GROUPS = {"clip": CLIP_MODEL_KEYS, "classifiers": CLASSIFIER_MODEL_KEYS, "all": tuple(model.key for model in MODELS)}


def default_root() -> Path:
    """Where the commands read and write: ``$PZ_PAPER_ROOT``, else ``<repository>/data/paper``.

    Outside a checkout of the repository (an installed wheel) it is ``data/paper`` under the
    current directory, whatever project the environment it is installed in belongs to.
    """
    if os.environ.get(ROOT_ENV):
        return Path(os.environ[ROOT_ENV])
    try:
        import pyrootutils

        root = Path(pyrootutils.find_root(search_from=__file__, indicator=[".git", "pyproject.toml"])).resolve()
    except Exception:  # not in a checkout: whatever the failure, use the current directory
        return Path("data") / "paper"
    # A wheel installed in <project>/.venv finds the pyproject.toml of that project above it,
    # which is not this repository: the package is then not the one directly under the root.
    if Path(__file__).resolve().parents[2] != root:
        return Path("data") / "paper"
    return root / "data" / "paper"


class Layout:
    """The directories under the root, each overridable by its command's own option."""

    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root) if root else default_root()

    def metadata(self, source: str = DATASET_REPO_ID, revision: str | None = DATASET_REVISION) -> Path:
        """Where the metadata copy of ``source`` at ``revision`` is kept under the root."""
        from planktonzilla.paper.metadata import DEFAULT_ROOT, default_metadata_dir

        return self.root / default_metadata_dir(source, revision).relative_to(DEFAULT_ROOT)

    def find_metadata(self) -> Path:
        """The metadata copy a command uses when none is named.

        The only complete copy under the root if there is exactly one (whatever it is a copy
        of: this is what lets the commands chain after ``pz_paper metadata --source <dir>``);
        the pinned revision's place otherwise, which is also where a missing copy is fetched.
        Several copies and none of the pinned revision is ambiguous, and an error.
        """
        from planktonzilla.paper.metadata import read_info

        pinned = self.metadata()
        parent = self.root / "metadata"
        copies = (
            sorted(path for path in parent.iterdir() if read_info(path, missing_ok=True) is not None) if parent.is_dir() else []
        )
        if len(copies) == 1:
            return copies[0]
        if len(copies) > 1 and pinned not in copies:
            raise SystemExit(
                f"Several metadata copies in {parent} ({', '.join(path.name for path in copies)}): name one with --metadata."
            )
        return pinned

    @property
    def statistics(self) -> Path:
        return self.root / "statistics"

    @property
    def diversity(self) -> Path:
        return self.root / "diversity"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def splits(self) -> Path:
        return self.root / "splits"

    @property
    def experiment(self) -> Path:
        return Path(os.environ[DATA_ENV]) if os.environ.get(DATA_ENV) else self.root / "experiment"

    @property
    def clip(self) -> Path:
        return self.root / "clip"

    @property
    def evaluation(self) -> Path:
        return self.root / "evaluation"

    @property
    def cached(self) -> Path:
        return self.root / "evaluation_cached"


@contextlib.contextmanager
def _refusals():
    """End a command with the message of a refusal, not with a traceback.

    For what reads files the user names, or files an earlier command writes, for options that must
    fit them, and for a list of class names that, without a file, is fetched from a gated model.
    What is raised when one of them is missing, damaged, cannot be fetched or does not fit is an
    ``OSError`` or a ``ValueError`` whose message says what to give instead; the forty lines of
    traceback above it only hide it. The commands that read the published dataset, its images or a
    model keep the traceback: such an error can there come from an image, a library or the network.
    """
    try:
        yield
    except (OSError, ValueError) as error:
        raise SystemExit(str(error) or repr(error)) from error  # an error may have no text: not an exit without a word


def _class_counts(args: argparse.Namespace, layout: Layout):
    """The class-count table and the metadata copy it came from (``None`` for the shipped table)."""
    from planktonzilla.paper import metadata

    with _refusals():  # a directory named with --metadata that holds no copy, or a copy that is damaged
        if args.metadata is None and not getattr(args, "bundled", False):
            candidate = layout.find_metadata()
            if metadata.read_info(candidate, missing_ok=True) is not None:
                args.metadata = candidate
        if args.metadata is not None:
            return metadata.class_counts(args.metadata), Path(args.metadata)
    logger.info(
        f"Using the class counts shipped with the package ({DATASET_REPO_ID}@{DATASET_REVISION[:12]}); "
        "`pz_paper metadata` fetches a copy of the metadata to recompute them."
    )
    return metadata.bundled_class_counts(), None


def _metadata_dir(args: argparse.Namespace, layout: Layout) -> Path:
    """The metadata copy a command needs, fetched when it is missing (unless ``--offline``)."""
    from planktonzilla.paper import metadata

    with _refusals():  # there is no copy to read, or it is damaged
        directory = Path(args.metadata) if args.metadata else layout.find_metadata()
        if getattr(args, "offline", False):
            return metadata.ensure_metadata(directory, offline=True)
        absent = metadata.read_info(directory, missing_ok=True) is None
    if absent:
        logger.info(
            f"No metadata copy in {directory}: reading the columns of {DATASET_REPO_ID}@{DATASET_REVISION[:12]} "
            "other than the images (0.25 GB of its 91 GB go over the network, 136 MB are kept)."
        )
    return metadata.ensure_metadata(directory)


def _picture(path: str | os.PathLike) -> Path:
    """The file a picture asked for under ``path`` is written to.

    Matplotlib adds ``.png`` to a name without an extension: that is the name to print and to
    record. A directory, and an extension it knows no format for, are refused here, before anything
    is computed (the embedding of Figure 4 takes minutes).
    """
    from matplotlib.backend_bases import FigureCanvasBase

    path = Path(path)
    if path.is_dir():
        raise SystemExit(f"{path} is a directory: name the file the picture is written to, such as {path / 'figure.png'}.")
    if not path.suffix:
        return path.with_name(path.name + ".png")
    formats = FigureCanvasBase.get_supported_filetypes()
    if path.suffix[1:].lower() not in formats:
        raise SystemExit(
            f"{path}: a picture cannot be written as «{path.suffix}»; the formats are {', '.join(sorted(formats))}."
        )
    return path


# ----------------------------------------------------------------------------------------
# The dataset: sections 2.1 and 2.2, Tables 1, 4, 8, Figures 1, 2, 3
# ----------------------------------------------------------------------------------------


def cmd_metadata(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import metadata

    revision = None if os.path.isdir(args.source) else args.revision  # a local directory has no revision
    out = Path(args.out) if args.out else layout.metadata(args.source, revision)
    directory = metadata.fetch_metadata(out, args.source, revision, workers=args.workers)
    info = metadata.read_info(directory)
    origin = info.source + (f"@{metadata.short_revision(info.revision)}" if info.revision else "")
    print(f"{info.num_rows:,} rows of {origin} in {directory}")
    return 0


def cmd_stats(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import dataset_stats

    counts, metadata_dir = _class_counts(args, layout)
    if metadata_dir is None:
        logger.info(
            "Table 4 and the availability of the geo-environmental variables are read from a copy of the metadata "
            "(`pz_paper metadata`): left out."
        )
    report = dataset_stats.write_report(counts, args.out or layout.statistics, metadata_dir=metadata_dir)
    print(report.read_text(encoding="utf-8"))
    print(f"Written to {report.parent}")
    return 0


def cmd_diversity(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import diversity

    figure = None if args.no_figure else _picture(args.figure or layout.figures / "figure2.png")
    counts, _ = _class_counts(args, layout)
    out = Path(args.out) if args.out else layout.diversity
    long = diversity.paper_diversity(counts)
    written = diversity.write_tables(long, out)
    if figure is not None:
        diversity.plot_figure2(long, figure)
        written.append(figure)
    summary = out / "figure2_agreement_summary.csv"
    if summary.exists():
        print(summary.read_text(encoding="utf-8"))
    print("Written: " + ", ".join(str(path) for path in written))
    return 0


def cmd_figure1(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import world_map

    out = _picture(args.out or layout.figures / "figure1.png")
    directory = _metadata_dir(args, layout)
    with _refusals():  # a copy that lacks a shard, or holds a part of one
        locations = world_map.sample_locations(directory)
    out.parent.mkdir(parents=True, exist_ok=True)
    world_map.location_summary(locations).write_csv(out.with_name(out.stem + "_locations.csv"))
    world_map.plot_figure1(locations, out, basemap=not args.no_basemap, natural_earth_dir=args.natural_earth_dir)
    print(f"Figure 1 written to {out}")
    return 0


def cmd_figure3(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import taxonomy_tree

    out = _picture(args.out or layout.figures / "figure3.png")
    with _refusals():  # e.g. a file that is no taxonomy table, or images asked of one, which has none
        if args.table is not None:
            counts = taxonomy_tree.taxonomy_table(args.table or None)
        else:
            counts, _ = _class_counts(args, layout)
        out.parent.mkdir(parents=True, exist_ok=True)
        taxonomy_tree.plot_figure3(counts, out, weight=args.weight)
    print(f"Figure 3 written to {out}")
    return 0


# ----------------------------------------------------------------------------------------
# The experimental data: section 3.1
# ----------------------------------------------------------------------------------------


def cmd_splits(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import splits

    config = splits.SplitConfig(held_out=tuple(args.held_out), seed=args.seed, drop_unlabelled=not args.keep_unlabelled)
    directory = _metadata_dir(args, layout)
    with _refusals():  # a copy that lacks a shard, or holds a part of one
        manifest = splits.build_manifest(directory, config)
    out = splits.save_manifest(manifest, args.out or layout.splits)
    print(splits.describe(manifest))
    print(f"Manifest written to {out}")
    # A split that differs from the reference one of the pinned revision is an error of the
    # environment (another numpy or datasets), not a result: say so through the exit status.
    return 1 if splits.check_reference(manifest)[0] is False else 0


def cmd_materialize(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import experiment_data

    out = experiment_data.materialize(
        args.manifest or layout.splits,
        args.out or layout.experiment,
        source=args.source,
        revision=args.revision,
        splits=args.splits,
        workers=args.workers,
        max_shards=args.max_shards,
    )
    summary = experiment_data.read_summary(out)
    print(json.dumps({key: summary[key] for key in ("written", "complete", "source", "revision")}, indent=2))
    print(f"Datasets written to {out}")
    return 0


def cmd_export_clip(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import experiment_data

    report = experiment_data.export_clip_shards(
        args.data or layout.experiment,
        args.out or layout.clip,
        splits=args.splits,
        shard_size=args.shard_size,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2))
    print("Hydra override for pz_train_clip: " + " ".join(experiment_data.clip_overrides(args.out or layout.clip)))
    return 0


# ----------------------------------------------------------------------------------------
# The evaluation: Tables 2, 3, 7 and Figure 4
# ----------------------------------------------------------------------------------------


def _model_keys(names: Sequence[str]) -> list[str]:
    keys: list[str] = []
    for name in names:
        keys.extend(MODEL_GROUPS.get(name, (name,)))
    return list(dict.fromkeys(keys))


def _embed_options(args: argparse.Namespace, layout: Layout) -> dict:
    return {
        "data_dir": args.data or layout.experiment,
        "out_dir": args.out or layout.evaluation,
        "source": args.source,
        "kind": args.kind,
        "checkpoint": args.checkpoint,
        "prompt_template": None if args.no_prompt else args.prompt,
        "image_mean": args.image_mean,
        "image_std": args.image_std,
        "overrides": tuple(args.override or ()),
        "device": args.device,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "limit": args.limit,
        "overwrite": args.overwrite,
    }


def _check_single(args: argparse.Namespace, keys: list[str]) -> None:
    if len(keys) > 1 and (args.source or args.kind or args.checkpoint):
        raise SystemExit("--source, --kind and --checkpoint describe one model: give a single --model with them.")


def cmd_embed(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import evaluation

    keys = _model_keys(args.model)
    _check_single(args, keys)
    for key in keys:
        print(f"«{key}» -> {evaluation.embed_model(key, **_embed_options(args, layout))}")
    return 0


def _print_scores(scores: dict) -> None:
    from planktonzilla.paper.taxonomic_metrics import f1_row

    for name, entry in scores["sets"].items():
        for setting in ("zero_shot", "one_shot", "five_shot", "standard"):
            if setting in entry:
                row = f1_row(entry[setting].get("scores", entry[setting]))
                print(f"  {name:<15} {setting:<10} " + " ".join(f"{value:.3f}" for value in row))


def cmd_score(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import evaluation

    for key in _model_keys(args.model):
        with _refusals():  # a model that was not embedded, or whose files were not copied whole
            scores = evaluation.score_model(
                key,
                data_dir=args.data or layout.experiment,
                out_dir=args.out or layout.evaluation,
                mode=args.mode,
                average=args.average,
                seeds=args.seeds,
            )
        print(f"«{key}»" + (" (partial)" if scores["partial"] else ""))
        _print_scores(scores)
    return 0


def cmd_evaluate(args: argparse.Namespace, layout: Layout) -> int:
    cmd_embed(args, layout)
    return cmd_score(args, layout)


def cmd_tables(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import results

    with _refusals():  # scores of the mode or average asked for that no model has yet
        out = results.write_tables(args.evaluation or layout.evaluation, args.out, mode=args.mode, average=args.average)
    for table in ("table2", "table3", "table7"):
        print((out / f"{table}.md").read_text(encoding="utf-8"))
    print((out / "summary.csv").read_text(encoding="utf-8"))
    print(f"Written to {out}")
    return 0


def _class_names(path: str | None) -> list[str] | None:
    """Class names from the file given with ``--class-names``; ``None`` without one.

    The forms of file are those of :func:`planktonzilla.paper.evaluation.read_class_names`.
    """
    if path is None:
        return None
    from planktonzilla.paper.evaluation import read_class_names

    return read_class_names(path)


def _taxon_step(text: str) -> tuple[str, str]:
    """A step of the walk of Figure 4 as the command line gives it: ``RANK=NAME``."""
    rank, separator, name = text.partition("=")
    if not (separator and rank and name):
        raise argparse.ArgumentTypeError(f"«{text}» is not RANK=NAME, as in kingdom=chromista")
    return rank, name


def cmd_score_arrays(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import evaluation

    with _refusals():
        scores = evaluation.score_arrays(
            args.model,
            args.predictions,
            out_dir=args.out or layout.cached,
            features=args.features,
            train_mean=args.train_mean,
            train_features=args.train_features,
            class_names=_class_names(args.class_names),
            mode=args.mode,
            seeds=args.seeds,
            source=args.source,
            kind=args.kind,
        )
    print(f"«{scores['model']}»")
    _print_scores(scores)
    return 0


def cmd_cached(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import evaluation, results

    out = args.out or layout.cached
    with _refusals():
        scored = evaluation.score_cache(
            args.cache, out, models=args.model, mode=args.mode, class_names=_class_names(args.class_names)
        )
    if not scored:
        expected = evaluation.CACHED_ARRAYS["bioclip"]["predictions"]
        raise SystemExit(f"None of the stored arrays was found in {args.cache}; expected files such as «{expected}».")
    with _refusals():  # the scores of another model, there from an earlier run, can be damaged
        tables = results.write_tables(out, mode=args.mode)
    print((tables / "table2.md").read_text(encoding="utf-8"))
    print((tables / "summary.csv").read_text(encoding="utf-8"))
    print(f"Written to {tables}")
    return 0


def _figure4_ranks(args: argparse.Namespace, layout: Layout, names: list[str], manifest=None):
    """The ranks of the classes for Figure 4, and where they were read from.

    From the rank columns of the dataset the classes come from when a class table is at hand (a
    metadata copy of that dataset, or the table shipped for the pinned revision); from the
    position of the words of the class names otherwise, which is what the notebook does and is
    the same thing unless a lineage skips a rank.
    """
    from planktonzilla.paper import metadata, tsne

    if args.ranks == "position":
        return tsne.ranks_by_position(names), "position"
    counts = None
    if args.metadata:
        counts, origin = metadata.class_counts(args.metadata), f"rank columns of {args.metadata}"
    elif manifest is not None:
        source, revision = manifest.summary.get("source"), manifest.summary.get("revision")
        copy = layout.find_metadata()
        info = metadata.read_info(copy, missing_ok=True)
        if info is not None and (info.source, info.revision) == (source, revision):
            counts, origin = metadata.class_counts(copy), f"rank columns of {copy}"
        elif (source, revision) == (DATASET_REPO_ID, DATASET_REVISION):
            counts, origin = metadata.bundled_class_counts(), "rank columns of the class table shipped with the package"
    if counts is None:
        if args.ranks == "columns":
            raise SystemExit("--ranks columns needs the class table of the dataset: give its metadata copy with --metadata.")
        return tsne.ranks_by_position(names), "position"
    ranks = tsne.ranks_from_columns(names, counts)
    differing = tsne.positional_mismatches(names, ranks)
    if differing:
        logger.info(
            f"{len(differing)} class name(s) read differently by position, e.g. «{differing[0]}»: the rank columns are used."
        )
    return ranks, origin


def _published_order(archive: Path, manifest):
    """The place of every embedded test sample in the published order of the split.

    The stored embeddings follow the materialised split (dataset order); the notebook met the
    samples in the order of the published split, which decides the order of the legends.
    """
    import numpy as np
    import polars as pl

    from planktonzilla.paper.inference import open_archive

    with open_archive(archive) as data:
        if "row_idx" not in data.files:
            return None
        row_idx = data["row_idx"]
    rows = manifest.rows("test").select("row_idx", "order")
    found = (
        pl.DataFrame({"row_idx": row_idx, "_position": np.arange(len(row_idx))})
        .join(rows, on="row_idx", how="left")
        .sort("_position")
    )
    return None if found["order"].null_count() else found["order"].to_numpy()


def cmd_figure4(args: argparse.Namespace, layout: Layout) -> int:
    from planktonzilla.paper import tsne

    outputs = [_picture(path) for path in args.out or [layout.figures / "figure4.png"]]
    manifest = None
    sample_order = None
    if args.features:
        from planktonzilla.paper.evaluation import experiment_class_names

        archive = Path(args.features)
        with _refusals():
            # The file given, else the file $PZ_PAPER_CLASS_NAMES names, else the gated model.
            names = experiment_class_names(args.class_names)
    else:
        from planktonzilla.paper.evaluation import model_dir
        from planktonzilla.paper.experiment_data import MANIFEST_DIR, data_manifest

        archive = model_dir(args.evaluation or layout.evaluation, args.model) / "test.npz"
        if not archive.exists():
            raise SystemExit(
                f"{archive} does not exist: run `pz_paper embed --model {args.model} --checkpoint <run directory>` first, "
                "or give stored features with --features."
            )
        data = Path(args.data or layout.experiment)
        if not (data / MANIFEST_DIR).is_dir():
            raise SystemExit(
                f"{data} holds no {MANIFEST_DIR}/ folder, the split manifest that `pz_paper materialize` writes beside the "
                "images: the class names and the order of the test samples are read from it. If the images are on another "
                "machine, copy that folder alone and name the directory it is in with --data."
            )
        with _refusals():
            manifest = data_manifest(data)
            names = _class_names(args.class_names) or manifest.label_names
            sample_order = _published_order(archive, manifest)
    stem = outputs[0].with_suffix("")
    # An archive or an embedding that is not there or holds something else, class names that do
    # not fit the labels, a rank or a taxon that no sample has: each says so in its message.
    with _refusals():
        features, labels = tsne.load_features(archive)
        ranks, origin = _figure4_ranks(args, layout, names, manifest)
        result = tsne.plot_figure4(
            features,
            labels,
            names,
            outputs,
            ranks=ranks,
            hierarchy=dict(args.taxon) if args.taxon else tsne.FIGURE_4_HIERARCHY,
            perplexity=args.perplexity,
            seed=args.seed,
            backend=args.backend,
            max_samples=args.max_samples,
            min_per_class=args.min_per_class,
            category_order=args.category_order,
            sample_order=sample_order,
            n_jobs=args.n_jobs,
            reuse=tsne.load_embedding(args.embedding) if args.embedding else None,
            show_unlabelled=args.show_unlabelled,
            dpi=args.dpi,
        )
    summary = {
        **result["summary"],
        "features": str(archive),
        "ranks_read_from": origin,
        "figures": [str(path) for path in outputs],
    }
    # Appended, as the two files below: `with_suffix` would take the last dotted part of the name for a suffix.
    stem.with_name(stem.name + ".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.embedding:
        tsne.save_embedding(result, stem.with_name(stem.name + "_embedding.npz"))
    import polars as pl

    pl.DataFrame(
        tsne.category_table(result["panels"]), schema=["panel", "title", "category", "samples"], orient="row"
    ).write_csv(stem.with_name(stem.name + "_categories.csv"))
    for panel in summary["panels"]:
        print(
            f"{panel['title']}: {panel['samples']:,} samples, {panel['drawn']:,} drawn in {len(panel['categories'])} categories"
        )
    print(f"Figure 4 written to {', '.join(str(path) for path in outputs)}")
    return 0


def cmd_models(args: argparse.Namespace, layout: Layout) -> int:
    for model in MODELS:
        where = model.source if model.kind == "clip" else f"pz_train experiment={model.source} (checkpoint not published)"
        print(f"{model.key:<22} {model.kind:<10} {model.label:<62} {where}")
    return 0


# ----------------------------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pz_paper",
        description="Reproduce the elements of the Planktonzilla paper (arXiv:2606.00080). See docs/REPRODUCING_THE_PAPER.md.",
    )
    parser.add_argument(
        "--root",
        help=f"Directory everything is read from and written to (default: ${ROOT_ENV}, else data/paper in the checkout "
        "of the repository, or under the working directory for an installed copy of the package).",
    )
    parser.add_argument("--quiet", action="store_true", help="Print results only, not the progress messages.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, function, summary: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=summary, description=summary)
        sub.set_defaults(function=function)
        return sub

    def counts_source(sub: argparse.ArgumentParser):
        # One source of the counts at a time: given two, argparse refuses, where this module would choose in silence.
        group = sub.add_mutually_exclusive_group()
        group.add_argument(
            "--metadata",
            help="A metadata copy (pz_paper metadata). Default: the one under the root, else the shipped class counts.",
        )
        group.add_argument(
            "--bundled",
            action="store_true",
            help="Use the class counts shipped with the package even if a metadata copy exists under the root.",
        )
        return group

    def metadata_source(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--metadata", help="A metadata copy (pz_paper metadata). Default: the one under the root, fetched if missing."
        )
        sub.add_argument("--offline", action="store_true", help="Fail instead of fetching a missing metadata copy.")

    sub = add("metadata", cmd_metadata, "Copy every column of the published dataset except the images.")
    sub.add_argument(
        "--source", default=DATASET_REPO_ID, help="Hub dataset repo id, or a local directory holding its parquet shards."
    )
    sub.add_argument(
        "--revision",
        default=DATASET_REVISION,
        help="Commit of the Hub repo (default: the revision the paper's numbers are checked against).",
    )
    sub.add_argument("--out", help="Where to write.")
    sub.add_argument("--workers", type=int, default=8, help="Shards read at a time.")

    sub = add(
        "stats",
        cmd_stats,
        "The counts of sections 2.1 and 2.2 and Tables 1 and 8, beside the paper's numbers; Table 4 with a metadata copy.",
    )
    counts_source(sub)
    sub.add_argument("--out", help="Where to write the report and its CSV files.")

    sub = add(
        "diversity",
        cmd_diversity,
        "Shannon diversity and evenness, novelty and taxonomic coverage of every source at every rank (Eq. 1-5), and Figure 2.",
    )
    counts_source(sub)
    sub.add_argument("--out", help="Where to write the tables.")
    sub.add_argument("--figure", help="Where to write Figure 2.")
    sub.add_argument("--no-figure", action="store_true", help="Tables only.")

    sub = add("figure1", cmd_figure1, "Figure 1: the world map of the sampling locations.")
    metadata_source(sub)
    sub.add_argument("--out", help="Output file (.png or .pdf).")
    sub.add_argument(
        "--no-basemap", action="store_true", help="Do not draw coastlines (they need cartopy's Natural Earth files)."
    )
    sub.add_argument(
        "--natural-earth-dir",
        metavar="DIR",
        help="A directory that holds the Natural Earth files (default: cartopy's, which downloads them on first use).",
    )

    sub = add("figure3", cmd_figure3, "Figure 3: the taxonomy tree of the plankton classes.")
    counts_source(sub).add_argument(
        "--table",
        nargs="?",
        const="",
        metavar="CSV",
        help="Draw a taxonomy table instead of the published dataset (no file: the paper's table, shipped with the package).",
    )
    sub.add_argument(
        "--weight",
        choices=("mappings", "classes", "samples"),
        default="mappings",
        help="What a bar counts: source labels mapped to the taxon (the paper's figure), distinct lineages, or images.",
    )
    sub.add_argument("--out", help="Output file (.png or .pdf).")

    sub = add("splits", cmd_splits, "Assign every plankton image to training, validation, test or hold-out (section 3.1).")
    metadata_source(sub)
    sub.add_argument("--out", help="Where to write the manifest.")
    sub.add_argument(
        "--held-out", nargs="*", default=list(HELD_OUT_DATASETS), metavar="SOURCE", help="Sources kept out of training."
    )
    sub.add_argument("--seed", type=int, default=SPLIT_SEED, help="Seed of the stratified cuts.")
    sub.add_argument(
        "--keep-unlabelled",
        action="store_true",
        help="Keep the plankton images that have no rank, as the published script does.",
    )

    sub = add("materialize", cmd_materialize, "Copy the images of the splits into datasets that load_dataset reads.")
    sub.add_argument("--manifest", help="The manifest of pz_paper splits.")
    sub.add_argument("--out", help=f"Where to write (default: ${DATA_ENV}, else <root>/experiment).")
    sub.add_argument(
        "--source", help="Where the images are: a Hub repo id or a local download of it. Default: the manifest's source."
    )
    sub.add_argument("--revision", help="Commit of the Hub repo. Default: the manifest's.")
    sub.add_argument("--splits", nargs="+", default=["train", "validation", "test", "holdout"], help="Splits to copy.")
    sub.add_argument("--workers", type=int, default=4, help="Shards read at a time.")
    sub.add_argument("--max-shards", type=int, help="Read only the first shards (smoke test; the result is partial).")

    sub = add(
        "export-clip", cmd_export_clip, "Write the training and validation splits as WebDataset shards for pz_train_clip."
    )
    sub.add_argument("--data", help="The datasets of pz_paper materialize.")
    sub.add_argument("--out", help="Where to write the shards.")
    sub.add_argument("--splits", nargs="+", default=["train", "validation"], help="Splits to export.")
    sub.add_argument("--shard-size", type=int, default=1000, help="Images per shard.")
    sub.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality of the re-encoded images.")
    sub.add_argument("--workers", type=int, default=1, help="Processes.")

    def model_argument(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--model",
            nargs="+",
            required=True,
            metavar="KEY",
            help=f"Model key(s) (pz_paper models), or a group: {', '.join(MODEL_GROUPS)}.",
        )
        sub.add_argument("--data", help="The datasets of pz_paper materialize.")
        sub.add_argument("--out", help="Evaluation directory (one sub-directory per model).")

    def embed_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--source",
            help="Replace the model's source: hf-hub:<repo>, local-dir:<dir>, or <architecture>@<tag or checkpoint file>.",
        )
        sub.add_argument("--kind", choices=("clip", "classifier"), help="For a model that is not one of the paper's.")
        sub.add_argument(
            "--checkpoint",
            help="A supervised classifier's weights: the output directory of its pz_train run, or a weights file.",
        )
        sub.add_argument(
            "--override",
            action="append",
            metavar="KEY=VALUE",
            help="Hydra override the classifier's run was started with (repeatable).",
        )
        sub.add_argument("--prompt", default=ZERO_SHOT_PROMPT, help="Zero-shot prompt; {label} is the lineage.")
        sub.add_argument("--no-prompt", action="store_true", help="Use the bare lineage as the text.")
        sub.add_argument(
            "--image-mean",
            type=float,
            nargs=3,
            help="Normalisation mean, for a checkpoint trained with other statistics than its architecture's.",
        )
        sub.add_argument("--image-std", type=float, nargs=3, help="The matching standard deviation.")
        sub.add_argument("--device", help="cuda, cuda:1, cpu, ... (default: cuda when available).")
        sub.add_argument("--batch-size", type=int, default=128)
        sub.add_argument("--num-workers", type=int, default=8)
        sub.add_argument("--limit", type=int, help="First images of each split only (smoke test; scores are marked partial).")
        sub.add_argument("--overwrite", action="store_true", help="Recompute what exists.")

    def score_arguments(sub: argparse.ArgumentParser, *, average: bool = True) -> None:
        sub.add_argument(
            "--mode",
            choices=("published", "strict"),
            default="published",
            help="published: as the paper's numbers were computed; strict: samples without a rank are left out of it.",
        )
        if average:
            sub.add_argument(
                "--average",
                choices=("pooled", "per_dataset"),
                default="pooled",
                help="Score all samples together, or per source then average.",
            )
        sub.add_argument("--seeds", type=int, nargs="+", default=list(SIMPLESHOT_SEEDS), help="Seeds of the few-shot runs.")

    sub = add("embed", cmd_embed, "Run a model over the test and hold-out splits and store features and predictions.")
    model_argument(sub)
    embed_arguments(sub)

    sub = add("score", cmd_score, "Per-rank Macro-F1 (zero-shot, one-shot, five-shot, standard) from the stored outputs.")
    model_argument(sub)
    score_arguments(sub)

    sub = add("evaluate", cmd_evaluate, "embed, then score.")
    model_argument(sub)
    embed_arguments(sub)
    score_arguments(sub)

    sub = add("tables", cmd_tables, "Tables 2, 3 and 7 from the scores, beside the paper's numbers.")
    sub.add_argument("--evaluation", help="Evaluation directory.")
    sub.add_argument("--out", help="Where to write (default: <evaluation>/tables).")
    sub.add_argument(
        "--mode",
        choices=("published", "strict"),
        default="published",
        help="Print the scores computed with this mode (`pz_paper score --mode`); this command computes none.",
    )
    sub.add_argument(
        "--average",
        choices=("pooled", "per_dataset"),
        default="pooled",
        help="Print the scores computed with this average (`pz_paper score --average`).",
    )

    sub = add(
        "score-arrays",
        cmd_score_arrays,
        "Scores of one model from arrays stored by the paper's notebook (y_true, y_pred, features).",
    )
    sub.add_argument("--model", required=True, metavar="KEY")
    sub.add_argument("--predictions", required=True, help=".npz with y_true and y_pred (or y_preds).")
    sub.add_argument("--features", help=".npz with y_true and features, for the few-shot settings.")
    sub.add_argument("--train-mean", help=".npy with the mean feature of the training split.")
    sub.add_argument("--train-features", help=".npy with the features of the training split (their mean is taken).")
    sub.add_argument(
        "--class-names",
        help="Class names of the arrays' label space: a JSON list, a JSON object with a label_names or names list (a "
        "model's config.json), or one name per line. Default: the file $PZ_PAPER_CLASS_NAMES names, else the label "
        "names of the gated model that has the 385 classes of the paper's experiments (Hub access needed).",
    )
    sub.add_argument("--source", help=argparse.SUPPRESS)
    sub.add_argument("--kind", choices=("clip", "classifier"), help="For a model that is not one of the paper's.")
    sub.add_argument("--out", help="Evaluation directory for scores computed from stored arrays.")
    score_arguments(sub, average=False)

    sub = add("cached", cmd_cached, "Table 2 from a directory holding the arrays the paper's notebook stored.")
    sub.add_argument("--cache", required=True, help="Directory with the notebook's .npz / .npy files under their names.")
    sub.add_argument("--model", nargs="+", metavar="KEY", help="Models to score (default: every model whose files are there).")
    sub.add_argument(
        "--class-names",
        help="Class names of the arrays' label space, in the forms `score-arrays` reads. Default: the file "
        "$PZ_PAPER_CLASS_NAMES names, else the label names of the gated model (Hub access needed).",
    )
    sub.add_argument("--out", help="Evaluation directory for these scores.")
    sub.add_argument(
        "--mode",
        choices=("published", "strict"),
        default="published",
        help="published: as the paper's numbers were computed; strict: samples without a rank are left out of it.",
    )

    sub = add("figure4", cmd_figure4, "Figure 4: t-SNE of the supervised ViT-B/16 classifier's features on the test split.")
    sub.add_argument(
        "--model", default="supervised-vit-b-16", metavar="KEY", help="The embedded model whose test features are drawn."
    )
    sub.add_argument("--evaluation", help="Evaluation directory.")
    sub.add_argument("--data", help="The datasets of pz_paper materialize (for the class names).")
    sub.add_argument("--features", help="Draw stored features instead: an .npz with features and labels (or y_true).")
    sub.add_argument(
        "--class-names",
        help="Class names of those labels, in the forms `score-arrays` reads. Default with --features: as for `cached`.",
    )
    sub.add_argument(
        "--ranks",
        choices=("auto", "columns", "position"),
        default="auto",
        help="Read ranks from the dataset's rank columns or word position.",
    )
    sub.add_argument("--metadata", help="A metadata copy of the dataset the classes come from (for --ranks columns).")
    sub.add_argument(
        "--taxon",
        action="append",
        type=_taxon_step,
        metavar="RANK=NAME",
        help="A step of the walk, e.g. kingdom=chromista (repeatable; default: the paper's).",
    )
    sub.add_argument("--perplexity", type=float, default=5.0)
    sub.add_argument("--seed", type=int, default=42, help="Seed of the embedding. The positions depend on --n-jobs as well.")
    sub.add_argument(
        "--backend",
        choices=("auto", "opentsne", "sklearn"),
        default="auto",
        help="auto: openTSNE when installed (the paper's), else sklearn.",
    )
    sub.add_argument(
        "--n-jobs",
        type=int,
        help="Threads (default: all cores). With the seed, it fixes the positions on a given type of processor: "
        "figure4.json records the number used.",
    )
    sub.add_argument(
        "--max-samples", type=int, help="Embed a stratified subset of the root taxon of about this size (the paper embeds all)."
    )
    sub.add_argument("--min-per-class", type=int, default=20, help="Samples every class keeps in that subset.")
    sub.add_argument(
        "--category-order",
        choices=("appearance", "name", "count"),
        default="appearance",
        help="Order of the legends and colours.",
    )
    sub.add_argument(
        "--show-unlabelled",
        action="store_true",
        help="Also draw, in grey, the samples without the rank a panel is coloured by.",
    )
    sub.add_argument("--embedding", help="Reuse the embedding of an earlier run (figure4_embedding.npz) and only draw.")
    sub.add_argument("--dpi", type=int, default=100)
    sub.add_argument("--out", nargs="+", help="Output file(s) (.png, .pdf).")

    add("models", cmd_models, "List the models of Tables 2, 3 and 7.")
    return parser


# The loggers of the HTTP clients huggingface_hub reads the Hub with (httpx2 in 2.x, httpx before it).
HTTP_CLIENT_LOGGERS = ("httpx", "httpx2")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``pz_paper``."""
    args = build_parser().parse_args(argv)
    # The package's loggers say what is being read, fetched and written; without a handler
    # their messages would be dropped. An application that configured logging keeps its own.
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
    # At that level the HTTP clients of the Hub log every request: two lines for a range of a
    # shard, one of them a signed address of a thousand characters, about two thousand lines for
    # the images of the paper's splits, among which the progress of the copy is lost.
    for name in HTTP_CLIENT_LOGGERS:
        if logging.getLogger(name).level == logging.NOTSET:
            logging.getLogger(name).setLevel(logging.WARNING)
    return int(args.function(args, Layout(args.root)) or 0)


if __name__ == "__main__":
    sys.exit(main())
