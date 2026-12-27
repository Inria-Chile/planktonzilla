"""
(c) Inria

Model selection for a contrastive CLIP run: the saved epoch with the best validation score.

The paper (arXiv:2606.00080, section 3.1): "Model selection is based on the highest Macro-F1
score on the validation set." A run of ``pz_train_clip`` leaves what that takes in its
directory:

- ``checkpoints/results.jsonl``, one line per validated epoch, written by
  ``planktonzilla.clip_train.train.evaluate``; its ``val_f1`` is the macro F1 over the distinct
  captions of the validation set;
- ``checkpoints/epoch_<n>.pt``, every ``save_frequency`` epochs and after the last one.

Only an epoch that has both can be selected. With the paper's ``save_frequency: 5`` that is one
epoch in five, so the report also names the best validated epoch when it was not saved.

Usage::

    pz_select_clip_checkpoint logs/CLIP-ViT-B-16.openai-pt.planktonzilla-pt
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

CHECKPOINTS_DIR = "checkpoints"
RESULTS_FILE = "results.jsonl"
# The score of the paper's rule, as `evaluate` names it.
METRIC = "val_f1"


@dataclass(frozen=True)
class CheckpointChoice:
    """The outcome of the selection for one run.

    Attributes:
        run_dir: The run directory that was read.
        epoch: The selected epoch.
        value: Its validation score.
        checkpoint: Its checkpoint file.
        best_epoch_overall: The best validated epoch, saved or not.
        best_value_overall: Its validation score.
        scores: The score of every validated epoch, by epoch.
        saved_epochs: The validated epochs that have a checkpoint, in order.
    """

    run_dir: Path
    epoch: int
    value: float
    checkpoint: Path
    best_epoch_overall: int
    best_value_overall: float
    scores: dict[int, float]
    saved_epochs: tuple[int, ...]


def checkpoint_path(run_dir: Path, epoch: int) -> Path:
    """Where upstream saves the checkpoint of an epoch of a run."""
    return Path(run_dir) / CHECKPOINTS_DIR / f"epoch_{epoch}.pt"


def read_results(run_dir: Path) -> dict[int, dict[str, float]]:
    """Read the validation scores of a run, by epoch.

    A run that was resumed (``clip_pretrain.resume=latest``) validates again the epochs it
    trains again, and appends: the last line of an epoch is the one that goes with the
    checkpoint on disk, so it is the one kept.

    Args:
        run_dir: The run directory, ``<logs>/<name>``.

    Returns:
        ``{epoch: {score name: value}}``, in the order of the epochs.

    Raises:
        FileNotFoundError: if the run has no ``checkpoints/results.jsonl``.
        ValueError: if a line of it is not a JSON object with an ``epoch``, or it has none.
    """
    results_file = Path(run_dir) / CHECKPOINTS_DIR / RESULTS_FILE
    if not results_file.is_file():
        raise FileNotFoundError(
            f"{results_file} does not exist: the run was not validated. It needs validation shards "
            "(clip_pretrain.val_data, or shards_dir) and clip_pretrain.val_frequency."
        )
    results: dict[int, dict[str, float]] = {}
    for number, line in enumerate(results_file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            scores = json.loads(line)
            epoch = int(scores["epoch"])
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{results_file}, line {number}: not the scores of an epoch ({error!r}).") from error
        results[epoch] = scores
    if not results:
        raise ValueError(f"{results_file} is empty: no epoch of the run was validated.")
    return dict(sorted(results.items()))


def _best(scores: dict[int, float]) -> int:
    """The epoch with the highest score; the earliest of them when several have it."""
    return min(scores, key=lambda epoch: (-scores[epoch], epoch))


def select_best_checkpoint(run_dir: Path) -> CheckpointChoice:
    """Select the checkpoint of a run by the paper's rule: the highest validation macro F1.

    Among the validated epochs that have a checkpoint, takes the one with the highest
    ``val_f1``, and the earliest of them on a tie.

    Args:
        run_dir: The run directory, ``<logs>/<name>``.

    Returns:
        The choice, with what it was made from.

    Raises:
        FileNotFoundError: if the run has no ``results.jsonl``, or no validated epoch of it has
            a checkpoint.
        ValueError: if ``results.jsonl`` cannot be read, or an epoch of it has no ``val_f1``
            (a run made with upstream's own validation, which scores retrieval).
    """
    run_dir = Path(run_dir)
    results = read_results(run_dir)
    without = [epoch for epoch, scores in results.items() if METRIC not in scores]
    if without:
        raise ValueError(
            f"{run_dir}: epoch(s) {without} have no {METRIC} in {RESULTS_FILE} (they have {sorted(results[without[0]])}). "
            "The run was not validated by planktonzilla.clip_train: launch it with pz_train_clip."
        )
    scores = {epoch: float(values[METRIC]) for epoch, values in results.items()}
    saved = {epoch: score for epoch, score in scores.items() if checkpoint_path(run_dir, epoch).is_file()}
    if not saved:
        raise FileNotFoundError(
            f"{run_dir}: none of the {len(scores)} validated epochs has a checkpoint (checkpoints/epoch_<n>.pt). "
            "They are saved every clip_pretrain.save_frequency epochs and after the last one."
        )
    epoch, overall = _best(saved), _best(scores)
    return CheckpointChoice(
        run_dir=run_dir,
        epoch=epoch,
        value=saved[epoch],
        checkpoint=checkpoint_path(run_dir, epoch),
        best_epoch_overall=overall,
        best_value_overall=scores[overall],
        scores=scores,
        saved_epochs=tuple(saved),
    )


def describe(choice: CheckpointChoice) -> str:
    """Render a choice for a terminal: the saved epochs with their score, and the verdict."""
    lines = [f"{'epoch':>5}  {METRIC:<10}"]
    lines += [
        f"{epoch:>5}  {choice.scores[epoch]:<10.6f}" + ("  <- selected" if epoch == choice.epoch else "")
        for epoch in choice.saved_epochs
    ]
    lines.append(
        f"{choice.run_dir.name}: epoch {choice.epoch} is selected, {METRIC} {choice.value:.6f}, the highest of the saved "
        f"epochs ({len(choice.saved_epochs)} of {len(choice.scores)} validated): {choice.checkpoint}"
    )
    if choice.best_epoch_overall != choice.epoch:
        lines.append(
            f"The best validated epoch is {choice.best_epoch_overall} ({METRIC} {choice.best_value_overall:.6f}), "
            "which has no checkpoint."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Exits ``0`` when a checkpoint is selected and ``2`` when the run does not allow it.
    """
    parser = argparse.ArgumentParser(
        description=f"Select the checkpoint of a pz_train_clip run with the highest validation macro F1 ({METRIC})."
    )
    parser.add_argument("run_dir", type=Path, help="The run directory: <paths.log_dir>/<clip_pretrain.name>.")
    args = parser.parse_args(argv)

    try:
        choice = select_best_checkpoint(args.run_dir)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(describe(choice))
    return 0


if __name__ == "__main__":
    sys.exit(main())
