"""
(c) Inria

Tests for the selection of the checkpoint of a contrastive CLIP run.

The paper keeps, of each run, the model with "the highest Macro-F1 score on the validation set"
(arXiv:2606.00080, section 3.1). ``planktonzilla.clip_train.select`` applies that rule to what a
run leaves on disk; these tests build such run directories by hand, scores and checkpoint files,
and pin which epoch is taken and what is said when none can be.
"""

import json

import pytest

from planktonzilla.clip_train.select import describe, main, read_results, select_best_checkpoint


def _scores(epoch, val_f1, **others):
    """One line of results.jsonl, as planktonzilla.clip_train.train.evaluate writes it."""
    line = {"clip_val_loss": 1.0, "val_precision": 0.5, "val_recall": 0.5, "val_f1": val_f1, "epoch": epoch, "num_samples": 12}
    return {**line, **others}


def _run(tmp_path, lines, saved):
    """A run directory: the lines of results.jsonl as given, and a checkpoint file for each saved epoch."""
    checkpoints = tmp_path / "CLIP-ViT-B-16.openai-pt.planktonzilla-pt" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "results.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    for epoch in saved:
        (checkpoints / f"epoch_{epoch}.pt").touch()
    return checkpoints.parent


@pytest.fixture()
def paper_run(tmp_path):
    """A run of the paper's shape: 100 validated epochs, one in five saved, the best score at an epoch that is not."""
    lines = [_scores(epoch, 0.8 - ((epoch - 93) / 100) ** 2) for epoch in range(1, 101)]
    return _run(tmp_path, lines, saved=range(5, 101, 5))


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------


def test_the_saved_epoch_with_the_highest_validation_f1_is_selected(paper_run):
    """Taking the last epoch, or the best one whether saved or not, would name a model that is not the paper's rule."""
    choice = select_best_checkpoint(paper_run)

    assert choice.epoch == 95
    assert choice.value == pytest.approx(0.8 - 0.02**2)
    assert choice.checkpoint == paper_run / "checkpoints" / "epoch_95.pt"
    assert choice.saved_epochs == tuple(range(5, 101, 5))
    assert len(choice.scores) == 100


def test_the_best_validated_epoch_is_named_when_it_was_not_saved(paper_run):
    """With one epoch in five saved the rule is applied to a fifth of the epochs: the report must not hide it."""
    choice = select_best_checkpoint(paper_run)

    assert (choice.best_epoch_overall, choice.best_value_overall) == (93, pytest.approx(0.8))
    assert "The best validated epoch is 93 (val_f1 0.800000), which has no checkpoint." in describe(choice)


def test_nothing_is_said_of_another_epoch_when_the_best_one_was_saved(tmp_path):
    """The remark on an unsaved epoch must be the exception, or it is read past."""
    run = _run(tmp_path, [_scores(1, 0.2), _scores(2, 0.6), _scores(3, 0.4)], saved=[1, 2, 3])

    choice = select_best_checkpoint(run)

    assert choice.epoch == choice.best_epoch_overall == 2
    assert "no checkpoint" not in describe(choice)


def test_the_selection_goes_by_f1_and_by_no_other_score(tmp_path):
    """The loss, the precision and the recall are in the same line: the rule names the macro F1 only."""
    lines = [
        _scores(5, 0.61, clip_val_loss=2.0, val_precision=0.5, val_recall=0.5),
        _scores(10, 0.58, clip_val_loss=0.1, val_precision=0.9, val_recall=0.9),
    ]

    assert select_best_checkpoint(_run(tmp_path, lines, saved=[5, 10])).epoch == 5


def test_the_earliest_epoch_is_taken_among_equal_scores(tmp_path):
    """Two epochs with the same score must give the same choice on every machine, whatever the order of the lines."""
    lines = [_scores(15, 0.7), _scores(5, 0.3), _scores(10, 0.7), _scores(20, 0.7)]

    assert select_best_checkpoint(_run(tmp_path, lines, saved=[5, 10, 15, 20])).epoch == 10


def test_a_resumed_run_is_judged_on_its_last_validation_of_an_epoch(tmp_path):
    """A resumed run trains an epoch again and appends: the checkpoint on disk goes with the last line, not the first."""
    lines = [_scores(5, 0.9), _scores(10, 0.5), _scores(5, 0.3)]

    choice = select_best_checkpoint(_run(tmp_path, lines, saved=[5, 10]))

    assert choice.epoch == 10
    assert choice.scores == {5: 0.3, 10: 0.5}


def test_a_checkpoint_of_an_epoch_that_was_not_validated_cannot_be_selected(tmp_path):
    """A checkpoint without a score has nothing to be selected by: it must not win by default."""
    run = _run(tmp_path, [_scores(2, 0.4), _scores(4, 0.3)], saved=[1, 2, 3, 4, 5])

    choice = select_best_checkpoint(run)

    assert choice.epoch == 2
    assert choice.saved_epochs == (2, 4)


def test_the_scores_of_a_run_are_read_in_the_order_of_its_epochs(tmp_path):
    """Epochs are numbers: read as text, epoch 100 would come before epoch 20."""
    run = _run(tmp_path, [_scores(100, 0.1), _scores(20, 0.2), _scores(5, 0.3)], saved=[])

    assert list(read_results(run)) == [5, 20, 100]


# --------------------------------------------------------------------------------------
# Runs that cannot be selected from
# --------------------------------------------------------------------------------------


def test_a_run_that_was_not_validated_is_refused(tmp_path):
    """A run without validation shards writes no results.jsonl: the error has to say what the run lacked."""
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    (tmp_path / "run" / "checkpoints" / "epoch_5.pt").touch()

    with pytest.raises(FileNotFoundError, match="was not validated"):
        select_best_checkpoint(tmp_path / "run")


def test_a_run_validated_by_upstream_itself_is_refused(tmp_path):
    """Upstream's own validation scores retrieval: selecting on one of its numbers would not be the paper's rule."""
    retrieval = {"image_to_text_R@1": 0.5, "clip_val_loss": 1.0, "epoch": 5, "num_samples": 12}

    with pytest.raises(ValueError, match="no val_f1") as refusal:
        select_best_checkpoint(_run(tmp_path, [retrieval], saved=[5]))

    assert "pz_train_clip" in str(refusal.value)


def test_a_run_without_any_checkpoint_of_a_validated_epoch_is_refused(tmp_path):
    """Scores alone select nothing that can be exported: the error has to say when checkpoints are written."""
    with pytest.raises(FileNotFoundError, match="save_frequency"):
        select_best_checkpoint(_run(tmp_path, [_scores(1, 0.2), _scores(2, 0.3)], saved=[]))


def test_a_line_that_is_not_the_scores_of_an_epoch_is_located(tmp_path):
    """A job killed while it wrote leaves half a line: the error has to say where, not just fail to parse."""
    run = _run(tmp_path, [_scores(5, 0.2)], saved=[5])
    with (run / "checkpoints" / "results.jsonl").open("a", encoding="utf-8") as results:
        results.write('{"clip_val_loss": 1.0, "val_f1"')

    with pytest.raises(ValueError, match=r"results\.jsonl, line 2"):
        select_best_checkpoint(run)


def test_an_empty_results_file_is_refused(tmp_path):
    """An empty file is a run that validated nothing: max() of nothing must not be the message."""
    with pytest.raises(ValueError, match="is empty"):
        select_best_checkpoint(_run(tmp_path, [], saved=[5]))


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def test_the_command_prints_the_saved_epochs_and_marks_the_selected_one(paper_run, capsys):
    """The output is what goes in a lab book: every candidate with its score, one of them marked, and the file."""
    status = main([str(paper_run)])

    printed = capsys.readouterr().out.splitlines()
    assert status == 0
    assert [line.split()[0] for line in printed if "<- selected" in line] == ["95"]
    assert len([line for line in printed if line.split()[0].isdigit()]) == 20
    assert printed[-2].endswith(
        "epoch 95 is selected, val_f1 0.799600, the highest of the saved epochs (20 of 100 validated): "
        f"{paper_run}/checkpoints/epoch_95.pt"
    )


def test_the_command_fails_with_the_reason_when_nothing_can_be_selected(tmp_path, capsys):
    """A script that chains selection and export must stop here, on a status and a line that say why."""
    status = main([str(tmp_path / "no such run")])

    output = capsys.readouterr()
    assert status == 2
    assert output.out == ""
    assert output.err.startswith("error: ")
    assert "results.jsonl does not exist" in output.err
