"""
(c) Inria

Tests of the hyperparameter sweeps of `pz_train`: the metric that a run returns to the sweep (`optimized_metric`), the
search with Optuna (`hparams_search=optuna`), and the launchers that run each job of a sweep in a process of its own
(`hydra/launcher=...`).

Three of these options failed. `optimized_metric` called `.item()` on a Python float, once the run had trained.
`hparams_search=optuna` needed a plugin that nothing installed, and named a metric and parameters this project does
not have. `hydra/launcher=local_submitit` interpolated a key that is defined nowhere.

So most of what follows are whole sweeps, of a tiny model with random weights on images made up here. They need no
network and no SLURM, and they stay on the CPU.
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate.state import AcceleratorState
from hydra import version
from omegaconf import OmegaConf
from submitit.core.utils import FailedJobError
from transformers import AutoModelForImageClassification, ResNetConfig

from planktonzilla import train
from planktonzilla.utils.hydra import get_metric_value

from .test_lora_training import made_up_images

# --------------------------------------------------------------------------------------
# The metric that a run returns
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.25, np.float64(0.25), np.float32(0.25)], ids=["float", "float64", "float32"])
def test_the_metric_is_returned_as_a_python_float(value):
    returned = get_metric_value({"val_loss": 1.5, "val_f1": value}, "val_f1")

    assert (type(returned), returned) == (float, 0.25)


def test_a_metric_the_run_did_not_report_is_an_error_that_lists_those_it_did():
    with pytest.raises(ValueError, match=r"optimized_metric=f1 is not a metric of this run.* val_f1, val_loss\."):
        get_metric_value({"val_loss": 1.5, "val_f1": 0.25}, "f1")


def test_a_run_that_optimizes_nothing_returns_nothing():
    assert get_metric_value({"val_f1": 0.25}, None) is None


# --------------------------------------------------------------------------------------
# Whole sweeps
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """Images and a tiny model with random weights, on disk, where the processes of `local_submitit` can read them."""
    path = tmp_path_factory.mktemp("inputs")
    (path / "images").mkdir()
    for split, per_class in (("train", 8), ("validation", 4), ("test", 4)):
        made_up_images(per_class).to_parquet(path / "images" / f"{split}.parquet")
    config = ResNetConfig(embedding_size=4, hidden_sizes=[4], depths=[1], layer_type="basic", num_labels=2)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        AutoModelForImageClassification.from_config(config).save_pretrained(path / "model")
    return path


@pytest.fixture
def sweep(hydra_sweep_runner, monkeypatch, tmp_path, inputs):
    """`with sweep(*overrides) as swept`: what `pz_train -m` does with these overrides, each run 1 epoch of 4 steps.

    `swept.returns` holds what each run returned, and `tmp_path / "sweep"` their files, until the block ends.
    """
    # In the environment, for the processes of `local_submitit`. This one has imported `datasets` already.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("datasets.config.HF_DATASETS_CACHE", tmp_path / "cache")
    monkeypatch.chdir(tmp_path)
    version.setbase("1.3")  # as the decorator of `train.main` does

    def launch(*overrides):
        return hydra_sweep_runner(
            calling_file=train.__file__,
            calling_module=None,
            task_function=train.main.__wrapped__,
            config_path="../configs",
            config_name="train.yaml",
            overrides=[
                f"dataset.name={inputs / 'images'}",
                f"model._args_=[{inputs / 'model'}]",
                "img_size=16",
                "extras.print_config=false",
                "extras.ignore_warnings=false",
                # Hydra leaves the logging of this process as it is. With `disabled` it would turn it off, and so for
                # every later test.
                "hydra/job_logging=none",
                "hydra/hydra_logging=none",
                # The same run on a machine with GPUs, where `Trainer` would multiply the batch by their number.
                "+training_arguments.use_cpu=true",
                "training_arguments.fp16=false",
                "precision=fp32",
                "training_arguments.num_train_epochs=1",
                "training_arguments.per_device_train_batch_size=4",
                "training_arguments.warmup_steps=1",
                "training_arguments.dataloader_num_workers=0",
                "training_arguments.dataloader_persistent_workers=false",
                *overrides,
            ],
            temp_dir=tmp_path / "sweep",
        )

    generators = (random.getstate(), np.random.get_state(), torch.get_rng_state())  # noqa: NPY002
    yield launch
    # A run seeds the global generators and fills the state accelerate keeps for the process. Both are put back, so
    # that no later test depends on having run after these.
    random.setstate(generators[0])
    np.random.set_state(generators[1])  # noqa: NPY002
    torch.set_rng_state(generators[2])
    AcceleratorState._reset_state(reset_partial_state=True)


def val_f1(run: Path) -> float:
    """The F1 score of a run on the validation split, as its checkpoint has it."""
    (state,) = run.glob("checkpoint-*/trainer_state.json")
    return json.loads(state.read_text())["best_metric"]


def test_a_sweep_gets_the_metric_of_each_run(sweep, tmp_path):
    with sweep("optimized_metric=val_f1", "training_arguments.learning_rate=1e-4,1e-2") as swept:
        (jobs,) = swept.returns

        assert [job.cfg.training_arguments.learning_rate for job in jobs] == [1e-4, 1e-2]
        assert [job.return_value for job in jobs] == [val_f1(tmp_path / "sweep" / run) for run in "01"]


def test_a_search_with_optuna_ends_with_the_values_of_its_best_run(sweep, tmp_path):
    with sweep("hparams_search=optuna", "hydra.sweeper.n_trials=3"):
        found = OmegaConf.load(tmp_path / "sweep" / "optimization_results.yaml")
        runs = [tmp_path / "sweep" / run for run in "012"]

        assert found.best_value == max(val_f1(run) for run in runs)
        # The values that the best run trained with, not just those that Optuna meant it to have.
        arguments = [OmegaConf.load(run / ".hydra" / "config.yaml").training_arguments for run in runs]
        assert found.best_params in [
            {f"training_arguments.{name}": values[name] for name in ("learning_rate", "weight_decay")}
            for run, values in zip(runs, arguments, strict=True)
            if val_f1(run) == found.best_value
        ]
        assert len({values.learning_rate for values in arguments}) == 3


def test_local_submitit_gives_each_run_a_process_and_gets_its_metric(sweep, tmp_path):
    with sweep("hydra/launcher=local_submitit", "optimized_metric=val_f1", "seed=1,2") as swept:
        (jobs,) = swept.returns

        assert [job.return_value for job in jobs] == [val_f1(tmp_path / "sweep" / run) for run in "01"]
        # submitit names a local job after its process, and keeps its log in a directory of that name.
        processes = {job.hydra_cfg.hydra.job.id for job in jobs}
        assert len(processes) == 2
        assert all((tmp_path / "sweep" / "submitit" / process / f"{process}_0_log.out").is_file() for process in processes)


def test_the_launcher_of_jean_zay_hands_slurm_its_batch_script(sweep, monkeypatch, tmp_path):
    """There is no SLURM here: `sbatch` is a stand-in that keeps the script it is given, and refuses the job."""
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, script in (("srun", "exit 1"), ("sbatch", f'cp "$1" "{tmp_path / "batch.sh"}"; exit 1')):
        (commands / name).write_text(f"#!/bin/sh\n{script}\n")
        (commands / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(commands), prepend=os.pathsep)

    with pytest.raises(FailedJobError), sweep("hydra/launcher=jeanzay_submitit_h100mono", "seed=1"):
        pass

    assert {
        "#SBATCH --account=tec@h100",
        "#SBATCH --constraint=h100",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --hint=nomultithread",
        "module load arch/h100",
        "export HF_HUB_OFFLINE=1",
    } <= set((tmp_path / "batch.sh").read_text().splitlines())
